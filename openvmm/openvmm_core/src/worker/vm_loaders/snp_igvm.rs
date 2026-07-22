// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Minimal IGVM loader for direct-boot SEV-SNP guests.
//!
//! The general-purpose [`super::igvm`] loader is built for the OpenHCL/VTL2
//! (VBS) use case: it assumes a paravisor, relocations, parameter areas, and a
//! VSM-isolation platform header. A simple confidential guest (such as the
//! `rustics` microkernel) instead ships a self-contained SEV-SNP IGVM file
//! whose directives fully describe the launch: measured/unmeasured page data,
//! the CPUID and secrets pages, the BSP VMSA (`SnpVpContext`), and a signed ID
//! block.
//!
//! This loader walks those directives and lowers them into the same
//! `(Vec<Register>, Vec<InitialPageImport>)` contract the Linux loader uses, so
//! the backend's existing `FinalizeInitialPageImports` path imports and
//! measures them. Crucially, the VMSA, page tables, and CPUID/secrets page
//! contents come straight from the IGVM file, which preserves the
//! known-good boot environment the guest was built for (upper-half virtual
//! addresses with C-bit-correct page tables) instead of synthesizing one.

use guestmem::GuestMemory;
use hvdef::HV_PAGE_SIZE;
use hvdef::Vtl;
use igvm::IgvmDirectiveHeader;
use igvm::IgvmFile;
use igvm::IgvmPlatformHeader;
use igvm_defs::IgvmPageDataType;
use igvm_defs::IgvmPlatformType;
use loader::importer::BootPageAcceptance;
use loader::importer::ImageLoad;
use loader::importer::X86Register;
use thiserror::Error;
use virt::InitialPageImport;
use vm_loader::Loader;
use vm_topology::memory::MemoryLayout;
use zerocopy::IntoBytes;

#[derive(Debug, Error)]
pub enum Error {
    #[error("igvm file has no SEV-SNP supported-platform header")]
    NoSnpPlatform,
    #[error("unsupported IGVM page data type {0:?} for SNP direct boot")]
    UnsupportedPageDataType(IgvmPageDataType),
    #[error("page data at {gpa:#x} is not a whole number of 4K pages (len {len:#x})")]
    UnalignedPageData { gpa: u64, len: usize },
    #[error("loader error")]
    Loader(#[source] anyhow::Error),
}

/// Loads a self-contained SEV-SNP IGVM file, writing all page contents into
/// guest memory and producing the BSP register state plus the list of pages to
/// import (and measure) during launch finalization.
pub fn load_snp_igvm(
    igvm_file: &IgvmFile,
    gm: &GuestMemory,
    mem_layout: &MemoryLayout,
) -> Result<(Vec<X86Register>, Vec<InitialPageImport>), Error> {
    // Determine the compatibility mask of the SEV-SNP platform so that only
    // directives that apply to it are imported.
    let snp_mask = igvm_file
        .platforms()
        .iter()
        .find_map(|header| {
            let IgvmPlatformHeader::SupportedPlatform(info) = header;
            (info.platform_type == IgvmPlatformType::SEV_SNP).then_some(info.compatibility_mask)
        })
        .ok_or(Error::NoSnpPlatform)?;

    let mut loader = Loader::<X86Register>::new(gm.clone(), mem_layout, Vtl::Vtl0);

    for directive in igvm_file.directives() {
        match directive {
            IgvmDirectiveHeader::PageData {
                gpa,
                compatibility_mask,
                flags,
                data_type,
                data,
            } => {
                if compatibility_mask & snp_mask == 0 {
                    continue;
                }

                let acceptance = match *data_type {
                    IgvmPageDataType::NORMAL => {
                        if flags.unmeasured() {
                            BootPageAcceptance::ExclusiveUnmeasured
                        } else if flags.shared() {
                            BootPageAcceptance::Shared
                        } else {
                            BootPageAcceptance::Exclusive
                        }
                    }
                    IgvmPageDataType::SECRETS => BootPageAcceptance::SecretsPage,
                    IgvmPageDataType::CPUID_DATA => BootPageAcceptance::CpuidPage,
                    IgvmPageDataType::CPUID_XF => BootPageAcceptance::CpuidExtendedStatePage,
                    other => return Err(Error::UnsupportedPageDataType(other)),
                };

                let page_base = gpa / HV_PAGE_SIZE;
                if data.is_empty() {
                    loader
                        .import_pages(page_base, 1, "snp-igvm-page", acceptance, &[])
                        .map_err(Error::Loader)?;
                } else {
                    if data.len() as u64 % HV_PAGE_SIZE != 0 {
                        return Err(Error::UnalignedPageData {
                            gpa: *gpa,
                            len: data.len(),
                        });
                    }
                    let page_count = data.len() as u64 / HV_PAGE_SIZE;
                    loader
                        .import_pages(page_base, page_count, "snp-igvm-page", acceptance, data)
                        .map_err(Error::Loader)?;
                }
            }
            IgvmDirectiveHeader::SnpVpContext {
                gpa,
                compatibility_mask,
                vp_index,
                vmsa,
            } => {
                if compatibility_mask & snp_mask == 0 {
                    continue;
                }
                // Only the BSP VMSA is imported; APs are brought up by the guest
                // at runtime via the SNP_AP_CREATION NAE (serviced by the mshv
                // backend), so no AP VP contexts are bound at launch.
                if *vp_index != 0 {
                    continue;
                }
                // Import the VMSA verbatim as a VP-context page. The backend
                // imports this as an HV_ISOLATED_PAGE_TYPE_VMSA page and binds
                // it to the BSP via the SEV_CONTROL register.
                loader
                    .import_pages(
                        gpa / HV_PAGE_SIZE,
                        1,
                        "snp-igvm-vmsa",
                        BootPageAcceptance::VpContext,
                        vmsa.as_bytes(),
                    )
                    .map_err(Error::Loader)?;
            }
            // The signed ID block is consumed at `complete_isolated_import`
            // time; it is not a page import. It is handled separately (the
            // backend currently completes the import with id_block_enabled=0).
            IgvmDirectiveHeader::SnpIdBlock { .. } => {}
            // Parameter areas, ACPI tables, command line, device tree, etc. are
            // OpenHCL/VTL2 constructs that a self-contained SNP guest image does
            // not use. Ignore anything else; rustics-style images only emit
            // PageData, SnpVpContext, and SnpIdBlock directives.
            other => {
                tracing::debug!(?other, "ignoring unsupported IGVM directive for SNP direct boot");
            }
        }
    }

    Ok(loader.initial_regs_and_page_imports())
}
