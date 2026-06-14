// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! SEV-SNP launch support for the mshv backend.
//!
//! Implements the initial-page-import (launch) flow for an isolated SNP
//! partition: the host writes the initial guest contents into guest memory,
//! then asks the hypervisor to measure and validate those pages via
//! `MSHV_IMPORT_ISOLATED_PAGES` / `MSHV_COMPLETE_ISOLATED_IMPORT`. This mirrors
//! the KVM backend's `snp` module but uses the mshv isolated-page ioctls.

use crate::Error;
use crate::ErrorInner;
use crate::MshvPartition;
use crate::MshvPartitionInner;
use crate::SnpLaunchState;
use crate::VcpuFdExt;
use hvdef::HV_PAGE_SIZE;
use hvdef::HvX64RegisterName;
use hvdef::hypercall::HvRegisterAssoc;
use loader::importer::BootPageAcceptance;
use memory_range::MemoryRange;
use mshv_bindings::mshv_complete_isolated_import;
use mshv_bindings::mshv_import_isolated_pages;
use mshv_bindings::mshv_modify_gpa_host_access;
use virt::state::HvRegisterState;
use x86defs::snp::HvPspCpuidLeaf;
use x86defs::snp::HvPspCpuidPage;
use x86defs::snp::SevFeatures;
use x86defs::snp::SevSelector;
use x86defs::snp::SevVmsa;
use zerocopy::FromZeros;
use zerocopy::IntoBytes;

const PAGE_TYPE_NORMAL: u8 =
    mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_NORMAL as u8;
const PAGE_TYPE_VMSA: u8 = mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_VMSA as u8;
const PAGE_TYPE_ZERO: u8 = mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_ZERO as u8;
const PAGE_TYPE_UNMEASURED: u8 =
    mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_UNMEASURED as u8;
const PAGE_TYPE_SECRETS: u8 =
    mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_SECRETS as u8;
const PAGE_TYPE_CPUID: u8 = mshv_bindings::hv_isolated_page_type_HV_ISOLATED_PAGE_TYPE_CPUID as u8;

/// Maximum number of guest PFNs to submit in a single import ioctl.
const IMPORT_CHUNK_PAGES: usize = 256;

/// Guest physical address of the page used to hold the BSP's VMSA.
///
/// mshv requires the initial VP register state for an isolated guest to be
/// established via an imported VMSA page (page type `VMSA`) rather than through
/// `SetVpRegisters` (which the hypervisor rejects for a launched SNP VP). We
/// place the VMSA at `0xff000`, which falls in the legacy reserved region just
/// below 1 MiB (the loader marks `[0xe0000, 0x100000)` as non-usable RAM in the
/// guest e820 map, so the guest will not clobber it), mirroring the VP-context
/// location used by the IGVM/cloud-hypervisor boot path.
const VMSA_GPA: u64 = 0x0000_0000_000f_f000;

/// Parses a `u64` written in decimal or `0x`-prefixed hexadecimal.
fn parse_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse::<u64>().ok(),
    }
}

impl virt::FinalizeInitialPageImports for MshvPartition {
    type Error = Error;

    fn finalize_initial_page_imports(
        &self,
        pages: &[virt::InitialPageImport],
    ) -> Result<(), Error> {
        self.inner.snp_launch_initial_pages(pages)
    }
}

impl MshvPartitionInner {
    fn snp_launch_initial_pages(&self, pages: &[virt::InitialPageImport]) -> Result<(), Error> {
        {
            let mut state = self.snp_launch_state.lock();
            match *state {
                SnpLaunchState::NotStarted => *state = SnpLaunchState::Started,
                SnpLaunchState::Started => return Err(ErrorInner::SnpLaunchInProgress.into()),
                SnpLaunchState::Finished => return Ok(()),
                SnpLaunchState::Failed => return Err(ErrorInner::SnpLaunchFailed.into()),
            }
        }

        tracing::info!(page_ranges = pages.len(), "starting SNP launch (mshv)");
        match self.snp_launch_initial_pages_inner(pages) {
            Ok(()) => {
                *self.snp_launch_state.lock() = SnpLaunchState::Finished;
                tracing::info!("finished SNP launch (mshv)");
                Ok(())
            }
            Err(err) => {
                *self.snp_launch_state.lock() = SnpLaunchState::Failed;
                tracing::error!(
                    error = &err as &dyn std::error::Error,
                    "failed SNP launch (mshv)"
                );
                Err(err)
            }
        }
    }

    fn snp_launch_initial_pages_inner(
        &self,
        pages: &[virt::InitialPageImport],
    ) -> Result<(), Error> {
        // Two boot paths produce the page list:
        //
        //  * IGVM direct boot: the IGVM loader has already written every page's
        //    content into guest memory, including the BSP VMSA (imported as a
        //    `VpContext` page), the page tables (with the C-bit already set on
        //    private mappings), and the CPUID/secrets pages. We import exactly
        //    those pages and bind the file-provided VMSA. This preserves the
        //    guest's known-good boot environment.
        //
        //  * Linux direct boot: there is no VMSA in the page list, so we
        //    synthesize one from the BSP register state stashed by the generic
        //    dispatch, accept all of guest RAM (rustics has no bootshim that can
        //    accept memory itself), patch the C-bit into the boot page tables,
        //    and write the CPUID page.
        let igvm_boot = pages
            .iter()
            .any(|p| p.acceptance == BootPageAcceptance::VpContext);

        let (pages, vmsa_gpa) = if igvm_boot {
            // Drop any stashed BSP regs; the VMSA comes from the file.
            let _ = self.pending_bsp_regs.lock().take();

            let mut pages = pages.to_vec();
            pages.sort_by_key(|p| p.range.start());
            let vmsa_gpa = pages
                .iter()
                .find(|p| p.acceptance == BootPageAcceptance::VpContext)
                .expect("vp context present")
                .range
                .start();

            for page in &pages {
                tracing::info!(range = %page.range, acceptance = ?page.acceptance, tag = %page.tag, "SNP import page (igvm)");
            }
            (pages, vmsa_gpa)
        } else {
            // Build the BSP's VMSA from the boot register state stashed by the
            // generic dispatch (mshv rejects SetVpRegisters for a launched SNP
            // VP; the initial state must instead be imported as a VMSA page and
            // bound to the VP via the SEV_CONTROL register).
            let regs = self
                .pending_bsp_regs
                .lock()
                .take()
                .ok_or(ErrorInner::SnpMissingBspRegs)?;
            let vmsa = build_snp_vmsa(&regs);

            // Accept all of guest RAM, because rustics has no bootshim/boot mode
            // that can accept memory itself (mirrors the KVM "RAM hack").
            let ram_ranges: Vec<MemoryRange> =
                self.mem_layout.ram().iter().map(|r| r.range).collect();

            // Reserve the VMSA page as a VP-context import so that the RAM hack
            // carves it out of the normal page import and it is imported as a
            // VMSA page instead.
            let mut input_pages = pages.to_vec();
            input_pages.push(virt::InitialPageImport {
                range: MemoryRange::new(VMSA_GPA..VMSA_GPA + HV_PAGE_SIZE),
                visibility: virt::PageVisibility::Exclusive,
                acceptance: BootPageAcceptance::VpContext,
                tag: "mshv-snp-vmsa".into(),
            });

            let mut pages = pages_with_ram_hack(&input_pages, &ram_ranges);
            // Import pages in ascending GPA order for a deterministic measurement.
            pages.sort_by_key(|p| p.range.start());

            for ram in &ram_ranges {
                tracing::info!(range = %ram, "SNP guest RAM range");
            }
            for page in &pages {
                tracing::info!(range = %page.range, acceptance = ?page.acceptance, tag = %page.tag, "SNP import page");
            }

            // -- Phase 1: populate and inspect guest memory --
            //
            // All host accesses to guest RAM (writing the CPUID page, patching
            // the C-bit into the boot page tables, and zero-page detection) must
            // happen BEFORE the partition is secured and its RAM mapped: the
            // kernel maps an encrypted partition's pages as exclusive to the
            // guest, after which the host can no longer read or write them.
            let c_bit = self.snp_c_bit()?;
            for page in &pages {
                if page.acceptance == BootPageAcceptance::CpuidPage {
                    let cpuid_page = self.build_snp_cpuid_page()?;
                    self.gm
                        .write_at(page.range.start(), cpuid_page.as_bytes())
                        .map_err(ErrorInner::SnpGuestMemory)?;
                }
                if page.acceptance == BootPageAcceptance::VpContext {
                    let mut buf = [0u8; HV_PAGE_SIZE as usize];
                    buf[..size_of::<SevVmsa>()].copy_from_slice(vmsa.as_bytes());
                    self.gm
                        .write_at(page.range.start(), &buf)
                        .map_err(ErrorInner::SnpGuestMemory)?;
                }
                if page.tag == "linux-pagetables" {
                    self.set_snp_c_bit_in_page_tables(page.range, c_bit)?;
                }
            }

            (pages, VMSA_GPA)
        };

        // Precompute the full import plan (page type per guest PFN) while guest
        // memory is still host-accessible. Pages are visited in ascending GPA
        // order, so the resulting plan is too.
        let mut plan: Vec<(u8, u64)> = Vec::new();
        for page in &pages {
            let Some(base_type) = snp_isolated_page_type(page.acceptance)? else {
                // Shared pages are not imported; they stay host-accessible.
                continue;
            };
            let mut gpa = page.range.start();
            while gpa < page.range.end() {
                let page_type = if base_type == PAGE_TYPE_NORMAL && self.page_is_zero(gpa)? {
                    PAGE_TYPE_ZERO
                } else {
                    base_type
                };
                plan.push((page_type, gpa / HV_PAGE_SIZE));
                gpa += HV_PAGE_SIZE;
            }
        }

        // -- Phase 2: secure the partition and map its RAM --
        //
        // Transition the partition to the secure isolation state (the
        // equivalent of cloud-hypervisor's `sev_snp_init`). This must happen
        // after VP creation but before mapping guest RAM: an insecure partition
        // still has host SLAT access, so the encrypted map is rejected with
        // HV_STATUS_ACCESS_DENIED. Securing makes the subsequently mapped pages
        // exclusive to the guest.
        super::set_partition_property_typed(
            &self.vmfd,
            hvdef::HvPartitionPropertyCode::IsolationState.0,
            mshv_bindings::hv_partition_isolation_state_HV_PARTITION_ISOLATION_SECURE as u64,
        )?;

        // Now perform the deferred guest-RAM maps (see `map_range`).
        {
            let state = self.memory.lock();
            for region in state.ranges.iter().flatten() {
                self.vmfd
                    .map_user_memory(*region)
                    .map_err(|e| ErrorInner::SnpMapGuestMemory(e.into()))?;
            }
        }

        // -- Phase 3: import (measure) the pages and complete the launch --
        //
        // Batch consecutive PFNs of the same page type into a single import
        // ioctl.
        let mut cur_type: Option<u8> = None;
        let mut cur_pfns: Vec<u64> = Vec::new();
        for (page_type, pfn) in plan {
            if cur_type != Some(page_type) || cur_pfns.len() >= IMPORT_CHUNK_PAGES {
                if let Some(t) = cur_type {
                    self.import_isolated_pages(t, &cur_pfns)?;
                    cur_pfns.clear();
                }
                cur_type = Some(page_type);
            }
            cur_pfns.push(pfn);
        }
        if let Some(t) = cur_type {
            self.import_isolated_pages(t, &cur_pfns)?;
        }

        self.complete_isolated_import()?;

        // Bind the imported VMSA to the BSP via the SEV_CONTROL register. This
        // is how mshv associates a VP with its (encrypted) VMSA page; it
        // replaces the SetVpRegisters call that the hypervisor rejects for a
        // launched SNP VP.
        let sev_control = mshv_bindings::snp::get_sev_control_register(vmsa_gpa / HV_PAGE_SIZE);
        let assoc = HvRegisterAssoc {
            name: HvX64RegisterName::SevControl.into(),
            pad: [0; 3],
            value: hvdef::HvRegisterValue::from(sev_control),
        };
        self.bsp_vcpufd
            .set_hvdef_regs(std::slice::from_ref(&assoc))
            .map_err(ErrorInner::Register)?;
        tracing::info!(vmsa_gpa, sev_control, "bound SNP VMSA to BSP");

        Ok(())
    }

    /// Acquires host (hypervisor-partition) read/write access to a range of
    /// guest pages, so kernel offload backends (e.g. `vhost_vsock`) can reach
    /// the guest's virtqueues/buffers through the host mapping.
    ///
    /// The pages **must already be in the SHARED state** — MSHV rejects (EIO)
    /// an acquire on pages the guest still holds private. (Acquiring access does
    /// not bypass the RMP: private pages remain integrity-protected against host
    /// writes.) The GPAs are passed as page-aligned byte addresses.
    pub(crate) fn gain_host_access(&self, base_gpa: u64, page_count: usize) -> Result<(), Error> {
        let acquire_flags: u8 = (1u8 << mshv_bindings::MSHV_GPA_HOST_ACCESS_BIT_ACQUIRE)
            | (1u8 << mshv_bindings::MSHV_GPA_HOST_ACCESS_BIT_READABLE)
            | (1u8 << mshv_bindings::MSHV_GPA_HOST_ACCESS_BIT_WRITABLE);
        let mut done = 0usize;
        while done < page_count {
            let n = (page_count - done).min(IMPORT_CHUNK_PAGES);
            let start = base_gpa + (done as u64) * HV_PAGE_SIZE;
            let gpas: Vec<u64> = (0..n)
                .map(|i| start + (i as u64) * HV_PAGE_SIZE)
                .collect();
            let mut req = vec_with_array_field::<mshv_modify_gpa_host_access, u64>(n);
            req[0].page_count = n as u64;
            req[0].flags = acquire_flags;
            // SAFETY: allocated with a trailing array of `n` u64s.
            unsafe {
                let slice = req[0].guest_pfns.as_mut_slice(n);
                slice.copy_from_slice(&gpas);
            }
            self.vmfd
                .modify_gpa_host_access(&req[0])
                .map_err(|e| ErrorInner::ModifyGpaHostAccess(e.into()))?;
            done += n;
        }
        Ok(())
    }

    /// Lazily (and once) acquires host access to the guest's shared-page pool.
    ///
    /// Called from the run loop on the first SEV VMGEXIT intercept: by then the
    /// guest has shared its pool (via offloaded GHCB-MSR PSC during early mm
    /// setup) but no device queue has started yet, so it is the correct moment
    /// to make the shared pages host-accessible. The pool's base/size default to
    /// the rustics layout and can be overridden via `OPENVMM_SNP_SHARED_BASE` /
    /// `OPENVMM_SNP_SHARED_PAGES` for other guests.
    pub(crate) fn acquire_shared_host_access_once(&self) {
        use std::sync::atomic::Ordering;
        if self
            .shared_host_access_acquired
            .swap(true, Ordering::SeqCst)
        {
            return;
        }
        // Default matches the rustics SNP layout (`SNP_SHARED_BASE` in
        // crates/ghcb): a low, fixed carve-out so small SNP guests boot.
        // Must be kept in sync with that constant; override for other
        // guests via `OPENVMM_SNP_SHARED_BASE`.
        let base = std::env::var("OPENVMM_SNP_SHARED_BASE")
            .ok()
            .and_then(|s| parse_u64(&s))
            .unwrap_or(0x120_0000);
        let pages = std::env::var("OPENVMM_SNP_SHARED_PAGES")
            .ok()
            .and_then(|s| parse_u64(&s))
            .unwrap_or(512) as usize;
        match self.gain_host_access(base, pages) {
            Ok(()) => tracing::info!(
                base_gpa = base,
                pages,
                "acquired host access to guest shared-page pool"
            ),
            Err(err) => tracing::error!(
                error = &err as &dyn std::error::Error,
                base_gpa = base,
                pages,
                "failed to acquire host access to guest shared-page pool (vhost offload may not work)"
            ),
        }
    }

    fn page_is_zero(&self, gpa: u64) -> Result<bool, Error> {
        let mut buf = [0u8; HV_PAGE_SIZE as usize];
        self.gm
            .read_at(gpa, &mut buf)
            .map_err(ErrorInner::SnpGuestMemory)?;
        Ok(buf.iter().all(|&b| b == 0))
    }

    /// Reads the guest C-bit (encryption bit) position from CPUID 0x8000001F.
    fn snp_c_bit(&self) -> Result<u8, Error> {
        let vals = self
            .bsp_vcpufd
            .get_cpuid_values(0x8000_001f, 0, 0, 0)
            .map_err(|e| ErrorInner::SnpCpuid(e.into()))?;
        Ok((vals[1] & 0x3f) as u8)
    }

    fn build_snp_cpuid_page(&self) -> Result<HvPspCpuidPage, Error> {
        let mut page = HvPspCpuidPage::new_zeroed();
        let leaves = loader::cpuid::SNP_REQUIRED_CPUID_LEAF_LIST_UEFI;
        if leaves.len() > x86defs::snp::HV_PSP_CPUID_LEAF_COUNT_MAX {
            return Err(ErrorInner::TooManySnpCpuidEntries(leaves.len()).into());
        }
        for (i, leaf) in leaves.iter().enumerate() {
            let vals = self
                .bsp_vcpufd
                .get_cpuid_values(leaf.eax, leaf.ecx, 0, 0)
                .map_err(|e| ErrorInner::SnpCpuid(e.into()))?;
            page.cpuid_leaf_info[i] = HvPspCpuidLeaf {
                eax_in: leaf.eax,
                ecx_in: leaf.ecx,
                xfem_in: 0,
                xss_in: 0,
                eax_out: vals[0],
                ebx_out: vals[1],
                ecx_out: vals[2],
                edx_out: vals[3],
                reserved_z: 0,
            };
        }
        page.count = leaves.len() as u32;
        Ok(page)
    }

    fn set_snp_c_bit_in_page_tables(
        &self,
        range: MemoryRange,
        c_bit: u8,
    ) -> Result<(), Error> {
        let mut buf = vec![0u8; range.len() as usize];
        self.gm
            .read_at(range.start(), &mut buf)
            .map_err(ErrorInner::SnpGuestMemory)?;
        let c_bit_mask = 1u64 << c_bit;
        for entry in buf.chunks_exact_mut(size_of::<u64>()) {
            let mut value = u64::from_le_bytes(entry.try_into().unwrap());
            if value & 1 != 0 {
                value |= c_bit_mask;
                entry.copy_from_slice(&value.to_le_bytes());
            }
        }
        self.gm
            .write_at(range.start(), &buf)
            .map_err(ErrorInner::SnpGuestMemory)?;
        Ok(())
    }

    fn import_isolated_pages(&self, page_type: u8, pfns: &[u64]) -> Result<(), Error> {
        if pfns.is_empty() {
            return Ok(());
        }
        let mut isolated = vec_with_array_field::<mshv_import_isolated_pages, u64>(pfns.len());
        isolated[0].page_type = page_type;
        isolated[0].page_count = pfns.len() as u64;
        // SAFETY: `isolated[0]` was allocated with a trailing array of
        // `pfns.len()` u64 entries; reinterpreting that trailing array with the
        // same length is valid.
        unsafe {
            let slice = isolated[0].guest_pfns.as_mut_slice(pfns.len());
            slice.copy_from_slice(pfns);
        }
        self.vmfd
            .import_isolated_pages(&isolated[0])
            .map_err(|e| ErrorInner::ImportIsolatedPages(e.into()))?;
        Ok(())
    }

    fn complete_isolated_import(&self) -> Result<(), Error> {
        let mut data = mshv_complete_isolated_import::default();
        // Writing scalar fields of a union does not require `unsafe`.
        data.import_data.psp_parameters.id_block.policy =
            mshv_bindings::snp::get_default_snp_guest_policy();
        // Disable ID-block verification for bring-up; the launch is still
        // measured and attestable, just without a signed ID block.
        data.import_data.psp_parameters.id_block_enabled = 0;
        data.import_data.psp_parameters.author_key_enabled = 0;
        self.vmfd
            .complete_isolated_import(&data)
            .map_err(|e| ErrorInner::CompleteIsolatedImport(e.into()))?;
        Ok(())
    }
}

/// Maps a boot page acceptance to an MSHV isolated page type. `None` means the
/// page should not be imported (shared pages remain host-accessible).
fn snp_isolated_page_type(acceptance: BootPageAcceptance) -> Result<Option<u8>, Error> {
    Ok(match acceptance {
        BootPageAcceptance::Exclusive => Some(PAGE_TYPE_NORMAL),
        BootPageAcceptance::ExclusiveUnmeasured => Some(PAGE_TYPE_UNMEASURED),
        BootPageAcceptance::VpContext => Some(PAGE_TYPE_VMSA),
        BootPageAcceptance::SecretsPage => Some(PAGE_TYPE_SECRETS),
        BootPageAcceptance::CpuidPage => Some(PAGE_TYPE_CPUID),
        BootPageAcceptance::Shared => None,
        BootPageAcceptance::CpuidExtendedStatePage | BootPageAcceptance::ErrorPage => {
            return Err(ErrorInner::UnsupportedSnpPageAcceptance(acceptance).into());
        }
    })
}

/// Returns `pages` augmented with `Exclusive` imports covering any guest RAM not
/// already covered by an import. Mirrors the KVM "RAM hack" used to boot guests
/// that cannot accept their own memory.
fn pages_with_ram_hack(
    pages: &[virt::InitialPageImport],
    ram_ranges: &[MemoryRange],
) -> Vec<virt::InitialPageImport> {
    let mut pages = pages.to_vec();
    let mut imported: Vec<MemoryRange> = pages.iter().map(|p| p.range).collect();
    imported.sort_by_key(|r| (r.start(), r.end()));

    for ram in ram_ranges {
        let mut cursor = ram.start();
        for range in &imported {
            let start = range.start().max(ram.start());
            let end = range.end().min(ram.end());
            if start >= end {
                continue;
            }
            if cursor < start {
                pages.push(ram_hack_page(MemoryRange::new(cursor..start)));
            }
            cursor = cursor.max(end);
        }
        if cursor < ram.end() {
            pages.push(ram_hack_page(MemoryRange::new(cursor..ram.end())));
        }
    }
    pages
}

fn ram_hack_page(range: MemoryRange) -> virt::InitialPageImport {
    virt::InitialPageImport {
        range,
        visibility: virt::PageVisibility::Exclusive,
        acceptance: BootPageAcceptance::Exclusive,
        tag: "mshv-snp-ram-hack".into(),
    }
}

/// Sets a typed register-state value onto a VP directly through its `VcpuFd`,
/// mirroring `MshvProcessor::set_register_state` but usable from the partition
/// (which only holds the BSP's `VcpuFd`).
#[allow(dead_code)]
fn set_vcpu_register_state<T, const N: usize>(
    vcpufd: &mshv_ioctls::VcpuFd,
    regs: &T,
) -> Result<(), Error>
where
    T: HvRegisterState<HvX64RegisterName, N>,
{
    let mut assoc = regs.names().map(|name| HvRegisterAssoc {
        name: name.into(),
        pad: [0; 3],
        value: FromZeros::new_zeroed(),
    });
    regs.get_values(assoc.iter_mut().map(|a| &mut a.value));
    vcpufd
        .set_hvdef_regs(&assoc[..])
        .map_err(ErrorInner::Register)?;
    Ok(())
}

/// Builds the BSP VMSA from the loader-provided boot register state, applying
/// the SEV reset/boilerplate fields required for a valid SNP VMSA. Mirrors the
/// IGVM VP-context builder (`vp_context_builder/snp.rs`) and rustics' own
/// `igvmgen` VMSA, which is known to boot rustics on this host.
fn build_snp_vmsa(regs: &virt::vp::Registers) -> SevVmsa {
    // The VMSA segment "attrib" field uses the compact AMD format where the
    // high attributes (avl/l/db/g) live in bits[11:8]; `vp::SegmentRegister`
    // (like the IGVM importer) carries them in bits[15:12], so shift them down.
    let seg = |s: &virt::x86::SegmentRegister| -> SevSelector {
        SevSelector {
            selector: s.selector,
            attrib: (s.attributes & 0xFF) | ((s.attributes >> 4) & 0xF00),
            limit: s.limit,
            base: s.base,
        }
    };
    let table = |t: &virt::x86::TableRegister| -> SevSelector {
        SevSelector {
            selector: 0,
            attrib: 0,
            limit: t.limit as u32,
            base: t.base,
        }
    };

    let mut vmsa: SevVmsa = FromZeros::new_zeroed();

    vmsa.es = seg(&regs.es);
    vmsa.cs = seg(&regs.cs);
    vmsa.ss = seg(&regs.ss);
    vmsa.ds = seg(&regs.ds);
    vmsa.fs = seg(&regs.fs);
    vmsa.gs = seg(&regs.gs);
    vmsa.tr = seg(&regs.tr);
    vmsa.ldtr = seg(&regs.ldtr);
    vmsa.gdtr = table(&regs.gdtr);
    vmsa.idtr = table(&regs.idtr);

    vmsa.cr0 = regs.cr0;
    vmsa.cr2 = regs.cr2;
    vmsa.cr3 = regs.cr3;
    vmsa.cr4 = regs.cr4;
    // All SEV guests require EFER.SVME for the VMSA to be valid.
    vmsa.efer = regs.efer | x86defs::X64_EFER_SVME;

    vmsa.rflags = regs.rflags;
    // Enter at the loader-provided entry point (the kernel's ELF entry,
    // `start64`). rustics' `start64` is a #VC-free 64-bit bootstrap (it only
    // touches non-intercepted MSRs and sets up paging from the loader-provided
    // tables) and installs its #VC handler before issuing any intercepted
    // instruction, so it is safe to enter directly under SEV-SNP. An explicit
    // entry can still be forced via env for iteration.
    let snp_rip = std::env::var("OPENVMM_SNP_RIP")
        .ok()
        .and_then(|s| parse_u64(&s))
        .unwrap_or(regs.rip);
    vmsa.rip = snp_rip;
    vmsa.rsp = regs.rsp;
    vmsa.rbp = regs.rbp;
    vmsa.rax = regs.rax;
    vmsa.rbx = regs.rbx;
    vmsa.rcx = regs.rcx;
    vmsa.rdx = regs.rdx;
    vmsa.rsi = regs.rsi;
    vmsa.rdi = regs.rdi;
    vmsa.r8 = regs.r8;
    vmsa.r9 = regs.r9;
    vmsa.r10 = regs.r10;
    vmsa.r11 = regs.r11;
    vmsa.r12 = regs.r12;
    vmsa.r13 = regs.r13;
    vmsa.r14 = regs.r14;
    vmsa.r15 = regs.r15;

    // SEV-SNP guest features: SNPActive (bit 0) and RestrictInjection (bit 3),
    // matching rustics' igvmgen VMSA. RestrictInjection routes interrupts via
    // the guest-registered `#HV` doorbell page (required for interrupt delivery
    // into the SNP guest on this platform).
    let sev_features = SevFeatures::new()
        .with_snp(true)
        .with_restrict_injection(true);
    vmsa.sev_features = sev_features;

    // x87/SSE reset state.
    vmsa.xcr0 = 1;
    vmsa.x87_fcw = 0x0040;
    vmsa.mxcsr = 0x1F80;

    tracing::info!(
        rip = vmsa.rip,
        loader_rip = regs.rip,
        rsp = vmsa.rsp,
        rsi = vmsa.rsi,
        cr0 = vmsa.cr0,
        cr3 = vmsa.cr3,
        cr4 = vmsa.cr4,
        efer = vmsa.efer,
        cs_attrib = vmsa.cs.attrib,
        cs_sel = vmsa.cs.selector,
        ds_attrib = vmsa.ds.attrib,
        sev_features = sev_features.into_bits(),
        "built SNP VMSA"
    );

    vmsa
}


/// Allocates a `Vec<T>` whose backing storage is large enough to hold a `T`
/// header followed by `count` trailing `F` elements (a C flexible-array
/// member). Only `v[0]` is a valid `T`; the remaining capacity backs the FAM.
/// This mirrors the helper rust-vmm and cloud-hypervisor use for ioctl structs
/// such as `mshv_import_isolated_pages`.
fn vec_with_array_field<T: Default, F>(count: usize) -> Vec<T> {
    let element_space = count * size_of::<F>();
    let vec_size_bytes = size_of::<T>() + element_space;
    let num_elements = vec_size_bytes.div_ceil(size_of::<T>());
    let mut v = Vec::with_capacity(num_elements);
    v.resize_with(num_elements, T::default);
    v
}
