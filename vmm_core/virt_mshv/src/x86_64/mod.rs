// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! x86_64-specific implementation of the mshv hypervisor backend.

mod vm_state;
mod vp_state;
mod snp;

use crate::Error;
use crate::ErrorInner;
use crate::KernelError;
use crate::LinuxMshv;
use crate::MshvPartition;
use crate::MshvPartitionInner;
use crate::MshvProcessor;
use crate::MshvProcessorBinder;
use crate::MshvProtoPartition;
use crate::MshvVpRunner;
use crate::VcpuFdExt;
use crate::common_synthetic_features;
use crate::create_vm_with_retry;

use guestmem::DoorbellRegistration;
use guestmem::GuestMemory;
use hv1_hypercall::X64RegisterIo;
use hvdef::HvDeliverabilityNotificationsRegister;
use hvdef::HvMessage;
use hvdef::HvMessageType;
use hvdef::HvPartitionPropertyCode;
use hvdef::HvProcessorVendor;
use hvdef::HvX64RegisterName;
use hvdef::HvX64RegisterPage;
use hvdef::Vtl;
use hvdef::hypercall::HvRegisterAssoc;
use mshv_ioctls::InterruptRequest;
use mshv_ioctls::VcpuFd;
use mshv_ioctls::VmFd;
use std::os::unix::io::AsRawFd;
use pal::unix::pthread::Pthread;
use parking_lot::Mutex;
use pci_core::msi::SignalMsi;
use std::sync::Arc;
use virt::Hv1;
use virt::PartitionAccessState;
use virt::PartitionConfig;
use virt::ProtoPartition;
use virt::ProtoPartitionConfig;
use virt::VpHaltReason;
use virt::VpIndex;
use virt::io::CpuIo;
use virt::irqcon::MsiRequest;
use virt::state::StateElement as _;
use virt::x86::apic_software_device::ApicSoftwareDevice;
use virt::x86::apic_software_device::ApicSoftwareDevices;
use virt_support_x86emu::emulate::EmuTranslateError;
use virt_support_x86emu::emulate::EmuTranslateResult;
use virt_support_x86emu::emulate::EmulatorSupport;
use virt_support_x86emu::emulate::TranslateGvaSupport;
use virt_support_x86emu::emulate::TranslateMode;
use virt_support_x86emu::emulate::emulate_translate_gva;
use virt_support_x86emu::translate::TranslationRegisters;
use vmcore::reference_time::ReferenceTimeSource;
use x86defs::RFlags;
use x86defs::SegmentRegister;

/// Sets a partition property using the typed `MSHV_SET_PARTITION_PROPERTY`
/// ioctl rather than the generic `MSHV_ROOT_HVCALL` hypercall that
/// [`mshv_ioctls::VmFd::set_partition_property`] uses.
///
/// For a SEV-SNP partition this matters: the kernel mshv driver only records
/// the partition's isolation state (so that it releases host SLAT access to
/// guest RAM before mapping it) when the isolation policy is set through this
/// typed ioctl. Setting it via the generic root-hypercall path bypasses the
/// driver's bookkeeping, leaving the partition unmarked as encrypted, and
/// guest-RAM mapping then fails with HV_STATUS_ACCESS_DENIED. cloud-hypervisor
/// uses this typed ioctl.
pub(crate) fn set_partition_property_typed(
    vmfd: &VmFd,
    code: u32,
    value: u64,
) -> Result<(), Error> {
    let property = mshv_bindings::mshv_partition_property {
        property_code: code.into(),
        property_value: value,
    };
    // SAFETY: passing a valid pointer to a correctly sized property struct to
    // the typed MSHV_SET_PARTITION_PROPERTY ioctl on the partition fd.
    let ret = unsafe {
        libc::ioctl(
            vmfd.as_raw_fd(),
            mshv_ioctls::MSHV_SET_PARTITION_PROPERTY() as _,
            &property,
        )
    };
    if ret == 0 {
        Ok(())
    } else {
        Err(ErrorInner::SetPartitionProperty(KernelError::Kernel(std::io::Error::last_os_error()))
            .into())
    }
}

impl virt::Hypervisor for LinuxMshv {
    type ProtoPartition<'a> = MshvProtoPartition<'a>;
    type Partition = MshvPartition;
    type Error = Error;

    fn platform_info(&self) -> virt::PlatformInfo {
        virt::PlatformInfo {}
    }

    fn new_partition<'a>(
        &mut self,
        config: ProtoPartitionConfig<'a>,
    ) -> Result<MshvProtoPartition<'a>, Self::Error> {
        // Only SEV-SNP isolation is supported on this backend; reject other
        // isolation types (VBS/TDX/CCA).
        let snp = match config.isolation {
            virt::IsolationType::None => false,
            virt::IsolationType::Snp => true,
            _ => return Err(ErrorInner::IsolationNotSupported.into()),
        };

        // Build partition creation flags. LAPIC is always enabled (the
        // hypervisor emulates the local APIC). X2APIC is only enabled when
        // the topology requests it.
        //
        // For a SEV-SNP partition we deliberately avoid the v2
        // `CPU_AND_XSAVE_FEATURES` creation path and instead create the
        // partition with the v1 field set only (`pt_flags`/`pt_isolation`),
        // exactly as cloud-hypervisor does. The kernel only treats a partition
        // as encrypted (and thus releases host access before mapping guest RAM)
        // when it recognizes the SNP isolation type during partition creation;
        // matching the proven cloud-hypervisor create path avoids a guest-RAM
        // map failure (HV_STATUS_ACCESS_DENIED).
        let mut pt_flags: u64 =
            1 << mshv_bindings::MSHV_PT_BIT_LAPIC | 1 << mshv_bindings::MSHV_PT_BIT_GPA_SUPER_PAGES;

        if !snp {
            pt_flags |= 1 << mshv_bindings::MSHV_PT_BIT_CPU_AND_XSAVE_FEATURES;
        }

        match config.processor_topology.apic_mode() {
            vm_topology::processor::x86::ApicMode::X2ApicSupported
            | vm_topology::processor::x86::ApicMode::X2ApicEnabled => {
                pt_flags |= 1 << mshv_bindings::MSHV_PT_BIT_X2APIC;
            }
            vm_topology::processor::x86::ApicMode::XApic => {}
        }

        if config.processor_topology.smt_enabled() {
            pt_flags |= 1 << mshv_bindings::MSHV_PT_BIT_SMT_ENABLED_GUEST;
        }

        // cloud-hypervisor always creates its SNP partition with X2APIC set
        // (pt_flags = LAPIC | X2APIC | GPA_SUPER_PAGES). Match that exactly for
        // the SNP path regardless of the requested APIC mode.
        if snp {
            pt_flags |= 1 << mshv_bindings::MSHV_PT_BIT_X2APIC;
        }

        let create_args = if snp {
            mshv_bindings::mshv_create_partition_v2 {
                pt_flags,
                pt_isolation: mshv_bindings::MSHV_PT_ISOLATION_SNP as u64,
                ..Default::default()
            }
        } else {
            mshv_bindings::mshv_create_partition_v2 {
                pt_flags,
                pt_isolation: mshv_bindings::MSHV_PT_ISOLATION_NONE as u64,
                pt_num_cpu_fbanks: mshv_bindings::MSHV_NUM_CPU_FEATURES_BANKS as u16,
                pt_cpu_fbanks: [
                    !u64::from(supported_processor_features()),
                    !u64::from(supported_processor_features1()),
                ],
                pt_disabled_xsave: !u64::from(supported_xsave_features()),
                ..Default::default()
            }
        };

        // For an SNP partition, `pt_isolation` is set to SNP in `create_args`
        // above. The isolation-policy and VMGEXIT-offload properties are set
        // after partition initialization below (the hypervisor rejects them in
        // the pre-initialized partition state).
        let vmfd = create_vm_with_retry(&self.mshv, &create_args)?;

        // Set synthetic processor features before initialization when the
        // guest interface is configured. cloud-hypervisor sets these
        // unconditionally for an SNP partition (it is an "early" property that
        // must be set between creation and initialization), so do the same for
        // the SNP path even when no guest hv interface is configured.
        if config.hv_config.is_some() || snp {
            let synthetic_features = if snp {
                // Match cloud-hypervisor's exact synthetic processor feature
                // set for an SNP partition. The hypervisor rejects the broader
                // openvmm default set ("property value out of range") when set
                // as the early pre-initialization property on this partition.
                hvdef::HvPartitionSyntheticProcessorFeatures::new()
                    .with_hypervisor_present(true)
                    .with_hv1(true)
                    .with_access_partition_reference_counter(true)
                    .with_access_synic_regs(true)
                    .with_access_synthetic_timer_regs(true)
                    .with_access_partition_reference_tsc(true)
                    .with_access_frequency_regs(true)
                    .with_access_intr_ctrl_regs(true)
                    .with_access_vp_index(true)
                    .with_access_hypercall_regs(true)
                    .with_access_guest_idle_reg(true)
                    .with_tb_flush_hypercalls(true)
                    .with_synthetic_cluster_ipi(true)
                    .with_direct_synthetic_timers(true)
            } else {
                common_synthetic_features()
                    .with_access_partition_reference_tsc(true)
                    .with_access_guest_idle_reg(true)
                    .with_access_frequency_regs(true)
                    .with_enable_extended_gva_ranges_for_flush_virtual_address_list(true)
            };

            vmfd.set_partition_property(
                HvPartitionPropertyCode::SyntheticProcFeatures.0,
                u64::from(synthetic_features),
            )
            .map_err(|e| ErrorInner::SetPartitionProperty(e.into()))?;
        }

        vmfd.initialize()
            .map_err(|e| ErrorInner::CreateVMInitFailed(e.into()))?;

        // Set additional partition properties for a SEV-SNP partition: the
        // isolation (guest) policy and the set of VMGEXIT operations the
        // hypervisor handles on the guest's behalf. This mirrors what
        // cloud-hypervisor does for an MSHV SNP partition. These must be set
        // AFTER partition initialization (the hypervisor returns
        // HV_STATUS_INVALID_PARTITION_STATE if they are set on a pre-initialized
        // partition).
        //
        // These are set via the typed `MSHV_SET_PARTITION_PROPERTY` ioctl
        // (see `set_partition_property_typed`): the kernel mshv driver only
        // marks the partition as encrypted - and thus releases host access to
        // guest RAM before mapping it - when the isolation policy is set
        // through that typed ioctl. Using the generic root-hypercall path
        // leaves the partition unmarked and guest-RAM mapping fails with
        // HV_STATUS_ACCESS_DENIED.
        if snp {
        let snp_policy = mshv_bindings::snp::get_default_snp_guest_policy();
        let vmgexit_offloads = mshv_bindings::snp::get_default_vmgexit_offload_features();
        // SAFETY: reading the `as_uint64` field of these C unions, which is
        // always valid (the unions are plain POD with a u64 view).
        let (snp_policy, vmgexit_offloads) =
            unsafe { (snp_policy.as_uint64, vmgexit_offloads.as_uint64) };
        set_partition_property_typed(
            &vmfd,
            HvPartitionPropertyCode::IsolationPolicy.0,
            snp_policy,
        )?;
        set_partition_property_typed(
            &vmfd,
            HvPartitionPropertyCode::SevVmgexitOffloads.0,
            vmgexit_offloads,
        )?;

        // Match cloud-hypervisor's remaining post-init partition properties for
        // an SNP partition: ignore writes / read-zero for unimplemented MSRs,
        // and create a time-frozen partition. Set via the typed ioctl.
        set_partition_property_typed(
            &vmfd,
            HvPartitionPropertyCode::UnimplementedMsrAction.0,
            mshv_bindings::hv_unimplemented_msr_action_HV_UNIMPLEMENTED_MSR_ACTION_IGNORE_WRITE_READ_ZERO
                as u64,
        )?;
        set_partition_property_typed(&vmfd, HvPartitionPropertyCode::TimeFreeze.0, 1)?;
        }

        // Tell the hypervisor how many VPs are in each socket. For an SNP
        // partition use the typed ioctl (matching cloud-hypervisor); issuing a
        // raw SET_PARTITION_PROPERTY hypercall here bypasses the kernel mshv
        // driver's bookkeeping for the encrypted partition.
        if snp {
            set_partition_property_typed(
                &vmfd,
                HvPartitionPropertyCode::ProcessorsPerSocket.0,
                config.processor_topology.reserved_vps_per_socket() as u64,
            )?;
        } else {
            vmfd.set_partition_property(
                HvPartitionPropertyCode::ProcessorsPerSocket.0,
                config.processor_topology.reserved_vps_per_socket() as u64,
            )
            .map_err(|e| ErrorInner::SetPartitionProperty(e.into()))?;
        }

        MshvProtoPartition::new(config, vmfd)
    }
}

impl MshvProtoPartition<'_> {
    /// Build partition capabilities from partition properties instead of
    /// CPUID.
    fn caps_from_properties(&self) -> Result<virt::x86::X86PartitionCapabilities, Error> {
        use virt::x86::X86PartitionCapabilities;
        use virt::x86::XsaveCapabilities;
        use x86defs::cpuid::Vendor;
        use x86defs::xsave::XSAVE_VARIABLE_OFFSET;

        let vendor_id = self
            .vmfd
            .get_partition_property(HvPartitionPropertyCode::ProcessorVendor.0)
            .map_err(|e| ErrorInner::GetPartitionProperty(e.into()))?;

        let vendor = match HvProcessorVendor(vendor_id as u32) {
            HvProcessorVendor::AMD => Vendor::AMD,
            HvProcessorVendor::INTEL => Vendor::INTEL,
            HvProcessorVendor::HYGON => Vendor::HYGON,
            v => return Err(ErrorInner::UnsupportedProcessorVendor(v).into()),
        };

        let xsave_states = self
            .vmfd
            .get_partition_property(HvPartitionPropertyCode::XsaveStates.0)
            .map_err(|e| ErrorInner::GetPartitionProperty(e.into()))?;

        let max_xsave_data_size = self
            .vmfd
            .get_partition_property(HvPartitionPropertyCode::MaxXsaveDataSize.0)
            .map_err(|e| ErrorInner::GetPartitionProperty(e.into()))?;

        let reset_rdx = {
            let mut assoc = [HvRegisterAssoc::from((HvX64RegisterName::Rdx, 0u64))];
            self.bsp
                .get_hvdef_regs(&mut assoc)
                .map_err(ErrorInner::Register)?;
            assoc[0].value.as_u64()
        };

        let x2apic = matches!(
            self.config.processor_topology.apic_mode(),
            vm_topology::processor::x86::ApicMode::X2ApicSupported
                | vm_topology::processor::x86::ApicMode::X2ApicEnabled
        );
        let x2apic_enabled = matches!(
            self.config.processor_topology.apic_mode(),
            vm_topology::processor::x86::ApicMode::X2ApicEnabled
        );

        Ok(X86PartitionCapabilities {
            vendor,
            hv1: self.config.hv_config.is_some(),
            hv1_reference_tsc_page: self.config.hv_config.is_some(),
            xsave: XsaveCapabilities {
                features: xsave_states,
                supervisor_features: 0,
                standard_len: XSAVE_VARIABLE_OFFSET as u32,
                compact_len: max_xsave_data_size as u32,
                feature_info: [Default::default(); 63],
            },
            x2apic,
            x2apic_enabled,
            reset_rdx,
            cet: false,
            cet_ss: false,
            sgx: false,
            tsc_aux: false,
            vtom: None,
            physical_address_width: self.max_physical_address_size(),
            can_freeze_time: false,
            xsaves_state_bv_broken: false,
            dr6_tsx_broken: false,
            nxe_forced_on: false,
        })
    }

    fn max_physical_address_size(&self) -> u8 {
        self.vmfd
            .get_partition_property(HvPartitionPropertyCode::PhysicalAddressWidth.0)
            .expect("failed to get physical address width") as u8
    }
}

impl ProtoPartition for MshvProtoPartition<'_> {
    type Partition = MshvPartition;
    type ProcessorBinder = MshvProcessorBinder;
    type Error = Error;

    fn max_physical_address_size(&self) -> u8 {
        self.max_physical_address_size()
    }

    fn build(
        self,
        config: PartitionConfig<'_>,
    ) -> Result<(Self::Partition, Vec<Self::ProcessorBinder>), Self::Error> {
        let cpuid = virt::CpuidLeafSet::new(config.cpuid.to_vec());

        // Apply CPUID overrides partition-wide.
        for leaf in cpuid.leaves().iter() {
            let input = hvdef::hypercall::RegisterInterceptResultCpuid {
                partition_id: 0,
                vp_index: hvdef::HV_ANY_VP,
                intercept_type: hvdef::hypercall::HvInterceptType::HvInterceptTypeX64Cpuid,
                parameters: hvdef::hypercall::HvRegisterX64CpuidResultParameters {
                    input: hvdef::hypercall::HvRegisterX64CpuidResultParametersInput {
                        eax: leaf.function,
                        ecx: leaf.index.unwrap_or(0),
                        subleaf_specific: u8::from(leaf.index.is_some()),
                        always_override: 1,
                        padding: 0,
                    },
                    result: hvdef::hypercall::HvRegisterX64CpuidResultParametersOutput {
                        eax: leaf.result[0],
                        eax_mask: leaf.mask[0],
                        ebx: leaf.result[1],
                        ebx_mask: leaf.mask[1],
                        ecx: leaf.result[2],
                        ecx_mask: leaf.mask[2],
                        edx: leaf.result[3],
                        edx_mask: leaf.mask[3],
                    },
                },
                _reserved: 0,
            };
            let mut args = mshv_bindings::mshv_root_hvcall {
                code: hvdef::HypercallCode::HvCallRegisterInterceptResult.0,
                in_sz: size_of_val(&input) as u16,
                in_ptr: std::ptr::addr_of!(input) as u64,
                ..Default::default()
            };
            self.vmfd
                .hvcall(&mut args)
                .map_err(|e| ErrorInner::RegisterCpuid(e.into()))?;
        }

        let caps = {
            let mut caps = match self.bsp.get_cpuid_values(0, 0, 0, 0) {
                Ok(_) => virt::PartitionCapabilities::from_cpuid(
                    self.config.processor_topology,
                    &mut |function, index| {
                        self.bsp
                            .get_cpuid_values(function, index, 0, 0)
                            .map_err(KernelError::from)
                            .expect("cpuid should not fail")
                    },
                )
                .map_err(ErrorInner::Capabilities)?,
                Err(_) => {
                    tracing::warn!(
                        "failed to query CPUID, falling back to partition properties, some features may be unavailable"
                    );
                    self.caps_from_properties()?
                }
            };
            caps.xsaves_state_bv_broken = true;
            caps.can_freeze_time = true;
            caps
        };

        let apic_id_map = self
            .config
            .processor_topology
            .vps_arch()
            .map(|vp| vp.apic_id)
            .collect();

        let inner = Arc::new(MshvPartitionInner {
            vmfd: self.vmfd,
            bsp_vcpufd: self.bsp,
            memory: Default::default(),
            gm: config.guest_memory.clone(),
            mem_layout: config.mem_layout.clone(),
            vps: self.vps,
            irq_routes: Default::default(),
            gsi_states: Mutex::new(Box::new(
                [crate::irqfd::GsiState::Unallocated; crate::irqfd::NUM_GSIS],
            )),
            caps,
            synic_ports: Default::default(),
            cpuid,
            software_devices: ApicSoftwareDevices::new(apic_id_map),
            isolation: self.config.isolation,
            snp_launch_state: Mutex::new(crate::SnpLaunchState::NotStarted),
            pending_bsp_regs: Mutex::new(None),
            // For an SNP partition `new_partition` set the TIME_FREEZE property
            // to 1 directly on the vmfd (matching cloud-hypervisor, which
            // creates the partition frozen). Reflect that in the tracked state
            // so the `thaw_time()` call on the first VP run actually unfreezes
            // the partition; otherwise the hypervisor never schedules the VP
            // and `MSHV_RUN_VP` blocks forever waiting to be kicked.
            time_frozen: Mutex::new(self.config.isolation.is_isolated()),
            shared_host_access_acquired: std::sync::atomic::AtomicBool::new(false),
        });

        let partition = MshvPartition {
            synic_ports: Arc::new(virt::synic::SynicPorts::new(inner.clone())),
            inner,
        };

        let vps = self
            .config
            .processor_topology
            .vps()
            .map(|vp| {
                // For an isolated (SEV-SNP) partition, eagerly create the AP
                // vCPUs now, during partition setup and before the initial-page
                // import is finalized. This mirrors cloud-hypervisor, which
                // creates all boot vCPUs before the SNP launch is finalized.
                // The hypervisor only wires up a vCPU's local-APIC emulation
                // when the vCPU is created before the launch completes; AP
                // vCPUs created lazily after the partition is running get no
                // APIC emulation, so their x2APIC MSR accesses are reflected to
                // the VMM as unhandled GHCB NAEs and triple-fault the AP.
                let vcpufd = if partition.inner.isolation.is_isolated() && !vp.vp_index.is_bsp() {
                    match partition
                        .inner
                        .vmfd
                        .create_vcpu(u8::try_from(vp.vp_index.index()).expect("validated above"))
                    {
                        Ok(fd) => Some(fd),
                        Err(e) => {
                            tracing::error!(
                                error = %e,
                                vp = vp.vp_index.index(),
                                "failed to pre-create SNP AP vCPU"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                MshvProcessorBinder {
                    partition: partition.inner.clone(),
                    vpindex: vp.vp_index,
                    vcpufd,
                }
            })
            .collect();

        Ok((partition, vps))
    }
}

// ---------------------------------------------------------------------------
// Partition trait impls
// ---------------------------------------------------------------------------

impl virt::Partition for MshvPartition {
    fn supports_reset(&self) -> Option<&dyn virt::ResetPartition<Error = Error>> {
        Some(self)
    }

    fn supports_initial_page_import_finalization(
        &self,
    ) -> Option<&dyn virt::FinalizeInitialPageImports<Error = Error>> {
        self.inner.isolation.is_isolated().then_some(self)
    }

    fn doorbell_registration(
        self: &Arc<Self>,
        _minimum_vtl: Vtl,
    ) -> Option<Arc<dyn DoorbellRegistration>> {
        Some(self.clone())
    }

    fn caps(&self) -> &virt::PartitionCapabilities {
        &self.inner.caps
    }

    fn request_msi(&self, _vtl: Vtl, request: MsiRequest) {
        self.inner.request_msi(request)
    }

    fn as_signal_msi(&self, _vtl: Vtl) -> Option<Arc<dyn SignalMsi>> {
        Some(self.inner.clone())
    }

    fn irqfd(&self) -> Option<Arc<dyn virt::irqfd::IrqFd>> {
        Some(Arc::new(crate::irqfd::MshvIrqFd::new(self.inner.clone())))
    }

    fn request_yield(&self, vp_index: VpIndex) {
        let vp = self.inner.vp(vp_index);
        if vp.needs_yield.request_yield() {
            let thread = vp.thread.read();
            if let Some(thread) = *thread {
                if thread != Pthread::current() {
                    thread
                        .signal(libc::SIGRTMIN())
                        .expect("thread cancel signal failed");
                }
            }
        }
    }
}

impl virt::X86Partition for MshvPartition {
    fn ioapic_routing(&self) -> Arc<dyn virt::irqcon::IoApicRouting> {
        self.inner.clone()
    }

    fn pulse_lint(&self, vp_index: VpIndex, vtl: Vtl, lint: u8) {
        // TODO
        tracelimit::warn_ratelimited!(?vp_index, ?vtl, lint, "ignored lint pulse");
    }
}

impl virt::ResetPartition for MshvPartition {
    type Error = Error;

    fn reset(&self) -> Result<(), Error> {
        use virt::x86::vm::AccessVmState;

        for irq in 0..virt::irqcon::IRQ_LINES as u8 {
            self.inner.irq_routes.set_irq_route(irq, None);
        }

        self.inner.freeze_time()?;

        let bsp_vp_info = &self.inner.vps[0].vp_info;
        self.access_state(Vtl::Vtl0)
            .reset_all(bsp_vp_info)
            .map_err(|e| ErrorInner::ResetState(Box::new(e)))?;

        Ok(())
    }
}

impl Hv1 for MshvPartition {
    type Error = Error;
    type Device = ApicSoftwareDevice;

    fn reference_time_source(&self) -> Option<ReferenceTimeSource> {
        Some(ReferenceTimeSource::from(self.inner.clone() as Arc<_>))
    }

    fn new_virtual_device(
        &self,
    ) -> Option<&dyn virt::DeviceBuilder<Device = Self::Device, Error = Self::Error>> {
        Some(self)
    }

    fn synic(&self) -> Arc<dyn vmcore::synic::SynicPortAccess> {
        self.synic_ports.clone()
    }
}

impl virt::DeviceBuilder for MshvPartition {
    fn build(&self, _vtl: Vtl, device_id: u64) -> Result<Self::Device, Self::Error> {
        Ok(self
            .inner
            .software_devices
            .new_device(self.inner.clone(), device_id)
            .map_err(ErrorInner::NewDevice)?)
    }
}

impl MshvPartitionInner {
    fn request_msi(&self, request: MsiRequest) {
        let (address, data) = request.as_x86();
        let control = request.hv_x86_interrupt_control();
        let mshv_req = InterruptRequest {
            interrupt_type: control.interrupt_type().0,
            apic_id: address.virt_destination().into(),
            vector: data.vector().into(),
            level_triggered: control.x86_level_triggered(),
            logical_destination_mode: control.x86_logical_destination_mode(),
            long_mode: false,
        };

        if let Err(err) = self.vmfd.request_virtual_interrupt(&mshv_req) {
            tracelimit::warn_ratelimited!(
                address = request.address,
                data = request.data,
                error = &err as &dyn std::error::Error,
                "failed to request msi"
            );
        }
    }
}

impl SignalMsi for MshvPartitionInner {
    fn signal_msi(&self, _devid: Option<u32>, address: u64, data: u32) {
        self.request_msi(MsiRequest { address, data });
    }
}

impl virt::irqcon::IoApicRouting for MshvPartitionInner {
    fn set_irq_route(&self, irq: u8, request: Option<MsiRequest>) {
        self.irq_routes.set_irq_route(irq, request)
    }

    fn assert_irq(&self, irq: u8) {
        self.irq_routes
            .assert_irq(irq, |request| self.request_msi(request))
    }
}

// ---------------------------------------------------------------------------
// Processor binding and run loop
// ---------------------------------------------------------------------------

impl virt::BindProcessor for MshvProcessorBinder {
    type Processor<'a>
        = MshvProcessor<'a>
    where
        Self: 'a;
    type Error = Error;

    fn bind(&mut self) -> Result<Self::Processor<'_>, Self::Error> {
        let inner = &self.partition.vps[self.vpindex.index() as usize];

        let vcpufd = if self.vpindex.is_bsp() {
            &self.partition.bsp_vcpufd
        } else {
            if self.vcpufd.is_none() {
                let vcpufd = self
                    .partition
                    .vmfd
                    .create_vcpu(u8::try_from(self.vpindex.index()).expect("validated above"))
                    .map_err(|e| ErrorInner::CreateVcpu(e.into()))?;
                self.vcpufd = Some(vcpufd);
            }
            self.vcpufd.as_ref().unwrap()
        };

        let reg_page_ptr = match vcpufd.get_vp_reg_page() {
            Some(p) => p.0.cast::<HvX64RegisterPage>(),
            None => {
                // For an isolated (SEV-SNP) partition the hypervisor does not
                // expose the shared register page: guest register state lives
                // in the encrypted VMSA and is never visible to the host. The
                // runner's accessors still need a valid backing page, so hand
                // out a private zeroed scratch page that the hypervisor
                // ignores for isolated VPs. (Userspace register emulation is
                // not used for SNP guests — IO/MMIO/hypercalls are offloaded
                // via the GHCB.) Leaked intentionally; it lives for the VP's
                // lifetime.
                if self.partition.isolation != virt::IsolationType::None {
                    Box::into_raw(Box::new(<HvX64RegisterPage as zerocopy::FromZeros>::new_zeroed()))
                } else {
                    panic!("register page must be mapped");
                }
            }
        };

        let runner = MshvVpRunner {
            vcpufd,
            reg_page: reg_page_ptr,
        };

        let this = MshvProcessor {
            partition: &self.partition,
            inner,
            vpindex: self.vpindex,
            runner,
            deliverability_notifications: HvDeliverabilityNotificationsRegister::new(),
        };

        // Set the APIC state. For an isolated (SEV-SNP) partition the VP's
        // architectural state lives in the encrypted VMSA and cannot be set
        // via SetVpRegisters; the BSP's APIC id (0) is established at VP
        // creation, so skip this for SNP.
        if this.partition.isolation == virt::IsolationType::None {
            let apic_base =
                virt::vp::Apic::at_reset(&this.partition.caps, &this.inner.vp_info).apic_base;

            let regs = &[
                HvRegisterAssoc::from((
                    HvX64RegisterName::InitialApicId,
                    u64::from(inner.vp_info.apic_id),
                )),
                HvRegisterAssoc::from((HvX64RegisterName::ApicBase, apic_base)),
                HvRegisterAssoc::from((
                    HvX64RegisterName::ApicId,
                    u64::from(inner.vp_info.apic_id),
                )),
            ];

            let reg_count = if this.partition.caps.x2apic { 2 } else { 3 };

            vcpufd
                .set_hvdef_regs(&regs[..reg_count])
                .map_err(ErrorInner::Register)?;
        }

        Ok(this)
    }
}

impl MshvProcessor<'_> {
    async fn emulate(
        &mut self,
        message: &HvMessage,
        devices: &impl CpuIo,
        interruption_pending: bool,
    ) -> Result<(), VpHaltReason> {
        let emu_mem = virt_support_x86emu::emulate::EmulatorMemoryAccess {
            gm: &self.partition.gm,
            kx_gm: &self.partition.gm,
            ux_gm: &self.partition.gm,
        };

        let mut support = MshvEmulationState {
            partition: self.partition,
            vcpufd: self.runner.vcpufd,
            reg_page: self.runner.reg_page(),
            vp_index: self.vpindex,
            message,
            interruption_pending,
        };
        virt_support_x86emu::emulate::emulate(&mut support, &emu_mem, devices).await
    }

    pub(crate) async fn handle_exit(
        &mut self,
        exit: &HvMessage,
        dev: &impl CpuIo,
    ) -> Result<(), VpHaltReason> {
        match exit.header.typ {
            HvMessageType::HvMessageTypeUnrecoverableException => {
                return Err(VpHaltReason::TripleFault { vtl: Vtl::Vtl0 });
            }
            HvMessageType::HvMessageTypeX64IoPortIntercept => {
                self.handle_io_port_intercept(exit, dev).await?;
            }
            HvMessageType::HvMessageTypeUnmappedGpa | HvMessageType::HvMessageTypeGpaIntercept => {
                self.handle_mmio_intercept(exit, dev).await?;
            }
            HvMessageType::HvMessageTypeSynicSintDeliverable => {
                tracing::trace!("SYNIC_SINT_DELIVERABLE");
                let info = exit.as_message::<hvdef::HvX64SynicSintDeliverableMessage>();
                self.handle_sint_deliverable(info.deliverable_sints);
            }
            HvMessageType::HvMessageTypeHypercallIntercept => {
                tracing::trace!("HYPERCALL_INTERCEPT");
                self.handle_hypercall_intercept(exit, dev);
            }
            HvMessageType::HvMessageTypeX64ApicEoi => {
                let msg = exit.as_message::<hvdef::HvX64ApicEoiMessage>();
                dev.handle_eoi(msg.interrupt_vector);
            }
            HvMessageType::HvMessageTypeX64SevVmgexitIntercept => {
                self.handle_sev_vmgexit_intercept(exit, dev).await?;
            }
            exit_type => {
                let bytes = exit.payload();
                let n = bytes.len().min(48);
                tracing::error!(
                    ?exit_type,
                    payload = ?&bytes[..n],
                    "unhandled vcpu exit"
                );
                return Err(VpHaltReason::TripleFault { vtl: Vtl::Vtl0 });
            }
        }
        Ok(())
    }

    async fn handle_io_port_intercept(
        &mut self,
        message: &HvMessage,
        devices: &impl CpuIo,
    ) -> Result<(), VpHaltReason> {
        let info = message.as_message::<hvdef::HvX64IoPortInterceptMessage>();
        let access_info = info.access_info;

        if access_info.string_op() || access_info.rep_prefix() {
            let interruption_pending = info.header.execution_state.interruption_pending();
            self.emulate(message, devices, interruption_pending).await?
        } else {
            let mut ret_rax = info.rax;
            virt_support_x86emu::emulate::emulate_io(
                self.vpindex,
                info.header.intercept_access_type == hvdef::HvInterceptAccessType::WRITE,
                info.port_number,
                &mut ret_rax,
                access_info.access_size(),
                devices,
            )
            .await;

            let insn_len = info.header.instruction_len() as u64;

            let rp = self.runner.reg_page();
            rp.gp_registers[x86emu::Gp::RAX as usize] = ret_rax;
            rp.rip = info.header.rip + insn_len;
            rp.dirty.set_general_purpose(true);
            rp.dirty.set_instruction_pointer(true);
        }

        Ok(())
    }

    async fn handle_mmio_intercept(
        &mut self,
        message: &HvMessage,
        devices: &impl CpuIo,
    ) -> Result<(), VpHaltReason> {
        let info = message.as_message::<hvdef::HvX64MemoryInterceptMessage>();
        let interruption_pending = info.header.execution_state.interruption_pending();
        self.emulate(message, devices, interruption_pending).await
    }

    fn handle_hypercall_intercept(&mut self, message: &HvMessage, _devices: &impl CpuIo) {
        let info = message.as_message::<hvdef::HvX64HypercallInterceptMessage>();
        let is_64bit =
            info.header.execution_state.cr0_pe() && info.header.execution_state.efer_lma();

        let mut handler = MshvHypercallHandler {
            partition: self.partition,
            reg_page: self.runner.reg_page(),
        };

        MshvHypercallHandler::DISPATCHER.dispatch(
            &self.partition.gm,
            X64RegisterIo::new(&mut handler, is_64bit),
        );
    }

    /// Sets a single 64-bit VP register via the raw mshv ioctl.
    fn sev_set_reg(&self, name: u32, value: u64) -> Result<(), VpHaltReason> {
        let assoc = [mshv_bindings::hv_register_assoc {
            name,
            value: mshv_bindings::hv_register_value { reg64: value },
            ..Default::default()
        }];
        self.runner.vcpufd.set_reg(&assoc).map_err(|e| {
            tracing::error!(error = %e, name, "failed to set SEV VP register");
            VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
        })
    }

    /// Reads a single 64-bit VP register via the raw mshv ioctl.
    fn sev_get_reg(&self, name: u32) -> Result<u64, VpHaltReason> {
        let mut assoc = [mshv_bindings::hv_register_assoc {
            name,
            ..Default::default()
        }];
        self.runner.vcpufd.get_reg(&mut assoc).map_err(|e| {
            tracing::error!(error = %e, name, "failed to get SEV VP register");
            VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
        })?;
        // SAFETY: reg64 is the active union member for a scalar register.
        Ok(unsafe { assoc[0].value.reg64 })
    }

    fn ghcb_read(&self, gpa: u64, data: &mut [u8]) -> Result<(), VpHaltReason> {
        const MAX: usize = mshv_bindings::HV_READ_WRITE_GPA_MAX_SIZE as usize;
        for (off, chunk) in data.chunks_mut(MAX).enumerate() {
            let mut arg = mshv_bindings::mshv_read_write_gpa {
                base_gpa: gpa + (off * MAX) as u64,
                byte_count: chunk.len() as u32,
                ..Default::default()
            };
            let out = self.runner.vcpufd.gpa_read(&mut arg).map_err(|e| {
                tracing::error!(error = %e, gpa, "failed to read GHCB shared page");
                VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
            })?;
            chunk.copy_from_slice(&out.data[..chunk.len()]);
        }
        Ok(())
    }

    fn ghcb_write(&self, gpa: u64, data: &[u8]) -> Result<(), VpHaltReason> {
        const MAX: usize = mshv_bindings::HV_READ_WRITE_GPA_MAX_SIZE as usize;
        for (off, chunk) in data.chunks(MAX).enumerate() {
            let mut buf = [0u8; MAX];
            buf[..chunk.len()].copy_from_slice(chunk);
            let mut arg = mshv_bindings::mshv_read_write_gpa {
                base_gpa: gpa + (off * MAX) as u64,
                byte_count: chunk.len() as u32,
                data: buf,
                ..Default::default()
            };
            self.runner.vcpufd.gpa_write(&mut arg).map_err(|e| {
                tracing::error!(error = %e, gpa, "failed to write GHCB shared page");
                VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
            })?;
        }
        Ok(())
    }

    /// Handles a SEV-SNP `#VMGEXIT` intercept. The hypervisor surfaces GHCB-MSR
    /// protocol requests and the GHCB-page Non-Automatic Exit (NAE) events that
    /// it does not offload. This mirrors cloud-hypervisor's mshv run loop.
    async fn handle_sev_vmgexit_intercept(
        &mut self,
        message: &HvMessage,
        dev: &impl CpuIo,
    ) -> Result<(), VpHaltReason> {
        use mshv_bindings::hv_register_name_HV_X64_REGISTER_GHCB as REG_GHCB;
        use mshv_bindings::hv_register_name_HV_X64_REGISTER_SEV_DOORBELL_GPA as REG_DOORBELL;
        use mshv_bindings::hv_register_name_HV_X64_REGISTER_SEV_GHCB_GPA as REG_GHCB_GPA;
        use mshv_bindings::snp::*;

        // GHCB page byte offsets of the relevant scratch fields.
        const GHCB_RAX_OFFSET: u64 = 0x01F8;
        const GHCB_RCX_OFFSET: u64 = 0x0308;
        const GHCB_RDX_OFFSET: u64 = 0x0310;
        const GHCB_RBX_OFFSET: u64 = 0x0318;
        const GHCB_SW_EXITINFO1_OFFSET: u64 = 0x398;
        const GHCB_SW_EXITINFO2_OFFSET: u64 = 0x3A0;

        // SVM exit codes for the NAEs that mshv reflects to the VMM for
        // AP-created vCPUs (it offloads these internally for the BSP).
        const SVM_EXITCODE_CPUID: u32 = 0x72;
        const SVM_EXITCODE_MSR: u32 = 0x7c;

        let info = message.as_message::<hvdef::HvX64VmgexitInterceptMessage>();
        let ghcb_msr = info.ghcb_msr;

        // On the first VMGEXIT intercept the guest has already shared its
        // GHCB/virtio pool (via offloaded GHCB-MSR PSC during early mm setup),
        // but no device queue has started yet. Acquire host access to that
        // shared pool now so kernel offload backends (vhost_vsock) can reach the
        // guest's virtqueues/buffers once their queues start.
        self.partition.acquire_shared_host_access_once();

        let ghcb_op = (ghcb_msr & GHCB_INFO_MASK as u64) as u32;
        let ghcb_data = ghcb_msr >> GHCB_INFO_BIT_WIDTH;

        match ghcb_op {
            GHCB_INFO_SPECIAL_DBGPRINT => {}
            GHCB_INFO_HYP_FEATURE_REQUEST => {
                assert!(ghcb_data == 0);
                let mut resp = GHCB_INFO_HYP_FEATURE_RESPONSE as u64;
                resp |= ((GHCB_HYP_FEATURE_SEV_SNP | GHCB_HYP_FEATURE_SEV_SNP_AP_CREATION) as u64)
                    << GHCB_INFO_BIT_WIDTH;
                self.sev_set_reg(REG_GHCB, resp)?;
            }
            GHCB_INFO_SEV_INFO_REQUEST => {
                let cpu_leaf = self
                    .runner
                    .vcpufd
                    .get_cpuid_values(0x8000_001F, 0, 0, 0)
                    .map_err(|e| {
                        tracing::error!(error = %e, "failed to query SEV CPUID leaf");
                        VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
                    })?;
                // EBX[5:0] is the page-table encryption (C-) bit position.
                let pbit_encryption = (cpu_leaf[1] & 0x3f) as u64;
                let mut resp = GHCB_INFO_SEV_INFO_RESPONSE as u64;
                resp |= (GHCB_PROTOCOL_VERSION_MAX as u64) << 48;
                resp |= (GHCB_PROTOCOL_VERSION_MIN as u64) << 32;
                resp |= pbit_encryption << 24;
                self.sev_set_reg(REG_GHCB, resp)?;
            }
            GHCB_INFO_REGISTER_REQUEST => {
                // Disable the previously registered GHCB page (clear enable bit).
                let prev = self.sev_get_reg(REG_GHCB_GPA)?;
                self.sev_set_reg(REG_GHCB_GPA, prev & !1u64)?;

                // The new GHCB GPA register: bit 0 = enabled, bits[63:12] = page.
                let page_number = ghcb_msr >> GHCB_INFO_BIT_WIDTH;
                let ghcb_gpa_reg = (page_number << GHCB_INFO_BIT_WIDTH) | 1;
                self.sev_set_reg(REG_GHCB_GPA, ghcb_gpa_reg)?;

                let resp = GHCB_INFO_REGISTER_RESPONSE as u64 | (page_number << GHCB_INFO_BIT_WIDTH);
                self.sev_set_reg(REG_GHCB, resp)?;
            }
            GHCB_INFO_NORMAL => {
                let pfn = ghcb_msr >> GHCB_INFO_BIT_WIDTH;
                let ghcb_gpa = pfn << GHCB_INFO_BIT_WIDTH;

                // Read the GHCB control fields straight from guest memory
                // rather than from the intercept message's `ghcb_page`
                // snapshot. mshv does not reliably populate that snapshot for
                // AP-created vCPUs (it arrives all-zero), which made every AP
                // GHCB NAE look like exit_code 0 and triple-fault the AP. The
                // vCPU is paused for the duration of this intercept and the
                // guest serializes GHCB use with a spinlock, so the page is
                // stable; the in-memory copy is authoritative.
                let read_ghcb_u64 = |this: &mut Self, off: u64| -> u64 {
                    let mut buf = [0u8; 8];
                    let _ = this.ghcb_read(ghcb_gpa + off, &mut buf);
                    u64::from_le_bytes(buf)
                };
                let exit_code = read_ghcb_u64(self, 0x390) as u32;
                let sw_exit_info1 = read_ghcb_u64(self, 0x398);
                let sw_exit_info2 = read_ghcb_u64(self, 0x3A0);
                let sw_scratch = read_ghcb_u64(self, 0x3A8);
                match exit_code {
                    SVM_EXITCODE_HV_DOORBELL_PAGE => {
                        let op = sw_exit_info1 as u32;
                        match op {
                            SVM_NAE_HV_DOORBELL_PAGE_GET_PREFERRED => {
                                let preferred: u64 = 0xFFFF_FFFF_FFFF_FFFF;
                                self.ghcb_write(
                                    ghcb_gpa + GHCB_SW_EXITINFO2_OFFSET,
                                    &preferred.to_le_bytes(),
                                )?;
                            }
                            SVM_NAE_HV_DOORBELL_PAGE_SET => {
                                let doorbell_reg =
                                    ((sw_exit_info2 >> 12) << GHCB_INFO_BIT_WIDTH) | 1;
                                self.sev_set_reg(REG_DOORBELL, doorbell_reg)?;
                                self.ghcb_write(
                                    ghcb_gpa + GHCB_SW_EXITINFO2_OFFSET,
                                    &sw_exit_info2.to_le_bytes(),
                                )?;
                                self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                            }
                            SVM_NAE_HV_DOORBELL_PAGE_QUERY => {
                                let doorbell_gpa = self.sev_get_reg(REG_DOORBELL)?;
                                self.ghcb_write(
                                    ghcb_gpa + GHCB_SW_EXITINFO2_OFFSET,
                                    &doorbell_gpa.to_le_bytes(),
                                )?;
                                self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                            }
                            SVM_NAE_HV_DOORBELL_PAGE_CLEAR => {
                                self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO2_OFFSET, &[0; 8])?;
                            }
                            _ => {
                                tracing::error!(op, "unhandled SEV doorbell-page NAE");
                                return Err(VpHaltReason::TripleFault { vtl: Vtl::Vtl0 });
                            }
                        }
                    }
                    SVM_EXITCODE_IOIO_PROT => {
                        let exit_info1 = sw_exit_info1 as u32;
                        // SVM IOIO interception info: bit0 TYPE (1=IN/read,
                        // 0=OUT/write), bit4 SZ8, bit5 SZ16, bits[31:16] port.
                        let is_write = (exit_info1 & 1) == 0;
                        let port = (exit_info1 >> 16) as u16;
                        let len = if exit_info1 & (1 << 4) != 0 {
                            1
                        } else if exit_info1 & (1 << 5) != 0 {
                            2
                        } else {
                            4
                        };

                        let mut data = [0u8; 8];
                        self.ghcb_read(ghcb_gpa + GHCB_RAX_OFFSET, &mut data)?;

                        if is_write {
                            dev.write_io(self.vpindex, port, &data[..len]).await;
                        } else {
                            dev.read_io(self.vpindex, port, &mut data[..len]).await;
                            self.ghcb_write(ghcb_gpa + GHCB_RAX_OFFSET, &data)?;
                        }
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                    }
                    SVM_EXITCODE_MMIO_READ => {
                        let src_gpa = sw_exit_info1;
                        let dst_gpa = sw_scratch;
                        let data_len = sw_exit_info2 as usize;
                        assert!(data_len <= 0x8);
                        let mut data = vec![0u8; data_len];
                        dev.read_mmio(self.vpindex, src_gpa, &mut data).await;
                        self.ghcb_write(dst_gpa, &data)?;
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                    }
                    SVM_EXITCODE_MMIO_WRITE => {
                        let dst_gpa = sw_exit_info1;
                        let src_gpa = sw_scratch;
                        let data_len = sw_exit_info2 as usize;
                        assert!(data_len <= 0x8);
                        let mut data = vec![0u8; data_len];
                        self.ghcb_read(src_gpa, &mut data)?;
                        dev.write_mmio(self.vpindex, dst_gpa, &data).await;
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                    }
                    SVM_EXITCODE_SNP_GUEST_REQUEST | SVM_EXITCODE_SNP_EXTENDED_GUEST_REQUEST => {
                        if exit_code == SVM_EXITCODE_SNP_EXTENDED_GUEST_REQUEST {
                            // Extended guest requests (certificate fetch) are not
                            // supported; return empty certificate data, matching
                            // KVM's behaviour.
                            let mut data = [0u8; 8];
                            self.ghcb_read(ghcb_gpa + GHCB_RAX_OFFSET, &mut data)?;
                            let data_gpa = u64::from_le_bytes(data);
                            self.ghcb_read(ghcb_gpa + GHCB_RBX_OFFSET, &mut data)?;
                            let data_npages = u64::from_le_bytes(data);
                            if data_npages > 0 {
                                self.ghcb_write(data_gpa, &[0; 24])?;
                            }
                        }

                        let psp_req = mshv_bindings::mshv_issue_psp_guest_request {
                            req_gpa: sw_exit_info1,
                            rsp_gpa: sw_exit_info2,
                        };
                        self.partition
                            .vmfd
                            .psp_issue_guest_request(&psp_req)
                            .map_err(|e| {
                                tracing::error!(error = %e, "PSP guest request failed");
                                VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
                            })?;
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO2_OFFSET, &[0; 8])?;
                    }
                    SVM_EXITCODE_MSR => {
                        // mshv reflects AP MSR NAEs to the VMM (it offloads
                        // them for the BSP). SW_EXITINFO1 == 1 selects WRMSR,
                        // 0 selects RDMSR; RCX holds the MSR index.
                        let mut rcx = [0u8; 8];
                        self.ghcb_read(ghcb_gpa + GHCB_RCX_OFFSET, &mut rcx)?;
                        let msr_index = u32::from_le_bytes(rcx[..4].try_into().unwrap());
                        let is_write = sw_exit_info1 == 1;

                        // Service the AP's MSR through the mshv MSR ioctls
                        // (set_msrs/get_msrs), NOT a raw SetVpRegisters. Writing
                        // x2APIC MSRs (SIVR software-enable, IA32_APIC_BASE x2
                        // mode, timer LVT, ICR) via the MSR path drives mshv's
                        // in-kernel LAPIC, so the AP's LAPIC is actually enabled
                        // and can receive interrupts into its #HV doorbell. A
                        // raw register write leaves the LAPIC dormant. This
                        // mirrors cloud-hypervisor's SVM_EXITCODE_MSR handling.
                        if is_write {
                            let mut rax = [0u8; 8];
                            let mut rdx = [0u8; 8];
                            self.ghcb_read(ghcb_gpa + GHCB_RAX_OFFSET, &mut rax)?;
                            self.ghcb_read(ghcb_gpa + GHCB_RDX_OFFSET, &mut rdx)?;
                            let lo = u32::from_le_bytes(rax[..4].try_into().unwrap()) as u64;
                            let hi = u32::from_le_bytes(rdx[..4].try_into().unwrap()) as u64;
                            let entry = mshv_bindings::msr_entry {
                                index: msr_index,
                                data: (hi << 32) | lo,
                                ..Default::default()
                            };
                            let entries = mshv_bindings::Msrs::from_entries(&[entry])
                                .map_err(|_| VpHaltReason::TripleFault { vtl: Vtl::Vtl0 })?;
                            self.runner.vcpufd.set_msrs(&entries).map_err(|e| {
                                tracing::error!(error = %e, msr_index, "AP WRMSR NAE failed");
                                VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
                            })?;
                        } else {
                            let value = if msr_index == 0x1B {
                                // IA32_APIC_BASE. mshv's get_msrs rejects this
                                // register for AP-created vCPUs (GetVpRegisters
                                // InvalidParameter), so synthesize it. The guest
                                // only needs the base + enable/BSP bits, which
                                // follow the partition config (x2APIC on).
                                let mut v: u64 = 0xFEE0_0000;
                                v |= 1 << 11; // global enable
                                v |= 1 << 10; // x2APIC enable
                                if self.vpindex.is_bsp() {
                                    v |= 1 << 8; // BSP
                                }
                                v
                            } else {
                                let entry = mshv_bindings::msr_entry {
                                    index: msr_index,
                                    ..Default::default()
                                };
                                let mut entries = mshv_bindings::Msrs::from_entries(&[entry])
                                    .map_err(|_| VpHaltReason::TripleFault { vtl: Vtl::Vtl0 })?;
                                self.runner.vcpufd.get_msrs(&mut entries).map_err(|e| {
                                    tracing::error!(error = %e, msr_index, "AP RDMSR NAE failed");
                                    VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
                                })?;
                                entries.as_slice()[0].data
                            };
                            let lo = value & 0xFFFF_FFFF;
                            let hi = value >> 32;
                            self.ghcb_write(ghcb_gpa + GHCB_RAX_OFFSET, &lo.to_le_bytes())?;
                            self.ghcb_write(ghcb_gpa + GHCB_RDX_OFFSET, &hi.to_le_bytes())?;
                        }
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                    }
                    SVM_EXITCODE_CPUID => {
                        // mshv reflects AP CPUID NAEs to the VMM. EAX selects the
                        // leaf, ECX the sub-leaf.
                        let mut rax = [0u8; 8];
                        let mut rcx = [0u8; 8];
                        self.ghcb_read(ghcb_gpa + GHCB_RAX_OFFSET, &mut rax)?;
                        self.ghcb_read(ghcb_gpa + GHCB_RCX_OFFSET, &mut rcx)?;
                        let leaf = u32::from_le_bytes(rax[..4].try_into().unwrap());
                        let subleaf = u32::from_le_bytes(rcx[..4].try_into().unwrap());
                        let vals = self
                            .runner
                            .vcpufd
                            .get_cpuid_values(leaf, subleaf, 0, 0)
                            .map_err(|e| {
                                tracing::error!(error = %e, leaf, "AP CPUID NAE failed");
                                VpHaltReason::TripleFault { vtl: Vtl::Vtl0 }
                            })?;
                        self.ghcb_write(ghcb_gpa + GHCB_RAX_OFFSET, &(vals[0] as u64).to_le_bytes())?;
                        self.ghcb_write(ghcb_gpa + GHCB_RBX_OFFSET, &(vals[1] as u64).to_le_bytes())?;
                        self.ghcb_write(ghcb_gpa + GHCB_RCX_OFFSET, &(vals[2] as u64).to_le_bytes())?;
                        self.ghcb_write(ghcb_gpa + GHCB_RDX_OFFSET, &(vals[3] as u64).to_le_bytes())?;
                        self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                    }
                    SVM_EXITCODE_SNP_AP_CREATION => {
                        // Runtime SNP AP creation (the mechanism Linux and
                        // cloud-hypervisor use): the guest built the AP's VMSA and
                        // requests the hypervisor bind it and start the vCPU. The
                        // apic id is in sw_exit_info1[63:32]; the VMSA GPA is
                        // sw_exit_info2. Service it via the mshv `sev_snp_ap_create`
                        // ioctl, exactly like cloud-hypervisor. mshv then delivers
                        // the restricted-injection #HV doorbell to the new AP, so
                        // no launch-bound AP VP contexts / INIT-SIPI are needed.
                        let apic_id = sw_exit_info1 >> 32;
                        let vmsa_gpa = sw_exit_info2;
                        let req = mshv_bindings::mshv_sev_snp_ap_create {
                            vp_id: apic_id,
                            vmsa_gpa,
                        };
                        match self.partition.vmfd.sev_snp_ap_create(&req) {
                            Ok(()) => {
                                // Success: clear SW_EXITINFO1's low dword so the
                                // guest's NAE returns Ok.
                                self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &[0; 4])?;
                            }
                            Err(e) => {
                                // The guest asked to start a vCPU the VMM does not
                                // have -- its MADT advertises more CPUs than were
                                // provisioned (openvmm `-p N`). Signal the failure
                                // to the guest by setting SW_EXITINFO1's low dword
                                // non-zero instead of triple-faulting the BSP; the
                                // guest treats a non-zero result as "AP not
                                // started" and boots with the CPUs it does have.
                                tracing::warn!(
                                    error = &e as &dyn std::error::Error,
                                    apic_id,
                                    vmsa_gpa = format_args!("{:#x}", vmsa_gpa),
                                    "SNP_AP_CREATION failed; signaling guest (likely fewer vCPUs than the MADT advertises)"
                                );
                                self.ghcb_write(ghcb_gpa + GHCB_SW_EXITINFO1_OFFSET, &1u32.to_le_bytes())?;
                            }
                        }
                    }
                    _ => {
                        let mut rcx = [0u8; 8];
                        let _ = self.ghcb_read(ghcb_gpa + 0x308, &mut rcx);
                        tracing::error!(
                            exit_code,
                            vp = self.vpindex.index(),
                            ghcb_gpa = format_args!("{:#x}", ghcb_gpa),
                            sw_exit_info1 = format_args!("{:#x}", sw_exit_info1),
                            sw_exit_info2 = format_args!("{:#x}", sw_exit_info2),
                            msr_index = format_args!("{:#x}", u64::from_le_bytes(rcx)),
                            "unhandled GHCB NAE exit code"
                        );
                        return Err(VpHaltReason::TripleFault { vtl: Vtl::Vtl0 });
                    }
                }
            }
            _ => {
                tracing::error!(ghcb_op, ghcb_msr = format_args!("{:#x}", ghcb_msr), "unsupported VMGEXIT GHCB operation");
                return Err(VpHaltReason::TripleFault { vtl: Vtl::Vtl0 });
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// x86 emulation support
// ---------------------------------------------------------------------------

struct MshvEmulationState<'a> {
    partition: &'a MshvPartitionInner,
    vcpufd: &'a VcpuFd,
    reg_page: &'a mut HvX64RegisterPage,
    vp_index: VpIndex,
    message: &'a HvMessage,
    interruption_pending: bool,
}

impl EmulatorSupport for MshvEmulationState<'_> {
    fn vp_index(&self) -> VpIndex {
        self.vp_index
    }

    fn vendor(&self) -> x86defs::cpuid::Vendor {
        self.partition.caps.vendor
    }

    fn gp(&mut self, reg: x86emu::Gp) -> u64 {
        self.reg_page.gp_registers[reg as usize]
    }

    fn set_gp(&mut self, reg: x86emu::Gp, v: u64) {
        self.reg_page.gp_registers[reg as usize] = v;
        self.reg_page.dirty.set_general_purpose(true);
    }

    fn rip(&mut self) -> u64 {
        self.reg_page.rip
    }

    fn set_rip(&mut self, v: u64) {
        self.reg_page.rip = v;
        self.reg_page.dirty.set_instruction_pointer(true);
    }

    fn segment(&mut self, reg: x86emu::Segment) -> SegmentRegister {
        virt::x86::SegmentRegister::from(self.reg_page.segment[reg as usize]).into()
    }

    fn efer(&mut self) -> u64 {
        self.reg_page.efer
    }

    fn cr0(&mut self) -> u64 {
        self.reg_page.cr0
    }

    fn rflags(&mut self) -> RFlags {
        RFlags::from(self.reg_page.rflags)
    }

    fn set_rflags(&mut self, v: RFlags) {
        self.reg_page.rflags = v.into();
        self.reg_page.dirty.set_flags(true);
    }

    fn xmm(&mut self, reg: usize) -> u128 {
        assert!(reg < 16);
        if reg < 6 {
            self.reg_page.xmm[reg]
        } else {
            let name = HvX64RegisterName(HvX64RegisterName::Xmm0.0 + reg as u32);
            let mut assoc = [HvRegisterAssoc::from((name, 0u128))];
            let _ = self.vcpufd.get_hvdef_regs(&mut assoc);
            assoc[0].value.as_u128()
        }
    }

    fn set_xmm(&mut self, reg: usize, value: u128) {
        assert!(reg < 16);
        if reg < 6 {
            self.reg_page.xmm[reg] = value;
            self.reg_page.dirty.set_xmm(true);
        } else {
            let name = HvX64RegisterName(HvX64RegisterName::Xmm0.0 + reg as u32);
            let assoc = [HvRegisterAssoc::from((name, value))];
            self.vcpufd.set_hvdef_regs(&assoc).unwrap();
        }
    }

    fn flush(&mut self) {}

    fn instruction_bytes(&self) -> &[u8] {
        match self.message.header.typ {
            HvMessageType::HvMessageTypeGpaIntercept
            | HvMessageType::HvMessageTypeUnmappedGpa
            | HvMessageType::HvMessageTypeUnacceptedGpa => {
                let info = self
                    .message
                    .as_message::<hvdef::HvX64MemoryInterceptMessage>();
                &info.instruction_bytes[..info.instruction_byte_count as usize]
            }
            HvMessageType::HvMessageTypeX64IoPortIntercept => {
                let info = self
                    .message
                    .as_message::<hvdef::HvX64IoPortInterceptMessage>();
                &info.instruction_bytes[..info.instruction_byte_count as usize]
            }
            _ => unreachable!(),
        }
    }

    fn physical_address(&self) -> Option<u64> {
        match self.message.header.typ {
            HvMessageType::HvMessageTypeGpaIntercept
            | HvMessageType::HvMessageTypeUnmappedGpa
            | HvMessageType::HvMessageTypeUnacceptedGpa => {
                let info = self
                    .message
                    .as_message::<hvdef::HvX64MemoryInterceptMessage>();
                Some(info.guest_physical_address)
            }
            _ => None,
        }
    }

    fn initial_gva_translation(
        &mut self,
    ) -> Option<virt_support_x86emu::emulate::InitialTranslation> {
        match self.message.header.typ {
            HvMessageType::HvMessageTypeGpaIntercept
            | HvMessageType::HvMessageTypeUnmappedGpa
            | HvMessageType::HvMessageTypeUnacceptedGpa => {}
            _ => return None,
        }

        let message = self
            .message
            .as_message::<hvdef::HvX64MemoryInterceptMessage>();

        if !message.memory_access_info.gva_gpa_valid() {
            return None;
        }

        if let Ok(translate_mode) = TranslateMode::try_from(message.header.intercept_access_type) {
            Some(virt_support_x86emu::emulate::InitialTranslation {
                gva: message.guest_virtual_address,
                gpa: message.guest_physical_address,
                translate_mode,
            })
        } else {
            None
        }
    }

    fn interruption_pending(&self) -> bool {
        self.interruption_pending
    }

    fn check_vtl_access(
        &mut self,
        _gpa: u64,
        _mode: TranslateMode,
    ) -> Result<(), virt_support_x86emu::emulate::EmuCheckVtlAccessError> {
        Ok(())
    }

    fn translate_gva(
        &mut self,
        gva: u64,
        mode: TranslateMode,
    ) -> Result<EmuTranslateResult, EmuTranslateError> {
        emulate_translate_gva(self, gva, mode)
    }

    fn inject_pending_event(&mut self, event_info: hvdef::HvX64PendingEvent) {
        self.vcpufd
            .set_hvdef_regs(&[
                HvRegisterAssoc::from((
                    HvX64RegisterName::PendingEvent0,
                    u128::from(event_info.reg_0),
                )),
                HvRegisterAssoc::from((
                    HvX64RegisterName::PendingEvent1,
                    u128::from(event_info.reg_1),
                )),
            ])
            .unwrap();
    }

    fn is_gpa_mapped(&self, gpa: u64, _write: bool) -> bool {
        self.partition
            .mem_layout
            .ram()
            .iter()
            .any(|r| r.range.contains_addr(gpa))
    }

    fn lapic_base_address(&self) -> Option<u64> {
        None
    }

    fn lapic_read(&mut self, _address: u64, _data: &mut [u8]) {
        unreachable!()
    }

    fn lapic_write(&mut self, _address: u64, _data: &[u8]) {
        unreachable!()
    }
}

impl TranslateGvaSupport for MshvEmulationState<'_> {
    fn guest_memory(&self) -> &GuestMemory {
        &self.partition.gm
    }

    fn acquire_tlb_lock(&mut self) {}

    fn registers(&mut self) -> TranslationRegisters {
        TranslationRegisters {
            cr0: self.reg_page.cr0,
            cr4: self.reg_page.cr4,
            efer: self.reg_page.efer,
            cr3: self.reg_page.cr3,
            rflags: self.reg_page.rflags,
            ss: virt::x86::SegmentRegister::from(
                self.reg_page.segment[x86emu::Segment::SS as usize],
            )
            .into(),
            encryption_mode: virt_support_x86emu::translate::EncryptionMode::None,
        }
    }
}

// ---------------------------------------------------------------------------
// Hypercall handler
// ---------------------------------------------------------------------------

impl hv1_hypercall::X64RegisterState for MshvHypercallHandler<'_> {
    fn rip(&mut self) -> u64 {
        self.reg_page.rip
    }

    fn set_rip(&mut self, rip: u64) {
        self.reg_page.rip = rip;
        self.reg_page.dirty.set_instruction_pointer(true);
    }

    fn gp(&mut self, n: hv1_hypercall::X64HypercallRegister) -> u64 {
        self.reg_page.gp_registers[n as usize]
    }

    fn set_gp(&mut self, n: hv1_hypercall::X64HypercallRegister, value: u64) {
        self.reg_page.gp_registers[n as usize] = value;
        self.reg_page.dirty.set_general_purpose(true);
    }

    fn xmm(&mut self, n: usize) -> u128 {
        self.reg_page.xmm[n]
    }

    fn set_xmm(&mut self, n: usize, value: u128) {
        self.reg_page.xmm[n] = value;
        self.reg_page.dirty.set_xmm(true);
    }
}

pub(crate) struct MshvHypercallHandler<'a> {
    pub(crate) partition: &'a MshvPartitionInner,
    pub(crate) reg_page: &'a mut HvX64RegisterPage,
}

impl MshvHypercallHandler<'_> {
    const DISPATCHER: hv1_hypercall::Dispatcher<Self> = hv1_hypercall::dispatcher!(
        Self,
        [
            hv1_hypercall::HvPostMessage,
            hv1_hypercall::HvSignalEvent,
            hv1_hypercall::HvRetargetDeviceInterrupt,
        ],
    );
}

impl hv1_hypercall::RetargetDeviceInterrupt for MshvHypercallHandler<'_> {
    fn retarget_interrupt(
        &mut self,
        device_id: u64,
        address: u64,
        data: u32,
        params: hv1_hypercall::HvInterruptParameters<'_>,
    ) -> hvdef::HvResult<()> {
        let target_processors = Vec::from_iter(params.target_processors);
        let vpci_params = vmcore::vpci_msi::VpciInterruptParameters {
            vector: params.vector,
            multicast: params.multicast,
            target_processors: &target_processors,
        };

        self.partition
            .software_devices
            .retarget_interrupt(device_id, address, data, &vpci_params)
    }
}

// ---------------------------------------------------------------------------
// CPU feature lists
// ---------------------------------------------------------------------------

/// Processor features (bank 0) that we support exposing to guests.
fn supported_processor_features() -> hvdef::HvX64PartitionProcessorFeatures {
    hvdef::HvX64PartitionProcessorFeatures::new()
        .with_sse3_support(true)
        .with_lahf_sahf_support(true)
        .with_ssse3_support(true)
        .with_sse4_1_support(true)
        .with_sse4_2_support(true)
        .with_sse4a_support(true)
        .with_xop_support(true)
        .with_pop_cnt_support(true)
        .with_cmpxchg16b_support(true)
        .with_altmovcr8_support(true)
        .with_lzcnt_support(true)
        .with_mis_align_sse_support(true)
        .with_mmx_ext_support(true)
        .with_amd3d_now_support(true)
        .with_extended_amd3d_now_support(true)
        .with_page_1gb_support(true)
        .with_aes_support(true)
        .with_pclmulqdq_support(true)
        .with_pcid_support(true)
        .with_fma4_support(true)
        .with_f16c_support(true)
        .with_rd_rand_support(true)
        .with_rd_wr_fs_gs_support(true)
        .with_smep_support(true)
        .with_enhanced_fast_string_support(true)
        .with_bmi1_support(true)
        .with_bmi2_support(true)
        .with_movbe_support(true)
        .with_npiep1_support(true)
        .with_dep_x87_fpu_save_support(true)
        .with_rd_seed_support(true)
        .with_adx_support(true)
        .with_intel_prefetch_support(true)
        .with_smap_support(true)
        .with_hle_support(true)
        .with_rtm_support(true)
        .with_rdtscp_support(true)
        .with_clflushopt_support(true)
        .with_clwb_support(true)
        .with_sha_support(true)
        .with_x87_pointers_saved_support(true)
        .with_invpcid_support(true)
        .with_ibrs_support(true)
        .with_stibp_support(true)
        .with_ibpb_support(true)
        .with_unrestricted_guest_support(true)
        .with_mdd_support(true)
        .with_fast_short_rep_mov_support(true)
        .with_rdcl_no_support(true)
        .with_ibrs_all_support(true)
        .with_ssb_no_support(true)
        .with_rsb_a_no_support(true)
        .with_rd_pid_support(true)
        .with_umip_support(true)
        .with_mbs_no_support(true)
        .with_mb_clear_support(true)
        .with_taa_no_support(true)
        .with_tsx_ctrl_support(true)
}

/// Processor features (bank 1) that we support exposing to guests.
fn supported_processor_features1() -> hvdef::HvX64PartitionProcessorFeatures1 {
    hvdef::HvX64PartitionProcessorFeatures1::new()
        .with_a_count_m_count_support(true)
        .with_tsc_invariant_support(true)
        .with_cl_zero_support(true)
        .with_rdpru_support(true)
        .with_la57_support(true)
        .with_mbec_support(true)
        .with_nested_virt_support(true)
        .with_psfd_support(true)
        .with_cet_ss_support(true)
        .with_cet_ibt_support(true)
        .with_vmx_exception_inject_support(true)
        .with_umwait_tpause_support(true)
        .with_movdiri_support(true)
        .with_movdir64b_support(true)
        .with_cldemote_support(true)
        .with_serialize_support(true)
        .with_tsc_deadline_tmr_support(true)
        .with_tsc_adjust_support(true)
        .with_fz_l_rep_movsb(true)
        .with_fs_rep_stosb(true)
        .with_fs_rep_cmpsb(true)
        .with_tsx_ld_trk_support(true)
        .with_vmx_ins_outs_exit_info_support(true)
        .with_sbdr_ssdp_no_support(true)
        .with_fbsdp_no_support(true)
        .with_psdp_no_support(true)
        .with_fb_clear_support(true)
        .with_btc_no_support(true)
        .with_ibpb_rsb_flush_support(true)
        .with_stibp_always_on_support(true)
        .with_perf_global_ctrl_support(true)
        .with_npt_execute_only_support(true)
        .with_npt_ad_flags_support(true)
        .with_npt_1gb_page_support(true)
        .with_cmpccxadd_support(true)
        .with_prefetch_i_support(true)
        .with_sha512_support(true)
        .with_rfds_no_support(true)
        .with_rfds_clear_support(true)
        .with_sm3_support(true)
        .with_sm4_support(true)
}

/// XSAVE features that we support exposing to guests.
fn supported_xsave_features() -> hvdef::HvX64PartitionProcessorXsaveFeatures {
    hvdef::HvX64PartitionProcessorXsaveFeatures::new()
        .with_xsave_support(true)
        .with_xsaveopt_support(true)
        .with_avx_support(true)
        .with_avx2_support(true)
        .with_fma_support(true)
        .with_mpx_support(true)
        .with_avx512_support(true)
        .with_avx512_dq_support(true)
        .with_avx512_cd_support(true)
        .with_avx512_bw_support(true)
        .with_avx512_vl_support(true)
        .with_xsave_comp_support(true)
        .with_xsave_supervisor_support(true)
        .with_xcr1_support(true)
        .with_avx512_bitalg_support(true)
        .with_avx512_ifma_support(true)
        .with_avx512_vbmi_support(true)
        .with_avx512_vbmi2_support(true)
        .with_avx512_vnni_support(true)
        .with_gfni_support(true)
        .with_vaes_support(true)
        .with_avx512_vpopcntdq_support(true)
        .with_vpclmulqdq_support(true)
        .with_avx512_bf16_support(true)
        .with_avx512_vp2_intersect_support(true)
        .with_avx512_fp16_support(true)
        .with_xfd_support(true)
        .with_amx_tile_support(true)
        .with_amx_bf16_support(true)
        .with_amx_int8_support(true)
        .with_avx_vnni_support(true)
        .with_avx_ifma_support(true)
        .with_avx_ne_convert_support(true)
        .with_avx_vnni_int8_support(true)
        .with_avx_vnni_int16_support(true)
        .with_avx10_1_256_support(true)
        .with_avx10_1_512_support(true)
        .with_amx_fp16_support(true)
}
