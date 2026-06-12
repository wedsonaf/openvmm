// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Kernel `vhost_vsock` offload backend for virtio-vsock.
//!
//! Unlike [`crate::VirtioVsockDevice`], which terminates the vsock protocol in
//! user space and relays connections over a Unix-domain socket, this device
//! delegates the data plane to the host kernel's `/dev/vhost-vsock`. This makes
//! the guest visible in the host's real `AF_VSOCK` namespace: host processes
//! can `connect(AF_VSOCK, cid=guest_cid, port)` and reach the guest directly,
//! and the guest can connect to the host (cid 2).
//!
//! openvmm keeps emulating the virtio transport shell (config space, status,
//! queue programming registers). When the guest activates the rx/tx queues,
//! their guest-physical ring addresses, the guest-notify (kick) eventfd, and
//! the guest-interrupt (call) eventfd are handed to the kernel via the vhost
//! ioctls. From then on the kernel moves packets between the guest's rings and
//! the host vsock core without further user-space involvement.
//!
//! # Confidential VMs
//!
//! This is safe under SEV-SNP (and similar): the guest's virtio-vsock driver
//! allocates its rings and packet buffers from the guest's *shared* (host
//! visible) memory pool. The kernel only ever dereferences those shared
//! guest-physical addresses, which alias to plaintext in openvmm's linear
//! mapping of guest RAM, exactly as the user-space backend already relies on.

use crate::spec::VsockConfig;
use anyhow::Context as _;
use guestmem::GuestMemory;
use inspect::InspectMut;
use pal_event::Event;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use virtio::DeviceTraits;
use virtio::VirtioDevice;
use virtio::queue::QueueState;
use virtio::spec::VirtioDeviceFeatures;
use virtio::spec::VirtioDeviceType;
use vmcore::interrupt::EventProxy;
use vmcore::vm_task::VmTaskDriver;
use vmcore::vm_task::VmTaskDriverSource;
use zerocopy::Immutable;
use zerocopy::IntoBytes;
use zerocopy::KnownLayout;

/// virtio-vsock uses three virtqueues: rx (0), tx (1) and event (2). The kernel
/// `vhost_vsock` driver only services rx and tx; the event queue is accepted
/// from the guest but left unbacked (matching qemu's behaviour).
const QUEUE_COUNT: usize = 3;
const RX_QUEUE: u16 = 0;
const TX_QUEUE: u16 = 1;

// ioctl request codes for /dev/vhost-vsock (Linux UAPI, VHOST_VIRTIO == 0xAF).
// Encoded as _IO/_IOR/_IOW/_IOWR(0xAF, nr, type) on x86_64/aarch64.
const VHOST_GET_FEATURES: u64 = 0x8008_af00; // _IOR(0xAF, 0x00, u64)
const VHOST_SET_FEATURES: u64 = 0x4008_af00; // _IOW(0xAF, 0x00, u64)
const VHOST_SET_OWNER: u64 = 0x0000_af01; // _IO (0xAF, 0x01)
const VHOST_SET_MEM_TABLE: u64 = 0x4008_af03; // _IOW(0xAF, 0x03, struct vhost_memory)
const VHOST_SET_VRING_NUM: u64 = 0x4008_af10; // _IOW(0xAF, 0x10, struct vhost_vring_state)
const VHOST_SET_VRING_ADDR: u64 = 0x4028_af11; // _IOW(0xAF, 0x11, struct vhost_vring_addr)
const VHOST_SET_VRING_BASE: u64 = 0x4008_af12; // _IOW(0xAF, 0x12, struct vhost_vring_state)
const VHOST_GET_VRING_BASE: u64 = 0xc008_af12; // _IOWR(0xAF, 0x12, struct vhost_vring_state)
const VHOST_SET_VRING_KICK: u64 = 0x4008_af20; // _IOW(0xAF, 0x20, struct vhost_vring_file)
const VHOST_SET_VRING_CALL: u64 = 0x4008_af21; // _IOW(0xAF, 0x21, struct vhost_vring_file)
const VHOST_VSOCK_SET_GUEST_CID: u64 = 0x4008_af60; // _IOW(0xAF, 0x60, u64)
const VHOST_VSOCK_SET_RUNNING: u64 = 0x4004_af61; // _IOW(0xAF, 0x61, int)

/// `VHOST_F_LOG_ALL` is a vhost-internal (dirty logging) feature, not a virtio
/// device feature; never advertise it to the guest.
const VHOST_F_LOG_ALL: u64 = 1 << 26;

/// `VIRTIO_F_ACCESS_PLATFORM` tells the kernel that ring/buffer addresses must
/// be translated through a vhost IOTLB rather than used as direct GPAs. We do
/// not configure an IOTLB (the guest addresses its shared rings/buffers by GPA
/// and we translate them via the memory table), so negotiating this feature
/// makes every ring access fault with EFAULT. Never advertise or negotiate it.
const VIRTIO_F_ACCESS_PLATFORM: u64 = 1 << 33;

/// vhost features that must never be exposed to the guest or negotiated with
/// the kernel for this direct-mapped (no IOTLB) backend.
const MASKED_FEATURES: u64 = VHOST_F_LOG_ALL | VIRTIO_F_ACCESS_PLATFORM;

#[repr(C)]
#[derive(Copy, Clone, Default, IntoBytes, Immutable, KnownLayout)]
struct VhostVringState {
    index: u32,
    num: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default, IntoBytes, Immutable, KnownLayout)]
struct VhostVringAddr {
    index: u32,
    flags: u32,
    desc_user_addr: u64,
    used_user_addr: u64,
    avail_user_addr: u64,
    log_guest_addr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default, IntoBytes, Immutable, KnownLayout)]
struct VhostVringFile {
    index: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default, IntoBytes, Immutable, KnownLayout)]
struct VhostMemoryRegion {
    guest_phys_addr: u64,
    memory_size: u64,
    userspace_addr: u64,
    flags_padding: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default, IntoBytes, Immutable, KnownLayout)]
struct VhostMemoryHeader {
    nregions: u32,
    padding: u32,
}

/// Issue an ioctl with a pointer argument, mapping failure to an `io::Error`.
///
/// # Safety
///
/// `arg` must point to a valid object of the type the kernel expects for
/// `request`.
unsafe fn ioctl_ptr<T>(fd: RawFd, request: u64, arg: *const T) -> std::io::Result<()> {
    // SAFETY: caller guarantees `arg` matches `request`'s expected type.
    let r = unsafe { libc::ioctl(fd, request as _, arg) };
    if r < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// A guest-memory region's mapping into the openvmm process, used to build the
/// kernel's translation table and to translate ring guest-physical addresses
/// to host virtual addresses.
#[derive(Copy, Clone)]
struct Region {
    gpa: u64,
    hva: u64,
    len: u64,
}

/// Per-queue resources that must stay alive for as long as the kernel
/// references them. The kernel takes its own reference to the eventfds, but we
/// keep ours open too, and the call path may require a proxy task.
struct QueueKeep {
    _kick: Event,
    _call: Event,
    _proxy: Option<EventProxy>,
}

/// Kernel `vhost_vsock`-backed virtio-vsock device.
#[derive(InspectMut)]
pub struct VhostVsockDevice {
    guest_cid: u64,
    #[inspect(skip)]
    driver: VmTaskDriver,
    #[inspect(skip)]
    vhost: OwnedFd,
    #[inspect(hex)]
    kernel_features: u64,
    #[inspect(skip)]
    regions: Vec<Region>,
    #[inspect(skip)]
    keep: [Option<QueueKeep>; QUEUE_COUNT],
    #[inspect(skip)]
    started: [bool; QUEUE_COUNT],
    global_setup_done: bool,
    running: bool,
}

impl VhostVsockDevice {
    /// Open `/dev/vhost-vsock`, take ownership, and query the features the
    /// kernel supports.
    pub fn new(driver_source: &VmTaskDriverSource, guest_cid: u64) -> anyhow::Result<Self> {
        let driver = driver_source.simple();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/vhost-vsock")
            .context("failed to open /dev/vhost-vsock (is the vhost_vsock module loaded?)")?;
        let vhost: OwnedFd = file.into();
        let fd = vhost.as_raw_fd();

        // SAFETY: VHOST_SET_OWNER takes no argument.
        let r = unsafe { libc::ioctl(fd, VHOST_SET_OWNER as _) };
        if r < 0 {
            return Err(std::io::Error::last_os_error()).context("VHOST_SET_OWNER failed");
        }

        let mut kernel_features: u64 = 0;
        // SAFETY: VHOST_GET_FEATURES writes a u64 through the pointer.
        unsafe {
            ioctl_ptr(
                fd,
                VHOST_GET_FEATURES,
                std::ptr::from_mut(&mut kernel_features),
            )
        }
        .context("VHOST_GET_FEATURES failed")?;

        Ok(Self {
            guest_cid,
            driver,
            vhost,
            kernel_features: kernel_features & !MASKED_FEATURES,
            regions: Vec::new(),
            keep: [const { None }; QUEUE_COUNT],
            started: [false; QUEUE_COUNT],
            global_setup_done: false,
            running: false,
        })
    }

    fn fd(&self) -> RawFd {
        self.vhost.as_raw_fd()
    }

    /// Translate a guest-physical address to the host virtual address of its
    /// backing mapping.
    fn gpa_to_hva(&self, gpa: u64) -> anyhow::Result<u64> {
        for r in &self.regions {
            if gpa >= r.gpa && gpa < r.gpa + r.len {
                return Ok(r.hva + (gpa - r.gpa));
            }
        }
        anyhow::bail!("guest physical address {gpa:#x} is not in any mapped region")
    }

    /// One-time setup performed when the first queue is activated: program the
    /// negotiated features, the memory translation table and the guest CID.
    fn global_setup(
        &mut self,
        guest_memory: &GuestMemory,
        features: &VirtioDeviceFeatures,
    ) -> anyhow::Result<()> {
        let fd = self.fd();

        let negotiated = features.into_bits() & self.kernel_features;
        // SAFETY: VHOST_SET_FEATURES takes a u64.
        unsafe { ioctl_ptr(fd, VHOST_SET_FEATURES, &negotiated) }
            .context("VHOST_SET_FEATURES failed")?;

        // Capture the host mappings of guest RAM and hand them to the kernel as
        // the guest-physical -> host-virtual translation table.
        self.regions = guest_memory
            .mapped_regions()
            .into_iter()
            .map(|(gpa, ptr, len)| Region {
                gpa,
                hva: ptr as u64,
                len,
            })
            .collect();
        anyhow::ensure!(
            !self.regions.is_empty(),
            "guest memory has no host mapping; kernel vhost-vsock offload requires a mapped backing"
        );

        let mut buf = VhostMemoryHeader {
            nregions: self.regions.len() as u32,
            padding: 0,
        }
        .as_bytes()
        .to_vec();
        for r in &self.regions {
            buf.extend_from_slice(
                VhostMemoryRegion {
                    guest_phys_addr: r.gpa,
                    memory_size: r.len,
                    userspace_addr: r.hva,
                    flags_padding: 0,
                }
                .as_bytes(),
            );
        }
        // SAFETY: buf holds a valid `struct vhost_memory` with `nregions`
        // trailing regions.
        unsafe { ioctl_ptr(fd, VHOST_SET_MEM_TABLE, buf.as_ptr()) }
            .context("VHOST_SET_MEM_TABLE failed")?;

        // SAFETY: VHOST_VSOCK_SET_GUEST_CID takes a u64.
        unsafe { ioctl_ptr(fd, VHOST_VSOCK_SET_GUEST_CID, &self.guest_cid) }
            .context("VHOST_VSOCK_SET_GUEST_CID failed")?;

        self.global_setup_done = true;
        Ok(())
    }
}

impl VirtioDevice for VhostVsockDevice {
    fn traits(&self) -> DeviceTraits {
        DeviceTraits {
            device_id: VirtioDeviceType::VSOCK,
            device_features: VirtioDeviceFeatures::from_bits(self.kernel_features),
            max_queues: QUEUE_COUNT as u16,
            device_register_length: size_of::<VsockConfig>() as u32,
            ..Default::default()
        }
    }

    async fn read_registers_u32(&mut self, offset: u16) -> u32 {
        let config = VsockConfig {
            guest_cid: self.guest_cid.to_le(),
        };
        let bytes = config.as_bytes();
        let offset = offset as usize;
        if offset + 4 <= bytes.len() {
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        } else {
            0
        }
    }

    async fn write_registers_u32(&mut self, offset: u16, val: u32) {
        tracelimit::warn_ratelimited!(offset, val, "vhost-vsock: unexpected config write");
    }

    async fn start_queue(
        &mut self,
        idx: u16,
        resources: virtio::QueueResources,
        features: &VirtioDeviceFeatures,
        initial_state: Option<QueueState>,
    ) -> anyhow::Result<()> {
        let i = idx as usize;
        anyhow::ensure!(i < QUEUE_COUNT, "invalid queue index {idx}");
        anyhow::ensure!(!self.started[i], "virtio queue {idx} already started");

        if !self.global_setup_done {
            self.global_setup(&resources.guest_memory, features)?;
        }

        // Only rx/tx are serviced by the kernel; the event queue is accepted
        // but intentionally left unbacked.
        if idx == RX_QUEUE || idx == TX_QUEUE {
            let fd = self.fd();
            let p = &resources.params;

            let num = VhostVringState {
                index: idx as u32,
                num: p.size as u32,
            };
            // SAFETY: VHOST_SET_VRING_NUM takes a vhost_vring_state.
            unsafe { ioctl_ptr(fd, VHOST_SET_VRING_NUM, &num) }
                .with_context(|| format!("VHOST_SET_VRING_NUM (queue {idx}) failed"))?;

            let base_index = initial_state.map(|s| s.avail_index).unwrap_or(0);
            let base = VhostVringState {
                index: idx as u32,
                num: base_index as u32,
            };
            // SAFETY: VHOST_SET_VRING_BASE takes a vhost_vring_state.
            unsafe { ioctl_ptr(fd, VHOST_SET_VRING_BASE, &base) }
                .with_context(|| format!("VHOST_SET_VRING_BASE (queue {idx}) failed"))?;

            let addr = VhostVringAddr {
                index: idx as u32,
                flags: 0,
                desc_user_addr: self.gpa_to_hva(p.desc_addr)?,
                used_user_addr: self.gpa_to_hva(p.used_addr)?,
                avail_user_addr: self.gpa_to_hva(p.avail_addr)?,
                log_guest_addr: 0,
            };
            // SAFETY: VHOST_SET_VRING_ADDR takes a vhost_vring_addr.
            unsafe { ioctl_ptr(fd, VHOST_SET_VRING_ADDR, &addr) }
                .with_context(|| format!("VHOST_SET_VRING_ADDR (queue {idx}) failed"))?;

            // Guest QUEUE_NOTIFY -> kernel: the transport signals this eventfd
            // when the guest kicks the queue; the kernel waits on it.
            let kick = resources.event;
            let kick_file = VhostVringFile {
                index: idx as u32,
                fd: kick.as_fd().as_raw_fd(),
            };
            // SAFETY: VHOST_SET_VRING_KICK takes a vhost_vring_file.
            unsafe { ioctl_ptr(fd, VHOST_SET_VRING_KICK, &kick_file) }
                .with_context(|| format!("VHOST_SET_VRING_KICK (queue {idx}) failed"))?;

            // Kernel completion -> guest interrupt: obtain an eventfd that, when
            // signalled, delivers the guest interrupt (directly via an irqfd
            // route, or through a small proxy task).
            let (call, proxy) = resources
                .notify
                .event_or_proxy(&self.driver)
                .context("failed to obtain interrupt event")?;
            let call_file = VhostVringFile {
                index: idx as u32,
                fd: call.as_fd().as_raw_fd(),
            };
            // SAFETY: VHOST_SET_VRING_CALL takes a vhost_vring_file.
            unsafe { ioctl_ptr(fd, VHOST_SET_VRING_CALL, &call_file) }
                .with_context(|| format!("VHOST_SET_VRING_CALL (queue {idx}) failed"))?;

            self.keep[i] = Some(QueueKeep {
                _kick: kick,
                _call: call,
                _proxy: proxy,
            });
        }

        self.started[i] = true;

        // Start moving packets once both data-plane queues are up.
        if self.started[RX_QUEUE as usize] && self.started[TX_QUEUE as usize] && !self.running {
            let running: i32 = 1;
            // SAFETY: VHOST_VSOCK_SET_RUNNING takes an int.
            unsafe { ioctl_ptr(self.fd(), VHOST_VSOCK_SET_RUNNING, &running) }
                .context("VHOST_VSOCK_SET_RUNNING(1) failed")?;
            self.running = true;
        }

        Ok(())
    }

    async fn stop_queue(&mut self, idx: u16) -> Option<QueueState> {
        let i = idx as usize;
        if i >= QUEUE_COUNT || !self.started[i] {
            return None;
        }

        // Stop the kernel data plane before tearing down either queue.
        if self.running {
            let running: i32 = 0;
            // SAFETY: VHOST_VSOCK_SET_RUNNING takes an int.
            let _ = unsafe { ioctl_ptr(self.fd(), VHOST_VSOCK_SET_RUNNING, &running) };
            self.running = false;
        }

        let mut state = QueueState {
            avail_index: 0,
            used_index: 0,
        };
        if idx == RX_QUEUE || idx == TX_QUEUE {
            let mut base = VhostVringState {
                index: idx as u32,
                num: 0,
            };
            // SAFETY: VHOST_GET_VRING_BASE reads/writes a vhost_vring_state.
            if unsafe {
                ioctl_ptr(
                    self.fd(),
                    VHOST_GET_VRING_BASE,
                    std::ptr::from_mut(&mut base),
                )
            }
            .is_ok()
            {
                state.avail_index = base.num as u16;
                state.used_index = base.num as u16;
            }
        }

        self.keep[i] = None;
        self.started[i] = false;
        Some(state)
    }

    async fn reset(&mut self) {
        if self.running {
            let running: i32 = 0;
            // SAFETY: VHOST_VSOCK_SET_RUNNING takes an int.
            let _ = unsafe { ioctl_ptr(self.fd(), VHOST_VSOCK_SET_RUNNING, &running) };
            self.running = false;
        }
        self.keep = [const { None }; QUEUE_COUNT];
        self.started = [false; QUEUE_COUNT];
        self.global_setup_done = false;
    }
}
