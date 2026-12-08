//! `ID3D12Fence` on a timeline semaphore.
//!
//! D3D12's fence is a 64-bit value that queues and the CPU set and wait
//! for; a Vulkan timeline semaphore is the same, with one rule more: its
//! value only rises, and each signal must be above the value it finds.
//! So here a fence's value only rises: a signal at or below a value
//! already signalled (or issued for signalling, from a queue or the CPU)
//! adds nothing, and what waits for that value is let go by the signal
//! issued first ([`Timeline::issued`]). D3D12 lets a fence go down; a
//! title that counts on that is not served, and neither is one that
//! signals from the CPU above a value a queue has yet to signal (the
//! queue's signal would then find a higher value, which Vulkan forbids:
//! `VkSemaphoreSignalInfo`, "value must be less than the value of any
//! pending semaphore signal operation"). `larp-gpu` does neither: each of
//! its fences is signalled by one queue, in rising order.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use ash::vk;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows_core::{ComObject, implement};

use crate::d3d12::core::Timeline;
use crate::d3d12::device::Device;
use crate::d3d12::object::{Base, device_child};

/// `ID3D12Fence`.
#[implement(ID3D12Fence1, Agile = false)]
pub struct Fence {
    pub base: Base,
    pub device: ComObject<Device>,
    pub timeline: Arc<Timeline>,
    flags: D3D12_FENCE_FLAGS,
}

crate::d3d12::abi::object!(Fence, Fence_Impl, interface1_id3d12fence1: ID3D12Fence1_Vtbl {});

impl Fence {
    pub fn new(
        device: &ComObject<Device>,
        initial: u64,
        flags: D3D12_FENCE_FLAGS,
    ) -> windows_core::Result<Self> {
        Ok(Self {
            base: Base::default(),
            device: device.clone(),
            timeline: Arc::new(Timeline::new(device.core.vk.clone(), initial)?),
            flags,
        })
    }

    /// The value reached; `u64::MAX` once the device is lost, as D3D12's
    /// fences read after the device is removed.
    pub fn get_completed_value(&self) -> u64 {
        let core = &self.device.core;
        if core.lost() {
            return u64::MAX;
        }
        match self.timeline.value() {
            // A value nothing issued: the driver's way of saying the
            // device faulted, where no call returned an error.
            Ok(u64::MAX) if self.timeline.issued.load(Ordering::Acquire) != u64::MAX => {
                core.counter_lost();
                u64::MAX
            }
            Ok(v) => v,
            Err(r) => {
                let _ = core.failed(r);
                u64::MAX
            }
        }
    }

    /// Sets `event` once the fence reaches `value`: now where it has, else
    /// on the watcher thread when it does. A null event blocks the caller
    /// until then, as D3D12 does.
    fn set_event_on_completion(&self, value: u64, event: HANDLE) -> windows_core::Result<()> {
        if self.get_completed_value() >= value {
            if !event.is_invalid() && !event.0.is_null() {
                // SAFETY: the caller's event handle.
                unsafe { windows::Win32::System::Threading::SetEvent(event) }?;
            }
            return Ok(());
        }
        let core = &self.device.core;
        if event.0.is_null() {
            let semaphores = [self.timeline.raw];
            let values = [value];
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: a live semaphore, held by `self` across the wait.
            return unsafe { core.vk.raw().wait_semaphores(&info, u64::MAX) }
                .map_err(|r| core.failed(r).into());
        }
        core.set_event_at(self.timeline.clone(), value, event.0 as isize);
        Ok(())
    }

    /// Sets the fence from the CPU. A value at or below one already
    /// issued adds nothing (the module's rule).
    fn signal(&self, value: u64) -> windows_core::Result<()> {
        let core = &self.device.core;
        if core.lost() {
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        }
        // As a queue's signal: issued and signalled under the timeline's
        // lock, so signals reach the semaphore in the order of their
        // values.
        let _held = self
            .timeline
            .order
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.timeline.issued.fetch_max(value, Ordering::AcqRel) >= value {
            return Ok(());
        }
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.timeline.raw)
            .value(value);
        // SAFETY: a live semaphore; the value is above any issued before.
        unsafe { core.vk.raw().signal_semaphore(&info) }.map_err(|r| core.failed(r).into())
    }

    fn get_creation_flags(&self) -> D3D12_FENCE_FLAGS {
        self.flags
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        // The semaphore lives while a queue may still wait on or signal
        // it, and while the watcher holds it for an event; the private
        // data goes with it.
        let timeline = self.timeline.clone();
        let private = self.base.take();
        self.device.core.retire(move |_| {
            drop(timeline);
            drop(private);
        });
    }
}

device_child!(Fence_Impl);

impl ID3D12Pageable_Impl for Fence_Impl {}

impl ID3D12Fence_Impl for Fence_Impl {
    fn GetCompletedValue(&self) -> u64 {
        self.get_completed_value()
    }
    fn SetEventOnCompletion(&self, value: u64, hevent: HANDLE) -> windows_core::Result<()> {
        self.set_event_on_completion(value, hevent)
    }
    fn Signal(&self, value: u64) -> windows_core::Result<()> {
        self.signal(value)
    }
}

impl ID3D12Fence1_Impl for Fence_Impl {
    fn GetCreationFlags(&self) -> D3D12_FENCE_FLAGS {
        self.get_creation_flags()
    }
}
