//! Commands recorded into a list's command buffer by someone else: a
//! vendor library handed the `VkCommandBuffer` of an open list
//! ([`crate::vendor::interop`]).
//!
//! The list brackets them. Before, it ends what it has open in the
//! command buffer ([`crate::d3d12::bind::Binder::interrupt`]: the draw
//! path's rendering scope) and records a barrier from all work and its
//! writes to all later work, so whatever the list wrote is seen by the
//! foreign commands whatever barriers they record themselves (FidelityFX
//! names no access for a resource it is told is in `COMMON`). After, the
//! same barrier the other way, and everything the list had bound is
//! taken as gone: the foreign commands bound pipelines, descriptor sets
//! and push constants of their own, and set dynamic state.

use ash::vk;

use crate::d3d12::list::List;

/// A barrier from all work and its writes to all later work.
fn all_to_all(device: &ash::Device, command: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: a command buffer recording, outside a rendering scope (the
    // binder's interrupt ended any).
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        )
    };
}

impl List {
    /// Readies the open list's command buffer for commands it does not
    /// record, and gives it; `None` where the list is not open (noted for
    /// `Close`, as any call on a closed list).
    pub fn foreign_begin(&self) -> Option<vk::CommandBuffer> {
        let mut got = None;
        self.record(|device, command, _| {
            self.binder
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .interrupt(device, command);
            all_to_all(device, command);
            got = Some(command);
        });
        got
    }

    /// The foreign commands are done: their writes ordered before the
    /// list's next commands, and the list's bound state taken as gone.
    /// `false` where the list is not open.
    pub fn foreign_end(&self) -> bool {
        let mut ran = false;
        self.record(|device, command, _| {
            all_to_all(device, command);
            self.binder
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .interrupt(device, command);
            ran = true;
        });
        ran
    }
}
