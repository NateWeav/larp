//! The Vulkan objects behind the D3D12 ones, for vendor SDKs and
//! `larp-gpu`'s vendor code.
//!
//! Each function takes the D3D12 interface the caller holds and fails
//! cleanly (an error, nothing touched) for an object that is not one of
//! this crate's, a real D3D12 one for instance.
//!
//! * **Resources**: [`image`] (the `VkImage` and what its
//!   `VkImageCreateInfo` said), [`buffer`], [`image_view`] (made once per
//!   format and range, destroyed with the resource).
//! * **Lists**: [`begin_commands`] gives the `VkCommandBuffer` an open
//!   list records into, after ending what the list has open in it and
//!   ordering its earlier work; [`end_commands`] hands it back and makes
//!   the list bind everything again before its next draw or dispatch
//!   (the hook the list's binding state honours is
//!   [`crate::d3d12::bind::Binder::interrupt`]). Between the two the
//!   caller records what it likes, and keeps the list told of the layouts
//!   its images are in: [`layout_in_list`], [`move_to`], [`left_in`].
//! * **Queues**: [`queue`] (the `VkQueue` and its family) and
//!   [`with_queue`], which holds the queue while an SDK submits.
//! * **Swap chains**: [`presentation`] (the surface, swapchain and its
//!   images) and [`set_present_functions`], the seam for a library that
//!   replaces `vkAcquireNextImageKHR` and `vkQueuePresentKHR` (AMD's
//!   frame-generation swap chain).
//! * **The device**: [`handles`] (instance, physical device, device and
//!   both `GetProcAddr` functions; [`super::vulkan_device`] and
//!   [`super::amd::ffx_device_context`] give the same).
//!
//! **Layouts and FidelityFX.** FidelityFX's Vulkan backend takes the
//! resource state it is told as the image's current layout and moves the
//! image back to it when done ([`ffx_layout`] is its table). The layout
//! tracking keeps a colour texture a shader may read in `GENERAL`
//! (`COMMON`, `GENERIC_READ`, `SHADER_RESOURCE`: one layout for all,
//! [`crate::d3d12::texture::Image::read`]), so telling FidelityFX
//! `COMPUTE_READ` for such a texture would be a lie: it would move it
//! from `SHADER_READ_ONLY_OPTIMAL`, which it is not in. The caller does
//! one of two things for each resource: tell FidelityFX the state that
//! *is* the layout the image is in ([`ffx_state_now`]: `COMMON` for
//! `GENERAL`), or move the image into the layout of the state it wants to
//! tell ([`ready_for_ffx`]), which records the move and tells the list.
//! Either way the image is in the told layout when the SDK's commands
//! end, and the list knows it.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain;
use windows_core::Interface;

use crate::d3d12::draw::End;
use crate::d3d12::layout::record_moves;
use crate::d3d12::list::List;
use crate::d3d12::queue::Queue;
use crate::d3d12::resource::Resource;
use crate::d3d12::swapchain::{AcquireFn, PresentFn, Presentation, SwapChain};
use crate::d3d12::texture::Image;
use crate::d3d12::view::{ImageViewKey, image_view as cached_view};

fn resource_of(resource: &ID3D12Resource) -> Result<&Resource> {
    resource
        .cast_object_ref::<Resource>()
        .map(|r| &**r)
        .ok()
        .context("not a resource of larp-vk's D3D12")
}

fn texture_of(resource: &ID3D12Resource) -> Result<(&Resource, Arc<Image>)> {
    let r = resource_of(resource)?;
    let image = r.image.clone().context("a buffer, not a texture")?;
    Ok((r, image))
}

fn list_of(list: &ID3D12GraphicsCommandList) -> Result<&List> {
    list.cast_object_ref::<List>()
        .map(|l| &**l)
        .ok()
        .context("not a command list of larp-vk's D3D12")
}

fn queue_of(queue: &ID3D12CommandQueue) -> Result<&Queue> {
    queue
        .cast_object_ref::<Queue>()
        .map(|q| &**q)
        .ok()
        .context("not a command queue of larp-vk's D3D12")
}

fn swap_chain_of(swap_chain: &IDXGISwapChain) -> Result<&SwapChain> {
    swap_chain
        .cast_object_ref::<SwapChain>()
        .map(|s| &**s)
        .ok()
        .context("not a swap chain of larp-vk")
}

// ---------------------------------------------------------------------
// Resources.

/// What a texture's `VkImage` was made with: the facts an SDK's
/// description of an image asks for (FidelityFX's
/// `ffxApiGetImageResourceDescriptionVK` reads a `VkImageCreateInfo`).
#[derive(Clone)]
pub struct ImageFacts {
    pub image: vk::Image,
    pub format: vk::Format,
    pub ty: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    /// The formats it may be viewed in (`VkImageFormatListCreateInfo`),
    /// empty for its own alone.
    pub view_formats: Vec<vk::Format>,
}

impl ImageFacts {
    /// The facts as a `VkImageCreateInfo` (no chain; optimal tiling, as
    /// every texture here is).
    pub fn create_info(&self) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .flags(self.flags)
            .image_type(self.ty)
            .format(self.format)
            .extent(self.extent)
            .mip_levels(self.mips)
            .array_layers(self.layers)
            .samples(self.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
    }
}

/// The `VkImage` behind a texture, and what it was made with. Valid while
/// the resource lives (and the work using it runs: the deferred-destruction
/// rule, [`crate::d3d12::core`]).
pub fn image(resource: &ID3D12Resource) -> Result<ImageFacts> {
    let (_, i) = texture_of(resource)?;
    Ok(ImageFacts {
        image: i.raw,
        format: i.format,
        ty: i.ty,
        extent: i.extent,
        mips: i.mips,
        layers: i.layers,
        samples: i.samples,
        usage: i.usage,
        flags: i.flags,
        view_formats: i.logical.list.clone(),
    })
}

/// The `VkBuffer` behind a buffer, its size and device address.
pub fn buffer(resource: &ID3D12Resource) -> Result<(vk::Buffer, u64, u64)> {
    let r = resource_of(resource)?;
    ensure!(
        r.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER,
        "a texture, not a buffer"
    );
    Ok((r.buffer, r.desc.Width, r.address))
}

/// A view of a texture's image in `format` (its own or one of its list)
/// over `range`, for `usage` (a usage the image has): made the first time
/// it is asked for, kept with the resource and destroyed with it.
pub fn image_view(
    resource: &ID3D12Resource,
    ty: vk::ImageViewType,
    format: vk::Format,
    range: vk::ImageSubresourceRange,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageView> {
    let (r, i) = texture_of(resource)?;
    ensure!(
        format == i.format || i.logical.list.contains(&format),
        "a format the image is not viewed in"
    );
    ensure!(
        i.usage.contains(usage) && !usage.is_empty(),
        "a usage the image does not have"
    );
    let mips = if range.level_count == vk::REMAINING_MIP_LEVELS {
        i.mips.saturating_sub(range.base_mip_level)
    } else {
        range.level_count
    };
    let layers = if range.layer_count == vk::REMAINING_ARRAY_LAYERS {
        i.layers.saturating_sub(range.base_array_layer)
    } else {
        range.layer_count
    };
    ensure!(
        mips > 0
            && layers > 0
            && range.base_mip_level + mips <= i.mips
            && range.base_array_layer + layers <= i.layers
            && i.aspects().contains(range.aspect_mask)
            && !range.aspect_mask.is_empty(),
        "a range outside the image"
    );
    let key = ImageViewKey::new(
        ty,
        format,
        range.aspect_mask,
        (range.base_mip_level, mips),
        (range.base_array_layer, layers),
        [vk::ComponentSwizzle::IDENTITY; 4],
        usage,
    );
    cached_view(&r.device.textures, &i, key).map_err(anyhow::Error::msg)
}

// ---------------------------------------------------------------------
// Resource states and layouts.

/// FidelityFX's resource states (`FfxApiResourceState`, `ffx_api_types.h`
/// of the FSR SDK 2.4.0): bits, two of which name unions.
pub mod ffx {
    pub const COMMON: u32 = 1 << 0;
    pub const UNORDERED_ACCESS: u32 = 1 << 1;
    pub const COMPUTE_READ: u32 = 1 << 2;
    pub const PIXEL_READ: u32 = 1 << 3;
    pub const PIXEL_COMPUTE_READ: u32 = PIXEL_READ | COMPUTE_READ;
    pub const COPY_SRC: u32 = 1 << 4;
    pub const COPY_DEST: u32 = 1 << 5;
    pub const GENERIC_READ: u32 = COPY_SRC | COMPUTE_READ;
    pub const INDIRECT_ARGUMENT: u32 = 1 << 6;
    pub const PRESENT: u32 = 1 << 7;
    pub const RENDER_TARGET: u32 = 1 << 8;
    pub const DEPTH_ATTACHMENT: u32 = 1 << 9;
}

/// The layout FidelityFX's Vulkan backend takes each state of an image to
/// be in (`getVKImageLayoutFromResourceState` in `backend/vk/ffx_vk.cpp`):
/// what it moves the image from and back to.
pub const FFX_LAYOUTS: [(u32, vk::ImageLayout); 11] = [
    (ffx::COMMON, vk::ImageLayout::GENERAL),
    (ffx::GENERIC_READ, vk::ImageLayout::GENERAL),
    (ffx::UNORDERED_ACCESS, vk::ImageLayout::GENERAL),
    (ffx::COMPUTE_READ, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    (ffx::PIXEL_READ, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    (
        ffx::PIXEL_COMPUTE_READ,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    ),
    (ffx::COPY_SRC, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
    (ffx::COPY_DEST, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
    (ffx::PRESENT, vk::ImageLayout::PRESENT_SRC_KHR),
    (
        ffx::RENDER_TARGET,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    ),
    (
        ffx::DEPTH_ATTACHMENT,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    ),
];

/// A state an image is said to be in: D3D12's, or FidelityFX's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    D3d12(D3D12_RESOURCE_STATES),
    Ffx(u32),
}

/// The layout tracked plane `plane` of `image` is in when it is in
/// `state`: for a D3D12 state, the layout the tracking keeps for it
/// ([`Image::of_state`]: one per state, one for all shader reads);
/// for a FidelityFX state, the layout FidelityFX takes it to be in
/// ([`FFX_LAYOUTS`]), `None` for a state it has no image layout for
/// (`INDIRECT_ARGUMENT`, or several bits it has no entry for).
pub fn layout_of(image: &Image, plane: u32, state: State) -> Option<vk::ImageLayout> {
    match state {
        State::D3d12(s) => Some(image.of_state(plane, s)),
        State::Ffx(s) => ffx_layout(s),
    }
}

/// [`FFX_LAYOUTS`]' layout of FidelityFX state `state`.
pub fn ffx_layout(state: u32) -> Option<vk::ImageLayout> {
    FFX_LAYOUTS
        .iter()
        .find(|&&(s, _)| s == state)
        .map(|&(_, l)| l)
}

/// The FidelityFX state to tell for an image in `layout`, so that what it
/// is told is where the image is; `None` for a layout no FidelityFX state
/// names (a depth read-only layout): move it first ([`ready_for_ffx`]).
/// `GENERAL` is `COMMON` (the layout the tracking keeps `COMMON` and
/// shader reads in).
pub fn ffx_state_for(layout: vk::ImageLayout) -> Option<u32> {
    use vk::ImageLayout as L;
    Some(match layout {
        L::GENERAL => ffx::COMMON,
        L::SHADER_READ_ONLY_OPTIMAL => ffx::COMPUTE_READ,
        L::TRANSFER_SRC_OPTIMAL => ffx::COPY_SRC,
        L::TRANSFER_DST_OPTIMAL => ffx::COPY_DEST,
        L::COLOR_ATTACHMENT_OPTIMAL => ffx::RENDER_TARGET,
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => ffx::DEPTH_ATTACHMENT,
        L::PRESENT_SRC_KHR => ffx::PRESENT,
        _ => return None,
    })
}

/// Whether tracked plane `plane` of `image` may be in `layout`: what its
/// usage and aspects allow ([`Image::fit`]), and the combined depth and
/// stencil layouts FidelityFX names for a depth image.
fn allowed(image: &Image, plane: u32, layout: vk::ImageLayout) -> bool {
    use vk::ImageLayout as L;
    if layout == L::UNDEFINED || layout == L::PRESENT_SRC_KHR {
        return false;
    }
    if image.fit(plane, layout) == layout {
        return true;
    }
    !image.simultaneous
        && image.is_depth()
        && match layout {
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => image
                .usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL => image.usage.intersects(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            ),
            _ => false,
        }
}

// ---------------------------------------------------------------------
// Lists.

/// The `VkCommandBuffer` the open list records into, for commands of the
/// caller's: the list's earlier work and writes are ordered before them,
/// and what it has open in the buffer is ended. To be followed by
/// [`end_commands`] before the list records again. The layouts the
/// caller's commands move images to are to be told to the list
/// ([`left_in`], or made with [`move_to`]).
pub fn begin_commands(list: &ID3D12GraphicsCommandList) -> Result<vk::CommandBuffer> {
    list_of(list)?
        .foreign_begin()
        .context("the list is not open")
}

/// The caller's commands are done: their writes ordered before the list's
/// next commands, and the list's pipeline, descriptor bindings, push
/// constants and dynamic state set again before its next draw or
/// dispatch.
pub fn end_commands(list: &ID3D12GraphicsCommandList) -> Result<()> {
    ensure!(list_of(list)?.foreign_end(), "the list is not open");
    Ok(())
}

/// Runs `f` with the list's tracking of `resource`'s layouts, recording
/// into its command buffer.
fn tracked<T>(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    f: impl FnOnce(
        &ash::Device,
        vk::CommandBuffer,
        &mut crate::d3d12::layout::Tracker,
        &Arc<Image>,
    ) -> Result<T>,
) -> Result<T> {
    let l = list_of(list)?;
    let (_, image) = texture_of(resource)?;
    let mut out = None;
    l.with_textures(End::Foreign, |device, command, _, textures| {
        out = Some(f(device, command, &mut textures.tracker, &image));
    });
    out.context("the list is not open")?
}

/// The layout D3D12 subresource `subresource` of `resource` is in at this
/// point of the list, `None` where the list has not touched it: it is
/// then in whatever the lists before it leave it in, the layout of the
/// state the title has it in ([`layout_of`]).
pub fn layout_in_list(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    subresource: u32,
) -> Result<Option<vk::ImageLayout>> {
    tracked(list, resource, |_, _, tracker, image| {
        ensure!(subresource < image.subresources(), "no such subresource");
        Ok(tracker.current(image, image.unit(subresource)))
    })
}

/// Tells the list that commands of the caller's left every subresource of
/// `resource` in `layout`. A subresource the list had not touched is
/// taken to have entered in any layout: [`move_to`] (or a D3D12 barrier)
/// first where its contents matter.
pub fn left_in(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    layout: vk::ImageLayout,
) -> Result<()> {
    tracked(list, resource, |_, _, tracker, image| {
        for plane in 0..image.tracked_planes {
            ensure!(
                allowed(image, plane, layout),
                "a layout the image may not be in"
            );
        }
        let units: Vec<u32> = (0..image.units()).collect();
        tracker.moved(image, &units, layout);
        Ok(())
    })
}

/// Moves every subresource of `resource` into `layout`, recorded in the
/// list and known to it. `now` is the D3D12 state the title has it in at
/// this point: a subresource the list has not touched is taken to be in
/// that state's layout (and the submission puts it there first); one it
/// has touched is in the layout the list has it in.
pub fn move_to(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    now: D3D12_RESOURCE_STATES,
    layout: vk::ImageLayout,
) -> Result<()> {
    tracked(list, resource, |device, command, tracker, image| {
        for plane in 0..image.tracked_planes {
            ensure!(
                allowed(image, plane, layout),
                "a layout the image may not be in"
            );
        }
        let units: Vec<u32> = (0..image.units()).collect();
        let moves = tracker.barrier(
            image,
            units,
            |unit| image.of_state(image.unit_split(unit).2, now),
            |_| layout,
            false,
        );
        record_moves(device, command, image, &moves);
        Ok(())
    })
}

/// Moves every subresource of `resource` back into the layout the tracking
/// keeps D3D12 state `now` in ([`layout_of`]): where the title takes it to
/// be after a [`move_to`] or [`ready_for_ffx`] made for a vendor's
/// commands. `now` as for [`move_to`].
pub fn back_to_state(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    now: D3D12_RESOURCE_STATES,
) -> Result<()> {
    tracked(list, resource, |device, command, tracker, image| {
        let units: Vec<u32> = (0..image.units()).collect();
        let of_state = |unit: u32| image.of_state(image.unit_split(unit).2, now);
        let moves = tracker.barrier(image, units, of_state, of_state, false);
        record_moves(device, command, image, &moves);
        Ok(())
    })
}

/// Moves `resource` into the layout FidelityFX takes `ffx_state` to be
/// ([`ffx_layout`]), recorded in the list and known to it, so that state
/// may be told to FidelityFX truthfully; `now` as for [`move_to`]. The
/// layout it is in now.
pub fn ready_for_ffx(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    now: D3D12_RESOURCE_STATES,
    ffx_state: u32,
) -> Result<vk::ImageLayout> {
    let Some(layout) = ffx_layout(ffx_state) else {
        bail!("FidelityFX has no image layout for state {ffx_state:#x}");
    };
    move_to(list, resource, now, layout)?;
    Ok(layout)
}

/// The FidelityFX state that is the layout `resource` is in at this point
/// of the list (or, untouched, the layout of D3D12 state `now`): what to
/// tell FidelityFX without moving it. An error where its subresources are
/// in different layouts, or in one FidelityFX has no state for.
pub fn ffx_state_now(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    now: D3D12_RESOURCE_STATES,
) -> Result<u32> {
    tracked(list, resource, |_, _, tracker, image| {
        let mut layouts = (0..image.units()).map(|u| {
            tracker
                .current(image, u)
                .unwrap_or_else(|| image.of_state(image.unit_split(u).2, now))
        });
        let first = layouts.next().context("an image of no subresources")?;
        ensure!(
            layouts.all(|l| l == first),
            "its subresources are in different layouts"
        );
        ffx_state_for(first)
            .with_context(|| format!("FidelityFX has no state for layout {}", first.as_raw()))
    })
}

// ---------------------------------------------------------------------
// Queues.

/// The `VkQueue` behind a queue and its family. Vulkan wants a queue used
/// by one thread at a time: submit to it within [`with_queue`].
pub fn queue(queue: &ID3D12CommandQueue) -> Result<(vk::Queue, u32)> {
    with_queue(queue, |q, family| (q, family))
}

/// Runs `f` with the `VkQueue` behind `queue` held, and its family: what
/// an SDK submits or presents within. Work it submits is ordered before
/// the queue's later D3D12 work, and an empty submission after `f` brings
/// it under the deferred-destruction rule ([`crate::d3d12::core`]): an
/// object of ours let go after this call waits for it.
pub fn with_queue<T>(queue: &ID3D12CommandQueue, f: impl FnOnce(vk::Queue, u32) -> T) -> Result<T> {
    let q = queue_of(queue)?;
    let core = &q.device.core;
    let slot = &core.slots[q.slot];
    let out = core.vk.queues()[slot.queue].with(|raw| f(raw, slot.family));
    core.submit(q.slot, &[], &[], &[])
        .map_err(|e| anyhow::anyhow!("the submission after the caller's failed: {e}"))?;
    Ok(out)
}

// ---------------------------------------------------------------------
// Swap chains.

/// The surface, swapchain and images behind a swap chain of
/// [`crate::d3d12::create_swap_chain`]. Valid until its next `Present`,
/// `ResizeBuffers` or `SetColorSpace1` (`generation` says whether the
/// swapchain was made again since).
pub fn presentation(swap_chain: &IDXGISwapChain) -> Result<Presentation> {
    Ok(swap_chain_of(swap_chain)?.presentation())
}

/// Puts `acquire` and `present` in place of `vkAcquireNextImageKHR` and
/// `vkQueuePresentKHR` for the swap chain's presents from here on; `None`
/// puts the loader's back. They are called with the arguments those take,
/// on the swap chain's swapchain and queue, with the swap chain's lock and
/// (for `present`) the queue held.
pub fn set_present_functions(
    swap_chain: &IDXGISwapChain,
    acquire: Option<AcquireFn>,
    present: Option<PresentFn>,
) -> Result<()> {
    swap_chain_of(swap_chain)?.set_present_functions(acquire, present);
    Ok(())
}

// ---------------------------------------------------------------------
// The device.

/// The Vulkan handles behind a device, and the functions that find the
/// rest. Valid while the device lives.
#[derive(Clone, Copy)]
pub struct Handles {
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

/// [`Handles`] of a device of [`crate::d3d12::create_device`].
pub fn handles(device: &ID3D12Device) -> Result<Handles> {
    let vk = super::vulkan_device(device).context("not a device of larp-vk's D3D12")?;
    let instance = vk.instance();
    Ok(Handles {
        instance: instance.raw().handle(),
        physical_device: vk.adapter.physical,
        device: vk.raw().handle(),
        get_instance_proc_addr: instance.entry().static_fn().get_instance_proc_addr,
        get_device_proc_addr: instance.raw().fp_v1_0().get_device_proc_addr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fidelityfx_states_name_the_layouts_its_backend_assumes() {
        use vk::ImageLayout as L;
        for (state, layout) in [
            (ffx::COMMON, L::GENERAL),
            (ffx::GENERIC_READ, L::GENERAL),
            (ffx::UNORDERED_ACCESS, L::GENERAL),
            (ffx::COMPUTE_READ, L::SHADER_READ_ONLY_OPTIMAL),
            (ffx::PIXEL_READ, L::SHADER_READ_ONLY_OPTIMAL),
            (ffx::PIXEL_COMPUTE_READ, L::SHADER_READ_ONLY_OPTIMAL),
            (ffx::COPY_SRC, L::TRANSFER_SRC_OPTIMAL),
            (ffx::COPY_DEST, L::TRANSFER_DST_OPTIMAL),
            (ffx::RENDER_TARGET, L::COLOR_ATTACHMENT_OPTIMAL),
            (ffx::DEPTH_ATTACHMENT, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            (ffx::PRESENT, L::PRESENT_SRC_KHR),
        ] {
            assert!(ffx_layout(state) == Some(layout), "state {state:#x}");
        }
        assert!(ffx_layout(ffx::INDIRECT_ARGUMENT).is_none());
        assert!(ffx_layout(ffx::COPY_DEST | ffx::RENDER_TARGET).is_none());
    }

    #[test]
    fn the_state_told_for_a_layout_is_one_whose_layout_it_is() {
        use vk::ImageLayout as L;
        for l in [
            L::GENERAL,
            L::SHADER_READ_ONLY_OPTIMAL,
            L::TRANSFER_SRC_OPTIMAL,
            L::TRANSFER_DST_OPTIMAL,
            L::COLOR_ATTACHMENT_OPTIMAL,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            L::PRESENT_SRC_KHR,
        ] {
            let s = ffx_state_for(l).expect("a state");
            assert!(ffx_layout(s) == Some(l));
        }
        // A colour texture a shader reads is in `GENERAL` here: `COMMON`,
        // never `COMPUTE_READ`.
        assert_eq!(ffx_state_for(L::GENERAL), Some(ffx::COMMON));
        assert_eq!(ffx_state_for(L::DEPTH_READ_ONLY_OPTIMAL), None);
    }
}
