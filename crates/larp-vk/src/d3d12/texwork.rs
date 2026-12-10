//! Texture work on lists: barriers on textures, copies, clears, resolves
//! and the render targets a list is given.
//!
//! Every command asks the list's [`Tracker`] for the layout its
//! subresources are in ([`crate::d3d12::layout`]) and records the moves
//! it needs around itself. Commands that render (clears of targets,
//! resolves through a render pass) begin and end a rendering scope of
//! their own: the pipeline part ends any scope it has open before them.
//!
//! **For the other parts.** [`Textures`] is the list's texture state
//! (`List::with_textures` gives it, with the command buffer, in the
//! list's recording state):
//! * [`Textures::targets`]: the render targets `OMSetRenderTargets` set
//!   (the draw path readies them for its rendering scopes and moves them
//!   back after: [`crate::d3d12::draw`]);
//! * [`Tracker::current`] and [`Tracker::ensure`]: the layout a
//!   subresource is in at this point of the list, and moving it into one a
//!   use allows (shader reads, storage, presentation, an SDK's use);
//!   [`Tracker::moved`]: telling the list commands of someone else's left
//!   it in another.
//!
//! `D24_UNORM_S8_UINT` copies of the depth plane through a buffer where
//! the image stands in as `D32_SFLOAT_S8_UINT` are converted
//! ([`crate::d3d12::convert24`]).
//!
//! Copies between a depth and a colour texture of one texel size (D3D12
//! copies between `R16_TYPELESS` or `R32_TYPELESS` made as depth and as
//! colour), and between two depth textures of two formats, go through a
//! scratch buffer: Vulkan copies images of one aspect kind and depth
//! images of one format only. A list's such copies take its one scratch
//! buffer again ([`Textures::scratch_for`]), and a copy larger than
//! [`SCRATCH_BAND`] goes through it in bands.
//!
//! What is not done: such copies of the `D24_UNORM_S8_UINT` stand-in or of
//! texels of two sizes, and resolves of integer formats or of depth to
//! another place, are refused (said at error level).

use std::sync::Arc;

use ash::vk;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
use windows_core::{Interface, Ref};

use crate::convert::format::{self, Sample};
use crate::d3d12::draw::End;
use crate::d3d12::layout::{self, Summary, Tracker, Use};
use crate::d3d12::list::{List, accesses, stages};
use crate::d3d12::resource::Resource;
use crate::d3d12::texture::{Image, Shared};
use crate::d3d12::view::{self, Desc, ImageViewKey, Target};

/// The render targets of a list (`OMSetRenderTargets`).
#[derive(Clone, Default)]
pub struct Targets {
    pub colors: Vec<Option<Arc<Target>>>,
    pub depth: Option<Arc<Target>>,
}

impl Targets {
    /// Whether `other` sets the same views in the same slots (with the
    /// same read-only depth and stencil): a view is the image's, kept
    /// alive by the target held here, so an equal handle is the same view.
    pub fn same(&self, other: &Targets) -> bool {
        let same = |a: &Option<Arc<Target>>, b: &Option<Arc<Target>>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.view == b.view
                        && a.read_only_depth == b.read_only_depth
                        && a.read_only_stencil == b.read_only_stencil)
            }
            _ => false,
        };
        self.colors.len() == other.colors.len()
            && self
                .colors
                .iter()
                .zip(&other.colors)
                .all(|(a, b)| same(a, b))
            && same(&self.depth, &other.depth)
    }
}

/// A list's texture state.
#[derive(Default)]
pub struct Textures {
    pub tracker: Tracker,
    pub targets: Targets,
    /// Buffers depth conversions go through, kept until the list is reset
    /// (a closed list may run again).
    pub(crate) scratch: Vec<crate::d3d12::convert24::Scratch>,
    /// The one of `scratch` the next copy through a buffer takes again
    /// ([`Textures::scratch_for`]).
    reused: Option<usize>,
}

impl Textures {
    /// The list is reset: nothing tracked, no targets.
    pub(crate) fn reset(&mut self) {
        self.tracker.clear();
        self.targets = Targets::default();
        self.scratch.clear();
        self.reused = None;
    }

    /// A scratch buffer of at least `size` bytes for a copy through one,
    /// and whether an earlier copy of this recording used it. The list's
    /// copies take the one buffer again while it is large enough: its
    /// commands run in order on one queue, and each copy begins with a
    /// barrier after what came before in that buffer. Buffers are made in
    /// sizes of powers of two (at most [`SCRATCH_BAND`] where the copy is
    /// cut in bands), so that the pool's few sizes serve every list.
    pub(crate) fn scratch_for(
        &mut self,
        core: &Arc<crate::d3d12::core::Core>,
        size: u64,
    ) -> Option<(vk::Buffer, bool)> {
        if let Some(s) = self.reused.and_then(|i| self.scratch.get(i))
            && s.size() >= size
        {
            return Some((s.buffer(), true));
        }
        let s = crate::d3d12::convert24::Scratch::new(core, size.next_power_of_two())?;
        let buffer = s.buffer();
        self.scratch.push(s);
        self.reused = Some(self.scratch.len() - 1);
        Some((buffer, false))
    }

    /// The list is closed: its summary for the submissions
    /// ([`layout::join`]).
    pub(crate) fn close(&mut self) -> Arc<Summary> {
        Arc::new(self.tracker.finish())
    }
}

/// The resource `r` is, where it is one of ours.
fn ours<'a>(r: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = r.as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

/// The resource of a copy location or barrier, where it is one of ours.
fn ours_md(r: &std::mem::ManuallyDrop<Option<ID3D12Resource>>) -> Option<&Resource> {
    let r = (**r).as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

/// The tracked subresources of a D3D12 subresource index (all of them for
/// `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`).
fn units_of_index(image: &Image, index: u32) -> Vec<u32> {
    if index == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
        (0..image.units()).collect()
    } else if index < image.subresources() {
        vec![image.unit(index)]
    } else {
        Vec::new()
    }
}

/// The tracked subresources of an enhanced barrier's range.
fn units_of_range(image: &Image, r: &D3D12_BARRIER_SUBRESOURCE_RANGE) -> Vec<u32> {
    if r.NumMipLevels == 0 {
        return units_of_index(image, r.IndexOrFirstMipLevel);
    }
    let clamp =
        |first: u32, n: u32, total: u32| first.min(total)..first.saturating_add(n).min(total);
    let mut out = Vec::new();
    for plane in clamp(r.FirstPlane, r.NumPlanes.max(1), image.planes) {
        for layer in clamp(r.FirstArraySlice, r.NumArraySlices.max(1), image.layers) {
            for mip in clamp(r.IndexOrFirstMipLevel, r.NumMipLevels, image.mips) {
                out.push(image.unit_of(mip, layer, plane));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// D3D12's legacy states that only read (`GENERIC_READ` is a sum of them).
const READ_STATES: i32 = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
    | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
    | D3D12_RESOURCE_STATE_DEPTH_READ.0
    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
    | D3D12_RESOURCE_STATE_COPY_SOURCE.0
    | D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0
    | D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE.0;

/// Whether `s` is a state of reads only (`COMMON`, which D3D12 promotes
/// to writes, is not).
fn reads(s: D3D12_RESOURCE_STATES) -> bool {
    s.0 != 0 && s.0 & !READ_STATES == 0
}

/// D3D12's accesses that only read.
const READ_ACCESSES: i32 = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
    | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
    | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0;

/// Whether `a` is an access of reads only (not `COMMON`, nor
/// `NO_ACCESS`, which a barrier ordering execution alone names).
fn reads_access(a: D3D12_BARRIER_ACCESS) -> bool {
    a.0 != 0 && a.0 & !READ_ACCESSES == 0
}

impl List {
    /// Whether a legacy `ResourceBarrier` call needs nothing of Vulkan:
    /// every barrier the begin half of a split one (its end half orders
    /// the work), or a transition between states that only read whose
    /// subresources keep their layout and have no write of the list's own
    /// commands pending. Such a call records nothing and leaves a
    /// rendering scope open; its transitions are noted (the tracker learns
    /// the layouts the title names, which submissions join on: rule 4 of
    /// [`crate::d3d12::layout`]). D3D12 asks for these barriers; Vulkan
    /// orders reads after reads without one ("read-after-read" is no
    /// hazard: *Synchronization and Cache Control*).
    pub(crate) fn needless_transitions(&self, barriers: &[D3D12_RESOURCE_BARRIER]) -> bool {
        let live = || {
            barriers
                .iter()
                .filter(|b| b.Flags.0 & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 == 0)
        };
        self.with_open(|o| {
            let tracker = &o.textures.tracker;
            for b in live() {
                if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                    return false;
                }
                // SAFETY: the member the barrier's type names.
                let tr = unsafe { &b.Anonymous.Transition };
                if !reads(tr.StateBefore) || !reads(tr.StateAfter) {
                    return false;
                }
                let Some(r) = ours_md(&tr.pResource) else {
                    return false;
                };
                if let Some(image) = &r.image {
                    let kept = units_of_index(image, tr.Subresource).iter().all(|&u| {
                        let plane = image.unit_split(u).2;
                        let now = tracker
                            .current(image, u)
                            .unwrap_or_else(|| image.of_state(plane, tr.StateBefore));
                        now == image.of_state(plane, tr.StateAfter) && !tracker.is_written(image, u)
                    });
                    if !kept {
                        return false;
                    }
                }
            }
            for b in live() {
                // SAFETY: as above (transitions only, checked).
                let tr = unsafe { &b.Anonymous.Transition };
                if let Some(image) = ours_md(&tr.pResource).and_then(|r| r.image.clone()) {
                    let (before, after) = (tr.StateBefore, tr.StateAfter);
                    o.textures.tracker.barrier(
                        &image,
                        units_of_index(&image, tr.Subresource),
                        |u| image.of_state(image.unit_split(u).2, before),
                        |u| image.of_state(image.unit_split(u).2, after),
                        false,
                    );
                }
            }
            o.scopes.kept(End::Barrier);
            true
        })
        // A list not open: noted for `Close` already, nothing to record.
        .unwrap_or(true)
    }

    /// [`List::needless_transitions`] for an enhanced `Barrier` call:
    /// global and buffer barriers between accesses that only read (or
    /// with no sync on either side), texture barriers likewise, keeping
    /// every layout and discarding nothing; the begin halves of split
    /// texture barriers.
    pub(crate) fn needless_barrier(&self, groups: &[D3D12_BARRIER_GROUP]) -> bool {
        let textures = |g: &D3D12_BARRIER_GROUP| -> &[D3D12_TEXTURE_BARRIER] {
            // SAFETY: the union member the group's type names, `n` of
            // them (the caller's word).
            unsafe {
                std::slice::from_raw_parts(g.Anonymous.pTextureBarriers, g.NumBarriers as usize)
            }
        };
        let live = |b: &D3D12_TEXTURE_BARRIER| b.SyncAfter.0 & D3D12_BARRIER_SYNC_SPLIT.0 == 0;
        let free = |before: D3D12_BARRIER_SYNC, after: D3D12_BARRIER_SYNC, a, b| {
            (before == D3D12_BARRIER_SYNC_NONE && after == D3D12_BARRIER_SYNC_NONE)
                || (reads_access(a) && reads_access(b))
        };
        self.with_open(|o| {
            let tracker = &o.textures.tracker;
            for g in groups {
                let n = g.NumBarriers as usize;
                let ok = match g.Type {
                    D3D12_BARRIER_TYPE_GLOBAL => {
                        // SAFETY: as above.
                        let list =
                            unsafe { std::slice::from_raw_parts(g.Anonymous.pGlobalBarriers, n) };
                        list.iter()
                            .all(|b| free(b.SyncBefore, b.SyncAfter, b.AccessBefore, b.AccessAfter))
                    }
                    D3D12_BARRIER_TYPE_BUFFER => {
                        // SAFETY: as above.
                        let list =
                            unsafe { std::slice::from_raw_parts(g.Anonymous.pBufferBarriers, n) };
                        list.iter()
                            .all(|b| free(b.SyncBefore, b.SyncAfter, b.AccessBefore, b.AccessAfter))
                    }
                    D3D12_BARRIER_TYPE_TEXTURE => textures(g).iter().filter(|b| live(b)).all(|b| {
                        let discard = b.Flags.0 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 != 0
                            || b.LayoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED;
                        let Some(image) = ours_md(&b.pResource).and_then(|r| r.image.as_ref())
                        else {
                            return false;
                        };
                        !discard
                            && reads_access(b.AccessBefore)
                            && reads_access(b.AccessAfter)
                            && units_of_range(image, &b.Subresources).iter().all(|&u| {
                                let plane = image.unit_split(u).2;
                                let now = tracker
                                    .current(image, u)
                                    .unwrap_or_else(|| image.of_layout(plane, b.LayoutBefore));
                                now == image.of_layout(plane, b.LayoutAfter)
                                    && !tracker.is_written(image, u)
                            })
                    }),
                    _ => true,
                };
                if !ok {
                    return false;
                }
            }
            for g in groups
                .iter()
                .filter(|g| g.Type == D3D12_BARRIER_TYPE_TEXTURE)
            {
                for b in textures(g).iter().filter(|b| live(b)) {
                    if let Some(image) = ours_md(&b.pResource).and_then(|r| r.image.clone()) {
                        let (lb, la) = (b.LayoutBefore, b.LayoutAfter);
                        o.textures.tracker.barrier(
                            &image,
                            units_of_range(&image, &b.Subresources),
                            |u| image.of_layout(image.unit_split(u).2, lb),
                            |u| image.of_layout(image.unit_split(u).2, la),
                            false,
                        );
                    }
                }
            }
            o.scopes.kept(End::Barrier);
            true
        })
        .unwrap_or(true)
    }

    /// The textures of a legacy `ResourceBarrier` call: transitions (the
    /// end half of a split one, or a whole one) and unordered access
    /// barriers on textures. Buffers' are the caller's.
    pub(crate) fn texture_transitions(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        self.with_textures(End::Barrier, |device, command, _, t| {
            let mut out = Vec::new();
            for b in barriers {
                if b.Flags.0 & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 != 0 {
                    continue;
                }
                if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                    continue;
                }
                // SAFETY: the member the barrier's type names.
                let tr = unsafe { &b.Anonymous.Transition };
                let Some(image) = ours_md(&tr.pResource).and_then(|r| r.image.clone()) else {
                    continue;
                };
                let units = units_of_index(&image, tr.Subresource);
                let before = tr.StateBefore;
                let after = tr.StateAfter;
                let moves = t.tracker.barrier(
                    &image,
                    units,
                    |u| image.of_state(image.unit_split(u).2, before),
                    |u| image.of_state(image.unit_split(u).2, after),
                    false,
                );
                // From all work and its writes to all work: a legacy
                // transition names states, not stages (and all commands is
                // a stage of every queue).
                out.extend(layout::barriers(
                    &image,
                    &moves,
                    layout::Scope::ALL_BEFORE,
                    layout::Scope::ALL_AFTER,
                ));
            }
            if !out.is_empty() {
                // SAFETY: recording; the images are live (the title's
                // promise until the list has run).
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().image_memory_barriers(&out),
                    )
                };
            }
        });
    }

    /// The texture groups of an enhanced `Barrier` call.
    pub(crate) fn texture_barriers(&self, list: &[D3D12_TEXTURE_BARRIER]) {
        let caps = *self.device.core.vk.caps();
        self.with_textures(End::Barrier, |device, command, pool, t| {
            let mut out = Vec::new();
            for b in list {
                // The begin half of a split barrier: nothing yet.
                if b.SyncAfter.0 & D3D12_BARRIER_SYNC_SPLIT.0 != 0 {
                    continue;
                }
                let Some(image) = ours_md(&b.pResource).and_then(|r| r.image.clone()) else {
                    continue;
                };
                let units = units_of_range(&image, &b.Subresources);
                let discard = b.Flags.0 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 != 0
                    || b.LayoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED;
                let (lb, la) = (b.LayoutBefore, b.LayoutAfter);
                let moves = t.tracker.barrier(
                    &image,
                    units,
                    |u| image.of_layout(image.unit_split(u).2, lb),
                    |u| image.of_layout(image.unit_split(u).2, la),
                    discard,
                );
                let (src_access, dst_access) = accesses(b.AccessBefore, b.AccessAfter);
                let mut src_stages = stages(b.SyncBefore, pool.graphics, &caps);
                let mut dst_stages = stages(b.SyncAfter, pool.graphics, &caps);
                // A layout move with no stage on a side still has to be
                // ordered with the work that used the old layout here
                // (the list's own moves) and the work after.
                if moves.iter().any(|m| m.old != m.new) {
                    if src_stages == vk::PipelineStageFlags2::NONE {
                        src_stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                    }
                    if dst_stages == vk::PipelineStageFlags2::NONE {
                        dst_stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                    }
                }
                let src_access = if src_stages == vk::PipelineStageFlags2::NONE {
                    vk::AccessFlags2::NONE
                } else {
                    src_access
                };
                let dst_access = if dst_stages == vk::PipelineStageFlags2::NONE {
                    vk::AccessFlags2::NONE
                } else {
                    dst_access
                };
                out.extend(layout::barriers(
                    &image,
                    &moves,
                    layout::Scope {
                        stages: src_stages,
                        access: src_access,
                    },
                    layout::Scope {
                        stages: dst_stages,
                        access: dst_access,
                    },
                ));
            }
            if !out.is_empty() {
                // SAFETY: recording; the images are live.
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().image_memory_barriers(&out),
                    )
                };
            }
        });
    }

    /// `CopyTextureRegion`.
    pub(crate) fn copy_texture_region(
        &self,
        dst: &D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        src: &D3D12_TEXTURE_COPY_LOCATION,
        region: Option<&D3D12_BOX>,
    ) {
        let (Some(d), Some(s)) = (ours_md(&dst.pResource), ours_md(&src.pResource)) else {
            return self.fail_texture("CopyTextureRegion of a resource not of this device");
        };
        let shared = &self.device.textures;
        let placed = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        let index = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        match (dst.Type, src.Type, &d.image, &s.image) {
            (i, p, Some(image), None) if i == index && p == placed => {
                // SAFETY: the members the types name.
                let (sub, fp) = unsafe {
                    (
                        dst.Anonymous.SubresourceIndex,
                        src.Anonymous.PlacedFootprint,
                    )
                };
                self.buffer_image(shared, image, sub, s, &fp, (x, y, z), region, true);
            }
            (p, i, None, Some(image)) if i == index && p == placed => {
                // SAFETY: as above.
                let (sub, fp) = unsafe {
                    (
                        src.Anonymous.SubresourceIndex,
                        dst.Anonymous.PlacedFootprint,
                    )
                };
                self.buffer_image(shared, image, sub, d, &fp, (x, y, z), region, false);
            }
            (i1, i2, Some(di), Some(si)) if i1 == index && i2 == index => {
                // SAFETY: as above.
                let (dsub, ssub) = unsafe {
                    (
                        dst.Anonymous.SubresourceIndex,
                        src.Anonymous.SubresourceIndex,
                    )
                };
                self.image_image(di, dsub, (x, y, z), si, ssub, region);
            }
            _ => self.fail_texture("CopyTextureRegion between locations D3D12 does not copy"),
        }
    }

    /// `CopyTextureRegion` as the COM method has it.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn copy_texture_region_raw(
        &self,
        dst: *const D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        src: *const D3D12_TEXTURE_COPY_LOCATION,
        region: *const D3D12_BOX,
    ) {
        // SAFETY: the caller passes two locations and a box or null.
        let (d, s, b) = unsafe { (dst.as_ref(), src.as_ref(), region.as_ref()) };
        match (d, s) {
            (Some(d), Some(s)) => self.copy_texture_region(d, x, y, z, s, b),
            _ => self.fail_texture("CopyTextureRegion without a location"),
        }
    }

    /// `ResolveSubresourceRegion` as the COM method has it.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn resolve_region_raw(
        &self,
        dst: Ref<ID3D12Resource>,
        dsub: u32,
        at: (u32, u32),
        src: Ref<ID3D12Resource>,
        ssub: u32,
        rect: *const RECT,
        format: DXGI_FORMAT,
        mode: D3D12_RESOLVE_MODE,
    ) {
        // SAFETY: the caller passes a rect or null.
        let rect = unsafe { rect.as_ref() };
        self.resolve(dst, dsub, at, src, ssub, rect, format, mode)
    }

    fn fail_texture(&self, why: &'static str) {
        tracing::error!(why, "d3d12 on vulkan: a texture command dropped");
        self.fail(windows::Win32::Foundation::E_INVALIDARG);
    }

    /// A copy between a buffer's footprint and a texture's subresource:
    /// `to_image` from the buffer, else to it. `at` is where in the
    /// destination the box lands; the box is in the source.
    #[allow(clippy::too_many_arguments)]
    fn buffer_image(
        &self,
        shared: &Shared,
        image: &Arc<Image>,
        sub: u32,
        buffer: &Resource,
        fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        at: (u32, u32, u32),
        region: Option<&D3D12_BOX>,
        to_image: bool,
    ) {
        if sub >= image.subresources() {
            return self.fail_texture("a subresource past the texture's");
        }
        let (mip, layer, plane) = image.split(sub);
        let aspect = image.plane_aspect(plane);
        let Some((bytes, _)) = format::plane_bytes(image.dxgi, plane) else {
            return self.fail_texture("a format without a layout D3D12 copies");
        };
        let info = format::info(image.dxgi);
        let (bw, bh) = (info.block_width, info.block_height);
        let f = fp.Footprint;
        let whole = D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: f.Width,
            bottom: f.Height,
            back: f.Depth,
        };
        // The box is the source's: the footprint's from a buffer, the
        // texture's to one.
        let b = region.copied().unwrap_or(if to_image {
            whole
        } else {
            let e = image.mip_extent(mip);
            D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: e.width,
                bottom: e.height,
                back: e.depth,
            }
        });
        if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
            return;
        }
        let e = image.mip_extent(mip);
        // Where in the texture and in the footprint, and how much.
        let (img_at, fp_at) = if to_image {
            ((at.0, at.1, at.2), (b.left, b.top, b.front))
        } else {
            ((b.left, b.top, b.front), (at.0, at.1, at.2))
        };
        let width = (b.right - b.left).min(e.width.saturating_sub(img_at.0));
        let height = (b.bottom - b.top).min(e.height.saturating_sub(img_at.1));
        let depth = (b.back - b.front).min(e.depth.saturating_sub(img_at.2));
        if width == 0 || height == 0 || depth == 0 {
            return;
        }
        let pitch = u64::from(f.RowPitch);
        let slice_rows = u64::from(f.Height.div_ceil(bh));
        let base = fp.Offset
            + u64::from(fp_at.2) * slice_rows * pitch
            + u64::from(fp_at.1 / bh) * pitch
            + u64::from(fp_at.0 / bw) * u64::from(bytes);
        let subresource = vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        };
        let mut regions = Vec::new();
        if pitch % u64::from(bytes) == 0 {
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(base)
                    .buffer_row_length((pitch / u64::from(bytes)) as u32 * bw)
                    .buffer_image_height(slice_rows as u32 * bh)
                    .image_subresource(subresource)
                    .image_offset(vk::Offset3D {
                        x: img_at.0 as i32,
                        y: img_at.1 as i32,
                        z: img_at.2 as i32,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth,
                    }),
            );
        } else {
            // A row pitch that is not whole texels (12-byte texels): a
            // region a row.
            for zz in 0..depth {
                for row in 0..height.div_ceil(bh) {
                    let h = bh.min(height - row * bh);
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(
                                base + u64::from(zz) * slice_rows * pitch + u64::from(row) * pitch,
                            )
                            .image_subresource(subresource)
                            .image_offset(vk::Offset3D {
                                x: img_at.0 as i32,
                                y: (img_at.1 + row * bh) as i32,
                                z: (img_at.2 + zz) as i32,
                            })
                            .image_extent(vk::Extent3D {
                                width,
                                height: h,
                                depth: 1,
                            }),
                    );
                }
            }
        }
        let end = regions
            .iter()
            .map(|r| {
                let rows = u64::from(r.image_extent.height.div_ceil(bh));
                let slices = u64::from(r.image_extent.depth);
                r.buffer_offset
                    + (slices - 1) * slice_rows * pitch
                    + (rows - 1) * pitch
                    + u64::from(r.image_extent.width.div_ceil(bw)) * u64::from(bytes)
            })
            .max()
            .unwrap_or(0);
        if end > buffer.desc.Width {
            return self.fail_texture("a footprint past the buffer's end");
        }
        let convert = image.stand_in && aspect == vk::ImageAspectFlags::DEPTH;
        let unit = image.unit(sub);
        let use_ = if to_image {
            Use::CopyDest
        } else {
            Use::CopySource
        };
        self.record_open(End::Copy, |o| {
            let (device, command, pool) = (o.device, o.command, o.pool);
            let t = &mut *o.textures;
            let (l, before, after) = t.tracker.ensure(image, &[unit], use_);
            layout::record_moves(device, command, image, &before);
            if convert {
                // The conversion binds a compute pipeline and pushes
                // constants of its own: a copy leaves the list's alone on
                // D3D12, so they are bound and pushed again.
                o.binder.disturbed();
                crate::d3d12::convert24::copy(
                    shared,
                    device,
                    command,
                    pool.graphics,
                    image,
                    l,
                    buffer,
                    &regions,
                    to_image,
                    &mut t.scratch,
                );
            } else if to_image {
                // SAFETY: recording; the buffer and image are live, the
                // regions inside both (checked above), the image in `l`.
                unsafe {
                    device.cmd_copy_buffer_to_image(command, buffer.buffer, image.raw, l, &regions)
                };
            } else {
                // SAFETY: as above.
                unsafe {
                    device.cmd_copy_image_to_buffer(command, image.raw, l, buffer.buffer, &regions)
                };
            }
            layout::record_moves(device, command, image, &after);
            if to_image {
                t.tracker.wrote(image, &[unit], &after);
            }
        });
    }

    /// A copy between two textures' subresources (`CopyTextureRegion`).
    fn image_image(
        &self,
        dst: &Arc<Image>,
        dsub: u32,
        at: (u32, u32, u32),
        src: &Arc<Image>,
        ssub: u32,
        region: Option<&D3D12_BOX>,
    ) {
        if dsub >= dst.subresources() || ssub >= src.subresources() {
            return self.fail_texture("a subresource past the texture's");
        }
        let (dm, dl, dp) = dst.split(dsub);
        let (sm, sl, sp) = src.split(ssub);
        let se = src.mip_extent(sm);
        let de = dst.mip_extent(dm);
        let b = region.copied().unwrap_or(D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: se.width,
            bottom: se.height,
            back: se.depth,
        });
        if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
            return;
        }
        let width = (b.right - b.left)
            .min(se.width.saturating_sub(b.left))
            .min(de.width.saturating_sub(at.0));
        let height = (b.bottom - b.top)
            .min(se.height.saturating_sub(b.top))
            .min(de.height.saturating_sub(at.1));
        let depth = (b.back - b.front)
            .min(se.depth.saturating_sub(b.front))
            .min(de.depth.saturating_sub(at.2));
        if width == 0 || height == 0 || depth == 0 {
            return;
        }
        let copy = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: src.plane_aspect(sp),
                mip_level: sm,
                base_array_layer: sl,
                layer_count: 1,
            },
            src_offset: vk::Offset3D {
                x: b.left as i32,
                y: b.top as i32,
                z: b.front as i32,
            },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: dst.plane_aspect(dp),
                mip_level: dm,
                base_array_layer: dl,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D {
                x: at.0 as i32,
                y: at.1 as i32,
                z: at.2 as i32,
            },
            extent: vk::Extent3D {
                width,
                height,
                depth,
            },
        };
        let (su, du) = (src.unit(ssub), dst.unit(dsub));
        self.copy_images(dst, &[du], src, &[su], &[copy]);
    }

    /// Records `regions` from `src` to `dst`, each readied for its side.
    fn copy_images(
        &self,
        dst: &Arc<Image>,
        dunits: &[u32],
        src: &Arc<Image>,
        sunits: &[u32],
        regions: &[vk::ImageCopy],
    ) {
        if through_buffer(dst, src) {
            return self.copy_images_through_buffer(dst, dunits, src, sunits, regions);
        }
        let same = Arc::ptr_eq(dst, src);
        if same && regions.iter().all(onto_itself) {
            // Every texel copied onto itself: nothing changes. Vulkan
            // forbids it as recorded (a source overlapping its
            // destination, VUID-vkCmdCopyImage-pRegions-00124, in two
            // layouts at once, VUID-vkCmdCopyImage-srcImage-09460).
            return;
        }
        self.with_textures(End::Copy, |device, command, _, t| {
            let (sl, sb, sa) = t.tracker.ensure(src, sunits, Use::CopySource);
            let (dl, db, da) = t.tracker.ensure(dst, dunits, Use::CopyDest);
            if same {
                let all: Vec<_> = sb.iter().chain(&db).copied().collect();
                layout::record_moves(device, command, src, &all);
            } else {
                layout::record_moves(device, command, src, &sb);
                layout::record_moves(device, command, dst, &db);
            }
            // SAFETY: recording; both images live, the regions inside both
            // (clamped), each in the layout named.
            unsafe { device.cmd_copy_image(command, src.raw, sl, dst.raw, dl, regions) };
            if same {
                let all: Vec<_> = sa.iter().chain(&da).copied().collect();
                layout::record_moves(device, command, src, &all);
            } else {
                layout::record_moves(device, command, src, &sa);
                layout::record_moves(device, command, dst, &da);
            }
            t.tracker.wrote(dst, dunits, &da);
        });
    }

    /// [`Textures::copy_images`] between a depth and a colour texture, or
    /// two depth textures of two formats ([`through_buffer`]): each
    /// region from the source into a scratch buffer, packed, then from
    /// there into the destination, a band of at most [`SCRATCH_BAND`]
    /// bytes at a time, in the list's one scratch buffer
    /// ([`Textures::scratch_for`]). The aspects' texels must be of one size
    /// (a depth plane of 2 or 4 bytes and colour of as many), and the
    /// `D24_UNORM_S8_UINT` stand-in is refused: its depth is floats in the
    /// image and 24-bit integers in D3D12's bytes.
    fn copy_images_through_buffer(
        &self,
        dst: &Arc<Image>,
        dunits: &[u32],
        src: &Arc<Image>,
        sunits: &[u32],
        regions: &[vk::ImageCopy],
    ) {
        if dst.stand_in || src.stand_in {
            return self.fail_texture("a copy between a D24 depth texture and a colour texture");
        }
        let texel = |i: &Image, aspect: vk::ImageAspectFlags| {
            let plane = u32::from(aspect == vk::ImageAspectFlags::STENCIL);
            format::plane_bytes(i.dxgi, plane).map(|(bytes, _)| bytes)
        };
        let mut pieces = Vec::with_capacity(regions.len());
        for r in regions {
            let bytes = texel(src, r.src_subresource.aspect_mask);
            if bytes.is_none() || bytes != texel(dst, r.dst_subresource.aspect_mask) {
                return self.fail_texture(
                    "a copy between a depth and a colour texture of texels of two sizes",
                );
            }
            split(r, u64::from(bytes.unwrap_or(0)), SCRATCH_BAND, &mut pieces);
        }
        let bands = bands(&pieces, SCRATCH_BAND);
        let Some(size) = bands.iter().flatten().map(|p| p.at + p.bytes).max() else {
            return;
        };
        let core = &self.device.textures.core;
        let made = self.record_open(End::Copy, |o| {
            let (device, command, t) = (o.device, o.command, &mut *o.textures);
            let Some((scratch, used)) = t.scratch_for(core, size) else {
                return false;
            };
            let (sl, sb, sa) = t.tracker.ensure(src, sunits, Use::CopySource);
            let (dl, db, da) = t.tracker.ensure(dst, dunits, Use::CopyDest);
            layout::record_moves(device, command, src, &sb);
            layout::record_moves(device, command, dst, &db);
            let barrier = |dst_access: vk::AccessFlags2| {
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(dst_access)];
                // SAFETY: recording.
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().memory_barriers(&b),
                    )
                };
            };
            for (i, band) in bands.iter().enumerate() {
                if i > 0 || used {
                    // The buffer was written and read by an earlier band or
                    // copy of this list: those reads and writes are over
                    // before this band writes it.
                    barrier(vk::AccessFlags2::TRANSFER_WRITE);
                }
                let (to_buffer, to_image): (Vec<_>, Vec<_>) = band
                    .iter()
                    .map(|p| (p.region(p.src), p.region(p.dst)))
                    .unzip();
                // SAFETY: recording; both images and the scratch buffer are
                // live, the regions inside the images (clamped by the
                // caller) and the buffer (sized for the largest band), the
                // images in `sl` and `dl`.
                unsafe {
                    device.cmd_copy_image_to_buffer(command, src.raw, sl, scratch, &to_buffer)
                };
                barrier(vk::AccessFlags2::TRANSFER_READ);
                // SAFETY: as above, from the scratch buffer into `dst`.
                unsafe {
                    device.cmd_copy_buffer_to_image(command, scratch, dst.raw, dl, &to_image)
                };
            }
            layout::record_moves(device, command, src, &sa);
            layout::record_moves(device, command, dst, &da);
            t.tracker.wrote(dst, dunits, &da);
            true
        });
        if made == Some(false) {
            self.fail_texture("no scratch buffer for a copy between a depth and a colour texture");
        }
    }

    /// `CopyResource` of two textures: every subresource.
    pub(crate) fn copy_texture_resource(&self, dst: &Resource, src: &Resource) {
        let (Some(d), Some(s)) = (&dst.image, &src.image) else {
            return self.fail_texture("CopyResource between a texture and a buffer");
        };
        if d.mips != s.mips || d.layers != s.layers || d.extent != s.extent {
            let shape = |i: &Image| {
                [
                    i.extent.width,
                    i.extent.height,
                    i.extent.depth,
                    i.mips,
                    i.layers,
                ]
            };
            tracing::error!(
                dst = ?shape(d),
                src = ?shape(s),
                "d3d12 on vulkan: a texture command dropped: CopyResource of textures of different shapes \
                 (width, height, depth, mips, layers)"
            );
            return self.fail(windows::Win32::Foundation::E_INVALIDARG);
        }
        let mut regions = Vec::new();
        for plane in 0..s.planes {
            for mip in 0..s.mips {
                let e = s.mip_extent(mip);
                let layers = |i: &Image| vk::ImageSubresourceLayers {
                    aspect_mask: i.plane_aspect(plane),
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: i.layers,
                };
                regions.push(vk::ImageCopy {
                    src_subresource: layers(s),
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: layers(d),
                    dst_offset: vk::Offset3D::default(),
                    extent: e,
                });
            }
        }
        let su: Vec<u32> = (0..s.units()).collect();
        let du: Vec<u32> = (0..d.units()).collect();
        self.copy_images(d, &du, s, &su, &regions);
    }

    /// The target a render target or depth-stencil handle holds.
    fn target_at(
        &self,
        handle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> Option<Arc<Target>> {
        let (slots, slot) = self.device.textures.slot(handle)?;
        if slots.ty != ty {
            return None;
        }
        match slots.get(slot)? {
            Desc::Target(t) => t,
            _ => None,
        }
    }

    /// `OMSetRenderTargets`: the list's targets, as the handles hold them
    /// now (D3D12 reads the descriptors at the call).
    pub(crate) fn om_set_render_targets(
        &self,
        n: u32,
        rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        single: bool,
        dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let inc = self
            .device
            .textures
            .increment(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let mut colors = Vec::with_capacity(n as usize);
        for i in 0..n as usize {
            if rtvs.is_null() {
                break;
            }
            // SAFETY: the caller passes `n` handles, or one to `n`
            // consecutive ones.
            let h = unsafe {
                if single {
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: (*rtvs).ptr + i * inc,
                    }
                } else {
                    *rtvs.add(i)
                }
            };
            colors.push(self.target_at(&h, D3D12_DESCRIPTOR_HEAP_TYPE_RTV));
        }
        // SAFETY: null or a handle.
        let depth =
            unsafe { dsv.as_ref() }.and_then(|h| self.target_at(h, D3D12_DESCRIPTOR_HEAP_TYPE_DSV));
        // Records nothing: a scope open stays until a draw finds other
        // views than it has ([`crate::d3d12::draw::Scopes::targets_set`]).
        // The same targets again change nothing a draw readied.
        let targets = Targets { colors, depth };
        self.with_open(|o| {
            if o.textures.targets.same(&targets) {
                o.scopes.kept(crate::d3d12::draw::End::Targets);
                return;
            }
            o.textures.targets = targets;
            o.binder.ready = 0;
            o.scopes.targets_set();
        });
    }

    /// `ClearRenderTargetView`: the view's rects (all of it for none)
    /// cleared to `rgba`, as a render pass's attachment.
    pub(crate) fn clear_render_target_view(
        &self,
        handle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        rgba: *const f32,
        n: u32,
        rects: *const RECT,
    ) {
        let Some(target) = self.target_at(handle, D3D12_DESCRIPTOR_HEAP_TYPE_RTV) else {
            return self.fail_texture("ClearRenderTargetView of no render target view");
        };
        if rgba.is_null() {
            return;
        }
        // SAFETY: the caller passes four floats.
        let c = unsafe { std::slice::from_raw_parts(rgba, 4) };
        let value = match target.sample {
            Sample::Uint => vk::ClearColorValue {
                uint32: std::array::from_fn(|i| c[i] as u32),
            },
            Sample::Sint => vk::ClearColorValue {
                int32: std::array::from_fn(|i| c[i] as i32),
            },
            _ => vk::ClearColorValue {
                float32: [c[0], c[1], c[2], c[3]],
            },
        };
        let rects = clear_rects(&target, n, rects);
        if rects.is_empty() {
            return;
        }
        let clear = [vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color: value },
        }];
        // A view the open scope draws to: cleared inside it, in order with
        // its draws ("vkCmdClearAttachments ... performs its operations in
        // rasterization order", as colour attachment writes, unaffected
        // by scissors and write masks: *Clearing Images Inside a Render
        // Pass Instance*).
        let inside = self.with_open(|o| {
            let Some(slot) = o
                .scopes
                .open
                .as_ref()
                .and_then(|s| s.color_slot(target.view, &rects))
            else {
                return false;
            };
            let clear = [vk::ClearAttachment {
                color_attachment: slot,
                ..clear[0]
            }];
            // SAFETY: recording inside a scope with the view attached at
            // `slot`; the rects lie in its area and layers.
            unsafe { o.device.cmd_clear_attachments(o.command, &clear, &rects) };
            o.scopes.kept(End::Clear);
            true
        });
        if inside != Some(false) {
            return;
        }
        self.with_textures(End::Clear, |device, command, _, t| {
            let units = target.units(vk::ImageAspectFlags::COLOR);
            let (layout, before, after) =
                t.tracker
                    .ensure(&target.image, &units, Use::ColorAttachment);
            layout::record_moves(device, command, &target.image, &before);
            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(target.view)
                .image_layout(layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default()
                .render_area(whole(&target))
                .layer_count(target.layers)
                .color_attachments(&color);
            // SAFETY: recording outside a rendering scope; the view is of
            // a live image in `layout`; the rects lie inside the area.
            unsafe {
                device.cmd_begin_rendering(command, &info);
                device.cmd_clear_attachments(command, &clear, &rects);
                device.cmd_end_rendering(command);
            }
            layout::record_moves(device, command, &target.image, &after);
            t.tracker.wrote(&target.image, &units, &after);
        });
    }

    /// `ClearDepthStencilView`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clear_depth_stencil_view(
        &self,
        handle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        n: u32,
        rects: *const RECT,
    ) {
        let Some(target) = self.target_at(handle, D3D12_DESCRIPTOR_HEAP_TYPE_DSV) else {
            return self.fail_texture("ClearDepthStencilView of no depth-stencil view");
        };
        let mut aspects = vk::ImageAspectFlags::empty();
        if flags.0 & D3D12_CLEAR_FLAG_DEPTH.0 != 0 {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if flags.0 & D3D12_CLEAR_FLAG_STENCIL.0 != 0 {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        aspects &= target.aspects;
        let rects = clear_rects(&target, n, rects);
        if aspects.is_empty() || rects.is_empty() {
            return;
        }
        let value = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth,
                stencil: u32::from(stencil),
            },
        };
        // The depth view the open scope draws to, writable: inside it, as
        // a colour clear.
        let view = (
            target.view,
            target.read_only_depth,
            target.read_only_stencil,
        );
        let inside = self.with_open(|o| {
            if !o
                .scopes
                .open
                .as_ref()
                .is_some_and(|s| s.clears_depth(view, aspects, &rects))
            {
                return false;
            }
            let clear = [vk::ClearAttachment {
                aspect_mask: aspects,
                color_attachment: 0,
                clear_value: value,
            }];
            // SAFETY: recording inside a scope with the view attached,
            // writable, with every aspect cleared; the rects lie in it.
            unsafe { o.device.cmd_clear_attachments(o.command, &clear, &rects) };
            o.scopes.kept(End::Clear);
            true
        });
        if inside != Some(false) {
            return;
        }
        self.with_textures(End::Clear, |device, command, _, t| {
            let mut after_all = Vec::new();
            let mut written = Vec::new();
            let mut layouts = [vk::ImageLayout::UNDEFINED; 2];
            for (i, aspect) in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]
                .into_iter()
                .enumerate()
            {
                if !target.aspects.contains(aspect) {
                    continue;
                }
                let units = target.units(aspect);
                let (l, before, after) = t.tracker.ensure(
                    &target.image,
                    &units,
                    Use::DepthStencil {
                        depth: true,
                        stencil: true,
                    },
                );
                layout::record_moves(device, command, &target.image, &before);
                after_all.extend(after);
                written.extend(units);
                layouts[i] = l;
            }
            let attachment = |l| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(target.view)
                    .image_layout(l)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            };
            let d = attachment(layouts[0]);
            let s = attachment(layouts[1]);
            let mut info = vk::RenderingInfo::default()
                .render_area(whole(&target))
                .layer_count(target.layers);
            if target.aspects.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&d);
            }
            if target.aspects.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&s);
            }
            let clear = [vk::ClearAttachment {
                aspect_mask: aspects,
                color_attachment: 0,
                clear_value: value,
            }];
            // SAFETY: as for a render target's clear.
            unsafe {
                device.cmd_begin_rendering(command, &info);
                device.cmd_clear_attachments(command, &clear, &rects);
                device.cmd_end_rendering(command);
            }
            layout::record_moves(device, command, &target.image, &after_all);
            t.tracker.wrote(&target.image, &written, &after_all);
        });
    }

    /// `ResolveSubresource` and `ResolveSubresourceRegion`: a colour
    /// average by `vkCmdResolveImage` where both images have one format,
    /// else through a render pass's resolve (in place only): depth by
    /// average, min or max, stencil by min or max, of the modes the device
    /// has; an integer's or stencil's average by sample zero; `DECOMPRESS`
    /// as a copy. A min or max of colour, which Vulkan's resolves do not
    /// make, is dropped (an error of the list).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        &self,
        dst: Ref<ID3D12Resource>,
        dsub: u32,
        at: (u32, u32),
        src: Ref<ID3D12Resource>,
        ssub: u32,
        rect: Option<&RECT>,
        format: DXGI_FORMAT,
        mode: D3D12_RESOLVE_MODE,
    ) {
        let (Some(d), Some(s)) = (
            ours(&dst).and_then(|r| r.image.clone()),
            ours(&src).and_then(|r| r.image.clone()),
        ) else {
            return self
                .fail_texture("a resolve of resources that are not textures of this device");
        };
        if dsub >= d.subresources() || ssub >= s.subresources() {
            return self.fail_texture("a resolve past the textures' subresources");
        }
        let (dm, dl, dp) = d.split(dsub);
        let (sm, sl, sp) = s.split(ssub);
        let se = s.mip_extent(sm);
        let r = rect.copied().unwrap_or(RECT {
            left: 0,
            top: 0,
            right: se.width as i32,
            bottom: se.height as i32,
        });
        let de = d.mip_extent(dm);
        let width = (r.right - r.left).max(0) as u32;
        let height = (r.bottom - r.top).max(0) as u32;
        let width = width.min(de.width.saturating_sub(at.0));
        let height = height.min(de.height.saturating_sub(at.1));
        if width == 0 || height == 0 {
            return;
        }
        let depth = s.is_depth();
        let fmt = if format == DXGI_FORMAT_UNKNOWN {
            s.dxgi
        } else {
            format
        };
        let integer = matches!(format::info(fmt).sample, Sample::Uint | Sample::Sint);
        let average = mode == D3D12_RESOLVE_MODE_AVERAGE;
        if !depth && !integer && average && d.format == s.format {
            let region = vk::ImageResolve {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: sm,
                    base_array_layer: sl,
                    layer_count: 1,
                },
                src_offset: vk::Offset3D {
                    x: r.left,
                    y: r.top,
                    z: 0,
                },
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: dm,
                    base_array_layer: dl,
                    layer_count: 1,
                },
                dst_offset: vk::Offset3D {
                    x: at.0 as i32,
                    y: at.1 as i32,
                    z: 0,
                },
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
            };
            let (su, du) = (s.unit(ssub), d.unit(dsub));
            self.with_textures(End::Resolve, |device, command, _, t| {
                let (sl, sb, sa) = t.tracker.ensure(&s, &[su], Use::ResolveSource);
                let (dl, db, da) = t.tracker.ensure(&d, &[du], Use::ResolveDest);
                layout::record_moves(device, command, &s, &sb);
                layout::record_moves(device, command, &d, &db);
                // SAFETY: recording; both images live, of one format, the
                // region inside both, each in the layout named.
                unsafe { device.cmd_resolve_image(command, s.raw, sl, d.raw, dl, &[region]) };
                layout::record_moves(device, command, &s, &sa);
                layout::record_moves(device, command, &d, &da);
                t.tracker.wrote(&d, &[du], &da);
            });
            return;
        }
        if mode == D3D12_RESOLVE_MODE_DECOMPRESS {
            return self.decompress(&d, dsub, at, &s, ssub, r, (width, height));
        }
        // Through a render pass: in place, of the modes the device has.
        if at != (r.left as u32, r.top as u32) || r.left < 0 || r.top < 0 {
            return self.fail_texture("a resolve to another place of a depth or integer texture");
        }
        let aspect = if depth {
            s.plane_aspect(sp)
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let limits = &self.device.textures.limits;
        let modes = match aspect {
            vk::ImageAspectFlags::STENCIL => limits.stencil_resolve_modes,
            vk::ImageAspectFlags::DEPTH => limits.depth_resolve_modes,
            // A colour attachment resolves floats by average and integers
            // by sample zero, nothing else
            // (VUID-VkRenderingAttachmentInfo-imageView-06129, -06130).
            _ if integer => vk::ResolveModeFlags::SAMPLE_ZERO,
            _ => vk::ResolveModeFlags::AVERAGE,
        };
        let vk_mode = match mode {
            D3D12_RESOLVE_MODE_MIN => vk::ResolveModeFlags::MIN,
            D3D12_RESOLVE_MODE_MAX => vk::ResolveModeFlags::MAX,
            // D3D12 averages depth; stencil and integers it does not
            // average (sample zero's is taken).
            D3D12_RESOLVE_MODE_AVERAGE
                if aspect == vk::ImageAspectFlags::DEPTH
                    && modes.contains(vk::ResolveModeFlags::AVERAGE) =>
            {
                vk::ResolveModeFlags::AVERAGE
            }
            D3D12_RESOLVE_MODE_AVERAGE if aspect == vk::ImageAspectFlags::DEPTH => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        "d3d12 on vulkan: an average resolve of depth on a device that does not                          average depth: sample zero's is taken (said once)"
                    )
                });
                vk::ResolveModeFlags::SAMPLE_ZERO
            }
            D3D12_RESOLVE_MODE_AVERAGE if depth || integer => vk::ResolveModeFlags::SAMPLE_ZERO,
            D3D12_RESOLVE_MODE_AVERAGE => vk::ResolveModeFlags::AVERAGE,
            _ => return self.fail_texture("a resolve mode other than average, min and max"),
        };
        if !modes.contains(vk_mode) {
            return self.fail_texture(if depth {
                "a depth or stencil resolve mode the device has not"
            } else {
                "a min or max resolve of a colour texture (Vulkan resolves colour by average)"
            });
        }
        let _ = dp;
        let shared = &self.device.textures;
        let view = |i: &Arc<Image>, mip: u32, layer: u32| -> Result<vk::ImageView, String> {
            let v = if depth {
                format::View {
                    format: i.format,
                    aspects: i.aspects(),
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    sample: Sample::Float,
                }
            } else {
                let mut v = format::view(&i.logical, fmt).map_err(|e| format!("{e:#}"))?;
                if i.stand_in {
                    v.format = i.format;
                }
                v
            };
            let usage = if depth {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            };
            if !i.usage.contains(usage) {
                return Err("a render-pass resolve needs both textures as targets".into());
            }
            view::image_view(
                shared,
                i,
                ImageViewKey::new(
                    vk::ImageViewType::TYPE_2D,
                    v.format,
                    v.aspects,
                    (mip, 1),
                    (layer, 1),
                    [vk::ComponentSwizzle::IDENTITY; 4],
                    usage,
                ),
            )
        };
        let (sv, dv) = match (view(&s, sm, sl), view(&d, dm, dl)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => {
                tracing::error!(why = e, "d3d12 on vulkan: a resolve dropped");
                return self.fail(windows::Win32::Foundation::E_INVALIDARG);
            }
        };
        let plane = u32::from(aspect == vk::ImageAspectFlags::STENCIL);
        let su = s.unit_of(sm, sl, plane);
        let du = d.unit_of(dm, dl, plane);
        let use_ = if depth {
            Use::DepthStencil {
                depth: true,
                stencil: true,
            }
        } else {
            Use::ColorAttachment
        };
        self.with_textures(End::Resolve, |device, command, _, t| {
            let (sl, sb, sa) = t.tracker.ensure(&s, &[su], use_);
            let (dl, db, da) = t.tracker.ensure(&d, &[du], use_);
            layout::record_moves(device, command, &s, &sb);
            layout::record_moves(device, command, &d, &db);
            let a = vk::RenderingAttachmentInfo::default()
                .image_view(sv)
                .image_layout(sl)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .resolve_mode(vk_mode)
                .resolve_image_view(dv)
                .resolve_image_layout(dl);
            let color = [a];
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: r.left,
                    y: r.top,
                },
                extent: vk::Extent2D { width, height },
            };
            let mut info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1);
            if !depth {
                info = info.color_attachments(&color);
            } else if aspect == vk::ImageAspectFlags::STENCIL {
                info = info.stencil_attachment(&color[0]);
            } else {
                info = info.depth_attachment(&color[0]);
            }
            // SAFETY: recording outside a rendering scope; the views are
            // of live images in the layouts named; the area inside both.
            unsafe {
                device.cmd_begin_rendering(command, &info);
                device.cmd_end_rendering(command);
            }
            layout::record_moves(device, command, &s, &sa);
            layout::record_moves(device, command, &d, &da);
            t.tracker.wrote(&d, &[du], &da);
        });
    }

    /// `D3D12_RESOLVE_MODE_DECOMPRESS`: a multisampled subresource's
    /// samples as they are. In place, nothing to do (Vulkan keeps no
    /// compression a title sees); to another subresource of as many
    /// samples, a copy of the region.
    #[allow(clippy::too_many_arguments)]
    fn decompress(
        &self,
        d: &Arc<Image>,
        dsub: u32,
        at: (u32, u32),
        s: &Arc<Image>,
        ssub: u32,
        r: RECT,
        (width, height): (u32, u32),
    ) {
        if Arc::ptr_eq(d, s) && dsub == ssub && at == (r.left as u32, r.top as u32) {
            return;
        }
        if d.samples != s.samples || r.left < 0 || r.top < 0 {
            return self.fail_texture("a decompressing resolve between unlike textures");
        }
        let (dm, dl, dp) = d.split(dsub);
        let (sm, sl, sp) = s.split(ssub);
        let layers = |aspect, mip, layer| vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        };
        let region = vk::ImageCopy {
            src_subresource: layers(s.plane_aspect(sp), sm, sl),
            src_offset: vk::Offset3D {
                x: r.left,
                y: r.top,
                z: 0,
            },
            dst_subresource: layers(d.plane_aspect(dp), dm, dl),
            dst_offset: vk::Offset3D {
                x: at.0 as i32,
                y: at.1 as i32,
                z: 0,
            },
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        let (su, du) = (s.unit(ssub), d.unit(dsub));
        let (s, d) = (s.clone(), d.clone());
        self.with_textures(End::Resolve, |device, command, _, t| {
            let (sl, sb, sa) = t.tracker.ensure(&s, &[su], Use::CopySource);
            let (dl, db, da) = t.tracker.ensure(&d, &[du], Use::CopyDest);
            layout::record_moves(device, command, &s, &sb);
            layout::record_moves(device, command, &d, &db);
            // SAFETY: recording; both images live, of as many samples, the
            // region inside both, each in the layout named.
            unsafe { device.cmd_copy_image(command, s.raw, sl, d.raw, dl, &[region]) };
            layout::record_moves(device, command, &s, &sa);
            layout::record_moves(device, command, &d, &da);
            t.tracker.wrote(&d, &[du], &da);
        });
    }
}

/// Whether a copy between `src` and `dst` goes through a buffer
/// ([`Textures::copy_images_through_buffer`]): Vulkan copies images of
/// one aspect kind only, and depth images of one format only
/// (VUID-vkCmdCopyImage-srcImage-01548), where D3D12 copies the depth
/// plane of a `D32_FLOAT_S8X24_UINT` texture into an `R32_TYPELESS` one
/// made for depth (`D32_SFLOAT_S8_UINT` and `D32_SFLOAT` here). A `D24`
/// stand-in keeps the direct copy: its depth is floats in the image and
/// 24-bit integers in D3D12's bytes.
fn through_buffer(dst: &Image, src: &Image) -> bool {
    dst.is_depth() != src.is_depth()
        || (dst.is_depth() && dst.format != src.format && !dst.stand_in && !src.stand_in)
}

/// The most bytes a copy through a buffer stages at once: a larger one
/// goes in bands of whole rows through one buffer of at most this size,
/// so a list holds no more than this for such copies however large they
/// are (the title copies a 2560x1440 depth plane every frame, 14 MiB).
/// Lists keep their buffers until they are reset, two or three frames
/// later, so what a frame's lists hold is held about thrice: with bands of
/// 2 MiB the title's copies held 24-38 MiB, of 4 MiB 49-67 MiB, with the
/// same frame times.
pub(crate) const SCRATCH_BAND: u64 = 2 << 20;

/// One side of a piece of a copy: the subresource and where in it.
#[derive(Clone, Copy)]
struct Side {
    subresource: vk::ImageSubresourceLayers,
    offset: vk::Offset3D,
}

/// A piece of a copy through a buffer, at `at` in the buffer.
#[derive(Clone, Copy)]
struct Piece {
    src: Side,
    dst: Side,
    extent: vk::Extent3D,
    bytes: u64,
    at: u64,
}

impl Piece {
    /// Its texels between `side` and the buffer, packed.
    fn region(&self, side: Side) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .buffer_offset(self.at)
            .image_subresource(side.subresource)
            .image_offset(side.offset)
            .image_extent(self.extent)
    }
}

/// Cuts `r`, of texels of `texel` bytes, into pieces of at most `band`
/// bytes where it is larger: a layer or slice each, or rows of one.
fn split(r: &vk::ImageCopy, texel: u64, band: u64, out: &mut Vec<Piece>) {
    let e = r.extent;
    let layers = r.src_subresource.layer_count;
    let row = u64::from(e.width) * texel;
    let slice = row * u64::from(e.height);
    let whole = slice * u64::from(e.depth) * u64::from(layers);
    let side = |s: vk::ImageSubresourceLayers, o: vk::Offset3D| Side {
        subresource: s,
        offset: o,
    };
    if whole <= band {
        out.push(Piece {
            src: side(r.src_subresource, r.src_offset),
            dst: side(r.dst_subresource, r.dst_offset),
            extent: e,
            bytes: whole,
            at: 0,
        });
        return;
    }
    // At least a row a piece, however wide.
    let rows = (band / row.max(1)).clamp(1, u64::from(e.height)) as u32;
    for layer in 0..layers {
        let one = |mut s: vk::ImageSubresourceLayers| {
            s.base_array_layer += layer;
            s.layer_count = 1;
            s
        };
        for z in 0..e.depth {
            let mut y = 0;
            while y < e.height {
                let n = rows.min(e.height - y);
                let at = |o: vk::Offset3D| vk::Offset3D {
                    x: o.x,
                    y: o.y + y as i32,
                    z: o.z + z as i32,
                };
                out.push(Piece {
                    src: side(one(r.src_subresource), at(r.src_offset)),
                    dst: side(one(r.dst_subresource), at(r.dst_offset)),
                    extent: vk::Extent3D {
                        width: e.width,
                        height: n,
                        depth: 1,
                    },
                    bytes: row * u64::from(n),
                    at: 0,
                });
                y += n;
            }
        }
    }
}

/// `pieces` laid out in bands of at most `band` bytes (a piece larger than
/// that alone in its own), each piece on 16 bytes in its band.
fn bands(pieces: &[Piece], band: u64) -> Vec<Vec<Piece>> {
    let mut out: Vec<Vec<Piece>> = Vec::new();
    let mut end = 0u64;
    for p in pieces.iter().filter(|p| p.bytes > 0) {
        let at = end.next_multiple_of(16);
        match out.last_mut() {
            Some(b) if at + p.bytes <= band => {
                b.push(Piece { at, ..*p });
                end = at + p.bytes;
            }
            _ => {
                out.push(vec![Piece { at: 0, ..*p }]);
                end = p.bytes;
            }
        }
    }
    out
}

/// A region that copies a subresource's texels onto themselves.
fn onto_itself(r: &vk::ImageCopy) -> bool {
    let (s, d) = (&r.src_subresource, &r.dst_subresource);
    s.aspect_mask == d.aspect_mask
        && s.mip_level == d.mip_level
        && s.base_array_layer == d.base_array_layer
        && s.layer_count == d.layer_count
        && (r.src_offset.x, r.src_offset.y, r.src_offset.z)
            == (r.dst_offset.x, r.dst_offset.y, r.dst_offset.z)
}

/// The whole of a target's area.
fn whole(t: &Target) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: t.extent,
    }
}

/// A clear's rects inside the target, every layer: the whole target for
/// none.
fn clear_rects(t: &Target, n: u32, rects: *const RECT) -> Vec<vk::ClearRect> {
    let rect = |r: vk::Rect2D| vk::ClearRect {
        rect: r,
        base_array_layer: 0,
        layer_count: t.layers,
    };
    if n == 0 || rects.is_null() {
        return vec![rect(whole(t))];
    }
    // SAFETY: the caller passes `n` rects.
    let given = unsafe { std::slice::from_raw_parts(rects, n as usize) };
    given
        .iter()
        .filter_map(|r| {
            let left = r.left.max(0);
            let top = r.top.max(0);
            let right = r.right.min(t.extent.width as i32);
            let bottom = r.bottom.min(t.extent.height as i32);
            (right > left && bottom > top).then(|| {
                rect(vk::Rect2D {
                    offset: vk::Offset2D { x: left, y: top },
                    extent: vk::Extent2D {
                        width: (right - left) as u32,
                        height: (bottom - top) as u32,
                    },
                })
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(width: u32, height: u32, depth: u32, layers: u32) -> vk::ImageCopy {
        let sub = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 2,
            layer_count: layers,
        };
        vk::ImageCopy {
            src_subresource: sub,
            src_offset: vk::Offset3D { x: 3, y: 5, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_array_layer: 0,
                ..sub
            },
            dst_offset: vk::Offset3D { x: 0, y: 7, z: 1 },
            extent: vk::Extent3D {
                width,
                height,
                depth,
            },
        }
    }

    /// Every texel of each copy, as (layer, x, y, z) of the source and the
    /// destination, once.
    fn texels(pieces: &[Piece]) -> Vec<[i32; 8]> {
        let mut out = Vec::new();
        for p in pieces {
            for l in 0..p.src.subresource.layer_count as i32 {
                for z in 0..p.extent.depth as i32 {
                    for y in 0..p.extent.height as i32 {
                        for x in 0..p.extent.width as i32 {
                            let (s, d) = (&p.src, &p.dst);
                            out.push([
                                s.subresource.base_array_layer as i32 + l,
                                s.offset.x + x,
                                s.offset.y + y,
                                s.offset.z + z,
                                d.subresource.base_array_layer as i32 + l,
                                d.offset.x + x,
                                d.offset.y + y,
                                d.offset.z + z,
                            ]);
                        }
                    }
                }
            }
        }
        out.sort();
        out
    }

    /// A copy of more bytes than a band is cut into pieces of whole rows
    /// that together cover each of its texels once, each where it was, and
    /// the bands they are laid in hold at most a band's bytes, each piece
    /// on 16 bytes and none overlapping another of its band.
    #[test]
    fn copies_are_cut_into_bands_that_cover_every_texel_once() {
        let band = 4096;
        for (r, texel) in [
            (copy(10, 10, 1, 1), 4),  // whole
            (copy(100, 30, 1, 1), 4), // rows
            (copy(20, 20, 1, 6), 2),  // layers
            (copy(16, 16, 5, 1), 4),  // slices
            (copy(2000, 3, 1, 1), 4), // a row larger than a band
        ] {
            let mut pieces = Vec::new();
            split(&r, texel, band, &mut pieces);
            let whole = [
                r.extent.width,
                r.extent.height,
                r.extent.depth,
                r.src_subresource.layer_count,
            ]
            .iter()
            .map(|&n| u64::from(n))
            .product::<u64>()
                * texel;
            assert_eq!(pieces.iter().map(|p| p.bytes).sum::<u64>(), whole);
            assert_eq!(
                texels(&pieces),
                texels(&[Piece {
                    src: Side {
                        subresource: r.src_subresource,
                        offset: r.src_offset
                    },
                    dst: Side {
                        subresource: r.dst_subresource,
                        offset: r.dst_offset
                    },
                    extent: r.extent,
                    bytes: whole,
                    at: 0,
                }])
            );
            let laid = bands(&pieces, band);
            assert_eq!(laid.iter().map(Vec::len).sum::<usize>(), pieces.len());
            for b in &laid {
                let wide = b.len() == 1 && b[0].bytes > band;
                for (i, p) in b.iter().enumerate() {
                    assert!(p.at.is_multiple_of(16));
                    assert!(
                        wide || p.at + p.bytes <= band,
                        "{} past the band",
                        p.at + p.bytes
                    );
                    if let Some(next) = b.get(i + 1) {
                        assert!(p.at + p.bytes <= next.at);
                    }
                }
            }
            if whole <= band {
                assert_eq!(laid.len(), 1);
            }
        }
    }
}
