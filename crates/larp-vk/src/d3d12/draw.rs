//! Draws: `DrawInstanced`, `DrawIndexedInstanced`, `DispatchMesh` (and the
//! draws of `ExecuteIndirect`, [`crate::d3d12::indirect`]), and the
//! rendering scopes they record in.
//!
//! **Rendering scopes.** Vulkan draws only inside a rendering scope
//! (`vkCmdBeginRendering` .. `vkCmdEndRendering`); D3D12 has no such
//! bracket, and `larp-gpu` does not use D3D12's render passes. So a list
//! opens one lazily, at a draw, on the render targets `OMSetRenderTargets`
//! set (as the pipeline draws to them, below), and leaves it open for the
//! draws after it, until a command Vulkan does not allow inside one
//! ([`End`] names each cause, [`ScopeCounts`] counts them):
//! * copies, buffer writes and fills, resolves, dispatches, ray tracing
//!   work, a query used a second time in the recording (Vulkan resets a
//!   query between two uses, outside rendering, and a query begun outside
//!   ends outside: VUID-vkCmdEndQuery-None-07007), foreign commands,
//!   `ClearState`, `Close`: these reach the command buffer through
//!   [`List::record_open`], which ends the scope first;
//! * barriers Vulkan needs: a pipeline barrier inside dynamic rendering
//!   takes only attachment accesses in framebuffer-space stages, with
//!   `dynamicRenderingLocalRead` (VUID-vkCmdPipelineBarrier2-None-09553,
//!   -09554, -09586), and moves no layout (-oldLayout-01181);
//! * a draw whose pipeline draws to other attachments than the scope has
//!   (another set of colour slots, depth or stencil, sample count), or
//!   writes depth or stencil where the scope has them read-only, or
//!   render targets set since with other views than the scope's.
//!
//! What records nothing in Vulkan, or may be recorded inside a scope,
//! leaves it open (counted in [`ScopeCounts::kept`]): the binding state's
//! setters; `OMSetRenderTargets`, compared with the scope's views at the
//! next draw; markers and events (labels have no render-pass rule); time
//! stamps and occlusion queries a list uses for the first time in its
//! recording (reset ahead of the list, [`crate::d3d12::query`]); a
//! barrier Vulkan needs none of (reads to reads keeping every layout, the
//! begin half of a split barrier: `List::needless_transitions`); a clear
//! of a view the scope draws to (`vkCmdClearAttachments`, in
//! rasterization order with the draws). Suspending and resuming a scope
//! would not help: no action or synchronization command may come between
//! a suspended scope and its resumption (VUID-vkCmdCopyBuffer2-suspended
//! and every such command's `-suspended` rule), and those are exactly
//! what ends one here.
//!
//! A scope loads what is there and stores what it drew (`LOAD`, `STORE`;
//! a read-only depth or stencil attachment `NONE`, no write), so one
//! opened again on the same targets keeps every pixel: interrupting draws
//! costs no data, only time. Each interruption costs an end and a begin of
//! rendering and, at the next scope on the same targets, a barrier on each
//! attachment the first wrote: Vulkan orders nothing between two render
//! pass instances by itself, and the second's load reads what the first
//! stored. Where the store is the only write pending on the attachment,
//! that barrier is narrowed to the attachment's stages and accesses
//! ([`record_entry`]); else it is from all work to all work, as every move
//! the layout tracker records ([`crate::d3d12::layout::Tracker::wrote`]).
//!
//! **Attachments.** Without `VK_EXT_dynamic_rendering_unused_attachments`
//! Vulkan wants the scope's attachments to be exactly the pipeline's (its
//! colour count; a view in each slot where it has a format, of that
//! format, and none where it has none; depth and stencil likewise:
//! VUID-vkCmdDraw-colorAttachmentCount-06179,
//! -dynamicRenderingUnusedAttachments-08910..08917), and with it a slot
//! may hold no view where the pipeline has a format; either way the
//! sample counts are the pipeline's
//! (VUID-vkCmdDraw-multisampledRenderToSingleSampled-07285). D3D12 draws
//! with a pipeline that declares fewer targets than are bound, or none
//! where one is bound, and drops writes to a declared slot with nothing
//! bound; that is what is drawn here ([`key_of`] for each case). What
//! Vulkan cannot draw, and what D3D12 leaves undefined (a target of
//! another format or sample count than the pipeline's), is skipped, said
//! once per pipeline state at warning level; it is no error of the list
//! (`Close` succeeds, as on D3D12 without its debug layer). The
//! layouts come from the tracker ([`crate::d3d12::layout`]): a target in
//! an attachment layout (D3D12's `RENDER_TARGET`, `DEPTH_WRITE`,
//! `DEPTH_READ`) is drawn in it; one in another is moved for the scope
//! and back after it. Depth and stencil are attached each apart: writable
//! where the pipeline writes it, else read-only where the tracker has it
//! so (a plane in D3D12's `DEPTH_READ`, also read by shaders, while the
//! draw writes the other plane through a view read-only for this one).
//!
//! **State.** The pipeline is bound, and all its dynamic states set
//! ([`crate::pipeline::Engine::record_dynamic`]), when the pipeline state
//! changes; between two draws of one pipeline state only what the list
//! changed is set again ([`crate::pipeline::Engine::record_dynamic_only`]):
//! viewports and scissors, blend factor, stencil references, depth bounds,
//! topology and primitive restart, vertex buffers. Vertex and index
//! buffers are found from their GPU addresses
//! ([`crate::d3d12::query::addresses`]), each bound with the bytes that
//! are left of its buffer from there, at most the view's size.
//!
//! **Repeated draws.** `Binder::ready_draw` is the one place that sets all
//! of that up. A draw after one that readied the command buffer, with
//! nothing it readied changed since ([`Binder::ready`] lists what clears
//! it), takes `Binder::draw_again`: the root arguments flushed (only what
//! changed: a draw that only changes root constants, views or tables
//! records just those), a scope begun again on the same attachments where
//! a barrier, copy, dispatch or the like ended it, and the optimised link
//! bound where it replaced the fast one.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};
use windows_core::Interface;

use crate::convert::state::{self as cs, TopologyClass};
use crate::d3d12::bind::{Binder, Draw, Held};
use crate::d3d12::core::Core;
use crate::d3d12::layout::{self, Move, Use};
use crate::d3d12::list::{List, Pool};
use crate::d3d12::query::ListQueryState;
use crate::d3d12::root::Kind;
use crate::d3d12::texture::Image;
use crate::d3d12::texwork::{Targets, Textures};
use crate::d3d12::view::Target;
use crate::pipeline::dynamic::{self, States};
use crate::pipeline::{DrawValues, Geometry, GraphicsDesc, PrimitiveClass, VertexBuffer};

/// Most colour targets D3D12 binds.
const COLORS: usize = 8;

// ---------------------------------------------------------------------
// The device's draw functions.

/// What draws need of the device beyond Vulkan 1.3's functions, made with
/// it ([`crate::d3d12::device::Device`]).
pub struct Functions {
    /// `VK_EXT_mesh_shader`, where the device has it.
    pub mesh: Option<ash::ext::mesh_shader::Device>,
    /// `maxDrawIndirectCount`: the most draws one indirect command makes.
    pub max_draw_indirect: u32,
    /// The framebuffer's largest size, for a scope without attachments.
    pub max_framebuffer: (u32, u32),
    /// The viewports a draw sets: the device's most with `multiViewport`,
    /// else 1 (as [`crate::pipeline::dynamic`] sets them).
    pub viewports: u32,
    /// `nullDescriptor`: null vertex buffers are bound as null.
    pub null_descriptor: bool,
    /// `dynamicRenderingUnusedAttachments`: a scope's attachments need not
    /// be exactly the pipeline's ([`key_of`]).
    pub unused_attachments: bool,
    /// `VK_KHR_maintenance5`: index buffers bound with their view's size.
    pub maintenance5: Option<ash::khr::maintenance5::Device>,
    /// `robustBufferAccess2` with the index buffer bound at its view's
    /// size (`maintenance5`): an index past the view is fetched as 0, as
    /// on D3D12, so an indexed draw is recorded whole.
    pub robust_indices: bool,
    /// `depthBiasClamp`: without it a bias is set unclamped
    /// (VUID-vkCmdSetDepthBias-depthBiasClamp-00790).
    pub depth_bias_clamp: bool,
    /// The pass `ExecuteIndirect` gates indirect dispatches with
    /// ([`crate::d3d12::indirect`]), made the first time one is counted.
    pub(crate) gate:
        std::sync::OnceLock<std::result::Result<crate::d3d12::indirect::Gate, vk::Result>>,
    core: Arc<Core>,
}

impl Functions {
    pub fn new(core: &Arc<Core>) -> Self {
        let vk = &core.vk;
        let caps = vk.caps();
        // SAFETY: the device's own physical device.
        let limits = unsafe {
            vk.instance()
                .raw()
                .get_physical_device_properties(vk.adapter.physical)
        }
        .limits;
        Self {
            mesh: caps
                .mesh_shader
                .then(|| ash::ext::mesh_shader::Device::new(vk.instance().raw(), vk.raw())),
            max_draw_indirect: limits.max_draw_indirect_count.max(1),
            max_framebuffer: (limits.max_framebuffer_width, limits.max_framebuffer_height),
            viewports: if caps.multi_viewport {
                caps.max_viewports.max(1)
            } else {
                1
            },
            null_descriptor: caps.null_descriptor,
            unused_attachments: caps.dynamic_rendering_unused_attachments,
            depth_bias_clamp: caps.depth_bias_clamp,
            maintenance5: caps
                .maintenance5
                .then(|| ash::khr::maintenance5::Device::new(vk.instance().raw(), vk.raw())),
            robust_indices: caps.robust_buffer_access2 && caps.maintenance5,
            gate: std::sync::OnceLock::new(),
            core: core.clone(),
        }
    }
}

impl Drop for Functions {
    fn drop(&mut self) {
        if let Some(Ok(gate)) = self.gate.take() {
            self.core.retire(move |device| gate.destroy(device));
        }
    }
}

// ---------------------------------------------------------------------
// Rendering scopes.

/// What a scope was begun with, as a pipeline asks for it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    /// The pipeline's colour slots, and which of them have a view.
    count: u8,
    colors: u8,
    depth: bool,
    stencil: bool,
    samples: vk::SampleCountFlags,
    /// Depth is writable, and stencil: each apart, as D3D12's read-only
    /// depth and read-only stencil views are (a shader may read one plane
    /// while the draw writes the other).
    depth_writes: bool,
    stencil_writes: bool,
}

impl Key {
    /// Whether a scope begun with `self` can draw with a pipeline asking
    /// for `want`: the same attachments, and each aspect writable where it
    /// writes it.
    fn serves(&self, want: &Key) -> bool {
        Key {
            depth_writes: want.depth_writes,
            stencil_writes: want.stencil_writes,
            ..*self
        } == *want
            && (self.depth_writes || !want.depth_writes)
            && (self.stencil_writes || !want.stencil_writes)
    }
}

/// A rendering scope open on a list (in its [`Scopes`]).
pub struct Scope {
    key: Key,
    /// The pipeline state the key was taken for (its index in the
    /// recording's [`Held`]): a draw with the same one needs no check.
    pso: u32,
    /// What `pso` asks for ([`key_of`]), which `key` serves: a scope
    /// begun again for its draws is begun with this.
    wants: Key,
    /// Each attachment's image, its subresources, the moves back to the
    /// layouts the tracker has them in after the scope, and whether the
    /// scope writes it (a read-only depth or stencil attachment is not
    /// stored: `VK_ATTACHMENT_STORE_OP_NONE`).
    attached: Vec<(Arc<Image>, Vec<u32>, Vec<Move>, bool)>,
    /// The views attached, by colour slot (null where none), and the depth
    /// view with its read-only flags: render targets set again with the
    /// same views keep the scope.
    colors: [vk::ImageView; COLORS],
    depth: (vk::ImageView, bool, bool),
    /// `OMSetRenderTargets` was called since the scope began: the next
    /// draw compares the targets with the views attached.
    targets_set: bool,
    /// The render area (from the origin) and the layers rendered.
    area: vk::Extent2D,
    layers: u32,
}

impl Scope {
    /// Whether `rects` lie in the scope's render area and layers, as a
    /// clear inside it needs (VUID-vkCmdClearAttachments-pRects-00016,
    /// -06937).
    fn holds(&self, rects: &[vk::ClearRect]) -> bool {
        rects.iter().all(|r| {
            r.rect.offset.x >= 0
                && r.rect.offset.y >= 0
                && r.rect.offset.x as u64 + u64::from(r.rect.extent.width)
                    <= u64::from(self.area.width)
                && r.rect.offset.y as u64 + u64::from(r.rect.extent.height)
                    <= u64::from(self.area.height)
                && u64::from(r.base_array_layer) + u64::from(r.layer_count)
                    <= u64::from(self.layers)
        })
    }

    /// The colour attachment index of `view` in the scope, where it is
    /// attached and `rects` lie in the scope: a clear of it may be
    /// recorded inside.
    pub(crate) fn color_slot(&self, view: vk::ImageView, rects: &[vk::ClearRect]) -> Option<u32> {
        let i = (0..self.key.count as usize)
            .find(|&i| self.key.colors & (1 << i) != 0 && self.colors[i] == view)?;
        self.holds(rects).then_some(i as u32)
    }

    /// Whether a clear of `aspects` of the depth view `view` (with its
    /// read-only flags) may be recorded inside the scope: attached as
    /// such, every aspect cleared attached and writable, `rects` inside.
    pub(crate) fn clears_depth(
        &self,
        view: (vk::ImageView, bool, bool),
        aspects: vk::ImageAspectFlags,
        rects: &[vk::ClearRect],
    ) -> bool {
        let key = &self.key;
        (key.depth || key.stencil)
            && self.depth == view
            && (!aspects.contains(vk::ImageAspectFlags::DEPTH) || (key.depth && key.depth_writes))
            && (!aspects.contains(vk::ImageAspectFlags::STENCIL)
                || (key.stencil && key.stencil_writes))
            && self.holds(rects)
    }

    /// Whether `targets` have the views the scope has attached, in the
    /// slots it uses.
    fn shows(&self, targets: &Targets) -> bool {
        let key = &self.key;
        let colors = (0..key.count as usize).all(|i| {
            key.colors & (1 << i) == 0
                || targets
                    .colors
                    .get(i)
                    .and_then(Option::as_ref)
                    .is_some_and(|t| t.view == self.colors[i])
        });
        let depth = !(key.depth || key.stencil)
            || targets
                .depth
                .as_ref()
                .is_some_and(|t| (t.view, t.read_only_depth, t.read_only_stencil) == self.depth);
        colors && depth
    }
}

/// Why a rendering scope ended; for [`ScopeCounts::kept`], what was
/// recorded inside one that ended it before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// A copy, a buffer write or fill.
    Copy,
    /// A barrier Vulkan needs (a layout to move, or work to order).
    Barrier,
    /// A clear of a view not drawn to in the scope.
    Clear,
    Resolve,
    /// A query resolved, or used again in the recording (Vulkan resets a
    /// query between two uses, outside rendering; a query begun outside
    /// ends outside: VUID-vkCmdEndQuery-None-07007).
    Query,
    Dispatch,
    /// Render targets set that differ from the scope's.
    Targets,
    /// A draw whose pipeline draws to other attachments than the scope's.
    Pipeline,
    RayTracing,
    /// Commands of someone else (a vendor library, a pass of the host).
    Foreign,
    /// `ClearState`.
    State,
    Close,
    /// A debug marker or event: never ends a scope (labels may be
    /// recorded inside one), counted as kept.
    Marker,
}

impl End {
    pub const ALL: [End; 13] = [
        End::Copy,
        End::Barrier,
        End::Clear,
        End::Resolve,
        End::Query,
        End::Dispatch,
        End::Targets,
        End::Pipeline,
        End::RayTracing,
        End::Foreign,
        End::State,
        End::Close,
        End::Marker,
    ];
}

/// What a list did with rendering scopes ([`crate::d3d12::draw`]), and
/// its draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScopeCounts {
    pub begun: u64,
    /// Draws recorded (an `ExecuteIndirect` of draws counts one), and
    /// those that readied the command buffer in full (`Binder::ready_draw`):
    /// the rest took the quick path of a repeated draw.
    pub draws: u64,
    pub readied: u64,
    /// Scopes ended, by [`End`] (its index in [`End::ALL`]).
    pub ended: [u64; End::ALL.len()],
    /// Calls recorded inside an open scope that would end it if Vulkan
    /// needed them outside: markers, the render targets set again,
    /// barriers Vulkan needs none of, clears of an attachment.
    pub kept: [u64; End::ALL.len()],
}

impl ScopeCounts {
    pub fn ended_by(&self, why: End) -> u64 {
        self.ended[why as usize]
    }

    pub fn kept_by(&self, why: End) -> u64 {
        self.kept[why as usize]
    }

    /// Every scope ended.
    pub fn ended(&self) -> u64 {
        self.ended.iter().sum()
    }

    /// `other` added to these.
    pub fn add(&mut self, other: &ScopeCounts) {
        self.begun += other.begun;
        self.draws += other.draws;
        self.readied += other.readied;
        for i in 0..End::ALL.len() {
            self.ended[i] += other.ended[i];
            self.kept[i] += other.kept[i];
        }
    }

    /// The counts by cause, those not zero, for a log.
    pub fn named(counts: &[u64; End::ALL.len()]) -> Vec<(End, u64)> {
        End::ALL
            .iter()
            .zip(counts)
            .filter(|(_, n)| **n > 0)
            .map(|(e, n)| (*e, *n))
            .collect()
    }
}

/// A list's rendering scope, the one open if any, and its counts.
#[derive(Default)]
pub struct Scopes {
    pub(crate) open: Option<Scope>,
    pub counts: ScopeCounts,
}

impl Scopes {
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// `OMSetRenderTargets`: the next draw compares the targets with the
    /// scope's views ([`Scope::shows`]) and ends it only where they differ
    /// (setting targets records nothing in Vulkan).
    pub fn targets_set(&mut self) {
        if let Some(s) = self.open.as_mut() {
            s.pso = u32::MAX;
            s.targets_set = true;
        }
    }

    /// A call that would end the scope was recorded inside it.
    pub fn kept(&mut self, why: End) {
        if self.open.is_some() {
            self.counts.kept[why as usize] += 1;
        }
    }
}

/// The scope counts of the recording `list` last closed; `None` for a
/// list not of this crate.
pub fn list_scope_counts(list: &ID3D12GraphicsCommandList) -> Option<ScopeCounts> {
    let list = list.cast_object_ref::<List>().ok()?;
    Some(list.closed_scope_counts())
}

/// The scope counts of every list of `device` closed so far; `None` for a
/// device not of this crate.
pub fn scope_counts(device: &ID3D12Device) -> Option<ScopeCounts> {
    let device = device
        .cast_object_ref::<crate::d3d12::device::Device>()
        .ok()?;
    Some(*device.core.scopes.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The rendering scopes of the lists closed between `before` and `now`
/// (two of [`scope_counts`]), for the log: begun, and ended and kept by
/// cause.
pub fn scope_counts_line(before: &ScopeCounts, now: &ScopeCounts) -> String {
    let mut d = ScopeCounts {
        begun: now.begun.saturating_sub(before.begun),
        draws: now.draws.saturating_sub(before.draws),
        readied: now.readied.saturating_sub(before.readied),
        ..ScopeCounts::default()
    };
    for i in 0..End::ALL.len() {
        d.ended[i] = now.ended[i].saturating_sub(before.ended[i]);
        d.kept[i] = now.kept[i].saturating_sub(before.kept[i]);
    }
    let named = |counts: &[u64; End::ALL.len()]| {
        ScopeCounts::named(counts)
            .iter()
            .map(|(e, n)| format!("{e:?} {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "rendering scopes begun {}; ended by {}; kept through {}; draws {}, readied in full {}",
        d.begun,
        named(&d.ended),
        named(&d.kept),
        d.draws,
        d.readied
    )
}

/// Ends the scope open in `scopes`, if any, for `why`: an occlusion query
/// active in it ([`ListQueryState::scope_ends`]), the end of rendering, the
/// moves back, and the writes noted for the commands after it.
pub fn end_scope(
    device: &ash::Device,
    command: vk::CommandBuffer,
    textures: &mut Textures,
    scopes: &mut Scopes,
    queries: &mut ListQueryState,
    why: End,
) {
    let Some(s) = scopes.open.take() else {
        return;
    };
    queries.scope_ends(device, command);
    scopes.counts.ended[why as usize] += 1;
    // SAFETY: recording, inside the scope this list began.
    unsafe { device.cmd_end_rendering(command) };
    for (image, units, after, writes) in &s.attached {
        layout::record_moves(device, command, image, after);
        if *writes {
            textures.tracker.drew(image, units, after);
        }
    }
}

/// Records the moves a scope needs on an attachment before it begins
/// ([`layout::Tracker::ensure`]'s): a move of layout from all work to all
/// work, and a move that keeps the layout (a write of the list pending on
/// the attachment) the same way, unless every such write is the store of
/// an earlier scope (`drawn`). That is a scope reopened on its targets
/// after something ended it, and the barrier between the two need only
/// cover the attachment's own stages and accesses: the earlier scope's
/// store op writes in `COLOR_ATTACHMENT_OUTPUT` (depth and stencil in the
/// late fragment tests) and the later one's load op reads in the same
/// stage (the early fragment tests) with an attachment read (*Render Pass
/// Load Operations*, *Render Pass Store Operations*). Vulkan orders
/// nothing between two render pass instances by itself, so the barrier is
/// needed; all other work is left to run on.
fn record_entry(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: &Image,
    moves: &[Move],
    drawn: bool,
    depth: bool,
) {
    if !drawn || moves.iter().all(|m| m.old != m.new) {
        return layout::record_moves(device, command, image, moves);
    }
    let (order, relayout): (Vec<Move>, Vec<Move>) = moves.iter().partition(|m| m.old == m.new);
    layout::record_moves(device, command, image, &relayout);
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let (stages, write, read) = if depth {
        (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            A::DEPTH_STENCIL_ATTACHMENT_READ,
        )
    } else {
        (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            A::COLOR_ATTACHMENT_READ,
        )
    };
    let b = layout::barriers(
        image,
        &order,
        layout::Scope {
            stages,
            access: write,
        },
        layout::Scope {
            stages,
            access: read | write,
        },
    );
    // SAFETY: recording outside a rendering scope; the image is live (the
    // title's promise until the list has run).
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        )
    };
}

/// What a draw with a pipeline does with the targets bound.
enum Fit {
    /// Drawn in a scope of this key.
    Draw(Key),
    /// Not drawn, for this reason (said once per pipeline, not an error
    /// of the list: D3D12 draws or leaves the result undefined).
    Skip(String),
}

/// What a pipeline of `desc` draws to among `targets` ([`Fit`]); `unused`:
/// the device has `dynamicRenderingUnusedAttachments`.
///
/// A slot the pipeline has no format for is left out of the scope, a
/// target bound there or not: D3D12 writes nothing to it, and Vulkan wants
/// no view where the pipeline has none
/// (VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08912). A slot the
/// pipeline has a format for with no target bound is attached as no view
/// where `unused` allows it (-08911: D3D12 drops those writes); a target of
/// another format there (which D3D12 leaves undefined) is left out the
/// same way, the other targets drawn. Without `unused` either is a draw
/// Vulkan cannot make: skipped. Another sample count than the pipeline's
/// (VUID-vkCmdDraw-multisampledRenderToSingleSampled-07285, not relaxed by
/// `unused`) and a depth-stencil target of another format than the
/// pipeline's (-08915, -08918: only `UNDEFINED` may differ) are skipped
/// too; a depth-stencil format with no target bound is drawn without
/// depth where `unused` allows it (the depth test passes with no depth
/// attachment), else skipped.
fn key_of(targets: &Targets, desc: &GraphicsDesc, unused: bool) -> Result<Fit> {
    let samples = desc.multisample.samples;
    let wanted = &desc.targets.colors;
    ensure!(wanted.len() <= COLORS, "{} colour targets", wanted.len());
    let mut colors = 0u8;
    for (i, &format) in wanted.iter().enumerate() {
        if format == vk::Format::UNDEFINED {
            continue;
        }
        match targets.colors.get(i).and_then(Option::as_ref) {
            None if unused => continue,
            None => {
                return Ok(Fit::Skip(format!(
                    "the pipeline draws to render target {i} as format {}, and none is set there",
                    format.as_raw()
                )));
            }
            Some(t) if t.samples != samples => {
                return Ok(Fit::Skip(format!(
                    "the pipeline draws to render target {i} with {} samples, and the target \
                     there has {}",
                    samples.as_raw(),
                    t.samples.as_raw()
                )));
            }
            Some(t) if t.format != format => {
                if unused {
                    continue;
                }
                return Ok(Fit::Skip(format!(
                    "the pipeline draws to render target {i} as format {}, and the target there \
                     is of format {}",
                    format.as_raw(),
                    t.format.as_raw()
                )));
            }
            Some(_) => colors |= 1 << i,
        }
    }
    let ds = &desc.targets;
    let (mut depth, mut stencil) = (false, false);
    if ds.depth != vk::Format::UNDEFINED || ds.stencil != vk::Format::UNDEFINED {
        let format = if ds.depth != vk::Format::UNDEFINED {
            ds.depth
        } else {
            ds.stencil
        };
        match targets.depth.as_ref() {
            None if unused => {}
            None => {
                return Ok(Fit::Skip(format!(
                    "the pipeline draws to a depth-stencil target as format {}, and none is set",
                    format.as_raw()
                )));
            }
            Some(t) if t.format != format || t.samples != samples => {
                return Ok(Fit::Skip(format!(
                    "the pipeline draws to a depth-stencil target as format {} with {} samples, \
                     and the target set is of format {} with {}",
                    format.as_raw(),
                    samples.as_raw(),
                    t.format.as_raw(),
                    t.samples.as_raw()
                )));
            }
            Some(t) => {
                depth = ds.depth != vk::Format::UNDEFINED
                    && t.aspects.contains(vk::ImageAspectFlags::DEPTH);
                stencil = ds.stencil != vk::Format::UNDEFINED
                    && t.aspects.contains(vk::ImageAspectFlags::STENCIL);
            }
        }
    }
    let d = &desc.depth_stencil;
    let stencil_writes = d.stencil_test
        && [d.front, d.back].iter().any(|f| {
            f.write_mask & 0xff != 0
                && [f.fail, f.pass, f.depth_fail]
                    .iter()
                    .any(|&op| op != vk::StencilOp::KEEP)
        });
    Ok(Fit::Draw(Key {
        count: wanted.len() as u8,
        colors,
        depth,
        stencil,
        samples,
        depth_writes: depth && d.depth_write,
        stencil_writes: stencil && stencil_writes,
    }))
}

/// Begins a scope of `key` on `targets`: the moves into attachment
/// layouts, then the beginning of rendering. `draw` gives the area where
/// nothing is attached; `None` where that area is empty (nothing would be
/// drawn).
fn begin_scope(
    device: &ash::Device,
    command: vk::CommandBuffer,
    textures: &mut Textures,
    key: Key,
    pso: u32,
    draw: &Draw,
    max_framebuffer: (u32, u32),
) -> Option<Scope> {
    let targets = textures.targets.clone();
    let mut attached = Vec::new();
    let mut extent = vk::Extent2D {
        width: u32::MAX,
        height: u32::MAX,
    };
    let mut layers = u32::MAX;
    let mut fit = |t: &Target| {
        extent.width = extent.width.min(t.extent.width);
        extent.height = extent.height.min(t.extent.height);
        layers = layers.min(t.layers);
    };
    let mut colors = [vk::RenderingAttachmentInfo::default(); COLORS];
    let mut color_views = [vk::ImageView::null(); COLORS];
    let mut depth_view = (vk::ImageView::null(), false, false);
    for (i, info) in colors.iter_mut().enumerate().take(key.count as usize) {
        if key.colors & (1 << i) == 0 {
            continue;
        }
        let t = targets.colors[i].as_ref().expect("checked by the key");
        color_views[i] = t.view;
        fit(t);
        let units = t.units(vk::ImageAspectFlags::COLOR);
        let drawn = textures.tracker.only_drawn(&t.image, &units);
        let (l, before, after) = textures
            .tracker
            .ensure(&t.image, &units, Use::ColorAttachment);
        record_entry(device, command, &t.image, &before, drawn, false);
        *info = attachment(t.view, l, true);
        attached.push((t.image.clone(), units, after, true));
    }
    let mut depth = vk::RenderingAttachmentInfo::default();
    let mut stencil = vk::RenderingAttachmentInfo::default();
    if key.depth || key.stencil {
        let t = targets.depth.as_ref().expect("checked by the key");
        depth_view = (t.view, t.read_only_depth, t.read_only_stencil);
        fit(t);
        // Each aspect in a layout that writes it where the pipeline does
        // and only reads it otherwise; where the planes share a layout,
        // one that says both (`DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL`
        // and the reverse: [`Use::layout`]).
        let use_ = Use::DepthStencil {
            depth: key.depth_writes,
            stencil: key.stencil_writes,
        };
        for (on, writes, aspect, info) in [
            (
                key.depth,
                key.depth_writes,
                vk::ImageAspectFlags::DEPTH,
                &mut depth,
            ),
            (
                key.stencil,
                key.stencil_writes,
                vk::ImageAspectFlags::STENCIL,
                &mut stencil,
            ),
        ] {
            if !on {
                continue;
            }
            let units = t.units(aspect);
            let drawn = textures.tracker.only_drawn(&t.image, &units);
            let (l, before, after) = textures.tracker.ensure(&t.image, &units, use_);
            record_entry(device, command, &t.image, &before, drawn, true);
            *info = attachment(t.view, l, writes);
            attached.push((t.image.clone(), units, after, writes));
        }
    }
    if attached.is_empty() {
        // No attachments: the area the scissors reach (D3D12 rasterises up
        // to the viewports, and draws nothing outside the scissors).
        let (_, scissors) = draw.viewports_and_scissors();
        extent = scissors
            .iter()
            .fold(vk::Extent2D::default(), |e, s| vk::Extent2D {
                width: e.width.max(s.offset.x as u32 + s.extent.width),
                height: e.height.max(s.offset.y as u32 + s.extent.height),
            });
        extent.width = extent.width.min(max_framebuffer.0);
        extent.height = extent.height.min(max_framebuffer.1);
        layers = 1;
    }
    if extent.width == 0 || extent.height == 0 {
        // Nothing is drawn; the moves made are undone at once.
        for (image, units, after, _) in &attached {
            layout::record_moves(device, command, image, after);
            textures.tracker.wrote(image, units, after);
        }
        return None;
    }
    let mut info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        })
        .layer_count(layers)
        .color_attachments(&colors[..key.count as usize]);
    if key.depth {
        info = info.depth_attachment(&depth);
    }
    if key.stencil {
        info = info.stencil_attachment(&stencil);
    }
    // SAFETY: recording outside a rendering scope; each view is of a live
    // image (the title's promise until the list has run), in the layout
    // named; the area lies inside every attachment.
    unsafe { device.cmd_begin_rendering(command, &info) };
    Some(Scope {
        key,
        pso,
        wants: key,
        attached,
        colors: color_views,
        depth: depth_view,
        targets_set: false,
        area: extent,
        layers,
    })
}

/// An attachment that keeps what is there and what is drawn.
///
/// An attachment the scope does not write (a read-only depth or stencil)
/// is not stored: `VK_ATTACHMENT_STORE_OP_NONE` leaves it unaccessed "as
/// long as no values are written to the attachment during the render
/// pass" (Vulkan 1.3), where `STORE` would count as a write to order
/// against.
fn attachment(
    view: vk::ImageView,
    l: vk::ImageLayout,
    writes: bool,
) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(l)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(if writes {
            vk::AttachmentStoreOp::STORE
        } else {
            vk::AttachmentStoreOp::NONE
        })
}

// ---------------------------------------------------------------------
// What the command buffer has bound for draws.

/// The graphics state the command buffer has, as the list last set it
/// (the [`Binder`]'s `gfx`), and what the draws keep to set it fast.
#[derive(Default)]
pub struct Bound {
    /// The pipeline state bound, by its index in the recording's
    /// [`Held`].
    pso: Option<u32>,
    handle: vk::Pipeline,
    /// How the bound pipeline takes vertex strides: `VERTEX_INPUT_EXT`,
    /// `VERTEX_INPUT_BINDING_STRIDE`, or neither (no vertex input).
    strides: Option<vk::DynamicState>,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    blend: [f32; 4],
    stencil: [u32; 2],
    bounds: [f32; 2],
    topology: vk::PrimitiveTopology,
    restart: bool,
    /// The depth bias the list set (`RSSetDepthBias`) as the command
    /// buffer has it; `None`: the bound pipeline's own.
    bias: Option<[f32; 3]>,
    /// The views the pipeline's input slots were bound from, by slot.
    vertex_views: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    index_view: Option<D3D12_INDEX_BUFFER_VIEW>,
    /// The indices the bound index buffer's view holds (within its
    /// buffer): an indexed draw is bounded to them.
    index_limit: u32,
    /// The scope the draws [`Binder::ready`] stands for draw in: begun
    /// again with it where something ended the scope since.
    key: Option<Key>,
    // What a draw fills before it compares with the above.
    new_viewports: Vec<vk::Viewport>,
    new_scissors: Vec<vk::Rect2D>,
    new_views: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    buffers: Vec<VertexBuffer>,
    /// Buffers found by address lately (start, end, buffer), good while
    /// the registry's generation is `found_in`.
    found: Vec<(u64, u64, vk::Buffer)>,
    found_in: u64,
    // `vkCmdBindVertexBuffers2`'s arrays.
    bind_buffers: Vec<vk::Buffer>,
    bind_offsets: Vec<u64>,
    bind_sizes: Vec<u64>,
    bind_strides: Vec<u64>,
}

fn same_viewports(a: &[vk::Viewport], b: &[vk::Viewport]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            [a.x, a.y, a.width, a.height, a.min_depth, a.max_depth]
                == [b.x, b.y, b.width, b.height, b.min_depth, b.max_depth]
        })
}

/// The input layout of a vertex pipeline.
fn input_of(desc: &GraphicsDesc) -> Option<&crate::pipeline::VertexInput> {
    match &desc.geometry {
        Geometry::Vertex { input, .. } => Some(input),
        Geometry::Mesh { .. } => None,
    }
}

/// The dynamic states whose values (from the pipelines' descriptions)
/// differ between pipelines of `old` and `new`, as bits: each state
/// against the very fields [`crate::pipeline::dynamic::record`] sets it
/// from, so a change of pipeline sets no state it need not (some cost a
/// driver far more than a draw: the three blend states together about
/// 400 ns on the desktop AMD driver this was measured on).
fn changed_states(old: &GraphicsDesc, new: &GraphicsDesc) -> States {
    use vk::DynamicState as S;
    let mut out = 0;
    let mut set = |differs: bool, state: S| {
        if differs {
            out |= dynamic::state_bit(state);
        }
    };
    let (r, q) = (&old.raster, &new.raster);
    set(r.line != q.line, S::LINE_WIDTH);
    set(r.depth_bias != q.depth_bias, S::DEPTH_BIAS);
    set(
        r.depth_bias.enabled() != q.depth_bias.enabled(),
        S::DEPTH_BIAS_ENABLE,
    );
    set(r.cull != q.cull, S::CULL_MODE);
    set(r.front_face != q.front_face, S::FRONT_FACE);
    set(r.depth_clip != q.depth_clip, S::DEPTH_CLAMP_ENABLE_EXT);
    set(r.depth_clip != q.depth_clip, S::DEPTH_CLIP_ENABLE_EXT);
    set(
        r.conservative != q.conservative,
        S::CONSERVATIVE_RASTERIZATION_MODE_EXT,
    );
    let (d, e) = (&old.depth_stencil, &new.depth_stencil);
    set(d.depth_test != e.depth_test, S::DEPTH_TEST_ENABLE);
    set(d.depth_write != e.depth_write, S::DEPTH_WRITE_ENABLE);
    set(d.depth_compare != e.depth_compare, S::DEPTH_COMPARE_OP);
    set(
        d.depth_bounds_test != e.depth_bounds_test,
        S::DEPTH_BOUNDS_TEST_ENABLE,
    );
    set(d.stencil_test != e.stencil_test, S::STENCIL_TEST_ENABLE);
    let ops = |f: &crate::pipeline::StencilFace| (f.fail, f.pass, f.depth_fail, f.compare);
    set(
        ops(&d.front) != ops(&e.front) || ops(&d.back) != ops(&e.back),
        S::STENCIL_OP,
    );
    set(
        (d.front.read_mask, d.back.read_mask) != (e.front.read_mask, e.back.read_mask),
        S::STENCIL_COMPARE_MASK,
    );
    set(
        (d.front.write_mask, d.back.write_mask) != (e.front.write_mask, e.back.write_mask),
        S::STENCIL_WRITE_MASK,
    );
    let (m, n) = (&old.multisample, &new.multisample);
    set(m.samples != n.samples, S::RASTERIZATION_SAMPLES_EXT);
    set(
        (m.samples, m.sample_mask) != (n.samples, n.sample_mask),
        S::SAMPLE_MASK_EXT,
    );
    set(
        old.blend.alpha_to_coverage != new.blend.alpha_to_coverage,
        S::ALPHA_TO_COVERAGE_ENABLE_EXT,
    );
    // The blend states are set for each colour slot of the pipeline: all
    // three again where the count differs.
    let colors = new.targets.colors.len();
    let count = old.targets.colors.len() != colors;
    let any =
        |f: &dyn Fn(crate::pipeline::AttachmentBlend, crate::pipeline::AttachmentBlend) -> bool| {
            count || (0..colors).any(|i| f(old.blend.attachment(i), new.blend.attachment(i)))
        };
    set(any(&|a, b| a.enable != b.enable), S::COLOR_BLEND_ENABLE_EXT);
    set(
        any(&|a, b| {
            (
                a.src_color,
                a.dst_color,
                a.color_op,
                a.src_alpha,
                a.dst_alpha,
                a.alpha_op,
            ) != (
                b.src_color,
                b.dst_color,
                b.color_op,
                b.src_alpha,
                b.dst_alpha,
                b.alpha_op,
            )
        }),
        S::COLOR_BLEND_EQUATION_EXT,
    );
    set(
        any(&|a, b| a.write_mask != b.write_mask),
        S::COLOR_WRITE_MASK_EXT,
    );
    out
}

/// How a pipeline of the dynamic states `mask` takes vertex strides.
fn strides_of(mask: States) -> Option<vk::DynamicState> {
    [
        vk::DynamicState::VERTEX_INPUT_EXT,
        vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
    ]
    .into_iter()
    .find(|&s| mask & dynamic::state_bit(s) != 0)
}

/// Most buffers a list keeps found.
const FOUND: usize = 16;

impl Bound {
    /// The buffer at `address` of this device: buffer, offset, the bytes
    /// left from there ([`crate::d3d12::query::addresses::find_rest`],
    /// kept).
    fn find(&mut self, vk: &crate::Device, address: u64) -> Option<(vk::Buffer, u64, u64)> {
        use crate::d3d12::query::addresses;
        let generation = addresses::generation();
        if generation != self.found_in {
            self.found.clear();
            self.found_in = generation;
        }
        if let Some(&(start, end, buffer)) = self
            .found
            .iter()
            .find(|&&(start, end, _)| start <= address && address < end)
        {
            return Some((buffer, address - start, end - address));
        }
        let (buffer, offset, rest) = addresses::find_rest(vk, address)?;
        if self.found.len() == FOUND {
            self.found.remove(0);
        }
        self.found.push((address - offset, address + rest, buffer));
        Some((buffer, offset, rest))
    }

    /// Fills `new_views` and `buffers` with the vertex buffers the
    /// pipeline's input slots read, from slot 0 on (slots it does not read
    /// null).
    fn vertex_buffers(
        &mut self,
        vk: &crate::Device,
        desc: &GraphicsDesc,
        draw: &Draw,
    ) -> Result<()> {
        self.new_views.clear();
        self.buffers.clear();
        let Geometry::Vertex { input, .. } = &desc.geometry else {
            return Ok(());
        };
        let Some(n) = input.bindings.iter().map(|b| b.binding as usize + 1).max() else {
            return Ok(());
        };
        let null = VertexBuffer {
            buffer: vk::Buffer::null(),
            offset: 0,
            size: vk::WHOLE_SIZE,
            stride: 0,
        };
        self.buffers.resize(n, null);
        self.new_views
            .resize(n, D3D12_VERTEX_BUFFER_VIEW::default());
        for b in &input.bindings {
            let slot = b.binding as usize;
            let v = *draw
                .vertex_buffers
                .get(slot)
                .with_context(|| format!("input slot {slot}"))?;
            self.new_views[slot] = v;
            self.buffers[slot].stride = u64::from(v.StrideInBytes);
            if v.BufferLocation == 0 || v.SizeInBytes == 0 {
                // D3D12's null view: zeros (a null buffer with
                // `nullDescriptor`, [`crate::pipeline::dynamic`]).
                continue;
            }
            let (buffer, offset, rest) = self.find(vk, v.BufferLocation).with_context(|| {
                format!(
                    "vertex buffer {slot} at {:#x}: no buffer of this device there",
                    v.BufferLocation
                )
            })?;
            self.buffers[slot] = VertexBuffer {
                buffer,
                offset,
                size: u64::from(v.SizeInBytes).min(rest),
                stride: u64::from(v.StrideInBytes),
            };
        }
        Ok(())
    }

    /// Binds `buffers` in runs of slots, as
    /// [`crate::pipeline::dynamic::vertex_buffer_runs`] does: a null one as
    /// null with `null_descriptor`, else left out; strides given where the
    /// pipeline takes them so.
    ///
    /// # Safety
    /// `command` is recording on `device`; the buffers are live.
    unsafe fn bind_vertex_buffers(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        null_descriptor: bool,
    ) {
        let with_strides = self.strides == Some(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        let mut first = 0u32;
        let mut slot = 0usize;
        let n = self.buffers.len();
        while slot <= n {
            let skip =
                slot == n || (self.buffers[slot].buffer == vk::Buffer::null() && !null_descriptor);
            if skip {
                if !self.bind_buffers.is_empty() {
                    // SAFETY: the caller's word; the arrays are one long.
                    unsafe {
                        device.cmd_bind_vertex_buffers2(
                            command,
                            first,
                            &self.bind_buffers,
                            &self.bind_offsets,
                            Some(&self.bind_sizes),
                            with_strides.then_some(&self.bind_strides[..]),
                        )
                    };
                }
                self.bind_buffers.clear();
                self.bind_offsets.clear();
                self.bind_sizes.clear();
                self.bind_strides.clear();
                first = slot as u32 + 1;
            } else {
                let b = self.buffers[slot];
                let null = b.buffer == vk::Buffer::null();
                self.bind_buffers.push(b.buffer);
                self.bind_offsets.push(if null { 0 } else { b.offset });
                self.bind_sizes
                    .push(if null { vk::WHOLE_SIZE } else { b.size });
                self.bind_strides.push(b.stride);
            }
            slot += 1;
        }
    }

    /// The index buffer of `view`: buffer, offset, the bytes of whole
    /// indices the view holds within the buffer, type.
    fn index_buffer(
        &mut self,
        vk: &crate::Device,
        view: &D3D12_INDEX_BUFFER_VIEW,
    ) -> Result<(vk::Buffer, u64, u64, vk::IndexType)> {
        let ty = match view.Format {
            DXGI_FORMAT_R16_UINT => vk::IndexType::UINT16,
            DXGI_FORMAT_R32_UINT => vk::IndexType::UINT32,
            f => bail!("an index buffer of format {}", f.0),
        };
        let (buffer, offset, rest) = self.find(vk, view.BufferLocation).with_context(|| {
            format!(
                "the index buffer at {:#x}: no buffer of this device there",
                view.BufferLocation
            )
        })?;
        // VUID-vkCmdBindIndexBuffer-offset-08783; D3D12 asks the same.
        ensure!(
            offset.is_multiple_of(if ty == vk::IndexType::UINT16 { 2 } else { 4 }),
            "an index buffer at {:#x}, not aligned to its indices",
            view.BufferLocation
        );
        let unit = if ty == vk::IndexType::UINT16 { 2 } else { 4 };
        let size = u64::from(view.SizeInBytes).min(rest) / unit * unit;
        Ok((buffer, offset, size, ty))
    }
}

/// The kind of draw recorded.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    Vertices,
    Indexed,
    Mesh,
}

impl Shape {
    /// The shape's bit in [`Binder::ready`].
    pub(crate) fn bit(self) -> u8 {
        match self {
            Shape::Vertices => 1,
            Shape::Indexed => 2,
            Shape::Mesh => 4,
        }
    }

    /// The shapes a successful readying for `self` readies: an indexed
    /// draw's state is a draw's of vertices with an index buffer.
    fn readies(self) -> u8 {
        match self {
            Shape::Indexed => Shape::Indexed.bit() | Shape::Vertices.bit(),
            s => s.bit(),
        }
    }
}

impl Binder {
    /// A pass of the host's own (the binary occlusion pass) bound a compute
    /// pipeline and pushed constants of its own layout: the list's are
    /// bound and pushed again at the next dispatch and draw (a draw's
    /// flush, on its quick path too: nothing else a draw readies is
    /// touched, so [`Binder::ready`] stays).
    pub(crate) fn disturbed(&mut self) {
        self.compute.forget_bound();
        self.graphics.forget_pushed();
    }

    /// Readies a draw the command buffer is ready for but for root
    /// arguments and the scope ([`Binder::ready`]): the root arguments and
    /// heaps flushed (only what changed is recorded), a scope begun on the
    /// attachments of the last where something ended it, and the optimised
    /// link bound where it replaced the fast one since (the pipelines
    /// declare the same dynamic states). Everything else stays as
    /// [`Binder::ready_draw`], the one place that sets it up, left it.
    /// `false` where nothing would be drawn (no area to render to).
    #[allow(clippy::too_many_arguments)]
    fn draw_again(
        &mut self,
        core: &Core,
        functions: &Functions,
        held: &Held,
        command: vk::CommandBuffer,
        pool: &Pool,
        textures: &mut Textures,
        scopes: &mut Scopes,
        queries: &mut ListQueryState,
    ) -> Result<bool> {
        let device = core.vk.raw();
        let pso_key = self.pipeline.context("no pipeline state set")?;
        let key = self.gfx.key.context("ready without a scope key")?;
        self.flush(held, core, command, pool, true)?;
        if scopes.open.is_none() {
            // As `ready_draw` begins one: on the same targets and pipeline
            // the key was taken for.
            queries.before_scope(device, command);
            match begin_scope(
                device,
                command,
                textures,
                key,
                pso_key,
                &self.draw,
                functions.max_framebuffer,
            ) {
                Some(s) => {
                    scopes.open = Some(s);
                    scopes.counts.begun += 1;
                }
                None => return Ok(false),
            }
        }
        let handle = held.get(pso_key).pipeline().handle();
        if handle != self.gfx.handle {
            // SAFETY: recording inside a scope of the pipeline's
            // attachments (the key).
            unsafe { device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, handle) };
            self.gfx.handle = handle;
        }
        Ok(true)
    }

    /// Readies the command buffer for a draw of `shape`, in a rendering
    /// scope: the pipeline, its dynamic states, root arguments, heaps,
    /// vertex and index buffers. `false` where nothing would be drawn
    /// (no area to render to).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ready_draw(
        &mut self,
        core: &Core,
        functions: &Functions,
        held: &Held,
        command: vk::CommandBuffer,
        pool: &Pool,
        textures: &mut Textures,
        scopes: &mut Scopes,
        queries: &mut ListQueryState,
        shape: Shape,
    ) -> Result<bool> {
        // Nothing is ready until this succeeds (an error part way leaves
        // the next draw on this path too).
        self.ready = 0;
        let device = core.vk.raw();
        let pso_key = self.pipeline.context("no pipeline state set")?;
        let pso = held.get(pso_key);
        let want = if shape == Shape::Mesh {
            Kind::Mesh
        } else {
            Kind::Vertex
        };
        ensure!(
            pso.kind == want,
            "a draw of {} with a {:?} pipeline state",
            match shape {
                Shape::Mesh => "mesh groups",
                _ => "vertices",
            },
            pso.kind
        );
        let pipeline = pso.pipeline();
        let desc = pipeline
            .graphics_desc()
            .context("a graphics pipeline state without a description")?;

        // The scope: kept where it serves the pipeline.
        let open = scopes.open.as_ref().map(|s| (s.pso, s.wants));
        let key = match open {
            Some((p, k)) if p == pso_key => k,
            _ => {
                let k = match key_of(&textures.targets, desc, functions.unused_attachments)? {
                    Fit::Draw(k) => k,
                    Fit::Skip(why) => {
                        if !pso.skipped.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::warn!(
                                "d3d12 on vulkan: draws with a pipeline state skipped: {why} \
                                 (said once per pipeline state)"
                            );
                        }
                        return Ok(false);
                    }
                };
                let verdict = scopes.open.as_ref().map(|s| {
                    if !s.key.serves(&k) {
                        Some(End::Pipeline)
                    } else if !s.shows(&textures.targets) {
                        Some(End::Targets)
                    } else {
                        None
                    }
                });
                match verdict {
                    Some(Some(why)) => end_scope(device, command, textures, scopes, queries, why),
                    Some(None) => {
                        let s = scopes.open.as_mut().expect("open");
                        if std::mem::take(&mut s.targets_set) {
                            scopes.counts.kept[End::Targets as usize] += 1;
                        }
                        s.pso = pso_key;
                        s.wants = k;
                    }
                    None => {}
                }
                k
            }
        };

        // Topology and restart, checked before anything is recorded.
        let mut topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        let mut restart = false;
        if let Geometry::Vertex { primitive, .. } = &desc.geometry {
            let t = cs::topology(self.draw.topology).with_context(|| {
                format!("primitive topology {}: none set", self.draw.topology.0)
            })?;
            let class = match primitive {
                PrimitiveClass::Point => TopologyClass::Point,
                PrimitiveClass::Line => TopologyClass::Line,
                PrimitiveClass::Triangle => TopologyClass::Triangle,
            };
            ensure!(
                t.class == class,
                "a {:?} topology with a pipeline of {class:?}s",
                t.class
            );
            topology = t.vk;
            let cut = if pso.dynamic_strip_cut {
                self.draw.strip_cut
            } else {
                pso.strip_cut
            };
            restart = cs::primitive_restart(cut, &t);
        }

        // Root arguments, heaps (allowed inside a scope or out).
        self.flush(held, core, command, pool, true)?;

        if scopes.open.is_none() {
            // A query split from the scope it began in goes on counting
            // from here, outside any scope ([`crate::d3d12::query`]).
            queries.before_scope(device, command);
            match begin_scope(
                device,
                command,
                textures,
                key,
                pso_key,
                &self.draw,
                functions.max_framebuffer,
            ) {
                Some(s) => {
                    scopes.open = Some(s);
                    scopes.counts.begun += 1;
                }
                None => return Ok(false),
            }
        }

        // The pipeline and its dynamic states.
        let handle = pipeline.handle();
        let new_pso = self.gfx.pso != Some(pso_key);
        let dirty = std::mem::take(&mut self.draw_dirty);
        if new_pso || dirty {
            let g = &mut self.gfx;
            let d = &self.draw;
            d.viewports_and_scissors_into(&mut g.new_viewports, &mut g.new_scissors);
            g.vertex_buffers(&core.vk, desc, d)?;
            // What a change of pipeline sets. The first pipeline bound (or
            // the first since the binding state was let go): every state.
            // Another: the states the new one declares and the old did not
            // (the old one's static state took their place: "when a
            // pipeline object is bound, any pipeline object state that is
            // not specified as dynamic is applied to the command buffer
            // state", *Pipeline Binding*), and those both declare whose
            // values (from the descriptions) differ. Then, in either case
            // but the first, what the list changed.
            let mask = pipeline.dynamic_mask();
            let (all, added, changed, input_changed) = match g.pso {
                None => (true, mask, 0, true),
                Some(old) if new_pso => {
                    let old = held.get(old).pipeline();
                    let old_desc = old
                        .graphics_desc()
                        .context("the bound pipeline's description")?;
                    let both = old.dynamic_mask() & mask;
                    (
                        false,
                        mask & !old.dynamic_mask(),
                        changed_states(old_desc, desc) & both,
                        input_of(old_desc) != input_of(desc),
                    )
                }
                Some(_) => (false, 0, 0, false),
            };
            // Also with the pipeline state unchanged: its optimised link
            // may have replaced the fast one since the last bind, and the
            // handle noted below is taken as the one bound.
            // `g.handle` is what the command buffer has bound, set where
            // it is bound and nowhere else (the draws are counted by it).
            if all || handle != g.handle {
                // SAFETY: recording inside a rendering scope whose
                // attachments are the pipeline's (the key).
                unsafe {
                    device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, handle)
                };
                g.handle = handle;
            }
            g.pso = Some(pso_key);
            g.strides = strides_of(mask);
            let vertex_bits = dynamic::state_bit(vk::DynamicState::VERTEX_INPUT_EXT)
                | dynamic::state_bit(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            let mut vertex_done = false;
            if added != 0 {
                // The vertex buffers too where their strides are among the
                // states set.
                let buffers = all || added & vertex_bits != 0;
                let values = DrawValues {
                    viewports: &g.new_viewports,
                    scissors: &g.new_scissors,
                    blend_constants: d.blend_factor,
                    stencil_reference: d.stencil_reference,
                    depth_bounds: d.depth_bounds,
                    topology,
                    primitive_restart: restart,
                    vertex_buffers: if buffers { &g.buffers } else { &[] },
                };
                // SAFETY: as above, the pipeline bound.
                unsafe {
                    core.engine
                        .record_dynamic_mask(command, pipeline, added, &values)
                };
                vertex_done = buffers;
            }
            if changed != 0 {
                // SAFETY: as above.
                unsafe {
                    core.engine.record_dynamic_mask(
                        command,
                        pipeline,
                        changed,
                        &DrawValues::default(),
                    )
                };
            }
            if !all {
                // What the list set, where it changed, set as
                // `crate::pipeline::dynamic` sets it (a state the bound
                // pipeline does not declare is kept by the command buffer
                // for the next one that does; topology and restart only
                // change for vertex pipelines).
                let n = g.new_viewports.len().min(functions.viewports as usize);
                // SAFETY (each): recording inside the scope, the pipeline
                // bound.
                unsafe {
                    if !same_viewports(&g.viewports, &g.new_viewports) {
                        device.cmd_set_viewport_with_count(command, &g.new_viewports[..n]);
                    }
                    if g.scissors != g.new_scissors {
                        device.cmd_set_scissor_with_count(command, &g.new_scissors[..n]);
                    }
                    if g.blend != d.blend_factor {
                        device.cmd_set_blend_constants(command, &d.blend_factor);
                    }
                    if g.stencil[0] != d.stencil_reference[0] {
                        device.cmd_set_stencil_reference(
                            command,
                            vk::StencilFaceFlags::FRONT,
                            d.stencil_reference[0],
                        );
                    }
                    if g.stencil[1] != d.stencil_reference[1] {
                        device.cmd_set_stencil_reference(
                            command,
                            vk::StencilFaceFlags::BACK,
                            d.stencil_reference[1],
                        );
                    }
                    if g.bounds != d.depth_bounds {
                        device.cmd_set_depth_bounds(command, d.depth_bounds[0], d.depth_bounds[1]);
                    }
                    if g.topology != topology {
                        device.cmd_set_primitive_topology(command, topology);
                    }
                    if g.restart != restart {
                        device.cmd_set_primitive_restart_enable(command, restart);
                    }
                }
                if !vertex_done && (input_changed || g.vertex_views != g.new_views) {
                    let strides_changed = input_changed
                        || g.vertex_views.len() != g.new_views.len()
                        || g.vertex_views
                            .iter()
                            .zip(&g.new_views)
                            .any(|(a, b)| a.StrideInBytes != b.StrideInBytes);
                    if strides_changed && g.strides == Some(vk::DynamicState::VERTEX_INPUT_EXT) {
                        // The strides are in the vertex input state: set
                        // again, which binds the buffers too.
                        let values = DrawValues {
                            vertex_buffers: &g.buffers,
                            ..DrawValues::default()
                        };
                        // SAFETY: as above.
                        unsafe {
                            core.engine.record_dynamic_mask(
                                command,
                                pipeline,
                                dynamic::state_bit(vk::DynamicState::VERTEX_INPUT_EXT),
                                &values,
                            )
                        };
                    } else {
                        // SAFETY: as above; the buffers are live (the
                        // title's promise until the list has run).
                        unsafe {
                            g.bind_vertex_buffers(device, command, functions.null_descriptor)
                        };
                    }
                }
            }
            // The list's depth bias for a pipeline made with
            // `DYNAMIC_DEPTH_BIAS`, set again after the pipeline's own
            // where the pipeline changed; the pipeline's again where the
            // list's is no longer drawn with.
            let bias = d.depth_bias.filter(|_| pso.dynamic_depth_bias);
            if bias != g.bias || (bias.is_some() && new_pso) {
                match bias {
                    Some([constant, clamp, slope]) => {
                        let clamp = if functions.depth_bias_clamp {
                            clamp
                        } else {
                            0.0
                        };
                        // SAFETY: recording inside the scope, the pipeline
                        // bound (it declares both states).
                        unsafe {
                            device.cmd_set_depth_bias(command, constant, clamp, slope);
                            device.cmd_set_depth_bias_enable(
                                command,
                                constant != 0.0 || slope != 0.0,
                            );
                        }
                    }
                    None => {
                        let bits = dynamic::state_bit(vk::DynamicState::DEPTH_BIAS)
                            | dynamic::state_bit(vk::DynamicState::DEPTH_BIAS_ENABLE);
                        // SAFETY: as above.
                        unsafe {
                            core.engine.record_dynamic_mask(
                                command,
                                pipeline,
                                bits,
                                &DrawValues::default(),
                            )
                        };
                    }
                }
                g.bias = bias;
            }
            std::mem::swap(&mut g.viewports, &mut g.new_viewports);
            std::mem::swap(&mut g.scissors, &mut g.new_scissors);
            std::mem::swap(&mut g.vertex_views, &mut g.new_views);
            g.blend = d.blend_factor;
            g.stencil = d.stencil_reference;
            g.bounds = d.depth_bounds;
            g.topology = topology;
            g.restart = restart;
        } else if self.gfx.handle != handle {
            // The optimised link replaced the fast one: the dynamic states
            // set stay (the pipelines declare the same).
            // SAFETY: recording inside the scope.
            unsafe { device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, handle) };
            self.gfx.handle = handle;
        }

        if shape == Shape::Indexed {
            let view = self.draw.index_buffer.context("no index buffer set")?;
            if self.gfx.index_view != Some(view) {
                let (buffer, offset, size, ty) = self.gfx.index_buffer(&core.vk, &view)?;
                // SAFETY: recording; a live buffer of this device, the
                // offset aligned to the type, `size` whole indices inside
                // the buffer from there (VUID-vkCmdBindIndexBuffer2-size-
                // 08767, -08768), and not 0 (a view of nothing binds the
                // rest, which no draw reads: its limit is 0).
                unsafe {
                    match &functions.maintenance5 {
                        Some(m5) if size > 0 => {
                            m5.cmd_bind_index_buffer2(command, buffer, offset, size, ty)
                        }
                        _ => device.cmd_bind_index_buffer(command, buffer, offset, ty),
                    }
                };
                self.gfx.index_view = Some(view);
                self.gfx.index_limit = (size / if ty == vk::IndexType::UINT16 { 2 } else { 4 })
                    .min(u64::from(u32::MAX)) as u32;
            }
        }
        self.gfx.key = Some(key);
        self.ready = shape.readies();
        Ok(true)
    }
}

// ---------------------------------------------------------------------
// The list's methods.

impl List {
    /// Readies a draw of `shape` and records it with `f` (the device, its
    /// draw functions, the command buffer, the pool); a draw that cannot
    /// be made is dropped, said, and answered by `Close` (as
    /// [`crate::d3d12::bind`]'s calls).
    pub(crate) fn draw_with(
        &self,
        what: &'static str,
        shape: Shape,
        f: impl FnOnce(&ash::Device, &Functions, vk::CommandBuffer, &Pool, u32) -> Result<()>,
    ) {
        if self.kind != D3D12_COMMAND_LIST_TYPE_DIRECT {
            // D3D12 draws on direct lists only; the family of another may
            // not run graphics work at all.
            tracing::error!(
                kind = self.kind.0,
                "{what} on a list that is not direct: dropped"
            );
            return self.fail(E_INVALIDARG);
        }
        let core = &self.device.core;
        let functions = &self.device.draws;
        self.with_open(|o| {
            o.mark(what, Some(true));
            // `LARP_VK_ISOLATE`: the draw alone between two full barriers,
            // outside any scope.
            let isolated = o.isolated();
            if isolated {
                o.end_scope(End::Barrier);
                crate::d3d12::list::full_barrier(o.device, o.command, false);
            }
            let b = &mut *o.binder;
            let queries = &mut *o.queries;
            o.scopes.counts.draws += 1;
            let ready = if b.ready & shape.bit() != 0 && b.pipeline == b.gfx.pso {
                // Nothing a draw readies changed since a draw of this
                // shape readied the command buffer for this pipeline
                // state ([`Binder::ready`]).
                b.draw_again(
                    core, functions, o.held, o.command, o.pool, o.textures, o.scopes, queries,
                )
            } else {
                o.scopes.counts.readied += 1;
                b.ready_draw(
                    core, functions, o.held, o.command, o.pool, o.textures, o.scopes, queries,
                    shape,
                )
            };
            let drawn = ready.and_then(|go| {
                if go {
                    queries.at_draw(o.device, o.command);
                    f(o.device, functions, o.command, o.pool, b.gfx.index_limit)
                } else {
                    Ok(())
                }
            });
            match drawn {
                Ok(()) => {
                    if let Some(i) = b.pipeline {
                        o.held.drew(i, b.gfx.handle);
                    }
                }
                Err(e) => {
                    tracing::error!(error = %format!("{e:#}"), "{what}: dropped");
                    o.fail(E_INVALIDARG);
                }
            }
            if isolated {
                o.end_scope(End::Barrier);
                crate::d3d12::list::full_barrier(o.device, o.command, false);
            }
        });
    }

    pub(super) fn draw_instanced(&self, vertices: u32, instances: u32, first: u32, base: u32) {
        if vertices == 0 || instances == 0 {
            return;
        }
        self.draw_with(
            "DrawInstanced",
            Shape::Vertices,
            |device, _, command, _, _| {
                // SAFETY: recording in a scope with everything the pipeline
                // reads bound.
                unsafe { device.cmd_draw(command, vertices, instances, first, base) };
                Ok(())
            },
        );
    }

    pub(super) fn draw_indexed_instanced(
        &self,
        indices: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        if indices == 0 || instances == 0 {
            return;
        }
        self.draw_with(
            "DrawIndexedInstanced",
            Shape::Indexed,
            |device, functions, command, _, limit| {
                // D3D12 fetches index 0 past the view (the out-of-bounds
                // index fetch of the D3D11.3 functional specification).
                // With robust buffer access and the buffer bound at the
                // view's size, Vulkan does the same: the draw is recorded
                // whole. Without, Vulkan reads no index past the range
                // bound (VUID-vkCmdDrawIndexed-robustBufferAccess2-08798):
                // the draw stops at the view's end, and the primitives
                // past it, of index 0 on D3D12, are not drawn. (A view of
                // nothing binds no size: nothing is drawn either way.)
                let indices = if functions.robust_indices && limit > 0 {
                    indices
                } else {
                    indices.min(limit.saturating_sub(first))
                };
                if indices == 0 {
                    return Ok(());
                }
                // SAFETY: as above, with the index buffer bound and the
                // indices inside its range.
                unsafe {
                    device.cmd_draw_indexed(
                        command,
                        indices,
                        instances,
                        first,
                        base_vertex,
                        base_instance,
                    )
                };
                Ok(())
            },
        );
    }

    pub(super) fn dispatch_mesh(&self, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        self.draw_with(
            "DispatchMesh",
            Shape::Mesh,
            |_, functions, command, _, _| {
                let mesh = functions
                    .mesh
                    .as_ref()
                    .context("a mesh draw on a device without VK_EXT_mesh_shader")?;
                // SAFETY: as above, with a mesh pipeline bound.
                unsafe { mesh.cmd_draw_mesh_tasks(command, x, y, z) };
                Ok(())
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(colors: u8, writes: bool) -> Key {
        Key {
            count: 2,
            colors,
            depth: true,
            stencil: false,
            samples: vk::SampleCountFlags::TYPE_1,
            depth_writes: writes,
            stencil_writes: false,
        }
    }

    #[test]
    fn the_scope_line_says_what_changed_since_the_last_by_cause() {
        let mut before = ScopeCounts::default();
        before.begun = 10;
        before.ended[End::Barrier as usize] = 4;
        let mut now = before;
        now.begun = 25;
        now.ended[End::Barrier as usize] = 9;
        now.ended[End::Dispatch as usize] = 3;
        now.kept[End::Marker as usize] = 2;
        before.draws = 100;
        before.readied = 40;
        now.draws = 160;
        now.readied = 45;
        assert_eq!(
            scope_counts_line(&before, &now),
            "rendering scopes begun 15; ended by Barrier 5, Dispatch 3; kept through Marker 2; \
             draws 60, readied in full 5"
        );
    }

    #[test]
    fn a_writable_scope_serves_read_only_pipelines_and_not_the_reverse() {
        assert!(key(3, true).serves(&key(3, false)));
        assert!(key(3, true).serves(&key(3, true)));
        assert!(!key(3, false).serves(&key(3, true)));
        assert!(key(3, false).serves(&key(3, false)));
        // Other attachments: never.
        assert!(!key(1, true).serves(&key(3, false)));
    }

    #[test]
    fn depth_and_stencil_writes_are_served_each_apart() {
        let ds = |depth_writes, stencil_writes| Key {
            stencil: true,
            depth_writes,
            stencil_writes,
            ..key(0, false)
        };
        assert!(ds(true, true).serves(&ds(false, true)));
        assert!(ds(true, true).serves(&ds(true, false)));
        // A scope writing stencil only (its depth read by a shader) does
        // not serve a depth write, nor the reverse.
        assert!(!ds(false, true).serves(&ds(true, false)));
        assert!(!ds(true, false).serves(&ds(false, true)));
        assert!(!ds(false, true).serves(&ds(true, true)));
        assert!(ds(false, true).serves(&ds(false, false)));
    }
}
