//! What a list binds: the pipeline state, the root signatures and their
//! arguments, the descriptor heaps, and the state a draw reads.
//!
//! **Root arguments.** D3D12 keeps one root signature and one set of root
//! arguments for compute and another for graphics ([`Point`]). A
//! root signature set again is no change; a different one drops every
//! argument ("If a root signature is changed on a command list, all
//! previous root arguments become stale", *Using a Root Signature*), and
//! a pipeline change changes nothing of them. The list keeps each
//! parameter's value ([`Value`]) and writes nothing to the command buffer
//! when it is set: at the next dispatch (or draw) the values are laid out
//! in each stage's block ([`write_block`], offsets from
//! [`crate::convert::layout`]) and pushed, if anything changed since the
//! last push. A root constant is its dwords, a root view the buffer's
//! device address (the D3D12 address the caller passes is the Vulkan
//! device address of our buffers, [`crate::d3d12::resource`]), a table the
//! heap index of its first descriptor, whatever the table's length: the
//! translated shaders index the heap themselves from there. A block too
//! large for its share of the push constants is written to the
//! allocator's memory ([`crate::d3d12::transient`]) and its address
//! pushed.
//!
//! **Heaps.** `SetDescriptorHeaps` names the shader-visible heaps; each is
//! asked what it is through [`shader_visible`] (the descriptor heaps part
//! makes them; until it lands, [`StandInHeap`] is the only one). At the
//! next dispatch or draw their descriptor buffers are bound
//! (`vkCmdBindDescriptorBuffersEXT`), each bind point's sets pointed at
//! them (`vkCmdSetDescriptorBufferOffsetsEXT`), and the pipeline's
//! immediate samplers bound after them. A pipeline of another layout
//! (other immediate samplers) has its sets pointed again.
//!
//! **Draw state.** Topology, vertex and index buffers, viewports,
//! scissors, blend factor, stencil reference and depth bounds are kept
//! ([`Draw`]) for the draw ([`crate::d3d12::draw`]), which begins
//! rendering, binds the pipeline and sets the dynamic states from them.
//! The setters record nothing, so they leave a rendering scope open;
//! a dispatch ends it.
//!
//! **Per call.** A draw or a setter is the hottest code of the host (a
//! title issues tens of thousands a frame), and every atomic
//! read-modify-write costs it a fence that drains the driver's
//! write-combined command memory ([`crate::d3d12::exclusive`]). So the
//! binding state changes no reference count and allocates nothing per
//! call: pipeline states are held once per recording ([`Held`]) and named
//! by index, root signatures and heaps are cloned only when they change,
//! root constants are written in place, viewports and scissors kept in
//! arrays of D3D12's sixteen.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use windows::Win32::Foundation::{E_INVALIDARG, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, Interface, Ref};

use crate::convert::layout::StageLayout;
use crate::d3d12::core::Core;
use crate::d3d12::draw::End;
use crate::d3d12::list::{List, Open, Pool};
use crate::d3d12::pso::{self, PipelineState};
use crate::d3d12::root::{self, Kind, Param, RootInfo, TableHeap};
use crate::pipeline::{AccelerationHeap, DescriptorMode, PipelineLayout};

// ---------------------------------------------------------------------
// Heaps: what the descriptor heaps part provides.

/// Where a shader-visible heap's descriptors are.
#[derive(Clone, PartialEq, Eq)]
pub enum HeapPlace {
    /// Buffer mode ([`DescriptorMode::Buffer`]): a descriptor buffer by
    /// its device address and the usage it was made with
    /// (`RESOURCE_DESCRIPTOR_BUFFER_EXT` for views,
    /// `SAMPLER_DESCRIPTOR_BUFFER_EXT` for samplers). Slot 0 of the heap
    /// is at `offset`, a multiple of
    /// [`crate::pipeline::Heaps::offset_alignment`], and the buffer holds a
    /// whole set from there ([`crate::pipeline::Heaps::buffer_sizes`]).
    /// `acceleration`: where [`crate::pipeline::Heaps::acceleration`] is
    /// `Own`, the offset of the structures' own array in the same buffer.
    Buffer {
        address: u64,
        usage: vk::BufferUsageFlags,
        offset: u64,
        acceleration: Option<u64>,
    },
    /// Classic mode: a view heap's seven sets, one per
    /// [`larp_bind::HeapKind`], or a sampler heap's one set.
    Sets(Vec<vk::DescriptorSet>),
}

/// A shader-visible descriptor heap, as a list binds it.
#[derive(Clone, PartialEq, Eq)]
pub struct HeapBinding {
    /// A sampler heap; else a view heap.
    pub samplers: bool,
    /// `GetGPUDescriptorHandleForHeapStart`, and the step between two
    /// handles (`GetDescriptorHandleIncrementSize`).
    pub gpu_start: u64,
    pub increment: u64,
    /// The heap's descriptors.
    pub count: u32,
    pub place: HeapPlace,
}

impl HeapBinding {
    /// The index in the heap of the descriptor `handle` names: D3D12
    /// handles are the heap's start plus the index times the increment.
    /// `None` for a handle outside the heap.
    pub fn index_of(&self, handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<u32> {
        let from = handle.ptr.checked_sub(self.gpu_start)?;
        if self.increment == 0 || from % self.increment != 0 {
            return None;
        }
        let index = from / self.increment;
        (index < u64::from(self.count)).then_some(index as u32)
    }
}

/// What the descriptor heaps part implements on its heap object, for
/// lists: the heap as it is bound.
pub trait ShaderVisibleHeap {
    fn binding(&self) -> HeapBinding;
}

/// The heap behind `heap`, where it is a shader-visible heap of ours.
/// The descriptor heaps part adds its own heap's type here.
pub fn shader_visible(heap: &ID3D12DescriptorHeap) -> Option<HeapBinding> {
    let h = heap
        .cast_object_ref::<crate::d3d12::descriptor::DescriptorHeap>()
        .ok()?;
    h.slots.visible.then(|| h.binding())
}

// ---------------------------------------------------------------------
// Pipeline states.

/// Hashes a pointer: its bits mixed by one multiplication (Fibonacci
/// hashing), enough for addresses and far cheaper than SipHash.
#[derive(Default)]
pub struct PointerHasher(u64);

impl Hasher for PointerHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// The pipeline states a recording set, each held once until the list is
/// reset, and named by their index here. D3D12 has the title keep them
/// alive until the list has run; holding them makes that true of a title
/// that does not, at one reference per state and recording rather than
/// one per call. A state is found by its interface pointer, which the
/// reference held here keeps from being reused by another object.
#[derive(Default)]
pub struct Held {
    list: Vec<ComObject<PipelineState>>,
    index: HashMap<usize, u32, BuildHasherDefault<PointerHasher>>,
    /// The draws recorded with each, through its fast link and through
    /// its final pipeline: given to the engine when the recording is let
    /// go ([`crate::pipeline::Engine::drawn`]).
    draws: Vec<[u32; 2]>,
}

impl Held {
    /// The index of `pso`, held from now on; `None` for a pipeline state
    /// not of this crate.
    pub fn hold(&mut self, pso: &ID3D12PipelineState) -> Option<u32> {
        let key = pso.as_raw() as usize;
        if let Some(&i) = self.index.get(&key) {
            return Some(i);
        }
        let i = self.list.len() as u32;
        let p = pso::of(pso)?;
        self.list.push(p);
        self.draws.push([0; 2]);
        self.index.insert(key, i);
        Some(i)
    }

    /// A draw was recorded with state `i`, its pipeline `bound` (the fast
    /// link or the final pipeline).
    ///
    /// The first draw through a fast link in the recording asks for its
    /// optimised link (`crate::pipeline::Engine::wanted`): a pipeline set
    /// and never drawn with is not worth one.
    pub fn drew(&mut self, i: u32, bound: vk::Pipeline) {
        let p = &self.list[i as usize];
        let fast = p.pipeline().is_fast_link(bound);
        let d = &mut self.draws[i as usize];
        if fast && d[0] == 0 {
            p.device.core.engine.wanted(p.pipeline());
        }
        d[usize::from(!fast)] += 1;
    }

    /// The pipeline state of an index [`Held::hold`] gave in this
    /// recording.
    pub fn get(&self, i: u32) -> &PipelineState {
        &self.list[i as usize]
    }

    /// The names of the states held, by index ([`PipelineState::label`]):
    /// what a list's breadcrumbs keep of them at `Close`.
    pub fn labels(&self) -> Vec<Option<Arc<str>>> {
        self.list.iter().map(|p| p.label()).collect()
    }

    /// The recording is over: every state let go, the draws made with
    /// each told to the engine.
    pub fn clear(&mut self) {
        for (p, &[fast, other]) in self.list.iter().zip(&self.draws) {
            if fast + other > 0 {
                p.device.core.engine.drawn(p.pipeline(), fast, other);
            }
        }
        self.list.clear();
        self.draws.clear();
        self.index.clear();
    }
}

// ---------------------------------------------------------------------
// Root arguments.

/// A root parameter's value as last set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// Never set since the root signature was: zeros.
    Unset,
    Constants(Vec<u32>),
    Address(u64),
    /// A table's heap index of its first descriptor.
    Index(u32),
}

/// The bit of root parameter `index` in [`Point`]'s changed set.
fn param_bit(index: u32) -> u64 {
    1 << index.min(63)
}

/// `stage`'s block with `values` (by root parameter) laid out in it, into
/// `out` (`block.size` bytes).
pub fn write_block(stage: &StageLayout, values: &[Value], out: &mut Vec<u8>) {
    out.clear();
    out.resize(stage.block.size as usize, 0);
    for (&param, &offset) in stage.parameters.iter().zip(&stage.block.offsets) {
        let at = offset as usize;
        match values.get(param as usize) {
            Some(Value::Constants(dwords)) => {
                // One range check for the lot, the dwords copied as they
                // lie (little-endian, as Vulkan reads them).
                let to = &mut out[at..at + 4 * dwords.len()];
                for (d, s) in to.chunks_exact_mut(4).zip(dwords) {
                    d.copy_from_slice(&s.to_le_bytes());
                }
            }
            Some(Value::Address(a)) => out[at..at + 8].copy_from_slice(&a.to_le_bytes()),
            Some(Value::Index(i)) => out[at..at + 4].copy_from_slice(&i.to_le_bytes()),
            Some(Value::Unset) | None => {}
        }
    }
}

/// One bind point's root signature and arguments, and what of them the
/// command buffer has.
#[derive(Default)]
pub struct Point {
    pub root: Option<Arc<RootInfo>>,
    pub values: Vec<Value>,
    /// The values changed since the last push.
    dirty: bool,
    /// Which of them, by root parameter index (bit 63 for 63 and on):
    /// a push lays out and pushes only the blocks of the stages that read
    /// one ([`push`]).
    changed: u64,
    /// One higher at every change of the values: the breadcrumbs keep a
    /// snapshot of them only when it moved ([`crate::d3d12::crumbs`]).
    pub(crate) version: u32,
    /// What the command buffer has bound at this point.
    bound_pipeline: vk::Pipeline,
    bound_layout: vk::PipelineLayout,
    /// The kind of pipeline the last push was laid out for.
    pushed_for: Option<Kind>,
    /// The heaps generation the sets were pointed at.
    heaps_for: u64,
}

impl Point {
    /// Something else bound a pipeline at this point and pushed
    /// constants: both are recorded again at the next flush.
    pub(crate) fn forget_bound(&mut self) {
        self.bound_pipeline = vk::Pipeline::null();
        self.bound_layout = vk::PipelineLayout::null();
        self.pushed_for = None;
    }

    /// Something else pushed constants: they are pushed again at the next
    /// flush.
    pub(crate) fn forget_pushed(&mut self) {
        self.pushed_for = None;
    }

    /// `Set*RootSignature`: the same one again keeps the arguments, any
    /// other drops them.
    pub fn set_root(&mut self, root: &Arc<RootInfo>) {
        if self.root.as_ref().is_some_and(|r| Arc::ptr_eq(r, root)) {
            return;
        }
        self.values.clear();
        self.values.resize(root.params.len(), Value::Unset);
        self.root = Some(root.clone());
        self.dirty = true;
        self.changed = u64::MAX;
        self.version = self.version.wrapping_add(1);
    }

    fn param(&self, index: u32) -> Result<Param> {
        let root = self.root.as_ref().context("no root signature set")?;
        root.params
            .get(index as usize)
            .copied()
            .with_context(|| format!("root parameter {index} of {}", root.params.len()))
    }

    fn put(&mut self, index: u32, value: Value) {
        let slot = &mut self.values[index as usize];
        if *slot != value {
            *slot = value;
            self.touched(index);
        }
    }

    /// Parameter `index`'s value changed.
    fn touched(&mut self, index: u32) {
        self.dirty = true;
        self.changed |= param_bit(index);
        self.version = self.version.wrapping_add(1);
    }

    /// `Set*Root32BitConstant(s)`: `src` at dword `first` of parameter
    /// `index`.
    pub fn set_constants(&mut self, index: u32, first: u32, src: &[u32]) -> Result<()> {
        let Param::Constants(dwords) = self.param(index)? else {
            bail!("root parameter {index} is not root constants");
        };
        let end = first as usize + src.len();
        ensure!(
            end <= dwords as usize,
            "constants {first}..{end} of root parameter {index}, which has {dwords}"
        );
        // In place: the parameter's dwords are allocated once per root
        // signature, not per call.
        let slot = &mut self.values[index as usize];
        match slot {
            Value::Constants(now) => {
                let part = &mut now[first as usize..end];
                if part != src {
                    part.copy_from_slice(src);
                    self.touched(index);
                }
            }
            _ => {
                let mut now = vec![0; dwords as usize];
                now[first as usize..end].copy_from_slice(src);
                *slot = Value::Constants(now);
                self.touched(index);
            }
        }
        Ok(())
    }

    /// `Set*RootConstantBufferView` and the shader resource and unordered
    /// access forms.
    pub fn set_address(&mut self, index: u32, address: u64) -> Result<()> {
        ensure!(
            self.param(index)? == Param::Address,
            "root parameter {index} is not a root view"
        );
        self.put(index, Value::Address(address));
        Ok(())
    }

    /// `Set*RootDescriptorTable`: the index in `heap` (the heap of the
    /// table's type, as the list has it set) of `handle`.
    pub fn set_table(
        &mut self,
        index: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
        heaps: &Heaps,
    ) -> Result<()> {
        let Param::Table(which) = self.param(index)? else {
            bail!("root parameter {index} is not a descriptor table");
        };
        let heap = match which {
            TableHeap::Views => heaps.views.as_ref(),
            TableHeap::Samplers => heaps.samplers.as_ref(),
        }
        .map(|(_, b)| b)
        .with_context(|| format!("a {which:?} table set without a heap of its type"))?;
        let i = heap
            .index_of(handle)
            .with_context(|| format!("handle {:#x} is not in the heap set", handle.ptr))?;
        self.put(index, Value::Index(i));
        Ok(())
    }
}

/// The heaps `SetDescriptorHeaps` set.
#[derive(Default)]
pub struct Heaps {
    pub views: Option<(ID3D12DescriptorHeap, HeapBinding)>,
    pub samplers: Option<(ID3D12DescriptorHeap, HeapBinding)>,
    /// Raised at each change; 0 is never a set's.
    generation: u64,
    /// The generation whose buffers the command buffer has bound, and the
    /// buffer index of each heap.
    bound: u64,
    indices: (u32, u32),
}

// ---------------------------------------------------------------------
// Draw state.

/// D3D12's most viewports and scissor rectangles
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`).
pub const VIEWPORTS: usize = D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE as usize;

/// What a list sets for draws, kept as D3D12 gave it.
#[derive(Clone, Debug)]
pub struct Draw {
    pub topology: D3D_PRIMITIVE_TOPOLOGY,
    /// By input slot.
    pub vertex_buffers: [D3D12_VERTEX_BUFFER_VIEW; 32],
    pub index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    /// The first `viewport_count` are set.
    pub viewports: [D3D12_VIEWPORT; VIEWPORTS],
    pub viewport_count: usize,
    /// The first `scissor_count` are set.
    pub scissors: [RECT; VIEWPORTS],
    pub scissor_count: usize,
    pub blend_factor: [f32; 4],
    /// Front and back.
    pub stencil_reference: [u32; 2],
    pub depth_bounds: [f32; 2],
    /// The strip cut drawn with: the pipeline state's, set with it, then
    /// `IASetIndexBufferStripCutValue`'s for a pipeline made with
    /// `DYNAMIC_INDEX_BUFFER_STRIP_CUT` ([`Binder::set_pipeline`]).
    pub strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    /// `RSSetDepthBias`'s depth bias, clamp and slope, for a pipeline made
    /// with `DYNAMIC_DEPTH_BIAS`; `None`: the pipeline state's own.
    pub depth_bias: Option<[f32; 3]>,
}

impl Default for Draw {
    /// D3D12's state of a list just reset (`ClearState`'s documentation):
    /// everything zero, depth bounds 0 to 1.
    fn default() -> Self {
        Self {
            topology: D3D_PRIMITIVE_TOPOLOGY(0),
            vertex_buffers: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            index_buffer: None,
            viewports: [D3D12_VIEWPORT::default(); VIEWPORTS],
            viewport_count: 0,
            scissors: [RECT::default(); VIEWPORTS],
            scissor_count: 0,
            blend_factor: [0.0; 4],
            stencil_reference: [0; 2],
            depth_bounds: [0.0, 1.0],
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            depth_bias: None,
        }
    }
}

impl Draw {
    /// The viewports and scissors as Vulkan takes them: as many of each
    /// (`VUID-vkCmdDraw-viewportCount-03419`), at least one. A viewport of
    /// no area, which draws nothing on D3D12 and is invalid on Vulkan,
    /// becomes a pixel with an empty scissor; a viewport without a
    /// scissor rectangle gets an empty one (D3D12's scissor test is
    /// always on).
    pub fn viewports_and_scissors(&self) -> (Vec<vk::Viewport>, Vec<vk::Rect2D>) {
        let mut viewports = Vec::new();
        let mut scissors = Vec::new();
        self.viewports_and_scissors_into(&mut viewports, &mut scissors);
        (viewports, scissors)
    }

    /// [`Draw::viewports_and_scissors`] into vectors kept by the caller.
    pub fn viewports_and_scissors_into(
        &self,
        viewports: &mut Vec<vk::Viewport>,
        scissors: &mut Vec<vk::Rect2D>,
    ) {
        let set_viewports = &self.viewports[..self.viewport_count];
        let set_scissors = &self.scissors[..self.scissor_count];
        let n = set_viewports.len().max(1);
        let empty = vk::Rect2D::default();
        viewports.clear();
        scissors.clear();
        for i in 0..n {
            let v = set_viewports
                .get(i)
                .and_then(crate::convert::state::viewport);
            let s = set_scissors
                .get(i)
                .map_or(empty, crate::convert::state::scissor);
            match v {
                Some(v) => {
                    viewports.push(v);
                    scissors.push(s);
                }
                None => {
                    viewports.push(vk::Viewport {
                        width: 1.0,
                        height: 1.0,
                        max_depth: 1.0,
                        ..Default::default()
                    });
                    scissors.push(empty);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// The list's binding state.

/// A list's binding state (in the [`List`]'s recording state).
#[derive(Default)]
pub struct Binder {
    /// The pipeline state set, by its index in the recording's [`Held`].
    pub pipeline: Option<u32>,
    pub compute: Point,
    pub graphics: Point,
    pub heaps: Heaps,
    pub draw: Draw,
    /// The draw state changed since the last draw.
    pub(crate) draw_dirty: bool,
    /// The shapes of draw ([`crate::d3d12::draw::Shape::bit`]) the command
    /// buffer is ready for but for root arguments, heaps and the rendering
    /// scope: the pipeline, its dynamic states, vertex and index buffers
    /// and the scope's attachments are what a draw of that shape readied
    /// them to, so the next one only flushes the root arguments, begins a
    /// scope where none is open, and draws (`Binder::draw_again`), where
    /// the pipeline state set is the one readied (`Bound::pso`). Cleared
    /// by exactly what changes something a draw readies, where it changes
    /// it:
    /// * the strip cut or depth bias the list set given up for the
    ///   pipeline state's own ([`Binder::set_pipeline`]);
    /// * a draw state's value changed ([`List::draw_state`]: topology,
    ///   vertex and index buffers, viewports, scissors, blend factor,
    ///   stencil references, depth bounds and bias, strip cut);
    /// * render targets with other views (`OMSetRenderTargets`,
    ///   [`crate::d3d12::texwork`]);
    /// * foreign commands ([`Binder::interrupt`]), `ClearState` and `Reset`
    ///   (a new binder);
    /// * a draw readying the command buffer (`Binder::ready_draw`), until
    ///   it succeeds.
    ///
    /// Root signatures, root arguments, heaps, other pipeline states (a
    /// dispatch's compute one), dispatches, the host's own compute passes
    /// ([`Binder::disturbed`]) and whatever ends the scope (barriers,
    /// copies, clears, queries) leave it: the draw flushes the root
    /// arguments and heaps through [`Binder::flush`], which records only
    /// what changed, and begins a scope again on the same attachments.
    pub(crate) ready: u8,
    /// What the command buffer has bound for draws ([`crate::d3d12::draw`]).
    pub(crate) gfx: crate::d3d12::draw::Bound,
    /// Scratch for a block.
    block: Vec<u8>,
}

impl Binder {
    /// What the breadcrumbs keep of a command at `kind`'s bind point
    /// ([`crate::d3d12::crumbs::Recorder::mark`]): the point's index
    /// (compute 0, graphics 1), the version of its values, the values,
    /// and where the view heap set starts.
    pub(crate) fn crumb_args(&self, graphics: bool) -> (usize, u32, &[Value], u64) {
        let point = if graphics {
            &self.graphics
        } else {
            &self.compute
        };
        let heap = self.heaps.views.as_ref().map_or(0, |(_, b)| b.gpu_start);
        (usize::from(graphics), point.version, &point.values, heap)
    }

    /// The state of a list reset with `initial` (or `ClearState`).
    pub fn new(held: &Held, initial: Option<u32>) -> Self {
        let mut b = Self::default();
        b.set_pipeline(held, initial);
        b
    }

    /// `SetPipelineState`: the pipeline state, and the strip cut and depth
    /// bias drawn with its own again. A pipeline state set "must" bring
    /// its depth bias and strip cut back, whatever `RSSetDepthBias` and
    /// `IASetIndexBufferStripCutValue` set before (DirectX-Specs,
    /// *VulkanOn12*, dynamic pipeline state, DDI 0099).
    ///
    /// Another pipeline state leaves [`Binder::ready`] (a draw checks the
    /// one set is the one it stands for: a dispatch's compute pipeline
    /// state set between two draws, and the graphics one set back, change
    /// nothing a draw readied); a strip cut or depth bias of the list's
    /// own given up for the pipeline's clears it.
    pub fn set_pipeline(&mut self, held: &Held, i: Option<u32>) {
        self.pipeline = i;
        let mut changed = put(&mut self.draw.depth_bias, None);
        if let Some(i) = i {
            changed |= put(&mut self.draw.strip_cut, held.get(i).strip_cut);
        }
        if changed {
            self.draw_dirty = true;
            self.ready = 0;
        }
    }

    /// The command buffer is about to be, or was, recorded into by
    /// someone else (a vendor library, [`crate::vendor::interop`]): what
    /// the binder has open in it is ended, and everything it bound
    /// (pipelines, descriptor buffers and sets, push constants) is taken
    /// as gone, so the next dispatch or draw binds it all again. **The
    /// draw path keeps this true of what it adds**: its rendering scope is
    /// ended before (the caller records through [`List::record_open`],
    /// which ends it, [`crate::d3d12::draw`]), and the graphics pipeline,
    /// every dynamic state, the vertex and the index buffers it set are
    /// taken as gone here, so the next draw sets them all. The one hook
    /// for foreign commands.
    pub fn interrupt(&mut self, _device: &ash::Device, _command: vk::CommandBuffer) {
        for point in [&mut self.compute, &mut self.graphics] {
            point.bound_pipeline = vk::Pipeline::null();
            point.bound_layout = vk::PipelineLayout::null();
            point.pushed_for = None;
            point.heaps_for = 0;
        }
        // A generation no heaps have: their buffers are bound again.
        self.heaps.bound = u64::MAX;
        self.gfx = Default::default();
        self.ready = 0;
    }

    pub fn point(&mut self, kind: Kind) -> &mut Point {
        match kind {
            Kind::Compute => &mut self.compute,
            Kind::Vertex | Kind::Mesh => &mut self.graphics,
        }
    }

    /// `SetDescriptorHeaps`: the heaps given replace those set. The same
    /// heaps again (by interface pointer) change nothing and cost no
    /// reference.
    pub fn set_heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]) -> Result<()> {
        let raw =
            |h: &Option<(ID3D12DescriptorHeap, HeapBinding)>| h.as_ref().map(|(h, _)| h.as_raw());
        let set = [raw(&self.heaps.views), raw(&self.heaps.samplers)];
        let mut given = 0;
        let mut all_set = true;
        for h in heaps.iter().flatten() {
            given += 1;
            all_set &= set.contains(&Some(h.as_raw()));
        }
        if all_set && given == set.iter().flatten().count() {
            return Ok(());
        }
        let mut views = None;
        let mut samplers = None;
        for h in heaps.iter().flatten() {
            let b = shader_visible(h).context("a heap that is not shader-visible, or not ours")?;
            let slot = if b.samplers {
                &mut samplers
            } else {
                &mut views
            };
            ensure!(slot.is_none(), "two heaps of one type");
            *slot = Some((h.clone(), b));
        }
        let same = |a: &Option<(ID3D12DescriptorHeap, HeapBinding)>,
                    b: &Option<(ID3D12DescriptorHeap, HeapBinding)>| {
            match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => a.1 == b.1,
                _ => false,
            }
        };
        if same(&views, &self.heaps.views) && same(&samplers, &self.heaps.samplers) {
            // Other objects over the same descriptors: kept, as bound.
            self.heaps.views = views;
            self.heaps.samplers = samplers;
            return Ok(());
        }
        self.heaps.views = views;
        self.heaps.samplers = samplers;
        self.heaps.generation += 1;
        Ok(())
    }

    /// Makes the command buffer's state at `kind`'s bind point what the
    /// list set: the pipeline (for compute; a draw binds a graphics one
    /// itself, [`crate::d3d12::draw`]), the heaps, the immediate samplers,
    /// the root arguments. Only what changed is recorded.
    pub fn flush(
        &mut self,
        held: &Held,
        core: &Core,
        cmd: vk::CommandBuffer,
        pool: &Pool,
        graphics: bool,
    ) -> Result<()> {
        let pso = held.get(self.pipeline.context("no pipeline state set")?);
        let kind = pso.kind;
        ensure!(
            graphics == (kind != Kind::Compute),
            "a {} with a {kind:?} pipeline state",
            if graphics { "draw" } else { "dispatch" }
        );
        let pipeline = pso.pipeline();
        let layout = pipeline.layout();
        let Binder {
            compute,
            graphics: graphics_point,
            heaps,
            block,
            ..
        } = self;
        let (point, other) = match kind {
            Kind::Compute => (compute, graphics_point),
            Kind::Vertex | Kind::Mesh => (graphics_point, compute),
        };
        // Nothing changed since the last flush at this bind point (a draw
        // after a draw): nothing to check again, nothing to record.
        if heaps.bound == heaps.generation
            && point
                .root
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, &pso.root))
            && point.bound_layout == layout.raw
            && point.heaps_for == heaps.generation
            && !point.dirty
            && point.pushed_for == Some(kind)
            && (graphics || point.bound_pipeline == pipeline.handle())
        {
            return Ok(());
        }
        let device = core.vk.raw();
        // The heaps' buffers, for both bind points.
        if heaps.bound != heaps.generation {
            heaps.bind_buffers(core, cmd)?;
        }
        let heaps_generation = heaps.generation;
        let root = point
            .root
            .as_deref()
            .context("no root signature set at the pipeline's bind point")?;
        if !std::ptr::eq(root, &*pso.root) && root.hash != pso.root.hash {
            ensure!(
                root.layout(kind)? == pso.root.layout(kind)?,
                "the root signature set lays out its arguments otherwise than the pipeline's"
            );
        }
        let handle = pipeline.handle();
        if !graphics && point.bound_pipeline != handle {
            // SAFETY: recording; a compute pipeline of this device.
            unsafe { device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, handle) };
            point.bound_pipeline = handle;
        }
        let new_layout = point.bound_layout != layout.raw;
        if new_layout || point.heaps_for != heaps_generation {
            point.heaps_for = heaps_generation;
            point.bound_layout = layout.raw;
            heaps.point_sets(core, cmd, layout)?;
        }
        if new_layout || point.dirty || point.pushed_for != Some(kind) {
            // The blocks of every stage where the layout or the kind
            // pushed for changed (or another pushed through its layout
            // since); else of the stages that read a value changed: the
            // others' bytes, pushed through this layout, are still the
            // command buffer's.
            let changed = if new_layout || point.pushed_for != Some(kind) {
                u64::MAX
            } else {
                point.changed
            };
            point.dirty = false;
            point.changed = 0;
            point.pushed_for = Some(kind);
            push(
                block,
                core,
                cmd,
                pool,
                root,
                kind,
                layout,
                &point.values,
                changed,
            )?;
            // The push constants are the command buffer's, not a bind
            // point's: the graphics blocks lie in the bytes the compute
            // block does, and a push through one layout leaves what was
            // pushed through the other undefined
            // (VUID-vkCmdDispatch-maintenance4-08602). D3D12 keeps the two
            // sets of root arguments apart, so the other point's are
            // pushed again at its next flush (a draw flushes on its quick
            // path too).
            other.forget_pushed();
        }
        Ok(())
    }
}

impl Heaps {
    /// Binds the heaps' descriptor buffers (buffer mode).
    fn bind_buffers(&mut self, core: &Core, cmd: vk::CommandBuffer) -> Result<()> {
        self.bound = self.generation;
        let Some(dbuf) = core.engine.descriptor_buffer() else {
            return Ok(());
        };
        let mut infos = Vec::new();
        for (heap, index) in [
            (&self.views, &mut self.indices.0),
            (&self.samplers, &mut self.indices.1),
        ] {
            if let Some((
                _,
                HeapBinding {
                    place: HeapPlace::Buffer { address, usage, .. },
                    ..
                },
            )) = heap
            {
                *index = infos.len() as u32;
                infos.push(
                    vk::DescriptorBufferBindingInfoEXT::default()
                        .address(*address)
                        .usage(*usage),
                );
            }
        }
        if !infos.is_empty() {
            // SAFETY: recording; the buffers are the heaps' (alive while
            // the list may run: the title's promise to D3D12), made with
            // the usage given.
            unsafe { dbuf.cmd_bind_descriptor_buffers(cmd, &infos) };
        }
        Ok(())
    }

    /// Points `layout`'s heap sets at the heaps set, then binds its
    /// immediate samplers (after: binding the heap sets may disturb a set
    /// past them).
    fn point_sets(
        &self,
        core: &Core,
        cmd: vk::CommandBuffer,
        layout: &PipelineLayout,
    ) -> Result<()> {
        let engine = &core.engine;
        let device = core.vk.raw();
        let views = self.views.as_ref().map(|(_, b)| &b.place);
        let samplers = self.samplers.as_ref().map(|(_, b)| &b.place);
        let (vi, si) = self.indices;
        let accel_own = matches!(engine.heaps().acceleration, AccelerationHeap::Own { .. });
        let view_sets = larp_bind::SAMPLER_SET as usize;
        match engine.descriptor_mode() {
            DescriptorMode::Buffer => {
                let dbuf = engine
                    .descriptor_buffer()
                    .context("buffer mode without its functions")?;
                let view_offsets = |offset: u64, acceleration: Option<u64>| {
                    let mut o = [offset; 7];
                    if accel_own && let Some(a) = acceleration {
                        o[larp_bind::HeapKind::AccelerationStructure.set() as usize] = a;
                    }
                    o
                };
                match (views, samplers) {
                    (
                        Some(HeapPlace::Buffer {
                            offset: v,
                            acceleration,
                            ..
                        }),
                        Some(HeapPlace::Buffer { offset: s, .. }),
                    ) => {
                        // SAFETY: recording, with the heaps' buffers bound
                        // at those indices; offsets the heaps' own.
                        unsafe {
                            engine.set_heap_offsets(
                                cmd,
                                layout,
                                (vi, *v),
                                (si, *s),
                                acceleration.map(|a| (vi, a)),
                            )
                        }?;
                    }
                    (
                        Some(HeapPlace::Buffer {
                            offset,
                            acceleration,
                            ..
                        }),
                        None,
                    ) => {
                        let offsets = view_offsets(*offset, *acceleration);
                        // SAFETY: as above, the view sets only.
                        unsafe {
                            dbuf.cmd_set_descriptor_buffer_offsets(
                                cmd,
                                layout.bind_point,
                                layout.raw,
                                0,
                                &[vi; 7],
                                &offsets[..view_sets],
                            )
                        };
                    }
                    (None, Some(HeapPlace::Buffer { offset, .. })) => {
                        // SAFETY: as above, the sampler set only.
                        unsafe {
                            dbuf.cmd_set_descriptor_buffer_offsets(
                                cmd,
                                layout.bind_point,
                                layout.raw,
                                larp_bind::SAMPLER_SET,
                                &[si],
                                &[*offset],
                            )
                        };
                    }
                    (None, None) => {}
                    _ => bail!("a heap of descriptor sets on a device of descriptor buffers"),
                }
            }
            DescriptorMode::Classic => {
                if let Some(views) = views {
                    let HeapPlace::Sets(sets) = views else {
                        bail!("a heap of descriptor buffers on a device of descriptor sets");
                    };
                    ensure!(
                        sets.len() == view_sets,
                        "a view heap of {} sets",
                        sets.len()
                    );
                    // SAFETY: recording; the heap's sets, of the heap
                    // layouts every pipeline layout starts with.
                    unsafe {
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            layout.bind_point,
                            layout.raw,
                            0,
                            sets,
                            &[],
                        )
                    };
                }
                if let Some(samplers) = samplers {
                    let HeapPlace::Sets(sets) = samplers else {
                        bail!("a heap of descriptor buffers on a device of descriptor sets");
                    };
                    // SAFETY: as above.
                    unsafe {
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            layout.bind_point,
                            layout.raw,
                            larp_bind::SAMPLER_SET,
                            sets,
                            &[],
                        )
                    };
                }
            }
        }
        // SAFETY: recording on the layout's device, with the engine's
        // descriptor buffer functions.
        unsafe { layout.bind_static_samplers(cmd, engine.descriptor_buffer()) };
        Ok(())
    }
}

/// Lays out (in `block_scratch`) and pushes the blocks of `kind`'s
/// stages that read a root parameter in `changed` ([`param_bit`]).
#[allow(clippy::too_many_arguments)]
fn push(
    block_scratch: &mut Vec<u8>,
    core: &Core,
    cmd: vk::CommandBuffer,
    pool: &Pool,
    root: &RootInfo,
    kind: Kind,
    layout: &PipelineLayout,
    values: &[Value],
    changed: u64,
) -> Result<()> {
    let device = core.vk.raw();
    for (i, &stage) in kind.stages().iter().enumerate() {
        let s = root.stage(kind, stage)?;
        let block = &s.block;
        if block.push_bytes == 0
            || (changed != u64::MAX && s.parameters.iter().all(|&p| changed & param_bit(p) == 0))
        {
            continue;
        }
        let range = layout
            .push_ranges
            .get(i)
            .with_context(|| format!("no push constant range for the {stage:?} stage"))?;
        write_block(s, values, block_scratch);
        let address;
        let bytes: &[u8] = if block.indirect {
            let mut transient = pool.transient.lock().unwrap_or_else(|e| e.into_inner());
            let (ptr, at) = transient
                .take(core, u64::from(block.size))
                .map_err(windows_core::Error::from)
                .context("memory for a block of root arguments")?;
            // SAFETY: `block.size` bytes taken just now, mapped.
            unsafe {
                std::ptr::copy_nonoverlapping(block_scratch.as_ptr(), ptr, block_scratch.len())
            };
            address = at.to_le_bytes();
            &address
        } else {
            block_scratch
        };
        debug_assert_eq!(bytes.len() as u32, block.push_bytes);
        // SAFETY: recording; the bytes lie in the range's share
        // (`larp_bind::Stage::push`) and the flags are the range's
        // own (VUID-vkCmdPushConstants-offset-01795/01796).
        unsafe {
            device.cmd_push_constants(cmd, layout.raw, range.stage_flags, block.push_offset, bytes)
        };
    }
    Ok(())
}

// ---------------------------------------------------------------------
// The list's methods.

impl List {
    /// Runs `f` on the open list's state for a call that changes the
    /// binding state and records nothing (an open rendering scope stays);
    /// an error of it noted for `Close` (D3D12's debug layer reports such
    /// calls; the call is dropped). `f` clears [`Binder::ready`] where it
    /// changes what a draw readies (that field's list).
    fn bind(&self, what: &str, f: impl FnOnce(&mut Open<'_>) -> Result<()>) {
        self.with_open(|o| {
            if let Err(e) = f(o) {
                tracing::warn!(error = %format!("{e:#}"), "{what}: dropped");
                o.fail(E_INVALIDARG);
            }
        });
    }

    pub(super) fn set_pipeline_state(&self, pso: Ref<ID3D12PipelineState>) {
        self.bind("SetPipelineState", |o| {
            let pso = pso.as_ref().context("a null pipeline state")?;
            let i = o
                .held
                .hold(pso)
                .context("a pipeline state of another device")?;
            let b = &mut *o.binder;
            if b.pipeline != Some(i)
                || b.draw.depth_bias.is_some()
                || b.draw.strip_cut != o.held.get(i).strip_cut
            {
                b.set_pipeline(o.held, Some(i));
            }
            Ok(())
        });
    }

    pub(super) fn set_root_signature(&self, graphics: bool, rs: Ref<ID3D12RootSignature>) {
        self.bind("Set*RootSignature", |o| {
            let rs = rs.as_ref().context("a null root signature")?;
            let info = &root::of(rs)
                .context("a root signature of another device")?
                .info;
            let b = &mut *o.binder;
            let point = if graphics {
                &mut b.graphics
            } else {
                &mut b.compute
            };
            point.set_root(info);
            Ok(())
        });
    }

    pub(super) fn set_root_constants(
        &self,
        graphics: bool,
        index: u32,
        count: u32,
        src: *const core::ffi::c_void,
        first: u32,
    ) {
        if count == 0 {
            return;
        }
        if src.is_null() {
            return self.fail(E_INVALIDARG);
        }
        // SAFETY: the caller passes `count` dwords.
        let src = unsafe { std::slice::from_raw_parts(src.cast::<u32>(), count as usize) };
        self.bind("Set*Root32BitConstants", |o| {
            let b = &mut *o.binder;
            let point = if graphics {
                &mut b.graphics
            } else {
                &mut b.compute
            };
            point.set_constants(index, first, src)
        });
    }

    pub(super) fn set_root_view(&self, graphics: bool, index: u32, address: u64) {
        self.bind("Set*Root*View", |o| {
            let b = &mut *o.binder;
            let point = if graphics {
                &mut b.graphics
            } else {
                &mut b.compute
            };
            point.set_address(index, address)
        });
    }

    pub(super) fn set_root_table(
        &self,
        graphics: bool,
        index: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.bind("Set*RootDescriptorTable", |o| {
            let Binder {
                compute,
                graphics: g,
                heaps,
                ..
            } = &mut *o.binder;
            let point = if graphics { g } else { compute };
            point.set_table(index, handle, heaps)
        });
    }

    pub(super) fn set_descriptor_heaps(
        &self,
        count: u32,
        heaps: *const Option<ID3D12DescriptorHeap>,
    ) {
        let heaps = if count == 0 || heaps.is_null() {
            &[][..]
        } else {
            // SAFETY: the caller passes `count` heaps.
            unsafe { std::slice::from_raw_parts(heaps, count as usize) }
        };
        self.bind("SetDescriptorHeaps", |o| o.binder.set_heaps(heaps));
    }

    /// Runs `f` on the binding state of the open list outside any
    /// rendering scope (a dispatch's), as [`List::bind`].
    pub(crate) fn bind_outside(
        &self,
        what: &str,
        f: impl FnOnce(&mut Binder, &Held, &Core, vk::CommandBuffer, &Pool) -> Result<()>,
    ) {
        let core = &self.device.core;
        self.record_open(End::Dispatch, |o| {
            // `LARP_VK_ISOLATE`: the dispatch alone between two full
            // barriers.
            let isolated = o.isolated();
            if isolated {
                crate::d3d12::list::full_barrier(o.device, o.command, false);
            }
            if let Err(e) = f(o.binder, o.held, core, o.command, o.pool) {
                tracing::warn!(error = %format!("{e:#}"), "{what}: dropped");
                o.fail(E_INVALIDARG);
            }
            if isolated {
                crate::d3d12::list::full_barrier(o.device, o.command, false);
            }
        });
    }

    pub(super) fn dispatch(&self, x: u32, y: u32, z: u32) {
        self.bind_outside("Dispatch", |b, held, core, cmd, pool| {
            b.flush(held, core, cmd, pool, false)?;
            if x == 0 || y == 0 || z == 0 {
                return Ok(());
            }
            // SAFETY: recording outside a rendering scope, with a compute
            // pipeline and all it reads bound.
            unsafe { core.vk.raw().cmd_dispatch(cmd, x, y, z) };
            Ok(())
        });
    }

    /// `ClearState`: the list's state as just reset, render targets
    /// included (an open scope ends with them). What the command buffer
    /// has bound is bound again at the next dispatch or draw.
    pub(super) fn clear_state(&self, pso: Ref<ID3D12PipelineState>) {
        self.bind("ClearState", |o| {
            o.end_scope(End::State);
            o.textures.targets = Default::default();
            let initial = match pso.as_ref() {
                None => None,
                Some(p) => Some(
                    o.held
                        .hold(p)
                        .context("a pipeline state of another device")?,
                ),
            };
            *o.binder = Binder::new(o.held, initial);
            Ok(())
        });
    }

    /// Changes the draw state with `f`, which says whether a value changed
    /// (the same value set again leaves the draws after it on their quick
    /// path, [`Binder::ready`]).
    pub(super) fn draw_state(&self, f: impl FnOnce(&mut Draw) -> Result<bool>) {
        self.bind("draw state", |o| {
            if f(&mut o.binder.draw)? {
                o.binder.draw_dirty = true;
                o.binder.ready = 0;
            }
            Ok(())
        });
    }

    pub(super) fn set_topology(&self, t: D3D_PRIMITIVE_TOPOLOGY) {
        self.draw_state(|d| Ok(put(&mut d.topology, t)));
    }

    pub(super) fn set_vertex_buffers(
        &self,
        start: u32,
        count: u32,
        views: *const D3D12_VERTEX_BUFFER_VIEW,
    ) {
        self.draw_state(|d| {
            let end = start as usize + count as usize;
            ensure!(
                end <= d.vertex_buffers.len(),
                "vertex buffer slots {start}..{end}"
            );
            let mut changed = false;
            for i in 0..count as usize {
                let view = if views.is_null() {
                    D3D12_VERTEX_BUFFER_VIEW::default()
                } else {
                    // SAFETY: the caller passes `count` views.
                    unsafe { *views.add(i) }
                };
                changed |= put(&mut d.vertex_buffers[start as usize + i], view);
            }
            Ok(changed)
        });
    }

    pub(super) fn set_index_buffer(&self, view: *const D3D12_INDEX_BUFFER_VIEW) {
        // SAFETY: the caller passes a view or null.
        let view = unsafe { view.as_ref() }.copied();
        self.draw_state(|d| Ok(put(&mut d.index_buffer, view)));
    }

    pub(super) fn set_viewports(&self, count: u32, v: *const D3D12_VIEWPORT) {
        self.draw_state(|d| {
            ensure!(!v.is_null() || count == 0, "no viewports");
            let n = count as usize;
            ensure!(
                n <= VIEWPORTS,
                "{n} viewports, D3D12 sets at most {VIEWPORTS}"
            );
            let given = if n > 0 {
                // SAFETY: the caller passes `count` viewports.
                unsafe { std::slice::from_raw_parts(v, n) }
            } else {
                &[]
            };
            let changed = n != d.viewport_count || d.viewports[..n] != *given;
            d.viewports[..n].copy_from_slice(given);
            d.viewport_count = n;
            Ok(changed)
        });
    }

    pub(super) fn set_scissors(&self, count: u32, r: *const RECT) {
        self.draw_state(|d| {
            ensure!(!r.is_null() || count == 0, "no rectangles");
            let n = count as usize;
            ensure!(
                n <= VIEWPORTS,
                "{n} scissor rectangles, D3D12 sets at most {VIEWPORTS}"
            );
            let given = if n > 0 {
                // SAFETY: the caller passes `count` rectangles.
                unsafe { std::slice::from_raw_parts(r, n) }
            } else {
                &[]
            };
            let changed = n != d.scissor_count || d.scissors[..n] != *given;
            d.scissors[..n].copy_from_slice(given);
            d.scissor_count = n;
            Ok(changed)
        });
    }

    pub(super) fn set_blend_factor(&self, f: *const f32) {
        // D3D12 reads a null factor as all ones.
        let factor = if f.is_null() {
            [1.0; 4]
        } else {
            // SAFETY: the caller passes four floats.
            unsafe { *f.cast::<[f32; 4]>() }
        };
        self.draw_state(|d| Ok(put(&mut d.blend_factor, factor)));
    }
}

/// Sets `slot` to `value`; whether that changed it. Floats compare as the
/// draw path compares them with what the command buffer has
/// ([`crate::d3d12::draw`]): by value, so a NaN is always a change.
pub(super) fn put<T: PartialEq>(slot: &mut T, value: T) -> bool {
    let changed = *slot != value;
    *slot = value;
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::root::tests::{host_compute, mvfg};
    use crate::convert::root::{
        Descriptor, Kind as P, Parameter, Range, RangeKind, RootSignature as Desc, Version,
        Visibility,
    };
    use larp_bind::Stage;

    fn rs(parameters: Vec<Parameter>) -> Arc<RootInfo> {
        Arc::new(RootInfo::new(
            Desc {
                version: Version::V1_1,
                flags: 0,
                parameters,
                static_samplers: Vec::new(),
            },
            [0; 32],
        ))
    }

    fn param(visibility: Visibility, kind: P) -> Parameter {
        Parameter { visibility, kind }
    }

    fn view() -> P {
        P::Srv(Descriptor {
            register: 0,
            space: 1,
            flags: 0,
        })
    }

    fn table(n: u32) -> P {
        P::Table(vec![Range {
            kind: RangeKind::Uav,
            count: n,
            base_register: 0,
            space: 0,
            flags: 0,
            offset: 0,
        }])
    }

    fn constants(dwords: u32) -> P {
        P::Constants {
            register: 0,
            space: 0,
            dwords,
        }
    }

    fn heaps(start: u64, count: u32) -> Heaps {
        Heaps {
            views: None,
            samplers: None,
            ..Default::default()
        }
        .with_views(start, count)
    }

    impl Heaps {
        fn with_views(mut self, start: u64, count: u32) -> Self {
            // A COM pointer is not needed by the setters: a stand-in that
            // is never called.
            self.views = Some((
                fake_heap(),
                HeapBinding {
                    samplers: false,
                    gpu_start: start,
                    increment: 32,
                    count,
                    place: HeapPlace::Sets(Vec::new()),
                },
            ));
            self
        }
    }

    /// An `ID3D12DescriptorHeap` that is a pointer to nothing callable,
    /// never released (the tests leak it).
    fn fake_heap() -> ID3D12DescriptorHeap {
        static NOTHING: [usize; 1] = [0];
        let raw = std::ptr::from_ref(&NOTHING)
            .cast_mut()
            .cast::<core::ffi::c_void>();
        // SAFETY: never called nor released: the value is forgotten by
        // every test that makes one (`ManuallyDrop` in `drop_heaps`).
        unsafe { ID3D12DescriptorHeap::from_raw(raw) }
    }

    fn drop_heaps(h: Heaps) {
        if let Some((heap, _)) = h.views {
            std::mem::forget(heap);
        }
        if let Some((heap, _)) = h.samplers {
            std::mem::forget(heap);
        }
    }

    #[test]
    fn each_argument_is_written_at_its_offset_in_each_stage_s_block() {
        let root = rs(vec![
            param(Visibility::All, constants(3)),
            param(Visibility::Pixel, view()),
            param(Visibility::Vertex, table(16)),
            param(Visibility::All, view()),
        ]);
        let values = [
            Value::Constants(vec![1, 2, 3]),
            Value::Address(0x1122_3344_5566_7788),
            Value::Index(9),
            Value::Address(0xaabb_ccdd_0000_0001),
        ];
        let mut out = Vec::new();
        // The vertex stage sees 0, 2, 3: 12 bytes, the table at 12, the
        // address at 16.
        write_block(
            root.stage(Kind::Vertex, Stage::Vertex).unwrap(),
            &values,
            &mut out,
        );
        assert_eq!(out.len(), 24);
        assert_eq!(&out[..12], &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        assert_eq!(&out[12..16], &9u32.to_le_bytes());
        assert_eq!(&out[16..24], &0xaabb_ccdd_0000_0001u64.to_le_bytes());
        // The pixel stage sees 0, 1, 3: the constants, then two addresses
        // at 16 and 24.
        write_block(
            root.stage(Kind::Vertex, Stage::Pixel).unwrap(),
            &values,
            &mut out,
        );
        assert_eq!(out.len(), 32);
        assert_eq!(&out[12..16], &[0; 4]);
        assert_eq!(&out[16..24], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&out[24..32], &0xaabb_ccdd_0000_0001u64.to_le_bytes());
        // Unset values are zeros.
        write_block(
            root.stage(Kind::Compute, Stage::Compute).unwrap(),
            &[Value::Unset, Value::Unset, Value::Unset, Value::Unset],
            &mut out,
        );
        assert!(out.iter().all(|&b| b == 0));
    }

    #[test]
    fn a_large_block_is_laid_out_the_same_for_memory() {
        let root = Arc::new(RootInfo::new(host_compute(), [0; 32]));
        let cs = root.stage(Kind::Compute, Stage::Compute).unwrap();
        assert!(cs.block.indirect);
        let mut values = vec![Value::Unset; root.params.len()];
        values[0] = Value::Constants((0..64).collect());
        values[1] = Value::Address(0x1000);
        let mut out = Vec::new();
        write_block(cs, &values, &mut out);
        assert_eq!(out.len() as u32, cs.block.size);
        assert_eq!(&out[252..256], &63u32.to_le_bytes());
        assert_eq!(&out[256..264], &0x1000u64.to_le_bytes());
    }

    #[test]
    fn arguments_stay_with_the_same_root_signature_and_go_with_another() {
        let a = rs(vec![
            param(Visibility::All, constants(2)),
            param(Visibility::All, view()),
        ]);
        let b = rs(vec![
            param(Visibility::All, constants(2)),
            param(Visibility::All, view()),
        ]);
        let mut p = Point::default();
        p.set_root(&a);
        p.set_constants(0, 0, &[5, 6]).unwrap();
        p.set_address(1, 0x40).unwrap();
        p.dirty = false;
        // The same root signature again: nothing changes.
        p.set_root(&a);
        assert!(!p.dirty);
        assert_eq!(p.values[0], Value::Constants(vec![5, 6]));
        // Another, even laid out the same: every argument goes.
        p.set_root(&b);
        assert!(p.dirty);
        assert_eq!(p.values, [Value::Unset, Value::Unset]);
        p.set_root(&a);
        assert_eq!(p.values, [Value::Unset, Value::Unset]);
    }

    #[test]
    fn a_value_set_again_is_no_change_and_constants_are_set_in_part() {
        let mut p = Point::default();
        p.set_root(&rs(vec![param(Visibility::All, constants(4))]));
        p.set_constants(0, 1, &[7, 8]).unwrap();
        assert_eq!(p.values[0], Value::Constants(vec![0, 7, 8, 0]));
        p.dirty = false;
        p.set_constants(0, 2, &[8]).unwrap();
        assert!(!p.dirty);
        p.set_constants(0, 3, &[1]).unwrap();
        assert!(p.dirty);
        assert!(p.set_constants(0, 3, &[1, 2]).is_err());
        assert!(p.set_address(0, 1).is_err());
        assert!(p.set_constants(1, 0, &[1]).is_err());
    }

    #[test]
    fn a_table_s_argument_is_the_heap_index_of_its_first_descriptor() {
        let root = Arc::new(RootInfo::new(mvfg(), [0; 32]));
        let mut p = Point::default();
        p.set_root(&root);
        let h = heaps(0x10_0000, 64);
        p.set_table(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: 0x10_0000 + 5 * 32,
            },
            &h,
        )
        .unwrap();
        assert_eq!(p.values[1], Value::Index(5));
        // Outside the heap, or between two slots.
        assert!(
            p.set_table(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: 0x10_0000 + 64 * 32
                },
                &h
            )
            .is_err()
        );
        assert!(
            p.set_table(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x10_0000 + 3 }, &h)
                .is_err()
        );
        // Not a table.
        assert!(
            p.set_table(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x10_0000 }, &h)
                .is_err()
        );
        drop_heaps(h);
        // No heap of the table's type set.
        assert!(
            p.set_table(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x10_0000 },
                &Heaps::default()
            )
            .is_err()
        );
    }

    #[test]
    fn a_viewport_of_no_area_draws_nothing_and_every_viewport_has_a_scissor() {
        let mut d = Draw {
            viewport_count: 2,
            scissor_count: 1,
            ..Default::default()
        };
        d.viewports[0] = D3D12_VIEWPORT {
            Width: 64.0,
            Height: 32.0,
            MaxDepth: 1.0,
            ..Default::default()
        };
        d.scissors[0] = RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        let (v, s) = d.viewports_and_scissors();
        assert_eq!((v.len(), s.len()), (2, 2));
        assert_eq!((v[0].y, v[0].height), (32.0, -32.0));
        assert_eq!(s[0].extent.width, 16);
        assert_eq!(s[1].extent.width, 0);
        let (v, s) = Draw::default().viewports_and_scissors();
        assert_eq!((v.len(), s[0].extent.width), (1, 0));
    }
}
