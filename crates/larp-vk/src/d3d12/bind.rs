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
//! ([`Draw`]) for the draw, which begins rendering, binds with
//! [`crate::pipeline::Engine::bind`] and sets the dynamic states from
//! them.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, Interface, Ref, implement};

use crate::convert::layout::StageLayout;
use crate::d3d12::core::Core;
use crate::d3d12::device::{DESCRIPTOR_SIZE, Device};
use crate::d3d12::list::{List, Pool};
use crate::d3d12::memory::{Kind as MemoryKind, Memory};
use crate::d3d12::object::{Base, device_child};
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
    if let Ok(h) = heap.cast_object_ref::<StandInHeap>() {
        return Some(h.binding());
    }
    None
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

/// `stage`'s block with `values` (by root parameter) laid out in it, into
/// `out` (`block.size` bytes).
pub fn write_block(stage: &StageLayout, values: &[Value], out: &mut Vec<u8>) {
    out.clear();
    out.resize(stage.block.size as usize, 0);
    for (&param, &offset) in stage.parameters.iter().zip(&stage.block.offsets) {
        let at = offset as usize;
        match values.get(param as usize) {
            Some(Value::Constants(dwords)) => {
                for (i, d) in dwords.iter().enumerate() {
                    out[at + 4 * i..at + 4 * i + 4].copy_from_slice(&d.to_le_bytes());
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
    /// What the command buffer has bound at this point.
    bound_pipeline: vk::Pipeline,
    bound_layout: vk::PipelineLayout,
    /// The kind of pipeline the last push was laid out for.
    pushed_for: Option<Kind>,
    /// The heaps generation the sets were pointed at.
    heaps_for: u64,
}

impl Point {
    /// `Set*RootSignature`: the same one again keeps the arguments, any
    /// other drops them.
    pub fn set_root(&mut self, root: Arc<RootInfo>) {
        if self.root.as_ref().is_some_and(|r| Arc::ptr_eq(r, &root)) {
            return;
        }
        self.values = vec![Value::Unset; root.params.len()];
        self.root = Some(root);
        self.dirty = true;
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
            self.dirty = true;
        }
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
        let mut now = match &self.values[index as usize] {
            Value::Constants(c) => c.clone(),
            _ => vec![0; dwords as usize],
        };
        now[first as usize..end].copy_from_slice(src);
        self.put(index, Value::Constants(now));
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

/// What a list sets for draws, kept as D3D12 gave it.
#[derive(Clone, Debug)]
pub struct Draw {
    pub topology: D3D_PRIMITIVE_TOPOLOGY,
    /// By input slot.
    pub vertex_buffers: [D3D12_VERTEX_BUFFER_VIEW; 32],
    pub index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub viewports: Vec<D3D12_VIEWPORT>,
    pub scissors: Vec<RECT>,
    pub blend_factor: [f32; 4],
    /// Front and back.
    pub stencil_reference: [u32; 2],
    pub depth_bounds: [f32; 2],
    /// `IASetIndexBufferStripCutValue`, for a pipeline made with
    /// `DYNAMIC_INDEX_BUFFER_STRIP_CUT`.
    pub strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
}

impl Default for Draw {
    /// D3D12's state of a list just reset (`ClearState`'s documentation):
    /// everything zero, depth bounds 0 to 1.
    fn default() -> Self {
        Self {
            topology: D3D_PRIMITIVE_TOPOLOGY(0),
            vertex_buffers: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            index_buffer: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend_factor: [0.0; 4],
            stencil_reference: [0; 2],
            depth_bounds: [0.0, 1.0],
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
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
        let n = self.viewports.len().max(1);
        let empty = vk::Rect2D::default();
        let mut viewports = Vec::with_capacity(n);
        let mut scissors = Vec::with_capacity(n);
        for i in 0..n {
            let v = self
                .viewports
                .get(i)
                .and_then(crate::convert::state::viewport);
            let s = self
                .scissors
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
        (viewports, scissors)
    }
}

// ---------------------------------------------------------------------
// The list's binding state.

/// A list's binding state (the [`List`]'s `binder`).
#[derive(Default)]
pub struct Binder {
    pub pipeline: Option<ComObject<PipelineState>>,
    pub compute: Point,
    pub graphics: Point,
    pub heaps: Heaps,
    pub draw: Draw,
    /// Scratch for a block.
    block: Vec<u8>,
}

impl Binder {
    /// The state of a list reset with `initial` (or `ClearState`).
    pub fn new(initial: Option<ComObject<PipelineState>>) -> Self {
        Self {
            pipeline: initial,
            ..Default::default()
        }
    }

    pub fn point(&mut self, kind: Kind) -> &mut Point {
        match kind {
            Kind::Compute => &mut self.compute,
            Kind::Vertex | Kind::Mesh => &mut self.graphics,
        }
    }

    /// `SetDescriptorHeaps`: the heaps given replace those set.
    pub fn set_heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]) -> Result<()> {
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
            return Ok(());
        }
        self.heaps.views = views;
        self.heaps.samplers = samplers;
        self.heaps.generation += 1;
        Ok(())
    }

    /// Makes the command buffer's state at `kind`'s bind point what the
    /// list set: the pipeline (for compute; a draw binds a graphics one
    /// with [`crate::pipeline::Engine::bind`]), the heaps, the immediate
    /// samplers, the root arguments. Only what changed is recorded.
    /// Returns the pipeline state.
    pub fn flush(
        &mut self,
        core: &Core,
        cmd: vk::CommandBuffer,
        pool: &Pool,
        graphics: bool,
    ) -> Result<ComObject<PipelineState>> {
        let pso = self.pipeline.clone().context("no pipeline state set")?;
        let kind = pso.kind;
        ensure!(
            graphics == (kind != Kind::Compute),
            "a {} with a {kind:?} pipeline state",
            if graphics { "draw" } else { "dispatch" }
        );
        let device = core.vk.raw();
        let pipeline = pso.pipeline();
        let layout = pipeline.layout().clone();
        // The heaps' buffers, for both bind points.
        if self.heaps.bound != self.heaps.generation {
            self.bind_heap_buffers(core, cmd)?;
        }
        let heaps_generation = self.heaps.generation;
        let point = self.point(kind);
        let root = point
            .root
            .clone()
            .context("no root signature set at the pipeline's bind point")?;
        if !Arc::ptr_eq(&root, &pso.root) && root.hash != pso.root.hash {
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
            let point_heaps = point.heaps_for;
            point.heaps_for = heaps_generation;
            point.bound_layout = layout.raw;
            let _ = point_heaps;
            self.point_sets(core, cmd, &layout)?;
        }
        let point = self.point(kind);
        if new_layout || point.dirty || point.pushed_for != Some(kind) {
            point.dirty = false;
            point.pushed_for = Some(kind);
            let values = std::mem::take(&mut point.values);
            let pushed = self.push(core, cmd, pool, &root, kind, &layout, &values);
            self.point(kind).values = values;
            pushed?;
        }
        Ok(pso)
    }

    /// Binds the heaps' descriptor buffers (buffer mode).
    fn bind_heap_buffers(&mut self, core: &Core, cmd: vk::CommandBuffer) -> Result<()> {
        self.heaps.bound = self.heaps.generation;
        let Some(dbuf) = core.engine.descriptor_buffer() else {
            return Ok(());
        };
        let mut infos = Vec::new();
        for (heap, index) in [
            (&self.heaps.views, &mut self.heaps.indices.0),
            (&self.heaps.samplers, &mut self.heaps.indices.1),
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
        &mut self,
        core: &Core,
        cmd: vk::CommandBuffer,
        layout: &PipelineLayout,
    ) -> Result<()> {
        let engine = &core.engine;
        let device = core.vk.raw();
        let views = self.heaps.views.as_ref().map(|(_, b)| &b.place);
        let samplers = self.heaps.samplers.as_ref().map(|(_, b)| &b.place);
        let (vi, si) = self.heaps.indices;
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

    /// Lays out and pushes the blocks of `kind`'s stages.
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        core: &Core,
        cmd: vk::CommandBuffer,
        pool: &Pool,
        root: &RootInfo,
        kind: Kind,
        layout: &PipelineLayout,
        values: &[Value],
    ) -> Result<()> {
        let device = core.vk.raw();
        for (i, &stage) in kind.stages().iter().enumerate() {
            let s = root.stage(kind, stage)?;
            let block = &s.block;
            if block.push_bytes == 0 {
                continue;
            }
            let range = layout
                .push_ranges
                .get(i)
                .with_context(|| format!("no push constant range for the {stage:?} stage"))?;
            write_block(s, values, &mut self.block);
            let address;
            let bytes: &[u8] = if block.indirect {
                let mut transient = pool.transient.lock().unwrap_or_else(|e| e.into_inner());
                let (ptr, at) = transient
                    .take(core, u64::from(block.size))
                    .map_err(windows_core::Error::from)
                    .context("memory for a block of root arguments")?;
                // SAFETY: `block.size` bytes taken just now, mapped.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.block.as_ptr(), ptr, self.block.len())
                };
                address = at.to_le_bytes();
                &address
            } else {
                &self.block
            };
            debug_assert_eq!(bytes.len() as u32, block.push_bytes);
            // SAFETY: recording; the bytes lie in the range's share
            // (`larp_bind::Stage::push`) and the flags are the range's
            // own (VUID-vkCmdPushConstants-offset-01795/01796).
            unsafe {
                device.cmd_push_constants(
                    cmd,
                    layout.raw,
                    range.stage_flags,
                    block.push_offset,
                    bytes,
                )
            };
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// The list's methods.

/// The pipeline state behind `pso`; `None` for null.
fn pso_of(pso: &Ref<ID3D12PipelineState>) -> Result<Option<ComObject<PipelineState>>> {
    match pso.as_ref() {
        None => Ok(None),
        Some(p) => pso::of(p)
            .map(Some)
            .context("a pipeline state of another device"),
    }
}

impl List {
    /// Runs `f` on the binding state of the open list, an error of it
    /// noted for `Close` (D3D12's debug layer reports such calls; the
    /// call is dropped).
    fn bind<T>(
        &self,
        what: &str,
        f: impl FnOnce(&mut Binder, &Core, vk::CommandBuffer, &Pool) -> Result<T>,
    ) {
        let core = &self.device.core;
        let mut failed = None;
        self.record(|_, command, pool| {
            let mut b = self.binder.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = f(&mut b, core, command, pool) {
                tracing::warn!(error = %format!("{e:#}"), "{what}: dropped");
                failed = Some(E_INVALIDARG);
            }
        });
        if let Some(e) = failed {
            self.fail(e);
        }
    }

    pub(super) fn set_pipeline_state(&self, pso: Ref<ID3D12PipelineState>) {
        self.bind("SetPipelineState", |b, _, _, _| {
            b.pipeline = Some(pso_of(&pso)?.context("a null pipeline state")?);
            Ok(())
        });
    }

    pub(super) fn set_root_signature(&self, graphics: bool, rs: Ref<ID3D12RootSignature>) {
        self.bind("Set*RootSignature", |b, _, _, _| {
            let rs = rs.as_ref().context("a null root signature")?;
            let info = root::of(rs)
                .context("a root signature of another device")?
                .info
                .clone();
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
        self.bind("Set*Root32BitConstants", |b, _, _, _| {
            let point = if graphics {
                &mut b.graphics
            } else {
                &mut b.compute
            };
            point.set_constants(index, first, src)
        });
    }

    pub(super) fn set_root_view(&self, graphics: bool, index: u32, address: u64) {
        self.bind("Set*Root*View", |b, _, _, _| {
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
        self.bind("Set*RootDescriptorTable", |b, _, _, _| {
            let Binder {
                compute,
                graphics: g,
                heaps,
                ..
            } = b;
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
        self.bind("SetDescriptorHeaps", |b, _, _, _| b.set_heaps(heaps));
    }

    pub(super) fn dispatch(&self, x: u32, y: u32, z: u32) {
        self.bind("Dispatch", |b, core, cmd, pool| {
            b.flush(core, cmd, pool, false)?;
            if x == 0 || y == 0 || z == 0 {
                return Ok(());
            }
            // SAFETY: recording, with a compute pipeline and all it reads
            // bound.
            unsafe { core.vk.raw().cmd_dispatch(cmd, x, y, z) };
            Ok(())
        });
    }

    pub(super) fn clear_state(&self, pso: Ref<ID3D12PipelineState>) {
        self.bind("ClearState", |b, _, _, _| {
            // As a list just reset: what the command buffer has bound is
            // bound again at the next dispatch or draw.
            *b = Binder::new(pso_of(&pso)?);
            Ok(())
        });
    }

    /// Changes the draw state.
    pub(super) fn draw_state(&self, f: impl FnOnce(&mut Draw) -> Result<()>) {
        self.bind("draw state", |b, _, _, _| f(&mut b.draw));
    }

    pub(super) fn set_topology(&self, t: D3D_PRIMITIVE_TOPOLOGY) {
        self.draw_state(|d| {
            d.topology = t;
            Ok(())
        });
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
            for i in 0..count as usize {
                d.vertex_buffers[start as usize + i] = if views.is_null() {
                    D3D12_VERTEX_BUFFER_VIEW::default()
                } else {
                    // SAFETY: the caller passes `count` views.
                    unsafe { *views.add(i) }
                };
            }
            Ok(())
        });
    }

    pub(super) fn set_index_buffer(&self, view: *const D3D12_INDEX_BUFFER_VIEW) {
        self.draw_state(|d| {
            // SAFETY: the caller passes a view or null.
            d.index_buffer = unsafe { view.as_ref() }.copied();
            Ok(())
        });
    }

    pub(super) fn set_viewports(&self, count: u32, v: *const D3D12_VIEWPORT) {
        self.draw_state(|d| {
            ensure!(!v.is_null() || count == 0, "no viewports");
            d.viewports = if count == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller passes `count` viewports.
                unsafe { std::slice::from_raw_parts(v, count as usize) }.to_vec()
            };
            Ok(())
        });
    }

    pub(super) fn set_scissors(&self, count: u32, r: *const RECT) {
        self.draw_state(|d| {
            ensure!(!r.is_null() || count == 0, "no rectangles");
            d.scissors = if count == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller passes `count` rectangles.
                unsafe { std::slice::from_raw_parts(r, count as usize) }.to_vec()
            };
            Ok(())
        });
    }

    pub(super) fn set_blend_factor(&self, f: *const f32) {
        self.draw_state(|d| {
            // D3D12 reads a null factor as all ones.
            d.blend_factor = if f.is_null() {
                [1.0; 4]
            } else {
                // SAFETY: the caller passes four floats.
                unsafe { *f.cast::<[f32; 4]>() }
            };
            Ok(())
        });
    }
}

// ---------------------------------------------------------------------
// A stand-in heap.

/// A shader-visible view heap of storage-buffer descriptors only, on a
/// descriptor buffer: what lists bind until the descriptor heaps part
/// lands, and what its tests bind. Made by [`stand_in_heap`]; slots are
/// written by [`stand_in_storage_buffer`].
#[implement(ID3D12DescriptorHeap)]
pub struct StandInHeap {
    pub base: Base,
    pub device: ComObject<Device>,
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    buffer: vk::Buffer,
    /// Taken by `Drop`.
    memory: Option<Memory>,
    address: u64,
}

// SAFETY: the mapped pointer in `memory` is written only through
// `stand_in_storage_buffer`, slot by slot, as D3D12 lets descriptors be
// written from any thread.
unsafe impl Send for StandInHeap {}
// SAFETY: as above.
unsafe impl Sync for StandInHeap {}

impl ShaderVisibleHeap for StandInHeap {
    fn binding(&self) -> HeapBinding {
        let accel_own = matches!(
            self.device.core.engine.heaps().acceleration,
            AccelerationHeap::Own { .. }
        );
        HeapBinding {
            samplers: false,
            gpu_start: self.address,
            increment: u64::from(DESCRIPTOR_SIZE),
            count: self.desc.NumDescriptors,
            place: HeapPlace::Buffer {
                address: self.address,
                usage: vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                offset: 0,
                acceleration: accel_own.then_some(0),
            },
        }
    }
}

impl Drop for StandInHeap {
    fn drop(&mut self) {
        let buffer = self.buffer;
        let core = &self.device.core;
        core.retire(move |device| {
            // SAFETY: no submitted work reads it any more.
            unsafe { device.destroy_buffer(buffer, None) };
        });
        if let Some(memory) = self.memory.take() {
            core.free(memory, self.base.take());
        }
    }
}

device_child!(StandInHeap_Impl);

impl ID3D12Pageable_Impl for StandInHeap_Impl {}

impl ID3D12DescriptorHeap_Impl for StandInHeap_Impl {
    fn GetDesc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.desc
    }
    fn GetCPUDescriptorHandleForHeapStart(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.address as usize,
        }
    }
    fn GetGPUDescriptorHandleForHeapStart(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.address }
    }
}

/// A [`StandInHeap`] of `count` slots on `device`, which must be ours, in
/// descriptor buffer mode (`E_NOTIMPL` otherwise).
pub fn stand_in_heap(
    device: &ID3D12Device,
    count: u32,
) -> windows_core::Result<ID3D12DescriptorHeap> {
    let device = device
        .cast_object::<Device>()
        .map_err(|_| windows_core::Error::from(E_INVALIDARG))?;
    let core = device.core.clone();
    let heaps = core.engine.heaps();
    if heaps.mode != DescriptorMode::Buffer || count > heaps.capacity.views {
        return Err(E_NOTIMPL.into());
    }
    // The whole set, whatever `count` (VUID-vkCmdSetDescriptorBufferOffsetsEXT-pOffsets-08063).
    let size = heaps.buffer_sizes().0;
    let raw = core.vk.raw();
    let info = vk::BufferCreateInfo::default().size(size).usage(
        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    );
    // SAFETY: a valid description on a live device.
    let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(|r| core.failed(r))?;
    // SAFETY: made above.
    let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let memory = match core.allocate(needs.size, MemoryKind::Upload, needs.memory_type_bits, true) {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: made above, used by nothing.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err(e.into());
        }
    };
    // SAFETY: memory of a type the buffer takes, large enough, unbound.
    if let Err(r) = unsafe { raw.bind_buffer_memory(buffer, memory.raw, 0) } {
        // SAFETY: as above.
        unsafe { raw.destroy_buffer(buffer, None) };
        core.free(memory, ());
        return Err(core.failed(r).into());
    }
    // SAFETY: a buffer made for addresses, in memory allocated for them.
    let address = unsafe {
        raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    let heap: ID3D12DescriptorHeap = StandInHeap {
        base: Base::default(),
        device: device.clone(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 1,
        },
        buffer,
        memory: Some(memory),
        address,
    }
    .into();
    Ok(heap)
}

/// Writes slot `index` of a [`StandInHeap`]: a storage buffer of `size`
/// bytes at device address `address` (a raw or structured view of our
/// buffer at that GPU address).
pub fn stand_in_storage_buffer(
    heap: &ID3D12DescriptorHeap,
    index: u32,
    address: u64,
    size: u64,
) -> windows_core::Result<()> {
    let h = heap
        .cast_object_ref::<StandInHeap>()
        .map_err(|_| windows_core::Error::from(E_INVALIDARG))?;
    if index >= h.desc.NumDescriptors {
        return Err(E_INVALIDARG.into());
    }
    let engine = &h.device.core.engine;
    let heaps = engine.heaps();
    let dbuf = engine.descriptor_buffer().ok_or(E_FAIL)?;
    let kind = larp_bind::HeapKind::StorageBuffer;
    let mut bytes = vec![0u8; heaps.kind_sizes[kind as usize] as usize];
    let at = vk::DescriptorAddressInfoEXT::default()
        .address(address)
        .range(size);
    let info = vk::DescriptorGetInfoEXT::default()
        .ty(crate::pipeline::layout::descriptor_type(kind))
        .data(vk::DescriptorDataEXT {
            p_storage_buffer: &at,
        });
    // SAFETY: the engine's device; a descriptor of a kind the heap's
    // mutable list holds, into a buffer of its size.
    unsafe { dbuf.get_descriptor(&info, &mut bytes) };
    let memory = h.memory.as_ref().ok_or(E_FAIL)?;
    let offset = u64::from(index) * heaps.view_stride;
    // SAFETY: the slot lies in the mapped buffer (a whole set).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), memory.ptr.add(offset as usize), bytes.len())
    };
    Ok(())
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
        p.set_root(a.clone());
        p.set_constants(0, 0, &[5, 6]).unwrap();
        p.set_address(1, 0x40).unwrap();
        p.dirty = false;
        // The same root signature again: nothing changes.
        p.set_root(a.clone());
        assert!(!p.dirty);
        assert_eq!(p.values[0], Value::Constants(vec![5, 6]));
        // Another, even laid out the same: every argument goes.
        p.set_root(b.clone());
        assert!(p.dirty);
        assert_eq!(p.values, [Value::Unset, Value::Unset]);
        p.set_root(a);
        assert_eq!(p.values, [Value::Unset, Value::Unset]);
    }

    #[test]
    fn a_value_set_again_is_no_change_and_constants_are_set_in_part() {
        let mut p = Point::default();
        p.set_root(rs(vec![param(Visibility::All, constants(4))]));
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
        p.set_root(root);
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
        let d = Draw {
            viewports: vec![
                D3D12_VIEWPORT {
                    Width: 64.0,
                    Height: 32.0,
                    MaxDepth: 1.0,
                    ..Default::default()
                },
                D3D12_VIEWPORT::default(),
            ],
            scissors: vec![RECT {
                left: 0,
                top: 0,
                right: 16,
                bottom: 16,
            }],
            ..Default::default()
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
