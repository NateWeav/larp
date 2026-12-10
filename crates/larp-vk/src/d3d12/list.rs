//! `ID3D12CommandAllocator` and `ID3D12GraphicsCommandList`.
//!
//! An allocator is a command pool; a list records straight into a
//! command buffer of the pool of the allocator it was last reset onto.
//! The command buffer belongs to the allocator, not the list: as on
//! D3D12, a list submitted may be reset onto another allocator at once
//! while its recording runs, and what it recorded is given back only when
//! its allocator is reset (`vkResetCommandPool`) or let go.
//!
//! D3D12 finishes and flushes all work at the end of each
//! `ExecuteCommandLists` (Microsoft's enhanced barriers specification:
//! "D3D12 requires a full finish and flush of all GPU work at
//! ExecuteCommandLists completion"); Vulkan has nothing of the kind
//! between submissions. So every list ends with a barrier from all work
//! and all writes to all later work and the CPU's reads: what a list
//! wrote is seen by the lists after it on its queue and, once a fence
//! says the work is done, by the CPU (`VK_ACCESS_2_HOST_READ_BIT`).
//!
//! **Recording state.** Everything a list keeps while it records (the
//! command buffer, textures, the rendering scope, the binding state, the
//! queries, the pipeline states it holds) is one [`ListState`] in an
//! [`Exclusive`] cell: D3D12 has a list used by one thread at a time, and
//! the cell lets that thread in without a locked instruction, which a
//! draw cannot afford (the cell's notes). Each call enters it once. What
//! a queue reads of a closed list (its command buffer, family and texture
//! summary) is apart, under a lock of its own taken at `Close` and at
//! `ExecuteCommandLists`, so a submission from another thread does not
//! take the list's ownership over.
//!
//! Barriers: a buffer needs no layout, so `ResourceBarrier` on buffers
//! (transition, aliasing, unordered access) is a barrier from all work to
//! all work, and `Barrier`'s global and buffer barriers are barriers
//! between the stages D3D12's sync bits name ([`stages`]), with all
//! writes made visible ([`accesses`]). Textures' barriers and the work on
//! textures are [`crate::d3d12::texwork`]'s, which keeps its state in the
//! list's [`Textures`].

use std::sync::{Arc, Mutex};

use ash::vk;
use windows::Win32::Foundation;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::{Direct3D, Dxgi};
use windows_core::{ComObject, HRESULT, Interface, Ref, implement};

use crate::d3d12::bind::{Binder, Held, put};
use crate::d3d12::core::Core;
use crate::d3d12::crumbs::Recorder;
use crate::d3d12::device::Device;
use crate::d3d12::draw::{End, ScopeCounts, Scopes};
use crate::d3d12::exclusive::Exclusive;
use crate::d3d12::object::{Base, device_child, stub};
use crate::d3d12::query::ListQueryState;
use crate::d3d12::raytracing::Builds;
use crate::d3d12::resource::Resource;
use crate::d3d12::texwork::Textures;
use crate::d3d12::transient::Transient;

/// An allocator's command pool and the command buffers made from it.
pub struct Pool {
    core: Arc<Core>,
    pub family: u32,
    /// Whether the family runs graphics work (not only copies).
    pub graphics: bool,
    state: Mutex<PoolState>,
    /// Memory the lists recorded on it read when they run
    /// ([`crate::d3d12::transient`]).
    pub transient: Mutex<Transient>,
    /// Query pools of structures' post-build information
    /// ([`crate::d3d12::raytracing::Queries`]).
    pub rt: Mutex<crate::d3d12::raytracing::Queries>,
}

struct PoolState {
    raw: vk::CommandPool,
    /// Reset and ready to record.
    free: Vec<vk::CommandBuffer>,
    /// Recorded since the last reset.
    used: Vec<vk::CommandBuffer>,
    /// Lists recording on it now: D3D12 allows one.
    recording: u32,
}

impl Pool {
    fn new(core: &Arc<Core>, family: u32) -> Result<Self, HRESULT> {
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: a live device; the family exists.
        let raw = unsafe { core.vk.raw().create_command_pool(&info, None) }
            .map_err(|r| core.failed(r))?;
        let graphics = core
            .slots
            .iter()
            .any(|s| s.family == family && s.flags.contains(vk::QueueFlags::GRAPHICS));
        Ok(Self {
            core: core.clone(),
            family,
            graphics,
            state: Mutex::new(PoolState {
                raw,
                free: Vec::new(),
                used: Vec::new(),
                recording: 0,
            }),
            transient: Mutex::default(),
            rt: Mutex::default(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A command buffer of the pool, begun. `E_INVALIDARG` where a list
    /// records on the pool already.
    fn begin(&self) -> Result<vk::CommandBuffer, HRESULT> {
        let device = self.core.vk.raw();
        let mut s = self.lock();
        if s.recording > 0 {
            return Err(E_INVALIDARG);
        }
        let command = match s.free.pop() {
            Some(c) => c,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(s.raw)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is held.
                unsafe { device.allocate_command_buffers(&info) }
                    .map_err(|r| self.core.failed(r))?[0]
            }
        };
        // Not `SIMULTANEOUS_USE`: AMD's driver then waits in each
        // submission of such buffers for the card to work through what was
        // submitted before, milliseconds a submission. D3D12 lets a closed
        // list be executed again while an earlier execution runs; that
        // execution waits for the earlier one to finish
        // ([`List::runs_pending`]).
        let info = vk::CommandBufferBeginInfo::default();
        // SAFETY: the pool is held; the buffer is in the initial state
        // (new, or reset with the pool).
        unsafe { device.begin_command_buffer(command, &info) }.map_err(|r| self.core.failed(r))?;
        s.used.push(command);
        s.recording += 1;
        Ok(command)
    }

    fn end_recording(&self) {
        let mut s = self.lock();
        s.recording = s.recording.saturating_sub(1);
    }

    /// `ID3D12CommandAllocator::Reset`: every command buffer of the pool
    /// back to the initial state. `E_FAIL` while a list records on it, as
    /// D3D12 answers.
    fn reset(&self) -> Result<(), HRESULT> {
        let mut s = self.lock();
        if s.recording > 0 {
            return Err(E_FAIL);
        }
        // SAFETY: the pool is held; none of its buffers runs any more (the
        // title's promise to D3D12 for an allocator it resets).
        unsafe {
            self.core
                .vk
                .raw()
                .reset_command_pool(s.raw, vk::CommandPoolResetFlags::empty())
        }
        .map_err(|r| self.core.failed(r))?;
        let used = std::mem::take(&mut s.used);
        s.free.extend(used);
        self.transient
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        self.rt.lock().unwrap_or_else(|e| e.into_inner()).reset();
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.transient
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .release(&self.core);
        self.rt
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .release(&self.core);
        let raw = self.lock().raw;
        self.core.retire(move |device| {
            // SAFETY: none of its command buffers runs any more.
            unsafe { device.destroy_command_pool(raw, None) };
        });
    }
}

/// `ID3D12CommandAllocator`.
#[implement(ID3D12CommandAllocator, Agile = false)]
pub struct Allocator {
    pub base: Base,
    pub device: ComObject<Device>,
    pub kind: D3D12_COMMAND_LIST_TYPE,
    pub pool: Arc<Pool>,
}

crate::d3d12::abi::object!(Allocator, Allocator_Impl, interface1_id3d12commandallocat: ID3D12CommandAllocator_Vtbl {});

impl Allocator {
    pub fn new(
        device: &ComObject<Device>,
        kind: D3D12_COMMAND_LIST_TYPE,
    ) -> windows_core::Result<Self> {
        let family = device.family_for(kind)?;
        Ok(Self {
            base: Base::default(),
            device: device.clone(),
            kind,
            pool: Arc::new(Pool::new(&device.core, family)?),
        })
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        // The pool goes when the lists recorded on it let it go too; its
        // `Drop` defers the destruction. The private data goes after it.
        let private = self.base.take();
        self.device.core.retire(move |_| drop(private));
    }
}

device_child!(Allocator_Impl);

impl ID3D12Pageable_Impl for Allocator_Impl {}

impl ID3D12CommandAllocator_Impl for Allocator_Impl {
    fn Reset(&self) -> windows_core::Result<()> {
        self.pool.reset().map_err(Into::into)
    }
}

/// What a list records into now.
struct Recording {
    pool: Arc<Pool>,
    command: vk::CommandBuffer,
}

/// A list's recording state (the module's notes).
pub(crate) struct ListState {
    /// The pool and command buffer of the last reset.
    current: Option<Recording>,
    open: bool,
    /// The first error of the recording, which `Close` answers.
    error: Option<HRESULT>,
    /// Textures: the layouts the recording moves, the render targets.
    textures: Textures,
    /// The rendering scope draws left open ([`crate::d3d12::draw`]), and
    /// what the recording did with scopes.
    scopes: Scopes,
    /// Pipeline, root signatures and arguments, heaps, draw state
    /// ([`crate::d3d12::bind`]).
    binder: Binder,
    /// The pipeline states the recording set, held until it is reset.
    held: Held,
    /// Queries and labels ([`crate::d3d12::query`]).
    queries: ListQueryState,
    /// The breadcrumbs of the recording ([`crate::d3d12::crumbs`]), where
    /// the device keeps them.
    crumbs: Option<Recorder>,
    /// Structure builds not yet written ([`Builds`]).
    builds: Builds,
}

/// What a queue submits of a closed list.
#[derive(Clone)]
struct Closed {
    command: vk::CommandBuffer,
    family: u32,
    summary: Arc<crate::d3d12::layout::Summary>,
    /// The time stamps it writes inside rendering scopes, which the
    /// submission resets ahead of it.
    resets: Arc<[crate::d3d12::query::QueryReset]>,
    scopes: ScopeCounts,
    /// Its submissions not known to have run: the slot and the value of
    /// the slot's timeline each signals.
    runs: Vec<(usize, u64)>,
}

/// The open list's state as a command records with it.
pub(crate) struct Open<'a> {
    pub device: &'a ash::Device,
    pub command: vk::CommandBuffer,
    pub pool: &'a Pool,
    pub textures: &'a mut Textures,
    pub scopes: &'a mut Scopes,
    pub binder: &'a mut Binder,
    pub held: &'a mut Held,
    pub queries: &'a mut ListQueryState,
    /// The first error of the recording, which `Close` answers.
    pub error: &'a mut Option<HRESULT>,
    pub crumbs: &'a mut Option<Recorder>,
    pub core: &'a Core,
}

impl Open<'_> {
    /// Ends the rendering scope draws left open, if any, for `why`.
    pub fn end_scope(&mut self, why: End) {
        crate::d3d12::draw::end_scope(
            self.device,
            self.command,
            self.textures,
            self.scopes,
            self.queries,
            why,
        );
    }

    /// Records the gathers of occlusion queries ended
    /// ([`ListQueryState::gather`]); outside any scope.
    pub fn gather(&mut self) {
        if let Err(r) = self.queries.gather(self.device, self.command, self.binder) {
            tracing::error!(result = ?r, "d3d12 on vulkan: occlusion counts not gathered");
            let e = self.core.failed(r);
            self.fail(e);
        }
    }

    /// Notes `e` for `Close` (the first error stays).
    pub fn fail(&mut self, e: HRESULT) {
        self.error.get_or_insert(e);
    }

    /// Numbers the command about to be recorded for the breadcrumbs
    /// ([`crate::d3d12::crumbs`]): `what` it is, and for a draw or a
    /// dispatch (`args`: at the graphics bind point or not) the pipeline
    /// and root arguments it runs with. Nothing where they are off.
    #[inline]
    pub fn mark(&mut self, what: &'static str, args: Option<bool>) {
        let Some(r) = self.crumbs.as_mut() else {
            return;
        };
        let (Some(crumbs), Some(marker)) =
            (self.core.crumbs.as_ref(), self.core.vk.buffer_marker())
        else {
            return;
        };
        let args = args.map(|graphics| self.binder.crumb_args(graphics));
        let pipeline = if args.is_some() {
            self.binder.pipeline
        } else {
            None
        };
        let outside = (!self.scopes.is_open()).then_some(self.device);
        r.mark((crumbs, marker), self.command, what, pipeline, args, outside);
    }

    /// Whether the draw or dispatch about to be recorded is one
    /// `LARP_VK_ISOLATE` names ([`crate::d3d12::core::Isolate`]): its
    /// pipeline state's name holds one of the shader hashes. One load of
    /// a flag where the variable is not set.
    #[inline]
    pub fn isolated(&self) -> bool {
        if !self.core.isolate.on() {
            return false;
        }
        self.isolated_slow()
    }

    #[cold]
    fn isolated_slow(&self) -> bool {
        let Some(label) = self.binder.pipeline.and_then(|i| self.held.get(i).label()) else {
            return false;
        };
        let hit = self.core.isolate.matches(&label);
        if hit {
            self.core.isolate.count();
        }
        hit
    }

    /// A barrier was recorded: the breadcrumbs' `done` follows it
    /// ([`crate::d3d12::crumbs::Recorder::passed`]).
    pub fn passed(&mut self) {
        if let (Some(r), Some(crumbs), Some(marker)) = (
            self.crumbs.as_mut(),
            self.core.crumbs.as_ref(),
            self.core.vk.buffer_marker(),
        ) {
            r.passed(crumbs, marker, self.command);
        }
    }
}

/// The name of what `why` ends a scope for, as the breadcrumbs number
/// it; `None` for what reads nothing a shader names (barriers, state,
/// markers).
pub(crate) fn crumb_name(why: End) -> Option<&'static str> {
    Some(match why {
        End::Copy => "a copy",
        End::Clear => "a clear",
        End::Resolve => "a resolve",
        End::Query => "a query",
        End::Dispatch => "Dispatch",
        End::RayTracing => "ray-tracing work",
        End::Foreign => "a vendor library's or the host's own commands",
        End::Barrier | End::Targets | End::Pipeline | End::State | End::Close | End::Marker => {
            return None;
        }
    })
}

/// `ID3D12GraphicsCommandList`.
#[implement(ID3D12GraphicsCommandList10, Agile = false)]
pub struct List {
    pub base: Base,
    pub device: ComObject<Device>,
    pub kind: D3D12_COMMAND_LIST_TYPE,
    state: Exclusive<ListState>,
    /// What the queues submit, once closed.
    closed: Mutex<Option<Closed>>,
}

crate::d3d12::abi::object!(List, List_Impl, interface1_id3d12graphicscomman: ID3D12GraphicsCommandList10_Vtbl {});

/// A barrier from all work and its writes to all later work, and to the
/// CPU's reads and writes.
pub(crate) fn full_barrier(device: &ash::Device, command: vk::CommandBuffer, host: bool) {
    let mut dst_stage = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mut dst_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    if host {
        dst_stage |= vk::PipelineStageFlags2::HOST;
        dst_access |= vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE;
    }
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)];
    // SAFETY: a command buffer recording, its pool held by the list's
    // recording (D3D12's one list per allocator).
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        )
    };
}

/// The Vulkan stages D3D12's sync bits name, on a family that runs
/// graphics work or one that copies only (where every stage but copies is
/// all commands). Split barriers and the stages this device has no
/// extension for are all commands: never less than D3D12 asked.
///
/// This and [`accesses`] are the crate's one translation of enhanced
/// barriers' sync and access bits (buffers', global and textures'): a
/// translation of the bits alone would name stages a queue that only
/// copies does not have (VUID-vkCmdPipelineBarrier2-srcStageMask-09673)
/// and the ray-tracing ones the device may lack, so it takes the queue's
/// kind and the device's capabilities.
pub fn stages(
    sync: D3D12_BARRIER_SYNC,
    graphics: bool,
    caps: &crate::Caps,
) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    let s = sync.0;
    if s == D3D12_BARRIER_SYNC_NONE.0 {
        return S::NONE;
    }
    if s & (D3D12_BARRIER_SYNC_ALL.0 | D3D12_BARRIER_SYNC_SPLIT.0) != 0 {
        return S::ALL_COMMANDS;
    }
    let has = |bit: D3D12_BARRIER_SYNC| s & bit.0 != 0;
    let mut out = S::NONE;
    let mut all = false;
    let vertex = S::VERTEX_INPUT | S::PRE_RASTERIZATION_SHADERS;
    for (bit, stages) in [
        (D3D12_BARRIER_SYNC_DRAW, S::ALL_GRAPHICS),
        (D3D12_BARRIER_SYNC_INDEX_INPUT, S::INDEX_INPUT),
        (D3D12_BARRIER_SYNC_VERTEX_SHADING, vertex),
        (D3D12_BARRIER_SYNC_PIXEL_SHADING, S::FRAGMENT_SHADER),
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        ),
        (D3D12_BARRIER_SYNC_RENDER_TARGET, S::COLOR_ATTACHMENT_OUTPUT),
        (D3D12_BARRIER_SYNC_COMPUTE_SHADING, S::COMPUTE_SHADER),
        (D3D12_BARRIER_SYNC_COPY, S::COPY),
        (D3D12_BARRIER_SYNC_RESOLVE, S::RESOLVE),
        (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, S::DRAW_INDIRECT),
        (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            vertex | S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
        ),
        (
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            vertex | S::COMPUTE_SHADER,
        ),
        (
            D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
            S::CLEAR | S::COMPUTE_SHADER | S::COPY,
        ),
    ] {
        if has(bit) {
            out |= stages;
        }
    }
    let structures = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0;
    if s & structures != 0 {
        if caps.acceleration_structure {
            out |= S::ACCELERATION_STRUCTURE_BUILD_KHR;
        } else {
            all = true;
        }
    }
    // Ray-tracing pipelines are not asked of the driver; video is not
    // run here: all commands.
    let known = D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
        | D3D12_BARRIER_SYNC_RENDER_TARGET.0
        | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_RESOLVE.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | structures;
    if s & !known != 0 || all {
        return S::ALL_COMMANDS;
    }
    if !graphics && !(S::COPY | S::CLEAR).contains(out) {
        return S::ALL_COMMANDS;
    }
    out
}

/// The access masks of a barrier whose D3D12 accesses are `before` and
/// `after`: all writes made available where `before` wrote (or is
/// `COMMON`, which allows any), and visible to all reads and writes
/// unless `after` is no access. Precise masks would buy nothing for a
/// buffer, which has no layout and no compression; these are valid with
/// every stage.
pub fn accesses(
    before: D3D12_BARRIER_ACCESS,
    after: D3D12_BARRIER_ACCESS,
) -> (vk::AccessFlags2, vk::AccessFlags2) {
    let writes = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
        | D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE.0
        | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE.0
        | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE.0;
    let none = D3D12_BARRIER_ACCESS_NO_ACCESS.0;
    let src = if before.0 == none {
        vk::AccessFlags2::NONE
    } else if before == D3D12_BARRIER_ACCESS_COMMON || before.0 & writes != 0 {
        vk::AccessFlags2::MEMORY_WRITE
    } else {
        vk::AccessFlags2::NONE
    };
    let dst = if after.0 == none {
        vk::AccessFlags2::NONE
    } else {
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
    };
    (src, dst)
}

impl List {
    pub fn new(
        device: &ComObject<Device>,
        kind: D3D12_COMMAND_LIST_TYPE,
    ) -> windows_core::Result<Self> {
        device.family_for(kind)?;
        Ok(Self {
            base: Base::default(),
            device: device.clone(),
            kind,
            state: Exclusive::new(ListState {
                current: None,
                open: false,
                error: None,
                textures: Textures::default(),
                scopes: Scopes::default(),
                binder: Binder::default(),
                held: Held::default(),
                queries: ListQueryState::default(),
                crumbs: None,
                builds: Builds::default(),
            }),
            closed: Mutex::new(None),
        })
    }

    fn closed(&self) -> std::sync::MutexGuard<'_, Option<Closed>> {
        self.closed.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The closed recording to submit, with the family it is for; `None`
    /// for a list open or never recorded.
    pub fn submission(&self) -> Option<(vk::CommandBuffer, u32)> {
        self.closed().as_ref().map(|c| (c.command, c.family))
    }

    /// The submissions of the closed recording that may still be pending,
    /// as the slots' timelines and values they signal: its command buffer
    /// may not be submitted again before they have run (it is not begun
    /// for simultaneous use, [`Pool::begin`]).
    pub fn runs_pending(&self, core: &Core) -> Vec<(vk::Semaphore, u64)> {
        let mut closed = self.closed();
        let Some(c) = closed.as_mut() else {
            return Vec::new();
        };
        c.runs.retain(|&(slot, value)| !core.ran(slot, value));
        c.runs
            .iter()
            .map(|&(slot, value)| (core.slots[slot].timeline, value))
            .collect()
    }

    /// The closed recording was submitted to slot `slot` at `value`.
    pub fn ran_at(&self, slot: usize, value: u64) {
        if let Some(c) = self.closed().as_mut() {
            c.runs.push((slot, value));
        }
    }

    /// The closed recording's texture layouts ([`crate::d3d12::layout`]),
    /// which a submission joins.
    pub fn texture_summary(&self) -> Option<Arc<crate::d3d12::layout::Summary>> {
        self.closed().as_ref().map(|c| c.summary.clone())
    }

    /// The closed recording's time stamps written inside rendering scopes,
    /// which a submission resets ahead of it
    /// ([`crate::d3d12::query::QueryReset`]).
    pub fn query_resets(&self) -> Arc<[crate::d3d12::query::QueryReset]> {
        self.closed()
            .as_ref()
            .map(|c| c.resets.clone())
            .unwrap_or_else(|| Arc::new([]))
    }

    /// Runs `f` with the open list's state, the rendering scope left as
    /// it is (`f` ends it where it records what may not be inside one:
    /// [`Open::end_scope`]); nothing where the list is not open (D3D12
    /// removes the device then; here the call is dropped and `Close` says
    /// so). The one way into the recording state while the list is open:
    /// the binding state's setters and draws come in here directly, every
    /// other command through [`List::record_open`]. Structure builds
    /// waiting to be written ([`Builds`]) are written first.
    #[inline]
    pub(crate) fn with_open<R>(&self, f: impl FnOnce(&mut Open<'_>) -> R) -> Option<R> {
        self.open_with(true, |o, _| f(o))
    }

    /// [`List::with_open`], the waiting builds written first where `flush`
    /// says, and given to `f`.
    #[inline]
    fn open_with<R>(&self, flush: bool, f: impl FnOnce(&mut Open<'_>, &mut Builds) -> R) -> Option<R> {
        let mut s = self.state.lock();
        if !s.open {
            s.error.get_or_insert(E_FAIL);
            return None;
        }
        let ListState {
            current,
            error,
            textures,
            scopes,
            binder,
            held,
            queries,
            crumbs,
            builds,
            ..
        } = &mut *s;
        let r = current.as_ref().expect("an open list records");
        let mut o = Open {
            device: self.device.core.vk.raw(),
            command: r.command,
            pool: &r.pool,
            textures,
            scopes,
            binder,
            held,
            queries,
            error,
            crumbs,
            core: &self.device.core,
        };
        if flush && !builds.is_empty() {
            self.flush_builds(builds, o.device, o.command, o.pool, o.error);
        }
        Some(f(&mut o, builds))
    }

    /// Writes the waiting builds into `command` (no rendering scope is
    /// open while builds wait: a build ends it, and whatever begins one
    /// comes through [`List::with_open`], which writes them first).
    #[cold]
    fn flush_builds(
        &self,
        builds: &mut Builds,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pool: &Pool,
        error: &mut Option<HRESULT>,
    ) {
        let Some(rt) = self.device.raytracing.as_ref() else {
            builds.clear();
            return;
        };
        if let Err(e) = builds.flush(rt, device, command, pool) {
            tracing::error!(error = %e, "d3d12 on vulkan: post-build information dropped");
            error.get_or_insert(e);
        }
    }

    /// Records a structure build: `f` has the open list, outside any
    /// rendering scope, and the builds waiting, which it adds to
    /// ([`Builds`]).
    pub(crate) fn record_build(&self, f: impl FnOnce(&mut Open<'_>, &mut Builds)) {
        self.open_with(false, |o, builds| {
            o.end_scope(End::RayTracing);
            if o.crumbs.is_some()
                && let Some(what) = crumb_name(End::RayTracing)
            {
                o.mark(what, None);
            }
            f(o, builds)
        });
    }

    /// [`List::with_open`] outside any rendering scope (an open one is
    /// ended first, for `why`: [`crate::d3d12::draw`]), the counts of the
    /// occlusion queries ended gathered first
    /// ([`ListQueryState::gather`]).
    pub(crate) fn record_open<R>(&self, why: End, f: impl FnOnce(&mut Open<'_>) -> R) -> Option<R> {
        self.with_open(|o| {
            o.end_scope(why);
            o.gather();
            if o.crumbs.is_some()
                && let Some(what) = crumb_name(why)
            {
                o.mark(what, (why == End::Dispatch).then_some(false));
            }
            let r = f(o);
            if why == End::Barrier {
                o.passed();
            }
            r
        })
    }

    /// Runs `f` with the open command buffer, its pool and the list's
    /// texture state, outside any rendering scope; nothing where the list
    /// is not open (as [`List::record`]).
    pub(crate) fn with_textures(
        &self,
        why: End,
        f: impl FnOnce(&ash::Device, vk::CommandBuffer, &Pool, &mut Textures),
    ) {
        self.record_open(why, |o| f(o.device, o.command, o.pool, o.textures));
    }

    /// Records with the open command buffer, outside any rendering scope:
    /// [`List::record_open`] for what needs none of the list's state.
    pub(crate) fn record(&self, why: End, f: impl FnOnce(&ash::Device, vk::CommandBuffer, &Pool)) {
        self.record_open(why, |o| f(o.device, o.command, o.pool));
    }

    /// The scope counts of the recording last closed (zeros before one).
    pub fn closed_scope_counts(&self) -> ScopeCounts {
        self.closed().as_ref().map(|c| c.scopes).unwrap_or_default()
    }

    pub(crate) fn fail(&self, e: HRESULT) {
        self.state.lock().error.get_or_insert(e);
    }

    /// `Reset`: opens the list on `allocator`, whose type must be the
    /// list's. `E_FAIL` for a list open, as on D3D12.
    fn reset(
        &self,
        allocator: Ref<ID3D12CommandAllocator>,
        state: Ref<ID3D12PipelineState>,
    ) -> windows_core::Result<()> {
        let allocator = allocator
            .ok()?
            .cast_object_ref::<Allocator>()
            .map_err(|_| E_INVALIDARG)?;
        if allocator.kind != self.kind {
            return Err(E_INVALIDARG.into());
        }
        let mut s = self.state.lock();
        if s.open {
            return Err(E_FAIL.into());
        }
        let command = allocator.pool.begin()?;
        *self.closed() = None;
        s.current = Some(Recording {
            pool: allocator.pool.clone(),
            command,
        });
        s.open = true;
        s.error = None;
        s.textures.reset();
        s.scopes = Scopes::default();
        s.held.clear();
        let initial = state.as_ref().and_then(|p| s.held.hold(p));
        s.binder = Binder::new(&s.held, initial);
        s.queries = ListQueryState::default();
        s.builds.clear();
        if let Some(c) = self.device.core.crumbs.as_ref() {
            let hint = s.crumbs.as_ref().map_or(0, |r| r.hint);
            s.crumbs = Some(c.recorder(hint));
        }
        Ok(())
    }

    /// `Close`: ends the recording with the barrier every list ends with
    /// (the module's notes). The first error of the recording, if any.
    fn close(&self) -> windows_core::Result<()> {
        let mut s = self.state.lock();
        if !s.open {
            return Err(E_FAIL.into());
        }
        s.open = false;
        let device = self.device.core.vk.raw();
        let ListState {
            current,
            textures,
            scopes,
            queries,
            crumbs,
            held,
            builds,
            binder,
            error,
            ..
        } = &mut *s;
        let r = current.as_ref().expect("an open list records");
        if !builds.is_empty() {
            self.flush_builds(builds, device, r.command, &r.pool, error);
        }
        crate::d3d12::draw::end_scope(device, r.command, textures, scopes, queries, End::Close);
        let summary = textures.close();
        if let Err(e) = queries.close(&self.device.core.vk, r.command, binder) {
            tracing::error!(result = ?e, "d3d12 on vulkan: occlusion counts not gathered");
            error.get_or_insert(self.device.core.failed(e));
        }
        full_barrier(device, r.command, true);
        let core = &self.device.core;
        if let (Some(rec), Some(c), Some(marker)) = (
            crumbs.as_mut(),
            core.crumbs.as_ref(),
            core.vk.buffer_marker(),
        ) {
            rec.passed(c, marker, r.command);
            rec.hint = rec.marks.len();
            c.keep(
                rec.slot,
                crate::d3d12::crumbs::Trail {
                    list: self.base.name(),
                    marks: std::mem::take(&mut rec.marks),
                    texts: std::mem::take(&mut rec.texts),
                    args: std::mem::take(&mut rec.args),
                    pipelines: held.labels(),
                    builds: std::mem::take(&mut rec.builds),
                },
            );
        }
        // SAFETY: recording, its pool held by this list's recording.
        let ended = unsafe { device.end_command_buffer(r.command) };
        r.pool.end_recording();
        if let Err(e) = ended {
            return Err(self.device.core.failed(e).into());
        }
        let counts = scopes.counts;
        if counts.begun > 0 {
            tracing::debug!(
                begun = counts.begun,
                ended = ?ScopeCounts::named(&counts.ended),
                kept = ?ScopeCounts::named(&counts.kept),
                "d3d12 on vulkan: rendering scopes of a list"
            );
        }
        self.device
            .core
            .scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add(&counts);
        *self.closed() = Some(Closed {
            command: r.command,
            family: r.pool.family,
            summary,
            resets: queries.resets(),
            scopes: counts,
            runs: Vec::new(),
        });
        let result = match s.error.take() {
            Some(e) => Err(e.into()),
            None => Ok(()),
        };
        // The next `Reset` is often another thread's: given up here, the
        // list is taken over without a fence on every processor
        // ([`Exclusive`]).
        s.give_up();
        result
    }

    fn get_type(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.kind
    }

    fn copy_buffer_region(
        &self,
        dst: Ref<ID3D12Resource>,
        dst_offset: u64,
        src: Ref<ID3D12Resource>,
        src_offset: u64,
        bytes: u64,
    ) {
        let (Some(dst), Some(src)) = (buffer_of(&dst), buffer_of(&src)) else {
            return self.fail(E_INVALIDARG);
        };
        self.copy(dst, dst_offset, src, src_offset, bytes);
    }

    fn copy(&self, dst: &Resource, dst_offset: u64, src: &Resource, src_offset: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if dst_offset.saturating_add(bytes) > dst.desc.Width
            || src_offset.saturating_add(bytes) > src.desc.Width
        {
            return self.fail(E_INVALIDARG);
        }
        self.record(End::Copy, |device, command, _| {
            let region = [vk::BufferCopy {
                src_offset,
                dst_offset,
                size: bytes,
            }];
            // SAFETY: recording; both buffers are live (the title's
            // promise to D3D12 until the list has run), the range inside
            // both.
            unsafe { device.cmd_copy_buffer(command, src.buffer, dst.buffer, &region) };
        });
    }

    fn copy_resource(&self, dst: Ref<ID3D12Resource>, src: Ref<ID3D12Resource>) {
        let (Some(d), Some(s)) = (buffer_of(&dst), buffer_of(&src)) else {
            return self.fail(E_INVALIDARG);
        };
        if d.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || s.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        {
            return self.copy_texture_resource(d, s);
        }
        if d.desc.Width != s.desc.Width {
            return self.fail(E_INVALIDARG);
        }
        self.copy(d, 0, s, 0, d.desc.Width);
    }

    /// `ResourceBarrier`: on buffers, a barrier from all work to all work
    /// (the module's notes); on textures, the textures part's.
    fn resource_barrier(&self, count: u32, barriers: *const D3D12_RESOURCE_BARRIER) {
        if count == 0 || barriers.is_null() {
            return;
        }
        // SAFETY: the caller passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        if self.needless_transitions(barriers) {
            return;
        }
        let textures = barriers.iter().any(|b| {
            // SAFETY: the union member the barrier's type names.
            let resource = unsafe {
                match b.Type {
                    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                        b.Anonymous.Transition.pResource.as_ref()
                    }
                    D3D12_RESOURCE_BARRIER_TYPE_UAV => b.Anonymous.UAV.pResource.as_ref(),
                    _ => None,
                }
            };
            resource
                .and_then(|r| r.cast_object_ref::<Resource>().ok())
                .is_some_and(|r| r.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        });
        self.record(End::Barrier, |device, command, _| {
            full_barrier(device, command, false)
        });
        if textures {
            self.texture_transitions(barriers);
        }
    }

    /// `ID3D12GraphicsCommandList7::Barrier`: global and buffer barriers
    /// between the stages their sync bits name; texture barriers are the
    /// textures part's.
    fn barrier(&self, count: u32, groups: *const D3D12_BARRIER_GROUP) {
        if count == 0 || groups.is_null() {
            return;
        }
        // SAFETY: the caller passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups, count as usize) };
        if self.needless_barrier(groups) {
            return;
        }
        let caps = *self.device.core.vk.caps();
        // One entry and one `vkCmdPipelineBarrier2` for the call: D3D12
        // takes a call's groups as one barrier, and each entry to the list
        // and each driver call costs its own.
        self.with_textures(End::Barrier, |device, command, pool, t| {
            let mut memory = Vec::new();
            let mut images = Vec::new();
            let mut add = |sync_before, sync_after, access_before, access_after| {
                let (src_access, dst_access) = accesses(access_before, access_after);
                memory.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(stages(sync_before, pool.graphics, &caps))
                        .dst_stage_mask(stages(sync_after, pool.graphics, &caps))
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access),
                );
            };
            for g in groups {
                let n = g.NumBarriers as usize;
                match g.Type {
                    D3D12_BARRIER_TYPE_GLOBAL => {
                        // SAFETY: the union member the group's type names,
                        // `n` of them.
                        let list =
                            unsafe { std::slice::from_raw_parts(g.Anonymous.pGlobalBarriers, n) };
                        for b in list {
                            add(b.SyncBefore, b.SyncAfter, b.AccessBefore, b.AccessAfter);
                        }
                    }
                    D3D12_BARRIER_TYPE_BUFFER => {
                        // SAFETY: as above.
                        let list =
                            unsafe { std::slice::from_raw_parts(g.Anonymous.pBufferBarriers, n) };
                        // A buffer barrier is a memory barrier: Vulkan's
                        // buffer barriers add only a range and an owner,
                        // neither of which matters here.
                        for b in list {
                            add(b.SyncBefore, b.SyncAfter, b.AccessBefore, b.AccessAfter);
                        }
                    }
                    D3D12_BARRIER_TYPE_TEXTURE => {
                        // SAFETY: as above.
                        let list =
                            unsafe { std::slice::from_raw_parts(g.Anonymous.pTextureBarriers, n) };
                        crate::d3d12::texwork::texture_barriers(
                            t,
                            list,
                            pool.graphics,
                            &caps,
                            &mut images,
                        );
                    }
                    _ => {}
                }
            }
            if !memory.is_empty() || !images.is_empty() {
                // SAFETY: recording; the barriers' stages are of the
                // pool's family ([`stages`]); the images are live (the
                // title's promise until the list has run).
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&memory)
                            .image_memory_barriers(&images),
                    )
                };
            }
        });
    }
}

/// The buffer `resource` is, where it is one of ours.
fn buffer_of<'a>(resource: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = resource.as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

impl Drop for List {
    fn drop(&mut self) {
        let s = self.state.get_mut();
        if s.open
            && let Some(r) = &s.current
        {
            r.pool.end_recording();
        }
        // The private data goes when the recording it may be in has run.
        let private = self.base.take();
        let recording = s.current.take().map(|r| r.pool);
        self.device.core.retire(move |_| {
            drop(recording);
            drop(private);
        });
    }
}

device_child!(List_Impl);

impl ID3D12CommandList_Impl for List_Impl {
    fn GetType(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.get_type()
    }
}

impl ID3D12GraphicsCommandList_Impl for List_Impl {
    fn Close(&self) -> windows_core::Result<()> {
        self.close()
    }
    fn Reset(
        &self,
        pallocator: windows_core::Ref<ID3D12CommandAllocator>,
        pinitialstate: windows_core::Ref<ID3D12PipelineState>,
    ) -> windows_core::Result<()> {
        self.reset(pallocator, pinitialstate)
    }
    fn ClearState(&self, ppipelinestate: windows_core::Ref<ID3D12PipelineState>) {
        self.clear_state(ppipelinestate)
    }
    fn DrawInstanced(
        &self,
        vertexcountperinstance: u32,
        instancecount: u32,
        startvertexlocation: u32,
        startinstancelocation: u32,
    ) {
        self.draw_instanced(
            vertexcountperinstance,
            instancecount,
            startvertexlocation,
            startinstancelocation,
        )
    }
    fn DrawIndexedInstanced(
        &self,
        indexcountperinstance: u32,
        instancecount: u32,
        startindexlocation: u32,
        basevertexlocation: i32,
        startinstancelocation: u32,
    ) {
        self.draw_indexed_instanced(
            indexcountperinstance,
            instancecount,
            startindexlocation,
            basevertexlocation,
            startinstancelocation,
        )
    }
    fn Dispatch(&self, threadgroupcountx: u32, threadgroupcounty: u32, threadgroupcountz: u32) {
        self.dispatch(threadgroupcountx, threadgroupcounty, threadgroupcountz)
    }
    fn CopyBufferRegion(
        &self,
        pdstbuffer: windows_core::Ref<ID3D12Resource>,
        dstoffset: u64,
        psrcbuffer: windows_core::Ref<ID3D12Resource>,
        srcoffset: u64,
        numbytes: u64,
    ) {
        self.copy_buffer_region(pdstbuffer, dstoffset, psrcbuffer, srcoffset, numbytes)
    }
    fn CopyTextureRegion(
        &self,
        pdst: *const D3D12_TEXTURE_COPY_LOCATION,
        dstx: u32,
        dsty: u32,
        dstz: u32,
        psrc: *const D3D12_TEXTURE_COPY_LOCATION,
        psrcbox: *const D3D12_BOX,
    ) {
        self.copy_texture_region_raw(pdst, dstx, dsty, dstz, psrc, psrcbox)
    }
    fn CopyResource(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        psrcresource: windows_core::Ref<ID3D12Resource>,
    ) {
        self.copy_resource(pdstresource, psrcresource)
    }
    fn CopyTiles(
        &self,
        _ptiledresource: windows_core::Ref<ID3D12Resource>,
        _ptileregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        _ptileregionsize: *const D3D12_TILE_REGION_SIZE,
        _pbuffer: windows_core::Ref<ID3D12Resource>,
        _bufferstartoffsetinbytes: u64,
        _flags: D3D12_TILE_COPY_FLAGS,
    ) {
        stub!("ID3D12GraphicsCommandList::CopyTiles")
    }
    fn ResolveSubresource(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        dstsubresource: u32,
        psrcresource: windows_core::Ref<ID3D12Resource>,
        srcsubresource: u32,
        format: Dxgi::Common::DXGI_FORMAT,
    ) {
        self.resolve(
            pdstresource,
            dstsubresource,
            (0, 0),
            psrcresource,
            srcsubresource,
            None,
            format,
            D3D12_RESOLVE_MODE_AVERAGE,
        )
    }
    fn IASetPrimitiveTopology(&self, primitivetopology: Direct3D::D3D_PRIMITIVE_TOPOLOGY) {
        self.set_topology(primitivetopology)
    }
    fn RSSetViewports(&self, numviewports: u32, pviewports: *const D3D12_VIEWPORT) {
        self.set_viewports(numviewports, pviewports)
    }
    fn RSSetScissorRects(&self, numrects: u32, prects: *const Foundation::RECT) {
        self.set_scissors(numrects, prects)
    }
    fn OMSetBlendFactor(&self, blendfactor: *const f32) {
        self.set_blend_factor(blendfactor)
    }
    fn OMSetStencilRef(&self, stencilref: u32) {
        self.draw_state(|d| Ok(put(&mut d.stencil_reference, [stencilref; 2])))
    }
    fn SetPipelineState(&self, ppipelinestate: windows_core::Ref<ID3D12PipelineState>) {
        self.set_pipeline_state(ppipelinestate)
    }
    fn ResourceBarrier(&self, numbarriers: u32, pbarriers: *const D3D12_RESOURCE_BARRIER) {
        self.resource_barrier(numbarriers, pbarriers)
    }
    fn ExecuteBundle(&self, _pcommandlist: windows_core::Ref<ID3D12GraphicsCommandList>) {
        stub!("ID3D12GraphicsCommandList::ExecuteBundle")
    }
    fn SetDescriptorHeaps(
        &self,
        numdescriptorheaps: u32,
        ppdescriptorheaps: *const Option<ID3D12DescriptorHeap>,
    ) {
        self.set_descriptor_heaps(numdescriptorheaps, ppdescriptorheaps)
    }
    fn SetComputeRootSignature(&self, prootsignature: windows_core::Ref<ID3D12RootSignature>) {
        self.set_root_signature(false, prootsignature)
    }
    fn SetGraphicsRootSignature(&self, prootsignature: windows_core::Ref<ID3D12RootSignature>) {
        self.set_root_signature(true, prootsignature)
    }
    fn SetComputeRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: &D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.set_root_table(false, rootparameterindex, *basedescriptor)
    }
    fn SetGraphicsRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: &D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.set_root_table(true, rootparameterindex, *basedescriptor)
    }
    fn SetComputeRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        self.set_root_constants(
            false,
            rootparameterindex,
            1,
            std::ptr::from_ref(&srcdata).cast(),
            destoffsetin32bitvalues,
        )
    }
    fn SetGraphicsRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        self.set_root_constants(
            true,
            rootparameterindex,
            1,
            std::ptr::from_ref(&srcdata).cast(),
            destoffsetin32bitvalues,
        )
    }
    fn SetComputeRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        self.set_root_constants(
            false,
            rootparameterindex,
            num32bitvaluestoset,
            psrcdata,
            destoffsetin32bitvalues,
        )
    }
    fn SetGraphicsRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        self.set_root_constants(
            true,
            rootparameterindex,
            num32bitvaluestoset,
            psrcdata,
            destoffsetin32bitvalues,
        )
    }
    fn SetComputeRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(false, rootparameterindex, bufferlocation)
    }
    fn SetGraphicsRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(true, rootparameterindex, bufferlocation)
    }
    fn SetComputeRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(false, rootparameterindex, bufferlocation)
    }
    fn SetGraphicsRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(true, rootparameterindex, bufferlocation)
    }
    fn SetComputeRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(false, rootparameterindex, bufferlocation)
    }
    fn SetGraphicsRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.set_root_view(true, rootparameterindex, bufferlocation)
    }
    fn IASetIndexBuffer(&self, pview: *const D3D12_INDEX_BUFFER_VIEW) {
        self.set_index_buffer(pview)
    }
    fn IASetVertexBuffers(
        &self,
        startslot: u32,
        numviews: u32,
        pviews: *const D3D12_VERTEX_BUFFER_VIEW,
    ) {
        self.set_vertex_buffers(startslot, numviews, pviews)
    }
    fn SOSetTargets(
        &self,
        _startslot: u32,
        _numviews: u32,
        _pviews: *const D3D12_STREAM_OUTPUT_BUFFER_VIEW,
    ) {
        stub!("ID3D12GraphicsCommandList::SOSetTargets")
    }
    fn OMSetRenderTargets(
        &self,
        numrendertargetdescriptors: u32,
        prendertargetdescriptors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        rtssinglehandletodescriptorrange: windows_core::BOOL,
        pdepthstencildescriptor: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.om_set_render_targets(
            numrendertargetdescriptors,
            prendertargetdescriptors,
            rtssinglehandletodescriptorrange.as_bool(),
            pdepthstencildescriptor,
        )
    }
    fn ClearDepthStencilView(
        &self,
        depthstencilview: &D3D12_CPU_DESCRIPTOR_HANDLE,
        clearflags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        numrects: u32,
        prects: *const Foundation::RECT,
    ) {
        self.clear_depth_stencil_view(
            depthstencilview,
            clearflags,
            depth,
            stencil,
            numrects,
            prects,
        )
    }
    fn ClearRenderTargetView(
        &self,
        rendertargetview: &D3D12_CPU_DESCRIPTOR_HANDLE,
        colorrgba: *const f32,
        numrects: u32,
        prects: *const Foundation::RECT,
    ) {
        self.clear_render_target_view(rendertargetview, colorrgba, numrects, prects)
    }
    fn ClearUnorderedAccessViewUint(
        &self,
        _viewgpuhandleincurrentheap: &D3D12_GPU_DESCRIPTOR_HANDLE,
        viewcpuhandle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        presource: windows_core::Ref<ID3D12Resource>,
        values: *const u32,
        numrects: u32,
        prects: *const Foundation::RECT,
    ) {
        if values.is_null() {
            return self.fail(E_INVALIDARG);
        }
        // SAFETY: the caller passes four values.
        let v = unsafe { std::ptr::read_unaligned(values.cast::<[u32; 4]>()) };
        self.clear_unordered_access_view(
            viewcpuhandle,
            presource,
            crate::d3d12::uavclear::Values::Uint(v),
            numrects,
            prects,
        )
    }
    fn ClearUnorderedAccessViewFloat(
        &self,
        _viewgpuhandleincurrentheap: &D3D12_GPU_DESCRIPTOR_HANDLE,
        viewcpuhandle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        presource: windows_core::Ref<ID3D12Resource>,
        values: *const f32,
        numrects: u32,
        prects: *const Foundation::RECT,
    ) {
        if values.is_null() {
            return self.fail(E_INVALIDARG);
        }
        // SAFETY: the caller passes four values.
        let v = unsafe { std::ptr::read_unaligned(values.cast::<[f32; 4]>()) };
        self.clear_unordered_access_view(
            viewcpuhandle,
            presource,
            crate::d3d12::uavclear::Values::Float(v),
            numrects,
            prects,
        )
    }
    fn DiscardResource(
        &self,
        _presource: windows_core::Ref<ID3D12Resource>,
        _pregion: *const D3D12_DISCARD_REGION,
    ) {
        // Contents D3D12 may lose are kept: nothing to do.
    }
    fn BeginQuery(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        kind: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.begin_query(pqueryheap, kind, index)
    }
    fn EndQuery(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        kind: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.end_query(pqueryheap, kind, index)
    }
    fn ResolveQueryData(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        kind: D3D12_QUERY_TYPE,
        startindex: u32,
        numqueries: u32,
        pdestinationbuffer: windows_core::Ref<ID3D12Resource>,
        aligneddestinationbufferoffset: u64,
    ) {
        self.resolve_query_data(
            pqueryheap,
            kind,
            startindex,
            numqueries,
            pdestinationbuffer,
            aligneddestinationbufferoffset,
        )
    }
    fn SetPredication(
        &self,
        _pbuffer: windows_core::Ref<ID3D12Resource>,
        _alignedbufferoffset: u64,
        _operation: D3D12_PREDICATION_OP,
    ) {
        stub!("ID3D12GraphicsCommandList::SetPredication")
    }
    fn SetMarker(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        self.set_marker(metadata, pdata, size)
    }
    fn BeginEvent(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        self.begin_event(metadata, pdata, size)
    }
    fn EndEvent(&self) {
        self.end_event()
    }
    fn ExecuteIndirect(
        &self,
        pcommandsignature: windows_core::Ref<ID3D12CommandSignature>,
        maxcommandcount: u32,
        pargumentbuffer: windows_core::Ref<ID3D12Resource>,
        argumentbufferoffset: u64,
        pcountbuffer: windows_core::Ref<ID3D12Resource>,
        countbufferoffset: u64,
    ) {
        self.execute_indirect(
            pcommandsignature,
            maxcommandcount,
            pargumentbuffer,
            argumentbufferoffset,
            pcountbuffer,
            countbufferoffset,
        )
    }
}

impl ID3D12GraphicsCommandList1_Impl for List_Impl {
    fn AtomicCopyBufferUINT(
        &self,
        _pdstbuffer: windows_core::Ref<ID3D12Resource>,
        _dstoffset: u64,
        _psrcbuffer: windows_core::Ref<ID3D12Resource>,
        _srcoffset: u64,
        _dependencies: u32,
        _ppdependentresources: *const Option<ID3D12Resource>,
        _pdependentsubresourceranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        stub!("ID3D12GraphicsCommandList1::AtomicCopyBufferUINT")
    }
    fn AtomicCopyBufferUINT64(
        &self,
        _pdstbuffer: windows_core::Ref<ID3D12Resource>,
        _dstoffset: u64,
        _psrcbuffer: windows_core::Ref<ID3D12Resource>,
        _srcoffset: u64,
        _dependencies: u32,
        _ppdependentresources: *const Option<ID3D12Resource>,
        _pdependentsubresourceranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        stub!("ID3D12GraphicsCommandList1::AtomicCopyBufferUINT64")
    }
    fn OMSetDepthBounds(&self, min: f32, max: f32) {
        self.draw_state(|d| Ok(put(&mut d.depth_bounds, [min, max])))
    }
    fn SetSamplePositions(
        &self,
        _numsamplesperpixel: u32,
        _numpixels: u32,
        _psamplepositions: *const D3D12_SAMPLE_POSITION,
    ) {
        // `larp-gpu` sets no sample positions; the standard ones stay
        // (`VK_EXT_sample_locations` would be the way).
        stub!("ID3D12GraphicsCommandList1::SetSamplePositions")
    }
    fn ResolveSubresourceRegion(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        dstsubresource: u32,
        dstx: u32,
        dsty: u32,
        psrcresource: windows_core::Ref<ID3D12Resource>,
        srcsubresource: u32,
        psrcrect: *const Foundation::RECT,
        format: Dxgi::Common::DXGI_FORMAT,
        resolvemode: D3D12_RESOLVE_MODE,
    ) {
        self.resolve_region_raw(
            pdstresource,
            dstsubresource,
            (dstx, dsty),
            psrcresource,
            srcsubresource,
            psrcrect,
            format,
            resolvemode,
        )
    }
    fn SetViewInstanceMask(&self, _mask: u32) {
        stub!("ID3D12GraphicsCommandList1::SetViewInstanceMask")
    }
}

impl ID3D12GraphicsCommandList2_Impl for List_Impl {
    fn WriteBufferImmediate(
        &self,
        count: u32,
        pparams: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        pmodes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) {
        self.write_buffer_immediate(count, pparams, pmodes)
    }
}

impl ID3D12GraphicsCommandList3_Impl for List_Impl {
    fn SetProtectedResourceSession(
        &self,
        _pprotectedresourcesession: windows_core::Ref<ID3D12ProtectedResourceSession>,
    ) {
        stub!("ID3D12GraphicsCommandList3::SetProtectedResourceSession")
    }
}

impl ID3D12GraphicsCommandList4_Impl for List_Impl {
    fn BeginRenderPass(
        &self,
        _numrendertargets: u32,
        _prendertargets: *const D3D12_RENDER_PASS_RENDER_TARGET_DESC,
        _pdepthstencil: *const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC,
        _flags: D3D12_RENDER_PASS_FLAGS,
    ) {
        stub!("ID3D12GraphicsCommandList4::BeginRenderPass")
    }
    fn EndRenderPass(&self) {
        stub!("ID3D12GraphicsCommandList4::EndRenderPass")
    }
    fn InitializeMetaCommand(
        &self,
        _pmetacommand: windows_core::Ref<ID3D12MetaCommand>,
        _pinitializationparametersdata: *const core::ffi::c_void,
        _initializationparametersdatasizeinbytes: usize,
    ) {
        stub!("ID3D12GraphicsCommandList4::InitializeMetaCommand")
    }
    fn ExecuteMetaCommand(
        &self,
        _pmetacommand: windows_core::Ref<ID3D12MetaCommand>,
        _pexecutionparametersdata: *const core::ffi::c_void,
        _executionparametersdatasizeinbytes: usize,
    ) {
        stub!("ID3D12GraphicsCommandList4::ExecuteMetaCommand")
    }
    fn BuildRaytracingAccelerationStructure(
        &self,
        pdesc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        numpostbuildinfodescs: u32,
        ppostbuildinfodescs: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    ) {
        self.build_structure(pdesc, numpostbuildinfodescs, ppostbuildinfodescs)
    }
    fn EmitRaytracingAccelerationStructurePostbuildInfo(
        &self,
        pdesc: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
        numsourceaccelerationstructures: u32,
        psourceaccelerationstructuredata: *const u64,
    ) {
        self.emit_post_build(
            pdesc,
            numsourceaccelerationstructures,
            psourceaccelerationstructuredata,
        )
    }
    fn CopyRaytracingAccelerationStructure(
        &self,
        destaccelerationstructuredata: u64,
        sourceaccelerationstructuredata: u64,
        mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
    ) {
        self.copy_structure(
            destaccelerationstructuredata,
            sourceaccelerationstructuredata,
            mode,
        )
    }
    fn SetPipelineState1(&self, _pstateobject: windows_core::Ref<ID3D12StateObject>) {
        stub!("ID3D12GraphicsCommandList4::SetPipelineState1")
    }
    fn DispatchRays(&self, _pdesc: *const D3D12_DISPATCH_RAYS_DESC) {
        stub!("ID3D12GraphicsCommandList4::DispatchRays")
    }
}

impl ID3D12GraphicsCommandList5_Impl for List_Impl {
    fn RSSetShadingRate(
        &self,
        _baseshadingrate: D3D12_SHADING_RATE,
        _combiners: *const D3D12_SHADING_RATE_COMBINER,
    ) {
        // `larp-gpu` ignores the title's shading rate: every pixel is
        // shaded (`VK_KHR_fragment_shading_rate` would be the way).
        stub!("ID3D12GraphicsCommandList5::RSSetShadingRate")
    }
    fn RSSetShadingRateImage(&self, _shadingrateimage: windows_core::Ref<ID3D12Resource>) {
        stub!("ID3D12GraphicsCommandList5::RSSetShadingRateImage")
    }
}

impl ID3D12GraphicsCommandList6_Impl for List_Impl {
    fn DispatchMesh(&self, threadgroupcountx: u32, threadgroupcounty: u32, threadgroupcountz: u32) {
        self.dispatch_mesh(threadgroupcountx, threadgroupcounty, threadgroupcountz)
    }
}

impl ID3D12GraphicsCommandList7_Impl for List_Impl {
    fn Barrier(&self, numbarriergroups: u32, pbarriergroups: *const D3D12_BARRIER_GROUP) {
        self.barrier(numbarriergroups, pbarriergroups)
    }
}

impl ID3D12GraphicsCommandList8_Impl for List_Impl {
    fn OMSetFrontAndBackStencilRef(&self, frontstencilref: u32, backstencilref: u32) {
        self.draw_state(|d| {
            Ok(put(
                &mut d.stencil_reference,
                [frontstencilref, backstencilref],
            ))
        })
    }
}

impl ID3D12GraphicsCommandList9_Impl for List_Impl {
    fn RSSetDepthBias(&self, depthbias: f32, depthbiasclamp: f32, slopescaleddepthbias: f32) {
        // Drawn with by a pipeline made with `DYNAMIC_DEPTH_BIAS` until the
        // next `SetPipelineState` ([`crate::d3d12::draw`]).
        self.draw_state(|d| {
            Ok(put(
                &mut d.depth_bias,
                Some([depthbias, depthbiasclamp, slopescaleddepthbias]),
            ))
        })
    }
    fn IASetIndexBufferStripCutValue(&self, ibstripcutvalue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE) {
        self.draw_state(|d| Ok(put(&mut d.strip_cut, ibstripcutvalue)))
    }
}

impl ID3D12GraphicsCommandList10_Impl for List_Impl {
    fn SetProgram(&self, _pdesc: *const D3D12_SET_PROGRAM_DESC) {
        stub!("ID3D12GraphicsCommandList10::SetProgram")
    }
    fn DispatchGraph(&self, _pdesc: *const D3D12_DISPATCH_GRAPH_DESC) {
        stub!("ID3D12GraphicsCommandList10::DispatchGraph")
    }
}
