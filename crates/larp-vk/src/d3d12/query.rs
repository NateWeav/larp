//! `ID3D12QueryHeap` and the list and queue methods that write into
//! buffers by themselves: queries, `WriteBufferImmediate`, markers, and
//! `GetClockCalibration`.
//!
//! **Heaps.** A query heap is a `VkQueryPool`: occlusion heaps
//! (`OCCLUSION` and `BINARY_OCCLUSION` queries) an occlusion pool,
//! timestamp heaps a timestamp pool. Every query of a new heap is reset
//! from the CPU (`hostQueryReset`, required), so a query never ended is
//! known to be unavailable rather than uninitialised.
//!
//! **Reset before use.** Vulkan wants a query reset before each use
//! (`vkCmdBeginQuery`: VUID-vkCmdBeginQuery-None-00807, the query must be
//! unavailable), and D3D12 has no such step: a list may end the same
//! timestamp query every frame. So each `BeginQuery` (occlusion) and each
//! `EndQuery` (timestamp) records `vkCmdResetQueryPool` of its one query
//! just before it. A reset, like the copy `ResolveQueryData` records, may
//! not be inside a render pass instance (VUID-vkCmdResetQueryPool-renderpass,
//! VUID-vkCmdCopyQueryPoolResults-renderpass; so for `vkCmdUpdateBuffer`,
//! VUID-vkCmdUpdateBuffer-renderpass): **the graphics part, which begins
//! and ends rendering instances behind D3D12's back, must end the one it
//! has open before these record** (each method here records through
//! `List::record_open`, which ends it; markers and events alone are
//! recorded inside it, labels having no render-pass rule). The one
//! exception is a time stamp a list writes for the first time in its
//! recording while a scope is open: it is written inside the scope, and
//! its reset goes in the command buffer the submission runs just before the
//! list ([`QueryReset`], `crate::d3d12::layout::Preambles`), so time stamps
//! between draws (a profiler's) split nothing. Written again in the same
//! recording, it needs a reset between the writes, and ends the scope.
//!
//! **Resolving.** `ResolveQueryData` writes 64-bit values: sample counts,
//! 0 or 1 for binary occlusion, ticks for time stamps
//! (`vkCmdCopyQueryPoolResults` with `VK_QUERY_RESULT_64_BIT` and
//! `VK_QUERY_RESULT_WAIT_BIT`). Vulkan forbids copying a query that no
//! executed command made available (VUID-vkCmdCopyQueryPoolResults-None-08752),
//! and with the wait bit such a copy would wait forever; D3D12 leaves
//! resolving a query never ended undefined, and here it reads 0: a query
//! no list has ended since the heap was made is written as zeros. A query
//! ended in a list that is never executed and then resolved is the
//! title's error on D3D12 too; here the copy would wait for it.
//! Binary occlusion counts are made 0 or 1 by a small compute pass over
//! the resolved values (Vulkan's count is any nonzero number without
//! `occlusionQueryPrecise`, and a count with it), which leaves the list's
//! compute pipeline and push constants to be bound again
//! ([`crate::d3d12::bind::Binder::disturbed`]).
//!
//! **Markers.** `SetMarker`, `BeginEvent` and `EndEvent` on lists and
//! queues are `VK_EXT_debug_utils` labels, where the instance has it. An
//! `EndEvent` without a `BeginEvent` of the same list (or queue) is
//! dropped, and a list closes the events it left open: Vulkan wants every
//! label end matched on the queue it runs on
//! (VUID-vkCmdEndDebugUtilsLabelEXT-commandBuffer-01912).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, GUID, IUnknownImpl, Interface, Ref, implement};

use crate::d3d12::device::{Device, Device_Impl};
use crate::d3d12::draw::End;
use crate::d3d12::list::List;
use crate::d3d12::object::{Base, arg, check_out, device_child, hand_out, stub};
use crate::d3d12::queue::Queue;
use crate::d3d12::resource::Resource;

/// The compute pass that makes resolved counts 0 or 1, made the first
/// time a heap resolves binary occlusion.
struct Binary {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// `ID3D12QueryHeap`.
#[implement(ID3D12QueryHeap, Agile = false)]
pub struct QueryHeap {
    pub base: Base,
    pub device: ComObject<Device>,
    pub desc: D3D12_QUERY_HEAP_DESC,
    pub pool: vk::QueryPool,
    /// Per query: ended by a list recorded since the heap was made, so a
    /// copy of it waits for something that comes ([`resolve_runs`]).
    ended: Box<[AtomicBool]>,
    binary: OnceLock<Result<Binary, vk::Result>>,
}

crate::d3d12::abi::object!(QueryHeap, QueryHeap_Impl, interface1_id3d12queryheap: ID3D12QueryHeap_Vtbl {});

impl QueryHeap {
    pub fn new(
        device: &ComObject<Device>,
        desc: &D3D12_QUERY_HEAP_DESC,
    ) -> windows_core::Result<Self> {
        let kind = match desc.Type {
            D3D12_QUERY_HEAP_TYPE_OCCLUSION => vk::QueryType::OCCLUSION,
            D3D12_QUERY_HEAP_TYPE_TIMESTAMP => vk::QueryType::TIMESTAMP,
            // `CopyQueueTimestampQueriesSupported` is false
            // ([`crate::d3d12::features`]), for which D3D12 refuses it.
            D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP => return Err(E_INVALIDARG.into()),
            _ => return stub!("ID3D12Device::CreateQueryHeap of statistics"),
        };
        if desc.Count == 0 || desc.NodeMask > 1 {
            return Err(E_INVALIDARG.into());
        }
        let core = &device.core;
        let raw = core.vk.raw();
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(kind)
            .query_count(desc.Count);
        // SAFETY: a live device and a plain creation.
        let pool = unsafe { raw.create_query_pool(&info, None) }.map_err(|r| core.failed(r))?;
        // SAFETY: a new pool no command uses; `hostQueryReset` is enabled
        // (required, [`crate::Caps::missing`]).
        unsafe { raw.reset_query_pool(pool, 0, desc.Count) };
        let heap = Self {
            base: Base::default(),
            device: device.clone(),
            desc: D3D12_QUERY_HEAP_DESC {
                NodeMask: 1,
                ..*desc
            },
            pool,
            ended: (0..desc.Count).map(|_| AtomicBool::new(false)).collect(),
            binary: OnceLock::new(),
        };
        heap.base.show_as(
            &core.vk,
            vk::ObjectType::QUERY_POOL,
            vk::Handle::as_raw(pool),
        );
        Ok(heap)
    }

    fn occlusion(&self) -> bool {
        self.desc.Type == D3D12_QUERY_HEAP_TYPE_OCCLUSION
    }

    /// The binary occlusion pass, made on first use.
    fn binary(&self) -> Result<&Binary, vk::Result> {
        self.binary
            .get_or_init(|| make_binary(self.device.core.vk.raw()))
            .as_ref()
            .map_err(|&r| r)
    }
}

impl Drop for QueryHeap {
    fn drop(&mut self) {
        let private = self.base.take();
        let pool = self.pool;
        let binary = self.binary.take().and_then(Result::ok);
        self.device.core.retire(move |device| {
            // SAFETY: nothing submitted uses them any more.
            unsafe {
                device.destroy_query_pool(pool, None);
                if let Some(b) = binary {
                    device.destroy_pipeline(b.pipeline, None);
                    device.destroy_pipeline_layout(b.layout, None);
                }
            }
            drop(private);
        });
    }
}

device_child!(QueryHeap_Impl);

impl ID3D12Pageable_Impl for QueryHeap_Impl {}

impl ID3D12QueryHeap_Impl for QueryHeap_Impl {}

impl Device_Impl {
    /// `ID3D12Device::CreateQueryHeap`.
    pub(crate) fn create_query_heap(
        &self,
        desc: *const D3D12_QUERY_HEAP_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        check_out(riid, out)?;
        let heap: ID3D12QueryHeap = QueryHeap::new(&self.to_object(), desc)?
            .into_com()
            .into_interface();
        hand_out(&heap, riid, out)
    }
}

/// A run of queries of a resolve: `n` from `first`, copied where ended,
/// zeroed where not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub first: u32,
    pub n: u32,
    pub ended: bool,
}

/// `first..first + n` split into runs of queries ended and not.
pub fn resolve_runs(ended: impl Fn(u32) -> bool, first: u32, n: u32) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for q in first..first + n {
        let e = ended(q);
        match runs.last_mut() {
            Some(r) if r.ended == e => r.n += 1,
            _ => runs.push(Run {
                first: q,
                n: 1,
                ended: e,
            }),
        }
    }
    runs
}

/// What a list keeps of its queries and labels while recording (in the
/// list's recording state, [`crate::d3d12::list`]).
#[derive(Default)]
pub struct ListQueryState {
    /// The occlusion query begun and not ended: Vulkan has one active
    /// query of a type at a time (VUID-vkCmdBeginQuery-queryPool-01922),
    /// and none at the end of a command buffer.
    open: Option<(vk::QueryPool, u32)>,
    /// Labels begun and not ended in this recording.
    labels: u32,
    /// The time stamp queries this recording wrote, by pool and index.
    stamped: std::collections::HashSet<(vk::QueryPool, u32)>,
    /// Those of them written inside a rendering scope, without a reset of
    /// their own: reset ahead of the list where it is submitted
    /// ([`QueryReset`]).
    resets: Vec<QueryReset>,
}

/// A time stamp query a list writes inside a rendering scope, where no
/// reset may be recorded (VUID-vkCmdResetQueryPool-renderpass): the
/// submission resets it in the command buffer it runs just before the
/// list (`crate::d3d12::layout::Preambles`). A reset orders itself after
/// every earlier command of the queue on that query and before every later
/// one (`vkCmdResetQueryPool`'s synchronization scopes), so a list run
/// again resets it again, after the copies of the earlier run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueryReset {
    pub pool: vk::QueryPool,
    pub index: u32,
}

/// How a time stamp is recorded: inside the open scope with its reset
/// ahead of the list (the first write of the query in the recording while
/// a scope is open), or outside any scope with a reset just before it
/// (any other: Vulkan wants the query reset between two writes).
pub fn stamp_inside(scope_open: bool, written_before: bool) -> bool {
    scope_open && !written_before
}

/// Records the resets `resets` (from the lists' [`ListQueryState`]), each
/// run of consecutive indices of one pool as one command.
///
/// # Safety
/// `command` is recording outside a rendering scope; the pools are live.
pub unsafe fn record_resets(
    device: &ash::Device,
    command: vk::CommandBuffer,
    resets: &[QueryReset],
) {
    let mut sorted = resets.to_vec();
    sorted.sort_by_key(|r| (vk::Handle::as_raw(r.pool), r.index));
    sorted.dedup();
    let mut i = 0;
    while i < sorted.len() {
        let first = sorted[i];
        let mut n = 1;
        while i + n < sorted.len()
            && sorted[i + n].pool == first.pool
            && sorted[i + n].index == first.index + n as u32
        {
            n += 1;
        }
        // SAFETY: the caller's word.
        unsafe { device.cmd_reset_query_pool(command, first.pool, first.index, n as u32) };
        i += n;
    }
}

impl ListQueryState {
    /// The resets the closed recording needs ahead of it ([`QueryReset`]).
    pub fn resets(&self) -> Arc<[QueryReset]> {
        self.resets.as_slice().into()
    }

    /// Before the recording ends (`Close`): the occlusion query left open
    /// ended (D3D12 calls it an error; Vulkan forbids it outright), the
    /// labels left open ended.
    pub fn close(&mut self, vk: &crate::Device, command: vk::CommandBuffer) {
        let s = self;
        if let Some((pool, index)) = s.open.take() {
            tracing::error!("d3d12 on vulkan: a list closed with an occlusion query begun; ended");
            // SAFETY: recording; the query is active in this buffer.
            unsafe { vk.raw().cmd_end_query(command, pool, index) };
        }
        if let Some(utils) = vk.debug_utils() {
            for _ in 0..std::mem::take(&mut s.labels) {
                // SAFETY: recording; a label this buffer began.
                unsafe { utils.cmd_end_debug_utils_label(command) };
            }
        }
    }
}

/// The text of a PIX marker as D3D12 passes it: `metadata` 0 is UTF-16
/// (`PIX_EVENT_UNICODE_VERSION`), 1 ANSI, anything else PIX's own
/// encoding, which is not read.
pub fn marker_text(metadata: u32, data: &[u8]) -> String {
    match metadata {
        0 => {
            let wide: Vec<u16> = data
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .take_while(|&c| c != 0)
                .collect();
            String::from_utf16_lossy(&wide)
        }
        1 => {
            let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
            String::from_utf8_lossy(&data[..end]).into_owned()
        }
        _ => "PIX event".to_owned(),
    }
}

fn label(text: &str) -> std::ffi::CString {
    std::ffi::CString::new(text.replace('\0', " ")).unwrap_or_default()
}

/// The marker's bytes, `size` of them at `data`.
fn marker_bytes<'a>(data: *const core::ffi::c_void, size: u32) -> &'a [u8] {
    if data.is_null() || size == 0 {
        return &[];
    }
    // SAFETY: the caller of the D3D12 method passes `size` bytes.
    unsafe { std::slice::from_raw_parts(data.cast(), size as usize) }
}

/// The query heap `heap` is, where it is one of ours.
fn heap_of<'a>(heap: &'a Ref<'_, ID3D12QueryHeap>) -> Option<&'a QueryHeap> {
    let h = heap.as_ref()?.cast_object_ref::<QueryHeap>().ok()?;
    Some(&**h)
}

impl List {
    /// `BeginQuery`: an occlusion query of a direct list; any other is
    /// refused, as on D3D12 (time stamps are only ended).
    pub(crate) fn begin_query(
        &self,
        heap: Ref<ID3D12QueryHeap>,
        kind: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        let Some(heap) = heap_of(&heap) else {
            return self.fail(E_INVALIDARG);
        };
        let binary = match kind {
            D3D12_QUERY_TYPE_OCCLUSION => false,
            D3D12_QUERY_TYPE_BINARY_OCCLUSION => true,
            _ => return self.fail(E_INVALIDARG),
        };
        if !heap.occlusion()
            || index >= heap.desc.Count
            || self.kind != D3D12_COMMAND_LIST_TYPE_DIRECT
        {
            return self.fail(E_INVALIDARG);
        }
        let vk = &self.device.core.vk;
        let precise = !binary && vk.caps().occlusion_query_precise;
        let mut refused = false;
        self.record_open(End::Query, |o| {
            let (device, command, s) = (o.device, o.command, &mut *o.queries);
            if s.open.is_some() {
                refused = true;
                return;
            }
            let flags = if precise {
                vk::QueryControlFlags::PRECISE
            } else {
                vk::QueryControlFlags::empty()
            };
            // SAFETY: recording outside a rendering instance (the module's
            // notes); the query is this heap's.
            unsafe {
                device.cmd_reset_query_pool(command, heap.pool, index, 1);
                device.cmd_begin_query(command, heap.pool, index, flags);
            }
            s.open = Some((heap.pool, index));
        });
        if refused {
            tracing::error!(
                "d3d12 on vulkan: BeginQuery with an occlusion query open on the list: dropped"
            );
            self.fail(E_INVALIDARG);
        }
    }

    /// `EndQuery`: an occlusion query begun on this list ends; a time
    /// stamp is written (reset first) once the work before it is done.
    pub(crate) fn end_query(&self, heap: Ref<ID3D12QueryHeap>, kind: D3D12_QUERY_TYPE, index: u32) {
        let Some(heap) = heap_of(&heap) else {
            return self.fail(E_INVALIDARG);
        };
        if index >= heap.desc.Count {
            return self.fail(E_INVALIDARG);
        }
        let core = &self.device.core;
        let mut ok = true;
        match kind {
            D3D12_QUERY_TYPE_OCCLUSION | D3D12_QUERY_TYPE_BINARY_OCCLUSION if heap.occlusion() => {
                self.record_open(End::Query, |o| {
                    let (device, command, s) = (o.device, o.command, &mut *o.queries);
                    if s.open != Some((heap.pool, index)) {
                        ok = false;
                        return;
                    }
                    s.open = None;
                    // SAFETY: recording; the query is active in this buffer.
                    unsafe { device.cmd_end_query(command, heap.pool, index) };
                });
            }
            D3D12_QUERY_TYPE_TIMESTAMP if !heap.occlusion() => {
                self.with_open(|o| {
                    let family = o.pool.family;
                    let writes = core
                        .vk
                        .queues()
                        .iter()
                        .any(|q| q.family == family && q.timestamp_bits > 0);
                    if !o.pool.graphics || !writes {
                        // A copy queue: no resets there (the module's
                        // notes), and D3D12 says so (`OPTIONS3`).
                        ok = false;
                        return;
                    }
                    let key = (heap.pool, index);
                    let first = o.queries.stamped.insert(key);
                    if stamp_inside(o.scopes.is_open(), !first) {
                        // Inside the scope, its reset ahead of the list:
                        // a time stamp between draws splits nothing.
                        o.queries.resets.push(QueryReset {
                            pool: heap.pool,
                            index,
                        });
                        o.scopes.kept(End::Query);
                        // SAFETY: recording; a time stamp may be written
                        // inside a rendering instance (no multiview here);
                        // the query is reset before the list runs.
                        unsafe {
                            o.device.cmd_write_timestamp2(
                                o.command,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                heap.pool,
                                index,
                            )
                        };
                        return;
                    }
                    o.end_scope(End::Query);
                    if o.crumbs.is_some()
                        && let Some(what) = crate::d3d12::list::crumb_name(End::Query)
                    {
                        o.mark(what, None);
                    }
                    // SAFETY: recording outside a rendering instance; the
                    // query is this heap's.
                    unsafe {
                        o.device
                            .cmd_reset_query_pool(o.command, heap.pool, index, 1);
                        o.device.cmd_write_timestamp2(
                            o.command,
                            vk::PipelineStageFlags2::ALL_COMMANDS,
                            heap.pool,
                            index,
                        );
                    }
                });
            }
            _ => ok = false,
        }
        if ok {
            heap.ended[index as usize].store(true, Ordering::Release);
        } else {
            tracing::error!(
                kind = kind.0,
                "d3d12 on vulkan: EndQuery of a query not begun here, of another type, or on a copy list: dropped"
            );
            self.fail(E_INVALIDARG);
        }
    }

    /// `ResolveQueryData`: `count` queries from `start` as 64-bit values
    /// into `buffer` at `offset` (a multiple of 8).
    pub(crate) fn resolve_query_data(
        &self,
        heap: Ref<ID3D12QueryHeap>,
        kind: D3D12_QUERY_TYPE,
        start: u32,
        count: u32,
        buffer: Ref<ID3D12Resource>,
        offset: u64,
    ) {
        let (Some(heap), Some(dst)) = (heap_of(&heap), buffer_of(&buffer)) else {
            return self.fail(E_INVALIDARG);
        };
        let binary = kind == D3D12_QUERY_TYPE_BINARY_OCCLUSION;
        let fits = match kind {
            D3D12_QUERY_TYPE_OCCLUSION | D3D12_QUERY_TYPE_BINARY_OCCLUSION => heap.occlusion(),
            D3D12_QUERY_TYPE_TIMESTAMP => !heap.occlusion(),
            _ => false,
        };
        let end = u64::from(start) + u64::from(count);
        let bytes = u64::from(count) * 8;
        if !fits
            || end > u64::from(heap.desc.Count)
            || !offset.is_multiple_of(8)
            || dst.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || offset.saturating_add(bytes) > dst.desc.Width
        {
            return self.fail(E_INVALIDARG);
        }
        if count == 0 {
            return;
        }
        let binary_pass = if binary {
            match heap.binary() {
                Ok(b) => Some(b),
                Err(r) => return self.fail(self.device.core.failed(r)),
            }
        } else {
            None
        };
        let runs = resolve_runs(
            |q| heap.ended[q as usize].load(Ordering::Acquire),
            start,
            count,
        );
        let mut refused = false;
        self.record_open(End::Query, |o| {
            let (device, command, pool) = (o.device, o.command, o.pool);
            if !pool.graphics {
                // VUID-vkCmdCopyQueryPoolResults-commandBuffer-cmdpool.
                refused = true;
                return;
            }
            for r in &runs {
                let at = offset + u64::from(r.first - start) * 8;
                let size = u64::from(r.n) * 8;
                // SAFETY: recording outside a rendering instance; the
                // range is inside the buffer and the heap (checked above).
                unsafe {
                    if r.ended {
                        device.cmd_copy_query_pool_results(
                            command,
                            heap.pool,
                            r.first,
                            r.n,
                            dst.buffer,
                            at,
                            8,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        );
                    } else {
                        device.cmd_fill_buffer(command, dst.buffer, at, size, 0);
                    }
                }
            }
            if let Some(b) = binary_pass {
                // The pass binds a compute pipeline and pushes constants
                // of its own: the list's are bound again at its next
                // dispatch and draw.
                o.binder.disturbed();
                // SAFETY: recording; the copies above are made visible to
                // the pass, the pass's writes to all that follows.
                unsafe { binary_to_bits(device, command, b, dst.address + offset, count) };
            }
        });
        if refused {
            tracing::error!("d3d12 on vulkan: ResolveQueryData on a copy list: dropped");
            self.fail(E_INVALIDARG);
        }
    }

    /// `WriteBufferImmediate`: each value at its address, as a copy would
    /// write it, or (with `MARKER_IN` and `MARKER_OUT`) when the work
    /// before starts or ends (`VK_AMD_buffer_marker`, else after a
    /// barrier from all work before).
    pub(crate) fn write_buffer_immediate(
        &self,
        count: u32,
        params: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) {
        if count == 0 || params.is_null() {
            return;
        }
        // SAFETY: the caller passes `count` parameters, and `count` modes
        // or none.
        let params = unsafe { std::slice::from_raw_parts(params, count as usize) };
        let modes = (!modes.is_null())
            // SAFETY: as above.
            .then(|| unsafe { std::slice::from_raw_parts(modes, count as usize) });
        let vk = self.device.core.vk.clone();
        let mut targets = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let mode = modes.map_or(D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT, |m| m[i]);
            match addresses::find(&vk, p.Dest, 4) {
                Some((buffer, at)) if p.Dest.is_multiple_of(4) => {
                    targets.push((buffer, at, p.Value, mode))
                }
                _ => return self.fail(E_INVALIDARG),
            }
        }
        self.record(End::Copy, |device, command, _| {
            for &(buffer, at, value, mode) in &targets {
                let stage = match mode {
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN => {
                        Some(vk::PipelineStageFlags::TOP_OF_PIPE)
                    }
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT => {
                        Some(vk::PipelineStageFlags::BOTTOM_OF_PIPE)
                    }
                    _ => None,
                };
                // SAFETY: recording outside a rendering instance; the
                // address is inside the buffer, 4-aligned.
                unsafe {
                    match (stage, vk.buffer_marker()) {
                        (Some(stage), Some(marker)) => {
                            marker.cmd_write_buffer_marker(command, stage, buffer, at, value)
                        }
                        (stage, _) => {
                            if stage == Some(vk::PipelineStageFlags::BOTTOM_OF_PIPE) {
                                // After everything before has run.
                                let barrier = [vk::MemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                                device.cmd_pipeline_barrier2(
                                    command,
                                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                                );
                            }
                            device.cmd_update_buffer(command, buffer, at, &value.to_le_bytes());
                        }
                    }
                }
            }
        });
    }

    /// `SetMarker`: a label in the command buffer.
    pub(crate) fn set_marker(&self, metadata: u32, data: *const core::ffi::c_void, size: u32) {
        let utils = self.device.core.vk.debug_utils();
        if utils.is_none() && self.device.core.crumbs.is_none() {
            return;
        }
        let plain = marker_text(metadata, marker_bytes(data, size));
        let text = label(&plain);
        // Labels may be recorded inside a rendering scope (no command of
        // `VK_EXT_debug_utils` has a render-pass rule): one open stays.
        self.with_open(|o| {
            // The breadcrumbs name the commands after it by it.
            if let Some(r) = o.crumbs.as_mut() {
                r.text(plain);
            }
            let Some(utils) = utils else { return };
            o.scopes.kept(End::Marker);
            let info = vk::DebugUtilsLabelEXT::default().label_name(&text);
            // SAFETY: recording; the label lives across the call.
            unsafe { utils.cmd_insert_debug_utils_label(o.command, &info) };
        });
    }

    /// `BeginEvent`: a label begun in the command buffer.
    pub(crate) fn begin_event(&self, metadata: u32, data: *const core::ffi::c_void, size: u32) {
        let utils = self.device.core.vk.debug_utils();
        if utils.is_none() && self.device.core.crumbs.is_none() {
            return;
        }
        let plain = marker_text(metadata, marker_bytes(data, size));
        let text = label(&plain);
        // A label begun in a scope may end outside it, and the other way
        // round: VUID-vkCmdEndDebugUtilsLabelEXT-commandBuffer-01912 asks
        // only for a label begun before on the queue.
        self.with_open(|o| {
            if let Some(r) = o.crumbs.as_mut() {
                r.text(plain);
            }
            let Some(utils) = utils else { return };
            o.scopes.kept(End::Marker);
            let info = vk::DebugUtilsLabelEXT::default().label_name(&text);
            // SAFETY: recording; the label lives across the call.
            unsafe { utils.cmd_begin_debug_utils_label(o.command, &info) };
            o.queries.labels += 1;
        });
    }

    /// `EndEvent`: the label this list began last ends; nothing without one.
    pub(crate) fn end_event(&self) {
        let Some(utils) = self.device.core.vk.debug_utils() else {
            return;
        };
        self.with_open(|o| {
            if o.queries.labels == 0 {
                return;
            }
            o.scopes.kept(End::Marker);
            o.queries.labels -= 1;
            // SAFETY: recording; a label this buffer began.
            unsafe { utils.cmd_end_debug_utils_label(o.command) };
        });
    }
}

/// The buffer `resource` is, where it is one of ours.
fn buffer_of<'a>(resource: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = resource.as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

/// Labels begun on each Vulkan queue and not ended (D3D12 queues share
/// Vulkan queues).
static QUEUE_LABELS: Mutex<Vec<(vk::Queue, u32)>> = Mutex::new(Vec::new());

impl Queue {
    fn label(&self, how: impl FnOnce(&ash::ext::debug_utils::Device, vk::Queue, &mut u32)) {
        let core = &self.device.core;
        let Some(utils) = core.vk.debug_utils() else {
            return;
        };
        core.vk.queues()[core.slots[self.slot].queue].with(|queue| {
            let mut labels = QUEUE_LABELS.lock().unwrap_or_else(|e| e.into_inner());
            let at = match labels.iter().position(|(q, _)| *q == queue) {
                Some(at) => at,
                None => {
                    labels.push((queue, 0));
                    labels.len() - 1
                }
            };
            how(utils, queue, &mut labels[at].1);
        });
    }

    /// `ID3D12CommandQueue::SetMarker`.
    pub(crate) fn set_marker(&self, metadata: u32, data: *const core::ffi::c_void, size: u32) {
        let text = label(&marker_text(metadata, marker_bytes(data, size)));
        self.label(|utils, queue, _| {
            let info = vk::DebugUtilsLabelEXT::default().label_name(&text);
            // SAFETY: the queue is held; the label lives across the call.
            unsafe { utils.queue_insert_debug_utils_label(queue, &info) };
        });
    }

    /// `ID3D12CommandQueue::BeginEvent`.
    pub(crate) fn begin_event(&self, metadata: u32, data: *const core::ffi::c_void, size: u32) {
        let text = label(&marker_text(metadata, marker_bytes(data, size)));
        self.label(|utils, queue, depth| {
            let info = vk::DebugUtilsLabelEXT::default().label_name(&text);
            // SAFETY: as above.
            unsafe { utils.queue_begin_debug_utils_label(queue, &info) };
            *depth += 1;
        });
    }

    /// `ID3D12CommandQueue::EndEvent`: nothing where no label is open on
    /// the queue (VUID-vkQueueEndDebugUtilsLabelEXT-None-01911).
    pub(crate) fn end_event(&self) {
        self.label(|utils, queue, depth| {
            if *depth == 0 {
                return;
            }
            *depth -= 1;
            // SAFETY: the queue is held; a label is open on it.
            unsafe { utils.queue_end_debug_utils_label(queue) };
        });
    }

    /// `GetClockCalibration`: the queue's time stamp and the CPU's
    /// performance counter at one moment (`VK_KHR_calibrated_timestamps`).
    /// `E_FAIL` without the extension or for a queue without time stamps.
    pub(crate) fn get_clock_calibration(
        &self,
        gpu: *mut u64,
        cpu: *mut u64,
    ) -> windows_core::Result<()> {
        if gpu.is_null() || cpu.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let core = &self.device.core;
        let queue = &core.vk.queues()[core.slots[self.slot].queue];
        if queue.timestamp_bits == 0 {
            return Err(E_FAIL.into());
        }
        let (g, c, _) = core
            .vk
            .calibrate()
            .ok_or(E_FAIL)?
            .map_err(|r| core.failed(r))?;
        // SAFETY: the caller's two outputs, checked above.
        unsafe {
            *gpu = g;
            *cpu = c;
        }
        Ok(())
    }
}

/// Where each buffer's GPU addresses are, per Vulkan device: what
/// `WriteBufferImmediate`, which names an address, writes through.
/// Buffers note themselves when made and forget themselves when let go
/// (`crate::d3d12::resource`).
pub mod addresses {
    use super::*;

    type Ranges = BTreeMap<u64, Vec<(u64, vk::Buffer)>>;

    static ALL: Mutex<Option<HashMap<u64, Ranges>>> = Mutex::new(None);

    /// Raised each time a buffer is forgotten: a lookup kept by someone
    /// (a list's draws keep theirs) is good while it has not moved.
    static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// The registry's generation ([`GENERATION`]).
    pub fn generation() -> u64 {
        GENERATION.load(std::sync::atomic::Ordering::Acquire)
    }

    fn with<T>(f: impl FnOnce(&mut HashMap<u64, Ranges>) -> T) -> T {
        let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        f(all.get_or_insert_with(HashMap::new))
    }

    fn key(vk: &crate::Device) -> u64 {
        vk::Handle::as_raw(vk.raw().handle())
    }

    /// `buffer` is at `address`, `size` bytes.
    pub fn note(vk: &crate::Device, address: u64, size: u64, buffer: vk::Buffer) {
        note_in(key(vk), address, size, buffer);
    }

    fn note_in(device: u64, address: u64, size: u64, buffer: vk::Buffer) {
        if address == 0 {
            return;
        }
        with(|all| {
            all.entry(device)
                .or_default()
                .entry(address)
                .or_default()
                .push((address.saturating_add(size), buffer))
        });
    }

    /// `buffer` is let go.
    pub fn forget(vk: &crate::Device, address: u64, buffer: vk::Buffer) {
        forget_in(key(vk), address, buffer);
    }

    fn forget_in(device: u64, address: u64, buffer: vk::Buffer) {
        with(|all| {
            if let Some(ranges) = all.get_mut(&device)
                && let Some(list) = ranges.get_mut(&address)
            {
                list.retain(|&(_, b)| b != buffer);
                if list.is_empty() {
                    ranges.remove(&address);
                }
            }
            // After the buffer is out, and under the lock a finder takes:
            // one that read the generation before this found the buffer
            // and drops it at its next look; one that reads it after no
            // longer finds the buffer. (Raised before the removal, a
            // finder between the two kept a destroyed buffer under the
            // new generation, to be bound when its address was given
            // again to another buffer.)
            GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        });
    }

    /// Every buffer whose range holds `address`, with where it starts and
    /// ends: buffers placed at one offset of a heap share an address.
    pub fn holding(vk: &crate::Device, address: u64) -> Vec<(vk::Buffer, u64, u64)> {
        with(|all| {
            let Some(ranges) = all.get(&key(vk)) else {
                return Vec::new();
            };
            ranges
                .range(..=address)
                .flat_map(|(&start, list)| {
                    list.iter()
                        .filter(move |&&(stop, _)| stop > address)
                        .map(move |&(stop, b)| (b, start, stop))
                })
                .collect()
        })
    }

    /// The buffer holding `len` bytes at `address`, and the offset there.
    pub fn find(vk: &crate::Device, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
        let end = address.checked_add(len)?;
        with(|all| {
            let ranges = all.get(&key(vk))?;
            ranges.range(..=address).rev().find_map(|(&start, list)| {
                list.iter()
                    .find(|&&(stop, _)| stop >= end)
                    .map(|&(_, b)| (b, address - start))
            })
        })
    }

    /// The buffer holding the byte at `address`, the offset there and the
    /// bytes from there to its end: what a vertex or index buffer view may
    /// read, which D3D12 bounds by the view's size and the buffer's. Of two
    /// buffers holding it (aliases in one heap), the one reaching farthest.
    pub fn find_rest(vk: &crate::Device, address: u64) -> Option<(vk::Buffer, u64, u64)> {
        find_rest_in(key(vk), address)
    }

    fn find_rest_in(device: u64, address: u64) -> Option<(vk::Buffer, u64, u64)> {
        with(|all| {
            let ranges = all.get(&device)?;
            ranges.range(..=address).rev().find_map(|(&start, list)| {
                list.iter()
                    .filter(|&&(stop, _)| stop > address)
                    .max_by_key(|&&(stop, _)| stop)
                    .map(|&(stop, b)| (b, address - start, stop - address))
            })
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ash::vk::Handle;

        /// A lookup is kept under the generation read before it
        /// (`draw::Bound::find`). A buffer let go while a finder holds
        /// the table must leave the generation that finder read behind:
        /// raised before the removal, a finder reading it between the two
        /// keeps the buffer under the new generation, and binds it after
        /// it is destroyed.
        #[test]
        fn a_buffer_found_while_it_is_let_go_leaves_the_generation_the_finder_read() {
            // A device of its own, so other tests' buffers stay apart.
            let device = 0x5eed_0000_0000_0001;
            let buffer = vk::Buffer::from_raw(0x4242);
            let address = 0x10_0000;
            note_in(device, address, 256, buffer);
            // A finder holds the table; the buffer is let go meanwhile.
            let table = ALL.lock().unwrap_or_else(|e| e.into_inner());
            let forget = std::thread::spawn(move || forget_in(device, address, buffer));
            std::thread::sleep(std::time::Duration::from_millis(200));
            let read = generation();
            let found = table
                .as_ref()
                .and_then(|all| all.get(&device))
                .and_then(|r| r.get(&address))
                .is_some_and(|l| l.iter().any(|&(_, b)| b == buffer));
            assert!(found, "the finder finds the buffer, not yet removed");
            drop(table);
            forget.join().expect("the forget");
            assert!(
                find_rest_in(device, address).is_none(),
                "the buffer is gone"
            );
            assert_ne!(
                generation(),
                read,
                "a lookup kept under the generation read before it holds a buffer let go"
            );
        }
    }
}

// ---------------------------------------------------------------------
// The binary occlusion pass.

/// The push constants of [`binary_shader`]: the address of the values,
/// then how many.
const BINARY_PUSH: u32 = 16;
/// Its work group: 64 values.
const BINARY_GROUP: u32 = 64;

/// A compute shader making each of `count` 64-bit values at `data` 1
/// where it is not 0, SPIR-V 1.6 (as glslang makes of):
///
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(buffer_reference, std430, buffer_reference_align = 8)
///     buffer Words { uvec2 v[]; };
/// layout(push_constant) uniform P { Words data; uint count; } p;
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     if (i < p.count) {
///         uvec2 x = p.data.v[i];
///         p.data.v[i] = uvec2((x.x | x.y) != 0u ? 1u : 0u, 0u);
///     }
/// }
/// ```
pub fn binary_shader() -> Vec<u32> {
    let mut w = vec![larp_bind::SPIRV_MAGIC, 0x0001_0600, 0, 43, 0];
    let mut op = |code: u32, operands: &[u32]| {
        w.push(((operands.len() as u32 + 1) << 16) | code);
        w.extend_from_slice(operands);
    };
    // Capabilities: Shader, PhysicalStorageBufferAddresses.
    op(17, &[1]);
    op(17, &[5347]);
    // OpMemoryModel PhysicalStorageBuffer64 GLSL450.
    op(14, &[5348, 1]);
    // OpEntryPoint GLCompute %1 "main" %7 %16 (every global it uses).
    op(15, &[5, 1, 0x6e69_616d, 0, 7, 16]);
    // OpExecutionMode %1 LocalSize 64 1 1.
    op(16, &[1, 17, BINARY_GROUP, 1, 1]);
    // Decorations: %7 BuiltIn GlobalInvocationId; %10 (P) Block, members
    // at 0 and 8; %12 ArrayStride 8; %13 (Words) Block, member at 0.
    op(71, &[7, 11, 28]);
    op(71, &[10, 2]);
    op(72, &[10, 0, 35, 0]);
    op(72, &[10, 1, 35, 8]);
    op(71, &[12, 6, 8]);
    op(71, &[13, 2]);
    op(72, &[13, 0, 35, 0]);
    // Types, constants and variables.
    op(19, &[2]); // %2 void
    op(33, &[3, 2]); // %3 fn void
    op(21, &[4, 32, 0]); // %4 uint
    op(23, &[5, 4, 3]); // %5 uvec3
    op(32, &[6, 1, 5]); // %6 Input uvec3*
    op(59, &[6, 7, 1]); // %7 gl_GlobalInvocationID
    op(43, &[4, 8, 0]); // %8 0u
    op(32, &[9, 1, 4]); // %9 Input uint*
    op(39, &[14, 5349]); // forward %14 PhysicalStorageBuffer
    op(30, &[10, 14, 4]); // %10 P { Words*, uint }
    op(23, &[11, 4, 2]); // %11 uvec2
    op(29, &[12, 11]); // %12 uvec2[]
    op(30, &[13, 12]); // %13 Words
    op(32, &[14, 5349, 13]); // %14 PhysicalStorageBuffer Words*
    op(32, &[15, 9, 10]); // %15 PushConstant P*
    op(59, &[15, 16, 9]); // %16 p
    op(21, &[17, 32, 1]); // %17 int
    op(43, &[17, 18, 1]); // %18 1
    op(32, &[19, 9, 4]); // %19 PushConstant uint*
    op(20, &[20]); // %20 bool
    op(43, &[17, 21, 0]); // %21 0
    op(32, &[22, 9, 14]); // %22 PushConstant Words**
    op(32, &[23, 5349, 11]); // %23 PhysicalStorageBuffer uvec2*
    op(43, &[4, 24, 1]); // %24 1u
    // main.
    op(54, &[2, 1, 0, 3]);
    op(248, &[25]);
    op(65, &[9, 26, 7, 8]); // &gid.x
    op(61, &[4, 27, 26]); // i
    op(65, &[19, 28, 16, 18]); // &p.count
    op(61, &[4, 29, 28]);
    op(176, &[20, 30, 27, 29]); // i < count
    op(247, &[32, 0]);
    op(250, &[30, 31, 32]);
    op(248, &[31]);
    op(65, &[22, 33, 16, 21]); // &p.data
    op(61, &[14, 34, 33]);
    op(65, &[23, 35, 34, 21, 27]); // &data.v[i]
    op(61, &[11, 36, 35, 2, 8]); // Aligned 8
    op(81, &[4, 37, 36, 0]);
    op(81, &[4, 38, 36, 1]);
    op(197, &[4, 39, 37, 38]); // x.x | x.y
    op(171, &[20, 40, 39, 8]); // != 0
    op(169, &[4, 41, 40, 24, 8]); // ? 1 : 0
    op(80, &[11, 42, 41, 8]); // uvec2(.., 0)
    op(62, &[35, 42, 2, 8]); // store, Aligned 8
    op(249, &[32]);
    op(248, &[32]);
    op(253, &[]);
    op(56, &[]);
    w
}

fn make_binary(device: &ash::Device) -> Result<Binary, vk::Result> {
    let words = binary_shader();
    let range = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: BINARY_PUSH,
    }];
    // SAFETY: a live device; each object made here is destroyed on the
    // way out where a later step fails, and the module once used.
    unsafe {
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
            None,
        )?;
        let module = match device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        {
            Ok(m) => m,
            Err(r) => {
                device.destroy_pipeline_layout(layout, None);
                return Err(r);
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let made = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        device.destroy_shader_module(module, None);
        match made {
            Ok(p) => Ok(Binary {
                layout,
                pipeline: p[0],
            }),
            Err((_, r)) => {
                device.destroy_pipeline_layout(layout, None);
                Err(r)
            }
        }
    }
}

/// Records the binary pass over `count` values at `address`, between a
/// barrier from the copies before and one to all work after.
///
/// # Safety
/// `command` is recording outside a rendering instance on a queue of
/// compute; `address` holds `count` values of a buffer alive until the
/// work runs.
unsafe fn binary_to_bits(
    device: &ash::Device,
    command: vk::CommandBuffer,
    b: &Binary,
    address: u64,
    count: u32,
) {
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        )];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    let mut push = [0u8; BINARY_PUSH as usize];
    push[..8].copy_from_slice(&address.to_le_bytes());
    push[8..12].copy_from_slice(&count.to_le_bytes());
    // SAFETY: the caller's word; the pipeline and layout are the heap's,
    // alive while it is.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&before),
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, b.pipeline);
        device.cmd_push_constants(command, b.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        device.cmd_dispatch(command, count.div_ceil(BINARY_GROUP), 1, 1);
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&after),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resolve_copies_runs_of_ended_queries_and_zeroes_the_rest() {
        let ended = |q: u32| matches!(q, 2..=4 | 7);
        assert_eq!(
            resolve_runs(ended, 1, 8),
            [
                Run {
                    first: 1,
                    n: 1,
                    ended: false
                },
                Run {
                    first: 2,
                    n: 3,
                    ended: true
                },
                Run {
                    first: 5,
                    n: 2,
                    ended: false
                },
                Run {
                    first: 7,
                    n: 1,
                    ended: true
                },
                Run {
                    first: 8,
                    n: 1,
                    ended: false
                },
            ]
        );
        assert!(resolve_runs(ended, 0, 0).is_empty());
    }

    #[test]
    fn marker_text_reads_wide_and_narrow_strings_and_names_pix_blobs() {
        let wide: Vec<u8> = "draw\0".encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(marker_text(0, &wide), "draw");
        assert_eq!(marker_text(1, b"copy\0junk"), "copy");
        assert_eq!(marker_text(2, &[1, 2, 3]), "PIX event");
        assert_eq!(marker_text(0, &[]), "");
    }

    /// The pass on real values: each nonzero count becomes 1, zero stays
    /// 0, and nothing past `count` is touched. Run on this machine's card
    /// with validation where installed (the layer checks the module too);
    /// skipped without a device.
    #[test]
    fn the_binary_pass_makes_each_count_zero_or_one() {
        let validation = crate::Instance::new(true).is_ok();
        let options = crate::d3d12::Options {
            validation,
            ..Default::default()
        };
        let device = match crate::d3d12::create_device(&options) {
            Ok(d) => d,
            Err(e) => return eprintln!("skipped: {e:#}"),
        };
        let values: [u64; 6] = [0, 1, 5, 1 << 40, u64::MAX, 9];
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 48,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let before = crate::instance::validation_errors();
        // SAFETY: plain D3D12 calls on live objects; the buffer is mapped
        // for its life and read once the work has run.
        unsafe {
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .unwrap();
            let buffer = buffer.unwrap();
            let mut p = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut p)).unwrap();
            let p = p.cast::<u64>();
            std::ptr::copy_nonoverlapping(values.as_ptr(), p, values.len());
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .unwrap();
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let ours = list.cast_object_ref::<List>().unwrap();
            let vk = ours.device.core.vk.clone();
            let binary = make_binary(vk.raw()).unwrap();
            let address = buffer.GetGPUVirtualAddress();
            // The first five; the sixth is left as it is.
            ours.record(End::Foreign, |d, command, _| {
                binary_to_bits(d, command, &binary, address, 5)
            });
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            let got = std::slice::from_raw_parts(p, values.len()).to_vec();
            assert_eq!(got, [0, 1, 1, 1, 1, 9]);
            vk.raw().destroy_pipeline(binary.pipeline, None);
            vk.raw().destroy_pipeline_layout(binary.layout, None);
        }
        assert_eq!(
            crate::instance::validation_errors(),
            before,
            "{:?}",
            crate::instance::validation_messages()
        );
    }

    #[test]
    fn the_binary_shader_is_a_whole_module() {
        let words = binary_shader();
        assert_eq!(words[0], larp_bind::SPIRV_MAGIC);
        let bound = words[3];
        let mut at = 5;
        let mut ops = Vec::new();
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            assert!(n > 0 && at + n <= words.len(), "an instruction at {at}");
            ops.push(words[at] & 0xffff);
            at += n;
        }
        assert_eq!(at, words.len());
        assert_eq!(ops.first(), Some(&17));
        assert_eq!(ops.last(), Some(&56));
        // Every id below the bound.
        assert_eq!(bound, 43);
    }
}
