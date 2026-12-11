//! `ID3D12CommandQueue` on a Vulkan queue.
//!
//! Each D3D12 queue submits to one slot ([`crate::d3d12::core::Slot`]):
//! `DIRECT` and `COMPUTE` queues to the slots of the graphics family in
//! turn, `COPY` queues to the family that only copies where there is one.
//! Where two D3D12 queues share a slot (more queues than the family has),
//! each keeps its order and is also behind what the other submitted
//! before; a wait on one for a signal the other submits only later would
//! then never end. `larp-gpu` makes three queues and the device three
//! slots where the card has them (`crate::device::queue_plan`).

use ash::vk;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, Interface, Ref, implement};

use crate::d3d12::core::QueueCounts;
use crate::d3d12::device::Device;
use crate::d3d12::fence::Fence;
use crate::d3d12::list::List;
use crate::d3d12::memory::Heap;
use crate::d3d12::object::{Base, device_child, stub};
use crate::d3d12::resource::{Resource, TILE, To, tile_binds};

/// `buffers` cut into runs in which none is twice, in order: each run is
/// one submission ([`Queue::execute_command_lists`]).
pub fn once_each(buffers: &[vk::CommandBuffer]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..buffers.len() {
        if buffers[start..i].contains(&buffers[i]) {
            out.push(start..i);
            start = i;
        }
    }
    if start < buffers.len() {
        out.push(start..buffers.len());
    }
    out
}

/// `queue.ExecuteCommandLists(lists)` then `queue.Signal(fence, value)`,
/// as one `vkQueueSubmit2` on a queue of ours where those two calls make
/// two: the signal is in the batch of the lists' last submission, so it
/// is reached once they and everything submitted before them have run, as
/// the separate signal would be, and it is submitted before this returns,
/// so nothing that reads the fence can tell the two apart. On this
/// driver a submission without command buffers costs the submitting
/// thread about 7.5 us; `larp-gpu` follows nearly every execute with a
/// signal of its queue's fence (some 22 a frame). Elsewhere (a queue or
/// fence not ours, no lists) the two calls are made.
pub fn execute_and_signal(
    queue: &ID3D12CommandQueue,
    lists: &[Option<ID3D12CommandList>],
    fence: &ID3D12Fence,
    value: u64,
) -> windows_core::Result<()> {
    if let (Ok(q), Ok(f)) = (
        queue.cast_object_ref::<Queue>(),
        fence.cast_object_ref::<Fence>(),
    ) && !lists.is_empty()
    {
        let began = std::time::Instant::now();
        let done = q.execute(lists, Some((f, value)));
        QueueCounts::add(&q.device.core.queue_counts.calls_us, began);
        if done {
            return Ok(());
        }
        if q.device.core.lost() {
            return Err(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED.into());
        }
        // The lists were dropped (said by `execute`): the signal alone,
        // as `Signal` after a dropped `ExecuteCommandLists` makes it.
        // SAFETY: the caller's live queue and fence.
        return unsafe { queue.Signal(fence, value) };
    }
    // SAFETY: the caller's live queue, lists and fence.
    unsafe {
        if !lists.is_empty() {
            queue.ExecuteCommandLists(lists);
        }
        queue.Signal(fence, value)
    }
}

/// `ID3D12CommandQueue`.
#[implement(ID3D12CommandQueue, Agile = false)]
pub struct Queue {
    pub base: Base,
    pub device: ComObject<Device>,
    pub desc: D3D12_COMMAND_QUEUE_DESC,
    pub slot: usize,
    /// The texture layout moves recorded ahead of lists at submission
    /// ([`crate::d3d12::layout`]).
    preambles: crate::d3d12::layout::Preambles,
}

crate::d3d12::abi::object!(Queue, Queue_Impl, interface1_id3d12commandqueue: ID3D12CommandQueue_Vtbl {
    queue,
});

impl Queue {
    pub fn new(
        device: &ComObject<Device>,
        desc: &D3D12_COMMAND_QUEUE_DESC,
    ) -> windows_core::Result<Self> {
        let slot = device.slot_for(desc.Type)?;
        let preambles = crate::d3d12::layout::Preambles::new(&device.core, slot)?;
        Ok(Self {
            preambles,
            base: Base::default(),
            device: device.clone(),
            desc: D3D12_COMMAND_QUEUE_DESC {
                NodeMask: if desc.NodeMask == 0 { 1 } else { desc.NodeMask },
                ..*desc
            },
            slot,
        })
    }

    /// The lists, closed and of this queue's family, in one submission.
    /// A list that is open, of another type or not ours drops the whole
    /// call, said at error level (D3D12 removes the device for it). A list
    /// passed twice (D3D12 runs it twice, in order) splits the submission
    /// before its second time, which waits for the first to have run: its
    /// command buffer is not for simultaneous use, so it may be pending
    /// once (VUID-vkQueueSubmit2-commandBuffer-03874), and Vulkan forbids
    /// it twice in one submission.
    fn execute_command_lists(&self, count: u32, lists: *const Option<ID3D12CommandList>) {
        if count == 0 || lists.is_null() {
            return;
        }
        // SAFETY: the caller passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        self.execute(lists, None);
    }

    /// [`Queue::execute_command_lists`] of `lists`, then, where `then` is
    /// given, its fence's signal in the last submission of them: what
    /// `ExecuteCommandLists` followed by `Signal` does, in one
    /// `vkQueueSubmit2` where it would be two ([`execute_and_signal`]).
    /// Whether that signal was made (or needed none, its value issued
    /// already); `false` where the lists were dropped before it.
    fn execute(&self, lists: &[Option<ID3D12CommandList>], then: Option<(&Fence, u64)>) -> bool {
        let core = &self.device.core;
        let family = core.slots[self.slot].family;
        let mut commands = Vec::with_capacity(lists.len());
        let mut ours = Vec::with_capacity(lists.len());
        let mut pending = Vec::new();
        for list in lists {
            let ok = list
                .as_ref()
                .and_then(|l| l.cast_object_ref::<List>().ok())
                .filter(|l| l.kind == self.desc.Type)
                .and_then(|l| l.submission());
            let summary = list
                .as_ref()
                .and_then(|l| l.cast_object_ref::<List>().ok())
                .and_then(|l| l.texture_summary());
            let resets = list
                .as_ref()
                .and_then(|l| l.cast_object_ref::<List>().ok())
                .map(|l| l.query_resets())
                .unwrap_or_else(|| std::sync::Arc::new([]));
            if let Some(l) = list.as_ref().and_then(|l| l.cast_object::<List>().ok()) {
                pending.extend(l.runs_pending(core));
                ours.push(l);
            }
            match ok {
                Some((command, f)) if f == family => commands.push((command, summary, resets)),
                _ => {
                    tracing::error!(
                        queue = ?self.desc.Type,
                        "d3d12 on vulkan: ExecuteCommandLists with a list that is open, of another type or not this \
                         device's: nothing submitted"
                    );
                    return false;
                }
            }
        }
        // A list executed again while an earlier run of it may be pending:
        // its command buffer is not for simultaneous use.
        core.wait_runs(&pending);
        let buffers: Vec<vk::CommandBuffer> = commands.iter().map(|c| c.0).collect();
        let parts = once_each(&buffers);
        let last = parts.len() - 1;
        for (i, part) in parts.into_iter().enumerate() {
            if part.start > 0 {
                // After the submission before, which runs a list of this
                // one's: wait for that run (it was submitted last).
                let again: Vec<_> = ours[part.clone()]
                    .iter()
                    .flat_map(|l| l.runs_pending(core))
                    .collect();
                core.wait_runs(&again);
            }
            // The signal after the last part, issued under its fence's
            // lock, which is taken before the queue's as `Queue::signal`
            // takes them ([`crate::d3d12::fence`]); `None` where a value
            // at or above it was issued already.
            let fence_order = then.filter(|_| i == last).map(|(fence, value)| {
                let timeline = &fence.timeline;
                let held = timeline.order.lock().unwrap_or_else(|e| e.into_inner());
                let raised = timeline
                    .issued
                    .fetch_max(value, std::sync::atomic::Ordering::AcqRel)
                    < value;
                (held, raised.then_some((timeline.raw, value)))
            });
            let signal = fence_order.as_ref().and_then(|(_, s)| *s);
            // The lists with the moves their textures need ahead of each,
            // submitted before another thread's submission to this queue
            // can read the layouts these leave (and the preambles stamped
            // with this submission's value, not another's).
            let _order = core.slots[self.slot]
                .order
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Where the lists are dropped after the fence's value was
            // issued above, the signal is submitted alone, under the same
            // locks: a later `Signal` of that value would find it issued
            // and submit nothing, and the fence would never reach it.
            let alone = || match signal {
                Some(s) => core.submit(self.slot, &[], &[], &[s]).is_ok(),
                None => fence_order.is_some(),
            };
            let commands = match self.preambles.interleave(&commands[part.clone()]) {
                Ok(c) => c,
                Err(e) => {
                    tracing::error!(error = ?e, "d3d12 on vulkan: a submission failed");
                    return alone();
                }
            };
            match core.submit(self.slot, &[], &commands, signal.as_slice()) {
                Ok(value) => {
                    self.preambles.submitted(Some(value));
                    for l in &ours[part] {
                        l.ran_at(self.slot, value);
                    }
                }
                Err(e) => {
                    self.preambles.submitted(None);
                    tracing::error!(error = ?e, "d3d12 on vulkan: a submission failed");
                    return alone();
                }
            }
        }
        true
    }

    /// The fence `fence` is, where it is one of this device's.
    fn fence(fence: &Ref<ID3D12Fence>) -> windows_core::Result<ComObject<Fence>> {
        fence
            .ok()?
            .cast_object::<Fence>()
            .map_err(|_| E_INVALIDARG.into())
    }

    /// `Signal`: the fence is set to `value` once the work submitted
    /// before has run. A value at or below one already issued adds
    /// nothing ([`crate::d3d12::fence`]).
    fn signal(&self, fence: Ref<ID3D12Fence>, value: u64) -> windows_core::Result<()> {
        let fence = Self::fence(&fence)?;
        let timeline = &fence.timeline;
        // Issued and submitted under the fence's lock: another signal of
        // it (a queue's or the CPU's) cannot slip a higher value in
        // between, for this one to lower the semaphore after.
        let _order = timeline.order.lock().unwrap_or_else(|e| e.into_inner());
        if timeline
            .issued
            .fetch_max(value, std::sync::atomic::Ordering::AcqRel)
            >= value
        {
            return Ok(());
        }
        let core = &self.device.core;
        let _slot = core.slots[self.slot]
            .order
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        core.submit(self.slot, &[], &[], &[(timeline.raw, value)])?;
        Ok(())
    }

    /// `Wait`: work submitted after waits for the fence to reach `value`,
    /// whether that signal is submitted yet or not (a timeline wait may
    /// come before its signal).
    fn wait(&self, fence: Ref<ID3D12Fence>, value: u64) -> windows_core::Result<()> {
        let fence = Self::fence(&fence)?;
        if fence.get_completed_value() >= value {
            return Ok(());
        }
        let core = &self.device.core;
        core.submit(self.slot, &[(fence.timeline.raw, value)], &[], &[])?;
        Ok(())
    }

    /// Ticks a second of the queue's time stamps: Vulkan's period is in
    /// nanoseconds a tick (`timestampPeriod`). `E_FAIL` for a queue whose
    /// family writes no time stamps.
    fn get_timestamp_frequency(&self) -> windows_core::Result<u64> {
        let core = &self.device.core;
        let queue = &core.vk.queues()[core.slots[self.slot].queue];
        let period = core.vk.adapter.timestamp_period;
        if queue.timestamp_bits == 0 || period <= 0.0 {
            return Err(E_FAIL.into());
        }
        Ok((1e9 / f64::from(period)).round() as u64)
    }

    fn get_desc(&self) -> D3D12_COMMAND_QUEUE_DESC {
        self.desc
    }

    /// `UpdateTileMappings` of a reserved buffer, by sparse binding on
    /// this queue (ordered with its other work, [`Core::bind_sparse`]).
    /// Said at error level and dropped where the arguments are wrong or
    /// the queue's family does not bind sparsely.
    #[allow(clippy::too_many_arguments)]
    fn update_tile_mappings(
        &self,
        resource: Ref<ID3D12Resource>,
        num_regions: u32,
        starts: *const D3D12_TILED_RESOURCE_COORDINATE,
        sizes: *const D3D12_TILE_REGION_SIZE,
        heap: Ref<ID3D12Heap>,
        num_ranges: u32,
        flags: *const D3D12_TILE_RANGE_FLAGS,
        offsets: *const u32,
        counts: *const u32,
        _mapping: D3D12_TILE_MAPPING_FLAGS,
    ) {
        if let Err(why) = self.map_tiles(
            resource,
            num_regions,
            starts,
            sizes,
            heap,
            num_ranges,
            flags,
            offsets,
            counts,
        ) {
            tracing::error!(why, "d3d12 on vulkan: UpdateTileMappings dropped");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_tiles(
        &self,
        resource: Ref<ID3D12Resource>,
        num_regions: u32,
        starts: *const D3D12_TILED_RESOURCE_COORDINATE,
        sizes: *const D3D12_TILE_REGION_SIZE,
        heap: Ref<ID3D12Heap>,
        num_ranges: u32,
        flags: *const D3D12_TILE_RANGE_FLAGS,
        offsets: *const u32,
        counts: *const u32,
    ) -> Result<(), &'static str> {
        let core = &self.device.core;
        let slot = &core.slots[self.slot];
        if !slot.flags.contains(vk::QueueFlags::SPARSE_BINDING) && core.vk.sparse_queue().is_none()
        {
            return Err("the queue's family does not bind sparsely");
        }
        let resource = resource
            .as_ref()
            .and_then(|r| r.cast_object::<Resource>().ok())
            .filter(|r| r.is_reserved())
            .ok_or("not a reserved buffer of this device")?;
        let heap = match heap.as_ref() {
            Some(h) => Some(
                h.cast_object::<Heap>()
                    .map_err(|_| "not a heap of this device")?,
            ),
            None => None,
        };
        let total = resource.desc.Width.div_ceil(TILE);
        // The defaults D3D12 gives null arrays (Microsoft's notes on the
        // method): one region with no start is at 0; no sizes is the
        // whole resource for one region with no start, else a tile each;
        // no flags are all heap tiles; no counts are all the regions'
        // tiles for one range, else a tile each.
        let n = num_regions as usize;
        let mut regions = Vec::with_capacity(n.max(1));
        for i in 0..n {
            // SAFETY: each array is null or holds `num_regions` entries.
            let start = if starts.is_null() {
                0
            } else {
                u64::from(unsafe { (*starts.add(i)).X })
            };
            let size = if !sizes.is_null() {
                // SAFETY: as above.
                let s = unsafe { &*sizes.add(i) };
                if s.UseBox.as_bool() && (s.Height > 1 || s.Depth > 1) {
                    return Err("a box region on a buffer");
                }
                u64::from(s.NumTiles)
            } else if starts.is_null() && n == 1 {
                total.saturating_sub(start)
            } else {
                1
            };
            if start + size > total {
                return Err("a region past the buffer's end");
            }
            regions.push((start, size));
        }
        let tiles: u64 = regions.iter().map(|r| r.1).sum();
        let m = num_ranges as usize;
        let mut ranges = Vec::with_capacity(m);
        for i in 0..m {
            // SAFETY: each array is null or holds `num_ranges` entries.
            let flag = if flags.is_null() {
                D3D12_TILE_RANGE_FLAG_NONE
            } else {
                unsafe { *flags.add(i) }
            };
            // SAFETY: as above.
            let offset = if offsets.is_null() {
                0
            } else {
                u64::from(unsafe { *offsets.add(i) })
            };
            let count = if !counts.is_null() {
                // SAFETY: as above.
                u64::from(unsafe { *counts.add(i) })
            } else if m == 1 {
                tiles
            } else {
                1
            };
            ranges.push((flag, offset, count));
        }
        let binds = tile_binds(&regions, &ranges)
            .ok_or("the regions' and ranges' tiles differ in number")?;
        if binds.iter().any(|b| matches!(b.2, To::Heap(_))) {
            let heap = heap.as_ref().ok_or("tiles to a heap with no heap")?;
            let sparse_bits = core.sparse.unwrap_or(0);
            if sparse_bits & (1 << heap.memory_type()) == 0 {
                return Err("the heap's memory is of a type a sparse buffer does not take");
            }
            if binds
                .iter()
                .any(|b| matches!(b.2, To::Heap(h) if (h + b.1) * TILE > heap.desc.SizeInBytes))
            {
                return Err("a range past the heap's end");
            }
        }
        // A buffer of structures has its NULL tiles bound to the filler,
        // one tile each ([`crate::d3d12::raytracing`]).
        let null_tile = resource.null_tile();
        let memory_binds: Vec<vk::SparseMemoryBind> = binds
            .iter()
            .flat_map(|&(tile, count, to)| {
                let bind = vk::SparseMemoryBind::default()
                    .resource_offset(tile * TILE)
                    .size(count * TILE);
                match (to, heap.as_ref(), null_tile) {
                    (To::Heap(h), Some(heap), _) => {
                        vec![bind.memory(heap.raw).memory_offset(h * TILE)]
                    }
                    (To::Null, _, Some(filler)) => (tile..tile + count)
                        .map(|t| {
                            vk::SparseMemoryBind::default()
                                .resource_offset(t * TILE)
                                .size(TILE)
                                .memory(filler)
                        })
                        .collect(),
                    _ => vec![bind],
                }
            })
            .collect();
        if memory_binds.is_empty() {
            return Ok(());
        }
        // The buffer holds the heaps it has tiles in; one it has none in any
        // more is kept alive with the batched bind and dropped once the
        // flushed `vkQueueBindSparse` (and all before it) has run.
        let released = resource.remap(&binds, heap.as_ref());
        let buffer = resource.buffer;
        core.queue_sparse(self.slot, buffer, memory_binds, (resource, heap, released))
            .map_err(|_| "vkQueueBindSparse failed")?;
        Ok(())
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Tile mappings still waiting for the queue's next submission are
        // bound now: they hold their buffers, which hold the device, so
        // left waiting they would keep the device from ever going.
        let _ = self.device.core.flush_sparse(self.slot);
        let private = self.base.take();
        self.device.core.retire(move |_| drop(private));
    }
}

device_child!(Queue_Impl);

impl ID3D12Pageable_Impl for Queue_Impl {}

impl ID3D12CommandQueue_Impl for Queue_Impl {
    fn UpdateTileMappings(
        &self,
        presource: Ref<ID3D12Resource>,
        numresourceregions: u32,
        presourceregionstartcoordinates: *const D3D12_TILED_RESOURCE_COORDINATE,
        presourceregionsizes: *const D3D12_TILE_REGION_SIZE,
        pheap: Ref<ID3D12Heap>,
        numranges: u32,
        prangeflags: *const D3D12_TILE_RANGE_FLAGS,
        pheaprangestartoffsets: *const u32,
        prangetilecounts: *const u32,
        flags: D3D12_TILE_MAPPING_FLAGS,
    ) {
        self.update_tile_mappings(
            presource,
            numresourceregions,
            presourceregionstartcoordinates,
            presourceregionsizes,
            pheap,
            numranges,
            prangeflags,
            pheaprangestartoffsets,
            prangetilecounts,
            flags,
        )
    }
    fn CopyTileMappings(
        &self,
        _pdstresource: Ref<ID3D12Resource>,
        _pdstregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        _psrcresource: Ref<ID3D12Resource>,
        _psrcregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        _pregionsize: *const D3D12_TILE_REGION_SIZE,
        _flags: D3D12_TILE_MAPPING_FLAGS,
    ) {
        stub!("ID3D12CommandQueue::CopyTileMappings")
    }
    fn ExecuteCommandLists(
        &self,
        numcommandlists: u32,
        ppcommandlists: *const Option<ID3D12CommandList>,
    ) {
        let began = std::time::Instant::now();
        self.execute_command_lists(numcommandlists, ppcommandlists);
        QueueCounts::add(&self.device.core.queue_counts.calls_us, began);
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
    fn Signal(&self, pfence: Ref<ID3D12Fence>, value: u64) -> windows_core::Result<()> {
        let began = std::time::Instant::now();
        let r = self.signal(pfence, value);
        QueueCounts::add(&self.device.core.queue_counts.calls_us, began);
        r
    }
    fn Wait(&self, pfence: Ref<ID3D12Fence>, value: u64) -> windows_core::Result<()> {
        let began = std::time::Instant::now();
        let r = self.wait(pfence, value);
        QueueCounts::add(&self.device.core.queue_counts.calls_us, began);
        r
    }
    fn GetTimestampFrequency(&self) -> windows_core::Result<u64> {
        self.get_timestamp_frequency()
    }
    fn GetClockCalibration(
        &self,
        pgputimestamp: *mut u64,
        pcputimestamp: *mut u64,
    ) -> windows_core::Result<()> {
        self.get_clock_calibration(pgputimestamp, pcputimestamp)
    }
    fn GetDesc(&self) -> D3D12_COMMAND_QUEUE_DESC {
        self.get_desc()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn a_list_passed_twice_starts_a_new_submission() {
        let b = |n: u64| vk::CommandBuffer::from_raw(n);
        assert_eq!(once_each(&[]), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(
            once_each(&[b(1), b(2), b(3)]),
            std::iter::once(0..3).collect::<Vec<_>>()
        );
        assert_eq!(once_each(&[b(1), b(1)]), [0..1, 1..2]);
        assert_eq!(once_each(&[b(1), b(2), b(1), b(3), b(2)]), [0..2, 2..5]);
        assert_eq!(
            once_each(&[b(1), b(2), b(1), b(2), b(1)]),
            [0..2, 2..4, 4..5]
        );
        assert_eq!(once_each(&[b(1), b(2), b(3), b(2), b(1)]), [0..3, 3..5]);
    }
}
