//! `ExecuteCommandLists` then `Signal` as one queue submission
//! (`larp_vk::d3d12::queue::execute_and_signal`), against real D3D12's two
//! calls: every way the fence can be read sees the same thing at the same
//! time as after the two calls. On ours the pair is one `vkQueueSubmit2`;
//! the signal is in it, behind the lists, and submitted before the call
//! returns, so no reader of the fence has anything to wait for that the
//! two calls would have given it already.

mod d3d12_common;

use std::time::Duration;

use d3d12_common::draws::barrier;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::Interface;

const N: u64 = 4096;

/// `ExecuteCommandLists(lists)` then `Signal(fence, value)`: on ours in
/// one submission, on D3D12 as the two calls.
fn execute_signal(
    host: Host,
    queue: &ID3D12CommandQueue,
    lists: &[&ID3D12GraphicsCommandList],
    fence: &ID3D12Fence,
    value: u64,
) {
    let lists: Vec<Option<ID3D12CommandList>> =
        lists.iter().map(|l| Some(l.cast().unwrap())).collect();
    match host {
        Host::Vulkan => {
            larp_vk::d3d12::queue::execute_and_signal(queue, &lists, fence, value).unwrap()
        }
        // SAFETY: closed lists of the queue's type, live objects.
        Host::D3d12 => unsafe {
            queue.ExecuteCommandLists(&lists);
            queue.Signal(fence, value).unwrap();
        },
    }
}

/// The submissions ours made so far (0 on D3D12).
fn submissions(device: &ID3D12Device) -> u64 {
    device
        .cast_object_ref::<larp_vk::d3d12::device::Device>()
        .map_or(0, |d| {
            d.core
                .queue_counts
                .submissions
                .load(std::sync::atomic::Ordering::Relaxed)
        })
}

/// An upload buffer of `data`, a buffer in the card's memory and a
/// read-back buffer, and a closed direct list copying upload to card to
/// read-back.
struct Copy {
    upload: ID3D12Resource,
    card: ID3D12Resource,
    back: ID3D12Resource,
    _allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

impl Copy {
    fn new(device: &ID3D12Device, data: &[u8]) -> Self {
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            N,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            N,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            N,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        write(&upload, 0, data);
        let (allocator, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live buffers; buffers decay to COMMON between lists.
        unsafe {
            list.CopyBufferRegion(&card, 0, &upload, 0, N);
            barrier(
                &list,
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyBufferRegion(&back, 0, &card, 0, N);
            list.Close().unwrap();
        }
        Self {
            upload,
            card,
            back,
            _allocator: allocator,
            list,
        }
    }

    fn copied(&self) -> bool {
        read(&self.back, 0, N as usize) == read(&self.upload, 0, N as usize)
    }
}

/// A fence signalled behind an execute in one call is read at once (not
/// above the value, never below what has run), reached once the lists
/// have run, and an event set at its value is set when it is reached with
/// nothing else submitted after. Ours makes one submission of the pair.
#[test]
fn a_fence_signalled_with_an_execute_is_read_and_waited_for_as_after_the_two_calls() {
    let data = pattern(N as usize, 3);
    let results = run(|host, device| {
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let gate = fence(device, 0);
        let copy = Copy::new(device, &data);
        // SAFETY: live objects; the queue holds until the CPU opens it.
        unsafe { q.Wait(&gate, 1) }.unwrap();
        let before = submissions(device);
        execute_signal(host, &q, &[&copy.list], &f, 1);
        let made = submissions(device) - before;
        // SAFETY: live fences.
        let held = unsafe { f.GetCompletedValue() };
        let event = Event::new();
        // SAFETY: a live fence and event.
        unsafe { f.SetEventOnCompletion(1, event.0) }.unwrap();
        let early = event.set_within(50);
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        let set = event.set_within(10_000);
        // SAFETY: a live fence.
        let reached = unsafe { f.GetCompletedValue() };
        (held, early, set, reached, copy.copied(), made <= 1)
    });
    if let Some(r) = same(
        "(read at once, event early, event set, reached, copied, one submission)",
        &results,
    ) {
        assert_eq!(r, (0, false, true, 1, true, true));
    }
}

/// Another queue waiting for the fence runs after the lists before it:
/// its own copy reads what they wrote.
#[test]
fn a_wait_on_another_queue_for_a_fence_signalled_with_an_execute_follows_the_lists() {
    let data = pattern(N as usize, 7);
    let results = run(|host, device| {
        let direct = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let other = queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
        let f = fence(device, 0);
        let g = fence(device, 0);
        let gate = fence(device, 0);
        let copy = Copy::new(device, &data);
        let again = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            N,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (_a, l) = list(device, D3D12_COMMAND_LIST_TYPE_COPY);
        // SAFETY: live objects; the other queue waits for the fence the
        // direct queue signals behind its copy, which waits for the CPU.
        unsafe {
            l.CopyBufferRegion(&again, 0, &copy.card, 0, N);
            l.Close().unwrap();
            other.Wait(&f, 1).unwrap();
            other.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            other.Signal(&g, 1).unwrap();
            direct.Wait(&gate, 1).unwrap();
        }
        execute_signal(host, &direct, &[&copy.list], &f, 1);
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        wait(&g, 1);
        read(&again, 0, N as usize) == data
    });
    if let Some(r) = same("copied on the other queue after the wait", &results) {
        assert!(r);
    }
}

/// A value the fence has already adds nothing, and the lists still run;
/// a later value is reached behind the lists given with it. (A value
/// below is not compared: D3D12 lets a fence go down, ours keeps the
/// higher value, `crate::d3d12::fence`.)
#[test]
fn a_signal_with_an_execute_at_the_fences_value_adds_nothing_and_the_lists_run() {
    let data = pattern(N as usize, 11);
    let results = run(|host, device| {
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let copy = Copy::new(device, &data);
        // SAFETY: a live fence.
        unsafe { f.Signal(5) }.unwrap();
        execute_signal(host, &q, &[&copy.list], &f, 5);
        let g = fence(device, 0);
        // SAFETY: live objects.
        unsafe { q.Signal(&g, 1) }.unwrap();
        wait(&g, 1);
        // SAFETY: a live fence.
        let kept = unsafe { f.GetCompletedValue() };
        let first = copy.copied();
        // Again, the read-back cleared between to see the second run.
        write(&copy.back, 0, &vec![0; N as usize]);
        execute_signal(host, &q, &[&copy.list], &f, 6);
        wait(&f, 6);
        (kept, first, copy.copied())
    });
    if let Some(r) = same("(fence kept, copied, copied again)", &results) {
        assert_eq!(r, (5, true, true));
    }
}

/// An open list drops the execute (D3D12 removes the device for it; ours
/// says so and submits nothing of it) and the signal is still made, as
/// `Signal` after the dropped call makes it. Ours only: real D3D12's
/// debug layer reports the open list.
#[test]
fn an_execute_dropped_for_an_open_list_still_signals() {
    on_vulkan_alone(|device| {
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(&device, 0);
        let (_a, open) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let lists = [Some(open.cast::<ID3D12CommandList>().unwrap())];
        larp_vk::d3d12::queue::execute_and_signal(&q, &lists, &f, 1).unwrap();
        wait(&f, 1);
    });
}

/// Work submitted by the pair and still waiting when what it uses is let
/// go (lists, buffers but the read-back, queue, fence): nothing is
/// destroyed under it, it runs once the CPU opens the gate it waits for,
/// and the device then ends (the synchronization checks of the
/// validation layer on).
#[test]
fn objects_let_go_while_an_execute_and_its_signal_wait_go_after_the_work() {
    on_vulkan_alone_synced(|device| {
        let data = pattern(N as usize, 13);
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(&device, 0);
        let gate = fence(&device, 0);
        let copy = Copy::new(&device, &data);
        // SAFETY: live objects.
        unsafe { q.Wait(&gate, 1) }.unwrap();
        execute_signal(Host::Vulkan, &q, &[&copy.list], &f, 1);
        let back = copy.back.clone();
        drop(copy);
        drop(q);
        drop(f);
        std::thread::sleep(Duration::from_millis(100));
        assert_ne!(
            read(&back, 0, N as usize),
            data,
            "ran before the gate opened"
        );
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        let began = std::time::Instant::now();
        while read(&back, 0, N as usize) != data {
            assert!(
                began.elapsed() < Duration::from_secs(10),
                "the copy never ran"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(back);
        drop(gate);
        drop(device);
    });
}
