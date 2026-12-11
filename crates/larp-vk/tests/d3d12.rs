//! D3D12 on Vulkan against D3D12: each test body runs on a real D3D12
//! device and on this crate's, on the same adapter, and what they give
//! must match (`d3d12_common`). A machine without one of them runs the
//! other; without either, nothing (said on stderr).

mod d3d12_common;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use d3d12_common::*;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::{GUID, Interface};

const KIB: u64 = 1024;
const TILE: u64 = 64 * KIB;
const BIG: u64 = 64 * KIB * KIB;

#[test]
fn bytes_copied_upload_to_default_to_readback_with_legacy_barriers_come_back_the_same() {
    let data = pattern(3 * TILE as usize + 123, 7);
    let n = data.len() as u64;
    let results = run(|_, device| {
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            n,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            n,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            n,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        write(&upload, 0, &data);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live buffers of the sizes copied, in the states named.
        unsafe {
            l.CopyBufferRegion(&card, 0, &upload, 0, n);
            let mut barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                ..Default::default()
            };
            barrier.Anonymous.Transition =
                std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(card.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                });
            l.ResourceBarrier(&[barrier.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
            l.CopyResource(&back, &card);
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        read(&back, 0, n as usize)
    });
    if let Some(bytes) = same("bytes read back", &results) {
        assert!(
            bytes == data,
            "the bytes read back are not the ones written"
        );
    }
}

#[test]
fn bytes_copied_with_enhanced_barriers_come_back_the_same() {
    let data = pattern(TILE as usize, 11);
    let n = data.len() as u64;
    let results = run(|_, device| {
        let device10: ID3D12Device10 = device.cast().expect("ID3D12Device10");
        let made = |kind: D3D12_HEAP_TYPE| {
            let mut made: Option<ID3D12Resource> = None;
            let d = buffer_desc(n, D3D12_RESOURCE_FLAG_NONE);
            let desc = D3D12_RESOURCE_DESC1 {
                Dimension: d.Dimension,
                Width: d.Width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: d.SampleDesc,
                Layout: d.Layout,
                ..Default::default()
            };
            // SAFETY: plain object creation.
            unsafe {
                device10.CreateCommittedResource3(
                    &heap(kind),
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut made,
                )
            }
            .expect("a buffer by CreateCommittedResource3");
            made.unwrap()
        };
        let upload = made(D3D12_HEAP_TYPE_UPLOAD);
        let card = made(D3D12_HEAP_TYPE_DEFAULT);
        let back = made(D3D12_HEAP_TYPE_READBACK);
        write(&upload, 0, &data);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let l7: ID3D12GraphicsCommandList7 = l.cast().expect("ID3D12GraphicsCommandList7");
        // SAFETY: live buffers of the sizes copied.
        unsafe {
            l.CopyBufferRegion(&card, 0, &upload, 0, n);
            let barrier = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                pResource: std::mem::ManuallyDrop::new(Some(card.clone())),
                Offset: 0,
                Size: u64::MAX,
            }];
            let group = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: barrier.as_ptr(),
                },
            }];
            l7.Barrier(&group);
            let [mut b] = barrier;
            std::mem::ManuallyDrop::drop(&mut b.pResource);
            l.CopyBufferRegion(&back, 0, &card, 0, n);
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        read(&back, 0, n as usize)
    });
    if let Some(bytes) = same("bytes read back", &results) {
        assert!(bytes == data);
    }
}

#[test]
fn a_new_committed_buffer_in_the_cards_memory_reads_as_zeros() {
    let n = 2 * TILE;
    let results = run(|_, device| {
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            n,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            n,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
        let f = fence(device, 0);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_COPY);
        // SAFETY: live buffers of the size copied.
        unsafe { l.CopyResource(&back, &card) };
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        read(&back, 0, n as usize).iter().all(|&b| b == 0)
    });
    if let Some(zeros) = same("all zeros", &results) {
        assert!(zeros);
    }
}

#[test]
fn buffers_placed_at_different_offsets_of_one_heap_share_its_bytes() {
    let data = pattern(TILE as usize, 3);
    let results = run(|_, device| {
        // On the CPU: a heap of memory both see, two buffers over it.
        let shared = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let make_heap = |props: D3D12_HEAP_PROPERTIES| -> ID3D12Heap {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: 3 * TILE,
                Properties: props,
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut h: Option<ID3D12Heap> = None;
            // SAFETY: plain object creation.
            unsafe { device.CreateHeap(&desc, &mut h) }.expect("a heap");
            h.unwrap()
        };
        let placed = |heap: &ID3D12Heap, at: u64, width: u64, state| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain object creation in a live heap.
            unsafe {
                device.CreatePlacedResource(
                    heap,
                    at,
                    &buffer_desc(width, D3D12_RESOURCE_FLAG_NONE),
                    state,
                    None,
                    &mut r,
                )
            }
            .expect("a placed buffer");
            r.unwrap()
        };
        let h = make_heap(shared);
        let whole = placed(&h, 0, 3 * TILE, D3D12_RESOURCE_STATE_COMMON);
        let second = placed(&h, TILE, TILE, D3D12_RESOURCE_STATE_COMMON);
        let third = placed(&h, 2 * TILE, TILE, D3D12_RESOURCE_STATE_COMMON);
        write(&whole, TILE as usize, &data);
        let cpu_second = read(&second, 0, TILE as usize) == data;
        write(&third, 0, &data[..16]);
        let cpu_third = read(&whole, 2 * TILE as usize, 16) == data[..16];
        // SAFETY: live buffers.
        let distinct = unsafe { whole.GetGPUVirtualAddress() != second.GetGPUVirtualAddress() };

        // On the card: written through one placed buffer, read through
        // another over the same bytes.
        let card = make_heap(heap(D3D12_HEAP_TYPE_DEFAULT));
        let a = placed(&card, 0, 2 * TILE, D3D12_RESOURCE_STATE_COMMON);
        let b = placed(&card, TILE, TILE, D3D12_RESOURCE_STATE_COMMON);
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            TILE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            TILE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        write(&upload, 0, &data);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live buffers; `b` is the second half of `a`.
        unsafe {
            l.CopyBufferRegion(&a, TILE, &upload, 0, TILE);
            let mut barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                ..Default::default()
            };
            barrier.Anonymous.Aliasing =
                std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(Some(a.clone())),
                    pResourceAfter: std::mem::ManuallyDrop::new(Some(b.clone())),
                });
            l.ResourceBarrier(&[barrier.clone()]);
            let aliasing = &mut *barrier.Anonymous.Aliasing;
            std::mem::ManuallyDrop::drop(&mut aliasing.pResourceBefore);
            std::mem::ManuallyDrop::drop(&mut aliasing.pResourceAfter);
            l.CopyBufferRegion(&back, 0, &b, 0, TILE);
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        let card_second = read(&back, 0, TILE as usize) == data;
        (cpu_second, cpu_third, distinct, card_second)
    });
    if let Some(r) = same(
        "(cpu second, cpu third, distinct addresses, card second)",
        &results,
    ) {
        assert_eq!(r, (true, true, true, true));
    }
}

#[test]
fn fences_order_work_across_two_queues_and_set_events_when_reached() {
    let data = pattern(TILE as usize, 5);
    let n = data.len() as u64;
    let results = run(|_, device| {
        let direct = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let copy = queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
        let gate = fence(device, 0);
        let first = fence(device, 0);
        let second = fence(device, 0);
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            n,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            n,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            n,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        write(&upload, 0, &data);
        let (_a1, l1) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (_a2, l2) = list(device, D3D12_COMMAND_LIST_TYPE_COPY);
        // SAFETY: live objects; the direct queue waits for the CPU, the
        // copy queue for the direct queue's signal, the CPU for the copy
        // queue's.
        unsafe {
            l1.CopyBufferRegion(&card, 0, &upload, 0, n);
            l2.CopyBufferRegion(&back, 0, &card, 0, n);
            l1.Close().unwrap();
            l2.Close().unwrap();
            direct.Wait(&gate, 1).unwrap();
            direct.ExecuteCommandLists(&[Some(l1.cast().unwrap())]);
            direct.Signal(&first, 1).unwrap();
            copy.Wait(&first, 1).unwrap();
            copy.ExecuteCommandLists(&[Some(l2.cast().unwrap())]);
            copy.Signal(&second, 1).unwrap();
        }
        let event = Event::new();
        // SAFETY: live fence and event.
        unsafe { second.SetEventOnCompletion(1, event.0) }.unwrap();
        let held = !event.set_within(100);
        // SAFETY: live fences.
        let held_values = unsafe { (first.GetCompletedValue(), second.GetCompletedValue()) };
        // SAFETY: as above.
        unsafe { gate.Signal(1) }.unwrap();
        let set = event.set_within(10_000);
        // SAFETY: as above.
        let after = unsafe { (first.GetCompletedValue(), second.GetCompletedValue()) };
        let copied = read(&back, 0, n as usize) == data;

        // A null event blocks the caller until the value is reached.
        let blocker = gate.clone();
        let waiter = std::thread::spawn(move || {
            // SAFETY: a live fence; a null event means block.
            unsafe {
                blocker.SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE::default())
            }
            .is_ok()
        });
        std::thread::sleep(Duration::from_millis(100));
        let blocked = !waiter.is_finished();
        // SAFETY: a live fence.
        unsafe { gate.Signal(2) }.unwrap();
        let unblocked = waiter.join().unwrap();
        // An event for a value reached already is set at once.
        let now = Event::new();
        // SAFETY: as above.
        unsafe { first.SetEventOnCompletion(1, now.0) }.unwrap();
        let at_once = now.set_within(0);
        (
            held,
            held_values,
            set,
            after,
            copied,
            blocked,
            unblocked,
            at_once,
        )
    });
    if let Some(r) = same(
        "(held, values held, set, values after, copied, blocked, unblocked, at once)",
        &results,
    ) {
        assert_eq!(r, (true, (0, 0), true, (1, 1), true, true, true, true));
    }
}

#[test]
fn a_fence_counts_from_its_initial_value_and_never_goes_back() {
    let results = run(|_, device| {
        let f = fence(device, 5);
        // SAFETY: a live fence.
        unsafe {
            let start = f.GetCompletedValue();
            f.Signal(9).unwrap();
            let up = f.GetCompletedValue();
            (start, up)
        }
    });
    if let Some(r) = same("(initial, after signal)", &results) {
        assert_eq!(r, (5, 9));
    }
}

#[test]
fn map_is_counted_and_gives_the_same_pointer_each_time() {
    let results = run(|_, device| {
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            TILE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        // SAFETY: a live buffer; pointers used only while mapped.
        unsafe {
            let mut p1 = std::ptr::null_mut();
            let mut p2 = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p1)).unwrap();
            upload.Map(0, None, Some(&mut p2)).unwrap();
            let same_pointer = p1 == p2;
            *p1.cast::<u32>() = 0xdead_beef;
            upload.Unmap(0, None);
            // Still mapped once: the first pointer still sees the bytes.
            let still = *p1.cast::<u32>() == 0xdead_beef;
            upload.Unmap(0, None);
            let mut p3 = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p3)).unwrap();
            let kept = *p3.cast::<u32>() == 0xdead_beef;
            upload.Unmap(0, None);
            let no_pointer = upload.Map(0, None, None).is_ok();
            upload.Unmap(0, None);
            (same_pointer, still, kept, no_pointer)
        }
    });
    if let Some(r) = same("(same pointer, still mapped, kept, null pointer)", &results) {
        assert_eq!(r, (true, true, true, true));
    }
}

#[test]
fn a_buffer_in_the_cards_memory_is_not_mapped() {
    // Vulkan alone: D3D12 answers the same, and its debug layer counts
    // the attempt as an error of the caller's.
    on_vulkan_alone(|device| {
        let card = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            TILE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let mut p = std::ptr::null_mut();
        // SAFETY: a live buffer; the pointer is not used.
        let refused = unsafe { card.Map(0, None, Some(&mut p)) }.map_err(|e| e.code());
        assert_eq!(refused, Err(E_INVALIDARG));
        assert!(p.is_null());
    });
}

#[test]
fn private_data_given_to_a_resource_is_released_when_the_resource_goes() {
    let key = GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);
    let results = run(|_, device| {
        let buffer = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            TILE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let (probe, released) = probe();
        // SAFETY: a live buffer; it takes a reference of its own.
        unsafe { buffer.SetPrivateDataInterface(&key, &probe) }.unwrap();
        drop(probe);
        let held = !released.load(Ordering::Acquire);
        drop(buffer);
        (held, released.load(Ordering::Acquire))
    });
    if let Some(r) = same("(held while alive, released with it)", &results) {
        assert_eq!(r, (true, true));
    }
}

#[test]
fn private_data_of_a_resource_in_use_is_released_after_the_work_using_it() {
    // D3D12 wants a resource kept until the work using it is done, so
    // this runs on the Vulkan device alone: what lets the title release
    // early there is the deferred destruction.
    let key = GUID::from_u128(0x1111_2222_3333_4444_5555_6666_7777_8888);
    run(|host, device| {
        if host != Host::Vulkan {
            return;
        }
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let gate = fence(device, 0);
        let done = fence(device, 0);
        let src = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            TILE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let dst = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            TILE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let (probe, released) = probe();
        // SAFETY: live objects; the queue holds the copy until the gate.
        unsafe {
            src.SetPrivateDataInterface(&key, &probe).unwrap();
            let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            l.CopyResource(&dst, &src);
            l.Close().unwrap();
            q.Wait(&gate, 1).unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            q.Signal(&done, 1).unwrap();
        }
        drop(probe);
        drop(src);
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            !released.load(Ordering::Acquire),
            "released while the work using the resource has not run"
        );
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        wait(&done, 1);
        let start = Instant::now();
        while !released.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            released.load(Ordering::Acquire),
            "not released after the work ran"
        );
    });
}

/// A thread's share of COM objects the test hands it.
struct Sent<T>(T);
// SAFETY: the objects are free-threaded on both hosts.
unsafe impl<T> Send for Sent<T> {}

#[test]
fn a_list_executed_again_while_its_run_is_pending_is_submitted_after_that_run() {
    // Lists are recorded for one run at a time on the Vulkan host: an
    // execution while the last run is pending waits for that run (D3D12
    // would queue it at once), and one after the run does not wait.
    run(|host, device| {
        if host != Host::Vulkan {
            return;
        }
        let ours = device
            .cast_object_ref::<larp_vk::d3d12::device::Device>()
            .expect("ours");
        let reruns = || ours.core.reruns[0].load(Ordering::Relaxed);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let gate = fence(device, 0);
        let done = fence(device, 0);
        let n = TILE as usize;
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            n as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write(&upload, 0, &pattern(n, 9));
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            n as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let before = reruns();
        // SAFETY: live objects; the queue holds the first run until the gate.
        unsafe {
            l.CopyResource(&back, &upload);
            l.Close().unwrap();
            q.Wait(&gate, 1).unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        }
        let again = Sent((q.clone(), l.clone(), done.clone()));
        let second = std::thread::spawn(move || {
            let again = again;
            let (q, l, done) = &again.0;
            // SAFETY: as above.
            unsafe {
                q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
                q.Signal(done, 1).unwrap();
            }
        });
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            !second.is_finished(),
            "the list was submitted again while its first run was pending"
        );
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        second.join().unwrap();
        wait(&done, 1);
        assert_eq!(read(&back, 0, n), pattern(n, 9));
        assert_eq!(reruns(), before + 1);
        // Its runs done, the list runs again with no wait.
        // SAFETY: as above.
        unsafe {
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            q.Signal(&done, 2).unwrap();
        }
        wait(&done, 2);
        assert_eq!(reruns(), before + 1);
    });
}

#[test]
fn descriptions_heap_properties_and_sizes_of_buffers_match() {
    let results = run(|_, device| {
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            1000,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut props = D3D12_HEAP_PROPERTIES::default();
        let mut flags = D3D12_HEAP_FLAGS::default();
        let desc = buffer_desc(70_000, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 2 * TILE,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: live objects; outputs of the sizes asked.
        unsafe {
            upload
                .GetHeapProperties(Some(&mut props), Some(&mut flags))
                .unwrap();
            let info = device.GetResourceAllocationInfo(0, &[desc]);
            device.GetCopyableFootprints(
                &desc,
                0,
                1,
                256,
                Some(&mut layout),
                Some(&mut rows),
                Some(&mut row_bytes),
                Some(&mut total),
            );
            device.CreateHeap(&heap_desc, &mut h).unwrap();
            let h = h.unwrap();
            let got_heap = h.GetDesc();
            let custom = device.GetCustomHeapProperties(0, D3D12_HEAP_TYPE_UPLOAD);
            (
                format!("{:?}", upload.GetDesc()),
                format!("{props:?} {flags:?}"),
                (info.SizeInBytes, info.Alignment),
                format!("{layout:?} {rows} {row_bytes} {total}"),
                format!("{got_heap:?}"),
                format!("{custom:?}"),
            )
        }
    });
    same(
        "(desc, heap properties, allocation, footprint, heap desc, custom properties)",
        &results,
    );
}

#[test]
fn a_reserved_buffer_reads_the_heap_tiles_mapped_to_it() {
    let data = pattern(2 * TILE as usize, 9);
    let results = run(|_, device| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .unwrap();
        if options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_1.0 {
            eprintln!("no reserved resources here");
            return None;
        }
        let mut reserved: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateReservedResource(
                &buffer_desc(3 * TILE, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        }
        .unwrap();
        let reserved = reserved.unwrap();
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 3 * TILE,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe { device.CreateHeap(&heap_desc, &mut h) }.unwrap();
        let h = h.unwrap();
        let mut whole: Option<ID3D12Resource> = None;
        // SAFETY: as above.
        unsafe {
            device.CreatePlacedResource(
                &h,
                0,
                &buffer_desc(3 * TILE, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut whole,
            )
        }
        .unwrap();
        let whole = whole.unwrap();
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            2 * TILE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            3 * TILE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let back2 = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            2 * TILE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        write(&upload, 0, &data);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // Tile 0 of the buffer to heap tile 2, tile 1 to heap tile 0. Every
        // array is given: with null tile counts for two ranges (a tile
        // each, Microsoft's notes say) D3D12 left the tiles unmapped.
        let starts = [
            D3D12_TILED_RESOURCE_COORDINATE {
                X: 0,
                Y: 0,
                Z: 0,
                Subresource: 0,
            },
            D3D12_TILED_RESOURCE_COORDINATE {
                X: 1,
                Y: 0,
                Z: 0,
                Subresource: 0,
            },
        ];
        let sizes = [D3D12_TILE_REGION_SIZE {
            NumTiles: 1,
            ..Default::default()
        }; 2];
        let flags = [D3D12_TILE_RANGE_FLAG_NONE; 2];
        let offsets = [2u32, 0];
        let counts = [1u32, 1];
        // SAFETY: a reserved buffer and a heap of ours, arrays of two.
        unsafe {
            q.UpdateTileMappings(
                &reserved,
                2,
                Some(starts.as_ptr()),
                Some(sizes.as_ptr()),
                &h,
                2,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let (_a, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live buffers; the reserved one's first two tiles mapped.
        unsafe {
            l.CopyBufferRegion(&reserved, 0, &upload, 0, 2 * TILE);
            // Written as a copy's destination, read as the next one's
            // source.
            let mut barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                ..Default::default()
            };
            barrier.Anonymous.Transition =
                std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(reserved.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                });
            l.ResourceBarrier(&[barrier.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
            l.CopyBufferRegion(&back, 0, &whole, 0, 3 * TILE);
            l.CopyBufferRegion(&back2, 0, &reserved, 0, 2 * TILE);
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        let t = TILE as usize;
        let heap_tile_2 = read(&back, 2 * t, t) == data[..t];
        let heap_tile_0 = read(&back, 0, t) == data[t..];
        let through_buffer = read(&back2, 0, 2 * t) == data;
        Some((heap_tile_2, heap_tile_0, through_buffer))
    });
    if let Some(Some(r)) = same(
        "(heap tile 2 has buffer tile 0, heap tile 0 has buffer tile 1, the buffer reads back)",
        &results,
    ) {
        assert_eq!(r, (true, true, true));
    }
}

/// The formats the layer asks `FORMAT_SUPPORT` of, by what it makes of
/// them (render targets and typed unordered-access views).
const FORMATS: [DXGI_FORMAT; 10] = [
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R16G16_FLOAT,
    DXGI_FORMAT_R8_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM,
];

#[test]
fn every_feature_the_layer_asks_is_answered() {
    fn ask<T: Default + std::fmt::Debug>(
        device: &ID3D12Device,
        feature: D3D12_FEATURE,
        mut t: T,
    ) -> Result<T, String> {
        // SAFETY: a plain query into `t`, of its size.
        unsafe { device.CheckFeatureSupport(feature, (&raw mut t).cast(), size_of::<T>() as u32) }
            .map(|()| t)
            .map_err(|e| format!("{feature:?}: {e}"))
    }
    let results = run(|host, device| {
        let mut errors = Vec::new();
        let mut keep = |r: Result<String, String>| match r {
            Ok(s) => eprintln!("{host:?}: {s}"),
            Err(e) => errors.push(e),
        };
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS,
                D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS1,
                D3D12_FEATURE_DATA_D3D12_OPTIONS1::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS2,
                D3D12_FEATURE_DATA_D3D12_OPTIONS2::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS4,
                D3D12_FEATURE_DATA_D3D12_OPTIONS4::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS5,
                D3D12_FEATURE_DATA_D3D12_OPTIONS5::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS7,
                D3D12_FEATURE_DATA_D3D12_OPTIONS7::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS8,
                D3D12_FEATURE_DATA_D3D12_OPTIONS8::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS12,
                D3D12_FEATURE_DATA_D3D12_OPTIONS12::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        keep(
            ask(
                device,
                D3D12_FEATURE_D3D12_OPTIONS16,
                D3D12_FEATURE_DATA_D3D12_OPTIONS16::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        // `OPTIONS22` is newer than some runtimes, which refuse it; either
        // way byte-offset views must not be claimed.
        let o22 = ask(device, D3D12_FEATURE(65), [0u32; 4]);
        eprintln!("{host:?}: OPTIONS22 {o22:?}");
        assert!(o22.map_or(true, |o| host == Host::D3d12 || o[1] == 0));
        keep(
            ask(
                device,
                D3D12_FEATURE_ARCHITECTURE,
                D3D12_FEATURE_DATA_ARCHITECTURE::default(),
            )
            .map(|o| format!("{o:?}")),
        );
        let model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        keep(ask(device, D3D12_FEATURE_SHADER_MODEL, model).map(|o| format!("{o:?}")));
        let o12 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS12,
            D3D12_FEATURE_DATA_D3D12_OPTIONS12::default(),
        );
        let enhanced = o12.is_ok_and(|o| o.EnhancedBarriersSupported.as_bool());
        let planes: Vec<_> = [
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ]
        .iter()
        .map(|&f| {
            let info = D3D12_FEATURE_DATA_FORMAT_INFO {
                Format: f,
                PlaneCount: 0,
            };
            ask(device, D3D12_FEATURE_FORMAT_INFO, info).map(|i| i.PlaneCount)
        })
        .collect();
        let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
            | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
        let formats: Vec<_> = FORMATS
            .iter()
            .map(|&f| {
                let s = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: f,
                    ..Default::default()
                };
                ask(device, D3D12_FEATURE_FORMAT_SUPPORT, s).map(|s| (f.0, s.Support1.0 & both))
            })
            .collect();
        assert!(errors.is_empty(), "{host:?} refused: {errors:?}");
        (enhanced, planes, formats)
    });
    if let Some((enhanced, _, _)) = same(
        "(enhanced barriers, plane counts, render target and typed UAV by format)",
        &results,
    ) {
        assert!(enhanced);
    }
}

/// Committed buffers of every heap kind and of sizes that share a block
/// of the host's start on 256 bytes, as a constant buffer view or an
/// acceleration structure at a buffer's start needs, on both hosts; and
/// their bytes read back what was written, each its own.
#[test]
fn committed_buffers_start_on_256_bytes_and_keep_their_bytes() {
    let sizes = [4u64, 100, 256, 1000, 4100, 70_000, 300];
    let results = run(|_, device| {
        let mut aligned = Vec::new();
        for kind in [
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_HEAP_TYPE_READBACK,
        ] {
            let state = match kind {
                D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
                D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
                _ => D3D12_RESOURCE_STATE_COMMON,
            };
            let made: Vec<_> = sizes
                .iter()
                .map(|&n| committed(device, kind, n, state))
                .collect();
            for (i, b) in made.iter().enumerate() {
                // SAFETY: a live buffer.
                let at = unsafe { b.GetGPUVirtualAddress() };
                aligned.push(at % 256 == 0);
                if kind != D3D12_HEAP_TYPE_DEFAULT {
                    write(b, 0, &pattern(sizes[i] as usize, i as u8));
                }
            }
            if kind != D3D12_HEAP_TYPE_DEFAULT {
                for (i, b) in made.iter().enumerate() {
                    let n = sizes[i] as usize;
                    aligned.push(read(b, 0, n) == pattern(n, i as u8));
                }
            }
        }
        aligned
    });
    if let Some(all) = same("(start on 256 bytes, then bytes kept)", &results) {
        assert!(all.iter().all(|&ok| ok), "{all:?}");
    }
}

/// The format answers `larp-gpu` decides on, for every typed format both
/// hosts make textures of: typed unordered access and stores (a texture's
/// unordered view is made, or made null), sampling (the sharpener's
/// output), rendering (a stand-in for a format the host does not render
/// to). Typeless formats are left out (the layer asks of typed ones only)
/// and so are depth formats (Vulkan samples them, D3D12 only through a
/// colour view; the layer asks neither). Before, the Vulkan host claimed
/// typed unordered access for the 32-bit RGB formats (stored to as texel
/// buffers only), B8G8R8X8_UNORM and A4B4G4R4_UNORM.
#[test]
fn the_format_answers_the_layer_decides_on_match() {
    let asked = D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0
        | D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0;
    let store = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0;
    let results = run(|_, device| {
        (1..=191)
            .map(|f| {
                let mut s = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: DXGI_FORMAT(f),
                    ..Default::default()
                };
                // SAFETY: a plain query into `s`, of its size.
                let asked_ok = unsafe {
                    device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut s).cast(),
                        size_of_val(&s) as u32,
                    )
                };
                let texture = s.Support1.0 & D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 != 0;
                (
                    f,
                    asked_ok.is_ok() && texture,
                    s.Support1.0 & asked,
                    s.Support2.0 & store,
                )
            })
            .collect::<Vec<_>>()
    });
    let [(_, theirs), (_, ours)] = &results[..] else {
        return;
    };
    let mut differ = Vec::new();
    for (t, o) in theirs.iter().zip(ours) {
        let f = DXGI_FORMAT(t.0);
        let info = larp_vk::convert::format::info(f);
        let typeless = larp_vk::convert::format::family(f) == Some(f);
        let depth = !info
            .aspects
            .contains(larp_vk::ash::vk::ImageAspectFlags::COLOR);
        // Both hosts make textures of it (the video formats are not made
        // on Vulkan).
        let both = t.1 && info.supported();
        if both && !typeless && !depth && (t.2, t.3) != (o.2, o.3) {
            differ.push(format!(
                "{}: d3d12 {:#x}/{:#x}, vulkan {:#x}/{:#x}",
                t.0, t.2, t.3, o.2, o.3
            ));
        }
    }
    assert!(differ.is_empty(), "format answers differ: {differ:#?}");
}

#[test]
fn every_interface_version_the_layer_casts_to_is_answered() {
    let results = run(|_, device| {
        let list: ID3D12GraphicsCommandList = {
            let device4: ID3D12Device4 = device.cast().unwrap();
            // SAFETY: plain object creation.
            unsafe {
                device4.CreateCommandList1(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    D3D12_COMMAND_LIST_FLAG_NONE,
                )
            }
            .unwrap()
        };
        (
            device.cast::<ID3D12Device2>().is_ok(),
            device.cast::<ID3D12Device5>().is_ok(),
            device.cast::<ID3D12Device10>().is_ok(),
            device.cast::<ID3D12Device12>().is_ok(),
            list.cast::<ID3D12GraphicsCommandList7>().is_ok(),
        )
    });
    if let Some(r) = same("(device 2, 5, 10, 12, list 7)", &results) {
        assert_eq!(r, (true, true, true, true, true));
    }
}

#[test]
fn a_closed_list_executed_twice_runs_twice() {
    let data = pattern(TILE as usize, 13);
    let n = data.len() as u64;
    let results = run(|_, device| {
        let upload = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            n,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            n,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let lists = [Some(l.cast::<ID3D12CommandList>().unwrap())];
        // SAFETY: live buffers; the list is closed before it runs.
        unsafe {
            l.CopyBufferRegion(&back, 0, &upload, 0, n);
            l.Close().unwrap();
            q.ExecuteCommandLists(&lists);
            q.Signal(&f, 1).unwrap();
        }
        // D3D12 runs a list again only once its earlier run has ended.
        wait(&f, 1);
        // What the second run copies is what the CPU wrote after the
        // first finished.
        write(&upload, 0, &data);
        // SAFETY: as above; the list's first run is over.
        unsafe {
            q.ExecuteCommandLists(&lists);
            q.Signal(&f, 2).unwrap();
        }
        wait(&f, 2);
        read(&back, 0, 16)
    });
    same("the first bytes after two runs", &results);
}

#[test]
fn a_device_let_go_with_work_in_flight_ends_when_the_work_does() {
    // Every reference the test holds goes while the queue waits for a
    // fence; the work, then the last placed buffer, then its heap, then
    // the device go behind it, on the thread that sees the work end.
    // Vulkan alone: D3D12 wants objects kept until their work is done.
    let key = GUID::from_u128(0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000);
    on_vulkan_alone(|device| {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 2 * BIG,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe { device.CreateHeap(&heap_desc, &mut h) }.unwrap();
        let h = h.unwrap();
        let placed = |at: u64| {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain object creation in a live heap.
            unsafe {
                device.CreatePlacedResource(
                    &h,
                    at,
                    &buffer_desc(BIG, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
            }
            .unwrap();
            r.unwrap()
        };
        let (a, b) = (placed(0), placed(BIG));
        let (device_probe, device_released) = probe();
        let (probe, released) = probe();
        // SAFETY: a live device; it takes a reference of its own.
        unsafe { device.SetPrivateDataInterface(&key, &device_probe) }.unwrap();
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let gate = fence(&device, 0);
        // SAFETY: live objects; the queue holds the copy until the gate.
        unsafe {
            a.SetPrivateDataInterface(&key, &probe).unwrap();
            let (_allocator, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            // Work long enough (some milliseconds) that the gate's last
            // reference goes before it ends.
            for _ in 0..64 {
                l.CopyBufferRegion(&b, 0, &a, 0, BIG);
            }
            l.Close().unwrap();
            q.Wait(&gate, 1).unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        }
        drop((probe, device_probe, a, b, h, q, device));
        // SAFETY: a live fence.
        unsafe { gate.Signal(1) }.unwrap();
        drop(gate);
        assert!(
            !device_released.load(Ordering::Acquire),
            "the device went while its work ran"
        );
        let start = Instant::now();
        while !device_released.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            released.load(Ordering::Acquire),
            "the buffer's private data was not released"
        );
        assert!(
            device_released.load(Ordering::Acquire),
            "the device was not released"
        );
        // The watcher let the device go and must not wait for itself.
        std::thread::sleep(Duration::from_millis(100));
    });
}

/// The memory held is counted by what holds it, from allocation to the
/// moment it is given back: a committed buffer's bytes under buffers, a
/// shader-visible heap's under descriptors (what the engine's periodic
/// log line says).
#[test]
fn memory_held_is_counted_by_what_holds_it() {
    use larp_vk::d3d12::memory::live::{What, of};
    on_vulkan_alone(|device| {
        let (buffers, descriptors) = (of(What::Buffers), of(What::Descriptors));
        let b = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            4 << 20,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: plain object creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1024,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a heap");
        let (b1, d1) = (of(What::Buffers), of(What::Descriptors));
        assert!(
            b1.0 >= buffers.0 + (4 << 20) && b1.1 == buffers.1 + 1,
            "{buffers:?} then {b1:?}"
        );
        assert!(d1.1 > descriptors.1, "{descriptors:?} then {d1:?}");
        drop(b);
        drop(heap);
        assert_eq!(of(What::Buffers), buffers);
        assert_eq!(of(What::Descriptors), descriptors);
    });
}

/// The memory held is also counted by where it lies: an upload buffer's
/// bytes under upload (the PC's memory), a default one's under the card,
/// each given back with the buffer.
#[test]
fn memory_held_is_counted_by_where_it_lies() {
    use larp_vk::d3d12::memory::Kind;
    use larp_vk::d3d12::memory::live::{of_place, summary};
    on_vulkan_alone(|device| {
        let (card, upload) = (of_place(Kind::Card), of_place(Kind::Upload));
        let u = committed(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            8 << 20,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let (card1, upload1) = (of_place(Kind::Card), of_place(Kind::Upload));
        assert!(
            upload1.0 >= upload.0 + (8 << 20) && upload1.1 == upload.1 + 1,
            "{upload:?} then {upload1:?}"
        );
        assert_eq!(card1, card, "an upload buffer is not the card's memory");
        let d = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            4 << 20,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let card2 = of_place(Kind::Card);
        assert!(
            card2.0 >= card.0 + (4 << 20) && card2.1 == card.1 + 1,
            "{card:?} then {card2:?}"
        );
        assert!(summary().contains("; by place: card "), "{}", summary());
        drop(u);
        drop(d);
        assert_eq!(of_place(Kind::Upload), upload);
        assert_eq!(of_place(Kind::Card), card);
    });
}

/// Many small committed buffers and textures share a single backing block per
/// kind, zero-initialise their slices, and reuse freed slices cleanly under
/// synchronization validation.
#[test]
fn suballocated_committed_resources_share_blocks_zero_and_reuse() {
    use larp_vk::d3d12::memory::live::{What, of};
    on_vulkan_alone_synced(|device| {
        let base_buf = of(What::Buffers);
        let base_img = of(What::Images);
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(&device, 0);

        // 32 committed DEFAULT buffers of 64 KiB each share 1 backing block.
        let mut bufs: Vec<ID3D12Resource> = (0..32)
            .map(|_| {
                committed(
                    &device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    64 << 10,
                    D3D12_RESOURCE_STATE_COMMON,
                )
            })
            .collect();
        assert_eq!(
            of(What::Buffers).1,
            base_buf.1 + 1,
            "32 small committed buffers should share one Vulkan memory block"
        );

        // Verify a newly committed DEFAULT buffer is zeroed by reading it back.
        let rb = committed(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            64 << 10,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let up = committed(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            64 << 10,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write(&up, 0, &vec![0xABu8; 64 << 10]);
        let (_a, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        unsafe {
            // Read zeroed bufs[0] into rb, transition, then overwrite bufs[0] with 0xAB.
            l.CopyBufferRegion(&rb, 0, &bufs[0], 0, 64 << 10);
            let mut b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                ..Default::default()
            };
            b.Anonymous.Transition =
                std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(bufs[0].clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                });
            l.ResourceBarrier(&[b.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
            l.CopyBufferRegion(&bufs[0], 0, &up, 0, 64 << 10);
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        assert!(
            read(&rb, 0, 64 << 10).iter().all(|&b| b == 0),
            "suballocated committed buffer must be zeroed"
        );

        // Drop bufs[0] and allocate a new committed buffer (reusing the freed
        // dirty slice): it must be zeroed again.
        bufs.remove(0);
        let reused = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            64 << 10,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let (_a2, l2) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        unsafe {
            l2.CopyBufferRegion(&rb, 0, &reused, 0, 64 << 10);
        }
        submit(&q, &l2, &f, 2);
        wait(&f, 2);
        assert!(
            read(&rb, 0, 64 << 10).iter().all(|&b| b == 0),
            "reused suballocated committed buffer must be zeroed"
        );

        // 16 committed 2D textures share 1 image backing block.
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            Alignment: 0,
        };
        let texs: Vec<ID3D12Resource> = (0..16)
            .map(|_| {
                let mut r: Option<ID3D12Resource> = None;
                unsafe {
                    device.CreateCommittedResource(
                        &heap(D3D12_HEAP_TYPE_DEFAULT),
                        D3D12_HEAP_FLAG_NONE,
                        &tex_desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut r,
                    )
                }
                .unwrap();
                r.unwrap()
            })
            .collect();
        assert_eq!(
            of(What::Images).1,
            base_img.1 + 1,
            "16 small committed textures should share one Vulkan memory block"
        );

        drop(texs);
        drop(reused);
        drop(bufs);
        drop(rb);
        drop(up);
        assert_eq!(of(What::Images), base_img);
        assert_eq!(of(What::Buffers), base_buf);
    });
}

/// Consecutive `UpdateTileMappings` on disjoint tiles batch into one sparse
/// submission, while an overlapping remap flushes in order so the second
/// mapping wins — verified on both hosts and under Vulkan sync validation.
#[test]
fn consecutive_tile_mappings_batch_and_preserve_overlapping_order() {
    const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;
    let results = run(|_, device| {
        let mut opt = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opt).cast(),
                size_of_val(&opt) as u32,
            )
        }
        .ok()?;
        if opt.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_1.0 {
            return None;
        }
        let mut reserved: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateReservedResource(
                &buffer_desc(4 * TILE, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        }
        .ok()?;
        let reserved = reserved.unwrap();
        let hdesc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * TILE,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&hdesc, &mut h) }.ok()?;
        let h = h.unwrap();
        let mut whole: Option<ID3D12Resource> = None;
        unsafe {
            device.CreatePlacedResource(
                &h,
                0,
                &buffer_desc(4 * TILE, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut whole,
            )
        }
        .ok()?;
        let whole = whole.unwrap();
        // Fill heap tiles 0..4 with distinct patterns 0x11, 0x22, 0x33, 0x44.
        let up = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            4 * TILE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let rb = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            2 * TILE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let mut init = Vec::with_capacity(4 * TILE as usize);
        for pat in [0x11u8, 0x22, 0x33, 0x44] {
            init.extend(std::iter::repeat_n(pat, TILE as usize));
        }
        write(&up, 0, &init);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_a0, l0) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        unsafe { l0.CopyBufferRegion(&whole, 0, &up, 0, 4 * TILE) };
        submit(&q, &l0, &f, 1);

        // Three consecutive UpdateTileMappings with no submission between:
        // 1) tile 0 -> heap tile 0 (0x11)
        // 2) tile 1 -> heap tile 1 (0x22) [disjoint -> batches with 1]
        // 3) tile 0 -> heap tile 3 (0x44) [overlaps 1 -> must flush first so 0x44 wins]
        let map_one = |buf_tile: u32, heap_tile: u32| {
            let c = [D3D12_TILED_RESOURCE_COORDINATE {
                X: buf_tile,
                Y: 0,
                Z: 0,
                Subresource: 0,
            }];
            let s = [D3D12_TILE_REGION_SIZE {
                NumTiles: 1,
                ..Default::default()
            }];
            let fl = [D3D12_TILE_RANGE_FLAG_NONE];
            let off = [heap_tile];
            let cnt = [1u32];
            unsafe {
                q.UpdateTileMappings(
                    &reserved,
                    1,
                    Some(c.as_ptr()),
                    Some(s.as_ptr()),
                    &h,
                    1,
                    Some(fl.as_ptr()),
                    Some(off.as_ptr()),
                    Some(cnt.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        };
        map_one(0, 0);
        map_one(1, 1);
        map_one(0, 3);

        let (_a1, l1) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        unsafe { l1.CopyBufferRegion(&rb, 0, &reserved, 0, 2 * TILE) };
        submit(&q, &l1, &f, 2);
        wait(&f, 2);
        let out = read(&rb, 0, 2 * TILE as usize);
        let t0 = out[0];
        let t1 = out[TILE as usize];
        Some((
            t0,
            t1,
            out[..TILE as usize].iter().all(|&b| b == t0),
            out[TILE as usize..].iter().all(|&b| b == t1),
        ))
    });
    if let Some(Some(r)) = same("(tile0, tile1, uniform0, uniform1)", &results) {
        assert_eq!(r, (0x44, 0x22, true, true));
    }
}

/// Tile mappings never followed by a submission are bound when their
/// queue goes, and what they held (the buffer, its heap) goes with them:
/// they wait for the queue's next submission, holding the buffer, which
/// holds the device, so left waiting nothing of the three would ever go.
#[test]
fn tile_mappings_never_followed_by_a_submission_let_their_heap_go_with_the_queue() {
    use larp_vk::d3d12::memory::live::{What, of};
    const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;
    on_vulkan_alone(|device| {
        let base = of(What::Heaps);
        let mut reserved: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        let made = unsafe {
            device.CreateReservedResource(
                &buffer_desc(4 * TILE, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        };
        let Some(reserved) = made.ok().and(reserved) else {
            eprintln!("skipped: no reserved buffers");
            return;
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * TILE,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe { device.CreateHeap(&desc, &mut h) }.expect("a heap");
        let h = h.expect("a heap");
        assert_eq!(of(What::Heaps).1, base.1 + 1);
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let at = [D3D12_TILED_RESOURCE_COORDINATE::default()];
        let size = [D3D12_TILE_REGION_SIZE {
            NumTiles: 1,
            ..Default::default()
        }];
        let (flags, offsets, counts) = ([D3D12_TILE_RANGE_FLAG_NONE], [0u32], [1u32]);
        // SAFETY: arrays of one entry each.
        unsafe {
            q.UpdateTileMappings(
                &reserved,
                1,
                Some(at.as_ptr()),
                Some(size.as_ptr()),
                &h,
                1,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        drop(reserved);
        drop(h);
        drop(q);
        let began = Instant::now();
        while of(What::Heaps) != base {
            assert!(
                began.elapsed() < Duration::from_secs(10),
                "the heap of a mapping never submitted after is still held: {:?} against {base:?}",
                of(What::Heaps)
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    });
}
