//! Queries, `WriteBufferImmediate`, markers and clock calibration, run on
//! real D3D12 and on D3D12 on Vulkan, on every adapter of this machine
//! (a real device on the DXGI adapter of the same LUID). Each runs with
//! its validation where installed and fails on any error either reports.
//! A device that cannot be made is skipped, said on stderr.

mod d3d12_common;

use std::sync::{Mutex, OnceLock};

use d3d12_common::{Host, committed, fence, list, queue, read, submit, wait, write};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows_core::Interface;

// The CPU's performance counter, D3D12's CPU clock (the crate is built
// without the `windows` feature that declares it).
#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(frequency: *mut i64) -> i32;
}

static SERIAL: Mutex<()> = Mutex::new(());

/// Whether the Vulkan validation layer is installed: asked once.
fn validation() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match larp_vk::Instance::new(true) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("vulkan validation skipped: {e:#}");
            false
        }
    })
}

/// The LUIDs and names of the Vulkan adapters the host runs on.
fn adapters() -> Vec<([u8; 8], String)> {
    let instance = match larp_vk::Instance::new(false) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return Vec::new();
        }
    };
    instance
        .adapters()
        .unwrap_or_default()
        .into_iter()
        .filter(|a| a.caps.missing().is_empty())
        .filter_map(|a| Some((a.luid?, a.name)))
        .collect()
}

fn real_d3d12(luid: [u8; 8]) -> Option<ID3D12Device> {
    static DEBUG: OnceLock<()> = OnceLock::new();
    DEBUG.get_or_init(|| {
        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: a plain query; the layer is on for devices made after.
        match unsafe { D3D12GetDebugInterface(&mut debug) } {
            // SAFETY: before any device of this process is made.
            Ok(()) => debug
                .inspect(|d| unsafe { d.EnableDebugLayer() })
                .map_or((), |_| ()),
            Err(e) => eprintln!("d3d12 debug layer skipped: {e}"),
        }
    });
    let luid = LUID {
        LowPart: u32::from_le_bytes(luid[..4].try_into().ok()?),
        HighPart: i32::from_le_bytes(luid[4..].try_into().ok()?),
    };
    // SAFETY: plain object creation.
    let adapter: IDXGIAdapter1 = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid(luid))
    }
    .ok()?;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain object creation.
    match unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) } {
        Ok(()) => device,
        Err(e) => {
            eprintln!("skipped on d3d12: {e}");
            None
        }
    }
}

fn ours(luid: [u8; 8]) -> Option<ID3D12Device> {
    let options = larp_vk::d3d12::Options {
        validation: validation(),
        luid: Some(luid),
        engine: d3d12_common::engine_options(),
        ..Default::default()
    };
    match larp_vk::d3d12::create_device(&options) {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            None
        }
    }
}

/// The D3D12 debug layer's errors since it was last cleared.
fn debug_errors(q: &ID3D12InfoQueue) -> Vec<String> {
    let mut out = Vec::new();
    // SAFETY: a live info queue; each message read into a buffer of the
    // size the first call says.
    unsafe {
        for i in 0..q.GetNumStoredMessages() {
            let mut size = 0usize;
            if q.GetMessage(i, None, &mut size).is_err() {
                continue;
            }
            let mut buf = vec![0u64; size.div_ceil(8)];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut size).is_ok() {
                let m = &*m;
                if m.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                    || m.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                {
                    let text = std::slice::from_raw_parts(
                        m.pDescription,
                        m.DescriptionByteLength.saturating_sub(1),
                    );
                    out.push(String::from_utf8_lossy(text).into_owned());
                }
            }
        }
    }
    out
}

/// Runs `body` on each host (`hosts`) of each adapter, one test at a
/// time, failing on any validation error; what it gave, per adapter.
fn each<R>(
    hosts: &[Host],
    body: impl Fn(Host, &ID3D12Device) -> R,
) -> Vec<(String, Vec<(Host, R)>)> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (luid, name) in adapters() {
        let mut results = Vec::new();
        for &host in hosts {
            let device = match host {
                Host::D3d12 => real_d3d12(luid),
                Host::Vulkan => ours(luid),
            };
            let Some(device) = device else { continue };
            let info = device.cast::<ID3D12InfoQueue>().ok();
            if let Some(q) = &info {
                // SAFETY: a live info queue.
                unsafe { q.ClearStoredMessages() };
            }
            let before = larp_vk::instance::validation_errors();
            let r = body(host, &device);
            drop(device);
            if let Some(q) = info {
                let errors = debug_errors(&q);
                assert!(
                    errors.is_empty(),
                    "{name}: the d3d12 debug layer reported errors:\n{}",
                    errors.join("\n")
                );
            }
            assert_eq!(
                larp_vk::instance::validation_errors(),
                before,
                "{name}: the vulkan validation layer reported errors:\n{}",
                larp_vk::instance::validation_messages().join("\n")
            );
            results.push((host, r));
        }
        out.push((name, results));
    }
    out
}

const BOTH: [Host; 2] = [Host::D3d12, Host::Vulkan];

/// Every host of each adapter gave the same.
fn same<R: PartialEq + std::fmt::Debug>(what: &str, all: &[(String, Vec<(Host, R)>)]) {
    for (adapter, results) in all {
        for (host, r) in results {
            eprintln!("{what} on {adapter}, {host:?}: {r:?}");
        }
        if let Some((_, first)) = results.first() {
            for (host, r) in &results[1..] {
                assert_eq!(r, first, "{what} on {adapter}: {host:?} differs");
            }
        }
    }
}

fn query_heap(device: &ID3D12Device, kind: D3D12_QUERY_HEAP_TYPE, count: u32) -> ID3D12QueryHeap {
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: kind,
                Count: count,
                NodeMask: 0,
            },
            &mut heap,
        )
    }
    .expect("a query heap");
    heap.expect("a query heap")
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier does not release.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// `n` little-endian 64-bit values from `bytes`.
fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Records into a direct list: the bytes of `fill` copied into a buffer
/// of the card's (64 bytes), `work` with it in `COPY_DEST`, then the
/// buffer copied out; runs it and gives the bytes back.
fn around(
    device: &ID3D12Device,
    fill: &[u8],
    work: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12Resource),
) -> Vec<u8> {
    let size = fill.len() as u64;
    let upload = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    write(&upload, 0, fill);
    let card = committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        size,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        size,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: an open list; the buffers live until the work has run.
    unsafe {
        l.ResourceBarrier(&[transition(
            &card,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        l.CopyBufferRegion(&card, 0, &upload, 0, size);
        // The fill done before `work` writes: writes in one state are not
        // ordered without a barrier between them.
        l.ResourceBarrier(&[transition(
            &card,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.ResourceBarrier(&[transition(
            &card,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
    }
    work(&l, &card);
    // SAFETY: as above.
    unsafe {
        l.ResourceBarrier(&[transition(
            &card,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.CopyBufferRegion(&back, 0, &card, 0, size);
    }
    let f = fence(device, 0);
    submit(&q, &l, &f, 1);
    wait(&f, 1);
    read(&back, 0, size as usize)
}

/// The queue's time stamp frequency.
fn frequency(device: &ID3D12Device) -> u64 {
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: a live queue.
    unsafe { q.GetTimestampFrequency() }.expect("a time stamp frequency")
}

#[test]
fn time_stamps_rise_and_their_frequency_is_plausible() {
    let all = each(&BOTH, |_, device| {
        let heap = query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4);
        let bytes = around(device, &[0xab; 64], |l, card| {
            let big = 16 << 20;
            let src = committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                big,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let dst = committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                big,
                D3D12_RESOURCE_STATE_COMMON,
            );
            // SAFETY: an open list; the heap and buffers live until the
            // work has run (the test waits for it below them).
            unsafe {
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                // Work between the stamps: 16 MiB copied.
                l.ResourceBarrier(&[transition(
                    &dst,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                l.CopyBufferRegion(&dst, 0, &src, 0, big);
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, card, 8);
            }
            std::mem::forget((src, dst));
        });
        let w = words(&bytes);
        let f = frequency(device);
        let (t0, t1, t2) = (w[1], w[2], w[3]);
        let elapsed = t2.wrapping_sub(t0) as f64 / f as f64;
        (
            // Untouched around the three values.
            w[0] == 0xabab_abab_abab_abab && w[4..].iter().all(|&v| v == 0xabab_abab_abab_abab),
            t0 != 0 && t0 <= t1 && t1 <= t2 && t0 < t2,
            (1_000_000..=10_000_000_000).contains(&f),
            elapsed > 0.0 && elapsed < 1.0,
        )
    });
    same(
        "(untouched around, rising, plausible frequency, under a second)",
        &all,
    );
    for (_, results) in &all {
        for (host, r) in results {
            assert_eq!(*r, (true, true, true, true), "{host:?}");
        }
    }
}

#[test]
fn an_occlusion_query_with_no_draw_counts_no_samples() {
    let all = each(&BOTH, |_, device| {
        let heap = query_heap(device, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2);
        let bytes = around(device, &[0xcd; 32], |l, card| {
            // SAFETY: an open direct list; the heap lives until the work
            // has run.
            unsafe {
                l.BeginQuery(&heap, D3D12_QUERY_TYPE_OCCLUSION, 0);
                l.EndQuery(&heap, D3D12_QUERY_TYPE_OCCLUSION, 0);
                l.BeginQuery(&heap, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
                l.EndQuery(&heap, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, card, 0);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1, 1, card, 8);
            }
        });
        words(&bytes)
    });
    same("occlusion counts and what is around them", &all);
    for (_, results) in &all {
        for (_, w) in results {
            assert_eq!(w[..2], [0, 0]);
            assert_eq!(w[2..], [0xcdcd_cdcd_cdcd_cdcd; 2]);
        }
    }
}

#[test]
fn write_buffer_immediate_writes_each_value_in_each_mode() {
    // A new buffer (zeros), the writes, then copied out: what D3D12 has
    // `larp-gpu` do (`host.rs`, a dword zeroed between barriers).
    let all = each(&BOTH, |_, device| {
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            32,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            32,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let l2: ID3D12GraphicsCommandList2 = l.cast().expect("a list 2");
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let params = [
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at,
                Value: 0xdead_beef,
            },
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + 12,
                Value: 7,
            },
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + 28,
                Value: 0x0102_0304,
            },
        ];
        let modes = [
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
        ];
        // The same with no modes: all DEFAULT.
        let plain = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + 20,
            Value: 42,
        }];
        // SAFETY: an open list; the buffers live until the work has run.
        unsafe {
            l.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            l2.WriteBufferImmediate(3, params.as_ptr(), Some(modes.as_ptr()));
            l2.WriteBufferImmediate(1, plain.as_ptr(), None);
            l.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyBufferRegion(&back, 0, &card, 0, 32);
        }
        let f = fence(device, 0);
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        read(&back, 0, 32)
    });
    same("the bytes after WriteBufferImmediate", &all);
    for (_, results) in &all {
        for (_, b) in results {
            let dword = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            assert_eq!(dword(0), 0xdead_beef);
            assert_eq!(dword(12), 7);
            assert_eq!(dword(20), 42);
            assert_eq!(dword(28), 0x0102_0304);
            assert_eq!(dword(4), 0);
        }
    }
}

#[test]
fn the_clock_calibration_keeps_pace_with_the_cpus_clock() {
    let all = each(&BOTH, |_, device| {
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (mut g0, mut c0, mut g1, mut c1) = (0, 0, 0, 0);
        let mut qpc_freq = 0i64;
        let mut now = 0i64;
        // SAFETY: a live queue; plain counter queries into locals.
        unsafe {
            assert_ne!(QueryPerformanceFrequency(&mut qpc_freq), 0);
            q.GetClockCalibration(&mut g0, &mut c0)
                .expect("a calibration");
            std::thread::sleep(std::time::Duration::from_millis(100));
            q.GetClockCalibration(&mut g1, &mut c1)
                .expect("a calibration");
            assert_ne!(QueryPerformanceCounter(&mut now), 0);
        }
        let gpu = g1.wrapping_sub(g0) as f64 / frequency(device) as f64;
        let cpu = c1.wrapping_sub(c0) as f64 / qpc_freq as f64;
        let behind = (now as u64).wrapping_sub(c1) as f64 / qpc_freq as f64;
        eprintln!("gpu {gpu:.6} s, cpu {cpu:.6} s, the counter {behind:.6} s past the second");
        (
            cpu > 0.09 && cpu < 1.0,
            (gpu / cpu - 1.0).abs() < 0.02,
            (0.0..0.5).contains(&behind),
        )
    });
    same(
        "(cpu interval, gpu keeps pace, the cpu stamp is the performance counter)",
        &all,
    );
    for (_, results) in &all {
        for (host, r) in results {
            assert_eq!(*r, (true, true, true), "{host:?}");
        }
    }
}

#[test]
fn a_query_never_ended_resolves_as_zero_on_vulkan() {
    each(&[Host::Vulkan], |_, device| {
        let heap = query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 3);
        let bytes = around(device, &[0xef; 24], |l, card| {
            // SAFETY: an open list; the heap lives until the work has run.
            unsafe {
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, card, 0);
            }
        });
        let w = words(&bytes);
        assert_eq!(w[0], 0, "query 0 was never ended");
        assert_ne!(w[1], 0, "query 1 was");
        assert_eq!(w[2], 0, "query 2 was never ended");
    });
}

#[test]
fn a_query_ended_every_frame_is_reset_each_time_and_resolves_each_time() {
    // The same list run three times, ending the same query each time:
    // each run's value is later than the last.
    let all = each(&BOTH, |_, device| {
        let heap = query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1);
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            8,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let mut seen = Vec::new();
        for frame in 1..=3u64 {
            // SAFETY: an open list on its allocator, reset once its last
            // run has finished (waited for below).
            unsafe {
                if frame > 1 {
                    allocator.Reset().expect("reset");
                    l.Reset(&allocator, None).expect("reset");
                }
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, &back, 0);
            }
            submit(&q, &l, &f, frame);
            wait(&f, frame);
            seen.push(words(&read(&back, 0, 8))[0]);
        }
        seen.windows(2).all(|p| p[0] < p[1])
    });
    same("each frame's stamp later than the last", &all);
    for (_, results) in &all {
        for (host, rising) in results {
            assert!(rising, "{host:?}");
        }
    }
}

#[test]
fn markers_and_events_on_lists_and_queues_never_leave_labels_unmatched() {
    each(&[Host::Vulkan], |_, device| {
        let wide: Vec<u16> = "a marker\0".encode_utf16().collect();
        let narrow = b"an event\0";
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // SAFETY: an open list and a live queue; the texts live across
        // the calls.
        unsafe {
            l.SetMarker(0, Some(wide.as_ptr().cast()), 2 * wide.len() as u32);
            l.BeginEvent(1, Some(narrow.as_ptr().cast()), narrow.len() as u32);
            l.BeginEvent(0, Some(wide.as_ptr().cast()), 2 * wide.len() as u32);
            l.EndEvent();
            // One more end than begins, and one begin left open: both
            // made whole for Vulkan.
            l.EndEvent();
            l.EndEvent();
            l.BeginEvent(2, None, 0);
            q.SetMarker(0, Some(wide.as_ptr().cast()), 2 * wide.len() as u32);
            q.BeginEvent(0, Some(wide.as_ptr().cast()), 2 * wide.len() as u32);
            q.EndEvent();
            q.EndEvent();
        }
        submit(&q, &l, &f, 1);
        wait(&f, 1);
    });
}

#[test]
fn queries_misused_are_refused_at_close() {
    each(&[Host::Vulkan], |_, device| {
        let heap = query_heap(device, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2);
        let stamps = query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2);
        let (_a, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: an open list; nothing is executed.
        unsafe {
            // A time stamp is not begun, and an index past the heap.
            l.BeginQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            // Ended without being begun.
            l.EndQuery(&heap, D3D12_QUERY_TYPE_OCCLUSION, 0);
            // Left open at close: ended there.
            l.BeginQuery(&heap, D3D12_QUERY_TYPE_OCCLUSION, 1);
            assert!(l.Close().is_err());
        }
        // A copy-queue time stamp heap is refused: no time stamps there.
        let mut copy: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        let made = unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
                    Count: 1,
                    NodeMask: 0,
                },
                &mut copy,
            )
        };
        assert!(made.is_err());
    });
}
