//! The swap chain of D3D12 on Vulkan (`larp_vk::d3d12::create_swap_chain`)
//! against DXGI's on real D3D12, with a real window: small, shown without
//! taking focus, destroyed at the end of each test. Skipped, said on
//! stderr, where no window can be made (no window station) or no device.

mod d3d12_common;

use std::mem::ManuallyDrop;
use std::sync::Once;

use d3d12_common::rax::through_rax;
use d3d12_common::*;
use larp_vk::ash::vk;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows_core::{Interface, w};

// ---------------------------------------------------------------------
// The window.

unsafe extern "system" fn window_proc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    // SAFETY: the system's own handling of a message to our window.
    unsafe { DefWindowProcW(h, m, w, l) }
}

/// A small window of this thread, shown without taking focus or a place
/// on the task bar, destroyed on drop.
struct Window(HWND);

impl Window {
    /// A window whose client area is `w` by `h`; `None` (said on stderr)
    /// where none can be made.
    fn new(w: i32, h: i32) -> Option<Window> {
        static CLASS: Once = Once::new();
        // SAFETY: plain window creation on this thread.
        unsafe {
            let module = GetModuleHandleW(None).ok()?;
            CLASS.call_once(|| {
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(window_proc),
                    hInstance: module.into(),
                    lpszClassName: w!("larp-vk swap chain test"),
                    ..Default::default()
                };
                RegisterClassW(&wc);
            });
            let mut r = RECT {
                left: 0,
                top: 0,
                right: w,
                bottom: h,
            };
            let _ = AdjustWindowRectEx(&mut r, WS_OVERLAPPEDWINDOW, false, WS_EX_TOOLWINDOW);
            let made = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("larp-vk swap chain test"),
                w!("larp-vk swap chain test"),
                WS_OVERLAPPEDWINDOW,
                24,
                24,
                r.right - r.left,
                r.bottom - r.top,
                None,
                None,
                Some(module.into()),
                None,
            );
            match made {
                Ok(hwnd) => {
                    let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                    pump();
                    Some(Window(hwnd))
                }
                Err(e) => {
                    eprintln!("skipped: no window ({e})");
                    None
                }
            }
        }
    }

    fn minimise(&self) {
        // SAFETY: our window.
        unsafe {
            let _ = ShowWindow(self.0, SW_SHOWMINNOACTIVE);
        }
        pump();
    }

    fn restore(&self) {
        // SAFETY: our window.
        unsafe {
            let _ = ShowWindow(self.0, SW_SHOWNOACTIVATE);
        }
        pump();
    }

    /// Gives the window a client area of `w` by `h`, without activating
    /// it.
    fn resize(&self, w: i32, h: i32) {
        let mut r = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        // SAFETY: our window.
        unsafe {
            let _ = AdjustWindowRectEx(&mut r, WS_OVERLAPPEDWINDOW, false, WS_EX_TOOLWINDOW);
            let _ = SetWindowPos(
                self.0,
                None,
                0,
                0,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            );
        }
        pump();
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: our window, on the thread that made it.
        unsafe {
            let _ = DestroyWindow(self.0);
        }
        pump();
    }
}

/// Handles the messages waiting for this thread's windows.
fn pump() {
    let mut m = MSG::default();
    // SAFETY: the plain message loop.
    unsafe {
        while PeekMessageW(&mut m, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&m);
            DispatchMessageW(&m);
        }
    }
}

// ---------------------------------------------------------------------
// The two hosts.

/// A real D3D12 device on the adapter of LUID `luid`, *without* the
/// debug layer: with it on, the system's DXGI ends the process (exit code
/// 2173, no message) whenever a swap chain's buffers are let go, in
/// `ResizeBuffers` or the swap chain's release, even in a program of
/// nothing else. DXGI's side is the reference here, not what is tested.
fn reference(luid: windows::Win32::Foundation::LUID) -> Option<ID3D12Device> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid).ok()?;
        let mut device: Option<ID3D12Device> = None;
        match windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(
            &adapter,
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
            &mut device,
        ) {
            Ok(()) => device,
            Err(e) => {
                eprintln!("skipped on d3d12: {e}");
                None
            }
        }
    }
}

/// Runs `body` on real D3D12 with DXGI's swap chain and on ours, as
/// `run` does but with [`reference`]'s device; fails where the Vulkan
/// validation layer reported an error.
fn both<R>(body: impl Fn(Host, &ID3D12Device) -> R) -> Vec<(Host, R)> {
    let mut out = Vec::new();
    on_vulkan_alone(|device| {
        // SAFETY: a live device.
        let luid = unsafe { device.GetAdapterLuid() };
        if let Some(real) = reference(luid) {
            out.push((Host::D3d12, body(Host::D3d12, &real)));
        }
        out.push((Host::Vulkan, body(Host::Vulkan, &device)));
    });
    out
}

// ---------------------------------------------------------------------
// Swap chains on either host.

const TEARING: DXGI_SWAP_CHAIN_FLAG = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

fn desc(w: u32, h: u32, format: DXGI_FORMAT, count: u32) -> DXGI_SWAP_CHAIN_DESC1 {
    DXGI_SWAP_CHAIN_DESC1 {
        Width: w,
        Height: h,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: count,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        Flags: TEARING.0 as u32,
        ..Default::default()
    }
}

/// A swap chain of `host` on `queue` for `window`: DXGI's on real D3D12,
/// ours on Vulkan.
fn swap_chain(
    host: Host,
    queue: &ID3D12CommandQueue,
    window: &Window,
    d: &DXGI_SWAP_CHAIN_DESC1,
) -> IDXGISwapChain3 {
    match host {
        // SAFETY: plain object creation for our window.
        Host::D3d12 => unsafe {
            let factory: IDXGIFactory2 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("a DXGI factory");
            factory
                .CreateSwapChainForHwnd(queue, window.0, d, None, None)
                .expect("a DXGI swap chain")
                .cast()
                .expect("IDXGISwapChain3")
        },
        Host::Vulkan => {
            larp_vk::d3d12::create_swap_chain(queue, window.0, d).expect("a swap chain on Vulkan")
        }
    }
}

/// A present's answer and the index after it.
fn present(sc: &IDXGISwapChain3, interval: u32, flags: DXGI_PRESENT) -> (i32, u32) {
    // SAFETY: a live swap chain.
    unsafe {
        let hr = sc.Present(interval, flags);
        (hr.0, sc.GetCurrentBackBufferIndex())
    }
}

fn code<T>(r: windows_core::Result<T>) -> i32 {
    r.map_or_else(|e| e.code().0, |_| 0)
}

/// A legacy transition of all of `r`.
fn transition(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        ..Default::default()
    };
    b.Anonymous.Transition = ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        StateBefore: before,
        StateAfter: after,
    });
    // SAFETY: a live resource in `before`.
    unsafe {
        list.ResourceBarrier(&[b.clone()]);
        let mut t = ManuallyDrop::into_inner(b.Anonymous.Transition);
        ManuallyDrop::drop(&mut t.pResource);
    }
}

/// A copy location of subresource 0 of `r`.
fn at_texture(r: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

/// A copy location of a `w` by `h` image of `format` at the start of
/// buffer `r`, rows `pitch` bytes apart.
fn at_buffer(
    r: &ID3D12Resource,
    format: DXGI_FORMAT,
    w: u32,
    h: u32,
    pitch: u32,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: w,
                    Height: h,
                    Depth: 1,
                    RowPitch: pitch,
                },
            },
        },
    }
}

fn copy(
    list: &ID3D12GraphicsCommandList,
    mut dst: D3D12_TEXTURE_COPY_LOCATION,
    mut src: D3D12_TEXTURE_COPY_LOCATION,
) {
    // SAFETY: live resources in the states the copy wants; the locations'
    // references are let go after.
    unsafe {
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
    }
}

fn bytes_per_pixel(format: DXGI_FORMAT) -> u32 {
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        8
    } else {
        4
    }
}

/// What a frame is drawn with: a queue, a fence, a list, a render target
/// view heap.
struct Frames {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    rtv: ID3D12DescriptorHeap,
}

impl Frames {
    fn new(device: &ID3D12Device) -> Frames {
        let (allocator, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: the list starts open.
        unsafe { list.Close() }.expect("closed");
        // SAFETY: plain object creation.
        let rtv = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .expect("a view heap");
        Frames {
            device: device.clone(),
            queue: queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT),
            fence: fence(device, 0),
            value: 0,
            allocator,
            list,
            rtv,
        }
    }

    /// Records with `body` into the list, runs it and waits.
    fn run(&mut self, body: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: the previous run was waited for.
        unsafe {
            self.allocator.Reset().expect("reset");
            self.list.Reset(&self.allocator, None).expect("reset");
        }
        body(&self.list);
        self.value += 1;
        submit(&self.queue, &self.list, &self.fence, self.value);
        wait(&self.fence, self.value);
    }

    /// Clears `back` (in `PRESENT`) to `color`.
    fn clear(&mut self, back: &ID3D12Resource, color: [f32; 4]) {
        // SAFETY: a live heap.
        let h = unsafe { self.rtv.GetCPUDescriptorHandleForHeapStart() };
        let device = self.device.clone();
        self.run(|l| {
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            // SAFETY: a live target and a handle of the heap.
            unsafe {
                device.CreateRenderTargetView(back, None, h);
                l.ClearRenderTargetView(h, &color, None);
            }
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PRESENT,
            );
        });
    }

    /// Copies an image of `pattern(seed)` into `back` (in `PRESENT`).
    fn copy_into(&mut self, back: &ID3D12Resource, seed: u8) {
        // SAFETY: a live resource.
        let d = unsafe { back.GetDesc() };
        let (w, h) = (d.Width as u32, d.Height);
        let pitch = (w * bytes_per_pixel(d.Format)).next_multiple_of(256);
        let up = committed(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            u64::from(pitch * h),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write(&up, 0, &pattern((pitch * h) as usize, seed));
        self.run(|l| {
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            copy(l, at_texture(back), at_buffer(&up, d.Format, w, h, pitch));
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            );
        });
    }

    /// The rows of `back` (in `PRESENT`), without their padding.
    fn read(&mut self, back: &ID3D12Resource) -> Vec<u8> {
        // SAFETY: a live resource.
        let d = unsafe { back.GetDesc() };
        let (w, h) = (d.Width as u32, d.Height);
        let row = w * bytes_per_pixel(d.Format);
        let pitch = row.next_multiple_of(256);
        let rb = committed(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            u64::from(pitch * h),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        self.run(|l| {
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            copy(l, at_buffer(&rb, d.Format, w, h, pitch), at_texture(back));
            transition(
                l,
                back,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_PRESENT,
            );
        });
        let all = read(&rb, 0, (pitch * h) as usize);
        all.chunks(pitch as usize)
            .flat_map(|r| r[..row as usize].to_vec())
            .collect()
    }
}

fn current(sc: &IDXGISwapChain3) -> ID3D12Resource {
    // SAFETY: a live swap chain; its current buffer.
    unsafe { sc.GetBuffer(sc.GetCurrentBackBufferIndex()) }.expect("the current buffer")
}

fn presentation(sc: &IDXGISwapChain3) -> larp_vk::d3d12::swapchain::Presentation {
    larp_vk::vendor::interop::presentation(&sc.cast().expect("IDXGISwapChain"))
        .expect("our swap chain")
}

const FORMATS: [DXGI_FORMAT; 4] = [
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
];

// ---------------------------------------------------------------------
// The tests.

#[test]
fn the_back_buffer_index_and_the_answers_to_presents_and_resizes_are_dxgis() {
    let results = both(|host, device| {
        let Some(window) = Window::new(160, 120) else {
            return Vec::new();
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let sc = swap_chain(
            host,
            &q,
            &window,
            &desc(0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 2),
        );
        let mut log: Vec<(&str, i32, u32)> = Vec::new();
        let mut note = |what, (hr, index)| log.push((what, hr, index));
        // SAFETY: a live swap chain.
        unsafe {
            let d = sc.GetDesc1().expect("its description");
            note("made: width", (d.Width as i32, d.BufferCount));
            note(
                "made: height",
                (d.Height as i32, sc.GetCurrentBackBufferIndex()),
            );
        }
        for _ in 0..3 {
            note("tearing", present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING));
        }
        note("interval 1", present(&sc, 1, DXGI_PRESENT(0)));
        note("interval 0", present(&sc, 0, DXGI_PRESENT(0)));
        note(
            "tearing at interval 1",
            present(&sc, 1, DXGI_PRESENT_ALLOW_TEARING),
        );
        note("test", present(&sc, 0, DXGI_PRESENT_TEST));
        window.minimise();
        note("minimised", present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING));
        note("minimised", present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING));
        note("minimised test", present(&sc, 0, DXGI_PRESENT_TEST));
        window.restore();
        note("restored", present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING));
        // SAFETY: a live swap chain; each buffer asked for is let go
        // before the resize that needs it gone.
        unsafe {
            note("buffer 5", (code(sc.GetBuffer::<ID3D12Resource>(5)), 0));
            let held: ID3D12Resource = sc.GetBuffer(1).expect("buffer 1");
            let r = sc.ResizeBuffers(0, 100, 80, DXGI_FORMAT_UNKNOWN, TEARING);
            note(
                "resize while held",
                (code(r), sc.GetCurrentBackBufferIndex()),
            );
            drop(held);
            let r = sc.ResizeBuffers(0, 100, 80, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0));
            note("resize without tearing", (code(r), 0));
            let r = sc.ResizeBuffers(3, 0, 0, DXGI_FORMAT_B8G8R8A8_UNORM, TEARING);
            note("resize", (code(r), sc.GetCurrentBackBufferIndex()));
            let d = sc.GetDesc1().expect("its description");
            note("resized: width", (d.Width as i32, d.BufferCount));
            note("resized: format", (d.Format.0, d.Height));
            let b: ID3D12Resource = sc.GetBuffer(2).expect("buffer 2");
            let bd = b.GetDesc();
            note(
                "buffer 2",
                (bd.Format.0, bd.Width as u32 * 1000 + bd.Height),
            );
        }
        for _ in 0..4 {
            note("three buffers", present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING));
        }
        // SAFETY: a live swap chain.
        unsafe {
            note("presents", (0, sc.GetLastPresentCount().expect("a count")));
            // DXGI grants exclusive full screen to a window in the
            // foreground and answers NOT_CURRENTLY_AVAILABLE otherwise:
            // which one depends on the desktop (the test's window shows
            // without being activated, but takes the foreground where
            // nothing else holds it). Ours always refuses. Granted, it is
            // given back at once: a swap chain released in full screen
            // ends the process (DXGI's rule, "you may not release a swap
            // chain in full-screen mode").
            let r = code(sc.SetFullscreenState(true, None));
            if r == 0 {
                sc.SetFullscreenState(false, None)
                    .expect("windowed again after full screen");
            }
            let refused_or_granted = r == 0 || r == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE.0;
            note(
                "full screen refused or granted",
                (i32::from(refused_or_granted), 0),
            );
            note("latency", (code(sc.GetMaximumFrameLatency()), 0));
            let d0 = sc.GetDesc().expect("its description");
            note("windowed", (d0.Windowed.0, d0.BufferUsage.0));
            note("device", (code(sc.GetDevice::<ID3D12Device>()), 0));
        }
        drop(sc);
        log.into_iter()
            .map(|(what, hr, i)| format!("{what}: {hr:#010x} {i}"))
            .collect::<Vec<_>>()
    });
    same("presents and resizes", &results);
}

#[test]
fn frames_cleared_and_copied_into_the_back_buffers_are_presented_in_every_format_and_mode() {
    on_vulkan_alone(|device| {
        let Some(window) = Window::new(128, 96) else {
            return;
        };
        let mut frames = Frames::new(&device);
        for format in FORMATS {
            let sc = swap_chain(Host::Vulkan, &frames.queue, &window, &desc(0, 0, format, 2));
            let mut generation = 0;
            for (interval, flags, mode) in [
                (0, DXGI_PRESENT_ALLOW_TEARING, "tearing"),
                (0, DXGI_PRESENT(0), "latest"),
                (1, DXGI_PRESENT(0), "vsync"),
            ] {
                for frame in 0..3u8 {
                    let back = current(&sc);
                    if frame % 2 == 0 {
                        frames.clear(&back, [0.25, 0.5, f32::from(frame) / 4.0, 1.0]);
                    } else {
                        frames.copy_into(&back, frame);
                    }
                    drop(back);
                    let (hr, _) = present(&sc, interval, flags);
                    assert_eq!(
                        hr, 0,
                        "format {}, {mode}: Present answered {hr:#x}",
                        format.0
                    );
                }
                let p = presentation(&sc);
                assert!(p.swapchain != vk::SwapchainKHR::null());
                assert!(
                    p.generation > generation,
                    "a change of mode makes the swapchain again"
                );
                generation = p.generation;
                if mode == "vsync" {
                    assert_eq!(p.present_mode.as_raw(), vk::PresentModeKHR::FIFO.as_raw());
                }
                eprintln!(
                    "format {} {mode}: shown as format {} in colour space {}, present mode {}",
                    format.0,
                    p.format.format.as_raw(),
                    p.format.color_space.as_raw(),
                    p.present_mode.as_raw()
                );
            }
        }
    });
}

/// A back buffer is a resource made otherwise than by the device: its
/// A swap chain and its back buffers answer `QueryInterface` as DXGI's
/// and D3D12's do: none of `IInspectable`, `IAgileObject` and `IMarshal`
/// (`query_interface.rs` for the other kinds of object).
#[test]
fn a_swap_chain_and_its_buffers_answer_query_interface_as_dxgis_do() {
    let results = both(|host, device| {
        let Some(window) = Window::new(64, 48) else {
            return Vec::new();
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let sc = swap_chain(
            host,
            &q,
            &window,
            &desc(64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 2),
        );
        // SAFETY: a live swap chain of two buffers.
        let buffer: ID3D12Resource = unsafe { sc.GetBuffer(0) }.expect("a back buffer");
        vec![
            ("swap chain", answers(&sc.cast().unwrap())),
            ("back buffer", answers(&buffer.cast().unwrap())),
        ]
    });
    for (host, kinds) in &results {
        for (kind, answered) in kinds {
            assert_answers_as_d3d12(&format!("{host:?}: the {kind}"), answered);
        }
    }
    same("what a swap chain and its buffer answer", &results);
}

/// What the swap chain's methods with an out-pointer answer, and whether
/// they leave it null (it set first to a value that is no object), as
/// DXGI's (`out_pointers.rs` for the device's).
#[test]
fn a_swap_chains_methods_leave_their_out_pointers_as_dxgis_do() {
    const SET: *mut core::ffi::c_void = 0x10 as *mut _;
    let results = both(|host, device| {
        let Some(window) = Window::new(64, 48) else {
            return Vec::new();
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let sc = swap_chain(
            host,
            &q,
            &window,
            &desc(64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 2),
        );
        let sc1: IDXGISwapChain1 = sc.cast().expect("IDXGISwapChain1");
        let mut out = Vec::new();
        let mut call =
            |name: &'static str,
             f: &mut dyn FnMut(*mut *mut core::ffi::c_void) -> windows_core::HRESULT| {
                let mut p = SET;
                let hr = f(&mut p);
                if hr.is_ok() && !p.is_null() && p != SET {
                    // SAFETY: the reference the call handed out.
                    drop(unsafe { windows_core::IUnknown::from_raw(p) });
                }
                out.push((name, hr.0, p.is_null()));
            };
        let v = sc1.vtable();
        let raw = sc1.as_raw();
        let resource = ID3D12Resource::IID;
        let nothing = windows_core::GUID::from_u128(0x6c61_7270_6e6f_7468_696e_6700_0000_0003);
        // SAFETY: each call through the swap chain's table with the
        // arguments its slot takes.
        unsafe {
            call("GetContainingOutput", &mut |p| {
                (v.base__.GetContainingOutput)(raw, p)
            });
            call("GetRestrictToOutput", &mut |p| {
                (v.GetRestrictToOutput)(raw, p)
            });
            call("GetBuffer past the last", &mut |p| {
                (v.base__.GetBuffer)(raw, 7, &resource, p)
            });
            call("GetBuffer of no interface", &mut |p| {
                (v.base__.GetBuffer)(raw, 0, &nothing, p)
            });
            call("GetCoreWindow", &mut |p| {
                (v.GetCoreWindow)(raw, &nothing, p)
            });
            call("GetParent of no interface", &mut |p| {
                (v.base__.base__.base__.GetParent)(raw, &nothing, p)
            });
            call("GetDevice of no interface", &mut |p| {
                (v.base__.base__.GetDevice)(raw, &nothing, p)
            });
        }
        out
    });
    for (host, calls) in &results {
        for (name, hr, nulled) in calls {
            eprintln!("{host:?}: {name}: {hr:#x}, out-pointer null {nulled}");
        }
    }
    same("what each of the swap chain's calls leaves", &results);
}

/// `GetDesc` and `GetDesc1` return their result's address as C++ calls
/// them, as every resource's do (`struct_return.rs`).
#[test]
fn a_back_buffers_descriptions_are_returned_at_the_address_given_as_cpp_calls_them() {
    let results = both(|host, device| {
        let Some(window) = Window::new(64, 48) else {
            return Vec::new();
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let sc = swap_chain(
            host,
            &q,
            &window,
            &desc(64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 2),
        );
        let mut called = Vec::new();
        for i in 0..2 {
            // SAFETY: a live swap chain of two buffers.
            let b: ID3D12Resource = unsafe { sc.GetBuffer(i) }.expect("a back buffer");
            called.extend(through_rax!(
                b, ID3D12Resource::GetDesc -> D3D12_RESOURCE_DESC, (),
                [ID3D12Resource, ID3D12Resource1, ID3D12Resource2],
                |o| o.GetDesc()
            ));
            if let Ok(b2) = b.cast::<ID3D12Resource2>() {
                called.extend(through_rax!(
                    b2, ID3D12Resource2::GetDesc1 -> D3D12_RESOURCE_DESC1, (),
                    [ID3D12Resource2],
                    |o| o.GetDesc1()
                ));
            }
        }
        called
    });
    for (host, called) in &results {
        eprintln!("{host:?}: called through {called:?}");
    }
    if let Some((_, called)) = results.iter().find(|(h, _)| *h == Host::Vulkan)
        && !called.is_empty()
    {
        let one = [
            "ID3D12Resource",
            "ID3D12Resource1",
            "ID3D12Resource2",
            "ID3D12Resource2",
        ];
        assert_eq!(called, &[one, one].concat());
    }
}

#[test]
fn a_back_buffer_holds_what_was_cleared_and_copied_into_it_until_it_is_presented() {
    for format in FORMATS {
        let results = both(|host, device| {
            let Some(window) = Window::new(96, 64) else {
                return Vec::new();
            };
            let mut frames = Frames::new(device);
            let sc = swap_chain(host, &frames.queue, &window, &desc(40, 24, format, 2));
            let first = current(&sc);
            frames.clear(&first, [0.25, 0.5, 0.75, 1.0]);
            let cleared = frames.read(&first);
            drop(first);
            assert_eq!(present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
            let second = current(&sc);
            frames.copy_into(&second, 9);
            let copied = frames.read(&second);
            drop(second);
            assert_eq!(present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
            [cleared, copied].concat()
        });
        let all = same(
            &format!("format {}: the buffers' bytes", format.0),
            &results,
        );
        assert!(all.is_none_or(|b| !b.is_empty() && b.iter().any(|&x| x != 0)));
    }
}

#[test]
fn a_swap_chain_follows_resizes_of_its_buffers_and_of_its_window() {
    on_vulkan_alone(|device| {
        let Some(window) = Window::new(120, 80) else {
            return;
        };
        let mut frames = Frames::new(&device);
        let sc = swap_chain(
            Host::Vulkan,
            &frames.queue,
            &window,
            &desc(0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 2),
        );
        let show = |frames: &mut Frames, sc: &IDXGISwapChain3, seed: u8| {
            let back = current(sc);
            frames.copy_into(&back, seed);
            drop(back);
            assert_eq!(present(sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
        };
        show(&mut frames, &sc, 1);
        let p = presentation(&sc);
        assert_eq!((p.extent.width, p.extent.height), (120, 80));
        // Buffers larger than the window, of another format: stretched
        // over it, in the window's size.
        // SAFETY: no buffer is held.
        unsafe { sc.ResizeBuffers(3, 300, 200, DXGI_FORMAT_R10G10B10A2_UNORM, TEARING) }
            .expect("resized");
        // SAFETY: a live swap chain.
        let b: ID3D12Resource = unsafe { sc.GetBuffer(2) }.expect("buffer 2");
        // SAFETY: a live resource.
        let d = unsafe { b.GetDesc() };
        assert_eq!(
            (d.Width, d.Height, d.Format),
            (300, 200, DXGI_FORMAT_R10G10B10A2_UNORM)
        );
        drop(b);
        for seed in 2..5 {
            show(&mut frames, &sc, seed);
        }
        let before = presentation(&sc).generation;
        // The window resized: the swapchain is out of date or suboptimal
        // and made again for the new size; the buffers stay.
        window.resize(200, 150);
        for seed in 5..9 {
            show(&mut frames, &sc, seed);
        }
        let p = presentation(&sc);
        assert!(p.generation > before);
        assert_eq!((p.extent.width, p.extent.height), (200, 150));
        // Minimised: nothing shown, the index turns, the swapchain stays.
        window.minimise();
        // SAFETY: a live swap chain.
        let index = unsafe { sc.GetCurrentBackBufferIndex() };
        assert_eq!(
            present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING),
            (0, (index + 1) % 3)
        );
        assert_eq!(presentation(&sc).generation, p.generation);
        window.restore();
        for seed in 9..12 {
            show(&mut frames, &sc, seed);
        }
    });
}

#[test]
fn colour_spaces_are_set_where_dxgi_and_the_surface_take_them() {
    on_vulkan_alone(|device| {
        let Some(window) = Window::new(96, 64) else {
            return;
        };
        let mut frames = Frames::new(&device);
        for format in FORMATS {
            let sc = swap_chain(Host::Vulkan, &frames.queue, &window, &desc(0, 0, format, 2));
            for cs in [
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
                DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
                DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
                DXGI_COLOR_SPACE_YCBCR_FULL_G22_NONE_P709_X601,
            ] {
                // SAFETY: a live swap chain.
                let (support, set) =
                    unsafe { (sc.CheckColorSpaceSupport(cs), sc.SetColorSpace1(cs)) };
                let support = support.expect("an answer");
                let on = support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32 != 0;
                eprintln!("format {} colour space {}: {on}", format.0, cs.0);
                assert_eq!(
                    on,
                    set.is_ok(),
                    "SetColorSpace1 answers as the support said"
                );
                if on {
                    assert!(larp_vk::d3d12::swapchain::dxgi_supports(format, cs));
                } else {
                    assert_eq!(
                        set.unwrap_err().code(),
                        windows::Win32::Foundation::E_INVALIDARG
                    );
                }
                if format != DXGI_FORMAT_R16G16B16A16_FLOAT
                    && cs == DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
                {
                    assert!(on, "sRGB is always shown");
                }
                if on {
                    let back = current(&sc);
                    frames.clear(&back, [0.5, 0.5, 0.5, 1.0]);
                    drop(back);
                    assert_eq!(present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
                    let p = presentation(&sc);
                    let want =
                        larp_vk::d3d12::swapchain::vk_color_space(cs).expect("a colour space");
                    assert_eq!(p.format.color_space.as_raw(), want.as_raw());
                }
            }
        }
    });
}

/// A value sent to another thread: D3D12 and DXGI objects are
/// free-threaded.
struct Sent<T>(T);
// SAFETY: as above.
unsafe impl<T> Send for Sent<T> {}

#[test]
fn presents_from_a_second_thread_while_the_first_executes_lists_on_the_queue() {
    on_vulkan_alone(|device| {
        let Some(window) = Window::new(96, 64) else {
            return;
        };
        let mut frames = Frames::new(&device);
        let sc = swap_chain(
            Host::Vulkan,
            &frames.queue,
            &window,
            &desc(0, 0, DXGI_FORMAT_B8G8R8A8_UNORM, 2),
        );
        // Another thread: copies between two buffers on the swap chain's
        // queue, each waited for.
        let work = Sent((device.clone(), frames.queue.clone()));
        let busy = std::thread::spawn(move || {
            let work = work;
            let (device, q) = &work.0;
            let n = 1usize << 16;
            let a = committed(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                n as u64,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            write(&a, 0, &pattern(n, 3));
            let b = committed(
                device,
                D3D12_HEAP_TYPE_READBACK,
                n as u64,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let f = fence(device, 0);
            let (allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            for i in 1..=60u64 {
                // SAFETY: the last run was waited for; live buffers.
                unsafe {
                    if i > 1 {
                        allocator.Reset().expect("reset");
                        l.Reset(&allocator, None).expect("reset");
                    }
                    l.CopyBufferRegion(&b, 0, &a, 0, n as u64);
                }
                submit(q, &l, &f, i);
                wait(&f, i);
            }
            read(&b, 0, n) == pattern(n, 3)
        });
        // This thread: frames presented meanwhile.
        for i in 0..30u8 {
            let back = current(&sc);
            frames.clear(&back, [f32::from(i) / 30.0, 0.0, 0.5, 1.0]);
            drop(back);
            assert_eq!(present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
        }
        assert!(
            busy.join().expect("the other thread"),
            "its copies came out whole"
        );
        // And presents from yet another thread, as a frame-generation
        // pacer makes them.
        let sent = Sent(sc.clone());
        let answers = std::thread::spawn(move || {
            let sent = sent;
            (0..10)
                .map(|_| present(&sent.0, 0, DXGI_PRESENT_ALLOW_TEARING).0)
                .collect::<Vec<_>>()
        })
        .join()
        .expect("the pacer");
        assert!(answers.iter().all(|&hr| hr == 0), "{answers:?}");
    });
}

#[test]
fn a_queue_that_is_not_ours_is_refused_and_a_swap_chain_answers_for_its_window() {
    both(|host, device| {
        let Some(window) = Window::new(64, 48) else {
            return;
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let d = desc(0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 2);
        let ours = larp_vk::d3d12::create_swap_chain(&q, window.0, &d);
        match host {
            Host::D3d12 => {
                assert_eq!(
                    ours.map(|_| ()).unwrap_err().code(),
                    windows::Win32::Foundation::E_INVALIDARG
                );
                let dxgi = swap_chain(host, &q, &window, &d);
                let dxgi: IDXGISwapChain = dxgi.cast().expect("IDXGISwapChain");
                assert!(larp_vk::vendor::interop::presentation(&dxgi).is_err());
                assert!(
                    larp_vk::vendor::interop::set_present_functions(&dxgi, None, None).is_err()
                );
            }
            Host::Vulkan => {
                let sc = ours.expect("a swap chain");
                // SAFETY: live objects.
                unsafe {
                    let parent: IDXGIFactory1 = sc.GetParent().expect("a factory");
                    parent
                        .MakeWindowAssociation(window.0, DXGI_MWA_NO_ALT_ENTER)
                        .expect("associated");
                    assert!(
                        sc.GetContainingOutput().is_ok(),
                        "a window on a monitor is on one of DXGI's outputs"
                    );
                    assert_eq!(sc.GetHwnd().expect("its window").0, window.0.0);
                }
                let copies = queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
                let refused = larp_vk::d3d12::create_swap_chain(&copies, window.0, &d);
                assert_eq!(
                    refused.map(|_| ()).unwrap_err().code(),
                    DXGI_ERROR_INVALID_CALL
                );
                let srgb = DXGI_SWAP_CHAIN_DESC1 {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    ..d
                };
                let refused = larp_vk::d3d12::create_swap_chain(&q, window.0, &srgb);
                assert_eq!(
                    refused.map(|_| ()).unwrap_err().code(),
                    DXGI_ERROR_INVALID_CALL
                );
            }
        }
    });
}

/// Where the driver makes something once per device at its first present
/// (AMD's makes a D3D12 device of its own, seconds with a cold file cache),
/// that present is made ahead on a thread of ours: a present that comes
/// meanwhile returns at once, shows nothing and turns the index (as one to
/// a minimised window), so the thread that owns the window never waits for
/// it; presents after it show again.
#[test]
fn presents_while_the_first_one_is_made_ahead_return_at_once_and_show_nothing() {
    let _serial = SERIAL_WARM.lock().unwrap_or_else(|e| e.into_inner());
    let options = larp_vk::d3d12::Options {
        warm_presentation: true,
        ..Default::default()
    };
    let device = match larp_vk::d3d12::create_device(&options) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return;
        }
    };
    let amd = larp_vk::vendor::vulkan_device(&device).is_some_and(|vk| {
        vk.adapter.identity.driver_id == vk::DriverId::AMD_PROPRIETARY.as_raw()
    });
    let Some(window) = Window::new(64, 48) else { return };
    let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let sc = swap_chain(Host::Vulkan, &q, &window, &desc(64, 48, DXGI_FORMAT_B8G8R8A8_UNORM, 2));
    let began = std::time::Instant::now();
    let (hr, index) = present(&sc, 1, DXGI_PRESENT(0));
    let took = began.elapsed();
    assert_eq!((hr, index), (0, 1), "the present answers S_OK and turns the index");
    if amd {
        assert_eq!(
            presentation(&sc).swapchain,
            vk::SwapchainKHR::null(),
            "nothing was shown while the first present was made ahead (took {took:?})"
        );
    }
    // Shown once the present made ahead is done.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while presentation(&sc).swapchain == vk::SwapchainKHR::null() {
        assert!(std::time::Instant::now() < until, "presents never showed");
        pump();
        assert_eq!(present(&sc, 1, DXGI_PRESENT(0)).0, 0);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Devices made here outside `d3d12_common`'s lock, one at a time.
static SERIAL_WARM: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A present right after an execute and its fence's signal made as one
/// submission (`execute_and_signal`, as `larp-gpu` sends its lists on
/// ours): the present follows the lists on the queue (the buffer's moves
/// they make, which the synchronization checks of the validation layer
/// see) and the fence is reached.
#[test]
fn a_present_right_after_an_execute_and_its_signal_follows_them() {
    on_vulkan_alone_synced(|device| {
        let Some(window) = Window::new(96, 64) else {
            return;
        };
        let frames = Frames::new(&device);
        let sc = swap_chain(
            Host::Vulkan,
            &frames.queue,
            &window,
            &desc(0, 0, DXGI_FORMAT_B8G8R8A8_UNORM, 2),
        );
        let f = fence(&device, 0);
        for i in 1..=6u64 {
            let back = current(&sc);
            let (_allocator, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            transition(
                &l,
                &back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            transition(
                &l,
                &back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            );
            // SAFETY: a recording list.
            unsafe { l.Close() }.expect("closed");
            let lists = [Some(l.cast::<ID3D12CommandList>().unwrap())];
            larp_vk::d3d12::queue::execute_and_signal(&frames.queue, &lists, &f, i).expect("sent");
            assert_eq!(present(&sc, 0, DXGI_PRESENT_ALLOW_TEARING).0, 0);
            wait(&f, i);
        }
    });
}

/// What a `Present` costs the presenting thread on ours and on DXGI with
/// real D3D12, the card idle, validation and the debug layer off: 200
/// presents of an untouched back buffer each, 16 ms apart, the median,
/// 90th percentile and longest. A measurement, not a check.
#[test]
#[ignore = "a measurement; run in release with --ignored --nocapture"]
fn the_cpu_cost_of_a_present() {
    let _serial = serial();
    let ours = match larp_vk::d3d12::create_device(&Default::default()) {
        Ok(d) => d,
        Err(e) => return eprintln!("skipped: {e:#}"),
    };
    // SAFETY: a live device.
    let luid = unsafe { ours.GetAdapterLuid() };
    let Some(real) = reference(luid) else { return };
    for (host, device) in [(Host::D3d12, &real), (Host::Vulkan, &ours)] {
        let Some(window) = Window::new(1280, 720) else {
            return;
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let sc = swap_chain(
            host,
            &q,
            &window,
            &desc(1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 3),
        );
        for interval in [1u32, 0] {
            let flags = if interval == 0 {
                DXGI_PRESENT_ALLOW_TEARING
            } else {
                DXGI_PRESENT(0)
            };
            let mut times = Vec::new();
            for i in 0..240 {
                pump();
                let began = std::time::Instant::now();
                let _ = present(&sc, interval, flags);
                if i >= 40 {
                    times.push(began.elapsed().as_secs_f64() * 1e6);
                }
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            times.sort_by(f64::total_cmp);
            eprintln!(
                "{host:?}, interval {interval}: Present median {:.0} us, 90th percentile {:.0}, longest {:.0}",
                times[times.len() / 2],
                times[times.len() * 9 / 10],
                times[times.len() - 1]
            );
        }
    }
}
