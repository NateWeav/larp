//! The differential harness: one test body run on a real D3D12 device
//! and on this crate's (D3D12 on Vulkan), whose results must match.
//!
//! Both devices are on the same adapter: the Vulkan one picks it, and the
//! real one is made on the DXGI adapter of the same LUID. Each runs with
//! its validation where it is installed (D3D12's debug layer, Khronos's
//! validation layer), and a body that makes either report an error fails.
//! A device that cannot be made is skipped, said on stderr. Bodies run one
//! at a time: D3D12 gives one device per adapter to the whole process, and
//! the validation counts are the process's.

#![allow(dead_code)]

pub mod draws;
pub mod pipelines;
pub mod rax;
pub mod spirv;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE, LUID, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows_core::{GUID, HRESULT, IUnknown, Interface};

/// Which device a body runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Host {
    /// Microsoft's D3D12 on the card's D3D12 driver.
    D3d12,
    /// This crate's D3D12 on the card's Vulkan driver.
    Vulkan,
}

/// The devices a body runs on, in order: D3D12 then Vulkan.
pub struct Devices {
    pub list: Vec<(Host, ID3D12Device)>,
}

static SERIAL: Mutex<()> = Mutex::new(());

/// Holds every other body off while the caller runs one of its own on
/// devices of [`vulkan_with`] and [`d3d12`] (a body that needs a device
/// made otherwise than [`run`] makes it).
pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the Vulkan validation layer is on: asked once.
static VALIDATION: OnceLock<bool> = OnceLock::new();

/// Runs `body` with a Vulkan device of its own, which it may let go of
/// as it likes (the last reference to it need not be the test's), one
/// test at a time; fails where the validation layer reported an error.
pub fn on_vulkan_alone(body: impl FnOnce(ID3D12Device)) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = vulkan() else { return };
    let before = larp_vk::instance::validation_errors();
    body(device);
    assert_eq!(
        larp_vk::instance::validation_errors(),
        before,
        "the vulkan validation layer reported errors:
{}",
        larp_vk::instance::validation_messages().join(
            "
"
        )
    );
}

/// [`on_vulkan_alone`] with the validation layer's synchronization
/// checks on for the device's instance (`validate_sync`, read by the
/// layer from its environment when an instance is made): a hazard between
/// commands the body records fails it. Nothing else's device has them:
/// the setting is taken back once the device is made, while every other
/// body is held off.
pub fn on_vulkan_alone_synced(body: impl FnOnce(ID3D12Device)) {
    const SYNC: &str = "VK_KHRONOS_VALIDATION_VALIDATE_SYNC";
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: on Windows the environment is read and written under the
    // system's lock and the standard library's, and no code of the test
    // process keeps a pointer into it; making devices is serialised by
    // `SERIAL`, held.
    unsafe { std::env::set_var(SYNC, "true") };
    let device = vulkan();
    // SAFETY: as above.
    unsafe { std::env::remove_var(SYNC) };
    let Some(device) = device else { return };
    let before = larp_vk::instance::validation_errors();
    body(device);
    assert_eq!(
        larp_vk::instance::validation_errors(),
        before,
        "the vulkan validation layer reported errors:\n{}",
        larp_vk::instance::validation_messages().join("\n")
    );
}

/// The pipeline engine's choices the tests force: with
/// `LARP_VK_TEST_DESCRIPTORS=classic`, descriptor sets in place of
/// descriptor buffers (the path of a device without
/// `VK_EXT_descriptor_buffer`), so every suite runs on it.
pub fn engine_options() -> larp_vk::pipeline::EngineOptions {
    let classic = std::env::var("LARP_VK_TEST_DESCRIPTORS").is_ok_and(|v| v == "classic");
    larp_vk::pipeline::EngineOptions {
        descriptors: classic.then_some(larp_vk::pipeline::DescriptorMode::Classic),
        ..Default::default()
    }
}

fn vulkan() -> Option<ID3D12Device> {
    vulkan_with(&larp_vk::vendor::Requirements::default())
}

/// A Vulkan device made with what vendor SDKs need of it, the validation
/// layer on where it is installed; `None` (said on stderr) where none can
/// be made.
pub fn vulkan_with(requirements: &larp_vk::vendor::Requirements) -> Option<ID3D12Device> {
    vulkan_engine(requirements, &engine_options())
}

/// [`vulkan_with`] with the pipeline engine made with `engine`.
pub fn vulkan_engine(
    requirements: &larp_vk::vendor::Requirements,
    engine: &larp_vk::pipeline::EngineOptions,
) -> Option<ID3D12Device> {
    let validation = *VALIDATION.get_or_init(|| match larp_vk::Instance::new(true) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("vulkan validation skipped: {e:#}");
            false
        }
    });
    let options = larp_vk::d3d12::Options {
        validation,
        requirements: requirements.clone(),
        ..Default::default()
    };
    match larp_vk::d3d12::create_device_with(&options, engine) {
        Ok(device) => Some(device),
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            None
        }
    }
}

/// A real D3D12 device, its debug layer on, on the adapter of `luid`
/// (else the default one); `None` (said on stderr) where none can be made.
pub fn d3d12(luid: Option<LUID>) -> Option<ID3D12Device> {
    static DEBUG: OnceLock<()> = OnceLock::new();
    DEBUG.get_or_init(|| {
        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: a plain query; the debug layer is on for devices made
        // after it.
        match unsafe { D3D12GetDebugInterface(&mut debug) } {
            Ok(()) => {
                if let Some(debug) = debug {
                    // SAFETY: before any device is made.
                    unsafe { debug.EnableDebugLayer() };
                }
            }
            Err(e) => eprintln!("d3d12 debug layer skipped: {e}"),
        }
    });
    // SAFETY: plain object creation.
    let adapter: Option<IDXGIAdapter1> = luid.and_then(|luid| unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid(luid))
            .ok()
    });
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain object creation.
    let made = unsafe {
        match &adapter {
            Some(a) => D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device),
            None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device),
        }
    };
    match made {
        Ok(()) => device,
        Err(e) => {
            eprintln!("skipped on d3d12: {e}");
            None
        }
    }
}

/// Runs `body` on each device there is, one test at a time, and returns
/// what it gave on each. Fails where a validation layer reported an
/// error during the body.
pub fn run<R>(body: impl Fn(Host, &ID3D12Device) -> R) -> Vec<(Host, R)> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ours = vulkan();
    // SAFETY: a live device.
    let luid = ours.as_ref().map(|d| unsafe { d.GetAdapterLuid() });
    let theirs = d3d12(luid);
    run_each(vec![(Host::D3d12, theirs), (Host::Vulkan, ours)], body)
}

/// How ours takes a pipeline's vertex input, for [`run_vertex_inputs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexInput {
    /// Real D3D12.
    D3d12,
    /// Set at the draw (`VK_EXT_vertex_input_dynamic_state`).
    Dynamic,
    /// In the pipeline (its vertex input library), the strides set at the
    /// draw.
    Static,
}

/// [`run`] with ours twice, whatever the device would choose: once with
/// the vertex input set at the draw (where the device offers it) and once
/// with it in the pipeline, so that both paths are covered on any card.
pub fn run_vertex_inputs<R>(body: impl Fn(Host, &ID3D12Device) -> R) -> Vec<(VertexInput, R)> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let caps = match larp_vk::Instance::new(false).and_then(|i| i.default_adapter()) {
        Ok(a) => a.caps,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return Vec::new();
        }
    };
    let with = |dynamic: bool| {
        let mut dynamics = larp_vk::pipeline::Dynamics::of(&caps);
        dynamics.vertex_input = dynamic;
        let engine = larp_vk::pipeline::EngineOptions {
            dynamics: Some(dynamics),
            ..engine_options()
        };
        vulkan_engine(&Default::default(), &engine)
    };
    let dynamic = if caps.vertex_input_dynamic_state {
        with(true)
    } else {
        eprintln!("no dynamic vertex input on this device: only the static path runs");
        None
    };
    let fixed = with(false);
    // SAFETY: a live device.
    let luid = fixed.as_ref().map(|d| unsafe { d.GetAdapterLuid() });
    let theirs = d3d12(luid);
    let devices = vec![
        ((Host::D3d12, VertexInput::D3d12), theirs),
        ((Host::Vulkan, VertexInput::Dynamic), dynamic),
        ((Host::Vulkan, VertexInput::Static), fixed),
    ];
    run_each(devices, |(h, _), d| body(h, d))
        .into_iter()
        .map(|((_, v), r)| (v, r))
        .collect()
}

/// Runs `body` on each device given, dropping each before the next, and
/// fails where a validation layer reported an error during a body.
fn run_each<K: Copy, R>(
    devices: Vec<(K, Option<ID3D12Device>)>,
    body: impl Fn(K, &ID3D12Device) -> R,
) -> Vec<(K, R)> {
    let mut out = Vec::new();
    for (host, device) in devices {
        let Some(device) = device else { continue };
        let queue = device.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &queue {
            // SAFETY: a live info queue.
            unsafe { q.ClearStoredMessages() };
        }
        let before = larp_vk::instance::validation_errors();
        let result = body(host, &device);
        drop(device);
        if let Some(q) = queue {
            let errors = d3d12_errors(&q);
            assert!(
                errors.is_empty(),
                "the d3d12 debug layer reported errors:\n{}",
                errors.join("\n")
            );
        }
        let after = larp_vk::instance::validation_errors();
        assert_eq!(
            after,
            before,
            "the vulkan validation layer reported errors:\n{}",
            larp_vk::instance::validation_messages().join("\n")
        );
        out.push((host, result));
    }
    out
}

/// The errors in the D3D12 debug layer's queue.
pub fn d3d12_errors(q: &ID3D12InfoQueue) -> Vec<String> {
    let mut out = Vec::new();
    // SAFETY: a live info queue; each message is read into a buffer of
    // the size the first call says.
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

/// Asserts every device gave the same, and returns it; `None` where no
/// device ran.
pub fn same<H: std::fmt::Debug, R: PartialEq + std::fmt::Debug + Clone>(
    what: &str,
    results: &[(H, R)],
) -> Option<R> {
    for (host, r) in results {
        eprintln!("{what} on {host:?}: {r:?}");
    }
    let (_, first) = results.first()?;
    for (host, r) in &results[1..] {
        assert_eq!(r, first, "{what}: {host:?} differs from {:?}", results[0].0);
    }
    Some(first.clone())
}

/// A buffer's description.
pub fn buffer_desc(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// Heap properties of a plain type.
pub fn heap(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    }
}

/// A committed buffer of `width` bytes in a heap of `kind`.
pub fn committed(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    width: u64,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(kind),
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(width, D3D12_RESOURCE_FLAG_NONE),
            state,
            None,
            &mut made,
        )
    }
    .expect("a committed buffer");
    made.expect("a committed buffer")
}

/// The bytes the CPU sees of a mapped buffer, `len` of them from `at`.
pub fn read(buffer: &ID3D12Resource, at: usize, len: usize) -> Vec<u8> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer the CPU maps, of at least `at + len` bytes.
    unsafe {
        buffer.Map(0, None, Some(&mut p)).expect("mapped");
        let bytes = std::slice::from_raw_parts(p.cast::<u8>().add(at), len).to_vec();
        buffer.Unmap(0, None);
        bytes
    }
}

/// Writes `bytes` from `at` into a buffer the CPU maps.
pub fn write(buffer: &ID3D12Resource, at: usize, bytes: &[u8]) {
    let mut p = std::ptr::null_mut();
    // SAFETY: as above.
    unsafe {
        buffer.Map(0, None, Some(&mut p)).expect("mapped");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>().add(at), bytes.len());
        buffer.Unmap(0, None);
    }
}

/// `n` bytes that differ from their neighbours, seeded by `seed`.
pub fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3] ^ seed)
        .collect()
}

/// A queue of `kind`.
pub fn queue(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> ID3D12CommandQueue {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .expect("a queue")
}

/// A fence at `initial`.
pub fn fence(device: &ID3D12Device, initial: u64) -> ID3D12Fence {
    // SAFETY: plain object creation.
    unsafe { device.CreateFence(initial, D3D12_FENCE_FLAG_NONE) }.expect("a fence")
}

/// An allocator and a list open on it, of `kind`.
pub fn list(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    // SAFETY: plain object creation.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(kind).expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, kind, &allocator, None)
            .expect("a list");
        (allocator, list)
    }
}

/// Closes `list` and runs it on `queue`, then signals `fence` to `value`
/// there.
pub fn submit(
    queue: &ID3D12CommandQueue,
    list: &ID3D12GraphicsCommandList,
    fence: &ID3D12Fence,
    value: u64,
) {
    // SAFETY: a list of the queue's type, recorded on live objects.
    unsafe {
        list.Close().expect("the list closes");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        queue.Signal(fence, value).expect("signalled");
    }
}

/// A Win32 event, auto-reset, closed on drop.
pub struct Event(pub HANDLE);

impl Event {
    pub fn new() -> Self {
        // SAFETY: plain object creation.
        Self(unsafe { CreateEventW(None, false, false, None) }.expect("an event"))
    }

    /// Whether the event is set within `ms` milliseconds.
    pub fn set_within(&self, ms: u32) -> bool {
        // SAFETY: a live event.
        unsafe { WaitForSingleObject(self.0, ms) == WAIT_OBJECT_0 }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: our event.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Waits (at most 10 s) for `fence` to reach `value`.
pub fn wait(fence: &ID3D12Fence, value: u64) {
    let event = Event::new();
    // SAFETY: a live fence and event.
    unsafe { fence.SetEventOnCompletion(value, event.0) }.expect("an event set at a value");
    assert!(
        event.set_within(10_000),
        "the fence did not reach {value} in 10 s"
    );
}

/// A COM object that says when its last reference goes: what a resource
/// is given as private data, to see when the resource lets it go.
#[repr(C)]
struct Probe {
    methods: &'static ProbeMethods,
    refs: AtomicU32,
    released: Arc<AtomicBool>,
}

#[repr(C)]
struct ProbeMethods {
    query: unsafe extern "system" fn(
        *mut core::ffi::c_void,
        *const GUID,
        *mut *mut core::ffi::c_void,
    ) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut core::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut core::ffi::c_void) -> u32,
}

static PROBE: ProbeMethods = ProbeMethods {
    query: probe_query,
    add_ref: probe_add_ref,
    release: probe_release,
};

unsafe extern "system" fn probe_query(
    this: *mut core::ffi::c_void,
    iid: *const GUID,
    out: *mut *mut core::ffi::c_void,
) -> HRESULT {
    // SAFETY: the caller passes an interface id and a place for the answer.
    unsafe {
        if *iid == IUnknown::IID {
            probe_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    windows::Win32::Foundation::E_NOINTERFACE
}

unsafe extern "system" fn probe_add_ref(this: *mut core::ffi::c_void) -> u32 {
    // SAFETY: a live probe.
    unsafe { &*this.cast::<Probe>() }
        .refs
        .fetch_add(1, Ordering::AcqRel)
        + 1
}

unsafe extern "system" fn probe_release(this: *mut core::ffi::c_void) -> u32 {
    // SAFETY: a live probe.
    let left = unsafe { &*this.cast::<Probe>() }
        .refs
        .fetch_sub(1, Ordering::AcqRel)
        - 1;
    if left == 0 {
        // SAFETY: the last reference; made by `Box::into_raw`.
        let probe = unsafe { Box::from_raw(this.cast::<Probe>()) };
        probe.released.store(true, Ordering::Release);
    }
    left
}

/// A probe, and the flag its final release sets.
pub fn probe() -> (IUnknown, Arc<AtomicBool>) {
    let released = Arc::new(AtomicBool::new(false));
    let raw = Box::into_raw(Box::new(Probe {
        methods: &PROBE,
        refs: AtomicU32::new(1),
        released: released.clone(),
    }));
    // SAFETY: a COM object whose first field is its method table; the
    // `IUnknown` owns the reference it was made with.
    (unsafe { IUnknown::from_raw(raw.cast()) }, released)
}

/// The interfaces D3D12's and DXGI's objects do not answer for, which a
/// `windows` crate `#[implement]` object answers unless told otherwise.
pub const NOT_ANSWERED: [(&str, GUID); 3] = [
    ("IInspectable", windows_core::IInspectable::IID),
    (
        "IAgileObject",
        GUID::from_u128(0x94ea2b94_e9cc_49e0_c0ff_ee64ca8f5b90),
    ),
    (
        "IMarshal",
        GUID::from_u128(0x00000003_0000_0000_c000_000000000046),
    ),
];

/// What `object` answers for each of [`NOT_ANSWERED`] and for `IUnknown`:
/// the `HRESULT`, and whether the out-pointer (set to a value that is no
/// object first) was left null.
pub fn answers(object: &IUnknown) -> Vec<(&'static str, i32, bool)> {
    let mut out = Vec::new();
    for (name, iid) in NOT_ANSWERED
        .into_iter()
        .chain([("IUnknown", IUnknown::IID)])
    {
        let mut got = 8 as *mut core::ffi::c_void;
        // SAFETY: a live object; `got` is written by the call.
        let hr = unsafe { object.query(&iid, &mut got) };
        if hr.is_ok() && !got.is_null() {
            // SAFETY: the reference the call gave.
            drop(unsafe { IUnknown::from_raw(got) });
        }
        out.push((name, hr.0, got.is_null()));
    }
    out
}

/// Asserts `answers` is D3D12's: none of [`NOT_ANSWERED`], the
/// out-pointer nulled, and `IUnknown`.
pub fn assert_answers_as_d3d12(what: &str, answers: &[(&'static str, i32, bool)]) {
    for &(interface, hr, nulled) in answers {
        if interface == "IUnknown" {
            assert!(hr >= 0, "{what} does not answer for IUnknown");
            continue;
        }
        assert_eq!(
            (hr, nulled),
            (windows::Win32::Foundation::E_NOINTERFACE.0, true),
            "{what} answers {interface} with {hr:#x}"
        );
    }
}
