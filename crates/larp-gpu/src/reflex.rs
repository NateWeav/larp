//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submission begins where the title's submit thread begins a frame
//!   (the origin event, [`crate::frame`]) and ends at its present; the
//!   present's markers stand around the layer's present of it. With frame
//!   generation that is where the frame is handed over: the driver puts the
//!   number on the swap chain's next present, whichever picture that shows.
//!
//! A frame's number is given at its tick and has to stand on its present,
//! which another thread makes a tick or two later. It goes there with the
//! frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order, or with no number waiting
//!   (a frame no tick built: the loading screen) a new one does.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`): the driver's own on Windows, and
//! under Proton dxvk-nvapi's, which hands them to vkd3d-proton's low latency
//! device (`VK_NV_low_latency2`). dxvk-nvapi numbers the frames anew in the
//! order it first sees each; vkd3d-proton takes the number 0 as none,
//! expects the presents' numbers to rise, and gives each submission the
//! lowest number of a simulation start above the last present's end. Numbers
//! from one counter, first marked at their ticks and presented in the ticks'
//! order, meet all of it; where frames of ticks and frames of none mix (into
//! and out of the loading screen) a present can come out of order, and
//! vkd3d-proton then leaves it without a number.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so NVAPI is first called where
//! the host device is sure to be there, and is not loaded at all while the
//! mode stays off.
//!
//! **AMD Anti-Lag 2 on the Vulkan host.** Where the host device is the
//! Vulkan host's and was made with `VK_AMD_anti_lag` granted
//! (`larp_vk::vendor::amd::anti_lag`, asked of the device, not of its
//! vendor), the same mode is given through `vkAntiLagUpdateAMD`
//! (`larp_vk::vendor::amd::AntiLag`) in place of NVAPI, which is then not
//! loaded: NVAPI's calls take a real D3D12 device. The extension has two
//! points a frame, each with the frame's number: its input stage, where the
//! driver may wait, is the tick's start, where the sleep is ([`tick_begin`]);
//! its present stage is the present's start ([`present_begin`]), which
//! carries the tick's number as the markers do. The two are given without
//! a lock between them (the API asks for none): a present on the render
//! thread never waits behind the update thread's sleep in the driver. The
//! other markers have no Anti-Lag equivalent. Off is
//! `VK_ANTI_LAG_MODE_OFF_AMD`; on and boost are `VK_ANTI_LAG_MODE_ON_AMD`
//! (Anti-Lag has no clock boost); the frame rate
//! limit is the driver's `maxFPS`, from the same shortest frame NVAPI's mode
//! is given (none today: 0). `LARP_REFLEX_SLEEP=0` leaves the input stage
//! out, so the driver does not wait. On a D3D12 host nothing of this is
//! used.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use larp_vk::vendor::amd::{AntiLag, AntiLagMode};
use windows::core::Interface;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// A structure's version word: its size, and version 1 above it.
const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

struct Api {
    /// Through Streamline (`crate::slfg`, whose frame generation needs its
    /// Reflex): the NVAPI fields are not used.
    streamline: bool,
    /// Through AMD's Anti-Lag 2 on the Vulkan host (module comment): the
    /// NVAPI fields are not used. Its mode and limit are set by [`give`].
    /// No lock: the present stage is never held up behind the input
    /// stage's wait in another thread ([`AntiLag`]).
    anti_lag: Option<AntiLag>,
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver has the mode on.
static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        return larp_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    match API.get() {
        Some(Err(why)) if wanted != Mode::Off as u8 => larp_core::i18n::format("status.not_there", &[why]),
        _ if wanted != Mode::Off as u8 && !ACTIVE.load(Relaxed) => {
            larp_core::i18n::text("status.reflex_refused").to_owned()
        }
        _ => String::new(),
    }
}

/// The calls while the mode is on. A change of what is asked for is given
/// to the driver first.
/// The mode asked for; at least on while Streamline generates frames,
/// which needs Reflex.
fn wanted_now() -> u8 {
    let wanted = WANTED.load(Relaxed);
    if wanted == Mode::Off as u8 && crate::slfg::live() && crate::dlssfg::asked_count() != 0 { Mode::On as u8 } else { wanted }
}

fn api() -> Option<&'static Api> {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        give(wanted);
    }
    if ACTIVE.load(Relaxed) { API.get()?.as_ref().ok() } else { None }
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give(wanted: u8) {
    static GIVING: Mutex<()> = Mutex::new(());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if GIVEN.load(Relaxed) == wanted {
        return;
    }
    let on = wanted != Mode::Off as u8;
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let mut mode = SleepMode {
                version: version::<SleepMode>(),
                low_latency: u8::from(on),
                boost: u8::from(boost),
                minimum_interval_us: 0,
                use_markers: 1,
                use_min_queue_time: 0,
                reserved: [0; 30],
            };
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = if let Some(anti_lag) = &api.anti_lag {
                give_anti_lag(anti_lag, on, mode.minimum_interval_us);
                0
            } else if api.streamline {
                crate::slfg::reflex_set(u32::from(on) + u32::from(boost))
            } else {
                unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) }
            };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on && api.anti_lag.is_some() {
                tracing::info!(
                    "Anti-Lag 2 (Vulkan): low latency mode on in place of Reflex (no clock boost); the update thread waits \
                     in the driver before each game tick for as long as it says"
                );
                true
            } else if on {
                tracing::info!(
                    boost,
                    "Reflex: low latency mode on; the update thread sleeps before each game tick for as long as the driver says"
                );
                true
            } else {
                tracing::info!("{}: low latency mode off", if api.anti_lag.is_some() { "Anti-Lag 2" } else { "Reflex" });
                false
            }
        }
    };
    ACTIVE.store(active, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

/// Gives Anti-Lag the mode (on or off) and the shortest frame (0 none) its
/// next calls pass.
fn give_anti_lag(anti_lag: &AntiLag, on: bool, minimum_interval_us: u32) {
    anti_lag.set(anti_lag_mode(on), max_fps(minimum_interval_us));
}

/// Anti-Lag's mode for the low latency mode on or off.
fn anti_lag_mode(on: bool) -> AntiLagMode {
    if on { AntiLagMode::On } else { AntiLagMode::Off }
}

/// Anti-Lag's frame rate limit (`maxFPS`, 0 none) for NVAPI's shortest
/// frame in microseconds (0 none).
fn max_fps(minimum_interval_us: u32) -> u32 {
    (1_000_000 + minimum_interval_us / 2).checked_div(minimum_interval_us).unwrap_or(0)
}

/// NVAPI's calls in an [`Api`] that does not use them.
mod unused {
    use super::{Marker, SleepMode, c_void};

    pub(super) unsafe extern "C" fn mode(_: *mut c_void, _: *mut SleepMode) -> i32 {
        -1
    }
    pub(super) unsafe extern "C" fn sleep(_: *mut c_void) -> i32 {
        -1
    }
    pub(super) unsafe extern "C" fn marker(_: *mut c_void, _: *mut Marker) -> i32 {
        -1
    }
}

/// The calls through Anti-Lag 2 on `device`, the Vulkan device under a
/// device of the Vulkan host; Err: why not (it was not made with the
/// extension's feature).
fn anti_lag_api(device: &std::sync::Arc<larp_vk::Device>) -> Result<Api, String> {
    let anti_lag = AntiLag::new(device, AntiLagMode::Off).ok_or(
        "the Vulkan host's device has no VK_AMD_anti_lag (the driver does not offer it, or the device was made without \
         it: larp_vk::vendor::amd::anti_lag)",
    )?;
    Ok(Api {
        streamline: false,
        anti_lag: Some(anti_lag),
        device: 0,
        set_sleep_mode: unused::mode,
        sleep: unused::sleep,
        marker: unused::marker,
    })
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let host = crate::host::host().ok_or("no host device")?;
    if let Some(device) = larp_vk::vendor::vulkan_device(&host.device) {
        let api = anti_lag_api(&device)?;
        tracing::info!("Reflex: on the Vulkan host, through AMD Anti-Lag 2 (VK_AMD_anti_lag)");
        return Ok(api);
    }
    if crate::slfg::reflex_ready() {
        unsafe extern "C" fn unused_mode(_: *mut c_void, _: *mut SleepMode) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_sleep(_: *mut c_void) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_marker(_: *mut c_void, _: *mut Marker) -> i32 {
            -1
        }
        tracing::info!("Reflex: through Streamline (its frame generation needs Streamline's Reflex and PCL markers)");
        return Ok(Api { streamline: true, anti_lag: None, device: 0, set_sleep_mode: unused_mode, sleep: unused_sleep, marker: unused_marker });
    }
    let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // SAFETY: a terminated name.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    if module.is_null() {
        return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
    }
    // SAFETY: a loaded module and a terminated name.
    let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
        .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
    // SAFETY: NVAPI's one export, which takes a function's number and
    // returns the function or null.
    let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32, name: &str| {
        // SAFETY: as above.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (initialize, set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(find(INITIALIZE, "NvAPI_Initialize")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    // SAFETY: NVAPI's initialisation, which takes nothing.
    let status = unsafe { initialize() };
    if status != 0 {
        return Err(format!("NvAPI_Initialize: status {status}"));
    }
    Ok(Api { streamline: false, anti_lag: None, device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker })
}

/// The counter the frames' numbers come from (the first is 1).
static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

/// The frame of the tick being run (only the update thread ticks), and the
/// last one whose heaps flipped.
static TICK: AtomicU64 = AtomicU64::new(0);
static FLIPPED: AtomicU64 = AtomicU64::new(0);

/// The frame the update thread has built and the render thread has not
/// begun, 0 for none.
static BUILT: AtomicU64 = AtomicU64::new(0);

/// A frame's number, and whether a tick gave it.
type Frame = (u64, bool);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    posted: VecDeque<Frame>,
    current: Option<Frame>,
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

fn submitting() -> std::sync::MutexGuard<'static, Submitting> {
    static SUBMITTING: OnceLock<Mutex<Submitting>> = OnceLock::new();
    SUBMITTING.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own; built
/// frames the render thread did not begin and posted ones the submit thread
/// did not; calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn mark(api: &Api, frame: u64, kind: Kind) {
    if let Some(anti_lag) = &api.anti_lag {
        // Its present stage at the present's start; the other markers have
        // no Anti-Lag equivalent.
        if matches!(kind, Kind::PresentStart) {
            anti_lag.present(frame);
        }
        return;
    }
    if api.streamline {
        if crate::slfg::pcl_marker(frame, kind as u32) != 0 {
            REFUSED.fetch_add(1, Relaxed);
        }
        return;
    }
    let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
    // SAFETY: the host device and a structure of the version it names.
    if unsafe { (api.marker)(api.device as *mut c_void, &mut marker) } != 0 {
        REFUSED.fetch_add(1, Relaxed);
    }
}

fn parse_sleep_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether [`tick_begin`] invokes the driver's pre-tick sleep (`LARP_REFLEX_SLEEP`,
/// default `1`). Setting `LARP_REFLEX_SLEEP=0` keeps Reflex initialized and all
/// Streamline PCL frame markers active (required by DLSS Frame Generation) while
/// allowing one queued frame ahead so copy-queue work can overlap with graphics
/// work instead of waiting behind the pre-tick sleep.
fn sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sleep_enabled(std::env::var("LARP_REFLEX_SLEEP").ok().as_deref());
        if !on {
            tracing::info!(
                "Reflex: pre-tick CPU sleep disabled (LARP_REFLEX_SLEEP=0); Streamline Reflex & PCL markers remain active for frame generation"
            );
        }
        on
    })
}

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
pub fn tick_begin() {
    let Some(api) = api() else { return };
    let frame = number();
    if sleep_enabled() {
        driver_sleep(api, frame);
    }
    TICK.store(frame, Relaxed);
    mark(api, frame, Kind::SimulationStart);
}

/// The driver's sleep before frame `frame`'s tick (Anti-Lag's input stage),
/// counted for [`line`].
fn driver_sleep(api: &Api, frame: u64) {
    let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
    let before = Instant::now();
    if !sleep_call(api, frame) {
        REFUSED.fetch_add(1, Relaxed);
    }
    slept(before.elapsed().as_micros() as u64);
}

/// The driver's call [`driver_sleep`] waits in; false: refused.
fn sleep_call(api: &Api, frame: u64) -> bool {
    if let Some(anti_lag) = &api.anti_lag {
        // The input stage: where the driver waits.
        anti_lag.input(frame);
        true
    } else if api.streamline {
        crate::slfg::reflex_sleep(frame) == 0
    } else {
        // SAFETY: the host device.
        unsafe { (api.sleep)(api.device as *mut c_void) == 0 }
    }
}

/// Counts a sleep before a game tick of `us` microseconds, for [`line`].
fn slept(us: u64) {
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(us, Relaxed);
    LONGEST_US.fetch_max(us, Relaxed);
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    let frame = TICK.swap(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::SimulationEnd);
    }
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    let frame = TICK.load(Relaxed);
    if frame != 0 && FLIPPED.swap(frame, Relaxed) != frame && BUILT.swap(frame, Relaxed) != 0 {
        NOT_BEGUN.fetch_add(1, Relaxed);
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    let built = BUILT.swap(0, Relaxed);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let frame = if built != 0 { (built, true) } else { (number(), false) };
    let mut submitting = submitting();
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own.
pub(crate) fn submit_begin() {
    let Some(api) = api() else { return };
    let frame = {
        let mut submitting = submitting();
        let frame = submitting.posted.pop_front().unwrap_or_else(|| (number(), false));
        submitting.current = Some(frame);
        frame.0
    };
    mark(api, frame, Kind::SubmitStart);
}

/// The title presents: the frame its submission ends and its present
/// begins with, for [`present_end`]; 0 without the mode.
pub(crate) fn present_begin() -> u64 {
    let Some(api) = api() else { return 0 };
    let (frame, ticked) = submitting().current.take().unwrap_or_else(|| (number(), false));
    if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
    mark(api, frame, Kind::SubmitEnd);
    mark(api, frame, Kind::PresentStart);
    PRESENTING.store(frame, Relaxed);
    frame
}

/// The number of the frame being presented (0: none, Reflex inactive), for
/// Streamline's tags of it (`crate::slfg`).
static PRESENTING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presenting() -> u64 {
    if ACTIVE.load(Relaxed) { PRESENTING.load(Relaxed) } else { 0 }
}

/// The present [`present_begin`] opened has been made.
pub(crate) fn present_end(frame: u64) {
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::PresentEnd);
    }
}

/// The log's lines of what was counted since the last, while the mode is
/// on, right after the frame line (`crate::host`'s meter): the sleeps for a
/// release build too, indented as that line's continuation, where there
/// were any (none with `LARP_REFLEX_SLEEP=0` or without a game tick).
pub(crate) fn line() {
    // Taken while the mode is off too: sleeps from before it went off are
    // not of the time since the last line once it is on again.
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    let longest = LONGEST_US.swap(0, Relaxed);
    if !ACTIVE.load(Relaxed) {
        return;
    }
    if sleeps != 0 {
        tracing::info!(
            "  Reflex: {} sleeps before a game tick since the last line, {:.1} ms on average, the longest {:.1} ms",
            sleeps,
            slept as f64 / 1e3 / sleeps as f64,
            longest as f64 / 1e3,
        );
    }
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        longest as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
}

/// For tests of [`line`] through the frame meter (`crate::host`'s
/// `meter_tests`, under their lock: the mode and the counts are
/// process-wide).
#[cfg(test)]
pub(crate) mod testing {
    use super::{ACTIVE, LONGEST_US, Relaxed, SLEEPS, SLEPT_US};

    /// The mode on, as if the driver had taken it, until dropped; then off
    /// with no sleeps counted.
    pub(crate) struct On;

    impl On {
        pub(crate) fn new() -> Self {
            ACTIVE.store(true, Relaxed);
            On
        }
    }

    impl Drop for On {
        fn drop(&mut self) {
            ACTIVE.store(false, Relaxed);
            for count in [&SLEEPS, &SLEPT_US, &LONGEST_US] {
                count.store(0, Relaxed);
            }
        }
    }

    /// A sleep before a game tick of `us` microseconds, counted as
    /// `tick_begin` counts the driver's.
    pub(crate) fn slept(us: u64) {
        super::slept(us);
    }
}

#[cfg(test)]
mod anti_lag_tests {
    use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;

    use super::{Kind, anti_lag_api, give_anti_lag, mark, max_fps, sleep_call};
    use crate::shaders::tests::d3d12_common as common;

    #[test]
    fn anti_lag_takes_the_frame_rate_limit_from_the_shortest_frame() {
        assert_eq!(max_fps(0), 0);
        assert_eq!(max_fps(16_667), 60);
        assert_eq!(max_fps(6_944), 144);
    }

    /// Anti-Lag 2 called at the layer's points (a tick's start, the
    /// markers, a present's start) for several frames, with work submitted
    /// between, on a device of the Vulkan host made with its feature: no
    /// validation error. The counters the frame meter's tests read are not
    /// touched ([`super::driver_sleep`]'s count is left out).
    #[test]
    fn anti_lag_is_called_at_the_layers_points_on_the_vulkan_host() {
        let what = "Anti-Lag 2";
        if let Err(e) = larp_vk::Instance::new(true) {
            eprintln!("{what}: skipped: no Vulkan validation layer ({e:#})");
            return;
        }
        let _serial = common::serial();
        // A device made without the feature offers none.
        let Some(plain) = common::vulkan_with(&larp_vk::vendor::Requirements::default()) else {
            eprintln!("{what}: skipped: no Vulkan device");
            return;
        };
        let plain = larp_vk::vendor::vulkan_device(&plain).expect("ours");
        assert!(anti_lag_api(&plain).is_err(), "{what}: a device made without VK_AMD_anti_lag has none");
        drop(plain);
        let Some(device) = common::vulkan_with(&larp_vk::vendor::amd::anti_lag()) else {
            eprintln!("{what}: skipped: no Vulkan device");
            return;
        };
        let vulkan = larp_vk::vendor::vulkan_device(&device).expect("ours");
        let api = match anti_lag_api(&vulkan) {
            Ok(api) => api,
            Err(why) => {
                eprintln!("{what}: skipped: {why}");
                return;
            }
        };
        let anti_lag = api.anti_lag.as_ref().expect("Anti-Lag's calls");
        let before = larp_vk::instance::validation_errors();
        let queue = common::queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let fence = common::fence(&device, 0);
        // On with a limit of 60 frames a second, then on without one, then
        // off: what the menu's changes give.
        for (frames, on, interval) in [(1..=4u64, true, 16_667), (5..=8, true, 0), (9..=10, false, 0)] {
            give_anti_lag(anti_lag, on, interval);
            for frame in frames {
                let started = std::time::Instant::now();
                assert!(sleep_call(&api, frame));
                let waited = started.elapsed();
                mark(&api, frame, Kind::SimulationStart);
                mark(&api, frame, Kind::SimulationEnd);
                mark(&api, frame, Kind::SubmitStart);
                let (_allocator, l) = common::list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                common::submit(&queue, &l, &fence, frame);
                mark(&api, frame, Kind::SubmitEnd);
                mark(&api, frame, Kind::PresentStart);
                mark(&api, frame, Kind::PresentEnd);
                common::wait(&fence, frame);
                eprintln!("{what}: frame {frame} (on {on}, limit {} fps): the input stage waited {waited:?}", max_fps(interval));
            }
        }
        // The input stage of each frame on one thread while the present
        // stage of the frame before is given on another, as the update and
        // render threads give them: no lock between the two, nothing the
        // validation layer refuses.
        give_anti_lag(anti_lag, true, 0);
        std::thread::scope(|s| {
            let api = &api;
            s.spawn(move || {
                for frame in 12..=20u64 {
                    assert!(sleep_call(api, frame));
                }
            });
            for frame in 11..=19u64 {
                mark(api, frame, Kind::PresentStart);
            }
        });
        assert_eq!(
            larp_vk::instance::validation_errors(),
            before,
            "{what}: the Vulkan validation layer reported errors:\n{}",
            larp_vk::instance::validation_messages().join("\n")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::parse_sleep_enabled;

    #[test]
    fn reflex_sleep_defaults_on_and_honors_disable_values() {
        assert!(parse_sleep_enabled(None));
        assert!(parse_sleep_enabled(Some("")));
        assert!(parse_sleep_enabled(Some("1")));
        assert!(parse_sleep_enabled(Some("true")));
        assert!(!parse_sleep_enabled(Some("0")));
        assert!(!parse_sleep_enabled(Some("off")));
        assert!(!parse_sleep_enabled(Some("FALSE")));
        assert!(!parse_sleep_enabled(Some(" no ")));
    }
}
