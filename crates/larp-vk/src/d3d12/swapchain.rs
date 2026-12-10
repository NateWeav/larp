//! `IDXGISwapChain` for a queue of this crate's: what
//! `IDXGIFactory2::CreateSwapChainForHwnd` makes on D3D12, which a real
//! DXGI factory cannot make here (our command queue is not a D3D12 queue
//! DXGI knows). [`create_swap_chain`] makes one.
//!
//! **The application's buffers are ordinary textures.** `GetBuffer(i)`
//! hands out a committed render-target texture of this device, which
//! lists render and copy into like any other and whose layouts the
//! tracking keeps ([`crate::d3d12::layout`]; `PRESENT` is `COMMON`, so
//! between frames a buffer rests in `COMMON`'s layout). `Present` copies
//! the current buffer into an image acquired from a Vulkan swapchain and
//! presents that, as vkd3d-proton does: the buffers outlive any number of
//! Vulkan swapchains, so an out-of-date or suboptimal swapchain, a window
//! of another size or a colour space the surface takes in another format
//! is made again behind the application's back, and the buffers' format
//! need not be one the surface offers (RGBA is blitted into BGRA, 8 bits
//! into 10). The cost of a present: `vkAcquireNextImageKHR`, one
//! submission of a command buffer with up to four image barriers and one
//! copy of the whole buffer (`vkCmdCopyImage` where the format and size
//! match the swapchain's, `vkCmdBlitImage` where not: a read and a write
//! of every pixel), and `vkQueuePresentKHR`.
//!
//! **The back buffer index** is DXGI's own, kept here and not Vulkan's
//! image index: 0 when made and after each `ResizeBuffers`, one further
//! (modulo the buffer count) after every present that is not
//! `DXGI_PRESENT_TEST` and did not fail, including a present to a
//! minimised window. That is what the system's DXGI answers for a
//! flip-model swap chain (measured: a minimised window's present answers
//! `S_OK`, not `DXGI_STATUS_OCCLUDED`, and turns the index).
//!
//! **Present modes**, from `Present`'s interval and flags: interval 0 with
//! `DXGI_PRESENT_ALLOW_TEARING` is `IMMEDIATE`, else `MAILBOX`, else
//! `FIFO`; interval 0 without it shows the latest frame at the next
//! refresh without tearing, `MAILBOX`, else `FIFO`; intervals 1 to 4 are
//! `FIFO` (Vulkan has no interval above 1: said once). A change of mode
//! makes the swapchain again. A window with no area (minimised) presents
//! nothing: Vulkan has no swapchain of zero extent
//! (VUID-VkSwapchainCreateInfoKHR-imageExtent-01689).
//!
//! **Colour.** The colour space is DXGI's (`SetColorSpace1`): sRGB
//! (`G22_NONE_P709`) is `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`, scRGB
//! (`G10_NONE_P709`) `EXTENDED_SRGB_LINEAR_EXT`, HDR10
//! (`G2084_NONE_P2020`) `HDR10_ST2084_EXT` (`VK_EXT_swapchain_colorspace`).
//! A colour space is supported where DXGI supports it with the buffers'
//! format (measured: sRGB and HDR10 with the 8- and 10-bit formats, scRGB
//! with half floats alone) *and* the surface offers it in a format the
//! buffer can be copied or blitted into; otherwise `CheckColorSpaceSupport`
//! says no and `SetColorSpace1` answers `E_INVALIDARG`, so the caller
//! falls back to SDR rather than having PQ values shown as sRGB. Where
//! the surface offers no format for the colour space set (the display
//! left HDR), the frame is shown in an sRGB format, said once.
//!
//! **Threads.** Every method holds the swap chain's lock; a present
//! submits through [`Core::submit`] and presents with the Vulkan queue
//! held, so presents from one thread and lists executed from another are
//! ordered by the queue as on D3D12. The lock order is the swap chain's,
//! then the buffer's tracked layouts, then the queue's.
//!
//! **Not done:** exclusive full screen (`SetFullscreenState(TRUE)` answers
//! `DXGI_ERROR_NOT_CURRENTLY_AVAILABLE`), the frame-latency waitable
//! object, frame statistics, `SetHDRMetaData` (no `VK_EXT_hdr_metadata`
//! on the device): logged stubs, none of which `larp-gpu` calls.

// The `*_Impl` methods take DXGI's arguments as DXGI passes them: raw
// pointers the COM caller vouches for (as in `object.rs`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::{Arc, Mutex};

use ash::vk;
use windows::Win32::Foundation::{E_INVALIDARG, HWND, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic, IsWindow};
use windows_core::{BOOL, ComObject, GUID, HRESULT, IUnknown, IUnknownImpl, Interface, implement};

use crate::d3d12::core::Core;
use crate::d3d12::layout::Use;
use crate::d3d12::object::{Base, hand_out, stub};
use crate::d3d12::queue::Queue;
use crate::d3d12::resource::Resource;
use crate::d3d12::texture::Image;

/// `vkAcquireNextImageKHR` as the swap chain calls it; replaceable
/// ([`SwapChain::set_present_functions`]).
pub type AcquireFn = vk::PFN_vkAcquireNextImageKHR;
/// `vkQueuePresentKHR` as the swap chain calls it; replaceable.
pub type PresentFn = vk::PFN_vkQueuePresentKHR;

/// The four formats a flip-model swap chain's buffers may have.
pub fn is_swap_format(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_R10G10B10A2_UNORM
            | DXGI_FORMAT_R16G16B16A16_FLOAT
    )
}

/// Whether DXGI presents buffers of `format` in colour space `cs`
/// (`CheckColorSpaceSupport` on a D3D12 flip-model swap chain, measured).
pub fn dxgi_supports(format: DXGI_FORMAT, cs: DXGI_COLOR_SPACE_TYPE) -> bool {
    match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT => cs == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        f if is_swap_format(f) => matches!(
            cs,
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 | DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
        ),
        _ => false,
    }
}

/// The colour space a swap chain of `format` starts in: scRGB for half
/// floats (DXGI composes them as linear values, and presents them in no
/// other colour space it has), sRGB for the rest.
pub fn default_color_space(format: DXGI_FORMAT) -> DXGI_COLOR_SPACE_TYPE {
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
    } else {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    }
}

/// Vulkan's colour space for DXGI's, where it has one.
pub fn vk_color_space(cs: DXGI_COLOR_SPACE_TYPE) -> Option<vk::ColorSpaceKHR> {
    Some(match cs {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 => vk::ColorSpaceKHR::SRGB_NONLINEAR,
        DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 => vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 => vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        _ => return None,
    })
}

/// The surface formats a buffer of `buffer` (its Vulkan format) may be
/// shown in, in colour space `cs`, best first: its own format, then those
/// that keep its precision. scRGB's values are linear and past 1: floats
/// alone. No sRGB-encoded format: a blit into one would encode values
/// that are encoded already.
pub fn candidates(buffer: vk::Format, cs: vk::ColorSpaceKHR) -> Vec<vk::Format> {
    use vk::Format as F;
    let rest: &[F] = match cs {
        vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT => &[F::R16G16B16A16_SFLOAT],
        vk::ColorSpaceKHR::HDR10_ST2084_EXT => &[
            F::A2B10G10R10_UNORM_PACK32,
            F::A2R10G10B10_UNORM_PACK32,
            F::R16G16B16A16_SFLOAT,
            F::B8G8R8A8_UNORM,
            F::R8G8B8A8_UNORM,
        ],
        _ => &[
            F::B8G8R8A8_UNORM,
            F::R8G8B8A8_UNORM,
            F::A2B10G10R10_UNORM_PACK32,
            F::A2R10G10B10_UNORM_PACK32,
            F::R16G16B16A16_SFLOAT,
        ],
    };
    let mut out = Vec::new();
    if cs != vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT || buffer == F::R16G16B16A16_SFLOAT {
        out.push(buffer);
    }
    for &f in rest {
        if !out.contains(&f) {
            out.push(f);
        }
    }
    out
}

/// How a present waits for the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Interval 0 with tearing allowed.
    Tearing,
    /// Interval 0: the latest frame at the next refresh.
    Latest,
    /// Interval 1 or more: every frame, one refresh each.
    Vsync,
}

impl Mode {
    /// The present modes that do what this mode asks, best first. `FIFO`
    /// is always offered (VUID-VkSwapchainCreateInfoKHR-presentMode-01281
    /// and the specification's "VK_PRESENT_MODE_FIFO_KHR is required to
    /// be supported").
    pub fn present_modes(self) -> &'static [vk::PresentModeKHR] {
        use vk::PresentModeKHR as P;
        match self {
            Mode::Tearing => &[P::IMMEDIATE, P::MAILBOX, P::FIFO],
            Mode::Latest => &[P::MAILBOX, P::FIFO],
            Mode::Vsync => &[P::FIFO],
        }
    }

    /// The first of [`Mode::present_modes`] among `offered`.
    pub fn choose(self, offered: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
        self.present_modes()
            .iter()
            .copied()
            .find(|m| offered.contains(m))
            .unwrap_or(vk::PresentModeKHR::FIFO)
    }
}

/// `IDXGISwapChain4`.
#[implement(IDXGISwapChain4, Agile = false)]
pub struct SwapChain {
    base: Base,
    queue: ComObject<Queue>,
    /// The window, as a number (`HWND` is not `Send`).
    hwnd: isize,
    /// Made with `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`: presents may name
    /// it, and resizes must keep it.
    tearing: bool,
    /// [`warm_presentation`]'s: presented while the device's first present
    /// is being made ahead, which the device's other swap chains are not.
    warm_up: bool,
    state: Mutex<State>,
}

crate::d3d12::abi::object!(SwapChain, SwapChain_Impl, interface1_idxgiswapchain4: IDXGISwapChain4_Vtbl {
    swapchain_out.base__.base__.base__.base__,
    swapchain1_out.base__.base__.base__,
});

struct State {
    desc: DXGI_SWAP_CHAIN_DESC1,
    buffers: Vec<ComObject<Resource>>,
    index: u32,
    /// Presents made (`GetLastPresentCount`).
    presents: u32,
    color_space: DXGI_COLOR_SPACE_TYPE,
    out: Output,
}

/// What [`crate::vendor::interop`] tells of the Vulkan side. The handles
/// are valid until the next `Present`, `ResizeBuffers` or
/// `SetColorSpace1`, any of which may make the swapchain again (its
/// `generation` then rises).
#[derive(Clone)]
pub struct Presentation {
    pub surface: vk::SurfaceKHR,
    /// Null where none is made yet (before the first present, or while
    /// the window has no area).
    pub swapchain: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub format: vk::SurfaceFormatKHR,
    pub extent: vk::Extent2D,
    pub present_mode: vk::PresentModeKHR,
    pub generation: u64,
}

/// The Vulkan side: the surface, the swapchain, what a present uses.
struct Output {
    core: Arc<Core>,
    slot: usize,
    surface_fns: ash::khr::surface::Instance,
    swapchain_fns: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    /// One per swapchain image: the copy signals it, the present waits
    /// for it. Reused when its image is acquired again, which is when the
    /// presentation engine is done with it (Khronos' guide to swapchain
    /// semaphore reuse; VUID-vkQueueSubmit2-semaphore-03868).
    rendered: Vec<vk::Semaphore>,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    mode: vk::PresentModeKHR,
    /// What the swapchain was made for: the buffers' Vulkan format, the
    /// colour space asked and the mode. It is made again where any
    /// differs, or where `stale`.
    made_for: Option<(vk::Format, DXGI_COLOR_SPACE_TYPE, Mode)>,
    /// The window's client area and the buffers' size the swapchain was
    /// made at: while both are the same, the swapchain is presented
    /// without asking the surface again ([`Output::ensure`]).
    made_at: ((u32, u32), (u32, u32)),
    stale: bool,
    generation: u64,
    acquire: AcquireFn,
    present: PresentFn,
    pool: vk::CommandPool,
    /// Command buffers and acquire semaphores, each with the slot's value
    /// of the submission that last used it (free once the slot is there).
    commands: Vec<(vk::CommandBuffer, u64)>,
    acquired: Vec<(vk::Semaphore, u64)>,
}

// SAFETY: Vulkan handles are plain values; every use is under the swap
// chain's lock.
unsafe impl Send for Output {}

/// Why a present showed nothing, short of failing.
enum Shown {
    Yes,
    /// The window has no area, or the swapchain was out of date twice.
    Nothing,
    /// `DXGI_PRESENT_DO_NOT_WAIT` and no image was free.
    Busy,
}

fn client_size(hwnd: isize) -> (u32, u32) {
    let mut r = RECT::default();
    // SAFETY: any window handle; a dead one fails and reads nothing.
    let _ = unsafe { GetClientRect(HWND(hwnd as *mut _), &mut r) };
    (
        (r.right - r.left).max(0) as u32,
        (r.bottom - r.top).max(0) as u32,
    )
}

fn minimised(hwnd: isize) -> bool {
    // SAFETY: any window handle.
    unsafe { IsIconic(HWND(hwnd as *mut _)).as_bool() }
}

impl Output {
    fn new(core: &Arc<Core>, slot: usize, hwnd: isize) -> windows_core::Result<Self> {
        let vk = &core.vk;
        let instance = vk.instance();
        if !instance.surface || !instance.win32_surface {
            tracing::warn!("d3d12 on vulkan: no swap chain: the instance has no win32 surfaces");
            return Err(DXGI_ERROR_UNSUPPORTED.into());
        }
        let surface_fns = ash::khr::surface::Instance::new(instance.entry(), instance.raw());
        let swapchain_fns = ash::khr::swapchain::Device::new(instance.raw(), vk.raw());
        let acquire = swapchain_fns.fp().acquire_next_image_khr;
        let present = swapchain_fns.fp().queue_present_khr;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(core.slots[slot].family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a live device; the family exists.
        let pool = unsafe { vk.raw().create_command_pool(&info, None) }
            .map_err(|r| windows_core::Error::from(core.failed(r)))?;
        let mut out = Self {
            core: core.clone(),
            slot,
            surface_fns,
            swapchain_fns,
            surface: vk::SurfaceKHR::null(),
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            rendered: Vec::new(),
            format: vk::SurfaceFormatKHR::default(),
            extent: vk::Extent2D::default(),
            mode: vk::PresentModeKHR::FIFO,
            made_for: None,
            made_at: ((0, 0), (0, 0)),
            stale: false,
            generation: 0,
            acquire,
            present,
            pool,
            commands: Vec::new(),
            acquired: Vec::new(),
        };
        out.make_surface(hwnd)?;
        Ok(out)
    }

    /// The surface of `hwnd`, checked to be presentable from the slot's
    /// family (`vkGetPhysicalDeviceSurfaceSupportKHR`).
    fn make_surface(&mut self, hwnd: isize) -> windows_core::Result<()> {
        let vk = &self.core.vk;
        let instance = vk.instance();
        let win32 = ash::khr::win32_surface::Instance::new(instance.entry(), instance.raw());
        // SAFETY: the module the window's class may be in; any module
        // handle names the process to the driver.
        let module = unsafe { windows::Win32::System::LibraryLoader::GetModuleHandleW(None) }
            .map(|m| m.0 as isize)
            .unwrap_or(0);
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(module)
            .hwnd(hwnd);
        // SAFETY: a live instance with the extension; `hwnd` is a window
        // (the caller checked).
        let surface = unsafe { win32.create_win32_surface(&info, None) }
            .map_err(|r| windows_core::Error::from(self.core.failed(r)))?;
        let family = self.core.slots[self.slot].family;
        // SAFETY: the device's own physical device and a live surface.
        let ok = unsafe {
            self.surface_fns.get_physical_device_surface_support(
                vk.adapter.physical,
                family,
                surface,
            )
        };
        if !ok.unwrap_or(false) {
            // SAFETY: just made, never used.
            unsafe { self.surface_fns.destroy_surface(surface, None) };
            tracing::warn!(
                family,
                "d3d12 on vulkan: the queue's family cannot present to the window"
            );
            return Err(DXGI_ERROR_UNSUPPORTED.into());
        }
        self.surface = surface;
        Ok(())
    }

    /// The surface's formats.
    fn surface_formats(&self) -> Vec<vk::SurfaceFormatKHR> {
        // SAFETY: the device's own physical device and a live surface.
        unsafe {
            self.surface_fns
                .get_physical_device_surface_formats(self.core.vk.adapter.physical, self.surface)
        }
        .unwrap_or_default()
    }

    /// Whether the copy writes `to` from a buffer of `from`: the same
    /// format, or a blit the driver does into `to` (`BLIT_DST`; every
    /// buffer format blits from, being one of Vulkan's mandatory blit
    /// sources).
    fn writable(&self, from: vk::Format, to: vk::Format) -> bool {
        if from == to {
            return true;
        }
        let mut props = vk::FormatProperties2::default();
        // SAFETY: the device's own physical device.
        unsafe {
            self.core
                .vk
                .instance()
                .raw()
                .get_physical_device_format_properties2(
                    self.core.vk.adapter.physical,
                    to,
                    &mut props,
                )
        };
        props
            .format_properties
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::BLIT_DST)
    }

    /// The surface format a buffer of `buffer` is shown in, in colour
    /// space `cs`; `None` where the surface offers none.
    fn choose_format(
        &self,
        formats: &[vk::SurfaceFormatKHR],
        buffer: vk::Format,
        cs: vk::ColorSpaceKHR,
    ) -> Option<vk::SurfaceFormatKHR> {
        candidates(buffer, cs).into_iter().find_map(|f| {
            formats
                .iter()
                .find(|s| s.format == f && s.color_space == cs)
                .filter(|_| self.writable(buffer, f))
                .copied()
        })
    }

    /// Whether the surface shows buffers of `buffer` in DXGI colour space
    /// `cs`.
    fn supports(&self, buffer: vk::Format, cs: DXGI_COLOR_SPACE_TYPE) -> bool {
        let Some(vcs) = vk_color_space(cs) else {
            return false;
        };
        if vcs != vk::ColorSpaceKHR::SRGB_NONLINEAR && !self.core.vk.instance().swapchain_colorspace
        {
            return false;
        }
        self.choose_format(&self.surface_formats(), buffer, vcs)
            .is_some()
    }

    /// Waits for the queue to run all it was given, presents included,
    /// so the swapchain and what presents wait on may be destroyed.
    fn idle(&self) {
        let core = &self.core;
        core.vk.queues()[core.slots[self.slot].queue].with(|q| {
            // SAFETY: the queue is held.
            if let Err(r) = unsafe { core.vk.raw().queue_wait_idle(q) } {
                let _ = core.failed(r);
            }
        });
    }

    /// Destroys the swapchain and its semaphores (the queue idle first).
    fn drop_swapchain(&mut self) {
        if self.swapchain == vk::SwapchainKHR::null() {
            return;
        }
        self.idle();
        let device = self.core.vk.raw();
        // SAFETY: the queue has run everything that used them.
        unsafe {
            for s in self.rendered.drain(..) {
                device.destroy_semaphore(s, None);
            }
            self.swapchain_fns.destroy_swapchain(self.swapchain, None);
        }
        self.swapchain = vk::SwapchainKHR::null();
        self.images.clear();
        self.made_for = None;
    }

    /// Makes the swapchain where there is none, or it is not what
    /// `buffer`, `cs` and `mode` want, or stale. `Ok(false)` where the
    /// window has no area: nothing to present into.
    fn ensure(
        &mut self,
        hwnd: isize,
        size: (u32, u32),
        buffer: vk::Format,
        cs: DXGI_COLOR_SPACE_TYPE,
        mode: Mode,
    ) -> Result<bool, vk::Result> {
        if self.surface == vk::SurfaceKHR::null() {
            self.make_surface(hwnd)
                .map_err(|_| vk::Result::ERROR_SURFACE_LOST_KHR)?;
        }
        // The surface's capabilities are asked only where something may
        // have changed them: a Win32 surface's extent is the window's
        // client area, which is read here for a microsecond, where asking
        // the surface cost AMD's driver about 80 us at every present. Any
        // other change (another monitor, a mode the surface no longer
        // takes) makes an acquire or a present answer out of date or
        // suboptimal, which makes the swapchain `stale`.
        let client = client_size(hwnd);
        if !self.stale
            && self.swapchain != vk::SwapchainKHR::null()
            && self.made_for == Some((buffer, cs, mode))
            && self.made_at == (client, size)
        {
            return Ok(true);
        }
        let physical = self.core.vk.adapter.physical;
        // SAFETY: the device's own physical device and a live surface.
        let caps = unsafe {
            self.surface_fns
                .get_physical_device_surface_capabilities(physical, self.surface)
        }?;
        // A surface whose size the swapchain sets
        // (`currentExtent` 0xFFFFFFFF) takes the buffers'.
        let extent = if caps.current_extent.width == u32::MAX {
            vk::Extent2D {
                width: size
                    .0
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: size
                    .1
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        } else {
            caps.current_extent
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok(false);
        }
        if !self.stale
            && self.swapchain != vk::SwapchainKHR::null()
            && self.extent == extent
            && self.made_for == Some((buffer, cs, mode))
        {
            self.made_at = (client, size);
            return Ok(true);
        }
        let formats = self.surface_formats();
        let wanted = vk_color_space(cs).unwrap_or(vk::ColorSpaceKHR::SRGB_NONLINEAR);
        let format = match self.choose_format(&formats, buffer, wanted) {
            Some(f) => f,
            None => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        color_space = cs.0,
                        "d3d12 on vulkan: the surface shows no format in the swap chain's colour space; \
                         shown as sRGB (said once)"
                    )
                });
                self.choose_format(&formats, buffer, vk::ColorSpaceKHR::SRGB_NONLINEAR)
                    .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?
            }
        };
        // SAFETY: as above.
        let modes = unsafe {
            self.surface_fns
                .get_physical_device_surface_present_modes(physical, self.surface)
        }?;
        let present_mode = mode.choose(&modes);
        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
        {
            tracing::warn!("d3d12 on vulkan: the surface's images cannot be copied into");
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
        // Three images where the surface allows: one shown, one queued,
        // one being written, as DXGI's default latency of three frames.
        let mut count = (caps.min_image_count + 1).max(3);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|&a| caps.supported_composite_alpha.contains(a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(self.swapchain);
        // SAFETY: a live device and surface; the old swapchain, if any,
        // is ours and retired by this call.
        let made = unsafe { self.swapchain_fns.create_swapchain(&info, None) };
        // The old one goes whether or not a new one was made.
        self.drop_swapchain();
        let swapchain = made?;
        self.swapchain = swapchain;
        // SAFETY: the swapchain was just made.
        self.images = unsafe { self.swapchain_fns.get_swapchain_images(swapchain) }?;
        let device = self.core.vk.raw();
        for _ in 0..self.images.len() {
            // SAFETY: a live device; a plain binary semaphore.
            let s = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            self.rendered.push(s);
        }
        for (i, &image) in self.images.iter().enumerate() {
            self.core.vk.set_name(
                vk::ObjectType::IMAGE,
                vk::Handle::as_raw(image),
                &format!("swapchain image {i}"),
            );
        }
        self.format = format;
        self.extent = extent;
        self.mode = present_mode;
        self.made_for = Some((buffer, cs, mode));
        self.made_at = (client, size);
        self.stale = false;
        self.generation += 1;
        tracing::debug!(
            width = extent.width,
            height = extent.height,
            format = format.format.as_raw(),
            color_space = format.color_space.as_raw(),
            mode = present_mode.as_raw(),
            images = self.images.len(),
            "d3d12 on vulkan: swapchain made"
        );
        Ok(true)
    }

    /// What the slot has run.
    fn completed(&self) -> u64 {
        let timeline = self.core.slots[self.slot].timeline;
        // SAFETY: a live semaphore.
        unsafe { self.core.vk.raw().get_semaphore_counter_value(timeline) }.unwrap_or(0)
    }

    /// An acquire semaphore no submission still waits on, and its place.
    fn free_semaphore(&mut self) -> Result<usize, vk::Result> {
        let done = self.completed();
        if let Some(i) = self.acquired.iter().position(|&(_, v)| v <= done) {
            return Ok(i);
        }
        // SAFETY: a live device; a plain binary semaphore.
        let s = unsafe {
            self.core
                .vk
                .raw()
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }?;
        self.acquired.push((s, 0));
        Ok(self.acquired.len() - 1)
    }

    /// A command buffer no submission still runs, and its place.
    fn free_command(&mut self) -> Result<usize, vk::Result> {
        let done = self.completed();
        if let Some(i) = self.commands.iter().position(|&(_, v)| v <= done) {
            return Ok(i);
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is ours, used under the swap chain's lock.
        let c = unsafe { self.core.vk.raw().allocate_command_buffers(&info) }?[0];
        self.commands.push((c, 0));
        Ok(self.commands.len() - 1)
    }

    /// Acquires an image: its index and the semaphore's place. `None`
    /// for `DO_NOT_WAIT` with no image free, or a swapchain out of date
    /// (made stale).
    fn acquire(&mut self, wait: bool) -> Result<Option<(u32, usize)>, vk::Result> {
        let at = self.free_semaphore()?;
        let semaphore = self.acquired[at].0;
        let mut index = 0;
        let timeout = if wait { u64::MAX } else { 0 };
        // SAFETY: a live swapchain of this device, used under the swap
        // chain's lock; the semaphore is unsignalled with no wait pending
        // (its last waiting submission has run, or it was never used).
        let r = unsafe {
            (self.acquire)(
                self.core.vk.raw().handle(),
                self.swapchain,
                timeout,
                semaphore,
                vk::Fence::null(),
                &mut index,
            )
        };
        match r {
            vk::Result::SUCCESS => Ok(Some((index, at))),
            vk::Result::SUBOPTIMAL_KHR => {
                self.stale = true;
                Ok(Some((index, at)))
            }
            vk::Result::TIMEOUT | vk::Result::NOT_READY => Ok(None),
            vk::Result::ERROR_OUT_OF_DATE_KHR => {
                self.stale = true;
                Err(r)
            }
            r => Err(r),
        }
    }

    /// Records the copy of `src` into swapchain image `index`: `src` is
    /// in `from` (`UNDEFINED` for a buffer never written) and is left in
    /// `src_layout`, a layout of its own D3D12 state.
    fn record(
        &self,
        command: vk::CommandBuffer,
        src: &Image,
        from: vk::ImageLayout,
        src_layout: vk::ImageLayout,
        index: u32,
    ) -> Result<(), vk::Result> {
        let device = self.core.vk.raw();
        let dst = self.images[index as usize];
        let color = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copy_from = if Use::CopySource.accepts(src_layout) {
            src_layout
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let barrier = |image, old, new, src_stage, src_access, dst_stage, dst_access| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color)
        };
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let before = [
            // The buffer: after all earlier work, to be read by the copy.
            barrier(
                src.raw,
                from,
                copy_from,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::ALL_TRANSFER,
                A::TRANSFER_READ,
            ),
            // The swapchain image: its contents not kept; after the
            // acquire's semaphore, which every stage waits for.
            barrier(
                dst,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                S::ALL_COMMANDS,
                A::NONE,
                S::ALL_TRANSFER,
                A::TRANSFER_WRITE,
            ),
        ];
        let mut after = vec![barrier(
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::ALL_COMMANDS,
            A::NONE,
        )];
        if copy_from != src_layout {
            after.push(barrier(
                src.raw,
                copy_from,
                src_layout,
                S::ALL_TRANSFER,
                A::NONE,
                S::ALL_COMMANDS,
                A::MEMORY_READ | A::MEMORY_WRITE,
            ));
        }
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let same_size =
            src.extent.width == self.extent.width && src.extent.height == self.extent.height;
        // SAFETY: the command buffer is not pending (its last submission
        // has run) and its pool is used under the swap chain's lock; both
        // images are live, in the layouts named.
        unsafe {
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&before),
            );
            if same_size && src.format == self.format.format {
                let region = [vk::ImageCopy {
                    src_subresource: layers,
                    dst_subresource: layers,
                    extent: src.extent,
                    ..Default::default()
                }];
                device.cmd_copy_image(
                    command,
                    src.raw,
                    copy_from,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            } else {
                // DXGI's default scaling (`DXGI_SCALING_STRETCH`): the
                // buffer stretched over the window.
                let corner = |w: u32, h: u32| {
                    [
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: w as i32,
                            y: h as i32,
                            z: 1,
                        },
                    ]
                };
                let region = [vk::ImageBlit {
                    src_subresource: layers,
                    src_offsets: corner(src.extent.width, src.extent.height),
                    dst_subresource: layers,
                    dst_offsets: corner(self.extent.width, self.extent.height),
                }];
                let filter = if same_size {
                    vk::Filter::NEAREST
                } else {
                    vk::Filter::LINEAR
                };
                device.cmd_blit_image(
                    command,
                    src.raw,
                    copy_from,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                    filter,
                );
            }
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&after),
            );
            device.end_command_buffer(command)?;
        }
        Ok(())
    }

    /// Shows `buffer`: acquires, copies, presents.
    fn show(
        &mut self,
        hwnd: isize,
        buffer: &Image,
        cs: DXGI_COLOR_SPACE_TYPE,
        mode: Mode,
        wait: bool,
    ) -> Result<Shown, vk::Result> {
        let size = (buffer.extent.width, buffer.extent.height);
        let mut tries = 0;
        let (index, at) = loop {
            if !self.ensure(hwnd, size, buffer.format, cs, mode)? {
                return Ok(Shown::Nothing);
            }
            match self.acquire(wait) {
                Ok(Some(got)) => break got,
                Ok(None) => return Ok(Shown::Busy),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if tries == 0 => tries += 1,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(Shown::Nothing),
                Err(e) => return Err(e),
            }
        };
        let semaphore = self.acquired[at].0;
        let slot = self.slot;
        let core = self.core.clone();
        // The buffer's layout as the submissions so far leave it, held
        // until this submission is made, so none comes between.
        let mut global = buffer.global.lock().unwrap_or_else(|e| e.into_inner());
        let mut layout = global[0];
        if layout == vk::ImageLayout::UNDEFINED {
            // Never written: its contents are undefined, as a new DXGI
            // buffer's; in `COMMON`'s layout from here on.
            layout = buffer.home(0);
        }
        let c = self.free_command()?;
        let command = self.commands[c].0;
        let recorded = self.record(command, buffer, global[0], layout, index);
        let submitted = recorded.and_then(|()| {
            core.submit(
                slot,
                &[(semaphore, 0)],
                &[command],
                &[(self.rendered[index as usize], 0)],
            )
            .map_err(|_| {
                if core.lost() {
                    vk::Result::ERROR_DEVICE_LOST
                } else {
                    vk::Result::ERROR_UNKNOWN
                }
            })
        });
        let value = match submitted {
            Ok(v) => v,
            Err(e) => {
                // The acquire's signal must still be waited for before the
                // semaphore is used again; the image stays acquired until
                // the swapchain is made again.
                self.stale = true;
                if let Ok(v) = core.submit(slot, &[(semaphore, 0)], &[], &[]) {
                    self.acquired[at].1 = v;
                }
                return Err(e);
            }
        };
        global[0] = layout;
        drop(global);
        self.commands[c].1 = value;
        self.acquired[at].1 = value;
        let waits = [self.rendered[index as usize]];
        let swapchains = [self.swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let present = self.present;
        let r = core.vk.queues()[core.slots[slot].queue].with(|q| {
            // SAFETY: the queue is held; the image was acquired and its
            // copy, which leaves it in `PRESENT_SRC_KHR`, signals the
            // semaphore waited for.
            unsafe { present(q, &info) }
        });
        match r {
            vk::Result::SUCCESS => Ok(Shown::Yes),
            vk::Result::SUBOPTIMAL_KHR | vk::Result::ERROR_OUT_OF_DATE_KHR => {
                // The semaphore wait happens whatever the answer
                // (`vkQueuePresentKHR`: "the set of queue operations are
                // still considered to be enqueued"); made again next time.
                self.stale = true;
                Ok(Shown::Yes)
            }
            r => Err(r),
        }
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.drop_swapchain();
        self.idle();
        let device = self.core.vk.raw();
        let pool = self.pool;
        let semaphores: Vec<vk::Semaphore> = self.acquired.drain(..).map(|(s, _)| s).collect();
        let surface = self.surface;
        let surface_fns = self.surface_fns.clone();
        // SAFETY: the queue is idle: nothing uses them.
        unsafe {
            for s in semaphores {
                device.destroy_semaphore(s, None);
            }
            if surface != vk::SurfaceKHR::null() {
                surface_fns.destroy_surface(surface, None);
            }
        }
        // The pool after the retirements that free into it.
        self.core.retire(move |device| {
            // SAFETY: none of its command buffers runs any more.
            unsafe { device.destroy_command_pool(pool, None) };
        });
    }
}

/// Makes the swap chain's buffers: committed render-target textures of
/// `queue`'s device, as DXGI's are (`DXGI_USAGE_RENDER_TARGET_OUTPUT`).
fn make_buffers(
    queue: &Queue,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> windows_core::Result<Vec<ComObject<Resource>>> {
    let device = &queue.device;
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let rd = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(desc.Width),
        Height: desc.Height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: desc.Format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    (0..desc.BufferCount)
        .map(|i| {
            let r = Resource::committed_texture(
                device,
                &props,
                D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                &rd,
                &[],
            )?;
            if let Some(image) = &r.image {
                device.core.vk.set_name(
                    vk::ObjectType::IMAGE,
                    vk::Handle::as_raw(image.raw),
                    &format!("swap chain buffer {i}"),
                );
            }
            Ok(r.into_com())
        })
        .collect()
}

/// The size a description of 0 by 0 takes: the window's client area, at
/// least a pixel each way.
fn sized(desc: &mut DXGI_SWAP_CHAIN_DESC1, hwnd: isize) {
    if desc.Width == 0 || desc.Height == 0 {
        let (w, h) = client_size(hwnd);
        if desc.Width == 0 {
            desc.Width = w.max(1);
        }
        if desc.Height == 0 {
            desc.Height = h.max(1);
        }
    }
}

/// A flip-model swap chain on `queue` (a direct queue of this crate's)
/// presenting to `hwnd`, as `IDXGIFactory2::CreateSwapChainForHwnd` makes
/// one on D3D12: `DXGI_ERROR_INVALID_CALL` for another queue or a
/// description DXGI refuses (not flip model, a buffer count outside 2 to
/// 16, multisampled, a format other than the four), `E_INVALIDARG` for a
/// queue that is not ours or a dead window, `DXGI_ERROR_UNSUPPORTED`
/// where the queue's family cannot present to the window.
pub fn create_swap_chain(
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> windows_core::Result<IDXGISwapChain3> {
    make_swap_chain(queue, hwnd, desc, false)
}

/// [`create_swap_chain`]; `warm_up`: [`warm_presentation`]'s own, whose
/// presents are made while the device's others show nothing.
fn make_swap_chain(
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
    warm_up: bool,
) -> windows_core::Result<IDXGISwapChain3> {
    let queue = queue.cast_object::<Queue>().map_err(|_| E_INVALIDARG)?;
    // SAFETY: any window handle.
    if !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
        return Err(E_INVALIDARG.into());
    }
    let flip = matches!(
        desc.SwapEffect,
        DXGI_SWAP_EFFECT_FLIP_DISCARD | DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL
    );
    if queue.desc.Type != D3D12_COMMAND_LIST_TYPE_DIRECT
        || !flip
        || !(2..=16).contains(&desc.BufferCount)
        || desc.SampleDesc.Count != 1
        || !is_swap_format(desc.Format)
    {
        return Err(DXGI_ERROR_INVALID_CALL.into());
    }
    let hwnd = hwnd.0 as isize;
    let mut desc = *desc;
    sized(&mut desc, hwnd);
    let out = Output::new(&queue.device.core, queue.slot, hwnd)?;
    let buffers = make_buffers(&queue, &desc)?;
    let tearing = desc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 != 0;
    let chain = SwapChain {
        base: Base::default(),
        queue,
        hwnd,
        tearing,
        warm_up,
        state: Mutex::new(State {
            desc,
            buffers,
            index: 0,
            presents: 0,
            color_space: default_color_space(desc.Format),
            out,
        }),
    };
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        buffers = desc.BufferCount,
        tearing,
        "d3d12 on vulkan: swap chain made"
    );
    let made: IDXGISwapChain4 = chain.into_com().into_interface();
    made.cast()
}

/// Whether `adapter`'s driver does, at a device's first present, work
/// worth doing ahead ([`warm_presentation`]): AMD's Windows driver.
pub(crate) fn warms_presentation(adapter: &crate::Adapter) -> bool {
    adapter.identity.driver_id == vk::DriverId::AMD_PROPRIETARY.as_raw()
}

/// Loads, on a thread of its own, the D3D12 driver of the adapter of
/// `luid` (DXGI's numbering): makes a D3D12 device on it and lets it go.
/// The Vulkan driver loads that driver at the first present
/// ([`warm_presentation`]); begun before the Vulkan device is made, the
/// loading (seconds with the system's file cache cold) runs beside it.
pub(crate) fn load_d3d12_driver(luid: Option<[u8; 8]>) -> Option<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("larp-vk-d3d12-driver-load".into())
        .spawn(move || {
            let t = std::time::Instant::now();
            // SAFETY: plain object creation; the device is let go at once.
            let made = unsafe {
                let factory: IDXGIFactory4 = match CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) {
                    Ok(f) => f,
                    Err(_) => return,
                };
                let adapter: Option<IDXGIAdapter1> = luid.and_then(|l| {
                    factory
                        .EnumAdapterByLuid(windows::Win32::Foundation::LUID {
                            LowPart: u32::from_le_bytes([l[0], l[1], l[2], l[3]]),
                            HighPart: i32::from_le_bytes([l[4], l[5], l[6], l[7]]),
                        })
                        .ok()
                });
                let level = windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
                let mut device: Option<ID3D12Device> = None;
                match &adapter {
                    Some(a) => D3D12CreateDevice(a, level, &mut device),
                    None => D3D12CreateDevice(None, level, &mut device),
                }
            };
            tracing::debug!(
                ms = t.elapsed().as_millis() as u64,
                made = made.is_ok(),
                "d3d12 on vulkan: the card's D3D12 driver loaded"
            );
        })
        .ok()
}

/// The devices ([`Core`]s, by address) whose first present is being made
/// ahead ([`warm_presentation`]).
static WARMING: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn warming(core: &Arc<Core>) -> bool {
    WARMING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&(Arc::as_ptr(core) as usize))
}

/// Makes the device's first present on a thread of its own, to a small
/// window of its own that is never shown, once `loading`
/// ([`load_d3d12_driver`]) is done; until then a present to any other
/// swap chain of the device shows nothing and returns at once, as one to
/// a minimised window ([`SwapChain::present`]).
///
/// AMD's Windows driver makes a D3D12 device of its own inside the first
/// `vkQueuePresentKHR` of a Vulkan device (`IcdPresentBuffers` calling
/// `D3D12CreateDevice`, which loads and sets up the card's D3D12 driver):
/// about 100 ms in a small program, 7 s in a title's start with the
/// system's file cache cold (measured). An application presents from the
/// thread that owns its window: that window answered no message for those
/// seconds, and Windows covered it with its white "not responding" ghost
/// until the present returned. Later swapchains' first presents take about
/// 10 ms, so the once-per-device part is all made here.
pub(crate) fn warm_presentation(device: &ID3D12Device, loading: Option<std::thread::JoinHandle<()>>) {
    // SAFETY: plain object creation on a live device.
    let queue: windows_core::Result<ID3D12CommandQueue> = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    };
    let Ok(queue) = queue else { return };
    let Ok(ours) = queue.cast_object::<Queue>() else { return };
    let key = Arc::as_ptr(&ours.device.core) as usize;
    drop(ours);
    WARMING.lock().unwrap_or_else(|e| e.into_inner()).push(key);
    let done = move || {
        WARMING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&k| k != key)
    };
    let spawned = std::thread::Builder::new()
        .name("larp-vk-present-warm-up".into())
        .spawn(move || {
            let t = std::time::Instant::now();
            if let Some(loading) = loading {
                let _ = loading.join();
            }
            let loaded = t.elapsed();
            match present_once_unseen(&queue) {
                Ok(()) => tracing::info!(
                    loading_ms = loaded.as_millis() as u64,
                    ms = t.elapsed().as_millis() as u64,
                    "d3d12 on vulkan: the driver's first present made ahead, to a window never shown"
                ),
                Err(e) => tracing::info!(error = %e, "d3d12 on vulkan: no present made ahead"),
            }
            // The device's address leaves the list while the queue still
            // holds the device: a later device at that address is never
            // taken for this one.
            done();
            drop(queue);
        });
    if let Err(e) = spawned {
        WARMING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&k| k != key);
        tracing::info!(error = %e, "d3d12 on vulkan: no thread for a present made ahead");
    }
}

/// [`warm_presentation`]'s present: an 8 by 8 swap chain on `queue`, for
/// a pop-up tool window of this thread that is never shown (nothing on the
/// screen or the task bar), presented once.
fn present_once_unseen(queue: &ID3D12CommandQueue) -> windows_core::Result<()> {
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassW, WNDCLASSW, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_POPUP,
    };
    unsafe extern "system" fn proc(
        h: HWND,
        m: u32,
        w: windows::Win32::Foundation::WPARAM,
        l: windows::Win32::Foundation::LPARAM,
    ) -> windows::Win32::Foundation::LRESULT {
        // SAFETY: the system's own handling of a message to our window.
        unsafe { DefWindowProcW(h, m, w, l) }
    }
    let class = windows_core::w!("larp-vk present warm-up");
    // SAFETY: plain window creation on this thread; the window is
    // destroyed below on the same thread.
    let hwnd = unsafe {
        let module = GetModuleHandleW(None)?;
        let wc = WNDCLASSW {
            lpfnWndProc: Some(proc),
            hInstance: module.into(),
            lpszClassName: class,
            ..Default::default()
        };
        // A second registration fails harmlessly; the class is the same.
        RegisterClassW(&wc);
        CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            class,
            class,
            WS_POPUP,
            0,
            0,
            8,
            8,
            None,
            None,
            Some(module.into()),
            None,
        )?
    };
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: 8,
        Height: 8,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        ..Default::default()
    };
    let presented = make_swap_chain(queue, hwnd, &desc, true)
        // SAFETY: a live swap chain of ours.
        .and_then(|chain| unsafe { chain.Present(0, DXGI_PRESENT(0)) }.ok());
    // SAFETY: the window this thread made; the swap chain is gone (its
    // release waited for its queue).
    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    presented
}

impl SwapChain {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The Vulkan objects behind the swap chain
    /// ([`crate::vendor::interop`]).
    pub fn presentation(&self) -> Presentation {
        let s = self.lock();
        let o = &s.out;
        Presentation {
            surface: o.surface,
            swapchain: o.swapchain,
            images: o.images.clone(),
            format: o.format,
            extent: o.extent,
            present_mode: o.mode,
            generation: o.generation,
        }
    }

    /// Puts `acquire` and `present` in place of `vkAcquireNextImageKHR`
    /// and `vkQueuePresentKHR` for the presents from here on (`None`: the
    /// loader's again). They are called as those are, with the swap
    /// chain's lock and, for `present`, the queue held.
    pub fn set_present_functions(&self, acquire: Option<AcquireFn>, present: Option<PresentFn>) {
        let mut s = self.lock();
        let fp = s.out.swapchain_fns.fp();
        let (a, p) = (fp.acquire_next_image_khr, fp.queue_present_khr);
        s.out.acquire = acquire.unwrap_or(a);
        s.out.present = present.unwrap_or(p);
    }

    /// `Present`: the current buffer shown, DXGI's answers to its
    /// arguments (the module's notes).
    fn present(&self, interval: u32, flags: DXGI_PRESENT) -> HRESULT {
        let tear = flags.contains(DXGI_PRESENT_ALLOW_TEARING);
        if interval > 4 || (tear && (interval != 0 || !self.tearing)) {
            return DXGI_ERROR_INVALID_CALL;
        }
        let core = &self.queue.device.core;
        if core.lost() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        let mut s = self.lock();
        if flags.contains(DXGI_PRESENT_TEST) {
            return HRESULT(0);
        }
        if interval > 1 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "d3d12 on vulkan: a present interval above 1 waits one refresh (said once)"
                )
            });
        }
        let mode = match (interval, tear) {
            (0, true) => Mode::Tearing,
            (0, false) => Mode::Latest,
            _ => Mode::Vsync,
        };
        let shown = if minimised(self.hwnd) {
            Ok(Shown::Nothing)
        } else if !self.warm_up && warming(core) {
            // Not waited for on the application's thread, which owns its
            // window ([`warm_presentation`]).
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "d3d12 on vulkan: presents show nothing until the driver's first present, made ahead, \
                     is done (said once)"
                )
            });
            Ok(Shown::Nothing)
        } else {
            let State {
                buffers,
                index,
                color_space,
                out,
                ..
            } = &mut *s;
            let image = buffers[*index as usize]
                .image
                .clone()
                .expect("a swap chain buffer is a texture");
            let wait = !flags.contains(DXGI_PRESENT_DO_NOT_WAIT);
            let shown = out.show(self.hwnd, &image, *color_space, mode, wait);
            if let Err(vk::Result::ERROR_SURFACE_LOST_KHR) = shown {
                // Made again at the next present.
                out.drop_swapchain();
                // SAFETY: no swapchain is left on it.
                unsafe { out.surface_fns.destroy_surface(out.surface, None) };
                out.surface = vk::SurfaceKHR::null();
            }
            shown
        };
        match shown {
            Ok(Shown::Busy) => DXGI_ERROR_WAS_STILL_DRAWING,
            Ok(Shown::Yes | Shown::Nothing) => {
                s.index = (s.index + 1) % s.desc.BufferCount;
                s.presents = s.presents.wrapping_add(1);
                HRESULT(0)
            }
            Err(r) => {
                tracing::warn!(error = ?r, "d3d12 on vulkan: a present failed");
                core.failed(r)
            }
        }
    }

    fn get_buffer(
        &self,
        i: u32,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        crate::d3d12::object::clear(out);
        let s = self.lock();
        let b = s
            .buffers
            .get(i as usize)
            .ok_or(windows_core::Error::from(DXGI_ERROR_INVALID_CALL))?;
        let r: ID3D12Resource2 = b.to_interface();
        hand_out(&r, riid, out)
    }

    /// `ResizeBuffers`: new buffers, after every reference to the old ones
    /// was let go (`DXGI_ERROR_INVALID_CALL` where not, as DXGI answers).
    /// 0 keeps the count, the window's size for 0 by 0,
    /// `DXGI_FORMAT_UNKNOWN` keeps the format; the flags must keep
    /// `ALLOW_TEARING` as made (`E_INVALIDARG`). The index is 0 after.
    fn resize(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        flags: u32,
    ) -> windows_core::Result<()> {
        let mut s = self.lock();
        if s.buffers.iter().any(|b| !b.is_reference_count_one()) {
            return Err(DXGI_ERROR_INVALID_CALL.into());
        }
        let tearing = flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 != 0;
        if tearing != self.tearing
            || count > 16
            || count == 1
            || (format != DXGI_FORMAT_UNKNOWN && !is_swap_format(format))
        {
            return Err(E_INVALIDARG.into());
        }
        let mut desc = s.desc;
        if count != 0 {
            desc.BufferCount = count;
        }
        if format != DXGI_FORMAT_UNKNOWN {
            desc.Format = format;
        }
        desc.Width = width;
        desc.Height = height;
        desc.Flags = flags;
        sized(&mut desc, self.hwnd);
        // The old buffers go first: their memory is given back once the
        // queues have run what used them.
        s.buffers.clear();
        match make_buffers(&self.queue, &desc) {
            Ok(b) => s.buffers = b,
            Err(e) => {
                // As before, if that can be made.
                let old = s.desc;
                s.buffers = make_buffers(&self.queue, &old)?;
                return Err(e);
            }
        }
        s.desc = desc;
        s.index = 0;
        s.out.stale = true;
        if !dxgi_supports(desc.Format, s.color_space) {
            s.color_space = default_color_space(desc.Format);
        }
        Ok(())
    }

    fn buffer_format(s: &State) -> vk::Format {
        s.buffers
            .first()
            .and_then(|b| b.image.as_ref())
            .map_or(vk::Format::UNDEFINED, |i| i.format)
    }

    fn check_color_space(&self, cs: DXGI_COLOR_SPACE_TYPE) -> u32 {
        let s = self.lock();
        let ok = dxgi_supports(s.desc.Format, cs) && s.out.supports(Self::buffer_format(&s), cs);
        if ok {
            DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32
        } else {
            0
        }
    }

    fn set_color_space(&self, cs: DXGI_COLOR_SPACE_TYPE) -> windows_core::Result<()> {
        if self.check_color_space(cs) == 0 {
            return Err(E_INVALIDARG.into());
        }
        let mut s = self.lock();
        if s.color_space != cs {
            s.color_space = cs;
            s.out.stale = true;
        }
        Ok(())
    }

    fn desc(&self) -> DXGI_SWAP_CHAIN_DESC {
        let d = self.lock().desc;
        DXGI_SWAP_CHAIN_DESC {
            BufferDesc: DXGI_MODE_DESC {
                Width: d.Width,
                Height: d.Height,
                Format: d.Format,
                Scaling: DXGI_MODE_SCALING_UNSPECIFIED,
                ..Default::default()
            },
            SampleDesc: d.SampleDesc,
            BufferUsage: d.BufferUsage,
            BufferCount: d.BufferCount,
            OutputWindow: HWND(self.hwnd as *mut _),
            Windowed: BOOL(1),
            SwapEffect: d.SwapEffect,
            Flags: d.Flags,
        }
    }

    /// The system's DXGI output whose monitor holds most of the window:
    /// DXGI is still there, only its swap chain is replaced.
    fn containing_output(&self) -> windows_core::Result<IDXGIOutput> {
        // SAFETY: any window handle; plain object creation and queries.
        unsafe {
            let monitor = MonitorFromWindow(HWND(self.hwnd as *mut _), MONITOR_DEFAULTTONEAREST);
            let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
            let mut a = 0;
            while let Ok(adapter) = factory.EnumAdapters1(a) {
                let mut o = 0;
                while let Ok(output) = adapter.EnumOutputs(o) {
                    if output.GetDesc().is_ok_and(|d| d.Monitor == monitor) {
                        return Ok(output);
                    }
                    o += 1;
                }
                a += 1;
            }
        }
        Err(DXGI_ERROR_NOT_FOUND.into())
    }
}

impl IDXGIObject_Impl for SwapChain_Impl {
    fn SetPrivateData(
        &self,
        name: *const GUID,
        size: u32,
        data: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.base.set_private_data(name, size, data)
    }
    fn SetPrivateDataInterface(
        &self,
        name: *const GUID,
        unknown: windows_core::Ref<IUnknown>,
    ) -> windows_core::Result<()> {
        self.base.set_private_data_interface(name, unknown)
    }
    fn GetPrivateData(
        &self,
        name: *const GUID,
        size: *mut u32,
        data: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.base.get_private_data(name, size, data)
    }
    /// A factory of the system's DXGI: what `MakeWindowAssociation` is
    /// called on.
    fn GetParent(
        &self,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: plain object creation.
        let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }?;
        hand_out(&factory, riid, out)
    }
}

impl IDXGIDeviceSubObject_Impl for SwapChain_Impl {
    /// The queue's device, as a D3D12 swap chain answers.
    fn GetDevice(
        &self,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let device: ID3D12Device14 = self.queue.device.to_interface();
        hand_out(&device, riid, out)
    }
}

impl IDXGISwapChain_Impl for SwapChain_Impl {
    fn Present(&self, syncinterval: u32, flags: DXGI_PRESENT) -> HRESULT {
        let began = std::time::Instant::now();
        let r = self.present(syncinterval, flags);
        let core = &self.queue.device.core;
        crate::d3d12::core::QueueCounts::add(&core.queue_counts.present_us, began);
        r
    }
    fn GetBuffer(
        &self,
        buffer: u32,
        riid: *const GUID,
        ppsurface: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.get_buffer(buffer, riid, ppsurface)
    }
    fn SetFullscreenState(
        &self,
        fullscreen: BOOL,
        _ptarget: windows_core::Ref<IDXGIOutput>,
    ) -> windows_core::Result<()> {
        if fullscreen.as_bool() {
            return Err(DXGI_ERROR_NOT_CURRENTLY_AVAILABLE.into());
        }
        Ok(())
    }
    fn GetFullscreenState(
        &self,
        pfullscreen: *mut BOOL,
        pptarget: windows_core::OutRef<IDXGIOutput>,
    ) -> windows_core::Result<()> {
        // SAFETY: null or a place for the answer.
        if let Some(f) = unsafe { pfullscreen.as_mut() } {
            *f = BOOL(0);
        }
        let _ = pptarget.write(None);
        Ok(())
    }
    fn GetDesc(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_DESC> {
        Ok(self.desc())
    }
    fn ResizeBuffers(
        &self,
        buffercount: u32,
        width: u32,
        height: u32,
        newformat: DXGI_FORMAT,
        swapchainflags: &DXGI_SWAP_CHAIN_FLAG,
    ) -> windows_core::Result<()> {
        self.resize(
            buffercount,
            width,
            height,
            newformat,
            swapchainflags.0 as u32,
        )
    }
    fn ResizeTarget(
        &self,
        _pnewtargetparameters: *const DXGI_MODE_DESC,
    ) -> windows_core::Result<()> {
        stub!("IDXGISwapChain::ResizeTarget")
    }
    fn GetContainingOutput(&self) -> windows_core::Result<IDXGIOutput> {
        self.containing_output()
    }
    fn GetFrameStatistics(&self, _pstats: *mut DXGI_FRAME_STATISTICS) -> windows_core::Result<()> {
        stub!("IDXGISwapChain::GetFrameStatistics")
    }
    fn GetLastPresentCount(&self) -> windows_core::Result<u32> {
        Ok(self.lock().presents)
    }
}

impl IDXGISwapChain1_Impl for SwapChain_Impl {
    fn GetDesc1(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_DESC1> {
        Ok(self.lock().desc)
    }
    fn GetFullscreenDesc(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_FULLSCREEN_DESC> {
        Ok(DXGI_SWAP_CHAIN_FULLSCREEN_DESC {
            Windowed: BOOL(1),
            ..Default::default()
        })
    }
    fn GetHwnd(&self) -> windows_core::Result<HWND> {
        Ok(HWND(self.hwnd as *mut _))
    }
    fn GetCoreWindow(
        &self,
        _refiid: *const GUID,
        ppunk: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // A swap chain of a window, not of a core window.
        crate::d3d12::object::clear(ppunk);
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
    fn Present1(
        &self,
        syncinterval: u32,
        presentflags: DXGI_PRESENT,
        _ppresentparameters: *const DXGI_PRESENT_PARAMETERS,
    ) -> HRESULT {
        // Dirty rectangles and scrolling are hints: the whole buffer is
        // copied.
        self.Present(syncinterval, presentflags)
    }
    fn IsTemporaryMonoSupported(&self) -> BOOL {
        BOOL(0)
    }
    fn GetRestrictToOutput(&self) -> windows_core::Result<IDXGIOutput> {
        // Restricted to no output: the table's slot
        // (`abi::swapchain1_out`) gives this as DXGI does, `S_OK` and none.
        Err(DXGI_ERROR_NOT_FOUND.into())
    }
    fn SetBackgroundColor(&self, _pcolor: *const DXGI_RGBA) -> windows_core::Result<()> {
        stub!("IDXGISwapChain1::SetBackgroundColor")
    }
    fn GetBackgroundColor(&self) -> windows_core::Result<DXGI_RGBA> {
        stub!("IDXGISwapChain1::GetBackgroundColor")
    }
    fn SetRotation(&self, _rotation: DXGI_MODE_ROTATION) -> windows_core::Result<()> {
        stub!("IDXGISwapChain1::SetRotation")
    }
    fn GetRotation(&self) -> windows_core::Result<DXGI_MODE_ROTATION> {
        Ok(DXGI_MODE_ROTATION_IDENTITY)
    }
}

impl IDXGISwapChain2_Impl for SwapChain_Impl {
    fn SetSourceSize(&self, _width: u32, _height: u32) -> windows_core::Result<()> {
        stub!("IDXGISwapChain2::SetSourceSize")
    }
    fn GetSourceSize(&self, pwidth: *mut u32, pheight: *mut u32) -> windows_core::Result<()> {
        let d = self.lock().desc;
        // SAFETY: each null or a place for the answer.
        unsafe {
            if let Some(w) = pwidth.as_mut() {
                *w = d.Width;
            }
            if let Some(h) = pheight.as_mut() {
                *h = d.Height;
            }
        }
        Ok(())
    }
    /// Without `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` DXGI
    /// answers these with `DXGI_ERROR_INVALID_CALL` (measured), and the
    /// flag is not taken here.
    fn SetMaximumFrameLatency(&self, _maxlatency: u32) -> windows_core::Result<()> {
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
    fn GetMaximumFrameLatency(&self) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
    fn GetFrameLatencyWaitableObject(&self) -> windows::Win32::Foundation::HANDLE {
        let () = stub!("IDXGISwapChain2::GetFrameLatencyWaitableObject");
        windows::Win32::Foundation::HANDLE::default()
    }
    fn SetMatrixTransform(&self, _pmatrix: *const DXGI_MATRIX_3X2_F) -> windows_core::Result<()> {
        stub!("IDXGISwapChain2::SetMatrixTransform")
    }
    fn GetMatrixTransform(&self, _pmatrix: *mut DXGI_MATRIX_3X2_F) -> windows_core::Result<()> {
        stub!("IDXGISwapChain2::GetMatrixTransform")
    }
}

impl IDXGISwapChain3_Impl for SwapChain_Impl {
    fn GetCurrentBackBufferIndex(&self) -> u32 {
        self.lock().index
    }
    fn CheckColorSpaceSupport(
        &self,
        colorspace: DXGI_COLOR_SPACE_TYPE,
    ) -> windows_core::Result<u32> {
        Ok(self.check_color_space(colorspace))
    }
    fn SetColorSpace1(&self, colorspace: DXGI_COLOR_SPACE_TYPE) -> windows_core::Result<()> {
        self.set_color_space(colorspace)
    }
    fn ResizeBuffers1(
        &self,
        buffercount: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        swapchainflags: &DXGI_SWAP_CHAIN_FLAG,
        _pcreationnodemask: *const u32,
        _pppresentqueue: *const Option<IUnknown>,
    ) -> windows_core::Result<()> {
        // One node, one queue: the masks and queues name the only ones.
        self.resize(buffercount, width, height, format, swapchainflags.0 as u32)
    }
}

impl IDXGISwapChain4_Impl for SwapChain_Impl {
    fn SetHDRMetaData(
        &self,
        _type: DXGI_HDR_METADATA_TYPE,
        _size: u32,
        _pmetadata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("IDXGISwapChain4::SetHDRMetaData")
    }
}

impl Drop for SwapChain {
    fn drop(&mut self) {
        // The output waits for the queue and destroys its swapchain and
        // surface; the buffers follow the deferred-destruction rule.
        let private = self.base.take();
        self.queue.device.core.retire(move |_| drop(private));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_spaces_are_supported_by_format_as_dxgi_supports_them() {
        let g22 = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        let g10 = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        let pq = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        for f in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ] {
            assert!(dxgi_supports(f, g22) && dxgi_supports(f, pq) && !dxgi_supports(f, g10));
        }
        let half = DXGI_FORMAT_R16G16B16A16_FLOAT;
        assert!(dxgi_supports(half, g10) && !dxgi_supports(half, g22) && !dxgi_supports(half, pq));
        assert!(!dxgi_supports(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_COLOR_SPACE_YCBCR_FULL_G22_NONE_P709_X601
        ));
    }

    #[test]
    fn a_buffer_is_shown_in_its_own_format_first_and_never_an_srgb_encoded_one() {
        use vk::Format as F;
        let raw = |v: &[F]| v.iter().map(|f| f.as_raw()).collect::<Vec<_>>();
        let c = candidates(F::R8G8B8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR);
        assert!(c[0] == F::R8G8B8A8_UNORM);
        assert!(c.contains(&F::B8G8R8A8_UNORM));
        assert!(
            !c.iter()
                .any(|f| matches!(*f, F::B8G8R8A8_SRGB | F::R8G8B8A8_SRGB))
        );
        // scRGB's values are linear and past 1: floats alone.
        assert_eq!(
            raw(&candidates(
                F::R16G16B16A16_SFLOAT,
                vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
            )),
            raw(&[F::R16G16B16A16_SFLOAT])
        );
        assert_eq!(
            raw(&candidates(
                F::A2B10G10R10_UNORM_PACK32,
                vk::ColorSpaceKHR::HDR10_ST2084_EXT
            )[..2]),
            raw(&[F::A2B10G10R10_UNORM_PACK32, F::A2R10G10B10_UNORM_PACK32])
        );
    }

    #[test]
    fn tearing_falls_back_to_mailbox_then_fifo_and_vsync_is_fifo() {
        use vk::PresentModeKHR as P;
        assert!(Mode::Tearing.choose(&[P::FIFO, P::IMMEDIATE]) == P::IMMEDIATE);
        assert!(Mode::Tearing.choose(&[P::FIFO, P::MAILBOX]) == P::MAILBOX);
        assert!(Mode::Tearing.choose(&[P::FIFO]) == P::FIFO);
        assert!(Mode::Latest.choose(&[P::IMMEDIATE, P::FIFO]) == P::FIFO);
        assert!(Mode::Latest.choose(&[P::MAILBOX, P::FIFO]) == P::MAILBOX);
        assert!(Mode::Vsync.choose(&[P::IMMEDIATE, P::MAILBOX, P::FIFO]) == P::FIFO);
    }
}
