//! AMD's FidelityFX runtime on the host: the loader
//! `amd_fidelityfx_loader_dx12.dll` and the effect libraries beside it
//! (`amd_fidelityfx_upscaler_dx12.dll`, `amd_fidelityfx_framegeneration_dx12.dll`),
//! from the folder `LARP_FSR_PATH` names. FSR upscaling ([`crate::dlss`])
//! and FSR frame generation ([`crate::dlssfg`]) call it through [`api`].
//!
//! The runtime is loaded and called by function pointer, not linked:
//! nothing of AMD's is part of this program. Its API is the public one of
//! the SDK's headers (`ffx_api.h`, `dx12/ffx_api_dx12.h`, `ffx_upscale.h`,
//! `ffx_framegeneration.h`): five calls taking chains of descriptions, each
//! headed by its type and the next in the chain. The loader picks, for each
//! effect, the newest version the device has (FSR 4 on the AMD cards that
//! have it, else FSR 3.1); [`prepare`] says which versions it offers.
//!
//! A second runtime of the same API is DittoSR ([`Library::Ditto`]): one
//! DLL, `amd_fidelityfx_dx12.dll` of its build, from the folder
//! `LARP_DITTOSR_PATH` names, else `dittosr\` beside `larp.exe`. It answers
//! the upscaler itself and, with `frame_gen=1` in the `dittosr.ini` beside
//! it, frame generation with a context of its own (prepare and dispatch
//! alone, as [`crate::fsrfg`] drives it). Without AMD's DLL beside it (as
//! `amd_fidelityfx_dx12.orig.dll`) it is DittoSR alone. Its menu and its
//! keys are left off in that ini (`menu_key=0`: no hook of the swap chain or
//! the queues; `reload_key=0`, `toggle_key=0`: F9 and F10 are the layer's).
//!
//! **On the Vulkan host** (`larp-vk`, [`crate::host::on_vulkan`]) the same
//! API is AMD's Vulkan runtime: `amd_fidelityfx_loader_vk.dll` and the
//! effect libraries beside it (`amd_fidelityfx_upscaler_vk.dll`,
//! `amd_fidelityfx_framegeneration_vk.dll`), looked for in the same folder
//! (`LARP_FSR_PATH`, else `fsr\` beside `larp.exe`). The descriptions are
//! the same structures; what differs is what names the device, the command
//! list and the resources (`vk/ffx_api_vk.h` of the SDK 2.4.0): the
//! backend is [`BackendVk`], a `VkDeviceContext` inline; the version query
//! takes a pointer to that context; a command list is the `VkCommandBuffer`
//! of the layer's list, lent out by `larp_vk::vendor::interop`; a resource
//! is its `VkImage` with a description of what the image was made with
//! ([`vk_resource`]). The message callback is the same function on both.
//! DittoSR has no Vulkan build: it is not offered on that host.
//!
//! Which runtime a device takes is asked of the device itself ([`Backend::of`]:
//! `larp_vk::vendor::vulkan_device` answers for the Vulkan host's devices
//! alone), which agrees with [`crate::host::on_vulkan`] for the host's device.

use std::ffi::c_void;
use std::sync::OnceLock;

use larp_vk::ash::vk;
use larp_vk::vendor::{amd, interop};
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::core::Interface;

/// `ffxReturnCode_t` values (`FfxApiReturnCodes`).
pub const OK: u32 = 0;
pub const ERROR: u32 = 1;
pub const UNKNOWN_DESCTYPE: u32 = 2;
pub const PARAMETER: u32 = 6;

/// Description types (`ffx_api.h`, `ffx_api_dx12.h`, `ffx_upscale.h`,
/// `ffx_framegeneration.h`).
pub const QUERY_GET_VERSIONS: u64 = 4;
/// `FFX_API_DESC_TYPE_OVERRIDE_VERSION` (`ffxOverrideVersion`): chained to a
/// creation, it pins the effect to one version id of [`versions`].
pub const OVERRIDE_VERSION: u64 = 5;
pub const QUERY_GET_PROVIDER_VERSION: u64 = 6;
pub const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
/// `FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK`: `FFX_API_BACKEND_ID_VK`
/// (`0x0100_0000`) and sub-id 3 (`vk/ffx_api_vk.h`). Not the deprecated
/// `0x3` of FSR 3.1.4's Vulkan backend, whose layout is the same.
pub const CREATE_BACKEND_VK: u64 = 0x0100_0003;
pub const CREATE_UPSCALE: u64 = 0x0001_0000;
pub const DISPATCH_UPSCALE: u64 = 0x0001_0001;
pub const QUERY_UPSCALE_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
pub const QUERY_UPSCALE_JITTER_OFFSET: u64 = 0x0001_0005;
pub const QUERY_UPSCALE_GPU_MEMORY: u64 = 0x0001_0008;
pub const CREATE_UPSCALE_VERSION: u64 = 0x0001_000B;
pub const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
pub const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
pub const DISPATCH_FRAMEGENERATION: u64 = 0x0002_0003;
pub const DISPATCH_FRAMEGENERATION_PREPARE: u64 = 0x0002_0004;
pub const DISPATCH_FRAMEGENERATION_PREPARE_CAMERAINFO: u64 = 0x0002_000A;
pub const QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE: u64 = 0x0002_0007;
pub const DISPATCH_FRAMEGENERATION_PREPARE_V2: u64 = 0x0002_000C;
pub const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000E;
/// `ffxOverrideVersion` (`ffx_api.h`): optional chained header passed to
/// `ffxCreateContext` to pin an AMD FidelityFX provider version.
#[repr(C)]
pub struct OverrideVersion {
    pub header: Header,
    pub version_id: u64,
}

const _: () = {
    assert!(std::mem::size_of::<OverrideVersion>() == 24);
};

/// `FfxApiResourceState`: the state a resource named in a description is
/// in, and is left in, around the call that records with it.
pub const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
pub const STATE_COMPUTE_READ: u32 = 1 << 2;
pub const STATE_PIXEL_COMPUTE_READ: u32 = (1 << 3) | (1 << 2);

/// `FfxApiResourceDescription`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResourceDescription {
    pub kind: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub usage: u32,
}

/// `FfxApiResource`: a resource named in a description.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Resource {
    pub resource: *mut c_void,
    pub description: ResourceDescription,
    pub state: u32,
}

impl Resource {
    /// None named.
    pub const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription { kind: 0, format: 0, width: 0, height: 0, depth: 0, mip_count: 0, flags: 0, usage: 0 },
        state: 0,
    };
}

/// `ffxApiGetSurfaceFormatDX12`: a DXGI format as the runtime names it
/// (0, unknown, for the ones it has none for).
pub fn surface_format(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT | DXGI_FORMAT_R8_UINT => 7,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24_UNORM_X8_TYPELESS | DXGI_FORMAT_R32_UINT => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

/// `ffxApiGetResourceDX12`: a texture of the host device in `state`, as a
/// description names it.
pub fn resource(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> Resource {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    use windows::Win32::Graphics::Dxgi::Common::*;
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    /// `FfxApiResourceUsage`.
    const DEPTH_TARGET: u32 = 1 << 2;
    const STENCIL_TARGET: u32 = 1 << 5;
    const UAV: u32 = 1 << 1;
    let mut usage = match desc.Format {
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => DEPTH_TARGET,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DEPTH_TARGET | STENCIL_TARGET,
        _ => 0,
    };
    if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        usage |= UAV;
    }
    // `FfxApiResourceType` (`ffxApiGetResourceDX12`): buffer 0, 1D 1, 2D 2,
    // cube 3 (a 2D texture of six layers), 3D 4.
    let kind = match (desc.Dimension, desc.DepthOrArraySize) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) => 1,
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6) => 3,
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, _) => 2,
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, _) => 4,
        _ => 0,
    };
    Resource {
        resource: texture.as_raw(),
        description: ResourceDescription {
            kind,
            format: surface_format(desc.Format),
            width: desc.Width as u32,
            height: desc.Height,
            depth: u32::from(desc.DepthOrArraySize),
            mip_count: u32::from(desc.MipLevels),
            flags: 0,
            usage,
        },
        state,
    }
}

/// `ffxApiGetSurfaceFormatVK` (`vk/ffx_api_vk.h`): a Vulkan format as the
/// runtime names it, 0 (unknown) for the ones it has none for. Vulkan has
/// no typeless formats: an image of a D3D12 typeless format is made in a
/// typed member of its family (`larp_vk::convert::format::image`), which is
/// what is named.
pub fn vk_surface_format(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R32G32B32A32_UINT => 2,
        F::R32G32B32A32_SFLOAT => 3,
        F::R16G16B16A16_SFLOAT => 4,
        F::R32G32B32_SFLOAT => 5,
        F::R32G32_SFLOAT => 6,
        F::R8_UINT | F::S8_UINT => 7,
        F::R32_UINT | F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => 8,
        F::R8G8B8A8_UNORM => 10,
        F::R8G8B8A8_SNORM => 11,
        F::R8G8B8A8_SRGB => 12,
        F::B8G8R8A8_UNORM => 14,
        F::B8G8R8A8_SRGB => 15,
        F::B10G11R11_UFLOAT_PACK32 => 16,
        F::A2B10G10R10_UNORM_PACK32 => 17,
        F::R16G16_SFLOAT => 18,
        F::R16G16_UINT => 19,
        F::R16G16_SINT => 20,
        F::R16_SFLOAT => 21,
        F::R16_UINT => 22,
        F::R16_UNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => 23,
        F::R16_SNORM => 24,
        F::R8_UNORM => 25,
        F::R8G8_UNORM => 26,
        F::R8G8_UINT => 27,
        F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => 28,
        F::E5B9G9R9_UFLOAT_PACK32 => 29,
        F::R8_SNORM => 39,
        _ => 0,
    }
}

/// `FfxApiResourceUsage` bits a description says.
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTH_TARGET: u32 = 1 << 2;
const USAGE_STENCIL_TARGET: u32 = 1 << 5;

/// A description of an image of the Vulkan host from what it was made
/// with, as `ffxApiGetImageResourceDescriptionVK` (`vk/ffx_api_vk.h`) makes
/// one from a `VkImageCreateInfo`, but for the format: the image's own
/// where the runtime names it, else the first of its views' formats it
/// names (`None`: none). That helper's guess that a mutable image is sRGB
/// is not made: the formats are known. The usage says UAV where the image
/// has storage usage: the runtime makes its views of an image without a
/// `VkImageViewUsageCreateInfo` (but for sRGB), so a view has the image's
/// usage, and for a UAV it makes storage views too (`RegisterResourceVK`,
/// `backend/vk/ffx_vk.cpp`). Depth and stencil usage make it view the
/// depth aspect in the image's depth format
/// (`getVkFormatFromSurfaceFormatAndUsage`).
pub fn vk_description(facts: &interop::ImageFacts) -> Option<ResourceDescription> {
    use vk::Format as F;
    let format = std::iter::once(facts.format)
        .chain(facts.view_formats.iter().copied())
        .map(vk_surface_format)
        .find(|&f| f != 0)?;
    let mut usage = 0;
    if matches!(
        facts.format,
        F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT
    ) {
        usage |= USAGE_DEPTH_TARGET;
    }
    if matches!(facts.format, F::S8_UINT | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT) {
        usage |= USAGE_STENCIL_TARGET;
    }
    if facts.usage.contains(vk::ImageUsageFlags::STORAGE) {
        usage |= USAGE_UAV;
    }
    // `FfxApiResourceType`: 1D 1, 2D 2, cube 3, 3D 4; a 2D image's depth is
    // its layers, a 3D one's its depth.
    let (kind, depth) = match facts.ty {
        vk::ImageType::TYPE_1D => (1, facts.layers),
        vk::ImageType::TYPE_3D => (4, facts.extent.depth),
        _ if facts.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) => (3, facts.layers),
        _ => (2, facts.layers),
    };
    Some(ResourceDescription {
        kind,
        format,
        width: facts.extent.width,
        height: facts.extent.height,
        depth,
        mip_count: facts.mips,
        flags: 0,
        usage,
    })
}

/// A texture of the Vulkan host as a description names it, for a call
/// recorded into `list` where the list now stands: its `VkImage`,
/// described by [`vk_description`], and the state it is in.
///
/// The runtime's Vulkan backend takes the state it is told as the image's
/// layout, records its own barriers from that layout to what it needs and
/// back to it when done (`getVKImageLayoutFromResourceState`,
/// `UnregisterResourcesVK` in `backend/vk/ffx_vk.cpp`). So the state told is
/// the one whose layout the image is in at this point of the list
/// (`interop::ffx_state_now`): `COMMON` for the `GENERAL` layout the host
/// keeps colour textures that shaders read in, never a read state whose
/// layout it is not in. Where its layout has no such state (a depth image in
/// a read-only depth layout) or its subresources are in different layouts,
/// it is first moved into the layout of `need`, the state the runtime uses
/// it in, and the list told ([`Moved`] moves it back afterwards). `now` is
/// the D3D12 state the title has it in at this point: the layout of a
/// subresource the list has not touched.
pub fn vk_resource(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    now: D3D12_RESOURCE_STATES,
    need: u32,
) -> Result<(Resource, bool), String> {
    let facts = interop::image(texture).map_err(|e| format!("{e:#}"))?;
    let description = vk_description(&facts)
        .ok_or_else(|| format!("FidelityFX names no format of the image's (Vulkan format {})", facts.format.as_raw()))?;
    let (state, moved) = match interop::ffx_state_now(list, texture, now) {
        Ok(state) => (state, false),
        Err(_) => {
            interop::ready_for_ffx(list, texture, now, need).map_err(|e| format!("{e:#}"))?;
            (need, true)
        }
    };
    let resource = Resource { resource: vk::Handle::as_raw(facts.image) as *mut c_void, description, state };
    Ok((resource, moved))
}

/// The textures [`vk_resource`] moved for a call of the runtime on the
/// Vulkan host: moved back to the D3D12 state the title has them in once
/// the runtime's commands are recorded, the list told.
#[derive(Default)]
pub struct Moved<'a> {
    textures: Vec<(&'a ID3D12Resource, D3D12_RESOURCE_STATES)>,
}

impl<'a> Moved<'a> {
    /// [`vk_resource`], remembering a texture it moved.
    pub fn resource(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        texture: &'a ID3D12Resource,
        now: D3D12_RESOURCE_STATES,
        need: u32,
    ) -> Result<Resource, String> {
        let (resource, moved) = vk_resource(list, texture, now, need)?;
        if moved {
            self.textures.push((texture, now));
        }
        Ok(resource)
    }

    /// Moves them back, recorded into `list` after the runtime's commands.
    pub fn back(self, list: &ID3D12GraphicsCommandList) {
        for (texture, now) in self.textures {
            if let Err(e) = interop::back_to_state(list, texture, now) {
                tracing::warn!("FidelityFX (Vulkan): a texture was not moved back to its state's layout: {e:#}");
            }
        }
    }
}

/// Records calls of the runtime into the `VkCommandBuffer` of the open
/// `list` (`interop::begin_commands`, `end_commands`): `f` is given the
/// command buffer as the descriptions name a command list. The list's
/// earlier work is ordered before the runtime's commands and theirs before
/// its later work, and its bindings are set again before its next draw or
/// dispatch.
pub fn on_vk_list<T>(list: &ID3D12GraphicsCommandList, f: impl FnOnce(*mut c_void) -> T) -> Result<T, String> {
    let command = interop::begin_commands(list).map_err(|e| format!("{e:#}"))?;
    let out = f(vk::Handle::as_raw(command) as *mut c_void);
    interop::end_commands(list).map_err(|e| format!("{e:#}"))?;
    Ok(out)
}

/// Runs one of the runtime's calls. In this crate's tests, the errors the
/// Vulkan validation layer reports during it are counted apart
/// ([`testing::sdk_errors`]): they are of the SDK's own commands and
/// objects, to be reported, not the layer's.
pub(crate) fn sdk<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(test)]
    let before = larp_vk::instance::validation_errors();
    let out = f();
    #[cfg(test)]
    testing::SDK_ERRORS.fetch_add(
        larp_vk::instance::validation_errors() - before,
        std::sync::atomic::Ordering::Relaxed,
    );
    out
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
pub(crate) mod testing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) static SDK_ERRORS: AtomicU64 = AtomicU64::new(0);

    /// The Vulkan validation errors raised inside the runtime's calls so far.
    pub(crate) fn sdk_errors() -> u64 {
        SDK_ERRORS.load(Relaxed)
    }
}

/// `ffxApiHeader`: every description starts with one.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub kind: u64,
    pub next: *mut Header,
}

impl Header {
    pub const fn new(kind: u64) -> Self {
        Self { kind, next: std::ptr::null_mut() }
    }
}

/// `ffxCreateBackendDX12Desc`: chained to an effect's creation, the device
/// it runs on.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BackendDx12 {
    pub header: Header,
    pub device: *mut c_void,
}

/// `ffxCreateBackendVKDesc` (`vk/ffx_api_vk.h`): chained to an effect's
/// creation, the Vulkan device it runs on, its `VkDeviceContext` inline.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BackendVk {
    pub header: Header,
    pub device: amd::FfxDeviceContext,
}

const _: () = assert!(std::mem::size_of::<BackendVk>() == 40);

/// The backend an effect is made on: the device, as the runtime of its
/// host takes it.
#[derive(Clone, Copy)]
pub enum Backend {
    Dx12(BackendDx12),
    Vk(BackendVk),
}

impl Backend {
    /// `device`'s backend: the Vulkan one where it is a device of the
    /// Vulkan host, else D3D12's. The handles are the device's: the caller
    /// keeps it alive as long as any context made on them.
    pub fn of(device: &ID3D12Device) -> Backend {
        match larp_vk::vendor::vulkan_device(device) {
            Some(vulkan) => Backend::Vk(BackendVk {
                header: Header::new(CREATE_BACKEND_VK),
                device: amd::ffx_device_context(&vulkan),
            }),
            None => Backend::Dx12(BackendDx12 { header: Header::new(CREATE_BACKEND_DX12), device: device.as_raw() }),
        }
    }

    /// The description's header, to chain it.
    pub fn header(&mut self) -> &mut Header {
        match self {
            Backend::Dx12(b) => &mut b.header,
            Backend::Vk(b) => &mut b.header,
        }
    }

    pub fn is_vulkan(&self) -> bool {
        matches!(self, Backend::Vk(_))
    }
}

/// `ffxQueryDescGetVersions`.
#[repr(C)]
struct GetVersions {
    header: Header,
    create_desc_type: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const u8,
}

/// `ffxQueryGetProviderVersion`.
#[repr(C)]
pub struct ProviderVersion {
    pub header: Header,
    pub id: u64,
    pub name: *const u8,
}

pub type Context = *mut c_void;
type Create = unsafe extern "C" fn(*mut Context, *mut Header, *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
type Configure = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
type Query = unsafe extern "C" fn(*mut Context, *mut Header) -> u32;
type Dispatch = unsafe extern "C" fn(*mut Context, *const Header) -> u32;

/// The runtime's five calls. A context is not thread-safe
/// (`frame-interpolation-api.md`, "Thread safety"): each is used under a
/// lock of its own.
pub struct Api {
    pub create: Create,
    pub destroy: Destroy,
    pub configure: Configure,
    pub query: Query,
    pub dispatch: Dispatch,
}

/// The FidelityFX runtimes the layer can load: AMD's, and DittoSR's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Library {
    Amd,
    Ditto,
}

impl Library {
    fn index(self) -> usize {
        self as usize
    }

    /// The upscaler's name in lines and the menu.
    pub fn name(self) -> &'static str {
        match self {
            Library::Amd => "FSR",
            Library::Ditto => "DittoSR",
        }
    }
}

static API: [OnceLock<Api>; 2] = [const { OnceLock::new() }; 2];

/// The runtime, once [`prepare`] loaded it.
pub fn api(library: Library) -> Option<&'static Api> {
    API[library.index()].get()
}

/// The [`Backend`] of the host device; `None` before the device is made.
pub fn backend() -> Option<Backend> {
    let host = crate::host::host()?;
    Some(Backend::of(&host.device))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the FidelityFX loader has no {}", name.to_string_lossy())),
    }
}

/// The versions the runtime offers on the host device for an effect,
/// newest first as the runtime lists them: (id, name).
pub fn versions(library: Library, create_desc_type: u64) -> Vec<(u64, String)> {
    let (Some(api), Some(host)) = (api(library), crate::host::host()) else { return Vec::new() };
    versions_on(api, &host.device, create_desc_type)
}

/// [`versions`] of runtime `api` on `device`. The query names the device
/// as its backend does: the `ID3D12Device`, or on the Vulkan host a pointer
/// to its `VkDeviceContext` (`ffxQueryDescGetVersions::device`, `ffx_api.h`).
pub fn versions_on(api: &Api, device: &ID3D12Device, create_desc_type: u64) -> Vec<(u64, String)> {
    let mut vulkan = match Backend::of(device) {
        Backend::Vk(b) => Some(b.device),
        Backend::Dx12(_) => None,
    };
    let named = match &mut vulkan {
        Some(context) => (context as *mut amd::FfxDeviceContext).cast::<c_void>(),
        None => device.as_raw(),
    };
    let mut count = 0u64;
    let mut q = GetVersions {
        header: Header::new(QUERY_GET_VERSIONS),
        create_desc_type,
        device: named,
        count: &mut count,
        ids: std::ptr::null_mut(),
        names: std::ptr::null_mut(),
    };
    // SAFETY: the runtime's query with no context; it writes the count.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut q.header) } != OK || count == 0 {
        return Vec::new();
    }
    let mut ids = vec![0u64; count as usize];
    let mut names = vec![std::ptr::null::<u8>(); count as usize];
    q.ids = ids.as_mut_ptr();
    q.names = names.as_mut_ptr();
    // SAFETY: arrays of `count` entries, as the first call said.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut q.header) } != OK {
        return Vec::new();
    }
    ids.iter()
        .zip(&names)
        .take(count as usize)
        .map(|(&id, &name)| {
            let text = if name.is_null() {
                String::from("?")
            } else {
                // SAFETY: a terminated string the runtime keeps.
                unsafe { std::ffi::CStr::from_ptr(name.cast()) }.to_string_lossy().into_owned()
            };
            (id, text)
        })
        .collect()
}

/// The version a made context runs, as the runtime names it.
pub fn provider(library: Library, context: &mut Context) -> Option<String> {
    provider_of(api(library)?, context)
}

/// [`provider`] of runtime `api`.
pub fn provider_of(api: &Api, context: &mut Context) -> Option<String> {
    let mut q = ProviderVersion { header: Header::new(QUERY_GET_PROVIDER_VERSION), id: 0, name: std::ptr::null() };
    // SAFETY: a context the runtime made; it writes the name's pointer.
    if unsafe { (api.query)(context, &mut q.header) } != OK || q.name.is_null() {
        return None;
    }
    // SAFETY: a terminated string the runtime keeps.
    Some(unsafe { std::ffi::CStr::from_ptr(q.name.cast()) }.to_string_lossy().into_owned())
}

/// Loads a runtime once the host device is made: AMD's from
/// `LARP_FSR_PATH`, DittoSR's from `LARP_DITTOSR_PATH` (else `dittosr\`
/// beside `larp.exe`). Ok: the line to print, with the versions offered on
/// this device; Err: why it is not there. Calling again returns the first
/// answer.
pub fn prepare(library: Library) -> Result<String, String> {
    static ANSWER: [OnceLock<Result<String, String>>; 2] = [const { OnceLock::new() }; 2];
    ANSWER[library.index()].get_or_init(|| load(library)).clone()
}

/// Resolves `<exe_dir>\<dir_name>` as a fallback folder beside `larp.exe`.
fn beside_exe(dir_name: &str) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
    let beside = exe.parent().map(|d| d.join(dir_name)).ok_or("the executable has no folder")?;
    Ok(beside.display().to_string())
}

/// AMD's loader on each host: the D3D12 one, and the Vulkan one.
pub const LOADER_DX12: &str = "amd_fidelityfx_loader_dx12.dll";
pub const LOADER_VK: &str = "amd_fidelityfx_loader_vk.dll";

/// AMD's Vulkan loader in `folder` (named by `LARP_FSR_PATH` where
/// `named`, else the `fsr\` folder beside the executable), or why it is not
/// there: a folder with the D3D12 runtime alone is said to be that.
fn vk_loader_in(folder: &str, named: bool) -> Result<String, String> {
    let folder = folder.trim_end_matches(['\\', '/']);
    let dll = format!(r"{folder}\{LOADER_VK}");
    if std::path::Path::new(&dll).is_file() {
        return Ok(dll);
    }
    if std::path::Path::new(&format!(r"{folder}\{LOADER_DX12}")).is_file() {
        return Err(format!(
            "{folder} has {LOADER_DX12} but no {LOADER_VK}: the Vulkan host needs the SDK's Vulkan runtime \
             ({LOADER_VK}, amd_fidelityfx_upscaler_vk.dll, amd_fidelityfx_framegeneration_vk.dll)"
        ));
    }
    if named {
        Err(format!("no {dll}"))
    } else {
        Err(format!("LARP_FSR_PATH unset (and no {LOADER_VK} in an fsr\\ folder beside the executable)"))
    }
}

/// Whether this run's FidelityFX folder serves the Vulkan host as well as it
/// serves D3D12, asked before the host is chosen ([`crate::host`]'s default
/// by the card): `Err` only for a folder with the D3D12 runtime and no Vulkan
/// one, where taking the Vulkan host would take FSR away. A folder with
/// both, or no folder, is the same on either host.
pub(crate) fn serves_vulkan() -> Result<(), String> {
    let folder = match std::env::var("LARP_FSR_PATH").ok().filter(|p| !p.trim().is_empty()) {
        Some(folder) => folder,
        None => match beside_exe("fsr") {
            Ok(folder) => folder,
            Err(_) => return Ok(()),
        },
    };
    vk_runtime_beside_dx12(&folder)
}

/// [`serves_vulkan`] of `folder`.
fn vk_runtime_beside_dx12(folder: &str) -> Result<(), String> {
    let folder = folder.trim_end_matches(['\\', '/']);
    let has = |dll: &str| std::path::Path::new(&format!(r"{folder}\{dll}")).is_file();
    if has(LOADER_DX12) && !has(LOADER_VK) {
        return Err(format!("{folder} has {LOADER_DX12} but no {LOADER_VK}"));
    }
    Ok(())
}

/// The DLL to load for `library` on the Vulkan host, or why there is none:
/// AMD's Vulkan loader from the folder the D3D12 one is looked for in;
/// DittoSR, which has no Vulkan build, not at all. A folder that has the
/// D3D12 loader alone is said to be that, by name.
fn library_path_vk(library: Library) -> Result<String, String> {
    let named = |var: &str| std::env::var(var).ok().filter(|p| !p.trim().is_empty());
    match library {
        Library::Amd => {
            let set = named("LARP_FSR_PATH");
            let folder = match &set {
                Some(folder) => folder.clone(),
                None => beside_exe("fsr")?,
            };
            vk_loader_in(&folder, set.is_some())
        }
        Library::Ditto => Err("DittoSR has no Vulkan build: not offered on the Vulkan host".to_owned()),
    }
}

/// The DLL to load for `library`, or why there is none to look for.
fn library_path(library: Library) -> Result<String, String> {
    library_path_in(library, |var| larp_core::config::env_path(var).and_then(|p| p.to_str().map(str::to_owned)))
}

/// [`library_path`] with the folder variables read by `named` (none for
/// unset), without the spaces and quotes cmd keeps.
fn library_path_in(library: Library, named: impl Fn(&str) -> Option<String>) -> Result<String, String> {
    match library {
        Library::Amd => {
            let folder = match named("LARP_FSR_PATH") {
                Some(folder) => folder,
                None => beside_exe("fsr")?,
            };
            let dll = format!(r"{}\amd_fidelityfx_loader_dx12.dll", folder.trim_end_matches(['\\', '/']));
            if named("LARP_FSR_PATH").is_none() && !std::path::Path::new(&dll).is_file() {
                return Err("LARP_FSR_PATH unset (and no fsr\\ folder beside the executable)".to_owned());
            }
            Ok(dll)
        }
        Library::Ditto => {
            let folder = match named("LARP_DITTOSR_PATH") {
                Some(folder) => folder,
                None => beside_exe("dittosr")?,
            };
            Ok(format!(r"{}\amd_fidelityfx_dx12.dll", folder.trim_end_matches(['\\', '/'])))
        }
    }
}

/// The effect libraries AMD's loader asks for by name alone.
const EFFECTS: [&str; 2] = [
    "amd_fidelityfx_upscaler_dx12.dll",
    "amd_fidelityfx_framegeneration_dx12.dll",
];

/// The effect libraries ([`EFFECTS`]) that sit in the folder of the loader at
/// `loader`.
fn effects_beside(loader: &str) -> Vec<std::path::PathBuf> {
    let Some(folder) = std::path::Path::new(loader).parent() else {
        return Vec::new();
    };
    EFFECTS
        .iter()
        .map(|name| folder.join(name))
        .filter(|path| path.is_file())
        .collect()
}

/// Loads the effect libraries that sit beside the loader at `loader`, so the
/// loader finds them already loaded. It asks for them by name alone, and a
/// bare name is looked for beside `larp.exe`, not beside the loader: from any
/// other folder the runtime offered no upscaler and no frame generation.
fn load_effects_beside(loader: &str) {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    for path in effects_beside(loader) {
        let w = wide(&path.display().to_string());
        // SAFETY: a terminated path; the module stays loaded for the run.
        let module = unsafe {
            LoadLibraryExW(
                w.as_ptr(),
                std::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        };
        if module.is_null() {
            tracing::warn!("FidelityFX: {} could not be loaded", path.display());
        }
    }
}

fn load(library: Library) -> Result<String, String> {
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let vulkan = Backend::of(&host.device).is_vulkan();
    let path = if vulkan { library_path_vk(library)? } else { library_path(library)? };
    if !std::path::Path::new(&path).is_file() {
        return Err(format!("no {path}"));
    }
    if !vulkan && library == Library::Amd {
        load_effects_beside(&path);
    }
    let api = open(&path)?;
    let _ = API[library.index()].set(api);
    let names = |kind| {
        let v: Vec<String> = versions(library, kind).into_iter().map(|(_, name)| name).collect();
        if v.is_empty() { "none".to_owned() } else { v.join(", ") }
    };
    let upscaler = names(CREATE_UPSCALE);
    match library {
        Library::Amd => {
            let framegeneration = names(CREATE_FRAMEGENERATION);
            let host = if vulkan { " (Vulkan)" } else { "" };
            Ok(format!("FidelityFX loader {path}{host}; upscaler versions {upscaler}; frame generation versions {framegeneration}"))
        }
        // (DittoSR lists no frame generation versions: its own context is
        // made where its ini has `frame_gen=1`.)
        Library::Ditto => Ok(format!("DittoSR {path}; upscaler versions {upscaler}")),
    }
}

/// Loads the FidelityFX runtime at `path` (a loader DLL) and finds its five
/// calls. Loaded for good: the process keeps the module.
pub fn open(path: &str) -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let w = wide(path);
    // SAFETY: a terminated path. The altered search finds the effect
    // libraries the loader loads from its own folder.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{path} could not be loaded"));
    }
    let module = module as usize;
    let (create, destroy, configure, query, dispatch) = (
        export(module, c"ffxCreateContext")?,
        export(module, c"ffxDestroyContext")?,
        export(module, c"ffxConfigure")?,
        export(module, c"ffxQuery")?,
        export(module, c"ffxDispatch")?,
    );
    // SAFETY: the loader's exports, of these signatures (`ffx_api.h`).
    let api = unsafe {
        Api {
            create: std::mem::transmute::<usize, Create>(create),
            destroy: std::mem::transmute::<usize, Destroy>(destroy),
            configure: std::mem::transmute::<usize, Configure>(configure),
            query: std::mem::transmute::<usize, Query>(query),
            dispatch: std::mem::transmute::<usize, Dispatch>(dispatch),
        }
    };
    Ok(api)
}

#[cfg(test)]
mod vulkan_folder_tests {
    use super::{LOADER_DX12, LOADER_VK, vk_runtime_beside_dx12};

    #[test]
    fn a_folder_with_the_d3d12_runtime_alone_does_not_serve_the_vulkan_host() {
        let dir = std::env::temp_dir().join(format!("larp-ffx-serves-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let folder = format!(r"{}\", dir.display());
        // No runtime at all: FSR is off on either host.
        let empty = vk_runtime_beside_dx12(&folder);
        std::fs::write(dir.join(LOADER_DX12), b"x").unwrap();
        let dx12_only = vk_runtime_beside_dx12(&folder);
        std::fs::write(dir.join(LOADER_VK), b"x").unwrap();
        let both = vk_runtime_beside_dx12(&folder);
        std::fs::remove_file(dir.join(LOADER_DX12)).unwrap();
        let vk_only = vk_runtime_beside_dx12(&folder);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(empty, Ok(()));
        let why = dx12_only.unwrap_err();
        assert!(why.contains(LOADER_DX12) && why.contains(LOADER_VK), "{why}");
        assert_eq!(both, Ok(()));
        assert_eq!(vk_only, Ok(()));
    }
}

#[cfg(test)]
mod effects_tests {
    use super::{EFFECTS, effects_beside};

    /// The effect libraries are taken from the loader's folder, and only the
    /// ones that are there.
    #[test]
    fn the_effects_come_from_the_loaders_folder() {
        let folder = std::env::temp_dir().join(format!("larp-ffx-effects-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("the folder");
        std::fs::write(folder.join(EFFECTS[1]), b"").expect("an effect library");
        let loader = folder.join("amd_fidelityfx_loader_dx12.dll");
        let found = effects_beside(&loader.display().to_string());
        std::fs::remove_dir_all(&folder).expect("the folder removed");
        assert_eq!(found, [folder.join(EFFECTS[1])]);
    }
}

#[cfg(test)]
mod path_tests {
    use super::{Library, library_path_in};

    #[test]
    fn a_quoted_folder_variable_names_the_folder_inside_the_quotes() {
        // As `library_path` reads it: cmd keeps the quotes of
        // `set LARP_DITTOSR_PATH="D:\My Games\dittosr"`.
        let quoted = |var: &str| {
            (var == "LARP_DITTOSR_PATH")
                .then(|| larp_core::config::env_path_value(r#" "D:\My Games\dittosr\" "#.as_ref()))
                .flatten()
                .map(|p| p.display().to_string())
        };
        assert_eq!(
            library_path_in(Library::Ditto, quoted).as_deref(),
            Ok(r"D:\My Games\dittosr\amd_fidelityfx_dx12.dll")
        );
    }
}
