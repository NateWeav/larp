//! Textures: a D3D12 texture is a `VkImage`, made from the resource's
//! description as [`plan`] reads it.
//!
//! **The image.** Its format and format list are
//! [`convert::format::image`]'s (typeless families and castable formats
//! make it `MUTABLE_FORMAT` over the members; a typeless format with a
//! depth member and `ALLOW_DEPTH_STENCIL` makes a depth image). Its usage
//! is what the resource's flags allow, and always both transfers (every
//! texture is copied): `ALLOW_RENDER_TARGET` is a colour attachment,
//! `ALLOW_DEPTH_STENCIL` a depth attachment (a depth image is one whatever
//! its flags, so that it resolves through a render pass),
//! `ALLOW_UNORDERED_ACCESS` storage, and it is sampled unless
//! `DENY_SHADER_RESOURCE`, or where the format cannot be sampled. A square
//! 2D texture of six slices or more is `CUBE_COMPATIBLE` (D3D12 views any
//! such as cubes); a 3D target is `2D_ARRAY_COMPATIBLE` (its render target
//! views are slices). Images are shared by every queue family
//! (`CONCURRENT`), as buffers are: D3D12 has no ownership of a resource by
//! a queue.
//!
//! **`D24_UNORM_S8_UINT`** is optional in Vulkan and absent on AMD; where
//! the driver lacks it, `D32_SFLOAT_S8_UINT` stands in ([`Image::stand_in`])
//! and copies of the depth plane through a buffer are converted between
//! D3D12's 24-bit integers and the image's floats
//! ([`crate::d3d12::list`]'s texture copies).
//!
//! **Sizes** are the driver's (`vkGetDeviceImageMemoryRequirements`), and
//! the alignment D3D12's rules give or the driver's, whichever is larger
//! ([`allocation_info`]).
//!
//! **Layouts.** D3D12 has none; how this host keeps each subresource in
//! one is [`crate::d3d12::layout`]'s. What a texture contributes is the
//! layout of each D3D12 state on it ([`Image::of_state`],
//! [`Image::of_layout`]): one per state, fitted to its usage, and one for
//! all of the states a shader reads it in, so a sampled view's descriptor
//! names the layout the image is in whenever a shader may read it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_D24_UNORM_S8_UINT};
use windows_core::HRESULT;

use crate::convert::footprint;
use crate::convert::format::{self, Sample};
use crate::d3d12::core::Core;

/// Device-wide state of textures, views and descriptor heaps.
pub struct Shared {
    pub core: Arc<Core>,
    /// `D24_UNORM_S8_UINT` is a depth attachment the driver samples and
    /// copies: no stand-in.
    pub d24: bool,
    /// Depth and stencil planes are tracked and moved apart
    /// (`separateDepthStencilLayouts`).
    pub separate_planes: bool,
    /// Null views are null descriptors (`nullDescriptor`).
    pub null_descriptor: bool,
    pub limits: Limits,
    /// Samplers made, by what they are; never destroyed before the device.
    pub(crate) samplers: Mutex<HashMap<crate::convert::state::Sampler, vk::Sampler>>,
    /// The descriptor heaps, by the number in their handles.
    pub(crate) heaps: crate::d3d12::descriptor::Registry,
    /// The compute pipeline that converts depth between `D24_UNORM` and
    /// `D32_SFLOAT`, made the first time it is needed.
    pub(crate) d24_convert: std::sync::OnceLock<Option<crate::d3d12::convert24::Converter>>,
}

/// The limits views and samplers are checked against.
#[derive(Clone, Copy, Default)]
pub struct Limits {
    pub min_storage_buffer_alignment: u64,
    pub min_uniform_buffer_alignment: u64,
    /// The alignment of a texel buffer's start where the driver does not
    /// take single texels (`*TexelBufferOffsetSingleTexelAlignment`).
    pub texel_buffer_alignment: u64,
    pub single_texel_alignment: bool,
    /// Where it does: the byte alignments of uniform and storage texel
    /// buffers, of which the lesser of this and a texel applies
    /// ([`crate::d3d12::view::texel_alignment`]).
    pub texel_alignment_bytes: [u64; 2],
    pub max_texel_buffer_elements: u64,
    pub max_storage_buffer_range: u64,
    pub max_uniform_buffer_range: u64,
    pub max_samplers: u32,
    pub max_anisotropy: f32,
    pub max_lod_bias: f32,
    pub depth_resolve_modes: vk::ResolveModeFlags,
    pub stencil_resolve_modes: vk::ResolveModeFlags,
    /// The bytes of a sampler's descriptor (buffer mode).
    pub sampler_descriptor_size: usize,
}

impl Shared {
    pub fn new(core: &Arc<Core>) -> Self {
        let vk = &core.vk;
        let caps = *vk.caps();
        let instance = vk.instance().raw();
        let physical = vk.adapter.physical;
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut dbuf = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v12)
            .push_next(&mut v13);
        if caps.descriptor_buffer {
            p2 = p2.push_next(&mut dbuf);
        }
        // SAFETY: the device's own physical device and a live chain.
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        let l = p2.properties.limits;
        let single = v13.uniform_texel_buffer_offset_single_texel_alignment == vk::TRUE
            && v13.storage_texel_buffer_offset_single_texel_alignment == vk::TRUE;
        let limits = Limits {
            min_storage_buffer_alignment: caps.min_storage_buffer_offset_alignment.max(1),
            min_uniform_buffer_alignment: l.min_uniform_buffer_offset_alignment.max(1),
            texel_buffer_alignment: l
                .min_texel_buffer_offset_alignment
                .max(v13.uniform_texel_buffer_offset_alignment_bytes)
                .max(v13.storage_texel_buffer_offset_alignment_bytes)
                .max(1),
            single_texel_alignment: single,
            texel_alignment_bytes: [
                v13.uniform_texel_buffer_offset_alignment_bytes.max(1),
                v13.storage_texel_buffer_offset_alignment_bytes.max(1),
            ],
            max_texel_buffer_elements: u64::from(l.max_texel_buffer_elements),
            max_storage_buffer_range: u64::from(l.max_storage_buffer_range),
            max_uniform_buffer_range: u64::from(l.max_uniform_buffer_range),
            max_samplers: caps.max_sampler_allocation_count,
            max_anisotropy: l.max_sampler_anisotropy,
            max_lod_bias: l.max_sampler_lod_bias,
            depth_resolve_modes: v12.supported_depth_resolve_modes,
            stencil_resolve_modes: v12.supported_stencil_resolve_modes,
            sampler_descriptor_size: dbuf.sampler_descriptor_size,
        };
        // The stand-in for `D24_UNORM_S8_UINT` is decided where pipelines
        // decide their depth formats, so images and pipelines agree.
        let d24 = crate::d3d12::pso::attachment_format(core, DXGI_FORMAT_D24_UNORM_S8_UINT)
            .is_ok_and(|f| f == vk::Format::D24_UNORM_S8_UINT);
        tracing::debug!(
            d24,
            separate_planes = caps.separate_depth_stencil_layouts,
            null_descriptor = caps.null_descriptor,
            "d3d12 on vulkan: textures"
        );
        Self {
            core: core.clone(),
            d24,
            separate_planes: caps.separate_depth_stencil_layouts,
            null_descriptor: caps.null_descriptor,
            limits,
            samplers: Mutex::default(),
            heaps: Default::default(),
            d24_convert: std::sync::OnceLock::new(),
        }
    }

    /// The format features of `format` for optimal tiling.
    pub fn features(&self, format: vk::Format) -> vk::FormatFeatureFlags2 {
        let mut three = vk::FormatProperties3::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: the device's own physical device.
        unsafe {
            self.core
                .vk
                .instance()
                .raw()
                .get_physical_device_format_properties2(
                    self.core.vk.adapter.physical,
                    format,
                    &mut props,
                )
        };
        three.optimal_tiling_features
    }

    /// The Vulkan format a D3D12 format's image or view is in on this
    /// device: [`format::info`]'s, with `D32_SFLOAT_S8_UINT` for
    /// `D24_UNORM_S8_UINT` where the driver lacks it.
    pub fn vk_format(&self, f: vk::Format) -> vk::Format {
        if f == vk::Format::D24_UNORM_S8_UINT && !self.d24 {
            vk::Format::D32_SFLOAT_S8_UINT
        } else {
            f
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let samplers: Vec<vk::Sampler> = self
            .samplers
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, s)| s)
            .collect();
        let converter = self.d24_convert.take().flatten();
        self.core.retire(move |device| {
            for s in samplers {
                // SAFETY: nothing submitted uses it any more.
                unsafe { device.destroy_sampler(s, None) };
            }
            if let Some(c) = converter {
                c.destroy(device);
            }
        });
    }
}

/// How a D3D12 texture is made on Vulkan: [`plan`]'s answer.
#[derive(Clone)]
pub struct Plan {
    /// The description as D3D12 gives it back: the mip levels and the
    /// alignment filled in.
    pub desc: D3D12_RESOURCE_DESC1,
    /// `convert`'s image, before a stand-in format.
    pub logical: format::Image,
    pub format: vk::Format,
    pub stand_in: bool,
    pub ty: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    pub simultaneous: bool,
    /// D3D12's alignment for the description (4 KiB, 64 KiB, 4 MiB).
    pub alignment: u64,
}

/// Whether `desc` is a texture's.
pub fn is_texture(desc: &D3D12_RESOURCE_DESC1) -> bool {
    matches!(
        desc.Dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    )
}

/// A `DESC1` as the `DESC` `convert::footprint` reads.
pub fn desc0(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
    }
}

fn has(flags: D3D12_RESOURCE_FLAGS, bit: D3D12_RESOURCE_FLAGS) -> bool {
    flags.0 & bit.0 != 0
}

/// The sample count flag of `n` samples, `None` for a count Vulkan has not.
fn sample_count(n: u32) -> Option<vk::SampleCountFlags> {
    use vk::SampleCountFlags as S;
    Some(match n {
        1 => S::TYPE_1,
        2 => S::TYPE_2,
        4 => S::TYPE_4,
        8 => S::TYPE_8,
        16 => S::TYPE_16,
        32 => S::TYPE_32,
        64 => S::TYPE_64,
        _ => return None,
    })
}

/// Reads a texture's description (and castable formats) into the image it
/// is made as, checking it as D3D12 and the driver would. `E_INVALIDARG`
/// for what either refuses, said at debug level with the reason.
pub fn plan(
    shared: &Shared,
    desc: &D3D12_RESOURCE_DESC1,
    castable: &[DXGI_FORMAT],
) -> Result<Plan, HRESULT> {
    plan_inner(shared, desc, castable).map_err(|why| {
        tracing::debug!(
            why,
            format = desc.Format.0,
            dimension = desc.Dimension.0,
            width = desc.Width,
            height = desc.Height,
            depth = desc.DepthOrArraySize,
            mips = desc.MipLevels,
            samples = desc.SampleDesc.Count,
            flags = desc.Flags.0,
            "d3d12 on vulkan: a texture refused"
        );
        E_INVALIDARG
    })
}

fn plan_inner(
    shared: &Shared,
    desc: &D3D12_RESOURCE_DESC1,
    castable: &[DXGI_FORMAT],
) -> Result<Plan, String> {
    if !is_texture(desc) {
        return Err("not a texture".into());
    }
    let d0 = desc0(desc);
    // D3D12's own checks of the description and its alignment.
    let info = footprint::allocation_info(&d0).map_err(|e| format!("as D3D12 checks it: {e:#}"))?;
    let full = footprint::mip_levels(&D3D12_RESOURCE_DESC { MipLevels: 0, ..d0 });
    let mips = footprint::mip_levels(&d0);
    if mips > full {
        return Err(format!("{mips} mip levels of a chain of {full}"));
    }
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN
        && desc.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
    {
        return Err("a row-major or standard-swizzle texture: not made here".into());
    }
    let flags = desc.Flags;
    let samples_n = desc.SampleDesc.Count;
    let samples = sample_count(samples_n).ok_or("a sample count Vulkan has not")?;
    if samples_n > 1 && (mips != 1 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
        return Err("a multisampled texture of more than one mip, or not 2D".into());
    }
    let ds = has(flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let logical = format::image(desc.Format, ds, castable).map_err(|e| format!("{e:#}"))?;
    let depth = logical.aspects != vk::ImageAspectFlags::COLOR;
    if depth && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        return Err("a 3D depth texture".into());
    }
    let vk_format = shared.vk_format(logical.format);
    let stand_in = vk_format != logical.format;
    let (ty, extent, layers) = match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (
            vk::ImageType::TYPE_1D,
            vk::Extent3D {
                width: desc.Width as u32,
                height: 1,
                depth: 1,
            },
            u32::from(desc.DepthOrArraySize),
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => (
            vk::ImageType::TYPE_2D,
            vk::Extent3D {
                width: desc.Width as u32,
                height: desc.Height,
                depth: 1,
            },
            u32::from(desc.DepthOrArraySize),
        ),
        _ => (
            vk::ImageType::TYPE_3D,
            vk::Extent3D {
                width: desc.Width as u32,
                height: desc.Height,
                depth: u32::from(desc.DepthOrArraySize),
            },
            1,
        ),
    };
    let simultaneous = has(flags, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
    if simultaneous && (ds || samples_n > 1) {
        return Err("simultaneous access for a depth or multisampled texture".into());
    }
    let mut required = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if has(flags, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        required |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if has(flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        required |= vk::ImageUsageFlags::STORAGE;
    }
    if ds || depth {
        required |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    let sampled = !has(flags, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
    let mut image_flags = logical.flags;
    if ty == vk::ImageType::TYPE_2D
        && extent.width == extent.height
        && layers >= 6
        && samples_n == 1
    {
        image_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if ty == vk::ImageType::TYPE_3D
        && required.intersects(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE)
    {
        image_flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    let tries: &[vk::ImageUsageFlags] = if sampled {
        &[vk::ImageUsageFlags::SAMPLED, vk::ImageUsageFlags::empty()]
    } else {
        &[vk::ImageUsageFlags::empty()]
    };
    let mut chosen = None;
    let mut why = String::new();
    for &extra in tries {
        let usage = required | extra;
        match supported(
            shared,
            vk_format,
            &logical.list,
            ty,
            usage,
            image_flags,
            extent,
            mips,
            layers,
            samples,
        ) {
            Ok(()) => {
                chosen = Some(usage);
                break;
            }
            Err(e) => why = e,
        }
    }
    let usage = chosen.ok_or(why)?;
    let normal = D3D12_RESOURCE_DESC1 {
        MipLevels: mips as u16,
        Alignment: if desc.Alignment == 0 {
            info.alignment
        } else {
            desc.Alignment
        },
        ..*desc
    };
    Ok(Plan {
        desc: normal,
        logical,
        format: vk_format,
        stand_in,
        ty,
        extent,
        mips,
        layers,
        samples,
        usage,
        flags: image_flags,
        simultaneous,
        alignment: info.alignment,
    })
}

/// Whether the driver makes an image of these (and with what it views it
/// as), with the reason where not.
#[allow(clippy::too_many_arguments)]
fn supported(
    shared: &Shared,
    format: vk::Format,
    list: &[vk::Format],
    ty: vk::ImageType,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    extent: vk::Extent3D,
    mips: u32,
    layers: u32,
    samples: vk::SampleCountFlags,
) -> Result<(), String> {
    let mut formats = vk::ImageFormatListCreateInfo::default().view_formats(list);
    let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(ty)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(flags);
    if !list.is_empty() {
        info = info.push_next(&mut formats);
    }
    let mut props = vk::ImageFormatProperties2::default();
    let vk = &shared.core.vk;
    // SAFETY: the device's own physical device; a live chain.
    unsafe {
        vk.instance()
            .raw()
            .get_physical_device_image_format_properties2(vk.adapter.physical, &info, &mut props)
    }
    .map_err(|e| {
        format!(
            "the driver makes no such image ({e:?}, usage {:#x})",
            usage.as_raw()
        )
    })?;
    let p = props.image_format_properties;
    if extent.width > p.max_extent.width
        || extent.height > p.max_extent.height
        || extent.depth > p.max_extent.depth
        || mips > p.max_mip_levels
        || layers > p.max_array_layers
        || !p.sample_counts.contains(samples)
    {
        return Err("past the driver's limits for the format".into());
    }
    Ok(())
}

/// The creation info of `plan`'s image; `families` and `formats` keep what
/// it points to.
pub fn create_info<'a>(
    core: &Core,
    plan: &'a Plan,
    families: &'a mut Vec<u32>,
    formats: &'a mut vk::ImageFormatListCreateInfo<'a>,
) -> vk::ImageCreateInfo<'a> {
    families.clone_from(&core.families);
    *formats = vk::ImageFormatListCreateInfo::default().view_formats(&plan.logical.list);
    let mut info = vk::ImageCreateInfo::default()
        .flags(plan.flags)
        .image_type(plan.ty)
        .format(plan.format)
        .extent(plan.extent)
        .mip_levels(plan.mips)
        .array_layers(plan.layers)
        .samples(plan.samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(plan.usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    info = if families.len() > 1 {
        info.sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families)
    } else {
        info.sharing_mode(vk::SharingMode::EXCLUSIVE)
    };
    if !plan.logical.list.is_empty() {
        info = info.push_next(formats);
    }
    info
}

/// What the driver wants of `plan`'s memory.
pub fn requirements(core: &Core, plan: &Plan) -> vk::MemoryRequirements {
    let mut families = Vec::new();
    let mut formats = vk::ImageFormatListCreateInfo::default();
    let info = create_info(core, plan, &mut families, &mut formats);
    let ask = vk::DeviceImageMemoryRequirements::default().create_info(&info);
    let mut needs = vk::MemoryRequirements2::default();
    // SAFETY: a live device; `info` describes an image the driver makes
    // (`plan` checked it), and is alive across the call (1.3 core).
    unsafe {
        core.vk
            .raw()
            .get_device_image_memory_requirements(&ask, &mut needs)
    };
    needs.memory_requirements
}

/// `GetResourceAllocationInfo` of a texture: the driver's size, rounded
/// up to the alignment, and the larger of D3D12's alignment and the
/// driver's. A texture D3D12 or the driver refuses, or one asking for
/// 4 KiB that the driver aligns further, answers as D3D12 does a refused
/// description (`SizeInBytes` all ones).
pub fn allocation_info(
    shared: &Shared,
    desc: &D3D12_RESOURCE_DESC1,
    castable: &[DXGI_FORMAT],
) -> D3D12_RESOURCE_ALLOCATION_INFO {
    let refused = D3D12_RESOURCE_ALLOCATION_INFO {
        SizeInBytes: u64::MAX,
        Alignment: footprint::DEFAULT_ALIGNMENT,
    };
    let Ok(plan) = plan(shared, desc, castable) else {
        return refused;
    };
    let needs = requirements(&shared.core, &plan);
    if plan.alignment == footprint::SMALL_ALIGNMENT && needs.alignment > plan.alignment {
        return refused;
    }
    let alignment = plan.alignment.max(needs.alignment);
    D3D12_RESOURCE_ALLOCATION_INFO {
        SizeInBytes: needs.size.next_multiple_of(alignment),
        Alignment: alignment,
    }
}

/// The memory types any texture may be bound to in a heap of `flags` on
/// this device: those of a plain colour texture and, where the heap takes
/// targets, of a target and a depth texture. A heap that takes textures
/// is allocated in one of them (`memory::Heap::new`).
pub fn heap_bits(shared: &Shared, flags: D3D12_HEAP_FLAGS) -> u32 {
    let deny = |bit: D3D12_HEAP_FLAGS| flags.0 & bit.0 != 0;
    let mut bits = !0u32;
    let base = |format: i32, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(format),
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut kinds = Vec::new();
    if !deny(D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES) {
        kinds.push(base(28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
    }
    if !deny(D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES) {
        kinds.push(base(28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET));
        kinds.push(base(40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
    }
    for d in kinds {
        if let Ok(p) = plan(shared, &d, &[]) {
            bits &= requirements(&shared.core, &p).memory_type_bits;
        }
    }
    bits
}

/// A layout: Vulkan's, as the tracking keeps it.
pub type Layout = vk::ImageLayout;

/// A texture's image and what is known of it: the part of the resource
/// lists hold while they track its layouts ([`crate::d3d12::layout`]).
/// The image is destroyed with its resource, not with this.
pub struct Image {
    pub raw: vk::Image,
    pub format: vk::Format,
    pub logical: format::Image,
    /// `D32_SFLOAT_S8_UINT` in place of `D24_UNORM_S8_UINT`.
    pub stand_in: bool,
    pub dxgi: DXGI_FORMAT,
    pub ty: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    pub simultaneous: bool,
    /// D3D12's planes (the subresource index counts them).
    pub planes: u32,
    /// The planes tracked apart: D3D12's where the device moves depth and
    /// stencil apart, one otherwise.
    pub tracked_planes: u32,
    /// Layouts of one aspect of a depth image are allowed
    /// (`separateDepthStencilLayouts`).
    pub separate_layouts: bool,
    /// The layout of each tracked subresource as the submissions so far
    /// leave it ([`crate::d3d12::layout`]).
    pub(crate) global: Mutex<Vec<Layout>>,
    /// Image views made of it, by what they are; destroyed with the
    /// resource.
    pub(crate) views: Mutex<HashMap<crate::d3d12::view::ImageViewKey, vk::ImageView>>,
    /// The resource's name (`SetName`), which its views take, those made
    /// already and those made later ([`Image::rename`]).
    pub(crate) name: Mutex<String>,
}

// The tracked layouts in the D3D12 subresource order: mips fastest, then
// array slices, then planes.
impl Image {
    pub fn new(raw: vk::Image, plan: &Plan, separate_planes: bool) -> Self {
        let planes = format::plane_count(plan.desc.Format).max(1);
        let tracked_planes = if separate_planes { planes } else { 1 };
        let units = (plan.mips * plan.layers * tracked_planes) as usize;
        Self {
            raw,
            format: plan.format,
            logical: plan.logical.clone(),
            stand_in: plan.stand_in,
            dxgi: plan.desc.Format,
            ty: plan.ty,
            extent: plan.extent,
            mips: plan.mips,
            layers: plan.layers,
            samples: plan.samples,
            usage: plan.usage,
            flags: plan.flags,
            simultaneous: plan.simultaneous,
            planes,
            tracked_planes,
            separate_layouts: separate_planes,
            global: Mutex::new(vec![vk::ImageLayout::UNDEFINED; units]),
            views: Mutex::default(),
            name: Mutex::default(),
        }
    }

    /// The resource is named `name`: so are its views, and the views made
    /// after. (Views are many and made lazily; an object's own list of
    /// Vulkan names, [`crate::d3d12::object::Base::show_as`], keeps the
    /// image alone.)
    pub fn rename(&self, device: &crate::Device, name: &str) {
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        *self.name.lock().unwrap_or_else(|e| e.into_inner()) = name.to_owned();
        for &v in views.values() {
            device.set_name(vk::ObjectType::IMAGE_VIEW, vk::Handle::as_raw(v), name);
        }
    }

    /// The image's aspects.
    pub fn aspects(&self) -> vk::ImageAspectFlags {
        self.logical.aspects
    }

    pub fn is_depth(&self) -> bool {
        self.aspects() != vk::ImageAspectFlags::COLOR
    }

    /// D3D12's subresources.
    pub fn subresources(&self) -> u32 {
        self.mips * self.layers * self.planes
    }

    /// The tracked subresources.
    pub fn units(&self) -> u32 {
        self.mips * self.layers * self.tracked_planes
    }

    /// D3D12 subresource `sub` as (mip, layer, plane).
    pub fn split(&self, sub: u32) -> (u32, u32, u32) {
        (
            sub % self.mips,
            sub / self.mips % self.layers,
            sub / (self.mips * self.layers),
        )
    }

    /// The tracked subresource of mip `mip`, layer `layer`, plane `plane`.
    pub fn unit_of(&self, mip: u32, layer: u32, plane: u32) -> u32 {
        let plane = plane.min(self.tracked_planes - 1);
        mip + layer * self.mips + plane * self.mips * self.layers
    }

    /// The tracked subresource of D3D12 subresource `sub`.
    pub fn unit(&self, sub: u32) -> u32 {
        let (m, l, p) = self.split(sub);
        self.unit_of(m, l, p)
    }

    /// The tracked subresource `unit` as (mip, layer, tracked plane).
    pub fn unit_split(&self, unit: u32) -> (u32, u32, u32) {
        (
            unit % self.mips,
            unit / self.mips % self.layers,
            unit / (self.mips * self.layers),
        )
    }

    /// The aspect of D3D12 plane `plane` (a copy's, a view's), as the image
    /// has it ([`format::plane_aspect`]); past the planes, the first's.
    pub fn plane_aspect(&self, plane: u32) -> vk::ImageAspectFlags {
        format::plane_aspect(self.dxgi, self.is_depth(), plane)
            .or_else(|| format::plane_aspect(self.dxgi, self.is_depth(), 0))
            .unwrap_or(vk::ImageAspectFlags::COLOR)
    }

    /// The aspects a barrier on tracked plane `plane` moves.
    pub fn tracked_aspect(&self, plane: u32) -> vk::ImageAspectFlags {
        if self.tracked_planes == self.planes {
            self.plane_aspect(plane)
        } else {
            self.aspects()
        }
    }

    /// The layout D3D12's `COMMON` is in on tracked plane `plane`: the
    /// layout a shader reads it in, since D3D12 lets a common texture be
    /// read without a barrier (implicit promotion).
    pub fn home(&self, plane: u32) -> Layout {
        self.read(plane)
    }

    /// The one layout of every state a shader reads the texture in
    /// (`SHADER_RESOURCE`, `GENERIC_READ`, `DEPTH_READ` with a shader
    /// resource, `COMMON`): `GENERAL` for colour, which copies and storage
    /// allow too; the plane's read-only layout for depth and stencil. A
    /// sampled view's descriptor names it.
    pub fn read(&self, plane: u32) -> Layout {
        if self.is_depth() {
            self.fit(plane, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        } else {
            vk::ImageLayout::GENERAL
        }
    }

    /// `layout` as tracked plane `plane` of this image may be in it: named
    /// for the plane's aspect where planes are tracked apart, and `GENERAL`
    /// for a layout the image's usage or aspects do not allow
    /// (VUID-VkImageMemoryBarrier2-oldLayout-01208 to -01212 and others),
    /// or for any layout of a texture of simultaneous access, which every
    /// queue uses at once without barriers.
    pub fn fit(&self, plane: u32, layout: Layout) -> Layout {
        use vk::ImageLayout as L;
        use vk::ImageUsageFlags as U;
        if layout == L::UNDEFINED {
            return layout;
        }
        if self.simultaneous {
            return L::GENERAL;
        }
        let u = self.usage;
        let depth = self.is_depth();
        let aspect = self.tracked_aspect(plane);
        let apart = self.tracked_planes > 1;
        let pick = |d: L, s: L| {
            if aspect == vk::ImageAspectFlags::STENCIL {
                s
            } else {
                d
            }
        };
        match layout {
            L::COLOR_ATTACHMENT_OPTIMAL if !depth && u.contains(U::COLOR_ATTACHMENT) => layout,
            L::SHADER_READ_ONLY_OPTIMAL if u.intersects(U::SAMPLED) => layout,
            L::TRANSFER_SRC_OPTIMAL | L::TRANSFER_DST_OPTIMAL | L::GENERAL => layout,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            | L::DEPTH_ATTACHMENT_OPTIMAL
            | L::STENCIL_ATTACHMENT_OPTIMAL
                if depth && u.contains(U::DEPTH_STENCIL_ATTACHMENT) =>
            {
                if apart {
                    pick(L::DEPTH_ATTACHMENT_OPTIMAL, L::STENCIL_ATTACHMENT_OPTIMAL)
                } else if aspect == vk::ImageAspectFlags::DEPTH && self.separate_layouts {
                    L::DEPTH_ATTACHMENT_OPTIMAL
                } else {
                    L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                }
            }
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            | L::DEPTH_READ_ONLY_OPTIMAL
            | L::STENCIL_READ_ONLY_OPTIMAL
                if depth =>
            {
                let per_aspect =
                    apart || (aspect == vk::ImageAspectFlags::DEPTH && self.separate_layouts);
                if per_aspect && u.intersects(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED) {
                    pick(L::DEPTH_READ_ONLY_OPTIMAL, L::STENCIL_READ_ONLY_OPTIMAL)
                } else if u.contains(U::DEPTH_STENCIL_ATTACHMENT) {
                    L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    L::GENERAL
                }
            }
            // One aspect written, the other read (planes tracked together).
            L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
            | L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL
                if depth && !apart && u.contains(U::DEPTH_STENCIL_ATTACHMENT) =>
            {
                layout
            }
            L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
                if u.contains(U::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR) =>
            {
                layout
            }
            _ => L::GENERAL,
        }
    }

    /// The layout of legacy state `states` on tracked plane `plane`. A
    /// state a shader reads in is [`Image::read`]'s; copies and resolves
    /// alone their transfer layouts; a target, a depth write or read, its
    /// attachment layout; unordered access `GENERAL`.
    pub fn of_state(&self, plane: u32, states: D3D12_RESOURCE_STATES) -> Layout {
        use vk::ImageLayout as L;
        let s = states.0 as u32;
        if s == 0 {
            return self.home(plane);
        }
        let reads_in_shaders = 0x1 | 0x2 | 0x40 | 0x80 | 0x200;
        let layout = if s & 0x4 != 0 {
            L::COLOR_ATTACHMENT_OPTIMAL
        } else if s & (0x8 | 0x100 | 0x40_0000) != 0 {
            L::GENERAL
        } else if s & 0x10 != 0 {
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else if s & (0x400 | 0x1000) != 0 {
            L::TRANSFER_DST_OPTIMAL
        } else if s & 0x100_0000 != 0 {
            L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
        } else if s & 0x20 != 0 || s & reads_in_shaders != 0 {
            return self.read(plane);
        } else if s & (0x800 | 0x2000) != 0 {
            L::TRANSFER_SRC_OPTIMAL
        } else {
            L::GENERAL
        };
        self.fit(plane, layout)
    }

    /// The layout of enhanced-barrier layout `l` on tracked plane `plane`,
    /// by the same rules as [`Image::of_state`]. `UNDEFINED` is itself.
    pub fn of_layout(&self, plane: u32, l: D3D12_BARRIER_LAYOUT) -> Layout {
        use vk::ImageLayout as L;
        let layout = match l.0 {
            -1 => return L::UNDEFINED,
            0 | 18 | 24 | 30 => return self.home(plane),
            1 | 5 | 6 | 19 | 21 | 25 | 27 => return self.read(plane),
            2 => L::COLOR_ATTACHMENT_OPTIMAL,
            4 => L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            7 | 9 | 22 | 28 => L::TRANSFER_SRC_OPTIMAL,
            8 | 10 | 23 | 29 => L::TRANSFER_DST_OPTIMAL,
            11 => L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
            _ => L::GENERAL,
        };
        self.fit(plane, layout)
    }

    /// Whether a sampled view of this image reads a plane as integers
    /// (stencil, or an integer colour format): no linear filter.
    pub fn sample_of(&self, f: DXGI_FORMAT) -> Sample {
        format::info(f).sample
    }

    /// Whether `self` is a `D24_UNORM_S8_UINT` resource.
    pub fn is_d24(&self) -> bool {
        format::family(self.dxgi) == Some(DXGI_FORMAT(44))
            || self.dxgi == DXGI_FORMAT_D24_UNORM_S8_UINT
    }

    /// Mip `mip`'s extent.
    pub fn mip_extent(&self, mip: u32) -> vk::Extent3D {
        vk::Extent3D {
            width: (self.extent.width >> mip).max(1),
            height: (self.extent.height >> mip).max(1),
            depth: (self.extent.depth >> mip).max(1),
        }
    }
}
