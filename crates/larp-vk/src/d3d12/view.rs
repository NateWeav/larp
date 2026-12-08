//! Views and samplers: D3D12's view descriptions read into what a slot of
//! a descriptor heap holds ([`Desc`]), and the Vulkan objects behind them.
//!
//! * **Image views** are made once per texture and per what they are
//!   ([`ImageViewKey`]) and kept with the texture's image, destroyed with
//!   the resource. A view names the image's format or one of its list
//!   ([`format::view`]); a view of a texture whose `D24_UNORM_S8_UINT`
//!   stands in as `D32_SFLOAT_S8_UINT` names the image's format. A view is
//!   made for one use (`VkImageViewUsageCreateInfo`): a format may lack a
//!   usage the image has through its list.
//! * **Swizzles**: a shader resource view's `Shader4ComponentMapping` is
//!   composed after the format's own swizzle ([`format::Info::swizzle`]);
//!   a stencil view reads the stencil in green, as D3D12 names its formats
//!   (`X24_TYPELESS_G8_UINT`). Storage views, render targets and depth
//!   views have none (Vulkan wants the identity there).
//! * **Buffer views** are an address and a range, a format for typed
//!   ones. Vulkan wants the start of a storage buffer descriptor a
//!   multiple of `minStorageBufferOffsetAlignment`, of a uniform buffer of
//!   `minUniformBufferOffsetAlignment`, of a texel buffer of a texel or
//!   `minTexelBufferOffsetAlignment` (VUID-VkDescriptorGetInfoEXT-type-12265
//!   to -12270). D3D12 allows raw and structured views to start at any
//!   multiple of 4 or of the structure's size: such a view is moved down
//!   to the alignment and lengthened by as much (said once), so the shader
//!   sees its bytes from that many earlier. `larp-gpu` aligns the raw
//!   views it makes to 16 itself and tells its shaders the shift; Vulkan's
//!   alignment is at most 16 on the cards it runs on (4 on AMD).
//! * **Samplers** are made once per what they are ([`state::Sampler`])
//!   and kept for the device's life, up to `maxSamplerAllocationCount`.
//! * **Null views** are null descriptors (`nullDescriptor`) of the kind
//!   the view would be.
//!
//! * **`ResourceMinLODClamp`** of a texture view is the view's least LOD
//!   (`VK_EXT_image_view_min_lod`, both of the resource's mips), held to
//!   the view's last mip as Vulkan asks; dropped (said once) on a device
//!   without the extension.
//!
//! * **A 3D texture's unordered access view of some depth slices**
//!   (`FirstWSlice`, `WSize`) is a sliced view
//!   (`VK_EXT_image_sliced_view_of_3d`); on a device without it, the
//!   whole depth is viewed (said once).
//!
//! What is not carried: the counter of an append buffer view. Views of acceleration structures
//! are their address, which is the structure's
//! ([`crate::d3d12::raytracing`]).

use std::sync::Arc;

use ash::vk;
use larp_bind::HeapKind;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};

use crate::convert::format::{self, Sample};
use crate::convert::state;
use crate::d3d12::resource::Resource;
use crate::d3d12::texture::{Image, Shared};

/// What an image view is: its cache key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageViewKey {
    pub ty: i32,
    pub format: i32,
    pub aspects: u32,
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub swizzle: [i32; 4],
    pub usage: u32,
    /// The least LOD sampled (`ResourceMinLODClamp`), as `f32` bits; 0
    /// for none.
    pub min_lod: u32,
    /// A 3D storage view's depth slices (`VK_EXT_image_sliced_view_of_3d`):
    /// the first and the count, `(0, VK_REMAINING_3D_SLICES_EXT)` for all.
    pub slices: (u32, u32),
}

impl ImageViewKey {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ty: vk::ImageViewType,
        format: vk::Format,
        aspects: vk::ImageAspectFlags,
        mips: (u32, u32),
        layers: (u32, u32),
        swizzle: [vk::ComponentSwizzle; 4],
        usage: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            ty: ty.as_raw(),
            format: format.as_raw(),
            aspects: aspects.as_raw(),
            base_mip: mips.0,
            mips: mips.1,
            base_layer: layers.0,
            layers: layers.1,
            swizzle: swizzle.map(|s| s.as_raw()),
            usage: usage.as_raw(),
            min_lod: 0,
            slices: (0, vk::REMAINING_3D_SLICES_EXT),
        }
    }
}

/// The view of `image` that `key` says, made the first time it is asked
/// for.
pub fn image_view(
    shared: &Shared,
    image: &Image,
    key: ImageViewKey,
) -> Result<vk::ImageView, String> {
    let mut views = image.views.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&v) = views.get(&key) {
        return Ok(v);
    }
    let mut usage = vk::ImageViewUsageCreateInfo::default()
        .usage(vk::ImageUsageFlags::from_raw(key.usage) & image.usage);
    let s = key.swizzle.map(vk::ComponentSwizzle::from_raw);
    let info = vk::ImageViewCreateInfo::default()
        .image(image.raw)
        .view_type(vk::ImageViewType::from_raw(key.ty))
        .format(vk::Format::from_raw(key.format))
        .components(vk::ComponentMapping {
            r: s[0],
            g: s[1],
            b: s[2],
            a: s[3],
        })
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::from_raw(key.aspects),
            base_mip_level: key.base_mip,
            level_count: key.mips,
            base_array_layer: key.base_layer,
            layer_count: key.layers,
        })
        .push_next(&mut usage);
    let mut min_lod =
        vk::ImageViewMinLodCreateInfoEXT::default().min_lod(f32::from_bits(key.min_lod));
    let info = if key.min_lod != 0 {
        info.push_next(&mut min_lod)
    } else {
        info
    };
    let mut sliced = vk::ImageViewSlicedCreateInfoEXT::default()
        .slice_offset(key.slices.0)
        .slice_count(key.slices.1);
    let info = if key.slices != (0, vk::REMAINING_3D_SLICES_EXT) {
        info.push_next(&mut sliced)
    } else {
        info
    };
    // SAFETY: a live device and image; the range is inside the image
    // (checked by the caller), the format of its list; a least LOD only
    // on a device made with `minLod`, at most the view's last level
    // (VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456); slices only of a
    // 3D view of one mip on a device made with `imageSlicedViewOf3D`,
    // inside the mip (the caller's check).
    let view = unsafe { shared.core.vk.raw().create_image_view(&info, None) }
        .map_err(|e| format!("vkCreateImageView: {e:?}"))?;
    let name = image.name.lock().unwrap_or_else(|e| e.into_inner());
    if !name.is_empty() {
        shared
            .core
            .vk
            .set_name(vk::ObjectType::IMAGE_VIEW, vk::Handle::as_raw(view), &name);
    }
    drop(name);
    views.insert(key, view);
    Ok(view)
}

/// What one slot of a descriptor heap holds.
#[derive(Clone)]
pub enum Desc {
    /// A null view of a kind.
    Null(HeapKind),
    Image {
        kind: HeapKind,
        image: Arc<Image>,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    },
    Buffer {
        kind: HeapKind,
        address: u64,
        range: u64,
        /// Typed views' format.
        format: vk::Format,
        /// The buffer and the offset in it, where the view came from a
        /// resource (descriptor sets need them).
        buffer: vk::Buffer,
        offset: u64,
        /// Classic mode: the buffer view of a typed view.
        texel_view: vk::BufferView,
        /// The bytes the title's view covers in the buffer (offset, size),
        /// before the moves to Vulkan's alignment and limits above: what
        /// `ClearUnorderedAccessView*` writes.
        viewed: (u64, u64),
    },
    Acceleration {
        address: u64,
    },
    Sampler(vk::Sampler),
    /// A render target or depth-stencil view, `None` for a null one.
    Target(Option<Arc<Target>>),
}

impl Desc {
    /// The kind a view slot is read as (samplers and targets: none).
    pub fn kind(&self) -> Option<HeapKind> {
        match self {
            Desc::Null(k) => Some(*k),
            Desc::Image { kind, .. } | Desc::Buffer { kind, .. } => Some(*kind),
            Desc::Acceleration { .. } => Some(HeapKind::AccelerationStructure),
            Desc::Sampler(_) | Desc::Target(_) => None,
        }
    }
}

/// A render target or depth-stencil view: what `OMSetRenderTargets` and
/// the clears read.
pub struct Target {
    pub image: Arc<Image>,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub dxgi: DXGI_FORMAT,
    pub mip: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub extent: vk::Extent2D,
    pub samples: vk::SampleCountFlags,
    /// The aspects it renders to (colour, or depth and stencil the format
    /// has).
    pub aspects: vk::ImageAspectFlags,
    /// A depth view's `D3D12_DSV_FLAG_READ_ONLY_DEPTH` and `_STENCIL`.
    pub read_only_depth: bool,
    pub read_only_stencil: bool,
    /// How a clear's colour is given: floats or integers.
    pub sample: Sample,
}

impl Target {
    /// The tracked subresources of the target's aspect `aspect`.
    pub fn units(&self, aspect: vk::ImageAspectFlags) -> Vec<u32> {
        let plane = if aspect == vk::ImageAspectFlags::STENCIL {
            1
        } else {
            0
        };
        (self.base_layer..self.base_layer + self.layers)
            .map(|layer| {
                if self.image.ty == vk::ImageType::TYPE_3D {
                    self.image.unit_of(self.mip, 0, plane)
                } else {
                    self.image.unit_of(self.mip, layer, plane)
                }
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}

/// The texture image of `resource`, `Err` for a buffer.
fn image_of(resource: &Resource) -> Result<&Arc<Image>, String> {
    resource
        .image
        .as_ref()
        .ok_or_else(|| "a texture view of a buffer".to_owned())
}

/// The view format `format` of `image` (its own for `UNKNOWN`), on this
/// device: [`format::view`], with the stand-in format where there is one.
fn view_format(image: &Image, format: DXGI_FORMAT) -> Result<format::View, String> {
    let f = if format == DXGI_FORMAT_UNKNOWN {
        image.dxgi
    } else {
        format
    };
    let mut v = format::view(&image.logical, f).map_err(|e| format!("{e:#}"))?;
    if image.stand_in {
        v.format = image.format;
    }
    Ok(v)
}

/// D3D12's `Shader4ComponentMapping` after `own` (the format's swizzle).
pub fn compose(own: [vk::ComponentSwizzle; 4], mapping: u32) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    let names = [C::R, C::G, C::B, C::A];
    std::array::from_fn(|i| match (mapping >> (3 * i)) & 7 {
        c @ 0..=3 => {
            let c = c as usize;
            if own[c] == C::IDENTITY {
                names[c]
            } else {
                own[c]
            }
        }
        4 => C::ZERO,
        _ => C::ONE,
    })
}

/// The view's swizzle of its format: the stencil plane read in green.
fn own_swizzle(v: &format::View) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    if v.aspects == vk::ImageAspectFlags::STENCIL {
        [C::ZERO, C::R, C::ZERO, C::ONE]
    } else {
        v.swizzle
    }
}

/// `count` from `first` of `total`, all that remain for all ones.
fn span(first: u32, count: u32, total: u32) -> Result<(u32, u32), String> {
    let n = if count == u32::MAX {
        total.saturating_sub(first)
    } else {
        count
    };
    if n == 0 || first.checked_add(n).is_none_or(|end| end > total) {
        return Err(format!("{first}..+{count} of {total}"));
    }
    Ok((first, n))
}

/// The tracked plane a view of `aspects` is read through.
fn plane_of(aspects: vk::ImageAspectFlags) -> u32 {
    u32::from(aspects == vk::ImageAspectFlags::STENCIL)
}

/// `CreateShaderResourceView`.
pub fn srv(
    shared: &Shared,
    resource: Option<&Resource>,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> Result<Desc, String> {
    use vk::ImageViewType as T;
    let Some(resource) = resource else {
        let d = desc.ok_or("a null view without a description")?;
        return Ok(Desc::Null(match d.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER => {
                // SAFETY: the member the dimension names.
                let b = unsafe { d.Anonymous.Buffer };
                if b.StructureByteStride > 0 || b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
                    HeapKind::StorageBuffer
                } else {
                    HeapKind::UniformTexelBuffer
                }
            }
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE => {
                HeapKind::AccelerationStructure
            }
            _ => HeapKind::SampledImage,
        }));
    };
    if let Some(d) = desc
        && d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
    {
        // SAFETY: the member the dimension names.
        let location = unsafe { d.Anonymous.RaytracingAccelerationStructure.Location };
        return Ok(Desc::Acceleration { address: location });
    }
    if resource.image.is_none() {
        let d = desc.ok_or("a buffer view without a description")?;
        if d.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
            return Err("a texture view of a buffer".into());
        }
        // SAFETY: the member the dimension names.
        let b = unsafe { d.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        return buffer_view(
            shared,
            resource,
            d.Format,
            b.FirstElement,
            b.NumElements,
            b.StructureByteStride,
            raw,
            false,
        );
    }
    let image = image_of(resource)?;
    let format = desc.map_or(DXGI_FORMAT_UNKNOWN, |d| d.Format);
    let v = view_format(image, format)?;
    let mapping = desc.map_or(D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, |d| {
        d.Shader4ComponentMapping
    });
    let swizzle = compose(own_swizzle(&v), mapping);
    // `ResourceMinLODClamp` of the dimensions that have one.
    // SAFETY (each): the member the dimension names.
    let clamp = desc.map_or(0.0, |d| unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => d.Anonymous.Texture1D.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => d.Anonymous.Texture1DArray.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURE3D => d.Anonymous.Texture3D.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURECUBE => d.Anonymous.TextureCube.ResourceMinLODClamp,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                d.Anonymous.TextureCubeArray.ResourceMinLODClamp
            }
            _ => 0.0,
        }
    });
    let (ty, mips, layers) = match desc {
        None => {
            let ty = match (image.ty, image.layers > 1) {
                (vk::ImageType::TYPE_1D, false) => T::TYPE_1D,
                (vk::ImageType::TYPE_1D, true) => T::TYPE_1D_ARRAY,
                (vk::ImageType::TYPE_3D, _) => T::TYPE_3D,
                (_, false) => T::TYPE_2D,
                (_, true) => T::TYPE_2D_ARRAY,
            };
            (ty, (0, image.mips), (0, image.layers))
        }
        // SAFETY (each arm): the member the dimension names.
        Some(d) => unsafe {
            let m = image.mips;
            let l = image.layers;
            match d.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE1D => {
                    let t = d.Anonymous.Texture1D;
                    (T::TYPE_1D, span(t.MostDetailedMip, t.MipLevels, m)?, (0, 1))
                }
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                    let t = d.Anonymous.Texture1DArray;
                    (
                        T::TYPE_1D_ARRAY,
                        span(t.MostDetailedMip, t.MipLevels, m)?,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_SRV_DIMENSION_TEXTURE2D => {
                    let t = d.Anonymous.Texture2D;
                    (T::TYPE_2D, span(t.MostDetailedMip, t.MipLevels, m)?, (0, 1))
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                    let t = d.Anonymous.Texture2DArray;
                    (
                        T::TYPE_2D_ARRAY,
                        span(t.MostDetailedMip, t.MipLevels, m)?,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_SRV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, (0, 1), (0, 1)),
                D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                    let t = d.Anonymous.Texture2DMSArray;
                    (
                        T::TYPE_2D_ARRAY,
                        (0, 1),
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_SRV_DIMENSION_TEXTURE3D => {
                    let t = d.Anonymous.Texture3D;
                    (T::TYPE_3D, span(t.MostDetailedMip, t.MipLevels, m)?, (0, 1))
                }
                D3D12_SRV_DIMENSION_TEXTURECUBE => {
                    let t = d.Anonymous.TextureCube;
                    (
                        T::CUBE,
                        span(t.MostDetailedMip, t.MipLevels, m)?,
                        span(0, 6, l)?,
                    )
                }
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                    let t = d.Anonymous.TextureCubeArray;
                    (
                        T::CUBE_ARRAY,
                        span(t.MostDetailedMip, t.MipLevels, m)?,
                        span(t.First2DArrayFace, t.NumCubes.saturating_mul(6), l)?,
                    )
                }
                other => return Err(format!("a shader resource view of dimension {}", other.0)),
            }
        },
    };
    if matches!(ty, T::CUBE | T::CUBE_ARRAY)
        && !image.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
    {
        return Err("a cube view of a texture that is not square with six slices".into());
    }
    if !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return Err("a shader resource view of a texture denied them".into());
    }
    let (mips, layers) = block_texel(image, &v, mips, layers);
    let mut key = ImageViewKey::new(
        ty,
        v.format,
        v.aspects,
        mips,
        layers,
        swizzle,
        vk::ImageUsageFlags::SAMPLED,
    );
    // A clamp past the view's last mip leaves nothing to sample: D3D12
    // reads zeros, which a null view gives.
    if clamp > (mips.0 + mips.1.max(1) - 1) as f32 {
        return Ok(Desc::Null(HeapKind::SampledImage));
    }
    key.min_lod = min_lod_bits(shared, clamp, mips);
    let view = image_view(shared, image, key)?;
    Ok(Desc::Image {
        kind: HeapKind::SampledImage,
        image: image.clone(),
        view,
        layout: image.read(plane_of(v.aspects)),
    })
}

/// The least LOD a view of `mips` (first, count) samples for D3D12's
/// `ResourceMinLODClamp` of `clamp`, as `f32` bits ([`ImageViewKey::min_lod`]):
/// 0 where it clamps nothing (at most the view's first level, or not a
/// number), held to the view's last level (Vulkan's bound; a clamp past
/// it is a null view, [`srv`]); 0, said once, on a device without
/// `VK_EXT_image_view_min_lod`.
fn min_lod_bits(shared: &Shared, clamp: f32, mips: (u32, u32)) -> u32 {
    min_lod_of(clamp, mips, shared.core.vk.caps().image_view_min_lod).unwrap_or_else(|| {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "d3d12 on vulkan: a texture view's ResourceMinLODClamp is dropped: the device has no VK_EXT_image_view_min_lod (said once)"
            )
        });
        0
    })
}

/// [`min_lod_bits`] where the device has the extension (`supported`);
/// `None` where it has not and the clamp would clamp something.
fn min_lod_of(clamp: f32, mips: (u32, u32), supported: bool) -> Option<u32> {
    let first = mips.0 as f32;
    if clamp.is_nan() || clamp <= first {
        return Some(0);
    }
    if !supported {
        return None;
    }
    let last = (mips.0 + mips.1.max(1) - 1) as f32;
    Some(clamp.min(last).to_bits())
}

/// A view of a compressed image in an uncompressed format of its block's
/// size sees one mip level and one layer (Vulkan, `BLOCK_TEXEL_VIEW_COMPATIBLE`).
fn block_texel(
    image: &Image,
    v: &format::View,
    mips: (u32, u32),
    layers: (u32, u32),
) -> ((u32, u32), (u32, u32)) {
    let compressed_image = format::info(image.dxgi).compressed();
    // `VK_FORMAT_BC1_RGB_UNORM_BLOCK` to `VK_FORMAT_BC7_SRGB_BLOCK`.
    let compressed_view = (131..=146).contains(&v.format.as_raw());
    if compressed_image && !compressed_view {
        ((mips.0, 1), (layers.0, 1))
    } else {
        (mips, layers)
    }
}

/// `CreateUnorderedAccessView`.
pub fn uav(
    shared: &Shared,
    resource: Option<&Resource>,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Result<Desc, String> {
    use vk::ImageViewType as T;
    let Some(resource) = resource else {
        let d = desc.ok_or("a null view without a description")?;
        return Ok(Desc::Null(match d.ViewDimension {
            D3D12_UAV_DIMENSION_BUFFER => {
                // SAFETY: the member the dimension names.
                let b = unsafe { d.Anonymous.Buffer };
                if b.StructureByteStride > 0 || b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
                    HeapKind::StorageBuffer
                } else {
                    HeapKind::StorageTexelBuffer
                }
            }
            _ => HeapKind::StorageImage,
        }));
    };
    if resource.image.is_none() {
        let d = desc.ok_or("a buffer view without a description")?;
        if d.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
            return Err("a texture view of a buffer".into());
        }
        // SAFETY: the member the dimension names.
        let b = unsafe { d.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        return buffer_view(
            shared,
            resource,
            d.Format,
            b.FirstElement,
            b.NumElements,
            b.StructureByteStride,
            raw,
            true,
        );
    }
    let image = image_of(resource)?;
    if !image.usage.contains(vk::ImageUsageFlags::STORAGE) {
        return Err("an unordered access view of a texture without ALLOW_UNORDERED_ACCESS".into());
    }
    let format = desc.map_or(DXGI_FORMAT_UNKNOWN, |d| d.Format);
    let v = view_format(image, format)?;
    let l = image.layers;
    // A 3D view's `FirstWSlice` and `WSize`.
    let mut slices = None;
    let (ty, mip, layers) = match desc {
        None => {
            let ty = match (image.ty, l > 1) {
                (vk::ImageType::TYPE_1D, false) => T::TYPE_1D,
                (vk::ImageType::TYPE_1D, true) => T::TYPE_1D_ARRAY,
                (vk::ImageType::TYPE_3D, _) => T::TYPE_3D,
                (_, false) => T::TYPE_2D,
                (_, true) => T::TYPE_2D_ARRAY,
            };
            (ty, 0, (0, l))
        }
        // SAFETY (each arm): the member the dimension names.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_UAV_DIMENSION_TEXTURE1D => {
                    (T::TYPE_1D, d.Anonymous.Texture1D.MipSlice, (0, 1))
                }
                D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                    let t = d.Anonymous.Texture1DArray;
                    (
                        T::TYPE_1D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_UAV_DIMENSION_TEXTURE2D => {
                    (T::TYPE_2D, d.Anonymous.Texture2D.MipSlice, (0, 1))
                }
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                    let t = d.Anonymous.Texture2DArray;
                    (
                        T::TYPE_2D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_UAV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, 0, (0, 1)),
                D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY => {
                    let t = d.Anonymous.Texture2DMSArray;
                    (
                        T::TYPE_2D_ARRAY,
                        0,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_UAV_DIMENSION_TEXTURE3D => {
                    let t = d.Anonymous.Texture3D;
                    slices = Some((t.FirstWSlice, t.WSize));
                    (T::TYPE_3D, t.MipSlice, (0, 1))
                }
                other => return Err(format!("an unordered access view of dimension {}", other.0)),
            }
        },
    };
    if mip >= image.mips {
        return Err(format!("mip {mip} of {}", image.mips));
    }
    if v.aspects != vk::ImageAspectFlags::COLOR {
        return Err("an unordered access view of a depth texture".into());
    }
    let mut key = ImageViewKey::new(
        ty,
        v.format,
        v.aspects,
        (mip, 1),
        layers,
        [vk::ComponentSwizzle::IDENTITY; 4],
        vk::ImageUsageFlags::STORAGE,
    );
    if let Some((first, count)) = slices {
        key.slices = depth_slices(
            first,
            count,
            image.mip_extent(mip).depth,
            shared.core.vk.caps().image_sliced_view_of_3d,
        )?;
    }
    let view = image_view(shared, image, key)?;
    Ok(Desc::Image {
        kind: HeapKind::StorageImage,
        image: image.clone(),
        view,
        layout: vk::ImageLayout::GENERAL,
    })
}

/// The depth slices `first`, `count` (`u32::MAX`: to the end) of a 3D
/// storage view of a mip `depth` deep, as an image view key holds them;
/// all of them where `sliced` (the device's `imageSlicedViewOf3D`) is
/// off, said once: the view then reaches every slice, and its shader's
/// slice 0 is the mip's first, not `first`.
fn depth_slices(first: u32, count: u32, depth: u32, sliced: bool) -> Result<(u32, u32), String> {
    let all = (0, vk::REMAINING_3D_SLICES_EXT);
    if first >= depth {
        return Err(format!("depth slice {first} of a mip of {depth}"));
    }
    let count = if count == u32::MAX {
        depth - first
    } else {
        count.min(depth - first)
    };
    if count == 0 {
        return Err("an unordered access view of no depth slices".into());
    }
    if first == 0 && count == depth {
        return Ok(all);
    }
    if !sliced {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                first,
                count,
                depth,
                "d3d12 on vulkan: an unordered access view of some depth slices of a 3D                  texture on a device without VK_EXT_image_sliced_view_of_3d: it views all of                  them (said once)"
            );
        });
        return Ok(all);
    }
    Ok((first, count))
}

/// A buffer view of `resource` from element `first`, `count` elements of
/// `stride` bytes (structured), 4 (raw) or the format's texel.
#[allow(clippy::too_many_arguments)]
fn buffer_view(
    shared: &Shared,
    resource: &Resource,
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    unordered: bool,
) -> Result<Desc, String> {
    let typed = stride == 0 && !raw;
    let (element, vk_format) = if typed {
        let i = format::info(format);
        if !i.supported() || i.sample == Sample::Typeless || i.block_width != 1 {
            return Err(format!("a typed buffer view in format {}", format.0));
        }
        (u64::from(i.block_bytes), i.vk)
    } else if raw {
        (4, vk::Format::UNDEFINED)
    } else {
        (u64::from(stride), vk::Format::UNDEFINED)
    };
    let kind = match (typed, unordered) {
        (true, false) => HeapKind::UniformTexelBuffer,
        (true, true) => HeapKind::StorageTexelBuffer,
        (false, _) => HeapKind::StorageBuffer,
    };
    if count == 0 {
        return Ok(Desc::Null(kind));
    }
    let offset = first.checked_mul(element).ok_or("an offset past 2^64")?;
    let mut range = u64::from(count) * element;
    let size = resource.desc.Width;
    if offset >= size {
        return Err(format!("a view from byte {offset} of a buffer of {size}"));
    }
    range = range.min(size - offset);
    let viewed = (offset, range);
    let l = &shared.limits;
    let alignment = match kind {
        HeapKind::StorageBuffer => l.min_storage_buffer_alignment,
        _ => texel_alignment(l, kind == HeapKind::StorageTexelBuffer, element),
    };
    let mut address = resource.address + offset;
    let mut start = offset;
    let shift = address % alignment;
    if shift != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                offset,
                alignment,
                "d3d12 on vulkan: a buffer view starts where Vulkan's descriptors do not; \
                 it is moved down to the alignment (said once)"
            )
        });
        address -= shift;
        start -= shift;
        range += shift;
    }
    match kind {
        HeapKind::StorageBuffer => range = range.min(l.max_storage_buffer_range),
        _ => range = range.min(l.max_texel_buffer_elements.saturating_mul(element)),
    }
    let texel_view = if typed
        && shared.core.engine.descriptor_mode() == crate::pipeline::DescriptorMode::Classic
    {
        resource.texel_view(vk_format, start, range)?
    } else {
        vk::BufferView::null()
    };
    Ok(Desc::Buffer {
        kind,
        address,
        range,
        format: vk_format,
        buffer: resource.buffer,
        offset: start,
        texel_view,
        viewed,
    })
}

/// Where a texel buffer view of `texel` bytes a texel may start
/// (`unordered`: a storage texel buffer). Where the driver takes single
/// texels, the lesser of its byte alignment and a texel, or for a texel of
/// three components (`R32G32B32`, 12 bytes) one component: Vulkan 1.3's
/// rule for `VkPhysicalDeviceTexelBufferAlignmentProperties`. Taking the
/// whole 12-byte texel moved views of three floats that start on 4 bytes
/// down to the texel before, and shaders read the wrong elements.
pub fn texel_alignment(l: &crate::d3d12::texture::Limits, unordered: bool, texel: u64) -> u64 {
    if !l.single_texel_alignment {
        return l.texel_buffer_alignment;
    }
    let texel = if texel.is_multiple_of(3) {
        texel / 3
    } else {
        texel
    };
    texel
        .min(l.texel_alignment_bytes[usize::from(unordered)])
        .max(1)
}

/// `CreateConstantBufferView`: a uniform buffer at `BufferLocation`, null
/// for no description or a location of 0.
pub fn cbv(shared: &Shared, desc: Option<&D3D12_CONSTANT_BUFFER_VIEW_DESC>) -> Desc {
    let Some(d) = desc.filter(|d| d.BufferLocation != 0 && d.SizeInBytes != 0) else {
        return Desc::Null(HeapKind::UniformBuffer);
    };
    let alignment = shared.limits.min_uniform_buffer_alignment;
    let shift = d.BufferLocation % alignment;
    let range = (u64::from(d.SizeInBytes) + shift).min(shared.limits.max_uniform_buffer_range);
    let address = d.BufferLocation - shift;
    // The buffer and offset, which descriptor sets want (classic mode).
    let (buffer, offset) = crate::d3d12::query::addresses::find(&shared.core.vk, address, range)
        .unwrap_or((vk::Buffer::null(), 0));
    Desc::Buffer {
        kind: HeapKind::UniformBuffer,
        address,
        range,
        format: vk::Format::UNDEFINED,
        buffer,
        offset,
        texel_view: vk::BufferView::null(),
        viewed: (offset, range),
    }
}

/// `CreateRenderTargetView`: `None` for a null view.
pub fn rtv(
    shared: &Shared,
    resource: Option<&Resource>,
    desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
) -> Result<Option<Arc<Target>>, String> {
    use vk::ImageViewType as T;
    let Some(resource) = resource else {
        return Ok(None);
    };
    let image = image_of(resource)?;
    if !image.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return Err("a render target view of a texture without ALLOW_RENDER_TARGET".into());
    }
    let format = desc.map_or(DXGI_FORMAT_UNKNOWN, |d| d.Format);
    let v = view_format(image, format)?;
    let l = image.layers;
    let depth = image.extent.depth;
    let (ty, mip, layers) = match desc {
        None => {
            let ty = match (image.ty, l > 1) {
                (vk::ImageType::TYPE_1D, false) => T::TYPE_1D,
                (vk::ImageType::TYPE_1D, true) => T::TYPE_1D_ARRAY,
                (vk::ImageType::TYPE_3D, _) => T::TYPE_2D_ARRAY,
                (_, false) => T::TYPE_2D,
                (_, true) => T::TYPE_2D_ARRAY,
            };
            let layers = if image.ty == vk::ImageType::TYPE_3D {
                (0, depth)
            } else {
                (0, l)
            };
            (ty, 0, layers)
        }
        // SAFETY (each arm): the member the dimension names.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_RTV_DIMENSION_TEXTURE1D => {
                    (T::TYPE_1D, d.Anonymous.Texture1D.MipSlice, (0, 1))
                }
                D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                    let t = d.Anonymous.Texture1DArray;
                    (
                        T::TYPE_1D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_RTV_DIMENSION_TEXTURE2D => {
                    (T::TYPE_2D, d.Anonymous.Texture2D.MipSlice, (0, 1))
                }
                D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                    let t = d.Anonymous.Texture2DArray;
                    (
                        T::TYPE_2D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_RTV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, 0, (0, 1)),
                D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                    let t = d.Anonymous.Texture2DMSArray;
                    (
                        T::TYPE_2D_ARRAY,
                        0,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_RTV_DIMENSION_TEXTURE3D => {
                    let t = d.Anonymous.Texture3D;
                    let slices = (depth >> t.MipSlice).max(1);
                    (
                        T::TYPE_2D_ARRAY,
                        t.MipSlice,
                        span(t.FirstWSlice, t.WSize, slices)?,
                    )
                }
                other => return Err(format!("a render target view of dimension {}", other.0)),
            }
        },
    };
    target(
        shared,
        image,
        v,
        ty,
        mip,
        layers,
        vk::ImageUsageFlags::COLOR_ATTACHMENT,
        false,
        false,
    )
}

/// `CreateDepthStencilView`: `None` for a null view.
pub fn dsv(
    shared: &Shared,
    resource: Option<&Resource>,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> Result<Option<Arc<Target>>, String> {
    use vk::ImageViewType as T;
    let Some(resource) = resource else {
        return Ok(None);
    };
    let image = image_of(resource)?;
    if !image
        .usage
        .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        return Err("a depth-stencil view of a texture without ALLOW_DEPTH_STENCIL".into());
    }
    let format = desc.map_or(DXGI_FORMAT_UNKNOWN, |d| d.Format);
    let mut v = view_format(image, format)?;
    // A depth-stencil view writes every plane the format has.
    v.aspects = image.aspects();
    let l = image.layers;
    let flags = desc.map_or(D3D12_DSV_FLAG_NONE, |d| d.Flags);
    let (ty, mip, layers) = match desc {
        None => (if l > 1 { T::TYPE_2D_ARRAY } else { T::TYPE_2D }, 0, (0, l)),
        // SAFETY (each arm): the member the dimension names.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => {
                    (T::TYPE_1D, d.Anonymous.Texture1D.MipSlice, (0, 1))
                }
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                    let t = d.Anonymous.Texture1DArray;
                    (
                        T::TYPE_1D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2D => {
                    (T::TYPE_2D, d.Anonymous.Texture2D.MipSlice, (0, 1))
                }
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                    let t = d.Anonymous.Texture2DArray;
                    (
                        T::TYPE_2D_ARRAY,
                        t.MipSlice,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, 0, (0, 1)),
                D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                    let t = d.Anonymous.Texture2DMSArray;
                    (
                        T::TYPE_2D_ARRAY,
                        0,
                        span(t.FirstArraySlice, t.ArraySize, l)?,
                    )
                }
                other => return Err(format!("a depth-stencil view of dimension {}", other.0)),
            }
        },
    };
    target(
        shared,
        image,
        v,
        ty,
        mip,
        layers,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        flags.0 & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 != 0,
        flags.0 & D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 != 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn target(
    shared: &Shared,
    image: &Arc<Image>,
    v: format::View,
    ty: vk::ImageViewType,
    mip: u32,
    layers: (u32, u32),
    usage: vk::ImageUsageFlags,
    read_only_depth: bool,
    read_only_stencil: bool,
) -> Result<Option<Arc<Target>>, String> {
    if mip >= image.mips {
        return Err(format!("mip {mip} of {}", image.mips));
    }
    let key = ImageViewKey::new(
        ty,
        v.format,
        v.aspects,
        (mip, 1),
        layers,
        [vk::ComponentSwizzle::IDENTITY; 4],
        usage,
    );
    let view = image_view(shared, image, key)?;
    let e = image.mip_extent(mip);
    Ok(Some(Arc::new(Target {
        image: image.clone(),
        view,
        format: v.format,
        dxgi: image.dxgi,
        mip,
        base_layer: layers.0,
        layers: layers.1,
        extent: vk::Extent2D {
            width: e.width,
            height: e.height,
        },
        samples: image.samples,
        aspects: v.aspects,
        read_only_depth,
        read_only_stencil,
        sample: v.sample,
    })))
}

/// The sampler of `desc`, made once per what it is. `Err` past the
/// device's limit of samplers.
pub fn sampler(shared: &Shared, desc: &state::SamplerDesc) -> Result<vk::Sampler, String> {
    let mut s = state::sampler(desc);
    let l = &shared.limits;
    if let Some(a) = s.anisotropy {
        s.anisotropy = Some(a.min(l.max_anisotropy as u32).max(1));
    }
    s.mip_lod_bias = crate::convert::F32(s.mip_lod_bias.0.clamp(-l.max_lod_bias, l.max_lod_bias));
    if !s.unnormalized_valid() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "d3d12 on vulkan: an unnormalised sampler Vulkan does not make: made normalised (said once)"
            )
        });
        s.unnormalized = false;
    }
    // A custom colour without a format needs `customBorderColorWithoutFormat`:
    // on a device made without it, the nearest of Vulkan's three.
    let caps = *shared.core.vk.caps();
    if s.custom_border.is_some()
        && !(caps.custom_border_color && caps.custom_border_color_without_format)
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "d3d12 on vulkan: a sampler's border colour is none of Vulkan's three: transparent black (said once)"
            )
        });
        plain_border(&mut s);
    }
    if !caps.sampler_mirror_clamp_to_edge {
        for a in &mut s.address {
            if *a == vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE {
                *a = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            }
        }
    }
    if !caps.sampler_filter_minmax {
        s.reduction = vk::SamplerReductionMode::WEIGHTED_AVERAGE;
    }
    let mut samplers = shared.samplers.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&made) = samplers.get(&s) {
        return Ok(made);
    }
    // `maxCustomBorderColorSamplers` is at least 32 where the extension
    // is: past that many colours of the title's own, the nearest of
    // Vulkan's three again.
    if s.custom_border.is_some()
        && samplers
            .keys()
            .filter(|k| k.custom_border.is_some())
            .count()
            >= CUSTOM_BORDERS
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "d3d12 on vulkan: more than {CUSTOM_BORDERS} samplers with border colours of their own: transparent black for the rest (said once)"
            )
        });
        plain_border(&mut s);
        if let Some(&made) = samplers.get(&s) {
            return Ok(made);
        }
    }
    if samplers.len() as u64 >= u64::from(l.max_samplers) {
        return Err(format!("past the device's {} samplers", l.max_samplers));
    }
    let mut reduction = vk::SamplerReductionModeCreateInfo::default().reduction_mode(s.reduction);
    let mut border = vk::SamplerCustomBorderColorCreateInfoEXT::default();
    if let Some(c) = s.custom_border {
        border = border.custom_border_color(vk::ClearColorValue { uint32: c });
    }
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(s.mag_filter)
        .min_filter(s.min_filter)
        .mipmap_mode(s.mipmap_mode)
        .address_mode_u(s.address[0])
        .address_mode_v(s.address[1])
        .address_mode_w(s.address[2])
        .mip_lod_bias(s.mip_lod_bias.0)
        .anisotropy_enable(s.anisotropy.is_some())
        .max_anisotropy(s.anisotropy.unwrap_or(1) as f32)
        .compare_enable(s.compare.is_some())
        .compare_op(s.compare.unwrap_or(vk::CompareOp::NEVER))
        .min_lod(s.min_lod.0)
        .max_lod(s.max_lod.0)
        .border_color(s.border_color)
        .unnormalized_coordinates(s.unnormalized);
    if s.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
        info = info.push_next(&mut reduction);
    }
    if s.custom_border.is_some() {
        info = info.push_next(&mut border);
    }
    // SAFETY: a live device; the description is one Vulkan makes (checked
    // above, and by `state::sampler`).
    let made = unsafe { shared.core.vk.raw().create_sampler(&info, None) }
        .map_err(|e| format!("vkCreateSampler: {e:?}"))?;
    samplers.insert(s, made);
    Ok(made)
}

/// Samplers with a border colour of the title's own a device is sure to
/// make (`maxCustomBorderColorSamplers`' least value).
const CUSTOM_BORDERS: usize = 32;

/// `s` with transparent black for its own border colour.
fn plain_border(s: &mut crate::convert::state::Sampler) {
    s.custom_border = None;
    s.border_color = match s.border_color {
        vk::BorderColor::INT_CUSTOM_EXT => vk::BorderColor::INT_TRANSPARENT_BLACK,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
}

use crate::d3d12::device::Device;
use windows_core::{Interface, Ref};

/// The resource `r` is, where it is one of ours.
fn ours<'a>(r: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = r.as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

impl Device {
    /// Writes what `made` gives at `at`, a null view of `null`'s kind (said
    /// once at warning level) where it refuses the view.
    fn put_view(
        &self,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
        what: &'static str,
        made: Result<Desc, String>,
        null: Desc,
    ) {
        let desc = made.unwrap_or_else(|why| {
            tracing::warn!(what, why, "d3d12 on vulkan: a view refused: written null");
            null
        });
        self.textures.put(at, ty, desc);
    }

    pub(crate) fn create_shader_resource_view(
        &self,
        resource: Ref<ID3D12Resource>,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { desc.as_ref() };
        let made = match desc {
            // A structure view names an address, no resource (D3D12 wants
            // the resource null): the object there, made where none is
            // ([`crate::d3d12::raytracing::view`]).
            Some(d) if d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE => {
                // SAFETY: the member the dimension names.
                let location = unsafe { d.Anonymous.RaytracingAccelerationStructure.Location };
                crate::d3d12::raytracing::view(self, location)
            }
            _ => srv(&self.textures, ours(&resource), desc),
        };
        // A refused view is written as the null of the kind its
        // dimension names (what a null resource with the description
        // gives), a buffer's as a buffer's.
        let null = match &made {
            Ok(d) => Desc::Null(d.kind().unwrap_or(HeapKind::SampledImage)),
            Err(_) => srv(&self.textures, None, desc).unwrap_or(Desc::Null(HeapKind::SampledImage)),
        };
        self.put_view(
            at,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            "shader resource",
            made,
            null,
        );
    }

    pub(crate) fn create_unordered_access_view(
        &self,
        resource: Ref<ID3D12Resource>,
        _counter: Ref<ID3D12Resource>,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { desc.as_ref() };
        let made = uav(&self.textures, ours(&resource), desc);
        // As for a shader resource view: the null of the dimension's kind.
        let null = uav(&self.textures, None, desc).unwrap_or(Desc::Null(HeapKind::StorageImage));
        self.put_view(
            at,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            "unordered access",
            made,
            null,
        );
    }

    pub(crate) fn create_constant_buffer_view(
        &self,
        desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { desc.as_ref() };
        let made = cbv(&self.textures, desc);
        self.textures
            .put(at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, made);
    }

    pub(crate) fn create_render_target_view(
        &self,
        resource: Ref<ID3D12Resource>,
        desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { desc.as_ref() };
        let made = rtv(&self.textures, ours(&resource), desc).map(Desc::Target);
        self.put_view(
            at,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            "render target",
            made,
            Desc::Target(None),
        );
    }

    pub(crate) fn create_depth_stencil_view(
        &self,
        resource: Ref<ID3D12Resource>,
        desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { desc.as_ref() };
        let made = dsv(&self.textures, ours(&resource), desc).map(Desc::Target);
        self.put_view(
            at,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            "depth-stencil",
            made,
            Desc::Target(None),
        );
    }

    /// `CreateSampler` and `CreateSampler2` as the COM methods have them.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn create_sampler_raw<D>(&self, desc: *const D, at: &D3D12_CPU_DESCRIPTOR_HANDLE)
    where
        for<'a> &'a D: Into<state::SamplerDesc>,
    {
        // SAFETY: the caller passes a description or null.
        if let Some(d) = unsafe { desc.as_ref() } {
            self.create_sampler(&d.into(), at)
        }
    }

    /// `CreateSampler` and `CreateSampler2`.
    pub(crate) fn create_sampler(
        &self,
        desc: &state::SamplerDesc,
        at: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        match sampler(&self.textures, desc) {
            Ok(s) => self
                .textures
                .put(at, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, Desc::Sampler(s)),
            Err(why) => tracing::error!(why, "d3d12 on vulkan: a sampler not made"),
        }
    }

    /// `CopyDescriptorsSimple`.
    pub(crate) fn copy_descriptors_simple(
        &self,
        n: u32,
        dst: &D3D12_CPU_DESCRIPTOR_HANDLE,
        src: &D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        if n == 0 {
            return;
        }
        let t = &self.textures;
        match (t.slot(dst), t.slot(src)) {
            (Some((d, ds)), Some((s, ss))) if d.ty == ty && s.ty == ty => {
                d.copy_from(t, ds, &s, ss, n)
            }
            _ => tracing::error!(
                n,
                ty = ty.0,
                "d3d12 on vulkan: CopyDescriptorsSimple with a handle of no heap of its type: dropped"
            ),
        }
    }

    /// `CopyDescriptors`: the destination ranges and the source ranges
    /// walked side by side, each as many slots as the other has left
    /// (a null size array is ranges of one).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_descriptors(
        &self,
        dst_ranges: u32,
        dst_starts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        dst_sizes: *const u32,
        src_ranges: u32,
        src_starts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        src_sizes: *const u32,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        let read = |starts: *const D3D12_CPU_DESCRIPTOR_HANDLE, sizes: *const u32, n: u32| {
            (0..n as usize)
                .map(|i| {
                    // SAFETY: the caller passes `n` starts and `n` sizes or
                    // none.
                    unsafe {
                        (
                            *starts.add(i),
                            if sizes.is_null() { 1 } else { *sizes.add(i) },
                        )
                    }
                })
                .collect::<Vec<_>>()
        };
        if dst_starts.is_null() || src_starts.is_null() {
            return;
        }
        let dst = read(dst_starts, dst_sizes, dst_ranges);
        let src = read(src_starts, src_sizes, src_ranges);
        let inc = self.textures.increment(ty) as usize;
        let (mut di, mut doff, mut si, mut soff) = (0, 0u32, 0, 0u32);
        while di < dst.len() && si < src.len() {
            let n = (dst[di].1 - doff).min(src[si].1 - soff);
            if n > 0 {
                let d = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dst[di].0.ptr + doff as usize * inc,
                };
                let s = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: src[si].0.ptr + soff as usize * inc,
                };
                self.copy_descriptors_simple(n, &d, &s, ty);
            }
            doff += n;
            soff += n;
            if doff >= dst[di].1 {
                di += 1;
                doff = 0;
            }
            if soff >= src[si].1 {
                si += 1;
                soff = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{depth_slices, min_lod_of, vk};

    #[test]
    fn a_3d_view_of_some_depth_slices_is_sliced_only_where_the_device_can() {
        let all = (0, vk::REMAINING_3D_SLICES_EXT);
        assert_eq!(depth_slices(0, u32::MAX, 8, true), Ok(all));
        assert_eq!(depth_slices(0, 8, 8, true), Ok(all));
        assert_eq!(depth_slices(2, 3, 8, true), Ok((2, 3)));
        assert_eq!(depth_slices(2, u32::MAX, 8, true), Ok((2, 6)));
        // A count past the end is held to it.
        assert_eq!(depth_slices(6, 5, 8, true), Ok((6, 2)));
        assert_eq!(depth_slices(2, 3, 8, false), Ok(all));
        assert!(depth_slices(8, 1, 8, true).is_err());
        assert!(depth_slices(0, 0, 8, true).is_err());
    }

    /// `ResourceMinLODClamp` is of the resource's mips: none at or below
    /// the view's first, as it is between, the view's last above it.
    #[test]
    fn a_view_s_least_lod_is_its_clamp_held_to_its_mips() {
        // A view of mips 2..6 (first 2, four of them).
        assert_eq!(min_lod_of(0.0, (2, 4), true), Some(0));
        assert_eq!(min_lod_of(2.0, (2, 4), true), Some(0));
        assert_eq!(min_lod_of(f32::NAN, (2, 4), true), Some(0));
        assert_eq!(min_lod_of(3.5, (2, 4), true), Some(3.5f32.to_bits()));
        assert_eq!(min_lod_of(9.0, (2, 4), true), Some(5.0f32.to_bits()));
        // Without the extension: nothing to clamp is fine, a clamp is not.
        assert_eq!(min_lod_of(1.0, (2, 4), false), Some(0));
        assert_eq!(min_lod_of(3.0, (2, 4), false), None);
    }
}
