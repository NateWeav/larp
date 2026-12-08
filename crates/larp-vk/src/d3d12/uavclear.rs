//! `ClearUnorderedAccessViewUint` and `ClearUnorderedAccessViewFloat`.
//!
//! D3D12 clears what an unordered access view sees to four values: a
//! `Uint` clear copies each value's low bits into its channel, whatever
//! the channel's kind; a `Float` clear converts each value to the channel
//! as a shader's write would (float, unorm, snorm). A raw buffer takes the
//! first value, as 32 bits, in every dword (so does a structured one here,
//! which D3D12's debug layer refuses).
//!
//! Every clear here is a transfer command, so the list's bound pipeline,
//! root arguments and descriptor heaps are left as they were (nothing is
//! bound for it):
//! * **Buffers**: `vkCmdFillBuffer` where the view's element is a dword
//!   (raw, a typed view of 32-bit texels) or packs into one;
//!   else a copy of the texel repeated, from the allocator's memory.
//! * **Textures**, whole subresources: `vkCmdClearColorImage`. The texel
//!   is made in the view's format ([`encode`]) and read back as the
//!   image's format sees those bits ([`decode`]), so a view of another
//!   format of the image's family clears to the bits D3D12 writes.
//! * **Textures**, rectangles (and a 3D view of some depth slices): a copy
//!   of the texel repeated into each rectangle, from the allocator's
//!   memory.
//!
//! The rectangles of a buffer's clear are element ranges (`left` to
//! `right`).

use std::sync::Arc;

use ash::vk;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{Interface, Ref};

use crate::d3d12::draw::End;
use crate::d3d12::layout::{self, Use};
use crate::d3d12::list::List;
use crate::d3d12::resource::Resource;
use crate::d3d12::texture::Image;
use crate::d3d12::view::{Desc, ImageViewKey};

/// The four values of a clear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Values {
    Uint([u32; 4]),
    Float([f32; 4]),
}

/// What a channel holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Unorm,
    Snorm,
    Uint,
    Sint,
    /// A float of 32 or 16 bits (sign, exponent, mantissa).
    Float,
    /// An unsigned float of 11 or 10 bits (5 of exponent).
    UFloat,
}

/// One channel of a texel: the component it is (0 to 3 for R, G, B, A),
/// its bits, its kind. A format's channels are listed from the texel's
/// lowest bit up (the texel read as a little-endian number).
type Channel = (usize, u32, Kind);

/// The channels of `format`, lowest bits first; `None` for a format no
/// unordered access view has.
fn channels(format: vk::Format) -> Option<Vec<Channel>> {
    use Kind::*;
    use vk::Format as F;
    let kind = match format {
        F::R32G32B32A32_SFLOAT
        | F::R32G32B32_SFLOAT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::R16_SFLOAT => Float,
        F::R32G32B32A32_UINT
        | F::R32G32B32_UINT
        | F::R16G16B16A16_UINT
        | F::R32G32_UINT
        | F::A2B10G10R10_UINT_PACK32
        | F::R8G8B8A8_UINT
        | F::R16G16_UINT
        | F::R32_UINT
        | F::R8G8_UINT
        | F::R16_UINT
        | F::R8_UINT => Uint,
        F::R32G32B32A32_SINT
        | F::R32G32B32_SINT
        | F::R16G16B16A16_SINT
        | F::R32G32_SINT
        | F::R8G8B8A8_SINT
        | F::R16G16_SINT
        | F::R32_SINT
        | F::R8G8_SINT
        | F::R16_SINT
        | F::R8_SINT => Sint,
        F::R16G16B16A16_SNORM
        | F::R8G8B8A8_SNORM
        | F::R16G16_SNORM
        | F::R8G8_SNORM
        | F::R16_SNORM
        | F::R8_SNORM => Snorm,
        F::B10G11R11_UFLOAT_PACK32 => UFloat,
        F::R16G16B16A16_UNORM
        | F::A2B10G10R10_UNORM_PACK32
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::R16G16_UNORM
        | F::R8G8_UNORM
        | F::R16_UNORM
        | F::R8_UNORM
        | F::A8_UNORM_KHR
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16 => Unorm,
        _ => return None,
    };
    let same = |bits: u32, n: usize| (0..n).map(|c| (c, bits, kind)).collect::<Vec<_>>();
    Some(match format {
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => same(32, 4),
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => same(32, 3),
        F::R32G32_SFLOAT | F::R32G32_UINT | F::R32G32_SINT => same(32, 2),
        F::R32_SFLOAT | F::R32_UINT | F::R32_SINT => same(32, 1),
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UNORM => same(16, 4),
        F::R16G16_SFLOAT | F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SNORM | F::R16G16_UNORM => {
            same(16, 2)
        }
        F::R16_SFLOAT | F::R16_UINT | F::R16_SINT | F::R16_SNORM | F::R16_UNORM => same(16, 1),
        F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB => same(8, 4),
        F::R8G8_UINT | F::R8G8_SINT | F::R8G8_SNORM | F::R8G8_UNORM => same(8, 2),
        F::R8_UINT | F::R8_SINT | F::R8_SNORM | F::R8_UNORM => same(8, 1),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            vec![(2, 8, kind), (1, 8, kind), (0, 8, kind), (3, 8, kind)]
        }
        F::A8_UNORM_KHR => vec![(3, 8, kind)],
        F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 => {
            vec![(0, 10, kind), (1, 10, kind), (2, 10, kind), (3, 2, kind)]
        }
        F::B10G11R11_UFLOAT_PACK32 => vec![(0, 11, kind), (1, 11, kind), (2, 10, kind)],
        // DXGI's B5G6R5, B5G5R5A1 and B4G4R4A4: blue lowest.
        F::R5G6B5_UNORM_PACK16 => vec![(2, 5, kind), (1, 6, kind), (0, 5, kind)],
        F::A1R5G5B5_UNORM_PACK16 => {
            vec![(2, 5, kind), (1, 5, kind), (0, 5, kind), (3, 1, kind)]
        }
        F::A4R4G4B4_UNORM_PACK16 => {
            vec![(2, 4, kind), (1, 4, kind), (0, 4, kind), (3, 4, kind)]
        }
        _ => return None,
    })
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// `v` as a float of a 5-bit exponent and `mantissa` bits, with a sign
/// bit where `signed`: rounded to the nearest, ties to even; past the
/// largest, infinity; a negative to an unsigned one, 0.
fn small_float(v: f32, mantissa: u32, signed: bool) -> u64 {
    let m = mantissa;
    let top = 0x1f_u64 << m;
    if v.is_nan() {
        let nan = top | (1 << (m - 1));
        return if signed { nan | (1 << (m + 5)) } else { nan };
    }
    let (sign, a) = if v.is_sign_negative() {
        if !signed {
            return 0;
        }
        (1_u64 << (m + 5), -f64::from(v))
    } else {
        (0, f64::from(v))
    };
    if a == 0.0 {
        return sign;
    }
    let bits = if a.is_infinite() {
        top
    } else {
        let e = a.log2().floor() as i32;
        // Below the least normal: in units of the least subnormal.
        let (base, frac) = if e < -14 {
            (0_u64, a / 2f64.powi(-14 - m as i32))
        } else {
            (
                ((e + 15) as u64) << m,
                (a / 2f64.powi(e) - 1.0) * f64::from(1u32 << m),
            )
        };
        (base + frac.round_ties_even() as u64).min(top)
    };
    sign | bits
}

/// [`small_float`]'s bits as an `f32`.
fn small_float_value(bits: u64, mantissa: u32, signed: bool) -> f32 {
    let m = mantissa;
    let negative = signed && bits >> (m + 5) & 1 == 1;
    let e = (bits >> m) & 0x1f;
    let f = bits & mask(m);
    let a = match e {
        0 => f as f64 * 2f64.powi(-14 - m as i32),
        0x1f if f == 0 => f64::INFINITY,
        0x1f => f64::NAN,
        _ => (1.0 + f as f64 / f64::from(1u32 << m)) * 2f64.powi(e as i32 - 15),
    };
    (if negative { -a } else { a }) as f32
}

/// One channel's bits for clear `values`.
fn channel_bits(values: Values, (c, bits, kind): Channel) -> u64 {
    let m = mask(bits);
    match values {
        // The low bits, whatever the channel holds.
        Values::Uint(v) => u64::from(v[c]) & m,
        Values::Float(v) => {
            let f = v[c];
            match kind {
                Kind::Unorm => {
                    let f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
                    (f64::from(f) * m as f64).round_ties_even() as u64
                }
                Kind::Snorm => {
                    let f = if f.is_nan() { 0.0 } else { f.clamp(-1.0, 1.0) };
                    let max = (m >> 1) as f64;
                    ((f64::from(f) * max).round_ties_even() as i64 as u64) & m
                }
                Kind::Float if bits == 32 => u64::from(f.to_bits()),
                Kind::Float => small_float(f, 10, true),
                Kind::UFloat => small_float(f, bits - 5, false),
                Kind::Uint => (f as u64).min(m),
                Kind::Sint => {
                    let half = (m >> 1) as i64;
                    ((f as i64).clamp(-half - 1, half) as u64) & m
                }
            }
        }
    }
}

/// The texel `values` clear an unordered access view of `format` to, as
/// bytes; `None` for a format no such view has.
pub fn encode(format: vk::Format, values: Values) -> Option<Vec<u8>> {
    let channels = channels(format)?;
    let total: u32 = channels.iter().map(|c| c.1).sum();
    let mut out = vec![0u8; (total / 8) as usize];
    let mut at = 0u32;
    for ch in channels {
        let mut v = channel_bits(values, ch);
        let mut bit = at;
        // Bit by byte, lowest first.
        let mut left = ch.1;
        while left > 0 {
            let byte = (bit / 8) as usize;
            let shift = bit % 8;
            let take = (8 - shift).min(left);
            out[byte] |= ((v & mask(take)) as u8) << shift;
            v >>= take;
            bit += take;
            left -= take;
        }
        at += ch.1;
    }
    Some(out)
}

/// The clear value an image of `format` takes for the texel `bytes`: the
/// channels' bits read as the format reads them. `None` for a format no
/// unordered access view has.
pub fn decode(format: vk::Format, bytes: &[u8]) -> Option<vk::ClearColorValue> {
    let channels = channels(format)?;
    let mut at = 0u32;
    let mut floats = [0f32; 4];
    let mut ints = [0u32; 4];
    let mut integer = false;
    for (c, bits, kind) in channels {
        let mut v = 0u64;
        for i in 0..bits {
            let b = at + i;
            v |= u64::from(bytes.get((b / 8) as usize)? >> (b % 8) & 1) << i;
        }
        at += bits;
        let m = mask(bits);
        let sext = |v: u64| -> i64 {
            if v >> (bits - 1) & 1 == 1 {
                (v | !m) as i64
            } else {
                v as i64
            }
        };
        match kind {
            Kind::Uint => {
                integer = true;
                ints[c] = v as u32;
            }
            Kind::Sint => {
                integer = true;
                ints[c] = sext(v) as i32 as u32;
            }
            Kind::Unorm => floats[c] = (v as f64 / m as f64) as f32,
            Kind::Snorm => floats[c] = (sext(v) as f64 / (m >> 1) as f64).max(-1.0) as f32,
            Kind::Float if bits == 32 => floats[c] = f32::from_bits(v as u32),
            Kind::Float => floats[c] = small_float_value(v, 10, true),
            Kind::UFloat => floats[c] = small_float_value(v, bits - 5, false),
        }
    }
    Some(if integer {
        vk::ClearColorValue { uint32: ints }
    } else {
        vk::ClearColorValue { float32: floats }
    })
}

/// [`decode`]'s value, where a clear of an image of `format` to it
/// writes `bytes` again (as [`encode`] converts, which is Vulkan's
/// conversion of a clear value): not a float channel's NaN, whose payload
/// a conversion may not keep, nor an snorm channel's least, which reads
/// as -1 and is written back as the one above it.
fn exact(format: vk::Format, bytes: &[u8]) -> Option<vk::ClearColorValue> {
    let value = decode(format, bytes)?;
    let integer = channels(format)?
        .iter()
        .any(|c| matches!(c.2, Kind::Uint | Kind::Sint));
    let again = if integer {
        // SAFETY: an integer format's clear value.
        Values::Uint(unsafe { value.uint32 })
    } else {
        // SAFETY: a float format's clear value.
        Values::Float(unsafe { value.float32 })
    };
    (encode(format, again)? == bytes).then_some(value)
}

/// The resource of a clear, as this device's.
fn ours<'a>(r: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = r.as_ref()?.cast_object_ref::<Resource>().ok()?;
    Some(&**r)
}

/// The rectangles `n` of `rects` point at, `None` for none (the whole).
fn rects_of<'a>(n: u32, rects: *const RECT) -> Option<&'a [RECT]> {
    // SAFETY: the caller passes `n` rects or null.
    (n > 0 && !rects.is_null()).then(|| unsafe { std::slice::from_raw_parts(rects, n as usize) })
}

impl List {
    fn clear_failed(&self, why: &str) {
        tracing::error!(
            why,
            "d3d12 on vulkan: a clear of an unordered access view dropped"
        );
        self.fail(windows::Win32::Foundation::E_INVALIDARG);
    }

    /// `ClearUnorderedAccessViewUint` and `ClearUnorderedAccessViewFloat`:
    /// the view at `cpu` (D3D12 reads the view from the CPU handle; the
    /// GPU handle names the same in the heap set) of `resource`.
    pub(crate) fn clear_unordered_access_view(
        &self,
        cpu: &D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: Ref<ID3D12Resource>,
        values: Values,
        n: u32,
        rects: *const RECT,
    ) {
        let Some((slots, slot)) = self.device.textures.slot(cpu) else {
            return self.clear_failed("a handle of no heap");
        };
        let Some(resource) = ours(&resource) else {
            return self.clear_failed("no resource of this device");
        };
        let rects = rects_of(n, rects);
        match slots.get(slot) {
            Some(Desc::Buffer { format, viewed, .. }) => {
                self.clear_buffer(resource, format, viewed, values, rects)
            }
            Some(Desc::Image { image, view, .. }) => {
                let key = image
                    .views
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .find(|&(_, &v)| v == view)
                    .map(|(k, _)| *k);
                match key {
                    Some(key) => self.clear_image(&image, key, values, rects),
                    None => self.clear_failed("a view its image does not know"),
                }
            }
            // A null view: nothing to clear.
            Some(Desc::Null(_)) => {}
            _ => self.clear_failed("no unordered access view at the handle"),
        }
    }

    /// A buffer view's clear: of its viewed bytes, or of the element
    /// ranges of `rects`.
    fn clear_buffer(
        &self,
        resource: &Resource,
        format: vk::Format,
        (offset, size): (u64, u64),
        values: Values,
        rects: Option<&[RECT]>,
    ) {
        let texel = if format == vk::Format::UNDEFINED {
            // Raw and structured: the first value in every dword.
            let first = match values {
                Values::Uint(v) => v[0],
                Values::Float(v) => v[0].to_bits(),
            };
            first.to_le_bytes().to_vec()
        } else {
            match encode(format, values) {
                Some(t) => t,
                None => return self.clear_failed("a typed buffer view of a format not cleared"),
            }
        };
        let element = texel.len() as u64;
        let ranges: Vec<(u64, u64)> = match rects {
            None => vec![(offset, size)],
            Some(rects) => rects
                .iter()
                .filter_map(|r| {
                    let first = u64::from(r.left.max(0) as u32) * element;
                    let end = (u64::from(r.right.max(0) as u32) * element).min(size);
                    (end > first).then(|| (offset + first, end - first))
                })
                .collect(),
        };
        let buffer = resource.buffer;
        if buffer == vk::Buffer::null() {
            return self.clear_failed("a buffer view of a texture");
        }
        // A dword the texel repeats in, where it does.
        let dword = match texel.len() {
            4 => Some(u32::from_le_bytes(texel[..4].try_into().unwrap())),
            2 => Some(u32::from(u16::from_le_bytes([texel[0], texel[1]])) * 0x0001_0001),
            1 => Some(u32::from(texel[0]) * 0x0101_0101),
            _ => None,
        };
        let core = self.device.core.clone();
        self.record(End::Copy, |device, command, pool| {
            for (start, bytes) in ranges {
                if let Some(d) = dword
                    && start % 4 == 0
                    && bytes % 4 == 0
                {
                    // SAFETY: recording outside a rendering scope; the range
                    // lies in the buffer (the view's), on dwords.
                    unsafe { device.cmd_fill_buffer(command, buffer, start, bytes, d) };
                    continue;
                }
                // The texel repeated, copied in pieces.
                let piece = bytes.min((64 << 10) / element * element).max(element);
                let mut transient = pool.transient.lock().unwrap_or_else(|e| e.into_inner());
                let Ok((ptr, _, src, at)) = transient.take_in(&core, piece) else {
                    continue;
                };
                drop(transient);
                // SAFETY: `piece` bytes the CPU writes, the allocator's
                // until it is reset.
                let dst = unsafe { std::slice::from_raw_parts_mut(ptr, piece as usize) };
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = texel[i % texel.len()];
                }
                let regions: Vec<vk::BufferCopy> = (0..bytes.div_ceil(piece))
                    .map(|i| vk::BufferCopy {
                        src_offset: at,
                        dst_offset: start + i * piece,
                        size: piece.min(bytes - i * piece),
                    })
                    .collect();
                // SAFETY: recording outside a rendering scope; both ranges
                // lie in their buffers.
                unsafe { device.cmd_copy_buffer(command, src, buffer, &regions) };
            }
        });
    }

    /// A texture view's clear: each subresource it sees whole by
    /// `vkCmdClearColorImage`, or `rects` of them (and a 3D view of some
    /// depth slices) by copies of the texel.
    fn clear_image(
        &self,
        image: &Arc<Image>,
        key: ImageViewKey,
        values: Values,
        rects: Option<&[RECT]>,
    ) {
        let format = vk::Format::from_raw(key.format);
        let Some(texel) = encode(format, values) else {
            return self.clear_failed("a texture view of a format not cleared");
        };
        let mip = key.base_mip;
        let extent = image.mip_extent(mip);
        let three_d = image.ty == vk::ImageType::TYPE_3D;
        let (first_slice, slices) = if three_d {
            match key.slices {
                (0, vk::REMAINING_3D_SLICES_EXT) => (0, extent.depth),
                (f, c) => (f, c),
            }
        } else {
            (0, 1)
        };
        let layers = if three_d {
            (0, 1)
        } else {
            (key.base_layer, key.layers)
        };
        let units: Vec<u32> = (layers.0..layers.0 + layers.1)
            .map(|l| image.unit_of(mip, l, 0))
            .collect();
        let whole = rects.is_none() && (first_slice, slices) == (0, extent.depth);
        // An image format the table has not, or bits a clear value does
        // not give back (a NaN's payload, the snorm least): copies of the
        // texel.
        let clear_value = whole.then(|| exact(image.format, &texel)).flatten();
        // The rectangles inside the mip, the whole of it for none.
        let areas: Vec<vk::Rect2D> = match rects {
            None => vec![vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: extent.width,
                    height: extent.height,
                },
            }],
            Some(rects) => rects
                .iter()
                .filter_map(|r| {
                    let left = r.left.max(0) as u32;
                    let top = r.top.max(0) as u32;
                    let right = (r.right.max(0) as u32).min(extent.width);
                    let bottom = (r.bottom.max(0) as u32).min(extent.height);
                    (right > left && bottom > top).then(|| vk::Rect2D {
                        offset: vk::Offset2D {
                            x: left as i32,
                            y: top as i32,
                        },
                        extent: vk::Extent2D {
                            width: right - left,
                            height: bottom - top,
                        },
                    })
                })
                .collect(),
        };
        let image = image.clone();
        let core = self.device.core.clone();
        let texel_bytes = texel.len() as u64;
        self.with_textures(End::Clear, |device, command, pool, t| {
            let (l, before, after) = t.tracker.ensure(&image, &units, Use::CopyDest);
            layout::record_moves(device, command, &image, &before);
            if let Some(value) = clear_value {
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip,
                    level_count: 1,
                    base_array_layer: layers.0,
                    layer_count: layers.1,
                };
                // SAFETY: recording outside a rendering scope; the image is
                // live, in `l` (a transfer destination layout), the range
                // inside it.
                unsafe { device.cmd_clear_color_image(command, image.raw, l, &value, &[range]) };
            } else {
                for area in &areas {
                    let row = u64::from(area.extent.width) * texel_bytes;
                    // Rows of the texel, as many as fit in 256 KiB (one at
                    // least), copied band by band.
                    let band = ((256 << 10) / row.max(1)).clamp(1, u64::from(area.extent.height));
                    let bytes = row * band;
                    let mut transient = pool.transient.lock().unwrap_or_else(|e| e.into_inner());
                    let Ok((ptr, _, src, at)) = transient.take_in(&core, bytes) else {
                        continue;
                    };
                    drop(transient);
                    // SAFETY: `bytes` the CPU writes, the allocator's until
                    // it is reset.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr, bytes as usize) };
                    for (i, b) in dst.iter_mut().enumerate() {
                        *b = texel[i % texel.len()];
                    }
                    let mut regions = Vec::new();
                    for layer in layers.0..layers.0 + layers.1 {
                        for z in first_slice..first_slice + slices {
                            let mut y = 0;
                            while y < area.extent.height {
                                let h = (band as u32).min(area.extent.height - y);
                                regions.push(vk::BufferImageCopy {
                                    buffer_offset: at,
                                    buffer_row_length: area.extent.width,
                                    buffer_image_height: h,
                                    image_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        mip_level: mip,
                                        base_array_layer: layer,
                                        layer_count: 1,
                                    },
                                    image_offset: vk::Offset3D {
                                        x: area.offset.x,
                                        y: area.offset.y + y as i32,
                                        z: z as i32,
                                    },
                                    image_extent: vk::Extent3D {
                                        width: area.extent.width,
                                        height: h,
                                        depth: 1,
                                    },
                                });
                                y += h;
                            }
                        }
                    }
                    // SAFETY: recording outside a rendering scope; the image
                    // is in `l`, each region inside it, the buffer holds a
                    // band.
                    unsafe {
                        device.cmd_copy_buffer_to_image(command, src, image.raw, l, &regions)
                    };
                }
            }
            layout::record_moves(device, command, &image, &after);
            t.tracker.wrote(&image, &units, &after);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uint_clear_copies_each_value_s_low_bits_into_its_channel() {
        let v = Values::Uint([0x1ff, 0x80, 0x7f, 0xffff_ffff]);
        assert_eq!(
            encode(vk::Format::R8G8B8A8_UNORM, v),
            Some(vec![0xff, 0x80, 0x7f, 0xff])
        );
        assert_eq!(
            encode(vk::Format::B8G8R8A8_UNORM, v),
            Some(vec![0x7f, 0x80, 0xff, 0xff])
        );
        assert_eq!(
            encode(
                vk::Format::R16G16_SFLOAT,
                Values::Uint([0x3c00, 0x1_c000, 0, 0])
            ),
            Some(vec![0x00, 0x3c, 0x00, 0xc0])
        );
        // 10, 10, 10, 2 bits.
        let packed = encode(
            vk::Format::A2B10G10R10_UINT_PACK32,
            Values::Uint([0x3ff, 1, 2, 3]),
        )
        .unwrap();
        assert_eq!(
            u32::from_le_bytes(packed.try_into().unwrap()),
            0x3ff | 1 << 10 | 2 << 20 | 3 << 30
        );
    }

    #[test]
    fn a_float_clear_converts_each_value_as_a_shader_s_write_would() {
        let v = Values::Float([1.0, 0.5, -1.0, 2.0]);
        assert_eq!(
            encode(vk::Format::R8G8B8A8_UNORM, v),
            Some(vec![255, 128, 0, 255])
        );
        assert_eq!(
            encode(vk::Format::R8G8B8A8_SNORM, v),
            Some(vec![127, 64, 0x81, 127])
        );
        assert_eq!(
            encode(vk::Format::R16G16B16A16_SFLOAT, v),
            Some(vec![0x00, 0x3c, 0x00, 0x38, 0x00, 0xbc, 0x00, 0x40])
        );
        // 11, 11 and 10 bits of unsigned float: 1.0 is the exponent's bias.
        let p = u32::from_le_bytes(
            encode(
                vk::Format::B10G11R11_UFLOAT_PACK32,
                Values::Float([1.0, 0.5, -3.0, 0.0]),
            )
            .unwrap()
            .try_into()
            .unwrap(),
        );
        assert_eq!(p & 0x7ff, 15 << 6);
        assert_eq!(p >> 11 & 0x7ff, 14 << 6);
        assert_eq!(p >> 22, 0);
    }

    #[test]
    fn small_floats_round_to_even_and_read_back_as_written() {
        for bits in [
            0u64, 1, 0x3ff, 0x400, 0x3c00, 0x7bff, 0x7c00, 0x8001, 0xfbff,
        ] {
            let f = small_float_value(bits, 10, true);
            assert_eq!(small_float(f, 10, true), bits, "{bits:#x}");
        }
        // Halfway between 1 and the next half float: to even (1).
        assert_eq!(small_float(1.0 + 2f32.powi(-11), 10, true), 0x3c00);
        assert_eq!(small_float(65520.0, 10, true), 0x7c00);
        assert_eq!(small_float(1e-8, 10, true), 0);
    }

    #[test]
    fn a_clear_value_is_taken_only_where_it_writes_the_bits_again() {
        // A half NaN with a payload, the snorm least: not given back.
        assert!(exact(vk::Format::R16_SFLOAT, &[0xfe, 0xff]).is_none());
        assert!(exact(vk::Format::R8_SNORM, &[0x80]).is_none());
        assert!(exact(vk::Format::R8_SNORM, &[0x81]).is_some());
        assert!(exact(vk::Format::R16_SFLOAT, &[0x00, 0x3c]).is_some());
        assert!(exact(vk::Format::R32_UINT, &[0xff, 0xff, 0xff, 0x7f]).is_some());
    }

    #[test]
    fn a_texel_decodes_to_the_clear_value_of_the_image_s_format() {
        let bits = encode(vk::Format::R32_SFLOAT, Values::Float([1.5, 0.0, 0.0, 0.0])).unwrap();
        // The image of a typeless family made as `R32_UINT`: the float's bits.
        let v = decode(vk::Format::R32_UINT, &bits).unwrap();
        // SAFETY: an integer format's clear value.
        assert_eq!(unsafe { v.uint32[0] }, 1.5f32.to_bits());
        let v = decode(vk::Format::R8G8B8A8_UNORM, &[255, 0, 51, 128]).unwrap();
        // SAFETY: a normalised format's clear value.
        let f = unsafe { v.float32 };
        assert_eq!(f[0], 1.0);
        assert_eq!(f[2], 0.2);
        let v = decode(vk::Format::R8_SINT, &[0xfe]).unwrap();
        // SAFETY: as above.
        assert_eq!(unsafe { v.int32[0] }, -2);
    }
}
