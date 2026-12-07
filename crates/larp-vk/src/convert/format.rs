//! `DXGI_FORMAT` read into Vulkan's formats.
//!
//! Every number D3D12 accepts for a resource, a view, a vertex input or an
//! index buffer has an answer here ([`info`]): the Vulkan format, the
//! block and its bytes (what copies and footprints count in), the aspects
//! a view in it reads, the swizzle that makes it read as D3D12 reads it,
//! and how a shader takes its texels ([`Sample`]). Formats without an exact
//! Vulkan equivalent are either read exactly through a swizzle
//! ([`Support::Swizzled`]) or refused with the reason
//! ([`Support::Refused`]); the layout of a refused format is still given
//! where D3D12 defines one, so footprints of it can be counted.
//!
//! D3D12 groups formats in families under a typeless format: a resource of
//! a typeless format (or one made castable to other formats, which
//! `larp-gpu` does under relaxed format casting, `D3D12_OPTIONS12`) is
//! viewed in any member. Vulkan says the same with
//! `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` and a format list ([`image`]),
//! within one compatibility class. A depth format is a class of its own in
//! Vulkan, so a depth image is never mutable: its views name the image's
//! format and the aspect they read ([`view`]).
//!
//! The numbers are the PC's. The console's own (116 and 117, 10-bit float
//! colour; 118 to 120, 16-bit depth with stencil; and its meanings of 189
//! to 191) never reach a host: `larp-gpu` stands PC formats in for them
//! (`resource::pc_format`, `resource::target_format`) before it creates
//! anything. 116 to 120 are refused here; 189 to 191 are read as the PC's
//! formats of those numbers.

use anyhow::{Result, bail, ensure};
use ash::vk;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::debug_struct;

/// How a shader takes the texels of a view in a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sample {
    /// Floats: float, normalised, sRGB and depth formats.
    Float,
    /// Unsigned integers (the stencil planes among them).
    Uint,
    /// Signed integers.
    Sint,
    /// A typeless format: no view is made in it.
    Typeless,
}

/// What a format's values are, finer than [`Sample`]: normalised values
/// read as floats too, but a shader that converts or writes them needs to
/// know they are fixed-point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Numeric {
    Float,
    /// Unsigned normalised, sRGB and UNORM depth among them.
    Unorm,
    Snorm,
    Uint,
    Sint,
    Typeless,
    /// A refused format or no format.
    None,
}

/// How exactly Vulkan has a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Support {
    /// The Vulkan format holds the same bits and reads as D3D12 reads them.
    Exact,
    /// Read exactly through [`Info::swizzle`]; a shader that writes the
    /// format (a render target, an unordered access view) must have its
    /// outputs reordered by the caller, since writes are not swizzled.
    Swizzled,
    /// No Vulkan format holds it: the reason.
    Refused(&'static str),
}

/// What a `DXGI_FORMAT` is on Vulkan.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Info {
    /// The DXGI number.
    pub dxgi: u32,
    /// The Vulkan format: of an image or buffer view in this format, and for
    /// a typeless format the member an image of it is made in (unless it
    /// is a depth image, [`image`]). `UNDEFINED` where refused.
    pub vk: vk::Format,
    /// The block in texels (4 by 4 for block-compressed formats, 2 by 1
    /// for the packed 4:2:2 ones, 8 by 1 for `R1_UNORM`).
    pub block_width: u32,
    pub block_height: u32,
    /// The bytes of a block, as D3D12 counts them for the whole format (a
    /// depth-stencil format's planes are counted apart in
    /// [`plane_bytes`]). 0 for planar video formats and numbers that are no
    /// format.
    pub block_bytes: u32,
    pub sample: Sample,
    /// What a view in this format reads: `COLOR`, or the planes of a depth
    /// format (both for the depth-stencil view format and the typeless one,
    /// one for the formats that read a plane, such as
    /// `R24_UNORM_X8_TYPELESS` and `X24_TYPELESS_G8_UINT`).
    pub aspects: vk::ImageAspectFlags,
    /// The view's component mapping, red, green, blue, alpha.
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub support: Support,
}

debug_struct!(Info { dxgi, block_width, block_height, block_bytes, sample, support; vk, aspects, swizzle });

impl Info {
    /// Whether an image or view can be made in the format.
    pub fn supported(&self) -> bool {
        !matches!(self.support, Support::Refused(_))
    }

    /// What the format's values are.
    pub fn numeric(&self) -> Numeric {
        if !self.supported() {
            return Numeric::None;
        }
        match self.dxgi {
            13 | 31 | 37 | 51 | 58 | 63 | 81 | 84 => Numeric::Snorm,
            2 | 6 | 10 | 16 | 20 | 21 | 26 | 34 | 40 | 41 | 54 | 67 | 95 | 96 => Numeric::Float,
            _ => match self.sample {
                Sample::Uint => Numeric::Uint,
                Sample::Sint => Numeric::Sint,
                Sample::Typeless => Numeric::Typeless,
                Sample::Float => Numeric::Unorm,
            },
        }
    }

    /// Whether the format is block-compressed.
    pub fn compressed(&self) -> bool {
        matches!(self.dxgi, 70..=84 | 94..=99)
    }

    /// Whether the format is a depth or stencil format (or a view of one
    /// of their planes).
    pub fn depth_stencil(&self) -> bool {
        self.aspects
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
    }
}

const ID: vk::ComponentSwizzle = vk::ComponentSwizzle::IDENTITY;
const IDENTITY: [vk::ComponentSwizzle; 4] = [ID; 4];
const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;

/// What `format` is on Vulkan. Total: a number that is no format is
/// refused.
pub fn info(format: DXGI_FORMAT) -> Info {
    row(format.0 as u32, alpha8())
}

/// Whether DXGI's `A8_UNORM` is Vulkan's `A8_UNORM_KHR` in this process:
/// 0 not decided yet, 1 it is, 2 it is red read as alpha.
static ALPHA8: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Says whether the devices of this process have `VK_FORMAT_A8_UNORM_KHR`
/// for every use D3D12 puts `A8_UNORM` to ([`crate::Caps::alpha8`]); the
/// first device made decides, as every format answer of the process must
/// agree with the images and pipelines made by it. Without it `A8_UNORM`
/// is `R8_UNORM` read through a swizzle, which reads as D3D12 reads but
/// takes a render target's red output where D3D12 takes its alpha (the
/// mask a title draws into such a target comes out as its red channel,
/// usually zero).
pub fn use_alpha8(exact: bool) {
    use std::sync::atomic::Ordering;
    let want = if exact { 1 } else { 2 };
    match ALPHA8.compare_exchange(0, want, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {}
        Err(now) if now != want => tracing::warn!(
            exact,
            "vulkan: A8_UNORM: a device that differs from the first one made; it keeps the first's choice"
        ),
        Err(_) => {}
    }
}

fn alpha8() -> bool {
    ALPHA8.load(std::sync::atomic::Ordering::Acquire) == 1
}

fn row(f: u32, alpha8: bool) -> Info {
    use Sample::{Float, Sint, Typeless, Uint};
    use vk::Format as F;
    let colour = |vk, bytes, sample| Info {
        dxgi: f,
        vk,
        block_width: 1,
        block_height: 1,
        block_bytes: bytes,
        sample,
        aspects: COLOR,
        swizzle: IDENTITY,
        support: Support::Exact,
    };
    let block = |vk, bytes, sample| Info {
        block_width: 4,
        block_height: 4,
        ..colour(vk, bytes, sample)
    };
    let depth = |vk, bytes, aspects, sample| Info {
        aspects,
        ..colour(vk, bytes, sample)
    };
    let swizzled = |vk, bytes, swizzle| Info {
        swizzle,
        support: Support::Swizzled,
        ..colour(vk, bytes, Float)
    };
    let refused = |width, bytes, why| Info {
        block_width: width,
        support: Support::Refused(why),
        ..colour(F::UNDEFINED, bytes, Float)
    };
    const VIDEO: &str = "a video format: the host has no video path";
    match f {
        1 => colour(F::R32G32B32A32_SFLOAT, 16, Typeless),
        2 => colour(F::R32G32B32A32_SFLOAT, 16, Float),
        3 => colour(F::R32G32B32A32_UINT, 16, Uint),
        4 => colour(F::R32G32B32A32_SINT, 16, Sint),
        5 => colour(F::R32G32B32_SFLOAT, 12, Typeless),
        6 => colour(F::R32G32B32_SFLOAT, 12, Float),
        7 => colour(F::R32G32B32_UINT, 12, Uint),
        8 => colour(F::R32G32B32_SINT, 12, Sint),
        9 => colour(F::R16G16B16A16_SFLOAT, 8, Typeless),
        10 => colour(F::R16G16B16A16_SFLOAT, 8, Float),
        11 => colour(F::R16G16B16A16_UNORM, 8, Float),
        12 => colour(F::R16G16B16A16_UINT, 8, Uint),
        13 => colour(F::R16G16B16A16_SNORM, 8, Float),
        14 => colour(F::R16G16B16A16_SINT, 8, Sint),
        15 => colour(F::R32G32_SFLOAT, 8, Typeless),
        16 => colour(F::R32G32_SFLOAT, 8, Float),
        17 => colour(F::R32G32_UINT, 8, Uint),
        18 => colour(F::R32G32_SINT, 8, Sint),
        19 => depth(F::D32_SFLOAT_S8_UINT, 8, DEPTH | STENCIL, Typeless),
        20 => depth(F::D32_SFLOAT_S8_UINT, 8, DEPTH | STENCIL, Float),
        21 => depth(F::D32_SFLOAT_S8_UINT, 8, DEPTH, Float),
        22 => depth(F::D32_SFLOAT_S8_UINT, 8, STENCIL, Uint),
        // DXGI names channels from the least significant bit, Vulkan's
        // packed formats from the most: R10G10B10A2 is A2B10G10R10.
        23 => colour(F::A2B10G10R10_UNORM_PACK32, 4, Typeless),
        24 => colour(F::A2B10G10R10_UNORM_PACK32, 4, Float),
        25 => colour(F::A2B10G10R10_UINT_PACK32, 4, Uint),
        26 => colour(F::B10G11R11_UFLOAT_PACK32, 4, Float),
        27 => colour(F::R8G8B8A8_UNORM, 4, Typeless),
        28 => colour(F::R8G8B8A8_UNORM, 4, Float),
        29 => colour(F::R8G8B8A8_SRGB, 4, Float),
        30 => colour(F::R8G8B8A8_UINT, 4, Uint),
        31 => colour(F::R8G8B8A8_SNORM, 4, Float),
        32 => colour(F::R8G8B8A8_SINT, 4, Sint),
        33 => colour(F::R16G16_SFLOAT, 4, Typeless),
        34 => colour(F::R16G16_SFLOAT, 4, Float),
        35 => colour(F::R16G16_UNORM, 4, Float),
        36 => colour(F::R16G16_UINT, 4, Uint),
        37 => colour(F::R16G16_SNORM, 4, Float),
        38 => colour(F::R16G16_SINT, 4, Sint),
        39 => colour(F::R32_SFLOAT, 4, Typeless),
        40 => depth(F::D32_SFLOAT, 4, DEPTH, Float),
        41 => colour(F::R32_SFLOAT, 4, Float),
        42 => colour(F::R32_UINT, 4, Uint),
        43 => colour(F::R32_SINT, 4, Sint),
        44 => depth(F::D24_UNORM_S8_UINT, 4, DEPTH | STENCIL, Typeless),
        45 => depth(F::D24_UNORM_S8_UINT, 4, DEPTH | STENCIL, Float),
        46 => depth(F::D24_UNORM_S8_UINT, 4, DEPTH, Float),
        47 => depth(F::D24_UNORM_S8_UINT, 4, STENCIL, Uint),
        48 => colour(F::R8G8_UNORM, 2, Typeless),
        49 => colour(F::R8G8_UNORM, 2, Float),
        50 => colour(F::R8G8_UINT, 2, Uint),
        51 => colour(F::R8G8_SNORM, 2, Float),
        52 => colour(F::R8G8_SINT, 2, Sint),
        53 => colour(F::R16_SFLOAT, 2, Typeless),
        54 => colour(F::R16_SFLOAT, 2, Float),
        55 => depth(F::D16_UNORM, 2, DEPTH, Float),
        56 => colour(F::R16_UNORM, 2, Float),
        57 => colour(F::R16_UINT, 2, Uint),
        58 => colour(F::R16_SNORM, 2, Float),
        59 => colour(F::R16_SINT, 2, Sint),
        60 => colour(F::R8_UNORM, 1, Typeless),
        61 => colour(F::R8_UNORM, 1, Float),
        62 => colour(F::R8_UINT, 1, Uint),
        63 => colour(F::R8_SNORM, 1, Float),
        64 => colour(F::R8_SINT, 1, Sint),
        // `VK_FORMAT_A8_UNORM_KHR` (`VK_KHR_maintenance5`) is exact but
        // optional ([`use_alpha8`]); red read as alpha reads the same
        // texels, but is written from a shader's red output.
        65 if alpha8 => colour(F::A8_UNORM_KHR, 1, Float),
        65 => swizzled(
            F::R8_UNORM,
            1,
            [
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::R,
            ],
        ),
        66 => refused(8, 1, "R1_UNORM: one bit a texel, no Vulkan format"),
        67 => colour(F::E5B9G9R9_UFLOAT_PACK32, 4, Float),
        // Vulkan's 4:2:2 formats need a sampler Y'CbCr conversion for any
        // view (the specification's table of formats requiring it), which
        // D3D12's plain views of these have no place for.
        68 | 69 => refused(
            2,
            4,
            "packed 4:2:2: Vulkan reads it only through Y'CbCr conversion",
        ),
        70 => block(F::BC1_RGBA_UNORM_BLOCK, 8, Typeless),
        // D3D12's BC1 always has its one bit of alpha.
        71 => block(F::BC1_RGBA_UNORM_BLOCK, 8, Float),
        72 => block(F::BC1_RGBA_SRGB_BLOCK, 8, Float),
        73 => block(F::BC2_UNORM_BLOCK, 16, Typeless),
        74 => block(F::BC2_UNORM_BLOCK, 16, Float),
        75 => block(F::BC2_SRGB_BLOCK, 16, Float),
        76 => block(F::BC3_UNORM_BLOCK, 16, Typeless),
        77 => block(F::BC3_UNORM_BLOCK, 16, Float),
        78 => block(F::BC3_SRGB_BLOCK, 16, Float),
        79 => block(F::BC4_UNORM_BLOCK, 8, Typeless),
        80 => block(F::BC4_UNORM_BLOCK, 8, Float),
        81 => block(F::BC4_SNORM_BLOCK, 8, Float),
        82 => block(F::BC5_UNORM_BLOCK, 16, Typeless),
        83 => block(F::BC5_UNORM_BLOCK, 16, Float),
        84 => block(F::BC5_SNORM_BLOCK, 16, Float),
        // B in the low bits, as Vulkan's R5G6B5 (named from the top).
        85 => colour(F::R5G6B5_UNORM_PACK16, 2, Float),
        86 => colour(F::A1R5G5B5_UNORM_PACK16, 2, Float),
        87 => colour(F::B8G8R8A8_UNORM, 4, Float),
        // D3D12 reads the unused byte as 1. Blending with the target's
        // alpha reads the stored byte on Vulkan: a caller with such a
        // target turns DEST_ALPHA factors into ONE.
        88 => swizzled(
            F::B8G8R8A8_UNORM,
            4,
            [ID, ID, ID, vk::ComponentSwizzle::ONE],
        ),
        89 => refused(
            1,
            4,
            "R10G10B10_XR_BIAS_A2_UNORM: a scan-out format, no Vulkan format",
        ),
        90 => colour(F::B8G8R8A8_UNORM, 4, Typeless),
        91 => colour(F::B8G8R8A8_SRGB, 4, Float),
        92 => colour(F::B8G8R8A8_UNORM, 4, Typeless),
        93 => swizzled(F::B8G8R8A8_SRGB, 4, [ID, ID, ID, vk::ComponentSwizzle::ONE]),
        94 => block(F::BC6H_UFLOAT_BLOCK, 16, Typeless),
        95 => block(F::BC6H_UFLOAT_BLOCK, 16, Float),
        96 => block(F::BC6H_SFLOAT_BLOCK, 16, Float),
        97 => block(F::BC7_UNORM_BLOCK, 16, Typeless),
        98 => block(F::BC7_UNORM_BLOCK, 16, Float),
        99 => block(F::BC7_SRGB_BLOCK, 16, Float),
        // Packed video formats keep their layout; planar ones have none
        // of one block.
        100 | 101 => refused(1, 4, VIDEO),
        102 => refused(1, 8, VIDEO),
        107 => refused(2, 4, VIDEO),
        108 | 109 => refused(2, 8, VIDEO),
        111..=113 => refused(1, 1, VIDEO),
        114 => refused(1, 2, VIDEO),
        103..=106 | 110 | 130..=132 => refused(1, 0, VIDEO),
        // B4G4R4A4 is Vulkan's A4R4G4B4 (core in 1.3, sampled support
        // required there).
        115 => colour(F::A4R4G4B4_UNORM_PACK16, 2, Float),
        116 | 117 => refused(
            1,
            4,
            "the console's 10-bit float colour: no PC format, `larp-gpu` stands one in",
        ),
        118..=120 => refused(
            1,
            0,
            "the console's 16-bit depth with stencil: `larp-gpu` stands D24_UNORM_S8_UINT in",
        ),
        189 | 190 => refused(1, 0, "sampler feedback: an opaque format of the driver's"),
        // A in the low bits: Vulkan's R4G4B4A4.
        191 => colour(F::R4G4B4A4_UNORM_PACK16, 2, Float),
        0 => refused(1, 0, "DXGI_FORMAT_UNKNOWN"),
        _ => refused(1, 0, "not a DXGI format"),
    }
}

/// The typeless families, each with its typed members.
const FAMILIES: [(u32, &[u32]); 20] = [
    (1, &[2, 3, 4]),
    (5, &[6, 7, 8]),
    (9, &[10, 11, 12, 13, 14]),
    (15, &[16, 17, 18]),
    (19, &[20, 21, 22]),
    (23, &[24, 25]),
    (27, &[28, 29, 30, 31, 32]),
    (33, &[34, 35, 36, 37, 38]),
    (39, &[40, 41, 42, 43]),
    (44, &[45, 46, 47]),
    (48, &[49, 50, 51, 52]),
    (53, &[54, 55, 56, 57, 58, 59]),
    (60, &[61, 62, 63, 64]),
    (70, &[71, 72]),
    (73, &[74, 75]),
    (76, &[77, 78]),
    (79, &[80, 81]),
    (82, &[83, 84]),
    (90, &[87, 91]),
    (92, &[88, 93]),
];
const FAMILIES_BC: [(u32, &[u32]); 2] = [(94, &[95, 96]), (97, &[98, 99])];

fn families() -> impl Iterator<Item = (u32, &'static [u32])> {
    FAMILIES.into_iter().chain(FAMILIES_BC)
}

/// The typeless format of `format`'s family (itself for a typeless one),
/// `None` for a format that is in none (`R11G11B10_FLOAT`, `A8_UNORM`,
/// `R9G9B9E5_SHAREDEXP`, the 16-bit BGR formats among others).
pub fn family(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    let f = format.0 as u32;
    families()
        .find(|(t, members)| *t == f || members.contains(&f))
        .map(|(t, _)| DXGI_FORMAT(t as i32))
}

/// The typed members of `format`'s family, empty where it has none.
pub fn members(format: DXGI_FORMAT) -> Vec<DXGI_FORMAT> {
    let Some(t) = family(format) else {
        return Vec::new();
    };
    families()
        .find(|(f, _)| *f == t.0 as u32)
        .map(|(_, m)| m.iter().map(|&f| DXGI_FORMAT(f as i32)).collect())
        .unwrap_or_default()
}

/// The sRGB format of a linear one and the linear format of an sRGB one.
pub fn srgb_pair(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    const PAIRS: [(i32, i32); 7] = [
        (28, 29),
        (71, 72),
        (74, 75),
        (77, 78),
        (87, 91),
        (88, 93),
        (98, 99),
    ];
    PAIRS.iter().find_map(|&(linear, srgb)| match format.0 {
        f if f == linear => Some(DXGI_FORMAT(srgb)),
        f if f == srgb => Some(DXGI_FORMAT(linear)),
        _ => None,
    })
}

/// The planes D3D12 counts in a resource of `format`: 2 for the depth
/// formats with stencil (plane 0 depth, plane 1 stencil), 1 otherwise.
/// (D3D12's planar video formats have more; they are refused here.)
pub fn plane_count(format: DXGI_FORMAT) -> u32 {
    match format.0 {
        19..=22 | 44..=47 => 2,
        _ => 1,
    }
}

/// The Vulkan aspect of D3D12's plane `plane` of a resource of `format`
/// (a copy's or a view's `PlaneSlice`), made as a depth image where
/// `depth` (a depth format, or a typeless one with a depth member made
/// with `ALLOW_DEPTH_STENCIL`: `R32_TYPELESS` is colour as a format and
/// depth as such an image): depth then stencil for the formats with
/// stencil, depth for the rest; colour for every plane of a colour image.
/// `None` past the planes.
pub fn plane_aspect(format: DXGI_FORMAT, depth: bool, plane: u32) -> Option<vk::ImageAspectFlags> {
    let planes = plane_count(format).max(1);
    if plane >= planes {
        return None;
    }
    Some(
        match (depth || info(format).depth_stencil(), planes, plane) {
            (false, _, _) => COLOR,
            (true, 2, 1) => STENCIL,
            (true, _, _) => DEPTH,
        },
    )
}

/// The bytes of a texel (or block) of plane `plane`, and the format D3D12
/// names for it in a copy's footprint: a depth-stencil format's planes are
/// copied apart, the depth plane in 4 bytes (`R32_TYPELESS`) and the
/// stencil plane in 1 (`R8_TYPELESS`); every other format, `D32_FLOAT` and
/// `D16_UNORM` among them, is copied as itself (the runtime's answers).
/// A plane of Vulkan's copies matches: a buffer copy of
/// `D24_UNORM_S8_UINT`'s depth aspect is 4 bytes a texel with the 24 bits
/// in the low ones, as D3D12's (`VkBufferImageCopy`, "Depth/stencil
/// formats"). `None` past the planes and for formats without a layout.
pub fn plane_bytes(format: DXGI_FORMAT, plane: u32) -> Option<(u32, DXGI_FORMAT)> {
    let i = info(format);
    match (format.0, plane) {
        (19..=22 | 44..=47, 0) => Some((4, DXGI_FORMAT(39))),
        (19..=22 | 44..=47, 1) => Some((1, DXGI_FORMAT(60))),
        (_, 0) if i.block_bytes > 0 => Some((i.block_bytes, format)),
        _ => None,
    }
}

/// A Vulkan compatibility class: formats of one class can view one image
/// (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`), formats of two cannot.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Uncompressed colour of this many bits a texel.
    Bits(u32),
    /// A block-compressed family, by its typeless DXGI format.
    Compressed(u32),
    /// A depth or stencil format: a class of its own each.
    Depth(vk::Format),
    /// A refused format: in no class.
    None,
}

impl std::fmt::Debug for Class {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Class::Bits(bits) => write!(f, "Bits({bits})"),
            Class::Compressed(family) => write!(f, "Compressed({family})"),
            Class::Depth(format) => write!(f, "Depth({})", format.as_raw()),
            Class::None => write!(f, "None"),
        }
    }
}

/// The compatibility class of `format` (the specification's "Compatible
/// Formats" table).
pub fn class(format: DXGI_FORMAT) -> Class {
    let i = info(format);
    if !i.supported() {
        Class::None
    } else if i.depth_stencil() {
        Class::Depth(i.vk)
    } else if i.compressed() {
        // BC1's RGB and RGBA are two classes in Vulkan; D3D12 has the
        // RGBA one only.
        Class::Compressed(family(format).map_or(0, |f| f.0 as u32))
    } else {
        Class::Bits(i.block_bytes * 8)
    }
}

/// How an image of a D3D12 resource is made.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Image {
    /// The image's format.
    pub format: vk::Format,
    /// `MUTABLE_FORMAT` (with `EXTENDED_USAGE`, so a member's usage the
    /// image's own format lacks, such as storage on an sRGB format, is
    /// allowed) where views of other formats are made, and
    /// `BLOCK_TEXEL_VIEW_COMPATIBLE` where a compressed image has
    /// uncompressed views.
    pub flags: vk::ImageCreateFlags,
    /// The formats views are made in (`VkImageFormatListCreateInfo`), the
    /// image's first; empty where the image is not mutable.
    pub list: Vec<vk::Format>,
    /// The image's aspects.
    pub aspects: vk::ImageAspectFlags,
}

debug_struct!(Image { ; format, flags, list, aspects });

/// The image a resource of `format` is made as. `depth_stencil` is the
/// resource's `ALLOW_DEPTH_STENCIL` flag: a typeless format with a depth
/// member (`R32_TYPELESS`, `R16_TYPELESS`) makes a depth image with it and
/// a colour image without; the families with stencil make depth images
/// always. `castable` is the resource's castable format list
/// (`CreateCommittedResource3`, relaxed format casting).
///
/// A colour image of a typeless format lists every member of the family,
/// one of a typed format with an sRGB twin ([`srgb_pair`]) that twin; each
/// castable format is listed with them. Vulkan wants every listed format
/// in the image's class, except that a compressed image can list
/// uncompressed formats of its block's size (the image is then
/// `BLOCK_TEXEL_VIEW_COMPATIBLE`, and such a view sees one mip level and
/// layer: the caller makes one per subresource). An uncompressed image
/// with a compressed view, or a depth image with a view outside its
/// family, has no Vulkan form and is refused.
///
/// What remains the caller's: whether the device supports the format for
/// the usage (`vkGetPhysicalDeviceImageFormatProperties2`, with the list
/// chained), and the depth format a driver lacks: `D24_UNORM_S8_UINT` is
/// optional in Vulkan (absent on AMD), where `D32_SFLOAT_S8_UINT` stands in
/// and copies of the depth plane convert between 24-bit integers and floats.
pub fn image(format: DXGI_FORMAT, depth_stencil: bool, castable: &[DXGI_FORMAT]) -> Result<Image> {
    let i = info(format);
    if let Support::Refused(why) = i.support {
        bail!("format {}: {why}", format.0);
    }
    let depth = match format.0 {
        39 | 40 if depth_stencil || format.0 == 40 => Some(vk::Format::D32_SFLOAT),
        53 | 55 if depth_stencil || format.0 == 55 => Some(vk::Format::D16_UNORM),
        _ if i.depth_stencil() => Some(i.vk),
        _ => None,
    };
    if let Some(vk) = depth {
        let family = family(format);
        for &c in castable {
            ensure!(
                family.is_some() && crate::convert::format::family(c) == family,
                "format {}: a depth image is viewed in its family only, not in {}",
                format.0,
                c.0
            );
        }
        let aspects = if matches!(vk, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM) {
            DEPTH
        } else {
            DEPTH | STENCIL
        };
        return Ok(Image {
            format: vk,
            flags: vk::ImageCreateFlags::empty(),
            list: Vec::new(),
            aspects,
        });
    }

    let typeless = i.sample == Sample::Typeless;
    let mut formats: Vec<DXGI_FORMAT> = if typeless {
        // A colour image of `R32_TYPELESS` or `R16_TYPELESS` has no
        // depth-stencil views (D3D12 wants `ALLOW_DEPTH_STENCIL` for them).
        let mut m = members(format);
        m.retain(|&f| !info(f).depth_stencil());
        m
    } else {
        // A typed colour image is viewed in its sRGB or linear twin too:
        // the device answers `CastingFullyTypedFormatSupported`, and the
        // twin is what D3D12 drivers take for render targets and shader
        // views of such an image without a castable list (a linear target
        // view of an sRGB texture, seen in the title's first frames after
        // its menu opens).
        let mut own = vec![format];
        own.extend(srgb_pair(format));
        own
    };
    for &c in castable {
        if info(c).sample == Sample::Typeless {
            formats.extend(members(c));
        } else {
            formats.push(c);
        }
    }
    let own = class(format);
    let mut list = vec![i.vk];
    let mut block_texel = false;
    for f in formats {
        let m = info(f);
        if let Support::Refused(why) = m.support {
            bail!("format {}: a view in {}: {why}", format.0, f.0);
        }
        let c = class(f);
        if c != own {
            match (own, c) {
                (Class::Compressed(_), Class::Bits(bits)) if bits == i.block_bytes * 8 => {
                    block_texel = true;
                }
                _ => bail!(
                    "format {}: no Vulkan image is viewed both as it and as {} ({own:?}, {c:?})",
                    format.0,
                    f.0
                ),
            }
        }
        if !list.contains(&m.vk) {
            list.push(m.vk);
        }
    }
    if list.len() == 1 {
        list.clear();
    }
    let mut flags = vk::ImageCreateFlags::empty();
    if !list.is_empty() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if block_texel {
        flags |= vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE;
    }
    Ok(Image {
        format: i.vk,
        flags,
        list,
        aspects: COLOR,
    })
}

/// A view of an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct View {
    pub format: vk::Format,
    /// The aspects the format reads. A sampled view of a depth-stencil
    /// image takes one of them (Vulkan wants one); a depth-stencil view
    /// takes all.
    pub aspects: vk::ImageAspectFlags,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub sample: Sample,
}

debug_struct!(View { sample; format, aspects, swizzle });

/// The view in D3D12 format `format` of `image` (made by [`image`]). A view
/// of a depth image names the image's format and reads the aspect of its
/// own format: `R32_FLOAT` of a depth `R32_TYPELESS` resource reads
/// `D32_SFLOAT`'s depth, `X24_TYPELESS_G8_UINT` reads `D24_UNORM_S8_UINT`'s
/// stencil. Integer views of a depth plane (`R32_UINT` of `R32_TYPELESS`)
/// are refused: Vulkan does not show a depth plane's bits as integers. A
/// view of a colour image must be the image's format or in its list.
///
/// The swizzle is the format's own; the caller composes the view's
/// `Shader4ComponentMapping` after it.
pub fn view(image: &Image, format: DXGI_FORMAT) -> Result<View> {
    let i = info(format);
    if let Support::Refused(why) = i.support {
        bail!("view format {}: {why}", format.0);
    }
    ensure!(
        i.sample != Sample::Typeless,
        "view format {}: a view has a typed format",
        format.0
    );
    if image.aspects != COLOR {
        let aspects = match (image.format, format.0) {
            (vk::Format::D32_SFLOAT, 40 | 41) | (vk::Format::D16_UNORM, 55 | 56) => DEPTH,
            (vk::Format::D24_UNORM_S8_UINT, 45..=47)
            | (vk::Format::D32_SFLOAT_S8_UINT, 20..=22) => i.aspects,
            _ => bail!(
                "view format {}: not a view of a {:?} image",
                format.0,
                image.format.as_raw()
            ),
        };
        return Ok(View {
            format: image.format,
            aspects,
            swizzle: IDENTITY,
            sample: i.sample,
        });
    }
    ensure!(
        i.vk == image.format || image.list.contains(&i.vk),
        "view format {}: the image ({}) was not made castable to {}",
        format.0,
        image.format.as_raw(),
        i.vk.as_raw()
    );
    Ok(View {
        format: i.vk,
        aspects: COLOR,
        swizzle: i.swizzle,
        sample: i.sample,
    })
}

/// The Vulkan format of a vertex input element. A vertex fetch has no
/// swizzle, so the formats read through one are refused with the typeless,
/// depth, compressed and refused ones. Whether the device fetches the
/// format (`VERTEX_BUFFER` in its format features: `R11G11B10_FLOAT` and
/// the 16-bit packed ones are optional) is the caller's to ask.
pub fn vertex_format(format: DXGI_FORMAT) -> Result<vk::Format> {
    let i = info(format);
    match i.support {
        Support::Refused(why) => bail!("vertex format {}: {why}", format.0),
        Support::Swizzled => bail!("vertex format {}: read through a swizzle", format.0),
        Support::Exact => {}
    }
    ensure!(
        i.sample != Sample::Typeless && !i.depth_stencil() && !i.compressed(),
        "vertex format {}: not a format of vertices",
        format.0
    );
    Ok(i.vk)
}

/// The index type of an index buffer's format: `R16_UINT` and `R32_UINT`.
pub fn index_type(format: DXGI_FORMAT) -> Result<vk::IndexType> {
    match format.0 {
        57 => Ok(vk::IndexType::UINT16),
        42 => Ok(vk::IndexType::UINT32),
        f => bail!("index format {f}: an index buffer is R16_UINT or R32_UINT"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::Raw;

    /// `assert_eq!` for values whose `Debug` is [`Raw`]'s.
    macro_rules! same {
        ($a:expr, $b:expr $(, $($m:tt)*)?) => {{
            let (a, b) = (&$a, &$b);
            assert!(a == b, "{:?} != {:?} {}", a.raw(), b.raw(), format!("" $(, $($m)*)?));
        }};
    }

    fn d(f: u32) -> DXGI_FORMAT {
        DXGI_FORMAT(f as i32)
    }

    #[test]
    fn every_number_has_an_answer_and_a_vulkan_format_exactly_where_it_is_supported() {
        for f in (0..=1024u32).chain([u32::MAX, i32::MAX as u32]) {
            let i = info(d(f));
            assert_eq!(i.dxgi, f);
            assert_eq!(i.supported(), i.vk != vk::Format::UNDEFINED, "format {f}");
            if i.supported() {
                assert!(i.block_bytes > 0 && i.block_width > 0 && i.block_height > 0);
            }
        }
    }

    #[test]
    fn block_bytes_agree_with_the_layer_s_own_table() {
        // `larp-gpu` `resource::element`, for the PC formats in it (the
        // console's 116 to 120 and its meaning of 189 to 191 excepted).
        let element = |f: u32| -> Option<(u32, u32)> {
            Some(match f {
                1..=4 => (16, 1),
                5..=8 => (12, 1),
                9..=22 => (8, 1),
                23..=47 | 67 | 87..=93 => (4, 1),
                48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
                60..=65 => (1, 1),
                70..=72 | 79..=81 => (8, 4),
                73..=78 | 82..=84 | 94..=99 => (16, 4),
                _ => return None,
            })
        };
        for f in 1..=115 {
            let Some((bytes, block)) = element(f) else {
                continue;
            };
            let i = info(d(f));
            // The packed 4:2:2 formats: the layer counts a texel, D3D12 a
            // pair of texels.
            if matches!(f, 68 | 69) {
                assert_eq!((i.block_bytes, i.block_width), (4, 2));
                continue;
            }
            assert_eq!(
                (i.block_bytes, i.block_width, i.block_height),
                (bytes, block, block),
                "{f}"
            );
        }
    }

    #[test]
    fn every_format_the_layer_creates_has_a_vulkan_form() {
        // What `pc_format` and `target_format` leave: the PC's formats.
        // Only R1, the packed 4:2:2 pair, the scan-out format and video
        // formats are refused.
        for f in 1..=115 {
            let i = info(d(f));
            let refused = matches!(f, 66 | 68 | 69 | 89 | 100..=114);
            assert_eq!(!i.supported(), refused, "format {f}: {:?}", i.support);
        }
        // The stand-ins.
        assert_eq!(info(d(28)).support, Support::Exact);
        assert_eq!(info(d(10)).support, Support::Exact);
        // The console's own never arrive, and are refused if they do.
        for f in 116..=120 {
            assert!(!info(d(f)).supported());
        }
        same!(info(d(191)).vk, vk::Format::R4G4B4A4_UNORM_PACK16);
    }

    #[test]
    fn packed_formats_are_named_from_the_other_end() {
        same!(info(d(24)).vk, vk::Format::A2B10G10R10_UNORM_PACK32);
        same!(info(d(26)).vk, vk::Format::B10G11R11_UFLOAT_PACK32);
        same!(info(d(67)).vk, vk::Format::E5B9G9R9_UFLOAT_PACK32);
        same!(info(d(85)).vk, vk::Format::R5G6B5_UNORM_PACK16);
        same!(info(d(86)).vk, vk::Format::A1R5G5B5_UNORM_PACK16);
        same!(info(d(115)).vk, vk::Format::A4R4G4B4_UNORM_PACK16);
        for f in [24, 26, 67, 85, 86, 115, 191] {
            assert_eq!(info(d(f)).support, Support::Exact);
        }
    }

    #[test]
    fn alpha_only_texels_are_vulkans_alpha_format_where_the_device_has_it() {
        let a8 = row(65, true);
        assert_eq!(a8.support, Support::Exact);
        same!(a8.vk, vk::Format::A8_UNORM_KHR);
        same!(a8.swizzle, IDENTITY);
        assert_eq!(a8.block_bytes, 1);
    }

    #[test]
    fn swizzled_formats_read_as_d3d12_reads_them() {
        let a8 = row(65, false);
        assert_eq!(a8.support, Support::Swizzled);
        same!(a8.vk, vk::Format::R8_UNORM);
        same!(a8.swizzle[3], vk::ComponentSwizzle::R);
        assert!(
            a8.swizzle[..3]
                .iter()
                .all(|&s| s == vk::ComponentSwizzle::ZERO)
        );
        for f in [88, 93] {
            let x8 = info(d(f));
            assert_eq!(x8.support, Support::Swizzled);
            same!(x8.swizzle, [ID, ID, ID, vk::ComponentSwizzle::ONE]);
        }
    }

    #[test]
    fn every_member_has_its_family_and_typeless_formats_only_head_families() {
        for (t, members) in families() {
            assert_eq!(info(d(t)).sample, Sample::Typeless, "{t}");
            assert_eq!(family(d(t)), Some(d(t)));
            for &m in members {
                assert_eq!(family(d(m)), Some(d(t)), "{m}");
                assert_ne!(info(d(m)).sample, Sample::Typeless, "{m}");
                assert_eq!(info(d(m)).block_bytes, info(d(t)).block_bytes, "{m}");
            }
        }
        for f in 0..=200 {
            if info(d(f)).sample == Sample::Typeless {
                assert_eq!(family(d(f)), Some(d(f)), "{f}");
            }
        }
        assert_eq!(family(d(26)), None);
        assert!(members(d(26)).is_empty());
        assert_eq!(members(d(29)), [d(28), d(29), d(30), d(31), d(32)]);
    }

    #[test]
    fn srgb_pairs_go_both_ways_and_name_the_srgb_formats() {
        for f in 0..=200 {
            if let Some(p) = srgb_pair(d(f)) {
                assert_eq!(srgb_pair(p), Some(d(f)));
                assert_eq!(family(p), family(d(f)));
                use vk::Format as F;
                let srgb = [
                    F::R8G8B8A8_SRGB,
                    F::B8G8R8A8_SRGB,
                    F::BC1_RGBA_SRGB_BLOCK,
                    F::BC2_SRGB_BLOCK,
                    F::BC3_SRGB_BLOCK,
                    F::BC7_SRGB_BLOCK,
                ];
                let both = [info(d(f)).vk, info(p).vk];
                assert_eq!(both.iter().filter(|v| srgb.contains(v)).count(), 1, "{f}");
            }
        }
        assert_eq!(srgb_pair(d(28)), Some(d(29)));
        assert_eq!(srgb_pair(d(30)), None);
    }

    #[test]
    fn depth_views_read_the_plane_their_format_names() {
        same!(info(d(46)).aspects, DEPTH);
        same!(info(d(47)).aspects, STENCIL);
        assert_eq!(info(d(47)).sample, Sample::Uint);
        same!(info(d(21)).aspects, DEPTH);
        same!(info(d(22)).aspects, STENCIL);
        same!(info(d(45)).aspects, DEPTH | STENCIL);
        assert_eq!(plane_count(d(45)), 2);
        assert_eq!(plane_count(d(40)), 1);
        same!(plane_aspect(d(44), false, 0), Some(DEPTH));
        same!(plane_aspect(d(44), true, 1), Some(STENCIL));
        same!(plane_aspect(d(44), true, 2), None);
        same!(plane_aspect(d(55), false, 0), Some(DEPTH));
        same!(plane_aspect(d(28), false, 0), Some(COLOR));
        same!(plane_aspect(d(28), false, 1), None);
        // R32_TYPELESS: colour as a format, depth made as a depth image.
        same!(plane_aspect(d(39), false, 0), Some(COLOR));
        same!(plane_aspect(d(39), true, 0), Some(DEPTH));
        assert_eq!(plane_bytes(d(45), 0), Some((4, d(39))));
        assert_eq!(plane_bytes(d(20), 1), Some((1, d(60))));
        assert_eq!(plane_bytes(d(28), 0), Some((4, d(28))));
    }

    #[test]
    fn a_typeless_colour_image_is_mutable_over_its_family() {
        let img = image(d(27), false, &[]).unwrap();
        same!(img.format, vk::Format::R8G8B8A8_UNORM);
        assert!(img.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        same!(img.list[0], img.format);
        for f in [29, 30, 31, 32] {
            assert!(img.list.contains(&info(d(f)).vk));
        }
        let srgb = view(&img, d(29)).unwrap();
        same!(srgb.format, vk::Format::R8G8B8A8_SRGB);
        assert_eq!(view(&img, d(30)).unwrap().sample, Sample::Uint);
        // A typed image without a castable list views itself and its sRGB
        // twin only.
        let typed = image(d(28), false, &[]).unwrap();
        same!(
            typed.list,
            [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
        );
        assert!(view(&typed, d(28)).is_ok());
        assert!(view(&typed, d(29)).is_ok());
        assert!(view(&typed, d(27)).is_err());
        assert!(view(&typed, d(30)).is_err());
        let srgb = image(d(29), false, &[]).unwrap();
        same!(
            view(&srgb, d(28)).unwrap().format,
            vk::Format::R8G8B8A8_UNORM
        );
        // Without a twin: itself only, not mutable.
        let uint = image(d(30), false, &[]).unwrap();
        assert!(uint.list.is_empty() && uint.flags.is_empty());
        assert!(view(&uint, d(28)).is_err());
    }

    #[test]
    fn a_castable_list_joins_formats_of_one_size_across_families() {
        // The layer's pair: R32_UINT written, R9G9B9E5 read.
        let img = image(d(42), false, &[d(67)]).unwrap();
        same!(
            img.list,
            [vk::Format::R32_UINT, vk::Format::E5B9G9R9_UFLOAT_PACK32]
        );
        same!(
            view(&img, d(67)).unwrap().format,
            vk::Format::E5B9G9R9_UFLOAT_PACK32
        );
        // Of another size: no Vulkan image is both.
        assert!(image(d(42), false, &[d(10)]).is_err());
        // A compressed image with views of its block's size.
        let bc = image(d(98), false, &[d(3)]).unwrap();
        assert!(
            bc.flags
                .contains(vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE)
        );
        assert!(image(d(71), false, &[d(17)]).is_ok());
        assert!(image(d(71), false, &[d(3)]).is_err());
        // The other way round is not Vulkan's.
        assert!(image(d(3), false, &[d(98)]).is_err());
    }

    #[test]
    fn depth_images_are_never_mutable_and_their_views_name_the_image_s_format() {
        let d32 = image(d(39), true, &[]).unwrap();
        same!(d32.format, vk::Format::D32_SFLOAT);
        same!(d32.aspects, DEPTH);
        assert!(d32.list.is_empty());
        let srv = view(&d32, d(41)).unwrap();
        same!(srv.format, vk::Format::D32_SFLOAT);
        same!(srv.aspects, DEPTH);
        assert_eq!(srv.sample, Sample::Float);
        assert!(view(&d32, d(42)).is_err());
        // Without the flag, R32_TYPELESS is a colour image.
        same!(
            image(d(39), false, &[]).unwrap().format,
            vk::Format::R32_SFLOAT
        );
        let d24 = image(d(44), false, &[]).unwrap();
        same!(d24.format, vk::Format::D24_UNORM_S8_UINT);
        same!(d24.aspects, DEPTH | STENCIL);
        same!(view(&d24, d(46)).unwrap().aspects, DEPTH);
        let stencil = view(&d24, d(47)).unwrap();
        same!(stencil.aspects, STENCIL);
        assert_eq!(stencil.sample, Sample::Uint);
        same!(view(&d24, d(45)).unwrap().aspects, DEPTH | STENCIL);
        assert!(view(&d24, d(21)).is_err());
        let d16 = image(d(55), false, &[]).unwrap();
        same!(d16.format, vk::Format::D16_UNORM);
        same!(view(&d16, d(56)).unwrap().format, vk::Format::D16_UNORM);
        assert!(image(d(40), false, &[d(41)]).is_ok());
        assert!(image(d(40), false, &[d(28)]).is_err());
        assert!(image(d(66), false, &[]).is_err());
    }

    #[test]
    fn numeric_kinds_refine_the_sample_type() {
        for f in 0..=200 {
            let i = info(d(f));
            let n = i.numeric();
            let sample = match n {
                Numeric::Float | Numeric::Unorm | Numeric::Snorm => Sample::Float,
                Numeric::Uint => Sample::Uint,
                Numeric::Sint => Sample::Sint,
                Numeric::Typeless => Sample::Typeless,
                Numeric::None => {
                    assert!(!i.supported(), "{f}");
                    continue;
                }
            };
            assert_eq!(i.sample, sample, "{f}");
        }
        let kinds = |fs: &[u32]| fs.iter().map(|&f| info(d(f)).numeric()).collect::<Vec<_>>();
        assert_eq!(
            kinds(&[28, 29, 31, 30, 32, 10, 55, 46, 47, 26]),
            [
                Numeric::Unorm,
                Numeric::Unorm,
                Numeric::Snorm,
                Numeric::Uint,
                Numeric::Sint,
                Numeric::Float,
                Numeric::Unorm,
                Numeric::Unorm,
                Numeric::Uint,
                Numeric::Float,
            ]
        );
        assert_eq!(info(d(96)).numeric(), Numeric::Float);
        assert_eq!(info(d(81)).numeric(), Numeric::Snorm);
    }

    #[test]
    fn vertex_and_index_formats() {
        same!(vertex_format(d(6)).unwrap(), vk::Format::R32G32B32_SFLOAT);
        same!(vertex_format(d(87)).unwrap(), vk::Format::B8G8R8A8_UNORM);
        for refused in [0, 1, 40, 65, 71, 88, 66] {
            assert!(vertex_format(d(refused)).is_err(), "{refused}");
        }
        same!(index_type(d(57)).unwrap(), vk::IndexType::UINT16);
        same!(index_type(d(42)).unwrap(), vk::IndexType::UINT32);
        assert!(index_type(d(0)).is_err());
        assert!(index_type(d(56)).is_err());
    }

    #[test]
    fn classes_split_depth_and_compressed_formats_from_colour() {
        assert_eq!(class(d(42)), Class::Bits(32));
        assert_eq!(class(d(67)), class(d(28)));
        assert_eq!(class(d(40)), Class::Depth(vk::Format::D32_SFLOAT));
        assert_eq!(class(d(71)), class(d(72)));
        assert_ne!(class(d(71)), class(d(80)));
        assert_eq!(class(d(66)), Class::None);
    }
}
