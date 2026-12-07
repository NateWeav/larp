//! `GetCopyableFootprints` and `GetResourceAllocationInfo` as arithmetic.
//!
//! A copy between a buffer and a texture names the texture's bytes in the
//! buffer by D3D12's rules, which the title and the layer both count on:
//! each subresource's rows `RowPitch` apart, the pitch a multiple of 256
//! (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`; 512 for the depth formats with
//! stencil, whose two planes the runtime aligns twice as far), each
//! subresource at a multiple of 512 from the first
//! (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`). The rules here were read
//! from the runtime's answers and are checked against them in the tests.
//!
//! What memory a resource takes is the driver's on D3D12 and on Vulkan
//! alike: [`allocation_info`] gives the runtime's own rules (a buffer's
//! size, every alignment and which textures may have 4 KiB) and an
//! estimate of a texture's size. The COM object answers with the Vulkan
//! device's requirements (`vkGetDeviceImageMemoryRequirements`) where it
//! has a device; the estimate is for where it has none.

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};

use super::format;

/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`.
pub const PITCH_ALIGNMENT: u64 = 256;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub const PLACEMENT_ALIGNMENT: u64 = 512;
/// The alignments `D3D12_RESOURCE_DESC::Alignment` may name: small
/// textures, the default, multisampled textures.
pub const SMALL_ALIGNMENT: u64 = 4096;
pub const DEFAULT_ALIGNMENT: u64 = 65536;
pub const MSAA_ALIGNMENT: u64 = 4 << 20;

/// One subresource's place in a buffer (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT`
/// with the rows and row size `GetCopyableFootprints` gives beside it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placed {
    /// From the start of the buffer: the base offset given, plus a
    /// multiple of 512 for every subresource after the first.
    pub offset: u64,
    /// The format of the footprint: the resource's, the plane's for a
    /// depth format with stencil (`R32_TYPELESS` and `R8_TYPELESS`),
    /// `UNKNOWN` for a buffer.
    pub format: u32,
    /// The subresource's size in texels, rounded up to whole blocks.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    /// Rows of blocks.
    pub rows: u32,
    /// The bytes of a row without its padding.
    pub row_bytes: u64,
}

/// What `GetCopyableFootprints` gives for a run of subresources.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Footprints {
    pub placed: Vec<Placed>,
    /// From the first subresource's offset to the end of the last one's
    /// last row (not counting the base offset).
    pub total: u64,
}

/// Where a subresource index lies: mip level, array slice, plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Subresource {
    pub mip: u32,
    pub slice: u32,
    pub plane: u32,
}

/// The mip levels of `desc`: the whole chain for 0.
pub fn mip_levels(desc: &D3D12_RESOURCE_DESC) -> u32 {
    if desc.MipLevels != 0 {
        return u32::from(desc.MipLevels);
    }
    full_chain(desc)
}

fn full_chain(desc: &D3D12_RESOURCE_DESC) -> u32 {
    let mut largest = desc.Width.max(u64::from(desc.Height));
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        largest = largest.max(u64::from(desc.DepthOrArraySize));
    }
    64 - largest.max(1).leading_zeros()
}

/// The array slices of `desc` (1 for buffers and 3D textures).
pub fn array_size(desc: &D3D12_RESOURCE_DESC) -> u32 {
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            u32::from(desc.DepthOrArraySize)
        }
        _ => 1,
    }
}

/// The subresources of `desc`: mips times slices times planes.
pub fn subresource_count(desc: &D3D12_RESOURCE_DESC) -> u32 {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return 1;
    }
    mip_levels(desc)
        .saturating_mul(array_size(desc))
        .saturating_mul(format::plane_count(desc.Format))
}

/// Subresource `index` of `desc` (`D3D12CalcSubresource` read backwards:
/// mips run fastest, then slices, then planes).
pub fn subresource(desc: &D3D12_RESOURCE_DESC, index: u32) -> Subresource {
    let mips = mip_levels(desc).max(1);
    let slices = array_size(desc).max(1);
    Subresource {
        mip: index % mips,
        slice: index / mips % slices,
        plane: (u64::from(index) / (u64::from(mips) * u64::from(slices))) as u32,
    }
}

/// Checks `desc` as the runtime does before it counts anything.
fn check(desc: &D3D12_RESOURCE_DESC) -> Result<()> {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        ensure!(
            desc.Width > 0
                && desc.Height == 1
                && desc.DepthOrArraySize == 1
                && desc.MipLevels == 1
                && desc.Format.0 == 0
                && desc.SampleDesc.Count == 1
                && desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            "a buffer is Width bytes, one high, deep, mip and sample, without a format, row-major"
        );
        return Ok(());
    }
    ensure!(
        matches!(
            desc.Dimension,
            D3D12_RESOURCE_DIMENSION_TEXTURE1D
                | D3D12_RESOURCE_DIMENSION_TEXTURE2D
                | D3D12_RESOURCE_DIMENSION_TEXTURE3D
        ),
        "dimension {} is no resource's",
        desc.Dimension.0
    );
    ensure!(
        desc.Width > 0 && desc.Height > 0 && desc.DepthOrArraySize > 0,
        "a texture of no texels"
    );
    ensure!(
        desc.Width <= u64::from(u32::MAX),
        "a texture {} wide",
        desc.Width
    );
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        ensure!(desc.Height == 1, "a 1D texture is one texel high");
    }
    ensure!(desc.SampleDesc.Count >= 1, "no samples");
    ensure!(
        format::info(desc.Format).block_bytes > 0 && format::plane_bytes(desc.Format, 0).is_some(),
        "format {}: no layout D3D12 copies",
        desc.Format.0
    );
    // More mips than the chain has are resource creation's to refuse:
    // the runtime counts them, each of one texel.
    Ok(())
}

/// `GetCopyableFootprints` of subresources `first..first + count` of
/// `desc`, placed from `base`. An error where the runtime answers with
/// all ones: a description it refuses, or subresources past the last.
/// A multisampled texture is counted as one sample, as the runtime does
/// (no copy moves its samples through a buffer). Limits on a texture's
/// size for its dimension are resource creation's to check.
pub fn copyable_footprints(
    desc: &D3D12_RESOURCE_DESC,
    first: u32,
    count: u32,
    base: u64,
) -> Result<Footprints> {
    check(desc)?;
    let end = first
        .checked_add(count)
        .filter(|&end| end <= subresource_count(desc))
        .with_context(|| {
            format!(
                "subresources {first}..+{count} of {}",
                subresource_count(desc)
            )
        })?;
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let placed = (first..end)
            .map(|_| Placed {
                offset: base,
                format: 0,
                width: desc.Width as u32,
                height: 1,
                depth: 1,
                row_pitch: desc.Width.next_multiple_of(PITCH_ALIGNMENT) as u32,
                rows: 1,
                row_bytes: desc.Width,
            })
            .collect();
        return Ok(Footprints {
            placed,
            total: if count == 0 { 0 } else { desc.Width },
        });
    }
    let i = format::info(desc.Format);
    let pitch_alignment = PITCH_ALIGNMENT * u64::from(format::plane_count(desc.Format));
    let mut placed = Vec::with_capacity(count as usize);
    let mut at = 0u64;
    let mut total = 0u64;
    for index in first..end {
        let s = subresource(desc, index);
        let (bytes, plane_format) =
            format::plane_bytes(desc.Format, s.plane).context("a plane past the format's")?;
        let width = (desc.Width >> s.mip).max(1);
        let height = (u64::from(desc.Height) >> s.mip).max(1);
        let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            (u64::from(desc.DepthOrArraySize) >> s.mip).max(1)
        } else {
            1
        };
        let (bw, bh) = (u64::from(i.block_width), u64::from(i.block_height));
        let width = width.next_multiple_of(bw);
        let height = height.next_multiple_of(bh);
        let row_bytes = width / bw * u64::from(bytes);
        let rows = height / bh;
        let row_pitch = row_bytes.next_multiple_of(pitch_alignment);
        if index != first {
            at = at
                .checked_next_multiple_of(PLACEMENT_ALIGNMENT)
                .context("footprints past 2^64 bytes")?;
        }
        let bytes_here = row_pitch
            .checked_mul(rows * depth - 1)
            .and_then(|b| b.checked_add(row_bytes))
            .context("a subresource past 2^64 bytes")?;
        total = at
            .checked_add(bytes_here)
            .context("footprints past 2^64 bytes")?;
        placed.push(Placed {
            offset: base.checked_add(at).context("an offset past 2^64")?,
            format: plane_format.0 as u32,
            width: u32::try_from(width)?,
            height: u32::try_from(height)?,
            depth: u32::try_from(depth)?,
            row_pitch: u32::try_from(row_pitch).context("a row pitch past 2^32")?,
            rows: u32::try_from(rows)?,
            row_bytes,
        });
        at = row_pitch
            .checked_mul(rows * depth)
            .and_then(|b| b.checked_add(at))
            .context("footprints past 2^64 bytes")?;
    }
    Ok(Footprints { placed, total })
}

/// What `GetResourceAllocationInfo` gives for one resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocationInfo {
    pub size: u64,
    pub alignment: u64,
}

/// The tile of `bytes` bytes (4 KiB or 64 KiB) of the standard swizzle, in
/// blocks, for a texel (or block) of `texel` bytes: D3D12's tile shapes
/// ("Tiled resources" in the D3D12 documentation), the 4 KiB ones a
/// sixteenth of the 64 KiB ones. A 12-byte texel, which no tiled resource
/// has, takes the 16-byte shapes, and a 1D tile holds the whole texels that
/// fit it: the runtime's 4 KiB eligibility counts so.
fn tile(dimension: i32, texel: u32, bytes: u64) -> Option<(u64, u64, u64)> {
    let small = bytes == SMALL_ALIGNMENT;
    let level = match texel {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        12 | 16 => 4,
        _ => return None,
    };
    Some(match dimension {
        2 => (bytes / u64::from(texel), 1, 1),
        4 if small => [(16, 16, 16), (16, 16, 8), (16, 8, 8), (8, 8, 8), (8, 8, 4)][level],
        4 => [
            (64, 32, 32),
            (32, 32, 32),
            (32, 32, 16),
            (32, 16, 16),
            (16, 16, 16),
        ][level],
        _ if small => [
            (64, 64, 1),
            (64, 32, 1),
            (32, 32, 1),
            (32, 16, 1),
            (16, 16, 1),
        ][level],
        _ => [
            (256, 256, 1),
            (256, 128, 1),
            (128, 128, 1),
            (128, 64, 1),
            (64, 64, 1),
        ][level],
    })
}

/// The tiles of `bytes` a subresource of `desc` at `mip` and `plane`
/// takes, `None` where its texels have no tile shape (none of D3D12's).
fn tiles(desc: &D3D12_RESOURCE_DESC, mip: u32, plane: u32, bytes: u64) -> Option<u64> {
    let i = format::info(desc.Format);
    let (texel, _) = format::plane_bytes(desc.Format, plane)?;
    let (tw, th, td) = tile(desc.Dimension.0, texel, bytes)?;
    let blocks = |extent: u64, block: u32| (extent >> mip).max(1).div_ceil(u64::from(block));
    let w = blocks(desc.Width, i.block_width);
    let h = blocks(u64::from(desc.Height), i.block_height);
    let d = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        blocks(u64::from(desc.DepthOrArraySize), 1)
    } else {
        1
    };
    w.div_ceil(tw)
        .checked_mul(h.div_ceil(th))?
        .checked_mul(d.div_ceil(td))
}

/// `GetResourceAllocationInfo` for one resource.
///
/// The alignment follows the runtime: 64 KiB unless asked otherwise,
/// 4 MiB for multisampled textures; an alignment asked for must be 0,
/// 4 KiB, 64 KiB or 4 MiB, and 4 KiB is allowed only for a texture without
/// render target or depth-stencil use, of one sample, one plane and an
/// unknown layout, whose most detailed mip level of one array slice fits
/// 16 tiles of 4 KiB in the standard swizzle (an error otherwise, as the runtime
/// answers with all ones). A buffer is its width in 64 KiB.
///
/// The size of a texture is the driver's (the runtime asks it), so it is
/// estimated here: each subresource (each plane) in tiles of the
/// alignment's size, times its samples, with no small mips packed together
/// as a driver may pack them. It can be above or below the driver's; the
/// test against the runtime says how often it is the driver's own.
pub fn allocation_info(desc: &D3D12_RESOURCE_DESC) -> Result<AllocationInfo> {
    check(desc)?;
    let asked = desc.Alignment;
    ensure!(
        matches!(
            asked,
            0 | SMALL_ALIGNMENT | DEFAULT_ALIGNMENT | MSAA_ALIGNMENT
        ),
        "alignment {asked}: not one D3D12 has"
    );
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        ensure!(
            matches!(asked, 0 | DEFAULT_ALIGNMENT),
            "a buffer is aligned to 64 KiB"
        );
        return Ok(AllocationInfo {
            size: desc
                .Width
                .checked_next_multiple_of(DEFAULT_ALIGNMENT)
                .context("a buffer past 2^64 bytes")?,
            alignment: DEFAULT_ALIGNMENT,
        });
    }
    let samples = u64::from(desc.SampleDesc.Count);
    let alignment = match asked {
        0 if samples > 1 => MSAA_ALIGNMENT,
        0 => DEFAULT_ALIGNMENT,
        SMALL_ALIGNMENT => {
            let targets =
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            ensure!(
                desc.Flags.0 & targets.0 == 0 && samples == 1 && desc.Layout.0 == 0,
                "4 KiB alignment for a target, a multisampled or a laid-out texture"
            );
            ensure!(
                format::plane_count(desc.Format) == 1,
                "4 KiB alignment for a texture of two planes"
            );
            match tiles(desc, 0, 0, SMALL_ALIGNMENT) {
                Some(top) if top <= 16 => {}
                _ => bail!("4 KiB alignment for a texture past 16 tiles of 4 KiB"),
            }
            SMALL_ALIGNMENT
        }
        other => other,
    };
    let tile_bytes = if alignment == SMALL_ALIGNMENT {
        SMALL_ALIGNMENT
    } else {
        DEFAULT_ALIGNMENT
    };
    let mut size = 0u64;
    for index in 0..subresource_count(desc) {
        let s = subresource(desc, index);
        let bytes = match tiles(desc, s.mip, s.plane, tile_bytes) {
            Some(t) => t
                .checked_mul(tile_bytes)
                .context("a texture past 2^64 bytes")?,
            None => copyable_footprints(desc, index, 1, 0)?
                .total
                .next_multiple_of(tile_bytes),
        };
        size = bytes
            .checked_mul(samples)
            .and_then(|b| b.checked_add(size))
            .context("a texture past 2^64 bytes")?;
    }
    Ok(AllocationInfo {
        size: size
            .checked_next_multiple_of(alignment)
            .context("a texture past 2^64 bytes")?,
        alignment,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

    pub(crate) fn desc(
        dimension: D3D12_RESOURCE_DIMENSION,
        width: u64,
        height: u32,
        depth: u16,
        mips: u16,
        format: i32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Alignment: 0,
            Width: width,
            Height: height,
            DepthOrArraySize: depth,
            MipLevels: mips,
            Format: DXGI_FORMAT(format),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: if dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            } else {
                D3D12_TEXTURE_LAYOUT_UNKNOWN
            },
            Flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    const T2: D3D12_RESOURCE_DIMENSION = D3D12_RESOURCE_DIMENSION_TEXTURE2D;

    #[test]
    fn a_mip_chain_pads_each_level_to_the_placement_alignment() {
        let f = copyable_footprints(&desc(T2, 33, 17, 1, 0, 28), 0, 6, 0).unwrap();
        let offsets: Vec<u64> = f.placed.iter().map(|p| p.offset).collect();
        assert_eq!(offsets, [0, 4608, 6656, 7680, 8192, 8704]);
        assert_eq!(f.placed[0].row_pitch, 256);
        let p = f.placed[1];
        assert_eq!((p.width, p.height, p.rows), (16, 8, 8));
        assert_eq!(f.total, 8708);
    }

    #[test]
    fn the_planes_of_a_depth_stencil_format_are_copied_apart_at_a_512_byte_pitch() {
        let f = copyable_footprints(&desc(T2, 600, 4, 1, 1, 45), 0, 2, 0).unwrap();
        assert_eq!(f.placed[0].format, 39);
        assert_eq!((f.placed[0].row_pitch, f.placed[0].row_bytes), (2560, 2400));
        assert_eq!(f.placed[1].format, 60);
        assert_eq!((f.placed[1].offset, f.placed[1].row_pitch), (10240, 1024));
        assert_eq!(f.total, 13912);
        // A plane past the last is an error.
        assert!(copyable_footprints(&desc(T2, 600, 4, 1, 1, 45), 0, 3, 0).is_err());
    }

    #[test]
    fn block_compressed_levels_round_up_to_whole_blocks() {
        let f = copyable_footprints(&desc(T2, 34, 20, 1, 2, 71), 0, 2, 0).unwrap();
        let (a, b) = (f.placed[0], f.placed[1]);
        assert_eq!((a.width, a.height, a.rows), (36, 20, 5));
        assert_eq!((b.width, b.height, b.row_bytes), (20, 12, 40));
        assert_eq!(f.total, 2088);
    }

    #[test]
    fn a_buffer_is_one_row_and_the_base_offset_is_not_counted() {
        let b = desc(D3D12_RESOURCE_DIMENSION_BUFFER, 1000, 1, 1, 1, 0);
        let f = copyable_footprints(&b, 0, 1, 700).unwrap();
        assert_eq!(f.placed[0].offset, 700);
        assert_eq!((f.placed[0].row_pitch, f.total), (1024, 1000));
        let t = copyable_footprints(&desc(T2, 100, 4, 1, 1, 45), 0, 2, 100).unwrap();
        assert_eq!(t.placed[1].offset, 2148);
        assert_eq!(t.total, 3684);
    }

    #[test]
    fn malformed_descriptions_are_errors() {
        let mut b = desc(D3D12_RESOURCE_DIMENSION_BUFFER, 1000, 1, 1, 1, 0);
        b.Height = 2;
        assert!(copyable_footprints(&b, 0, 1, 0).is_err());
        assert!(copyable_footprints(&desc(T2, 0, 4, 1, 1, 28), 0, 1, 0).is_err());
        assert!(copyable_footprints(&desc(T2, 4, 4, 1, 1, 0), 0, 1, 0).is_err());
        assert!(copyable_footprints(&desc(T2, 4, 4, 1, 1, 103), 0, 1, 0).is_err());
        assert!(copyable_footprints(&desc(T2, 4, 4, 1, 1, 28), u32::MAX, 2, 0).is_err());
        let mut weird = desc(T2, 4, 4, 1, 1, 28);
        weird.Dimension = D3D12_RESOURCE_DIMENSION(9);
        assert!(copyable_footprints(&weird, 0, 1, 0).is_err());
        let huge = desc(T2, u64::from(u32::MAX), u32::MAX, u16::MAX, 1, 2);
        assert!(copyable_footprints(&huge, 0, 1, u64::MAX).is_err());
        assert!(allocation_info(&huge).is_err());
    }

    #[test]
    fn small_textures_take_4_kib_tiles_and_others_are_refused_that_alignment() {
        let small = |w, h, d, mips, f| D3D12_RESOURCE_DESC {
            Alignment: SMALL_ALIGNMENT,
            ..desc(T2, w, h, d, mips, f)
        };
        let a = allocation_info(&small(129, 64, 1, 1, 28)).unwrap();
        assert_eq!((a.size, a.alignment), (40960, 4096));
        assert_eq!(
            allocation_info(&small(64, 64, 5, 1, 28)).unwrap().size,
            81920
        );
        assert_eq!(
            allocation_info(&small(512, 256, 1, 1, 71)).unwrap().size,
            65536
        );
        assert!(allocation_info(&small(516, 256, 1, 1, 71)).is_err());
        let mut rt = small(64, 64, 1, 1, 28);
        rt.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(allocation_info(&rt).is_err());
        let mut odd = small(64, 64, 1, 1, 28);
        odd.Alignment = 8192;
        assert!(allocation_info(&odd).is_err());
        let mut msaa = desc(T2, 64, 64, 1, 1, 28);
        msaa.SampleDesc.Count = 4;
        assert_eq!(allocation_info(&msaa).unwrap().alignment, MSAA_ALIGNMENT);
        let b = desc(D3D12_RESOURCE_DIMENSION_BUFFER, 100, 1, 1, 1, 0);
        assert_eq!(
            allocation_info(&b).unwrap(),
            AllocationInfo {
                size: 65536,
                alignment: 65536
            }
        );
    }

    #[test]
    fn subresources_run_mips_then_slices_then_planes() {
        let d = desc(T2, 64, 64, 3, 4, 45);
        assert_eq!(subresource_count(&d), 24);
        let at = |mip, slice, plane| Subresource { mip, slice, plane };
        assert_eq!(subresource(&d, 0), at(0, 0, 0));
        assert_eq!(subresource(&d, 5), at(1, 1, 0));
        assert_eq!(subresource(&d, 13), at(1, 0, 1));
        let d3 = desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 64, 8, 128, 0, 28);
        assert_eq!((mip_levels(&d3), array_size(&d3)), (8, 1));
    }
}

/// The runtime's own answers, over a grid of formats, sizes and mip counts.
#[cfg(all(test, windows))]
mod runtime {
    use super::tests::desc;
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;

    fn device() -> Option<ID3D12Device> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: a plain creation into our own option.
        match unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) } {
            Ok(()) => device,
            Err(e) => {
                eprintln!("no D3D12 device ({e}): the runtime comparisons are skipped");
                None
            }
        }
    }

    const FORMATS: [i32; 24] = [
        2, 6, 10, 20, 24, 26, 28, 39, 40, 41, 44, 45, 49, 55, 61, 65, 67, 71, 74, 80, 83, 95, 98,
        115,
    ];

    fn grid() -> Vec<D3D12_RESOURCE_DESC> {
        let mut out = Vec::new();
        for format in FORMATS {
            for (dimension, depths) in [
                (D3D12_RESOURCE_DIMENSION_TEXTURE1D, &[1u16, 3][..]),
                (D3D12_RESOURCE_DIMENSION_TEXTURE2D, &[1, 4]),
                (D3D12_RESOURCE_DIMENSION_TEXTURE3D, &[1, 5, 32]),
            ] {
                for width in [1u64, 3, 17, 64, 100, 257, 1000] {
                    let heights: &[u32] = if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                        &[1]
                    } else {
                        &[1, 7, 64, 300]
                    };
                    for &height in heights {
                        for &depth in depths {
                            for mips in [1u16, 3, 0] {
                                out.push(desc(dimension, width, height, depth, mips, format));
                            }
                        }
                    }
                }
            }
        }
        for width in [1u64, 255, 256, 65536, 1 << 20] {
            out.push(desc(D3D12_RESOURCE_DIMENSION_BUFFER, width, 1, 1, 1, 0));
        }
        out
    }

    /// The runtime's footprints, `None` where it answers with all ones.
    fn theirs(device: &ID3D12Device, d: &D3D12_RESOURCE_DESC, base: u64) -> Option<Footprints> {
        let n = subresource_count(d) as usize;
        let mut layouts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut rows = vec![0u32; n];
        let mut sizes = vec![0u64; n];
        let mut total = 0u64;
        // SAFETY: every array holds `n` entries.
        unsafe {
            device.GetCopyableFootprints(
                d,
                0,
                n as u32,
                base,
                Some(layouts.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                Some(sizes.as_mut_ptr()),
                Some(&mut total),
            )
        };
        (total != u64::MAX).then(|| Footprints {
            placed: (0..n)
                .map(|i| {
                    let f = layouts[i].Footprint;
                    Placed {
                        offset: layouts[i].Offset,
                        format: f.Format.0 as u32,
                        width: f.Width,
                        height: f.Height,
                        depth: f.Depth,
                        row_pitch: f.RowPitch,
                        rows: rows[i],
                        row_bytes: sizes[i],
                    }
                })
                .collect(),
            total,
        })
    }

    #[test]
    fn copyable_footprints_match_the_runtime() {
        let Some(device) = device() else {
            return;
        };
        let (mut compared, mut refused) = (0, 0);
        for d in grid() {
            for base in [0u64, 512, 1000] {
                let ours = copyable_footprints(&d, 0, subresource_count(&d), base).ok();
                match theirs(&device, &d, base) {
                    Some(theirs) => {
                        let ours = ours
                            .unwrap_or_else(|| panic!("{d:?}: the runtime counts what we refuse"));
                        assert_eq!(ours, theirs, "{d:?} from {base}");
                        compared += 1;
                    }
                    // The runtime refuses some descriptions for reasons of
                    // creation, not layout (a 3D depth texture, for one):
                    // resource creation refuses them on our side.
                    None => refused += 1,
                }
            }
        }
        eprintln!("footprints: {compared} agree, {refused} refused by the runtime");
        assert!(compared > 1000);
    }

    #[test]
    fn allocation_alignments_match_the_runtime() {
        let Some(device) = device() else {
            return;
        };
        let (mut compared, mut small, mut same, mut under, mut refusals) = (0, 0, 0, 0, 0);
        for base in grid() {
            for (alignment, flags) in [
                (0, D3D12_RESOURCE_FLAG_NONE),
                (SMALL_ALIGNMENT, D3D12_RESOURCE_FLAG_NONE),
                (SMALL_ALIGNMENT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                (SMALL_ALIGNMENT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                (DEFAULT_ALIGNMENT, D3D12_RESOURCE_FLAG_NONE),
            ] {
                let d = D3D12_RESOURCE_DESC {
                    Alignment: alignment,
                    Flags: flags,
                    ..base
                };
                // SAFETY: one description, alive through the call.
                let real = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
                let ours = allocation_info(&d);
                if real.SizeInBytes == u64::MAX {
                    // A 4 KiB alignment the runtime refuses for a
                    // description it takes at 64 KiB is ours to refuse.
                    let plain = D3D12_RESOURCE_DESC { Alignment: 0, ..d };
                    // SAFETY: as above.
                    let at_64k = unsafe { device.GetResourceAllocationInfo(0, &[plain]) };
                    if alignment == SMALL_ALIGNMENT && at_64k.SizeInBytes != u64::MAX {
                        assert!(
                            ours.is_err(),
                            "{d:?}: the runtime refuses 4 KiB, we give it"
                        );
                        refusals += 1;
                    }
                    continue;
                }
                let ours = ours.unwrap_or_else(|e| {
                    panic!(
                        "{d:?}: the runtime gives {} at {}, we refuse: {e}",
                        real.SizeInBytes, real.Alignment
                    )
                });
                assert_eq!(ours.alignment, real.Alignment, "{d:?}");
                compared += 1;
                small += usize::from(real.Alignment == SMALL_ALIGNMENT);
                same += usize::from(ours.size == real.SizeInBytes);
                under += usize::from(ours.size < real.SizeInBytes);
            }
        }
        // Sizes are the driver's: said, not asserted.
        eprintln!(
            "allocation info: {compared} alignments agree ({small} of them 4 KiB, and \
             {refusals} 4 KiB refusals); the size estimate is the driver's for {same}, \
             below it for {under}"
        );
        assert!(compared > 1000 && small > 100 && refusals > 100);
    }
}
