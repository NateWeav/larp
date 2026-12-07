//! The serialized root signature, parsed.
//!
//! `CreateRootSignature` takes the blob `D3D12SerializeRootSignature` or
//! `D3D12SerializeVersionedRootSignature` made (or a shader's bytecode
//! with one inside): a DXBC container with an `RTS0` part. The part is a
//! header, an array of parameters and an array of static samplers, each
//! found by an offset from the part's start, as DirectX-Headers and DXC
//! (`DxilRootSignature`) lay it out:
//!
//! ```text
//! header        Version (1 = 1.0, 2 = 1.1, 3 = 1.2), NumParameters,
//!               ParametersOffset, NumStaticSamplers, SamplersOffset, Flags
//! parameter     ParameterType, ShaderVisibility, PayloadOffset   (12 bytes)
//! constants     ShaderRegister, RegisterSpace, Num32BitValues
//! descriptor    ShaderRegister, RegisterSpace (, Flags from 1.1)
//! table         NumRanges, RangesOffset
//! range         RangeType, NumDescriptors, BaseShaderRegister,
//!               RegisterSpace (, Flags from 1.1), OffsetInDescriptors
//! sampler       D3D12_STATIC_SAMPLER_DESC (52 bytes; DESC1, 56, in 1.2)
//! ```
//!
//! The blob comes from the title through the layer, so nothing in it is
//! trusted: every offset and count is checked against the part's length,
//! and a malformed blob is an error, never a panic.

use super::F32;
use super::state::{BorderDesc, SamplerDesc};
use anyhow::{Context, Result, bail, ensure};

/// Which version of the description a blob holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Version {
    V1_0,
    V1_1,
    V1_2,
}

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Visibility {
    All,
    Vertex,
    Hull,
    Domain,
    Geometry,
    Pixel,
    Amplification,
    Mesh,
}

impl Visibility {
    fn read(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Visibility::All,
            1 => Visibility::Vertex,
            2 => Visibility::Hull,
            3 => Visibility::Domain,
            4 => Visibility::Geometry,
            5 => Visibility::Pixel,
            6 => Visibility::Amplification,
            7 => Visibility::Mesh,
            _ => bail!("shader visibility {v}"),
        })
    }
}

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RangeKind {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

/// A range of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Range {
    pub kind: RangeKind,
    /// `UINT_MAX` for a range without an end.
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS`. A 1.0 blob has none; D3D12 reads
    /// its ranges as `DESCRIPTORS_VOLATILE` (and `DATA_VOLATILE` for views),
    /// and so they are given here.
    pub flags: u32,
    /// From the table's start, `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND`
    /// (all ones) to follow the previous range.
    pub offset: u32,
}

/// `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND`.
pub const APPEND: u32 = u32::MAX;

/// A root descriptor (a constant, shader resource or unordered access view
/// by address).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Descriptor {
    pub register: u32,
    pub space: u32,
    /// `D3D12_ROOT_DESCRIPTOR_FLAGS`; `DATA_VOLATILE` for a 1.0 blob, as
    /// D3D12 reads one.
    pub flags: u32,
}

/// What a root parameter holds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Constants {
        register: u32,
        space: u32,
        dwords: u32,
    },
    Cbv(Descriptor),
    Srv(Descriptor),
    Uav(Descriptor),
    Table(Vec<Range>),
}

/// A root parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Parameter {
    pub visibility: Visibility,
    pub kind: Kind,
}

/// A static sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StaticSampler {
    /// Its description ([`super::state::sampler`] makes the Vulkan one).
    pub desc: SamplerDesc,
    pub register: u32,
    pub space: u32,
    pub visibility: Visibility,
}

/// A root signature.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RootSignature {
    pub version: Version,
    /// `D3D12_ROOT_SIGNATURE_FLAGS`.
    pub flags: u32,
    pub parameters: Vec<Parameter>,
    pub static_samplers: Vec<StaticSampler>,
}

/// `D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`.
pub const FLAG_INPUT_ASSEMBLER: u32 = 0x1;
/// `D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS`; the other
/// stages' are this shifted (hull 0x4, domain 0x8, geometry 0x10, pixel
/// 0x20), with amplification at 0x100 and mesh at 0x200.
pub const FLAG_DENY_VERTEX: u32 = 0x2;
pub const FLAG_DENY_PIXEL: u32 = 0x20;
pub const FLAG_DENY_AMPLIFICATION: u32 = 0x100;
pub const FLAG_DENY_MESH: u32 = 0x200;
/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`.
pub const FLAG_HEAP_DIRECTLY_INDEXED: u32 = 0x400;
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
pub const FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED: u32 = 0x800;

impl RootSignature {
    /// The input assembler feeds the vertex shader.
    pub fn input_assembler(&self) -> bool {
        self.flags & FLAG_INPUT_ASSEMBLER != 0
    }

    /// Shaders index the view heap themselves (`ResourceDescriptorHeap`).
    pub fn heap_directly_indexed(&self) -> bool {
        self.flags & FLAG_HEAP_DIRECTLY_INDEXED != 0
    }

    /// Shaders index the sampler heap themselves (`SamplerDescriptorHeap`).
    pub fn sampler_heap_directly_indexed(&self) -> bool {
        self.flags & FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED != 0
    }
}

const RTS0: [u8; 4] = *b"RTS0";

/// The root signature in `blob`: a DXBC container with an `RTS0` part.
pub fn parse(blob: &[u8]) -> Result<RootSignature> {
    parse_part(part(blob, RTS0)?)
}

/// The data of part `fourcc` of the DXBC container `blob` (the header's
/// hash is not checked: D3D12 checks it when it takes the blob).
pub fn part(blob: &[u8], fourcc: [u8; 4]) -> Result<&[u8]> {
    ensure!(blob.len() >= 32, "a container of {} bytes", blob.len());
    ensure!(&blob[..4] == b"DXBC", "not a DXBC container");
    let total = read(blob, 24)? as usize;
    ensure!(
        (32..=blob.len()).contains(&total),
        "a container of {total} bytes in {}",
        blob.len()
    );
    let blob = &blob[..total];
    let count = read(blob, 28)? as usize;
    ensure!(count <= (total - 32) / 4, "{count} parts in {total} bytes");
    for i in 0..count {
        let at = read(blob, 32 + 4 * i)? as usize;
        let header = blob
            .get(at..at.checked_add(8).context("a part past the container")?)
            .context("a part past the container")?;
        if header[..4] != fourcc {
            continue;
        }
        let size = read(header, 4)? as usize;
        let start = at + 8;
        return blob
            .get(
                start
                    ..start
                        .checked_add(size)
                        .context("a part past the container")?,
            )
            .context("a part past the container");
    }
    bail!("no {} part", String::from_utf8_lossy(&fourcc))
}

/// A little-endian `u32` at `at`, an error past the end.
fn read(data: &[u8], at: usize) -> Result<u32> {
    let bytes = data
        .get(at..at.checked_add(4).context("an offset past 2^64")?)
        .with_context(|| format!("4 bytes at {at} of {}", data.len()))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// `count` records of `size` bytes at `offset`, each as its dwords.
fn records(data: &[u8], offset: u32, count: u32, size: usize) -> Result<Vec<&[u8]>> {
    let offset = offset as usize;
    let bytes = (count as usize)
        .checked_mul(size)
        .context("a count past 2^64 bytes")?;
    let end = offset.checked_add(bytes).context("an offset past 2^64")?;
    ensure!(
        end <= data.len(),
        "{count} records of {size} bytes at {offset} in {} bytes",
        data.len()
    );
    Ok(data[offset..end].chunks_exact(size).collect())
}

/// The root signature in an `RTS0` part's data.
pub fn parse_part(data: &[u8]) -> Result<RootSignature> {
    let version = match read(data, 0)? {
        1 => Version::V1_0,
        2 => Version::V1_1,
        3 => Version::V1_2,
        v => bail!("root signature version {v}"),
    };
    let flags = read(data, 20)?;
    let with_flags = version >= Version::V1_1;
    let mut parameters = Vec::new();
    for p in records(data, read(data, 8)?, read(data, 4)?, 12)? {
        let kind = read(p, 0)?;
        let visibility = Visibility::read(read(p, 4)?)?;
        let at = read(p, 8)? as usize;
        let field = |i: usize| read(data, at.checked_add(4 * i).context("an offset past 2^64")?);
        let descriptor = || -> Result<Descriptor> {
            Ok(Descriptor {
                register: field(0)?,
                space: field(1)?,
                // D3D12's reading of a 1.0 root descriptor.
                flags: if with_flags { field(2)? } else { 0x2 },
            })
        };
        let kind = match kind {
            0 => {
                let size = if with_flags { 24 } else { 20 };
                let ranges = records(data, field(1)?, field(0)?, size)?
                    .into_iter()
                    .map(|r| range(r, with_flags))
                    .collect::<Result<Vec<_>>>()?;
                Kind::Table(ranges)
            }
            1 => Kind::Constants {
                register: field(0)?,
                space: field(1)?,
                dwords: field(2)?,
            },
            2 => Kind::Cbv(descriptor()?),
            3 => Kind::Srv(descriptor()?),
            4 => Kind::Uav(descriptor()?),
            k => bail!("root parameter type {k}"),
        };
        parameters.push(Parameter { visibility, kind });
    }
    let size = if version >= Version::V1_2 { 56 } else { 52 };
    let static_samplers = records(data, read(data, 16)?, read(data, 12)?, size)?
        .into_iter()
        .map(|s| static_sampler(s, version >= Version::V1_2))
        .collect::<Result<Vec<_>>>()?;
    Ok(RootSignature {
        version,
        flags,
        parameters,
        static_samplers,
    })
}

fn range(r: &[u8], with_flags: bool) -> Result<Range> {
    let kind = match read(r, 0)? {
        0 => RangeKind::Srv,
        1 => RangeKind::Uav,
        2 => RangeKind::Cbv,
        3 => RangeKind::Sampler,
        k => bail!("descriptor range type {k}"),
    };
    let (flags, offset) = if with_flags {
        (read(r, 16)?, read(r, 20)?)
    } else {
        // D3D12's reading of a 1.0 range: descriptors volatile, and the
        // data of views volatile too.
        let flags = if kind == RangeKind::Sampler { 0x1 } else { 0x3 };
        (flags, read(r, 16)?)
    };
    Ok(Range {
        kind,
        count: read(r, 4)?,
        base_register: read(r, 8)?,
        space: read(r, 12)?,
        flags,
        offset,
    })
}

fn static_sampler(s: &[u8], with_flags: bool) -> Result<StaticSampler> {
    let w = |i: usize| read(s, 4 * i);
    let f = |i: usize| -> Result<F32> { Ok(F32(f32::from_bits(w(i)?))) };
    Ok(StaticSampler {
        desc: SamplerDesc {
            filter: w(0)?,
            address: [w(1)?, w(2)?, w(3)?],
            mip_lod_bias: f(4)?,
            max_anisotropy: w(5)?,
            comparison: w(6)?,
            border: BorderDesc::Static(w(7)?),
            min_lod: f(8)?,
            max_lod: f(9)?,
            flags: if with_flags { w(13)? } else { 0 },
        },
        register: w(10)?,
        space: w(11)?,
        visibility: Visibility::read(w(12)?)?,
    })
}

#[cfg(test)]
pub(crate) mod tests;
