//! `ID3D12RootSignature`: the serialized description parsed, and laid out
//! for each kind of pipeline that can use it.
//!
//! A root signature does not know which stages it will serve, and a
//! stage's block depends on which parameters that stage sees
//! ([`crate::convert::layout`]): a vertex stage sees `VISIBILITY_VERTEX`
//! and `ALL`, a mesh stage `VISIBILITY_MESH` and `ALL`, a compute stage
//! everything. So the root signature is laid out once for each of the
//! three pipelines it can be bound with ([`Kind`]): compute, vertex and
//! pixel, mesh and pixel. Pipelines take their stages' blocks and
//! immediate samplers from there ([`crate::d3d12::pso`]), and lists the
//! offsets their root arguments are written at ([`crate::d3d12::bind`]).
//!
//! A layout that fails (an immediate sampler outside the space the
//! translated shaders bind) fails only the pipelines that would use it:
//! D3D12 makes the root signature, and so does this.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use ash::vk;
use larp_bind::Stage;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, GUID, IUnknownImpl, Interface, implement};

use crate::convert::layout::{Layout, StageLayout};
use crate::convert::root::{Kind as ParamKind, RangeKind, RootSignature as Desc};
use crate::convert::state::Sampler;
use crate::d3d12::device::{Device, Device_Impl};
use crate::d3d12::object::{Base, device_child, hand_out, out_nulled};
use crate::pipeline::StaticSampler;

/// The pipelines a root signature can be bound with, by the stages that
/// bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Compute,
    /// A vertex shader (and a geometry stage, which binds nothing) and a
    /// pixel shader.
    Vertex,
    /// A mesh shader and a pixel shader.
    Mesh,
}

impl Kind {
    /// The stages of the kind that have blocks, in the order their layout
    /// lists them.
    pub fn stages(self) -> &'static [Stage] {
        match self {
            Kind::Compute => &[Stage::Compute],
            Kind::Vertex => &[Stage::Vertex, Stage::Pixel],
            Kind::Mesh => &[Stage::Mesh, Stage::Pixel],
        }
    }

    pub fn bind_point(self) -> vk::PipelineBindPoint {
        match self {
            Kind::Compute => vk::PipelineBindPoint::COMPUTE,
            Kind::Vertex | Kind::Mesh => vk::PipelineBindPoint::GRAPHICS,
        }
    }
}

/// Which heap a table's argument indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TableHeap {
    Views,
    Samplers,
}

/// What a root parameter is, for the list's setters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Param {
    Constants(u32),
    /// A root constant buffer, shader resource or unordered access view.
    Address,
    Table(TableHeap),
}

/// A root signature as the pipelines and lists need it: plain data,
/// shared by the COM object and every pipeline and list that uses it.
pub struct RootInfo {
    pub desc: Desc,
    /// BLAKE3 of the `RTS0` part: two root signatures with one hash lay
    /// out the same.
    pub hash: [u8; 32],
    /// Each root parameter's kind.
    pub params: Vec<Param>,
    layouts: [Result<Layout, String>; 3],
}

impl RootInfo {
    /// The root signature in `blob` (`D3D12SerializeRootSignature`'s
    /// container), laid out for every [`Kind`]; an error where the blob is
    /// no root signature.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let part = crate::convert::root::part(blob, *b"RTS0")?;
        let desc = crate::convert::root::parse_part(part)?;
        Ok(Self::new(desc, *blake3::hash(part).as_bytes()))
    }

    pub fn new(desc: Desc, hash: [u8; 32]) -> Self {
        let lay = |kind: Kind| {
            crate::convert::layout::layout(&desc, kind.stages()).map_err(|e| format!("{e:#}"))
        };
        let params = desc
            .parameters
            .iter()
            .map(|p| match &p.kind {
                ParamKind::Constants { dwords, .. } => Param::Constants(*dwords),
                ParamKind::Cbv(_) | ParamKind::Srv(_) | ParamKind::Uav(_) => Param::Address,
                // D3D12 does not let a table mix samplers with views.
                ParamKind::Table(ranges) => {
                    Param::Table(if ranges.iter().any(|r| r.kind == RangeKind::Sampler) {
                        TableHeap::Samplers
                    } else {
                        TableHeap::Views
                    })
                }
            })
            .collect();
        Self {
            layouts: [lay(Kind::Compute), lay(Kind::Vertex), lay(Kind::Mesh)],
            desc,
            hash,
            params,
        }
    }

    /// The layout for pipelines of `kind`.
    pub fn layout(&self, kind: Kind) -> Result<&Layout> {
        let i = match kind {
            Kind::Compute => 0,
            Kind::Vertex => 1,
            Kind::Mesh => 2,
        };
        self.layouts[i]
            .as_ref()
            .map_err(|e| anyhow!("the root signature has no layout for {kind:?} pipelines: {e}"))
    }

    /// The part of `kind`'s layout for `stage`.
    pub fn stage(&self, kind: Kind, stage: Stage) -> Result<&StageLayout> {
        self.layout(kind)?
            .stage(stage)
            .with_context(|| format!("no {stage:?} stage in a {kind:?} pipeline"))
    }
}

/// A stage's immediate samplers as the engine makes them: sampler `n` at
/// binding `n`, so registers past a gap get a binding each and the gap a
/// plain sampler nothing reads. `limits` are the device's
/// `maxSamplerAnisotropy` and `maxSamplerLodBias`, which D3D12's values
/// are clamped to (`convert::state::sampler` leaves that to the caller).
pub fn static_samplers(layout: &StageLayout, limits: (f32, f32)) -> Result<Vec<StaticSampler>> {
    let Some(&(last, _)) = layout.static_samplers.last() else {
        return Ok(Vec::new());
    };
    let mut out = vec![StaticSampler::default(); last as usize + 1];
    for &(register, s) in &layout.static_samplers {
        out[register as usize] =
            static_sampler(&s, limits).with_context(|| format!("immediate sampler s{register}"))?;
    }
    Ok(out)
}

/// One sampler as the engine makes it; an error for what its
/// [`StaticSampler`] cannot say (minimum and maximum filtering, an
/// unnormalised sampler Vulkan refuses). A static sampler's border is one
/// of D3D12's named colours, which Vulkan names too.
fn static_sampler(s: &Sampler, (max_anisotropy, max_bias): (f32, f32)) -> Result<StaticSampler> {
    ensure!(
        s.reduction == vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        "minimum or maximum filtering: an immediate sampler of this host filters by average only"
    );
    ensure!(
        s.unnormalized_valid(),
        "unnormalised coordinates with filtering Vulkan does not allow with them"
    );
    ensure!(
        s.custom_border.is_none(),
        "a border colour Vulkan has no name for"
    );
    Ok(StaticSampler {
        mag_filter: s.mag_filter,
        min_filter: s.min_filter,
        mipmap_mode: s.mipmap_mode,
        address: s.address,
        mip_lod_bias: s.mip_lod_bias.0.clamp(-max_bias, max_bias),
        max_anisotropy: s.anisotropy.map(|a| (a as f32).min(max_anisotropy)),
        compare: s.compare,
        min_lod: s.min_lod.0,
        max_lod: s.max_lod.0,
        border: s.border_color,
        unnormalized_coordinates: s.unnormalized,
    })
}

/// `ID3D12RootSignature`.
#[implement(ID3D12RootSignature, Agile = false)]
pub struct RootSignature {
    pub base: Base,
    pub device: ComObject<Device>,
    pub info: Arc<RootInfo>,
}

crate::d3d12::abi::object!(RootSignature, RootSignature_Impl, interface1_id3d12rootsignature: ID3D12RootSignature_Vtbl {});

impl Drop for RootSignature {
    fn drop(&mut self) {
        // Nothing of Vulkan: the private data goes now.
        drop(self.base.take());
    }
}

device_child!(RootSignature_Impl);

impl ID3D12RootSignature_Impl for RootSignature_Impl {}

/// The root signature behind `rs`, where it is one of ours.
pub fn of(rs: &ID3D12RootSignature) -> Option<&RootSignature> {
    rs.cast_object_ref::<RootSignature>().ok().map(|r| &**r)
}

impl Device_Impl {
    /// `CreateRootSignature`: `E_INVALIDARG` for a blob that is no root
    /// signature, as D3D12 answers.
    pub(crate) fn create_root_signature(
        &self,
        blob: *const core::ffi::c_void,
        len: usize,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        if blob.is_null() {
            return Err(E_INVALIDARG.into());
        }
        out_nulled(riid, out)?;
        // SAFETY: the caller passes `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), len) };
        let info = RootInfo::parse(bytes).map_err(|e| {
            tracing::warn!(error = %format!("{e:#}"), "CreateRootSignature: refused");
            windows_core::Error::from(E_INVALIDARG)
        })?;
        let rs: ID3D12RootSignature = RootSignature {
            base: Base::default(),
            device: self.to_object(),
            info: Arc::new(info),
        }
        .into_com()
        .into_interface();
        hand_out(&rs, riid, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::root::tests::{encode, host_compute, host_graphics, mvfg};

    #[test]
    fn a_root_signature_is_laid_out_for_each_kind_of_pipeline() {
        let info = RootInfo::parse(&encode(&host_graphics())).unwrap();
        let vs = info.stage(Kind::Vertex, Stage::Vertex).unwrap();
        let ms = info.stage(Kind::Mesh, Stage::Mesh).unwrap();
        // The vertex parameters go to the vertex stage, none to the mesh
        // stage of the same root signature.
        assert_eq!(vs.parameters, [0, 1, 2, 3]);
        assert!(ms.parameters.is_empty());
        // Its vertex and pixel samplers both at s0 have no compute layout:
        // that fails compute pipelines alone.
        assert!(info.layout(Kind::Compute).is_err());
        let info = RootInfo::parse(&encode(&host_compute())).unwrap();
        let cs = info.stage(Kind::Compute, Stage::Compute).unwrap();
        assert_eq!(cs.parameters.len(), info.params.len());
        assert!(info.stage(Kind::Compute, Stage::Pixel).is_err());
    }

    #[test]
    fn each_parameter_knows_the_heap_its_table_indexes() {
        let info = RootInfo::new(mvfg(), [0; 32]);
        assert_eq!(
            info.params,
            [Param::Constants(16), Param::Table(TableHeap::Views)]
        );
        let info = RootInfo::new(host_compute(), [0; 32]);
        assert!(matches!(info.params[0], Param::Constants(64)));
    }

    #[test]
    fn immediate_samplers_fill_the_gaps_between_registers() {
        let mut rs = host_graphics();
        // The pixel stage's two samplers at s0 and s3.
        let pixel: Vec<usize> = rs
            .static_samplers
            .iter()
            .enumerate()
            .filter(|(_, s)| s.visibility == crate::convert::root::Visibility::Pixel)
            .map(|(i, _)| i)
            .collect();
        rs.static_samplers[pixel[1]].register = 3;
        let info = RootInfo::new(rs, [0; 32]);
        let ps = info.stage(Kind::Vertex, Stage::Pixel).unwrap();
        let samplers = static_samplers(ps, (16.0, 15.99)).unwrap();
        assert_eq!(samplers.len(), 4);
        assert!(samplers[3].compare.is_some());
        assert!(samplers[1].compare.is_none());
    }
}
