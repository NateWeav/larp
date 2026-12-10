//! `ID3D12PipelineState`: the three ways D3D12 makes one
//! (`CreateGraphicsPipelineState`, `CreateComputePipelineState` and
//! `ID3D12Device2::CreatePipelineState` with a stream of subobjects), each
//! read into one [`Desc`] and made by the device's pipeline engine
//! ([`crate::pipeline::Engine`]).
//!
//! **Shaders.** On this host a pipeline's bytecode is SPIR-V, the
//! translator's (it lays a module out as `larp-bind` says and writes
//! [`larp_bind::Notes`] into it). The stage is the module's execution
//! model, which must be the slot's; the stage's block of root arguments
//! and its immediate samplers come from the root signature
//! ([`crate::d3d12::root`]), and the module's notes must agree with them
//! (a mismatch is refused, naming both). Bytecode that is not SPIR-V (DXBC
//! or DXIL in a DXBC container) is refused: nothing else could read it.
//!
//! **Threads.** `larp-gpu` creates pipelines from a pool of workers at
//! once; nothing here takes a lock of its own, and the engine compiles
//! different libraries on the threads that ask ([`crate::pipeline::engine`]).
//!
//! **The cached blob.** The engine keeps what the driver compiled on disk
//! itself ([`crate::pipeline::store`]), library by library, so a pipeline
//! needs nothing handed back to be made fast. `GetCachedBlob` still gives
//! a blob, which `larp-gpu` keeps and hands back in `CachedPSO`
//! (`pipeline/blobs.rs`): a header ([`blob`]) naming the adapter, the
//! driver and this build, and a hash of the description it was made from.
//! A blob passed back is checked as D3D12 checks one, and nothing else is
//! done with it: of another adapter, `D3D12_ERROR_ADAPTER_NOT_FOUND`; of
//! another driver or build, or damaged, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`;
//! of another description, `E_INVALIDARG` (vkd3d-proton's
//! `d3d12_cached_pipeline_state_validate` answers the same). `larp-gpu`
//! then makes the pipeline without it and keeps the new blob.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use larp_bind::{Notes, Stage};
use windows::Win32::Foundation::{
    D3D12_ERROR_ADAPTER_NOT_FOUND, D3D12_ERROR_DRIVER_VERSION_MISMATCH, E_INVALIDARG,
};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, ID3DBlob_Impl, ID3DBlob_Vtbl};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows_core::{ComObject, GUID, HRESULT, IUnknownImpl, Interface, implement};

use crate::convert::state::{self as cs, InputElement};
use crate::d3d12::device::{Device, Device_Impl};
use crate::d3d12::object::{Base, device_child, hand_out, hresult, out_nulled};
use crate::d3d12::root::{self, Kind, RootInfo};
use crate::pipeline::{
    self as pl, ComputeDesc, Geometry, GraphicsDesc, Pipeline, PrimitiveClass, Shader,
};

// ---------------------------------------------------------------------
// The description, from any of the three forms.

/// A pipeline state's description as the three creation calls give it,
/// with D3D12's defaults for what a stream leaves out.
pub struct Desc<'a> {
    pub root: Option<ID3D12RootSignature>,
    pub vs: Option<&'a [u8]>,
    pub ps: Option<&'a [u8]>,
    pub gs: Option<&'a [u8]>,
    pub ms: Option<&'a [u8]>,
    pub cs: Option<&'a [u8]>,
    pub blend: D3D12_BLEND_DESC,
    pub sample_mask: u32,
    pub raster: cs::Raster,
    pub depth: cs::DepthStencil,
    pub input: Vec<InputElement>,
    pub strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub targets: Vec<DXGI_FORMAT>,
    pub dsv: DXGI_FORMAT,
    pub samples: DXGI_SAMPLE_DESC,
    pub cached: &'a [u8],
    pub flags: D3D12_PIPELINE_STATE_FLAGS,
}

/// `CD3DX12_BLEND_DESC(D3D12_DEFAULT)`: what a stream without a blend
/// subobject has.
pub fn default_blend() -> D3D12_BLEND_DESC {
    let rt = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: false.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    D3D12_BLEND_DESC {
        AlphaToCoverageEnable: false.into(),
        IndependentBlendEnable: false.into(),
        RenderTarget: [rt; 8],
    }
}

/// `CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT)`.
pub fn default_raster() -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_BACK,
        DepthClipEnable: true.into(),
        ..Default::default()
    }
}

/// `CD3DX12_DEPTH_STENCIL_DESC1(D3D12_DEFAULT)`: depth tested and
/// written, `LESS`, no stencil.
pub fn default_depth() -> D3D12_DEPTH_STENCIL_DESC1 {
    let face = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_KEEP,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_LESS,
        StencilEnable: false.into(),
        StencilReadMask: 0xff,
        StencilWriteMask: 0xff,
        FrontFace: face,
        BackFace: face,
        DepthBoundsTestEnable: false.into(),
    }
}

impl Default for Desc<'_> {
    fn default() -> Self {
        Self {
            root: None,
            vs: None,
            ps: None,
            gs: None,
            ms: None,
            cs: None,
            blend: default_blend(),
            sample_mask: u32::MAX,
            raster: cs::raster(&default_raster()),
            depth: cs::depth_stencil1(&default_depth()),
            input: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: Vec::new(),
            dsv: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            cached: &[],
            flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        }
    }
}

/// A stage's bytecode, `None` where the slot is empty.
///
/// # Safety
/// The bytecode points to `BytecodeLength` bytes alive for `'a`.
unsafe fn code<'a>(b: &D3D12_SHADER_BYTECODE) -> Option<&'a [u8]> {
    if b.pShaderBytecode.is_null() || b.BytecodeLength == 0 {
        return None;
    }
    // SAFETY: the caller's word.
    Some(unsafe { std::slice::from_raw_parts(b.pShaderBytecode.cast(), b.BytecodeLength) })
}

/// The cached blob's bytes, empty where there is none.
///
/// # Safety
/// As [`code`].
unsafe fn cached<'a>(c: &D3D12_CACHED_PIPELINE_STATE) -> &'a [u8] {
    if c.pCachedBlob.is_null() || c.CachedBlobSizeInBytes == 0 {
        return &[];
    }
    // SAFETY: the caller's word.
    unsafe { std::slice::from_raw_parts(c.pCachedBlob.cast(), c.CachedBlobSizeInBytes) }
}

/// The input layout's elements, owned.
///
/// # Safety
/// The layout points to `NumElements` elements with names (or null).
unsafe fn elements(l: &D3D12_INPUT_LAYOUT_DESC) -> Vec<InputElement> {
    if l.pInputElementDescs.is_null() || l.NumElements == 0 {
        return Vec::new();
    }
    // SAFETY: the caller's word.
    unsafe {
        cs::input_elements(std::slice::from_raw_parts(
            l.pInputElementDescs,
            l.NumElements as usize,
        ))
    }
}

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC` read.
///
/// # Safety
/// Every pointer in `d` is valid for `'a`, as D3D12's caller promises.
pub unsafe fn graphics_desc<'a>(d: &'a D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Result<Desc<'a>> {
    // SAFETY: the caller's word, for each pointer read.
    unsafe {
        ensure!(
            code(&d.HS).is_none() && code(&d.DS).is_none(),
            "hull and domain shaders: tessellation is not translated"
        );
        ensure!(
            d.StreamOutput.NumEntries == 0,
            "stream output is not supported"
        );
        let n = d.NumRenderTargets.min(8) as usize;
        Ok(Desc {
            root: (*d.pRootSignature).clone(),
            vs: code(&d.VS),
            ps: code(&d.PS),
            gs: code(&d.GS),
            blend: d.BlendState,
            sample_mask: d.SampleMask,
            raster: cs::raster(&d.RasterizerState),
            depth: cs::depth_stencil(&d.DepthStencilState),
            input: elements(&d.InputLayout),
            strip_cut: d.IBStripCutValue,
            topology: d.PrimitiveTopologyType,
            targets: d.RTVFormats[..n].to_vec(),
            dsv: d.DSVFormat,
            samples: d.SampleDesc,
            cached: cached(&d.CachedPSO),
            flags: d.Flags,
            ..Desc::default()
        })
    }
}

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC` read.
///
/// # Safety
/// As [`graphics_desc`].
pub unsafe fn compute_desc<'a>(d: &'a D3D12_COMPUTE_PIPELINE_STATE_DESC) -> Desc<'a> {
    // SAFETY: the caller's word.
    unsafe {
        Desc {
            root: (*d.pRootSignature).clone(),
            cs: code(&d.CS),
            cached: cached(&d.CachedPSO),
            flags: d.Flags,
            ..Desc::default()
        }
    }
}

// ---------------------------------------------------------------------
// The stream.

/// A subobject's name, for errors.
pub fn subobject_name(t: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE) -> String {
    let name = match t.0 {
        0 => "ROOT_SIGNATURE",
        1 => "VS",
        2 => "PS",
        3 => "DS",
        4 => "HS",
        5 => "GS",
        6 => "CS",
        7 => "STREAM_OUTPUT",
        8 => "BLEND",
        9 => "SAMPLE_MASK",
        10 => "RASTERIZER",
        11 => "DEPTH_STENCIL",
        12 => "INPUT_LAYOUT",
        13 => "IB_STRIP_CUT_VALUE",
        14 => "PRIMITIVE_TOPOLOGY",
        15 => "RENDER_TARGET_FORMATS",
        16 => "DEPTH_STENCIL_FORMAT",
        17 => "SAMPLE_DESC",
        18 => "NODE_MASK",
        19 => "CACHED_PSO",
        20 => "FLAGS",
        21 => "DEPTH_STENCIL1",
        22 => "VIEW_INSTANCING",
        24 => "AS",
        25 => "MS",
        26 => "DEPTH_STENCIL2",
        27 => "RASTERIZER1",
        28 => "RASTERIZER2",
        n => return format!("subobject type {n}"),
    };
    format!("D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_{name}")
}

/// The size and alignment of a subobject's payload, as `d3dx12.h` lays the
/// stream out (`CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT`: the type, then
/// the payload at its own alignment, the whole aligned to a pointer).
fn payload(t: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE) -> Result<(usize, usize)> {
    fn of<T>() -> (usize, usize) {
        (size_of::<T>(), align_of::<T>())
    }
    Ok(match t.0 {
        0 => of::<*mut core::ffi::c_void>(),
        1..=6 | 24 | 25 => of::<D3D12_SHADER_BYTECODE>(),
        7 => of::<D3D12_STREAM_OUTPUT_DESC>(),
        8 => of::<D3D12_BLEND_DESC>(),
        9 | 13 | 14 | 16 | 18 | 20 => of::<u32>(),
        10 => of::<D3D12_RASTERIZER_DESC>(),
        11 => of::<D3D12_DEPTH_STENCIL_DESC>(),
        12 => of::<D3D12_INPUT_LAYOUT_DESC>(),
        15 => of::<D3D12_RT_FORMAT_ARRAY>(),
        17 => of::<DXGI_SAMPLE_DESC>(),
        19 => of::<D3D12_CACHED_PIPELINE_STATE>(),
        21 => of::<D3D12_DEPTH_STENCIL_DESC1>(),
        22 => of::<D3D12_VIEW_INSTANCING_DESC>(),
        26 => of::<D3D12_DEPTH_STENCIL_DESC2>(),
        27 => of::<D3D12_RASTERIZER_DESC1>(),
        28 => of::<D3D12_RASTERIZER_DESC2>(),
        _ => bail!("{}: not a subobject D3D12 knows", subobject_name(t)),
    })
}

/// The subobjects of a stream of `bytes`: each one's type and the offset
/// of its payload. An error for a type D3D12 does not have, one given
/// twice (D3D12 refuses both), and a stream that ends inside a subobject.
pub fn subobjects(bytes: &[u8]) -> Result<Vec<(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, usize)>> {
    const POINTER: usize = align_of::<*const u8>();
    let mut out: Vec<(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, usize)> = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let word = bytes
            .get(at..at + 4)
            .with_context(|| format!("a subobject's type cut off at byte {at}"))?;
        let t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(i32::from_le_bytes(word.try_into()?));
        let (size, align) = payload(t)?;
        ensure!(
            out.iter().all(|&(seen, _)| seen != t),
            "{} given twice",
            subobject_name(t)
        );
        let start = (at + 4).next_multiple_of(align);
        let end = start + size;
        ensure!(
            end <= bytes.len(),
            "{} at byte {at} runs past the stream's {} bytes",
            subobject_name(t),
            bytes.len()
        );
        out.push((t, start));
        at = end.next_multiple_of(POINTER);
    }
    Ok(out)
}

/// A value of `T` at `at` in `bytes`, which [`subobjects`] checked holds
/// it.
fn read<T: Copy>(bytes: &[u8], at: usize) -> T {
    assert!(at + size_of::<T>() <= bytes.len());
    // SAFETY: in bounds (above); `T` is a plain D3D12 structure, for which
    // any bytes the caller gave are its value.
    unsafe { bytes.as_ptr().add(at).cast::<T>().read_unaligned() }
}

/// A pipeline state stream read, with D3D12's defaults for what it leaves
/// out. Every subobject `larp-gpu` passes is read; those this host cannot
/// honour are refused by name (tessellation, stream output, view
/// instancing, amplification shaders).
///
/// # Safety
/// The pointers inside the stream's subobjects are valid for `'a`, as
/// D3D12's caller promises.
pub unsafe fn stream_desc<'a>(bytes: &'a [u8]) -> Result<Desc<'a>> {
    let mut d = Desc::default();
    for (t, at) in subobjects(bytes)? {
        // SAFETY: each payload is of its type ([`payload`]), and its
        // pointers the caller's to vouch for.
        unsafe {
            match t {
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => {
                    let raw: *mut core::ffi::c_void = read(bytes, at);
                    d.root = ID3D12RootSignature::from_raw_borrowed(&raw).cloned();
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS => d.vs = code(&read(bytes, at)),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS => d.ps = code(&read(bytes, at)),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS => d.gs = code(&read(bytes, at)),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => d.ms = code(&read(bytes, at)),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS => d.cs = code(&read(bytes, at)),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS => {
                    ensure!(
                        code(&read(bytes, at)).is_none(),
                        "{}: tessellation and amplification shaders are not translated",
                        subobject_name(t)
                    );
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT => {
                    let so: D3D12_STREAM_OUTPUT_DESC = read(bytes, at);
                    ensure!(
                        so.NumEntries == 0,
                        "{}: stream output is not supported",
                        subobject_name(t)
                    );
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => d.blend = read(bytes, at),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK => d.sample_mask = read(bytes, at),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => {
                    d.raster = cs::raster(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 => {
                    d.raster = cs::raster1(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2 => {
                    d.raster = cs::raster2(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
                    d.depth = cs::depth_stencil(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
                    d.depth = cs::depth_stencil1(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2 => {
                    d.depth = cs::depth_stencil2(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
                    d.input = elements(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE => {
                    d.strip_cut = read(bytes, at)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY => {
                    d.topology = read(bytes, at)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
                    let f: D3D12_RT_FORMAT_ARRAY = read(bytes, at);
                    d.targets = f.RTFormats[..f.NumRenderTargets.min(8) as usize].to_vec();
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => d.dsv = read(bytes, at),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => d.samples = read(bytes, at),
                // One adapter: every node mask is node 0's.
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK => {}
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO => {
                    d.cached = cached(&read(bytes, at))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => d.flags = read(bytes, at),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING => {
                    let v: D3D12_VIEW_INSTANCING_DESC = read(bytes, at);
                    ensure!(
                        v.ViewInstanceCount == 0,
                        "{}: view instancing is not supported",
                        subobject_name(t)
                    );
                }
                _ => bail!("{}: not read by this host", subobject_name(t)),
            }
        }
    }
    Ok(d)
}

// ---------------------------------------------------------------------
// Shaders.

/// SPIR-V's execution models of the stages translated.
fn stage_of_model(model: u32) -> Option<Stage> {
    Some(match model {
        0 => Stage::Vertex,
        3 => Stage::Geometry,
        4 => Stage::Pixel,
        5 => Stage::Compute,
        5365 => Stage::Mesh,
        _ => return None,
    })
}

/// The words of a SPIR-V module in `bytes`; an error, saying what it is,
/// where it is not one.
pub fn spirv_words(slot: &str, bytes: &[u8]) -> Result<Vec<u32>> {
    if bytes.starts_with(b"DXBC") {
        bail!(
            "the {slot} bytecode is a DXBC container (DXBC or DXIL): this host runs SPIR-V only, \
             as the translator emits for it"
        );
    }
    ensure!(
        bytes.len() >= 20 && bytes.len().is_multiple_of(4),
        "the {slot} bytecode is {} bytes: not a SPIR-V module",
        bytes.len()
    );
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    ensure!(
        words[0] == larp_bind::SPIRV_MAGIC,
        "the {slot} bytecode starts {:#010x}: not a SPIR-V module",
        words[0]
    );
    Ok(words)
}

/// The stage of a module's one entry point, which must be named `main`
/// (what the engine names: `crate::pipeline::engine`).
pub fn entry_stage(words: &[u32]) -> Result<Stage> {
    let mut found = None;
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        ensure!(
            n > 0 && at + n <= words.len(),
            "an instruction runs past the module's end"
        );
        let op = words[at] & 0xffff;
        // OpFunction: no entry point after it.
        if op == 54 {
            break;
        }
        if op == 15 {
            ensure!(found.is_none(), "more than one entry point");
            ensure!(n >= 4, "a short OpEntryPoint");
            let name: Vec<u8> = words[at + 3..at + n]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            ensure!(
                name == b"main",
                "the entry point is named {:?}, not \"main\"",
                String::from_utf8_lossy(&name)
            );
            let model = words[at + 1];
            found = Some(
                stage_of_model(model)
                    .with_context(|| format!("execution model {model}: no stage translated"))?,
            );
        }
        at += n;
    }
    found.context("no entry point")
}

/// The locations a fragment shader's outputs lie at, as bits: each
/// `Output` variable's `Location`. `None` where one is not a scalar or a
/// vector (an array or a block spans locations this does not count) or
/// the module cannot be read.
fn pixel_outputs(words: &[u32]) -> Option<u32> {
    use std::collections::HashMap;
    if words.len() < 5 {
        return None;
    }
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut plain: std::collections::HashSet<u32> = Default::default();
    let mut pointee: HashMap<u32, u32> = HashMap::new();
    let mut outputs: Vec<u32> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        let i = &words[at..at + n];
        match i[0] & 0xffff {
            // OpDecorate %id Location n
            71 if n >= 4 && i[2] == 30 => {
                location.insert(i[1], i[3]);
            }
            // OpMemberDecorate %struct m Location n: outputs in a block,
            // not counted here.
            72 if n >= 5 && i[3] == 30 => return None,
            // OpTypeBool, OpTypeInt, OpTypeFloat, OpTypeVector
            20..=23 => {
                plain.insert(i[1]);
            }
            // OpTypePointer %id Output %type
            32 if n >= 4 && i[2] == 3 => {
                pointee.insert(i[1], i[3]);
            }
            // OpVariable %type %id Output
            59 if n >= 4 && i[3] == 3 => outputs.push(i[2]),
            // OpFunction: the declarations are over.
            54 => break,
            _ => {}
        }
        at += n;
    }
    let mut ptr_of: HashMap<u32, u32> = HashMap::new();
    // The variables' pointer types, read again: an OpVariable's first
    // word after the opcode is its type.
    at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            break;
        }
        let i = &words[at..at + n];
        if i[0] & 0xffff == 59 && n >= 4 && i[3] == 3 {
            ptr_of.insert(i[2], i[1]);
        }
        if i[0] & 0xffff == 54 {
            break;
        }
        at += n;
    }
    let mut bits = 0u32;
    for v in outputs {
        // Built-ins (depth, sample mask) have no location.
        let Some(&l) = location.get(&v) else { continue };
        let ty = pointee.get(ptr_of.get(&v)?)?;
        if !plain.contains(ty) || l >= 32 {
            return None;
        }
        bits |= 1 << l;
    }
    Some(bits)
}

/// Rewrites a fragment shader's `Location 1` output variable(s) to
/// `Location 0, Index 1` for dual-source blending (`SRC1_*` blend factors):
/// D3D12 binds `SV_Target1` as the second blend source of render target 0
/// when the pipeline's blend state names one, while Vulkan requires the
/// variable to be decorated with `Location 0` and `Index 1` (and forbids
/// any fragment output at `Location >= maxFragmentDualSrcAttachments`).
///
/// Returns `None` where the module has no `Location 1` `Output` variable,
/// already carries an `Index` decoration on an output, uses member
/// locations in an output block, or cannot be read.
fn dual_source_outputs(words: &[u32]) -> Option<Vec<u32>> {
    use std::collections::HashSet;
    if words.len() < 5 {
        return None;
    }
    let mut outputs: HashSet<u32> = HashSet::new();
    let mut indexed: HashSet<u32> = HashSet::new();
    let mut loc1: Vec<u32> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        let i = &words[at..at + n];
        match i[0] & 0xffff {
            // OpDecorate %id Location 1
            71 if n >= 4 && i[2] == 30 && i[3] == 1 => loc1.push(i[1]),
            // OpDecorate %id Index n
            71 if n >= 4 && i[2] == 32 => {
                indexed.insert(i[1]);
            }
            // OpMemberDecorate %struct m (Location | Index) n
            72 if n >= 5 && matches!(i[3], 30 | 32) => return None,
            // OpVariable %type %id Output
            59 if n >= 4 && i[3] == 3 => {
                outputs.insert(i[2]);
            }
            // OpFunction: declarations are over.
            54 => break,
            _ => {}
        }
        at += n;
    }
    if outputs.iter().any(|v| indexed.contains(v)) {
        return None;
    }
    let to_patch: HashSet<u32> = loc1.into_iter().filter(|v| outputs.contains(v)).collect();
    if to_patch.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(words.len() + to_patch.len() * 4);
    out.extend_from_slice(&words[..5]);
    at = 5;
    let mut in_header = true;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        let i = &words[at..at + n];
        let op = i[0] & 0xffff;
        if op == 54 {
            in_header = false;
        }
        if in_header && op == 71 && n >= 4 && i[2] == 30 && i[3] == 1 && to_patch.contains(&i[1]) {
            // OpDecorate %id Location 0, followed by OpDecorate %id Index 1.
            out.extend_from_slice(&[i[0], i[1], 30, 0]);
            out.extend_from_slice(&[(4 << 16) | 71, i[1], 32, 1]);
        } else {
            out.extend_from_slice(i);
        }
        at += n;
    }
    Some(out)
}

/// What a stage's [`Shader`] is made of: its module's bytes (their
/// BLAKE3), its slot, the root signature (its hash), the pipeline's kind,
/// the sampler limits its immediate samplers are made within, and whether
/// a pixel shader's `Location 1` output is rewritten as dual-source
/// (`Location 0, Index 1`).
type StageKey = ([u8; 32], Stage, Kind, [u8; 32], u32, u32, bool);

/// The stages made, by what they are made of, while a pipeline state holds
/// them: the title makes thousands of pipeline states over far fewer
/// stages, and each was parsed (entry point, notes twice), copied and
/// hashed again for every one.
#[derive(Default)]
struct Stages {
    made: std::collections::HashMap<StageKey, (std::sync::Weak<Shader>, Notes)>,
    /// The entries at the last sweep of those let go.
    swept: usize,
}

static STAGES: std::sync::Mutex<Option<Stages>> = std::sync::Mutex::new(None);

/// A stage's [`Shader`], from its bytecode in the slot of `slot`, laid out
/// with the root signature's block and immediate samplers for `kind`, and
/// its notes: the one made already for the same bytes, slot, root
/// signature and kind while it is held ([`Stages`]).
fn shader(
    slot: Stage,
    bytes: &[u8],
    root: &RootInfo,
    kind: Kind,
    limits: (f32, f32),
    dual_source: bool,
) -> Result<(Arc<Shader>, Notes)> {
    let dual_source = dual_source && slot == Stage::Pixel;
    let hash = *blake3::hash(bytes).as_bytes();
    let key = (
        hash,
        slot,
        kind,
        root.hash,
        limits.0.to_bits(),
        limits.1.to_bits(),
        dual_source,
    );
    {
        let stages = STAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((made, notes)) = stages.as_ref().and_then(|s| s.made.get(&key))
            && let Some(shader) = made.upgrade()
        {
            return Ok((shader, notes.clone()));
        }
    }
    let (shader, notes) = make_shader(slot, bytes, root, kind, limits, hash, dual_source)?;
    let mut stages = STAGES.lock().unwrap_or_else(|e| e.into_inner());
    let stages = stages.get_or_insert_with(Stages::default);
    stages
        .made
        .insert(key, (Arc::downgrade(&shader), notes.clone()));
    if stages.made.len() >= 2 * stages.swept.max(1024) {
        stages.made.retain(|_, (made, _)| made.strong_count() > 0);
        stages.swept = stages.made.len();
    }
    Ok((shader, notes))
}

/// [`shader`]'s making, the bytes' hash known.
fn make_shader(
    slot: Stage,
    bytes: &[u8],
    root: &RootInfo,
    kind: Kind,
    limits: (f32, f32),
    mut hash: [u8; 32],
    dual_source: bool,
) -> Result<(Arc<Shader>, Notes)> {
    let name = format!("{slot:?}");
    let mut words = spirv_words(&name, bytes)?;
    let stage = entry_stage(&words).with_context(|| format!("the {name} shader"))?;
    ensure!(stage == slot, "the {name} slot holds a {stage:?} shader");
    let notes = Notes::read(&words).context("the module's notes")?;
    if dual_source
        && stage == Stage::Pixel
        && let Some(patched) = dual_source_outputs(&words)
    {
        let mut h = blake3::Hasher::new();
        for &w in &patched {
            h.update(&w.to_le_bytes());
        }
        hash = *h.finalize().as_bytes();
        words = patched;
    }
    // Reads of a committed intersection that D3D12 allows with none
    // and SPIR-V does not ([`crate::d3d12::rayquery`]). The module and
    // so its hash change: pipelines kept from before are not reused.
    if let Some(guarded) = crate::d3d12::rayquery::guard_committed_reads(&words) {
        hash = crate::pipeline::desc::hash_words(&guarded);
        words = guarded;
    }
    if stage == Stage::Geometry {
        // The geometry stage of rectangle lists binds nothing.
        ensure!(
            notes.block.is_none_or(|(size, _)| size == 0),
            "the geometry shader reads root arguments, which that stage does not have"
        );
        let block = larp_bind::block(Stage::Geometry, &[]);
        return Ok((
            Arc::new(Shader::with_hash(stage, words, block, hash)),
            notes,
        ));
    }
    let layout = root.stage(kind, stage)?;
    if !layout.agrees(&notes) {
        let (size, indirect) = notes
            .block
            .unwrap_or((layout.block.size, layout.block.indirect));
        bail!(
            "the {name} shader reads a block of {size} bytes{} and declares {} immediate samplers; \
             the root signature lays out a block of {} bytes{} and immediate samplers at s{:?} for it",
            if indirect { " through its address" } else { "" },
            notes.static_samplers,
            layout.block.size,
            if layout.block.indirect {
                " through its address"
            } else {
                ""
            },
            layout
                .static_samplers
                .iter()
                .map(|(r, _)| *r)
                .collect::<Vec<_>>()
        );
    }
    let samplers = root::static_samplers(layout, limits)?;
    let shader =
        Shader::with_hash(stage, words, layout.block.clone(), hash).with_static_samplers(samplers);
    Ok((Arc::new(shader), notes))
}

/// The Vulkan format of a render target or depth-stencil view of `f`:
/// `UNDEFINED` for `UNKNOWN`. `D24_UNORM_S8_UINT` is optional in Vulkan
/// (absent on AMD), and a device without it as a depth attachment draws
/// to `D32_SFLOAT_S8_UINT` in its place: the textures part makes the
/// image in the same format, with this function.
pub fn attachment_format(core: &crate::d3d12::core::Core, f: DXGI_FORMAT) -> Result<vk::Format> {
    if f == DXGI_FORMAT_UNKNOWN {
        return Ok(vk::Format::UNDEFINED);
    }
    let info = crate::convert::format::info(f);
    ensure!(
        info.vk != vk::Format::UNDEFINED,
        "format {} has no Vulkan format",
        f.0
    );
    if info.vk == vk::Format::D24_UNORM_S8_UINT {
        // SAFETY: the device's own physical device.
        let props = unsafe {
            core.vk
                .instance()
                .raw()
                .get_physical_device_format_properties(core.vk.adapter.physical, info.vk)
        };
        if !props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Ok(vk::Format::D32_SFLOAT_S8_UINT);
        }
    }
    Ok(info.vk)
}

// ---------------------------------------------------------------------
// The cached blob.

const BLOB_MAGIC: [u8; 4] = *b"LVKP";
const BLOB_VERSION: u32 = 1;
/// The bytes of a blob ([`blob`]).
pub const BLOB_BYTES: usize = 112;

/// What a blob says of the build that made it: the crate's version and
/// the blob's format.
fn build() -> [u8; 8] {
    let h = blake3::hash(format!("{} {BLOB_VERSION}", env!("CARGO_PKG_VERSION")).as_bytes());
    h.as_bytes()[..8].try_into().expect("8 bytes")
}

/// A pipeline's cached blob: magic, format version (4 + 4); vendor and
/// device id, driver version and id (16); the driver's pipeline cache UUID
/// and the device UUID (32); the build (8); the description's hash (32);
/// a checksum of all before it (16).
pub fn blob(identity: &crate::Identity, description: &[u8; 32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(BLOB_BYTES);
    b.extend(BLOB_MAGIC);
    b.extend(BLOB_VERSION.to_le_bytes());
    b.extend(identity.vendor_id.to_le_bytes());
    b.extend(identity.device_id.to_le_bytes());
    b.extend(identity.driver_version.to_le_bytes());
    b.extend(identity.driver_id.to_le_bytes());
    b.extend(identity.pipeline_cache_uuid);
    b.extend(identity.device_uuid);
    b.extend(build());
    b.extend(description);
    let sum = blake3::hash(&b);
    b.extend(&sum.as_bytes()[..16]);
    debug_assert_eq!(b.len(), BLOB_BYTES);
    b
}

/// Whether `b` is a blob of this adapter, driver and build for the
/// description of `description`, answered as D3D12 answers (the module's
/// notes).
pub fn check_blob(
    b: &[u8],
    identity: &crate::Identity,
    description: &[u8; 32],
) -> std::result::Result<(), HRESULT> {
    let mine = blob(identity, description);
    if b.len() != BLOB_BYTES
        || b[..4] != BLOB_MAGIC
        || blake3::hash(&b[..BLOB_BYTES - 16]).as_bytes()[..16] != b[BLOB_BYTES - 16..]
    {
        // Damaged, or not ours.
        return Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    }
    // Vendor, device and device UUID: the adapter.
    if b[8..16] != mine[8..16] || b[40..56] != mine[40..56] {
        return Err(D3D12_ERROR_ADAPTER_NOT_FOUND);
    }
    // Format, driver, cache UUID, build.
    if b[4..8] != mine[4..8] || b[16..40] != mine[16..40] || b[56..64] != mine[56..64] {
        return Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    }
    if b[64..96] != mine[64..96] {
        return Err(E_INVALIDARG);
    }
    Ok(())
}

/// A blob of bytes (`ID3DBlob`).
#[implement(ID3DBlob, Agile = false)]
pub struct Blob(pub Vec<u8>);

crate::d3d12::abi::object!(Blob, Blob_Impl, interface1_id3dblob: ID3DBlob_Vtbl {});

impl ID3DBlob_Impl for Blob_Impl {
    fn GetBufferPointer(&self) -> *mut core::ffi::c_void {
        self.0.as_ptr().cast_mut().cast()
    }
    fn GetBufferSize(&self) -> usize {
        self.0.len()
    }
}

// ---------------------------------------------------------------------
// The object.

/// An error with the `HRESULT` D3D12 answers it with.
#[derive(Debug)]
struct Code(HRESULT);

impl std::fmt::Display for Code {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", windows_core::Error::from(self.0).message())
    }
}

impl std::error::Error for Code {}

/// `ID3D12PipelineState`.
#[implement(ID3D12PipelineState, Agile = false)]
pub struct PipelineState {
    pub base: Base,
    pub device: ComObject<Device>,
    pub kind: Kind,
    /// Taken by `Drop`.
    pub pipeline: Option<Pipeline>,
    /// The root signature it was made with.
    pub root: Arc<RootInfo>,
    /// For draws: the strip cut, and whether the list sets it instead
    /// (`DYNAMIC_INDEX_BUFFER_STRIP_CUT`).
    pub strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub dynamic_strip_cut: bool,
    /// `DYNAMIC_DEPTH_BIAS`: `RSSetDepthBias` changes the bias drawn with
    /// until the pipeline state is set again.
    pub dynamic_depth_bias: bool,
    blob: Vec<u8>,
    /// A draw with it was skipped for its render targets, and said so
    /// ([`crate::d3d12::draw`]): once per pipeline state.
    pub(crate) skipped: std::sync::atomic::AtomicBool,
    /// Its name as the breadcrumbs keep it ([`PipelineState::label`]).
    label: std::sync::OnceLock<Arc<str>>,
}

crate::d3d12::abi::object!(
    PipelineState,
    PipelineState_Impl,
    interface1_id3d12pipelinestate: ID3D12PipelineState_Vtbl { pso_out }
);

impl PipelineState {
    pub fn pipeline(&self) -> &Pipeline {
        self.pipeline.as_ref().expect("taken only by drop")
    }

    /// Its name (`SetName`; the layer names a pipeline state by the
    /// title's shaders in it), read once it has one and shared after:
    /// what a list's breadcrumbs keep of it ([`crate::d3d12::crumbs`]),
    /// a reference count rather than a string per list.
    pub fn label(&self) -> Option<Arc<str>> {
        if let Some(l) = self.label.get() {
            return Some(l.clone());
        }
        let name: Arc<str> = self.base.name()?.into();
        Some(self.label.get_or_init(|| name).clone())
    }
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        // Its Vulkan pipelines go once no submitted work may use them.
        let pipeline = self.pipeline.take();
        let private = self.base.take();
        self.device.core.retire(move |_| {
            drop(pipeline);
            drop(private);
        });
    }
}

device_child!(PipelineState_Impl);

impl ID3D12Pageable_Impl for PipelineState_Impl {}

impl ID3D12PipelineState_Impl for PipelineState_Impl {
    fn GetCachedBlob(&self) -> windows_core::Result<ID3DBlob> {
        Ok(Blob(self.blob.clone()).into_com().into_interface())
    }
}

/// The pipeline state behind `pso`, where it is one of ours.
pub fn of(pso: &ID3D12PipelineState) -> Option<ComObject<PipelineState>> {
    pso.cast_object::<PipelineState>().ok()
}

/// What the pipeline engine of a device of ours did since it was made;
/// `None` for any other device.
pub fn engine_counts(device: &ID3D12Device) -> Option<pl::Counts> {
    let device = device.cast_object_ref::<Device>().ok()?;
    Some(device.core.engine.counts())
}

/// Waits until every optimised link the pipeline engine of a device of
/// ours was asked for is made; nothing for any other device.
pub fn engine_wait_optimised(device: &ID3D12Device) {
    if let Ok(device) = device.cast_object_ref::<Device>() {
        device.core.engine.wait_optimised();
    }
}

/// The device's `maxSamplerAnisotropy` and `maxSamplerLodBias`.
fn sampler_limits(core: &crate::d3d12::core::Core) -> (f32, f32) {
    // SAFETY: the device's own physical device.
    let p = unsafe {
        core.vk
            .instance()
            .raw()
            .get_physical_device_properties(core.vk.adapter.physical)
    };
    (
        p.limits.max_sampler_anisotropy,
        p.limits.max_sampler_lod_bias,
    )
}

/// The flags this host honours: `TOOL_DEBUG` (nothing to do),
/// `DYNAMIC_INDEX_BUFFER_STRIP_CUT` and `DYNAMIC_DEPTH_BIAS` (the list may
/// change the cut and the bias: depth bias is a dynamic state of every
/// pipeline of the engine).
fn check_flags(flags: D3D12_PIPELINE_STATE_FLAGS) -> Result<()> {
    let known = D3D12_PIPELINE_STATE_FLAG_TOOL_DEBUG.0
        | D3D12_PIPELINE_STATE_FLAG_DYNAMIC_INDEX_BUFFER_STRIP_CUT.0
        | D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS.0;
    ensure!(
        flags.0 & !known == 0,
        "pipeline state flags {:#x}: only TOOL_DEBUG, DYNAMIC_INDEX_BUFFER_STRIP_CUT and \
         DYNAMIC_DEPTH_BIAS are honoured",
        flags.0
    );
    Ok(())
}

impl Device_Impl {
    /// Makes the pipeline state `d` describes.
    fn make(&self, d: &Desc<'_>) -> Result<PipelineState> {
        let core = &self.core;
        check_flags(d.flags)?;
        let rs = d
            .root
            .as_ref()
            .context("no root signature: one inside the bytecode is not read on this host")?;
        let root = root::of(rs)
            .context("a root signature of another device")?
            .info
            .clone();
        let limits = sampler_limits(core);
        let mut h = blake3::Hasher::new();
        h.update(&root.hash);
        if let Some(cs_code) = d.cs {
            ensure!(
                d.vs.is_none() && d.ps.is_none() && d.gs.is_none() && d.ms.is_none(),
                "a compute shader with graphics stages"
            );
            let (shader, _) = shader(Stage::Compute, cs_code, &root, Kind::Compute, limits, false)?;
            h.update(b"compute");
            h.update(&shader.hash);
            let description = *h.finalize().as_bytes();
            check_cached(core, d.cached, &description)?;
            let pipeline = core.engine.compute(&ComputeDesc { shader })?;
            return Ok(self.object(Kind::Compute, pipeline, root, d, description));
        }
        let (desc, kind) = self.graphics(d, &root, limits, &mut h)?;
        let description = *h.finalize().as_bytes();
        check_cached(core, d.cached, &description)?;
        // What a warm start asks the store for, kept for the caller
        // (`take_kept_names`).
        let names = core.engine.kept_names(&desc);
        let stored = WARM_ONLY.get() && core.engine.kept(&names);
        KEPT_NAMES.set(Some(names));
        if stored {
            PASSED_OVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(PassedOver.into());
        }
        let pipeline = core.engine.graphics(&desc)?;
        Ok(self.object(kind, pipeline, root, d, description))
    }

    fn object(
        &self,
        kind: Kind,
        pipeline: Pipeline,
        root: Arc<RootInfo>,
        d: &Desc<'_>,
        description: [u8; 32],
    ) -> PipelineState {
        PipelineState {
            base: Base::default(),
            device: self.to_object(),
            kind,
            pipeline: Some(pipeline),
            root,
            strip_cut: d.strip_cut,
            dynamic_strip_cut: d.flags.0
                & D3D12_PIPELINE_STATE_FLAG_DYNAMIC_INDEX_BUFFER_STRIP_CUT.0
                != 0,
            dynamic_depth_bias: d.flags.0 & D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS.0 != 0,
            blob: blob(&self.core.vk.adapter.identity, &description),
            skipped: Default::default(),
            label: Default::default(),
        }
    }

    /// A graphics pipeline's description in the engine's terms, and its
    /// kind; the state that makes it is hashed into `h`.
    fn graphics(
        &self,
        d: &Desc<'_>,
        root: &RootInfo,
        limits: (f32, f32),
        h: &mut blake3::Hasher,
    ) -> Result<(GraphicsDesc, Kind)> {
        let core = &self.core;
        let kind = match (d.vs, d.ms) {
            (Some(_), None) => Kind::Vertex,
            (None, Some(_)) => Kind::Mesh,
            (Some(_), Some(_)) => bail!("a vertex shader and a mesh shader in one pipeline"),
            (None, None) => bail!("a graphics pipeline without a vertex or mesh shader"),
        };
        h.update(if kind == Kind::Mesh { b"mesh" } else { b"vert" });
        let geometry = if let Some(ms) = d.ms {
            ensure!(d.gs.is_none(), "a geometry shader in a mesh pipeline");
            let (shader, _) = shader(Stage::Mesh, ms, root, kind, limits, false)?;
            h.update(&shader.hash);
            Geometry::Mesh { shader }
        } else {
            let vs = d.vs.expect("a vertex pipeline");
            let (shader, notes) = shader(Stage::Vertex, vs, root, kind, limits, false)?;
            h.update(&shader.hash);
            let geometry = match d.gs {
                Some(gs) => {
                    let (gs, _) = self::shader(Stage::Geometry, gs, root, kind, limits, false)?;
                    h.update(&gs.hash);
                    Some(gs)
                }
                None => None,
            };
            let primitive = match cs::topology_class(d.topology) {
                Some(cs::TopologyClass::Point) => PrimitiveClass::Point,
                Some(cs::TopologyClass::Line) => PrimitiveClass::Line,
                Some(cs::TopologyClass::Triangle) => PrimitiveClass::Triangle,
                Some(cs::TopologyClass::Patch) => {
                    bail!("a patch topology: tessellation is not translated")
                }
                None => bail!("primitive topology type {}: none given", d.topology.0),
            };
            let input = cs::vertex_input(&d.input, &notes.inputs).context("the input layout")?;
            h.update(format!("{input:?} {}", d.topology.0).as_bytes());
            let mut bindings = Vec::with_capacity(input.bindings.len());
            for b in &input.bindings {
                // A step rate other than 1 is the engine's to refuse where
                // the device has no attribute divisor.
                bindings.push(pl::VertexBinding {
                    binding: b.binding,
                    rate: b.rate,
                    divisor: b.divisor,
                });
            }
            Geometry::Vertex {
                shader,
                input: pl::VertexInput {
                    bindings,
                    attributes: input
                        .attributes
                        .iter()
                        .map(|a| pl::VertexAttribute {
                            location: a.location,
                            binding: a.binding,
                            format: a.format,
                            offset: a.offset,
                        })
                        .collect(),
                },
                primitive,
                geometry,
            }
        };
        let blend = cs::blend(&d.blend);
        let pixel = match d.ps {
            Some(ps) => {
                let (ps, _) = shader(Stage::Pixel, ps, root, kind, limits, blend.dual_source)?;
                h.update(&ps.hash);
                Some(ps)
            }
            None => None,
        };

        // Wireframe and a logic op are the engine's to refuse, where the
        // device lacks them.
        let r = &d.raster;
        ensure!(
            r.forced_sample_count == 0,
            "a forced sample count of {}",
            r.forced_sample_count
        );
        // The render targets the pixel shader writes: D3D12 leaves one it
        // does not declare as it was, whatever the write mask says, where
        // Vulkan writes undefined values to an attachment the fragment
        // shader has no output for. No pixel shader writes none. `None`:
        // the outputs could not be read, every mask as the title gave it.
        let written = match &pixel {
            Some(ps) => pixel_outputs(&ps.code),
            None => Some(0),
        };
        let colors = d
            .targets
            .iter()
            .map(|&f| attachment_format(core, f))
            .collect::<Result<Vec<_>>>()
            .context("a render target")?;
        let dsv = attachment_format(core, d.dsv).context("the depth-stencil view")?;
        let aspects = crate::convert::format::info(d.dsv).aspects;
        let has = |a: vk::ImageAspectFlags| dsv != vk::Format::UNDEFINED && aspects.contains(a);
        let depth_format = if has(vk::ImageAspectFlags::DEPTH) {
            dsv
        } else {
            vk::Format::UNDEFINED
        };
        let stencil_format = if has(vk::ImageAspectFlags::STENCIL) {
            dsv
        } else {
            vk::Format::UNDEFINED
        };
        // Without a depth target D3D12 tests and writes nothing; off here
        // too, so the libraries of such pipelines do not differ by it.
        let ds = &d.depth;
        let depth_on = depth_format != vk::Format::UNDEFINED;
        let stencil_on = stencil_format != vk::Format::UNDEFINED;
        let face = |f: &cs::StencilFace| pl::StencilFace {
            fail: f.fail_op,
            pass: f.pass_op,
            depth_fail: f.depth_fail_op,
            compare: f.compare_op,
            read_mask: f.compare_mask,
            write_mask: f.write_mask,
        };
        let samples = d.samples.Count.max(1);
        ensure!(
            samples.is_power_of_two() && samples <= 64,
            "a sample count of {samples}"
        );
        h.update(
            format!(
                "{:?} {:?} {:?} {:?} {} {} {} {}",
                r,
                ds,
                blend,
                d.targets.iter().map(|f| f.0).collect::<Vec<_>>(),
                d.dsv.0,
                samples,
                d.sample_mask,
                d.strip_cut.0
            )
            .as_bytes(),
        );
        let desc = GraphicsDesc {
            geometry,
            pixel,
            raster: pl::Raster {
                cull: r.cull_mode,
                front_face: r.front_face,
                depth_bias: pl::DepthBias {
                    constant: r.depth_bias.constant.0,
                    clamp: r.depth_bias.clamp.0,
                    slope: r.depth_bias.slope.0,
                },
                depth_clip: r.depth_clip,
                conservative: r.conservative,
                polygon_mode: r.polygon_mode,
                // How lines are drawn is said only where lines are drawn,
                // so that it parts no pipelines of triangles.
                line: (r.polygon_mode == vk::PolygonMode::LINE
                    || cs::topology_class(d.topology) == Some(cs::TopologyClass::Line))
                .then_some(r.line),
            },
            depth_stencil: pl::DepthStencil {
                depth_test: depth_on && ds.depth_test,
                depth_write: depth_on && ds.depth_write,
                depth_compare: ds.depth_compare,
                depth_bounds_test: depth_on && ds.depth_bounds_test && core.vk.caps().depth_bounds,
                stencil_test: stencil_on && ds.stencil_test,
                front: face(&ds.front),
                back: face(&ds.back),
            },
            blend: pl::Blend {
                alpha_to_coverage: blend.alpha_to_coverage,
                logic_op: blend.logic_op,
                attachments: colors
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| {
                        // A slot with no format (`UNKNOWN`), or past target 0
                        // under dual-source blending (Vulkan forbids `SRC1_*`
                        // factors at attachment indices >=
                        // `maxFragmentDualSrcAttachments`, 1), is left unblended
                        // and masked out.
                        if f == vk::Format::UNDEFINED || (blend.dual_source && i > 0) {
                            return pl::AttachmentBlend {
                                write_mask: vk::ColorComponentFlags::empty(),
                                ..pl::AttachmentBlend::default()
                            };
                        }
                        let a = &blend.attachments[i];
                        // A `B8G8R8X8` target is a `B8G8R8A8` image here:
                        // D3D12 reads its destination alpha as 1, Vulkan
                        // would read the byte in memory.
                        let x8 = matches!(d.targets.get(i).map(|f| f.0), Some(88 | 93));
                        let factor = |f: vk::BlendFactor| match f {
                            vk::BlendFactor::DST_ALPHA if x8 => vk::BlendFactor::ONE,
                            vk::BlendFactor::ONE_MINUS_DST_ALPHA if x8 => vk::BlendFactor::ZERO,
                            f => f,
                        };
                        // min(As, 1 - Ad) for colour is 0 where Ad is 1;
                        // for alpha the factor is 1 whatever Ad is.
                        let colour_factor = |f: vk::BlendFactor| match f {
                            vk::BlendFactor::SRC_ALPHA_SATURATE if x8 => vk::BlendFactor::ZERO,
                            f => factor(f),
                        };
                        pl::AttachmentBlend {
                            enable: a.blend,
                            src_color: colour_factor(a.src_color),
                            dst_color: colour_factor(a.dst_color),
                            color_op: a.color_op,
                            src_alpha: factor(a.src_alpha),
                            dst_alpha: factor(a.dst_alpha),
                            alpha_op: a.alpha_op,
                            write_mask: if written.is_some_and(|w| w & (1 << i) == 0) {
                                vk::ColorComponentFlags::empty()
                            } else {
                                a.write_mask
                            },
                        }
                    })
                    .collect(),
            },
            targets: pl::Targets {
                colors,
                depth: depth_format,
                stencil: stencil_format,
            },
            multisample: pl::Multisample {
                samples: vk::SampleCountFlags::from_raw(samples),
                sample_mask: d.sample_mask,
                sample_shading: false,
            },
        };
        Ok((desc, kind))
    }

    /// Makes `d` and hands it out, answering a refusal as D3D12 would.
    fn create(
        &self,
        what: &str,
        d: Result<Desc<'_>>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        out_nulled(riid, out)?;
        match d.and_then(|d| self.make(&d)) {
            Ok(pso) => {
                let pso: ID3D12PipelineState = pso.into_com().into_interface();
                hand_out(&pso, riid, out)
            }
            Err(e) => Err(answer(what, e).into()),
        }
    }

    pub(crate) fn create_graphics_pipeline_state(
        &self,
        desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { crate::d3d12::object::arg(desc) }?;
        // SAFETY: the description's pointers are the caller's to vouch for.
        let d = unsafe { graphics_desc(desc) };
        self.create("CreateGraphicsPipelineState", d, riid, out)
    }

    pub(crate) fn create_compute_pipeline_state(
        &self,
        desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: as above.
        let desc = unsafe { crate::d3d12::object::arg(desc) }?;
        // SAFETY: as above.
        let d = unsafe { compute_desc(desc) };
        self.create("CreateComputePipelineState", Ok(d), riid, out)
    }

    pub(crate) fn create_pipeline_state(
        &self,
        desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // D3D12 nulls the out-pointer before it reads the stream.
        out_nulled(riid, out)?;
        // SAFETY: as above.
        let desc = unsafe { crate::d3d12::object::arg(desc) }?;
        if desc.pPipelineStateSubobjectStream.is_null() || desc.SizeInBytes == 0 {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: the caller passes a stream of `SizeInBytes` bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                desc.pPipelineStateSubobjectStream.cast::<u8>(),
                desc.SizeInBytes,
            )
        };
        // SAFETY: the subobjects' pointers are the caller's to vouch for.
        let d = unsafe { stream_desc(bytes) };
        self.create("CreatePipelineState", d, riid, out)
    }
}

thread_local! {
    /// This thread creates pipeline states only to have their parts
    /// compiled and kept ([`warm_only`]).
    static WARM_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The store's names of the last graphics pipeline state this thread
    /// described ([`take_kept_names`]).
    static KEPT_NAMES: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
}

/// The store's names of what the last graphics pipeline state described
/// on this thread is made from, made or passed over by [`warm_only`]
/// ([`crate::pipeline::Engine::kept_names`]), taken: what a later start
/// asks [`kept`] about to pass that pipeline over without describing it
/// (`larp-gpu`'s warm manifest).
pub fn take_kept_names() -> Option<String> {
    KEPT_NAMES.take()
}

/// Whether `device`'s pipeline engine keeps everything `names` names
/// ([`take_kept_names`], [`crate::pipeline::Engine::kept`]); `false` on a
/// device not ours.
pub fn kept(device: &ID3D12Device, names: &str) -> bool {
    device
        .cast_object_ref::<Device>()
        .is_ok_and(|d| d.core.engine.kept(names))
}

/// Where `device`'s pipeline engine keeps compiled work (its scope's
/// folder) and what the names of [`take_kept_names`] follow from beyond a
/// pipeline's description there ([`crate::pipeline::Engine::naming`]);
/// `None` on a device not ours, or one keeping nothing on disk.
pub fn store_naming(device: &ID3D12Device) -> Option<(std::path::PathBuf, String)> {
    let d = device.cast_object_ref::<Device>().ok()?;
    let engine = &d.core.engine;
    Some((engine.store_dir()?.to_path_buf(), engine.naming()))
}

/// Graphics pipeline states passed over by [`warm_only`].
pub static PASSED_OVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Runs `f`, in which a graphics pipeline state created whose compiled
/// parts the engine keeps already ([`crate::pipeline::Engine::stored`]) is
/// not made: its creation answers `E_ABORT` and nothing is linked. For a
/// caller that creates pipelines only to have them compiled and kept, and
/// creates each again when it is used (`larp-gpu`'s warm-up, which creates
/// every pipeline the title made in an earlier run): linking and releasing
/// them costs time and leaves the driver's memory larger. Compute
/// pipelines are made as always.
pub fn warm_only<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WARM_ONLY.set(self.0);
        }
    }
    let _restore = Restore(WARM_ONLY.replace(true));
    f()
}

/// A creation passed over in [`warm_only`].
#[derive(Debug)]
struct PassedOver;

impl std::fmt::Display for PassedOver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("passed over: its compiled parts are kept already")
    }
}

impl std::error::Error for PassedOver {}

/// Checks a cached blob passed back (the module's notes); nothing to check
/// where none is.
fn check_cached(
    core: &crate::d3d12::core::Core,
    cached: &[u8],
    description: &[u8; 32],
) -> Result<()> {
    if cached.is_empty() {
        return Ok(());
    }
    check_blob(cached, &core.vk.adapter.identity, description)
        .map_err(|code| anyhow::Error::new(Code(code)).context("the cached blob"))
}

/// The `HRESULT` a refused creation answers: a cached blob's own code, a
/// Vulkan error's, else `E_INVALIDARG` (what D3D12 answers a description
/// it refuses). Said in the log but for a cached blob, which `larp-gpu`
/// expects to be refused now and then.
fn answer(what: &str, e: anyhow::Error) -> HRESULT {
    if e.downcast_ref::<PassedOver>().is_some() {
        return windows::Win32::Foundation::E_ABORT;
    }
    if let Some(Code(code)) = e.chain().find_map(|c| c.downcast_ref::<Code>()) {
        tracing::debug!(error = %format!("{e:#}"), "{what}: the cached blob refused");
        return *code;
    }
    tracing::warn!(error = %format!("{e:#}"), "{what}: refused");
    match e.chain().find_map(|c| c.downcast_ref::<vk::Result>()) {
        Some(&r) => hresult(r),
        None => E_INVALIDARG,
    }
}

#[cfg(test)]
mod tests {
    /// The output locations of a fragment shader: those of its `Output`
    /// variables, built-ins aside; `None` for a block of outputs.
    #[test]
    fn a_fragment_shader_s_output_locations_are_read_from_its_variables() {
        // %float, %v4 = vec4, pointer Output %v4, two variables at 0 and 2,
        // one built-in (FragDepth) without a location.
        let w = |op: u32, rest: &[u32]| {
            let mut v = vec![((rest.len() as u32 + 1) << 16) | op];
            v.extend_from_slice(rest);
            v
        };
        let mut words = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        words.extend(w(71, &[10, 30, 0]));
        words.extend(w(71, &[11, 30, 2]));
        words.extend(w(71, &[12, 11, 22]));
        words.extend(w(22, &[1, 32]));
        words.extend(w(23, &[2, 1, 4]));
        words.extend(w(32, &[3, 3, 2]));
        words.extend(w(32, &[4, 3, 1]));
        words.extend(w(59, &[3, 10, 3]));
        words.extend(w(59, &[3, 11, 3]));
        words.extend(w(59, &[4, 12, 3]));
        words.extend(w(54, &[5, 6, 0, 7]));
        assert_eq!(super::pixel_outputs(&words), Some(0b101));
        // A block of outputs with member locations: not read.
        let mut block = words.clone();
        let at = 5;
        let member = w(72, &[20, 0, 30, 1]);
        block.splice(at..at, member);
        assert_eq!(super::pixel_outputs(&block), None);
    }

    /// Dual-source patching moves only `Output` variables at `Location 1`
    /// to `Location 0, Index 1`, leaving `Input` variables at `Location 1`
    /// and modules that already have `Index` or no `Location 1` output alone.
    #[test]
    fn dual_source_outputs_moves_location_one_output_to_location_zero_index_one() {
        let w = |op: u32, rest: &[u32]| {
            let mut v = vec![((rest.len() as u32 + 1) << 16) | op];
            v.extend_from_slice(rest);
            v
        };
        let mut words = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        // Input %9 at Location 1; Outputs %10 at Location 0 and %11 at Location 1.
        words.extend(w(71, &[9, 30, 1]));
        words.extend(w(71, &[10, 30, 0]));
        words.extend(w(71, &[11, 30, 1]));
        words.extend(w(22, &[1, 32]));
        words.extend(w(23, &[2, 1, 4]));
        words.extend(w(32, &[3, 1, 2])); // OpTypePointer Input %v4
        words.extend(w(32, &[4, 3, 2])); // OpTypePointer Output %v4
        words.extend(w(59, &[3, 9, 1])); // Input %9
        words.extend(w(59, &[4, 10, 3])); // Output %10
        words.extend(w(59, &[4, 11, 3])); // Output %11
        words.extend(w(54, &[5, 6, 0, 7]));

        assert_eq!(super::pixel_outputs(&words), Some(0b11));
        let patched = super::dual_source_outputs(&words).expect("rewritten");
        // After patching, both outputs live at Location 0.
        assert_eq!(super::pixel_outputs(&patched), Some(0b01));
        // Input %9 keeps Location 1; Output %11 has Location 0 and Index 1.
        let mut decs = Vec::new();
        let mut at = 5;
        while at < patched.len() {
            let n = (patched[at] >> 16) as usize;
            let i = &patched[at..at + n];
            if i[0] & 0xffff == 71 {
                decs.push((i[1], i[2], i[3]));
            }
            if i[0] & 0xffff == 54 {
                break;
            }
            at += n;
        }
        assert_eq!(
            decs,
            vec![(9, 30, 1), (10, 30, 0), (11, 30, 0), (11, 32, 1)]
        );
        // Already patched (has Index): untouched.
        assert!(super::dual_source_outputs(&patched).is_none());
        // No Location 1 output (only Input %9 at Location 1): untouched.
        let mut only_loc0 = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        only_loc0.extend(w(71, &[9, 30, 1]));
        only_loc0.extend(w(71, &[10, 30, 0]));
        only_loc0.extend(w(22, &[1, 32]));
        only_loc0.extend(w(23, &[2, 1, 4]));
        only_loc0.extend(w(32, &[3, 1, 2]));
        only_loc0.extend(w(32, &[4, 3, 2]));
        only_loc0.extend(w(59, &[3, 9, 1]));
        only_loc0.extend(w(59, &[4, 10, 3]));
        only_loc0.extend(w(54, &[5, 6, 0, 7]));
        assert!(super::dual_source_outputs(&only_loc0).is_none());
    }

    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    };

    /// A subobject as `d3dx12.h` and `larp-gpu` lay one out.
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

    fn bytes_of<T>(t: &T) -> &[u8] {
        // SAFETY: a plain structure's bytes; padding is zeroed where the
        // test made it so, and never read.
        unsafe { std::slice::from_raw_parts((t as *const T).cast::<u8>(), size_of::<T>()) }
    }

    #[repr(C)]
    struct Stream {
        root: Sub<*mut core::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }

    fn stream() -> Stream {
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        // Zeroed whole first, so the padding between subobjects, which
        // the test reads as bytes, is defined; then each field set.
        // SAFETY: plain data and null pointers, for which zero is a value.
        let mut s: Stream = unsafe { std::mem::zeroed() };
        s.root = Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            std::ptr::null_mut(),
        );
        s.vs = Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
            D3D12_SHADER_BYTECODE::default(),
        );
        s.blend = Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, default_blend());
        s.mask = Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 0x0f);
        let rest = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                std::ptr::null_mut(),
            ),
            vs: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                D3D12_SHADER_BYTECODE::default(),
            ),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, default_blend()),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 0x0f),
            raster: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
                D3D12_RASTERIZER_DESC {
                    CullMode: D3D12_CULL_MODE_FRONT,
                    ..default_raster()
                },
            ),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                D3D12_DEPTH_STENCIL_DESC1 {
                    DepthBoundsTestEnable: true.into(),
                    ..default_depth()
                },
            ),
            input: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
                D3D12_INPUT_LAYOUT_DESC::default(),
            ),
            strip_cut: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
                D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF,
            ),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                D3D12_RT_FORMAT_ARRAY {
                    RTFormats: formats,
                    NumRenderTargets: 2,
                },
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_D32_FLOAT,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC {
                    Count: 4,
                    Quality: 0,
                },
            ),
            cached: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                D3D12_CACHED_PIPELINE_STATE::default(),
            ),
        };
        s.raster = rest.raster;
        s.depth = rest.depth;
        s.input = rest.input;
        s.strip_cut = rest.strip_cut;
        s.topology = rest.topology;
        s.targets = rest.targets;
        s.dsv = rest.dsv;
        s.samples = rest.samples;
        s.cached = rest.cached;
        s
    }

    #[test]
    fn the_stream_larp_gpu_lays_out_is_read_subobject_by_subobject() {
        let s = stream();
        let bytes = bytes_of(&s);
        let found = subobjects(bytes).unwrap();
        let base = std::ptr::from_ref(&s) as usize;
        let at = |p: usize| p - base;
        assert_eq!(found.len(), 13);
        // Each payload where the compiler put the structure's field.
        assert_eq!(found[0].1, at(std::ptr::from_ref(&s.root.1) as usize));
        assert_eq!(found[3].1, at(std::ptr::from_ref(&s.mask.1) as usize));
        assert_eq!(found[9].1, at(std::ptr::from_ref(&s.targets.1) as usize));
        assert_eq!(found[12].1, at(std::ptr::from_ref(&s.cached.1) as usize));
        // SAFETY: the stream's pointers are all null.
        let d = unsafe { stream_desc(bytes) }.unwrap();
        assert!(d.root.is_none() && d.vs.is_none());
        assert_eq!(d.sample_mask, 0x0f);
        assert!(d.raster.cull_mode == vk::CullModeFlags::FRONT);
        assert!(d.depth.depth_bounds_test && d.depth.depth_test);
        assert_eq!(d.strip_cut, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
        assert_eq!(d.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE);
        assert_eq!(
            d.targets,
            [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT]
        );
        assert_eq!(d.dsv, DXGI_FORMAT_D32_FLOAT);
        assert_eq!(d.samples.Count, 4);
        assert!(d.cached.is_empty());
    }

    #[test]
    fn what_a_stream_leaves_out_takes_d3d12_s_defaults() {
        #[repr(C)]
        struct Small {
            mask: Sub<u32>,
        }
        let s = Small {
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, 1),
        };
        // SAFETY: no pointers.
        let d = unsafe { stream_desc(bytes_of(&s)) }.unwrap();
        assert_eq!(d.sample_mask, u32::MAX);
        assert!(d.depth.depth_test && d.depth.depth_write);
        assert!(d.raster.cull_mode == vk::CullModeFlags::BACK);
        assert!(!d.blend.RenderTarget[0].BlendEnable.as_bool());
        assert_eq!(d.samples.Count, 1);
    }

    #[test]
    fn unknown_repeated_and_cut_off_subobjects_are_refused_by_name() {
        let mut bytes = vec![0u8; 16];
        bytes[..4].copy_from_slice(&23i32.to_le_bytes());
        let e = subobjects(&bytes).unwrap_err().to_string();
        assert!(e.contains("subobject type 23"), "{e}");
        #[repr(C)]
        struct Twice {
            a: Sub<u32>,
            b: Sub<u32>,
        }
        let t = Twice {
            a: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 1),
            b: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 2),
        };
        let e = subobjects(bytes_of(&t)).unwrap_err().to_string();
        assert!(e.contains("SAMPLE_MASK given twice"), "{e}");
        let s = stream();
        let bytes = bytes_of(&s);
        let e = subobjects(&bytes[..bytes.len() - 8])
            .unwrap_err()
            .to_string();
        assert!(e.contains("CACHED_PSO") && e.contains("runs past"), "{e}");
        // A subobject this host cannot honour, by name.
        #[repr(C)]
        struct View {
            v: Sub<D3D12_VIEW_INSTANCING_DESC>,
        }
        let v = View {
            v: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
                D3D12_VIEW_INSTANCING_DESC {
                    ViewInstanceCount: 2,
                    ..Default::default()
                },
            ),
        };
        // SAFETY: the locations pointer is not read.
        let e = unsafe { stream_desc(bytes_of(&v)) }
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("VIEW_INSTANCING"), "{e}");
    }

    #[test]
    fn bytecode_that_is_not_spirv_is_refused_and_says_what_it_is() {
        let mut dxbc = b"DXBC".to_vec();
        dxbc.resize(64, 0);
        let e = spirv_words("Compute", &dxbc).unwrap_err().to_string();
        assert!(e.contains("DXBC") && e.contains("SPIR-V"), "{e}");
        assert!(spirv_words("Compute", &[1, 2, 3]).is_err());
        assert!(spirv_words("Compute", &[0u8; 24]).is_err());
    }

    fn module(model: u32, name: &str) -> Vec<u32> {
        let mut w = vec![larp_bind::SPIRV_MAGIC, 0x0001_0600, 0, 9, 0];
        w.extend([2 << 16 | 17, 1]);
        w.extend([3 << 16 | 14, 0, 1]);
        let mut s = name.as_bytes().to_vec();
        s.push(0);
        s.resize(s.len().next_multiple_of(4), 0);
        let n = 3 + s.len() / 4;
        w.push((n as u32) << 16 | 15);
        w.extend([model, 1]);
        w.extend(
            s.chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
        );
        w
    }

    #[test]
    fn a_module_s_stage_is_its_entry_point_s_execution_model() {
        assert_eq!(entry_stage(&module(5, "main")).unwrap(), Stage::Compute);
        assert_eq!(entry_stage(&module(4, "main")).unwrap(), Stage::Pixel);
        assert_eq!(entry_stage(&module(5365, "main")).unwrap(), Stage::Mesh);
        assert!(entry_stage(&module(5, "cs_main")).is_err());
        assert!(entry_stage(&module(1, "main")).is_err());
    }

    fn identity() -> crate::Identity {
        crate::Identity {
            vendor_id: 0x1002,
            device_id: 0x7550,
            driver_version: 0x0080_0001,
            driver_id: 1,
            pipeline_cache_uuid: [3; 16],
            device_uuid: [4; 16],
            transient: false,
        }
    }

    #[test]
    fn a_cached_blob_is_refused_as_d3d12_refuses_one() {
        let id = identity();
        let desc = [7u8; 32];
        let b = blob(&id, &desc);
        assert_eq!(b.len(), BLOB_BYTES);
        assert_eq!(check_blob(&b, &id, &desc), Ok(()));
        assert_eq!(check_blob(&b, &id, &[8; 32]), Err(E_INVALIDARG));
        let other_card = crate::Identity {
            device_id: 1,
            ..identity()
        };
        assert_eq!(
            check_blob(&blob(&other_card, &desc), &id, &desc),
            Err(D3D12_ERROR_ADAPTER_NOT_FOUND)
        );
        let other_driver = crate::Identity {
            driver_version: 2,
            ..identity()
        };
        assert_eq!(
            check_blob(&blob(&other_driver, &desc), &id, &desc),
            Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH)
        );
        let mut damaged = b.clone();
        damaged[70] ^= 1;
        assert_eq!(
            check_blob(&damaged, &id, &desc),
            Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH)
        );
        assert_eq!(
            check_blob(&b[..50], &id, &desc),
            Err(D3D12_ERROR_DRIVER_VERSION_MISMATCH)
        );
    }
}
