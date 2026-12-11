//! `ID3D12Device::CheckFeatureSupport`, from what the device offers.
//!
//! Each answer says what this host does with the card's Vulkan driver:
//! a feature is claimed where the device was made with what it needs
//! ([`Caps`]) and this host's design carries it, and denied where a fact
//! it needs is not read ([`Facts`] names what is), so nothing is claimed
//! on a guess. Some answers depend on parts of the host still to come
//! (pipelines, textures); those say what the device offers, as the part
//! will use it. Where D3D12 would need a Vulkan extension the device is
//! not made with, the answer is no. Ray tracing (`OPTIONS5`) is tier 1.1
//! where [`crate::d3d12::raytracing`] is offered: acceleration structures
//! and inline ray queries; state objects and `DispatchRays` (ray-tracing
//! pipelines, which the device is not made with) are not implemented, and
//! `larp-gpu` uses neither.

use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_UNSUPPORTED;
use windows_core::{BOOL, HRESULT};

use crate::Caps;

/// `D3D12_FEATURE_D3D12_OPTIONS22`, which the `windows` crate does not
/// have: `ShaderExecutionReorderingActuallyReorders`,
/// `CreateByteOffsetViewsSupported`, `Max1DDispatchSize`,
/// `Max1DDispatchMeshSize`. Answered with nothing supported, which keeps
/// `larp-gpu` from calling `ID3D12Device15`, an interface not made here.
pub const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);

/// The shader model the host's translated shaders are: 6.6, whose
/// heap-indexed resources ([`larp_bind`]'s heaps) and 64-bit integers the
/// device has (both are among [`Caps::missing`]'s requirements).
pub const SHADER_MODEL: D3D_SHADER_MODEL = D3D_SHADER_MODEL_6_6;

/// What the answers are made from.
pub struct Facts {
    pub caps: Caps,
    /// One memory for the CPU and the card.
    pub uma: bool,
    /// ...and the card's caches see the CPU's (a cached memory type the
    /// card holds as its own).
    pub cache_coherent_uma: bool,
    /// `GPU_UPLOAD` heaps for buffers ([`crate::d3d12::memory::Types::gpu_upload`]).
    pub gpu_upload: bool,
    /// Reserved buffers ([`crate::d3d12::core::Core::sparse`]).
    pub reserved: bool,
    /// Acceleration structures and ray queries
    /// ([`crate::d3d12::raytracing::Raytracing`]).
    pub raytracing: bool,
    /// The descriptors a shader-visible heap holds at most.
    pub heaps: crate::pipeline::HeapCapacity,
}

/// What a format supports, `None` for one the device has no format for.
pub type Formats<'a> =
    &'a dyn Fn(DXGI_FORMAT) -> Option<(D3D12_FORMAT_SUPPORT1, D3D12_FORMAT_SUPPORT2)>;

/// Answers `feature` into `data` of `size` bytes. `E_INVALIDARG` for a
/// size other than the feature's structure's, or a feature not answered
/// (as D3D12 answers one it does not know); `DXGI_ERROR_UNSUPPORTED`
/// where D3D12 says so (no feature level asked for is reached).
pub fn answer(
    feature: D3D12_FEATURE,
    data: *mut core::ffi::c_void,
    size: u32,
    facts: &Facts,
    formats: Formats<'_>,
) -> Result<(), HRESULT> {
    let c = &facts.caps;
    let b = |v: bool| BOOL::from(v);
    match feature {
        D3D12_FEATURE_D3D12_OPTIONS => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS {
                    DoublePrecisionFloatShaderOps: b(c.shader_float64),
                    OutputMergerLogicOp: b(c.logic_op),
                    MinPrecisionSupport: if c.shader_float16 && c.shader_int16 {
                        D3D12_SHADER_MIN_PRECISION_SUPPORT_16_BIT
                    } else {
                        D3D12_SHADER_MIN_PRECISION_SUPPORT_NONE
                    },
                    // Every descriptor heap slot is reachable by index
                    // (descriptor indexing, required).
                    ResourceBindingTier: D3D12_RESOURCE_BINDING_TIER_3,
                    PSSpecifiedStencilRefSupported: b(c.shader_stencil_export),
                    // Typed loads of every format a view may have: reads
                    // of storage images without a format in the shader.
                    TypedUAVLoadAdditionalFormats: b(
                        c.storage_image_extended_formats && c.storage_image_read_without_format
                    ),
                    ROVsSupported: b(c.rovs()),
                    ConservativeRasterizationTier: D3D12_CONSERVATIVE_RASTERIZATION_TIER(
                        i32::from(c.conservative_tier),
                    ),
                    VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation: b(
                        c.shader_output_layer && c.shader_output_viewport_index,
                    ),
                    // Reserved buffers (64 KiB pages bound sparsely) and 2D
                    // textures resident in part: the least of tier 1. Tier 2
                    // where a NULL tile (no memory bound) reads as zeros and
                    // drops writes, as Vulkan's strict non-resident access
                    // has it. `larp-gpu` reserves the buffers of streamed
                    // geometry from tier 2 only (a read rounded past a
                    // piece's end may reach a NULL tile).
                    TiledResourcesTier: match (
                        facts.reserved && c.sparse_residency_image_2d,
                        c.residency_non_resident_strict,
                    ) {
                        (true, true) => D3D12_TILED_RESOURCES_TIER_2,
                        (true, false) => D3D12_TILED_RESOURCES_TIER_1,
                        (false, _) => D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED,
                    },
                    // A heap's memory type is chosen by its kind alone, so
                    // buffers and textures share heaps.
                    ResourceHeapTier: D3D12_RESOURCE_HEAP_TIER_2,
                    MaxGPUVirtualAddressBitsPerResource: 40,
                    ..Default::default()
                };
                Ok(())
            })
        }
        D3D12_FEATURE_ARCHITECTURE => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_ARCHITECTURE| {
                if o.NodeIndex != 0 {
                    return Err(E_INVALIDARG);
                }
                o.TileBasedRenderer = b(false);
                o.UMA = b(facts.uma);
                o.CacheCoherentUMA = b(facts.cache_coherent_uma);
                Ok(())
            })
        }
        D3D12_FEATURE_ARCHITECTURE1 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_ARCHITECTURE1| {
                if o.NodeIndex != 0 {
                    return Err(E_INVALIDARG);
                }
                o.TileBasedRenderer = b(false);
                o.UMA = b(facts.uma);
                o.CacheCoherentUMA = b(facts.cache_coherent_uma);
                o.IsolatedMMU = b(true);
                Ok(())
            })
        }
        D3D12_FEATURE_FEATURE_LEVELS => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_FEATURE_LEVELS| {
                if o.NumFeatureLevels == 0 || o.pFeatureLevelsRequested.is_null() {
                    return Err(E_INVALIDARG);
                }
                // SAFETY: the caller passes as many levels as it says.
                let asked = unsafe {
                    std::slice::from_raw_parts(
                        o.pFeatureLevelsRequested,
                        o.NumFeatureLevels as usize,
                    )
                };
                // 12_1 adds rasterizer-ordered views and conservative
                // rasterisation; 12_2 needs sampler feedback, not made here.
                let most = if c.rovs() && c.conservative_tier >= 1 {
                    D3D_FEATURE_LEVEL_12_1
                } else {
                    D3D_FEATURE_LEVEL_12_0
                };
                let top = asked
                    .iter()
                    .filter(|l| l.0 <= most.0)
                    .max_by_key(|l| l.0)
                    .ok_or(DXGI_ERROR_UNSUPPORTED)?;
                o.MaxSupportedFeatureLevel = *top;
                Ok(())
            })
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => fill(
            data,
            size,
            |o: &mut D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT| {
                o.MaxGPUVirtualAddressBitsPerResource = 40;
                o.MaxGPUVirtualAddressBitsPerProcess = 40;
                Ok(())
            },
        ),
        D3D12_FEATURE_SHADER_MODEL => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_SHADER_MODEL| {
                o.HighestShaderModel = D3D_SHADER_MODEL(o.HighestShaderModel.0.min(SHADER_MODEL.0));
                Ok(())
            })
        }
        D3D12_FEATURE_FORMAT_SUPPORT => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_FORMAT_SUPPORT| {
                let (one, two) = formats(o.Format).unwrap_or_default();
                o.Support1 = one;
                o.Support2 = two;
                Ok(())
            })
        }
        D3D12_FEATURE_FORMAT_INFO => fill(data, size, |o: &mut D3D12_FEATURE_DATA_FORMAT_INFO| {
            o.PlaneCount = plane_count(o.Format).ok_or(E_INVALIDARG)?;
            Ok(())
        }),
        D3D12_FEATURE_D3D12_OPTIONS1 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS1| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                    // The wave intrinsics in compute and pixel shaders.
                    WaveOps: b(c.wave_ops()),
                    WaveLaneCountMin: c.min_subgroup_size,
                    WaveLaneCountMax: c.max_subgroup_size,
                    // Vulkan does not say how many lanes the card has: the
                    // most of one wave is the least it can have.
                    TotalLaneCount: c.max_subgroup_size,
                    ExpandedComputeResourceStates: b(true),
                    Int64ShaderOps: b(c.shader_int64),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS2 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS2| {
                o.DepthBoundsTestSupported = b(c.depth_bounds);
                o.ProgrammableSamplePositionsTier =
                    D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED;
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS3 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS3| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS3 {
                    // Vulkan resets and copies queries only on queues of
                    // graphics or compute (VUID-vkCmdResetQueryPool-
                    // commandBuffer-cmdpool, VUID-vkCmdCopyQueryPoolResults-
                    // commandBuffer-cmdpool): no time stamps on copy queues.
                    CopyQueueTimestampQueriesSupported: b(false),
                    CastingFullyTypedFormatSupported: b(true),
                    // A buffer update, or a marker, on every kind of list
                    // (`crate::d3d12::query`).
                    WriteBufferImmediateSupportFlags: D3D12_COMMAND_LIST_SUPPORT_FLAGS(
                        D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT.0
                            | D3D12_COMMAND_LIST_SUPPORT_FLAG_COMPUTE.0
                            | D3D12_COMMAND_LIST_SUPPORT_FLAG_COPY.0,
                    ),
                    // Pipelines are made with a view mask of 0.
                    ViewInstancingTier: D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED,
                    BarycentricsSupported: b(c.fragment_shader_barycentric),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS4 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS4| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS4 {
                    Native16BitShaderOpsSupported: b(c.shader_float16 && c.shader_int16),
                    ..Default::default()
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS5 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS5| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
                    RaytracingTier: if facts.raytracing {
                        D3D12_RAYTRACING_TIER_1_1
                    } else {
                        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
                    },
                    // Render passes are not made here; tier 3 tiled
                    // resources are not claimed (`OPTIONS`).
                    RenderPassesTier: D3D12_RENDER_PASS_TIER_0,
                    SRVOnlyTiledResourceTier3: b(false),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS7 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS7| {
                // Tier 1 has amplification shaders too, and D3D12's limits.
                o.MeshShaderTier = if c.mesh_shader && c.task_shader && c.mesh_tier1_limits() {
                    D3D12_MESH_SHADER_TIER_1
                } else {
                    D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                };
                o.SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS8 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS8| {
                // Vulkan has no rule that a block-compressed image's top level
                // be whole blocks (`VkImageCreateInfo`), as vkd3d-proton
                // answers too.
                o.UnalignedBlockTexturesSupported = b(true);
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS9 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS9| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS9 {
                    AtomicInt64OnTypedResourceSupported: b(c.image_int64_atomics),
                    AtomicInt64OnGroupSharedSupported: b(c.shared_int64_atomics),
                    WaveMMATier: D3D12_WAVE_MMA_TIER_NOT_SUPPORTED,
                    ..Default::default()
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS11 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS11| {
                // Buffers and textures of the heap alike.
                o.AtomicInt64OnDescriptorHeapResourceSupported =
                    b(c.buffer_int64_atomics && c.image_int64_atomics);
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS12 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS12| {
                o.MSPrimitivesPipelineStatisticIncludesCulledPrimitives = D3D12_TRI_STATE_UNKNOWN;
                // Barriers of stages and accesses are `synchronization2`'s
                // (required); a view may be of any format of the same texel
                // size (Vulkan's compatibility classes are by size).
                o.EnhancedBarriersSupported = b(c.synchronization2);
                o.RelaxedFormatCastingSupported = b(true);
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS13 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS13| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS13 {
                    // Not done here: copies keep D3D12's pitch and
                    // placement alignments, input elements their alignment,
                    // and copies are between textures of one dimension.
                    UnrestrictedBufferTextureCopyPitchSupported: b(false),
                    UnrestrictedVertexElementAlignmentSupported: b(false),
                    TextureCopyBetweenDimensionsSupported: b(false),
                    // A viewport of negative height is one of no area here
                    // (`convert::state::viewport`): not flipped.
                    InvertedViewportHeightFlipsYSupported: b(false),
                    // Depths are passed as given: Vulkan takes a minimum
                    // above the maximum, which flips depth.
                    InvertedViewportDepthFlipsZSupported: b(true),
                    // `ALPHA_FACTOR` is `CONSTANT_ALPHA`.
                    AlphaBlendFactorSupported: b(true),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS14 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS14| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS14 {
                    // Shader model 6.7's texture operations and writable
                    // multisampled textures: not translated.
                    AdvancedTextureOpsSupported: b(false),
                    WriteableMSAATexturesSupported: b(false),
                    // Front and back references are set apart
                    // (`OMSetFrontAndBackStencilRef`), the masks of
                    // `DEPTH_STENCIL_DESC2` read per face: Vulkan has both.
                    IndependentFrontAndBackStencilRefMaskSupported: b(true),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS15 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS15| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS15 {
                    // `TRIANGLEFAN` is Vulkan's triangle fan.
                    TriangleFanSupported: b(true),
                    // `IASetIndexBufferStripCutValue` with
                    // `DYNAMIC_INDEX_BUFFER_STRIP_CUT`.
                    DynamicIndexBufferStripCutSupported: b(true),
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS16 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS16| {
                // Depth bias is a dynamic state of every pipeline: the
                // list's bias costs a call (`RSSetDepthBias`).
                o.DynamicDepthBiasSupported = b(true);
                o.GPUUploadHeapSupported = b(facts.gpu_upload);
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS17 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS17| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS17::default();
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS18 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS18| {
                // `BeginRenderPass` is not implemented.
                o.RenderPassesValid = b(false);
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS19 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS19| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS19 {
                    // A draw with no target is drawn single-sampled.
                    SupportedSampleCountsWithNoOutputs: 1,
                    // `RASTERIZER2` is read.
                    RasterizerDesc2Supported: b(true),
                    // The heaps hold what resource binding tier 3 does.
                    MaxSamplerDescriptorHeapSize: facts.heaps.samplers,
                    MaxSamplerDescriptorHeapSizeWithStaticSamplers: facts.heaps.samplers,
                    MaxViewDescriptorHeapSize: facts.heaps.views,
                    ..Default::default()
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS20 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS20| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS20 {
                    ComputeOnlyWriteWatchSupported: b(false),
                    RecreateAtTier: D3D12_RECREATE_AT_TIER_NOT_SUPPORTED,
                };
                Ok(())
            })
        }
        D3D12_FEATURE_D3D12_OPTIONS21 => {
            fill(data, size, |o: &mut D3D12_FEATURE_DATA_D3D12_OPTIONS21| {
                *o = D3D12_FEATURE_DATA_D3D12_OPTIONS21 {
                    WorkGraphsTier: D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED,
                    // `ExecuteIndirect` of the first tier
                    // ([`crate::d3d12::indirect`]).
                    ExecuteIndirectTier: D3D12_EXECUTE_INDIRECT_TIER_1_0,
                    SampleCmpGradientAndBiasSupported: b(false),
                    ExtendedCommandInfoSupported: b(false),
                };
                Ok(())
            })
        }
        OPTIONS22 => fill(data, size, |o: &mut [u32; 4]| {
            *o = [0; 4];
            Ok(())
        }),
        _ => {
            static SAID: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if !said.contains(&feature.0) {
                said.push(feature.0);
                tracing::warn!(
                    feature = feature.0,
                    "d3d12 on vulkan: CheckFeatureSupport of a feature not answered yet"
                );
            }
            Err(E_INVALIDARG)
        }
    }
}

/// `D3D12_FEATURE_FORMAT_INFO`'s planes: two for the depth formats with
/// stencil ([`crate::convert::format::plane_count`]) and the two-plane
/// video formats (NV12, P010, P016, 420_OPAQUE, NV11, P208), one for the
/// rest D3D12 knows; `None` for `UNKNOWN` and past the last format.
pub fn plane_count(f: DXGI_FORMAT) -> Option<u8> {
    match f.0 {
        0 => None,
        103..=106 | 110 | 130 => Some(2),
        1..=191 => Some(crate::convert::format::plane_count(f) as u8),
        _ => None,
    }
}

/// What D3D12 says a format supports (`D3D12_FORMAT_SUPPORT1` and `2`),
/// read from the Vulkan format's features: for a texture of optimal
/// tiling, and for a buffer.
pub fn support(
    optimal: vk::FormatFeatureFlags2,
    buffer: vk::FormatFeatureFlags2,
    format: DXGI_FORMAT,
) -> (D3D12_FORMAT_SUPPORT1, D3D12_FORMAT_SUPPORT2) {
    use vk::FormatFeatureFlags2 as F;
    let mut one = 0;
    let mut two = 0;
    if optimal.contains(F::SAMPLED_IMAGE) {
        one |= D3D12_FORMAT_SUPPORT1_TEXTURE1D.0
            | D3D12_FORMAT_SUPPORT1_TEXTURE2D.0
            | D3D12_FORMAT_SUPPORT1_TEXTURE3D.0
            | D3D12_FORMAT_SUPPORT1_TEXTURECUBE.0
            | D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0
            | D3D12_FORMAT_SUPPORT1_MIP.0
            | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT.0;
        if optimal.contains(F::SAMPLED_IMAGE_FILTER_LINEAR) {
            one |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 | D3D12_FORMAT_SUPPORT1_SHADER_GATHER.0;
        }
        if optimal.contains(F::SAMPLED_IMAGE_DEPTH_COMPARISON) {
            one |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON.0
                | D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON.0;
        }
    }
    if optimal.contains(F::COLOR_ATTACHMENT) {
        one |= D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0;
        if optimal.contains(F::COLOR_ATTACHMENT_BLEND) {
            one |= D3D12_FORMAT_SUPPORT1_BLENDABLE.0;
        }
    }
    if optimal.contains(F::DEPTH_STENCIL_ATTACHMENT) {
        one |= D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL.0;
    }
    // D3D12's typed unordered access is one answer for textures and
    // buffers: a format the card stores to only as a texel buffer (the
    // 32-bit RGB ones) has none, and neither have B8G8R8X8_UNORM (88) and
    // A4B4G4R4_UNORM (191), which real D3D12 refuses on cards whose
    // Vulkan driver stores to them. `larp-gpu` makes a texture's unordered
    // view null where this says no (`typed_store`), as on D3D12.
    if optimal.contains(F::STORAGE_IMAGE) && !matches!(format.0, 88 | 191) {
        one |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
        two |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0;
        if optimal.contains(F::STORAGE_READ_WITHOUT_FORMAT) {
            two |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0;
        }
    }
    if optimal.contains(F::STORAGE_IMAGE_ATOMIC) || buffer.contains(F::STORAGE_TEXEL_BUFFER_ATOMIC)
    {
        two |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD.0
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS.0
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE.0
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE.0
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX.0
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX.0;
    }
    if buffer.contains(F::UNIFORM_TEXEL_BUFFER) {
        one |= D3D12_FORMAT_SUPPORT1_BUFFER.0 | D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0;
    }
    if buffer.contains(F::VERTEX_BUFFER) {
        one |= D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER.0;
    }
    if matches!(format.0, 57 | 42) {
        one |= D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER.0;
    }
    (D3D12_FORMAT_SUPPORT1(one), D3D12_FORMAT_SUPPORT2(two))
}

/// Runs `f` on `data` as a `T`, `E_INVALIDARG` where `data` is null or
/// `size` is not `T`'s.
fn fill<T>(
    data: *mut core::ffi::c_void,
    size: u32,
    f: impl FnOnce(&mut T) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    if data.is_null() || size as usize != size_of::<T>() || !data.cast::<T>().is_aligned() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: the caller's structure for this feature, of its size.
    f(unsafe { &mut *data.cast::<T>() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> Facts {
        Facts {
            caps: Caps {
                synchronization2: true,
                depth_bounds: true,
                shader_int64: true,
                mesh_shader: true,
                task_shader: true,
                max_mesh_output_vertices: 256,
                max_mesh_output_primitives: 256,
                max_mesh_work_group_invocations: 128,
                max_task_work_group_invocations: 128,
                max_task_payload_size: 16 << 10,
                max_mesh_shared_memory_size: 28 << 10,
                subgroup_operations: 0xff,
                subgroup_stages: 0x7f,
                min_subgroup_size: 32,
                max_subgroup_size: 64,
                ..Caps::default()
            },
            uma: false,
            cache_coherent_uma: false,
            gpu_upload: true,
            reserved: true,
            raytracing: false,
            heaps: Default::default(),
        }
    }

    #[test]
    fn ray_tracing_is_tier_1_1_where_the_device_has_structures_and_ray_queries() {
        let ask5 = |raytracing| {
            ask_of(
                &Facts {
                    raytracing,
                    ..facts()
                },
                D3D12_FEATURE_D3D12_OPTIONS5,
                D3D12_FEATURE_DATA_D3D12_OPTIONS5::default(),
            )
            .unwrap()
        };
        assert_eq!(ask5(true).RaytracingTier, D3D12_RAYTRACING_TIER_1_1);
        assert_eq!(
            ask5(false).RaytracingTier,
            D3D12_RAYTRACING_TIER_NOT_SUPPORTED
        );
        assert_eq!(ask5(true).RenderPassesTier, D3D12_RENDER_PASS_TIER_0);
    }

    #[test]
    fn tiled_resources_are_tier_2_where_null_tiles_read_as_zeros() {
        let tier = |reserved, image, strict| {
            let facts = facts();
            let o = ask_of(
                &Facts {
                    caps: Caps {
                        sparse_residency_image_2d: image,
                        residency_non_resident_strict: strict,
                        ..facts.caps
                    },
                    reserved,
                    ..facts
                },
                D3D12_FEATURE_D3D12_OPTIONS,
                D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
            )
            .unwrap();
            o.TiledResourcesTier
        };
        assert_eq!(tier(true, true, true), D3D12_TILED_RESOURCES_TIER_2);
        assert_eq!(tier(true, true, false), D3D12_TILED_RESOURCES_TIER_1);
        assert_eq!(
            tier(false, true, true),
            D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED
        );
        assert_eq!(
            tier(true, false, true),
            D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED
        );
    }

    fn ask<T: Default>(feature: D3D12_FEATURE, t: T) -> Result<T, HRESULT> {
        ask_of(&facts(), feature, t)
    }

    fn ask_of<T: Default>(facts: &Facts, feature: D3D12_FEATURE, mut t: T) -> Result<T, HRESULT> {
        answer(
            feature,
            (&raw mut t).cast(),
            size_of::<T>() as u32,
            facts,
            &|_| None,
        )
        .map(|()| t)
    }

    #[test]
    fn a_device_without_the_optional_features_says_no_to_each() {
        let bare = Facts {
            caps: Caps::default(),
            ..facts()
        };
        let o = ask_of(
            &bare,
            D3D12_FEATURE_D3D12_OPTIONS,
            D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
        )
        .unwrap();
        assert!(!o.ROVsSupported.as_bool());
        assert!(!o.OutputMergerLogicOp.as_bool());
        assert!(!o.PSSpecifiedStencilRefSupported.as_bool());
        assert_eq!(
            o.ConservativeRasterizationTier,
            D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED
        );
        let o1 = ask_of(
            &bare,
            D3D12_FEATURE_D3D12_OPTIONS1,
            D3D12_FEATURE_DATA_D3D12_OPTIONS1::default(),
        )
        .unwrap();
        assert!(!o1.WaveOps.as_bool());
        let o3 = ask_of(
            &bare,
            D3D12_FEATURE_D3D12_OPTIONS3,
            D3D12_FEATURE_DATA_D3D12_OPTIONS3::default(),
        )
        .unwrap();
        assert!(!o3.BarycentricsSupported.as_bool());
        assert!(!o3.CopyQueueTimestampQueriesSupported.as_bool());
        let o9 = ask_of(
            &bare,
            D3D12_FEATURE_D3D12_OPTIONS9,
            D3D12_FEATURE_DATA_D3D12_OPTIONS9::default(),
        )
        .unwrap();
        assert!(!o9.AtomicInt64OnTypedResourceSupported.as_bool());
        let o7 = ask_of(
            &bare,
            D3D12_FEATURE_D3D12_OPTIONS7,
            D3D12_FEATURE_DATA_D3D12_OPTIONS7::default(),
        )
        .unwrap();
        assert_eq!(o7.MeshShaderTier, D3D12_MESH_SHADER_TIER_NOT_SUPPORTED);
    }

    #[test]
    fn feature_level_12_1_needs_rasterizer_ordered_views_and_conservative_rasterisation() {
        let levels = [D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_12_1];
        let asked = || D3D12_FEATURE_DATA_FEATURE_LEVELS {
            NumFeatureLevels: 2,
            pFeatureLevelsRequested: levels.as_ptr(),
            ..Default::default()
        };
        let top = |caps: Caps| {
            let f = Facts { caps, ..facts() };
            ask_of(&f, D3D12_FEATURE_FEATURE_LEVELS, asked())
                .unwrap()
                .MaxSupportedFeatureLevel
        };
        assert_eq!(top(Caps::default()), D3D_FEATURE_LEVEL_12_0);
        let rov = Caps {
            fragment_shader_interlock: true,
            ..Caps::default()
        };
        assert_eq!(top(rov), D3D_FEATURE_LEVEL_12_0);
        let both = Caps {
            conservative_tier: 1,
            ..rov
        };
        assert_eq!(top(both), D3D_FEATURE_LEVEL_12_1);
    }

    #[test]
    fn the_features_the_layer_needs_are_answered_from_the_caps() {
        let o12 = ask(
            D3D12_FEATURE_D3D12_OPTIONS12,
            D3D12_FEATURE_DATA_D3D12_OPTIONS12::default(),
        )
        .unwrap();
        assert!(o12.EnhancedBarriersSupported.as_bool());
        let o1 = ask(
            D3D12_FEATURE_D3D12_OPTIONS1,
            D3D12_FEATURE_DATA_D3D12_OPTIONS1::default(),
        )
        .unwrap();
        assert_eq!((o1.WaveLaneCountMin, o1.WaveLaneCountMax), (32, 64));
        let o7 = ask(
            D3D12_FEATURE_D3D12_OPTIONS7,
            D3D12_FEATURE_DATA_D3D12_OPTIONS7::default(),
        )
        .unwrap();
        assert_eq!(o7.MeshShaderTier, D3D12_MESH_SHADER_TIER_1);
        let o16 = ask(
            D3D12_FEATURE_D3D12_OPTIONS16,
            D3D12_FEATURE_DATA_D3D12_OPTIONS16::default(),
        )
        .unwrap();
        assert!(o16.GPUUploadHeapSupported.as_bool());
        let o22 = ask(OPTIONS22, [7u32; 4]).unwrap();
        assert_eq!(o22, [0; 4]);
    }

    #[test]
    fn options_13_to_21_answer_what_the_host_does() {
        let o13 = ask(
            D3D12_FEATURE_D3D12_OPTIONS13,
            D3D12_FEATURE_DATA_D3D12_OPTIONS13::default(),
        )
        .unwrap();
        assert!(o13.AlphaBlendFactorSupported.as_bool());
        assert!(!o13.InvertedViewportHeightFlipsYSupported.as_bool());
        let o14 = ask(
            D3D12_FEATURE_D3D12_OPTIONS14,
            D3D12_FEATURE_DATA_D3D12_OPTIONS14::default(),
        )
        .unwrap();
        assert!(o14.IndependentFrontAndBackStencilRefMaskSupported.as_bool());
        assert!(!o14.WriteableMSAATexturesSupported.as_bool());
        let o15 = ask(
            D3D12_FEATURE_D3D12_OPTIONS15,
            D3D12_FEATURE_DATA_D3D12_OPTIONS15::default(),
        )
        .unwrap();
        assert!(o15.TriangleFanSupported.as_bool());
        assert!(o15.DynamicIndexBufferStripCutSupported.as_bool());
        let o16 = ask(
            D3D12_FEATURE_D3D12_OPTIONS16,
            D3D12_FEATURE_DATA_D3D12_OPTIONS16::default(),
        )
        .unwrap();
        assert!(o16.DynamicDepthBiasSupported.as_bool());
        assert!(
            !ask(
                D3D12_FEATURE_D3D12_OPTIONS18,
                D3D12_FEATURE_DATA_D3D12_OPTIONS18::default()
            )
            .unwrap()
            .RenderPassesValid
            .as_bool()
        );
        let o19 = ask(
            D3D12_FEATURE_D3D12_OPTIONS19,
            D3D12_FEATURE_DATA_D3D12_OPTIONS19::default(),
        )
        .unwrap();
        assert_eq!(
            (
                o19.MaxSamplerDescriptorHeapSize,
                o19.MaxViewDescriptorHeapSize
            ),
            (2048, 1_000_000)
        );
        assert!(
            ask(
                D3D12_FEATURE_D3D12_OPTIONS17,
                D3D12_FEATURE_DATA_D3D12_OPTIONS17::default()
            )
            .is_ok()
        );
        assert!(
            ask(
                D3D12_FEATURE_D3D12_OPTIONS20,
                D3D12_FEATURE_DATA_D3D12_OPTIONS20::default()
            )
            .is_ok()
        );
        let o21 = ask(
            D3D12_FEATURE_D3D12_OPTIONS21,
            D3D12_FEATURE_DATA_D3D12_OPTIONS21::default(),
        )
        .unwrap();
        assert_eq!(o21.WorkGraphsTier, D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED);
        assert_eq!(o21.ExecuteIndirectTier, D3D12_EXECUTE_INDIRECT_TIER_1_0);
    }

    #[test]
    fn a_shader_model_above_the_hosts_is_brought_down_to_it() {
        let high = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_8,
        };
        assert_eq!(
            ask(D3D12_FEATURE_SHADER_MODEL, high)
                .unwrap()
                .HighestShaderModel,
            SHADER_MODEL
        );
        let low = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_0,
        };
        assert_eq!(
            ask(D3D12_FEATURE_SHADER_MODEL, low)
                .unwrap()
                .HighestShaderModel,
            D3D_SHADER_MODEL_6_0
        );
    }

    #[test]
    fn a_wrong_size_or_an_unknown_feature_is_refused() {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        let r = answer(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut o).cast(),
            4,
            &facts(),
            &|_| None,
        );
        assert_eq!(r, Err(E_INVALIDARG));
        let r = answer(
            D3D12_FEATURE(9999),
            (&raw mut o).cast(),
            4,
            &facts(),
            &|_| None,
        );
        assert_eq!(r, Err(E_INVALIDARG));
    }

    #[test]
    fn depth_stencil_formats_have_two_planes_and_colour_one() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert_eq!(plane_count(DXGI_FORMAT_D24_UNORM_S8_UINT), Some(2));
        assert_eq!(plane_count(DXGI_FORMAT_R32G8X24_TYPELESS), Some(2));
        assert_eq!(plane_count(DXGI_FORMAT_NV12), Some(2));
        assert_eq!(plane_count(DXGI_FORMAT_D32_FLOAT), Some(1));
        assert_eq!(plane_count(DXGI_FORMAT_R8G8B8A8_UNORM), Some(1));
        assert_eq!(plane_count(DXGI_FORMAT_UNKNOWN), None);
    }

    #[test]
    fn a_format_that_renders_and_is_stored_says_so() {
        use vk::FormatFeatureFlags2 as F;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        let (one, two) = support(
            F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT | F::STORAGE_IMAGE,
            F::UNIFORM_TEXEL_BUFFER,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
            | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
        assert_eq!(one.0 & both, both);
        assert_ne!(two.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0, 0);
        assert_eq!(two.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0, 0);
    }

    #[test]
    fn typed_unordered_access_is_claimed_only_where_d3d12_has_it() {
        use vk::FormatFeatureFlags2 as F;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let uav = D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
        let store = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0;
        // Stored to as a texel buffer alone: no typed unordered access.
        let (one, two) = support(
            F::SAMPLED_IMAGE,
            F::STORAGE_TEXEL_BUFFER | F::UNIFORM_TEXEL_BUFFER,
            DXGI_FORMAT_R32G32B32_FLOAT,
        );
        assert_eq!((one.0 & uav, two.0 & store), (0, 0));
        // Formats D3D12 refuses whatever the Vulkan driver stores to.
        for f in [DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_A4B4G4R4_UNORM] {
            let (one, two) = support(F::SAMPLED_IMAGE | F::STORAGE_IMAGE, F::empty(), f);
            assert_eq!((one.0 & uav, two.0 & store), (0, 0), "{f:?}");
        }
        let (one, two) = support(
            F::SAMPLED_IMAGE | F::STORAGE_IMAGE,
            F::empty(),
            DXGI_FORMAT_B8G8R8A8_UNORM,
        );
        assert_eq!((one.0 & uav, two.0 & store), (uav, store));
    }

    #[test]
    fn the_highest_feature_level_asked_for_that_is_reached_is_answered() {
        let levels = [
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_12_0,
            D3D_FEATURE_LEVEL_12_2,
        ];
        let asked = D3D12_FEATURE_DATA_FEATURE_LEVELS {
            NumFeatureLevels: 3,
            pFeatureLevelsRequested: levels.as_ptr(),
            ..Default::default()
        };
        let got = ask(D3D12_FEATURE_FEATURE_LEVELS, asked).unwrap();
        assert_eq!(got.MaxSupportedFeatureLevel, D3D_FEATURE_LEVEL_12_0);
        let only = [D3D_FEATURE_LEVEL_12_2];
        let asked = D3D12_FEATURE_DATA_FEATURE_LEVELS {
            NumFeatureLevels: 1,
            pFeatureLevelsRequested: only.as_ptr(),
            ..Default::default()
        };
        assert_eq!(
            ask(D3D12_FEATURE_FEATURE_LEVELS, asked).unwrap_err(),
            DXGI_ERROR_UNSUPPORTED
        );
    }
}
