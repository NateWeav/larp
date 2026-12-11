//! What a card's Vulkan driver offers of what this host uses.
//!
//! Read once per adapter ([`crate::instance`]) and kept as plain data, so
//! every choice made from it (which way pipelines are made, what a device
//! is created with) is a function of this alone and is tested without a
//! card.
//!
//! Each field is one of three things. A requirement ([`Caps::missing`]):
//! without it the host does not run, and the adapter is refused by name.
//! A degraded mode: the device is made without it, and what D3D12 asks of
//! it is refused where it is asked (a pipeline state, a sampler, a query)
//! or answered "no" by `CheckFeatureSupport`. A fact: a limit or property
//! read so an answer is truthful. Everything optional is enabled in
//! [`crate::device`] when offered, and nothing is enabled that is not
//! read here first.

/// The bytes of push constants the host lays out, the least it runs with.
pub use larp_bind::PUSH_BYTES;
/// The descriptor sets of a pipeline layout, the least it runs with.
pub use larp_bind::SET_COUNT;

/// How graphics pipelines are made on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkMode {
    /// The parts of a pipeline are compiled once into libraries, and a
    /// pipeline is linked from them without compiling anything: the driver
    /// says a link without optimisation is fast
    /// (`graphicsPipelineLibraryFastLinking`). The optimised pipeline is
    /// made behind it and takes its place.
    FastLink,
    /// Libraries, but a link may compile: the parts are still compiled
    /// once each, and the links run on the workers as whole pipelines do.
    Libraries,
    /// No libraries: every pipeline is compiled whole.
    Whole,
}

/// Which of two extensions of one name a feature comes from: the `KHR`
/// one where the driver has it (newer drivers list both, with one
/// structure), else the `EXT` one it was promoted from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    None,
    Khr,
    Ext,
}

impl Source {
    pub fn is_some(self) -> bool {
        self != Source::None
    }
}

/// The states `VK_EXT_extended_dynamic_state3` makes dynamic one by one,
/// of which the host uses these. Each one a driver lacks goes into the
/// pipeline's key instead and so splits what could have been one library.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicState3 {
    pub polygon_mode: bool,
    pub rasterization_samples: bool,
    pub sample_mask: bool,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub logic_op_enable: bool,
    pub color_blend_enable: bool,
    pub color_blend_equation: bool,
    pub color_write_mask: bool,
    pub depth_clamp_enable: bool,
    pub depth_clip_enable: bool,
    pub conservative_rasterization_mode: bool,
    pub line_rasterization_mode: bool,
}

impl DynamicState3 {
    /// Whether the fragment output part of a pipeline (blending, sample
    /// counts) can be one library for every blend state of a set of
    /// target formats.
    pub fn whole_fragment_output(&self) -> bool {
        self.color_blend_enable
            && self.color_blend_equation
            && self.color_write_mask
            && self.alpha_to_coverage_enable
            && self.sample_mask
    }
}

/// `VK_KHR_compute_shader_derivatives`, which this ash (Vulkan 1.3.281)
/// predates: its structure is `VK_NV_compute_shader_derivatives`'s, promoted
/// with the same `sType`, and SPIR-V's `SPV_KHR_compute_shader_derivatives`
/// asks for the KHR extension (VUID-VkShaderModuleCreateInfo-pCode-08742).
pub const COMPUTE_DERIVATIVES: &std::ffi::CStr = c"VK_KHR_compute_shader_derivatives";

/// What one physical device offers of what the host uses. `false` (or 0)
/// where the extension is missing or its feature is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    /// The device's `apiVersion`.
    pub api_version: u32,

    // Core features without which nothing here runs ([`Caps::missing`]).
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub descriptor_indexing: bool,
    pub scalar_block_layout: bool,
    pub sampler_anisotropy: bool,
    pub independent_blend: bool,
    pub multi_draw_indirect: bool,
    pub draw_indirect_count: bool,
    pub depth_clamp: bool,
    pub depth_bias_clamp: bool,
    pub depth_bounds: bool,
    pub dual_src_blend: bool,
    pub sample_rate_shading: bool,
    pub shader_int16: bool,
    pub shader_int64: bool,
    pub shader_float16: bool,
    pub image_cube_array: bool,
    pub texture_compression_bc: bool,
    pub geometry_shader: bool,
    pub tessellation_shader: bool,
    pub fragment_stores_and_atomics: bool,
    /// `shaderDemoteToHelperInvocation`: HLSL's `discard`, which leaves
    /// the lane a helper for derivatives. Required of every 1.3 device.
    pub shader_demote_to_helper: bool,
    /// `hostQueryReset`: query heaps are made with every query reset, so
    /// a query never written is known not to be available. Required of
    /// every 1.2 device.
    pub host_query_reset: bool,

    // Limits the host depends on.
    /// `maxPushConstantsSize`: at least [`PUSH_BYTES`] (Vulkan guarantees
    /// 128), else the host's layout does not fit (required).
    pub max_push_constants_size: u32,
    /// `maxBoundDescriptorSets`: at least [`SET_COUNT`] (required).
    pub max_bound_descriptor_sets: u32,
    /// `maxColorAttachments`: D3D12's 8 render targets (required; Vulkan
    /// guarantees 4).
    pub max_color_attachments: u32,
    /// `maxVertexInputBindings` and `maxVertexInputAttributes`: D3D12 has
    /// 32 input slots and 32 elements; a slot or element past the
    /// device's count is refused where an input layout names it.
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attributes: u32,
    /// `maxViewports`: 1 without `multiViewport`; D3D12 has 16.
    pub max_viewports: u32,
    /// `maxSamplerAllocationCount`: how many samplers may exist at once
    /// (D3D12's sampler heaps hold 2048, its static samplers are more).
    pub max_sampler_allocation_count: u32,
    /// The offset alignments of texel buffer and storage buffer views
    /// (D3D12's are 16 bytes for both; a device asking more makes the
    /// views part shift a view's start into the shader).
    pub min_texel_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,

    // Pipelines from libraries.
    /// `VK_EXT_graphics_pipeline_library` and its feature.
    pub graphics_pipeline_library: bool,
    /// The driver links libraries without compiling.
    pub fast_linking: bool,
    /// Interpolation decorations need not match between the libraries of
    /// the vertex side and the fragment side.
    pub independent_interpolation: bool,
    /// `VK_EXT_extended_dynamic_state` and `2` (both core in 1.3; the
    /// second's `logicOp` and patch control points are not).
    pub dynamic_logic_op: bool,
    pub dynamic_patch_control_points: bool,
    pub dynamic_state3: DynamicState3,
    /// `dynamicPrimitiveTopologyUnrestricted` (a property of
    /// `VK_EXT_extended_dynamic_state3`): a draw may use a topology of
    /// another class than the pipeline's.
    pub dynamic_topology_unrestricted: bool,
    /// `VK_EXT_vertex_input_dynamic_state`: no vertex input libraries.
    pub vertex_input_dynamic_state: bool,

    // Rasteriser and output (degraded: refused where a pipeline asks).
    /// `fillModeNonSolid`: D3D12's `FILL_MODE_WIREFRAME`.
    pub fill_mode_non_solid: bool,
    /// `logicOp`: D3D12's `LogicOpEnable`.
    pub logic_op: bool,
    /// `multiViewport`: more than one viewport and scissor.
    pub multi_viewport: bool,
    /// `wideLines`: D3D12 draws multisampled lines 1.4 pixels wide.
    pub wide_lines: bool,
    /// `VK_KHR_line_rasterization` (or `EXT`) and the modes D3D12's line
    /// flags name: quadrilateral lines (`rectangularLines`), aliased
    /// (`bresenhamLines`) and alpha-antialiased (`smoothLines`).
    pub line_rasterization: Source,
    pub rectangular_lines: bool,
    pub bresenham_lines: bool,
    pub smooth_lines: bool,
    /// `VK_KHR_vertex_attribute_divisor` (or `EXT`): D3D12's
    /// `InstanceDataStepRate` other than 1, 0 with
    /// `vertexAttributeInstanceRateZeroDivisor`, up to
    /// `maxVertexAttribDivisor`.
    pub vertex_attribute_divisor: Source,
    pub vertex_attribute_zero_divisor: bool,
    pub max_vertex_attrib_divisor: u32,
    /// `VK_EXT_depth_bias_control` with `depthBiasExact`: the constant
    /// bias of UNORM depth in D3D12's exact unit
    /// ([`crate::convert::state::DepthBias`]).
    pub depth_bias_control: bool,
    pub depth_bias_exact: bool,
    /// `VK_EXT_depth_clip_enable`.
    pub depth_clip_enable: bool,
    /// `VK_EXT_conservative_rasterization`, and the D3D12 tier its
    /// properties reach ([`conservative_tier`]).
    pub conservative_rasterization: bool,
    pub conservative_tier: u8,
    /// `multiview` (core 1.1): D3D12's view instancing would be made of
    /// it; the pipeline engine makes every pipeline with a view mask of 0.
    pub multiview: bool,
    /// `vulkanMemoryModel` (and its device scope), `variablePointers` (and
    /// its storage-buffer form) and `storageBuffer16BitAccess` (cores 1.2
    /// and 1.1, optional): not used by the translator; enabled where offered
    /// because FidelityFX's shaders declare them (`crate::vendor::amd`), and
    /// a core feature is the host's to enable.
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub variable_pointers_storage_buffer: bool,
    pub variable_pointers: bool,
    pub storage_buffer_16bit_access: bool,
    /// `maintenance5` (vertex buffers bound with `VK_WHOLE_SIZE` beside
    /// sized ones) and `maintenance6`.
    pub maintenance5: bool,
    pub maintenance6: bool,
    /// `VK_EXT_shader_module_identifier`: a pipeline whose compiled data
    /// is in its pipeline cache is made from its shaders' identifiers, the
    /// SPIR-V never handed to the driver
    /// (`crate::pipeline::Engine`'s loads from the store).
    pub shader_module_identifier: bool,
    /// `VK_FORMAT_A8_UNORM_KHR` (`maintenance5`) sampled, stored, drawn
    /// and blended to, and copied: DXGI's `A8_UNORM` exactly
    /// ([`crate::convert::format::use_alpha8`]).
    pub alpha8: bool,
    /// `VK_EXT_dynamic_rendering_unused_attachments`: a pipeline draws in
    /// a rendering scope whose attachments are not exactly its own (a view
    /// where it has no format, none where it has one), as D3D12 draws with
    /// targets bound that a pipeline does not declare or declared ones not
    /// bound ([`crate::d3d12::draw`]).
    pub dynamic_rendering_unused_attachments: bool,

    // Samplers and descriptors.
    /// `samplerMirrorClampToEdge`: D3D12's `MIRROR_ONCE`.
    pub sampler_mirror_clamp_to_edge: bool,
    /// `samplerFilterMinmax`: D3D12's minimum and maximum filters.
    pub sampler_filter_minmax: bool,
    /// `VK_EXT_custom_border_color` and `customBorderColorWithoutFormat`:
    /// D3D12's border colours are given without the view's format.
    pub custom_border_color: bool,
    pub custom_border_color_without_format: bool,
    /// `VK_EXT_robustness2`'s `nullDescriptor`: D3D12's null views and
    /// null vertex buffers, which read zeros.
    pub null_descriptor: bool,
    /// `robustBufferAccess2` (with `robustBufferAccess`, which it needs):
    /// D3D12's bounds on buffer views, vertex and index fetches. A read
    /// past a view's range is zero and a write past it is dropped, as
    /// D3D12 defines them, and an indexed draw past its index buffer
    /// fetches index 0. Off with `LARP_VK_ROBUST=0`.
    pub robust_buffer_access2: bool,
    /// `robustImageAccess2`: a texel read outside a texture view is zero
    /// (alpha one where the format has none), a write there dropped, as
    /// D3D12 defines them. Off with `LARP_VK_ROBUST=0`.
    pub robust_image_access2: bool,
    /// `drawIndirectFirstInstance`: an indirect draw's arguments may start
    /// at an instance other than 0, as D3D12's `StartInstanceLocation`
    /// does (VUID-VkDrawIndirectCommand-firstInstance-00501 without it).
    pub draw_indirect_first_instance: bool,
    /// `VK_EXT_image_view_min_lod`: a texture view's `ResourceMinLODClamp`
    /// (the least mip level it samples, of the resource's), where the
    /// streamed textures' views say which mips are there.
    pub image_view_min_lod: bool,
    /// `VK_EXT_image_sliced_view_of_3d`: a 3D texture's storage view of
    /// some of its depth slices, as D3D12's `FirstWSlice` and `WSize`.
    pub image_sliced_view_of_3d: bool,
    /// `separateDepthStencilLayouts` (1.2 core, optional): the depth and
    /// stencil planes of a texture in layouts of their own, as D3D12's
    /// barriers on one plane of a depth-stencil texture move them.
    pub separate_depth_stencil_layouts: bool,
    /// Descriptor indexing beyond [`Caps::descriptor_indexing`]'s
    /// required part: updates after bind of texel buffers (both kinds) and
    /// of acceleration structures, a variable count in the last binding,
    /// and non-uniform indexing of every kind the heaps have.
    pub texel_buffer_update_after_bind: bool,
    pub acceleration_structure_update_after_bind: bool,
    pub variable_descriptor_count: bool,
    pub non_uniform_indexing_all: bool,
    /// The heaps indexed by a value the code computes without the
    /// `NonUniform` mark (the same index for every lane of a draw): the
    /// four kinds core Vulkan has, and the two kinds of texel buffer.
    pub array_dynamic_indexing: bool,
    pub texel_array_dynamic_indexing: bool,
    pub descriptor_buffer: bool,
    pub mutable_descriptor_type: bool,
    /// `VK_EXT_descriptor_buffer`'s binding counts: the heaps bind two
    /// buffers, one of resources and one of samplers (Vulkan guarantees
    /// 3, 1 and 1).
    pub max_descriptor_buffer_bindings: u32,
    pub max_resource_descriptor_buffer_bindings: u32,
    pub max_sampler_descriptor_buffer_bindings: u32,

    // Shaders: what the translator's SPIR-V (1.6, for Vulkan 1.3) may use.
    /// `shaderDrawParameters`: `SV_InstanceID` without the first instance.
    pub shader_draw_parameters: bool,
    /// The subgroup operations (`subgroupSupportedOperations`) and stages
    /// (`subgroupSupportedStages`) as Vulkan's bits, and whether quad
    /// operations are in every stage: the wave intrinsics ([`Caps::wave_ops`]).
    pub subgroup_operations: u32,
    pub subgroup_stages: u32,
    pub subgroup_quad_all_stages: bool,
    pub shader_int8: bool,
    pub shader_float64: bool,
    pub storage_image_extended_formats: bool,
    pub storage_image_read_without_format: bool,
    pub storage_image_write_without_format: bool,
    pub storage_image_multisample: bool,
    pub image_gather_extended: bool,
    /// A sample's level clamped from below (`shaderResourceMinLod`).
    pub resource_min_lod: bool,
    /// Stores and atomics from the stages before the rasteriser.
    pub vertex_stores_and_atomics: bool,
    pub clip_distance: bool,
    pub cull_distance: bool,
    /// 64-bit atomics on buffers and group-shared memory (core 1.2's
    /// `VK_KHR_shader_atomic_int64`) and on images
    /// (`VK_EXT_shader_image_atomic_int64`).
    pub buffer_int64_atomics: bool,
    pub shared_int64_atomics: bool,
    pub image_int64_atomics: bool,
    /// `VK_KHR_fragment_shader_barycentric`: `SV_Barycentrics`.
    pub fragment_shader_barycentric: bool,
    /// `VK_KHR_compute_shader_derivatives` with linear groups: derivatives and
    /// implicit-LOD sampling in compute shaders (shader model 6.6's, as DXC
    /// writes them for SPIR-V, `ComputeDerivativeGroupLinearKHR`).
    pub compute_derivatives: bool,
    /// `VK_EXT_fragment_shader_interlock` with pixel interlock:
    /// rasterizer-ordered views.
    pub fragment_shader_interlock: bool,
    /// `VK_EXT_shader_stencil_export`: `SV_StencilRef`.
    pub shader_stencil_export: bool,
    /// `shaderOutputLayer` and `shaderOutputViewportIndex`: render target
    /// array index and viewport index from the vertex side without a
    /// geometry stage.
    pub shader_output_layer: bool,
    pub shader_output_viewport_index: bool,
    /// `occlusionQueryPrecise`: an occlusion query counts samples exactly
    /// (without it a nonzero count may be any nonzero number).
    pub occlusion_query_precise: bool,
    pub pipeline_statistics_query: bool,

    // Stages and ray tracing.
    pub mesh_shader: bool,
    pub task_shader: bool,
    /// Mesh shading's other features and the limits D3D12's tier 1 needs
    /// ([`Caps::mesh_tier1_limits`]).
    pub mesh_primitive_shading_rate: bool,
    pub mesh_multiview: bool,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_work_group_invocations: u32,
    pub max_task_work_group_invocations: u32,
    pub max_task_payload_size: u32,
    pub max_mesh_shared_memory_size: u32,
    pub acceleration_structure: bool,
    pub ray_query: bool,

    // Memory.
    /// `VK_EXT_external_memory_host`: title memory shown to the card.
    pub external_memory_host: bool,
    /// The alignment a host pointer and its size need to be imported.
    pub host_pointer_alignment: u64,
    pub sparse_binding: bool,
    pub sparse_residency_buffer: bool,
    pub sparse_residency_image_2d: bool,
    pub sparse_residency_image_3d: bool,
    pub sparse_residency_aliased: bool,
    /// `residencyNonResidentStrict`: what a sparse resource has no memory
    /// bound at reads as zeros, and writes to it are dropped (D3D12's
    /// NULL tiles from tiled resources tier 2).
    pub residency_non_resident_strict: bool,

    // Waves.
    /// The fewest and most lanes a wave (subgroup) has
    /// (`minSubgroupSize`, `maxSubgroupSize`; 0 where not read).
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,

    // Timing.
    /// `VK_KHR_calibrated_timestamps` (or `EXT`) with both the device's
    /// time domain and the CPU's performance counter
    /// (`ID3D12CommandQueue::GetClockCalibration`).
    pub calibrated_timestamps: Source,

    // Diagnostics.
    /// `VK_EXT_device_fault` (`deviceFault`, and `deviceFaultVendorBinary`):
    /// what the driver knows of a device loss ([`crate::Device::fault_report`]).
    pub device_fault: bool,
    pub device_fault_vendor_binary: bool,
    /// `VK_EXT_device_address_binding_report`: the debug messenger hears
    /// of every range of addresses bound and unbound, so a faulting
    /// address can be named. Left off where the breadcrumbs are
    /// (`crate::d3d12::Options::breadcrumbs`): it makes binds into memory
    /// of many resources slow on AMD's driver.
    pub address_binding_report: bool,
    /// `VK_AMD_buffer_marker`: `WriteBufferImmediate`'s markers, written
    /// when the work before starts or ends.
    pub buffer_marker: bool,

    // The rest.
    pub fragment_shading_rate: bool,
    pub swapchain: bool,
}

/// `VK_API_VERSION_1_3`: the oldest version the host runs on.
pub const MIN_API_VERSION: u32 = make_version(1, 3, 0);

/// A Vulkan version number (`VK_MAKE_API_VERSION` of variant 0).
pub const fn make_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}

/// D3D12's render targets.
pub const COLOR_TARGETS: u32 = 8;

/// The subgroup operations the wave intrinsics need: basic, vote,
/// arithmetic, ballot, shuffle and quad (`VkSubgroupFeatureFlagBits`).
pub const WAVE_OPERATIONS: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x80;
/// The stages they are needed in first: compute and fragment
/// (`VkShaderStageFlagBits`).
pub const WAVE_STAGES: u32 = 0x20 | 0x10;
/// The vertex stage, and the mesh and task stages of `VK_EXT_mesh_shader`.
pub const VERTEX_STAGE: u32 = 0x1;
pub const MESH_STAGES: u32 = 0x40 | 0x80;

/// D3D12's conservative rasterisation tier from Vulkan's properties
/// (`VkPhysicalDeviceConservativeRasterizationPropertiesEXT`): tier 1 is an
/// overestimation of at most half a pixel, tier 2 at most 1/256 of a
/// pixel with degenerate triangles drawn (D3D12 does not cull post-snap
/// degenerates from tier 2), tier 3 adds `SV_InnerCoverage`
/// (`fullyCoveredFragmentShaderInputVariable`). 0: none.
pub fn conservative_tier(
    extension: bool,
    overestimation: f32,
    degenerate_triangles_rasterized: bool,
    inner_coverage: bool,
) -> u8 {
    // NaN reads as no tier.
    if !extension || overestimation.is_nan() || overestimation > 0.5 {
        return 0;
    }
    if overestimation > 1.0 / 256.0 || !degenerate_triangles_rasterized {
        return 1;
    }
    if inner_coverage { 3 } else { 2 }
}

impl Caps {
    /// What the host cannot run without and this device lacks, by name:
    /// empty for a device it runs on.
    pub fn missing(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.api_version < MIN_API_VERSION {
            out.push("Vulkan 1.3");
        }
        let needed = [
            (self.dynamic_rendering, "dynamicRendering"),
            (self.synchronization2, "synchronization2"),
            (self.maintenance4, "maintenance4"),
            (self.timeline_semaphore, "timelineSemaphore"),
            (self.buffer_device_address, "bufferDeviceAddress"),
            (self.descriptor_indexing, "descriptorIndexing"),
            (self.scalar_block_layout, "scalarBlockLayout"),
            (self.sampler_anisotropy, "samplerAnisotropy"),
            (self.independent_blend, "independentBlend"),
            (self.multi_draw_indirect, "multiDrawIndirect"),
            (self.draw_indirect_count, "drawIndirectCount"),
            (self.depth_clamp, "depthClamp"),
            (self.depth_bias_clamp, "depthBiasClamp"),
            (self.dual_src_blend, "dualSrcBlend"),
            (self.sample_rate_shading, "sampleRateShading"),
            (self.shader_int16, "shaderInt16"),
            (self.shader_int64, "shaderInt64"),
            (self.image_cube_array, "imageCubeArray"),
            (self.texture_compression_bc, "textureCompressionBC"),
            (self.fragment_stores_and_atomics, "fragmentStoresAndAtomics"),
            (
                self.shader_demote_to_helper,
                "shaderDemoteToHelperInvocation",
            ),
            (self.host_query_reset, "hostQueryReset"),
            (
                self.max_push_constants_size >= PUSH_BYTES,
                "maxPushConstantsSize of 256 bytes",
            ),
            (
                self.max_bound_descriptor_sets >= SET_COUNT,
                "maxBoundDescriptorSets of 10",
            ),
            (
                self.max_color_attachments >= COLOR_TARGETS,
                "maxColorAttachments of 8",
            ),
            (self.swapchain, "VK_KHR_swapchain"),
        ];
        out.extend(needed.iter().filter(|(has, _)| !has).map(|&(_, name)| name));
        out
    }

    /// The way graphics pipelines are made on this device.
    pub fn link_mode(&self) -> LinkMode {
        match (self.graphics_pipeline_library, self.fast_linking) {
            (true, true) => LinkMode::FastLink,
            (true, false) => LinkMode::Libraries,
            (false, _) => LinkMode::Whole,
        }
    }

    /// Whether the wave intrinsics run in compute and pixel shaders: every
    /// operation of [`WAVE_OPERATIONS`] in both stages (D3D12's `WaveOps`).
    pub fn wave_ops(&self) -> bool {
        self.wave_ops_in(WAVE_STAGES)
    }

    /// Whether the wave intrinsics run in all of `stages` (Vulkan's bits),
    /// quad operations included (`subgroupQuadOperationsInAllStages`
    /// where a stage other than fragment and compute is asked).
    pub fn wave_ops_in(&self, stages: u32) -> bool {
        let quad_elsewhere = stages & !WAVE_STAGES != 0;
        self.subgroup_operations & WAVE_OPERATIONS == WAVE_OPERATIONS
            && self.subgroup_stages & stages == stages
            && (!quad_elsewhere || self.subgroup_quad_all_stages)
    }

    /// Whether the mesh shading limits reach what D3D12's mesh shader
    /// tier 1 promises a shader: 256 output vertices and primitives, 128
    /// threads in a mesh and in an amplification group, a 16 KiB payload
    /// and 28 KiB of group-shared memory. (`VK_EXT_mesh_shader` guarantees
    /// the same least values, so a driver below them is out of its
    /// specification; read anyway.)
    pub fn mesh_tier1_limits(&self) -> bool {
        self.max_mesh_output_vertices >= 256
            && self.max_mesh_output_primitives >= 256
            && self.max_mesh_work_group_invocations >= 128
            && self.max_task_work_group_invocations >= 128
            && self.max_task_payload_size >= 16 << 10
            && self.max_mesh_shared_memory_size >= 28 << 10
    }

    /// Whether the descriptor heaps can be descriptor buffers: the
    /// extension, mutable descriptors, and the two buffers they bind.
    pub fn descriptor_buffers_usable(&self) -> bool {
        self.descriptor_buffer
            && self.mutable_descriptor_type
            && self.max_descriptor_buffer_bindings >= 2
            && self.max_resource_descriptor_buffer_bindings >= 1
            && self.max_sampler_descriptor_buffer_bindings >= 1
    }

    /// D3D12's rasterizer-ordered views: pixel interlock.
    pub fn rovs(&self) -> bool {
        self.fragment_shader_interlock
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with every core requirement and nothing optional.
    pub(crate) fn bare() -> Caps {
        Caps {
            api_version: MIN_API_VERSION,
            dynamic_rendering: true,
            synchronization2: true,
            maintenance4: true,
            timeline_semaphore: true,
            buffer_device_address: true,
            descriptor_indexing: true,
            scalar_block_layout: true,
            sampler_anisotropy: true,
            independent_blend: true,
            multi_draw_indirect: true,
            draw_indirect_count: true,
            depth_clamp: true,
            depth_bias_clamp: true,
            dual_src_blend: true,
            sample_rate_shading: true,
            shader_int16: true,
            shader_int64: true,
            image_cube_array: true,
            texture_compression_bc: true,
            fragment_stores_and_atomics: true,
            shader_demote_to_helper: true,
            host_query_reset: true,
            max_push_constants_size: PUSH_BYTES,
            max_bound_descriptor_sets: SET_COUNT,
            max_color_attachments: COLOR_TARGETS,
            swapchain: true,
            ..Caps::default()
        }
    }

    #[test]
    fn a_device_with_the_core_requirements_misses_nothing() {
        assert!(bare().missing().is_empty());
    }

    #[test]
    fn what_is_missing_is_named() {
        let caps = Caps {
            api_version: make_version(1, 2, 198),
            timeline_semaphore: false,
            ..bare()
        };
        assert_eq!(caps.missing(), ["Vulkan 1.3", "timelineSemaphore"]);
        assert_eq!(Caps::default().missing().len(), 27);
    }

    #[test]
    fn a_device_with_vulkans_least_push_constants_is_refused_by_name() {
        // 128 bytes is all Vulkan guarantees; the host lays out 256.
        let caps = Caps {
            max_push_constants_size: 128,
            ..bare()
        };
        assert_eq!(caps.missing(), ["maxPushConstantsSize of 256 bytes"]);
        let caps = Caps {
            max_bound_descriptor_sets: 8,
            max_color_attachments: 4,
            ..bare()
        };
        assert_eq!(
            caps.missing(),
            ["maxBoundDescriptorSets of 10", "maxColorAttachments of 8"]
        );
    }

    #[test]
    fn nothing_optional_is_required() {
        // Every optional feature off, every optional limit at zero: the
        // device still runs, degraded.
        let caps = bare();
        assert!(caps.missing().is_empty());
        assert!(!caps.wave_ops());
        assert!(!caps.mesh_tier1_limits());
        assert!(!caps.descriptor_buffers_usable());
        assert!(!caps.rovs());
        assert_eq!(caps.conservative_tier, 0);
    }

    #[test]
    fn the_link_mode_follows_the_library_extension_and_its_fast_link_property() {
        assert_eq!(bare().link_mode(), LinkMode::Whole);
        let libraries = Caps {
            graphics_pipeline_library: true,
            ..bare()
        };
        assert_eq!(libraries.link_mode(), LinkMode::Libraries);
        let fast = Caps {
            fast_linking: true,
            ..libraries
        };
        assert_eq!(fast.link_mode(), LinkMode::FastLink);
        // The property without the extension's feature means nothing.
        let stray = Caps {
            fast_linking: true,
            ..bare()
        };
        assert_eq!(stray.link_mode(), LinkMode::Whole);
    }

    #[test]
    fn one_fragment_output_library_needs_every_blend_state_dynamic() {
        let mut d = DynamicState3 {
            color_blend_enable: true,
            color_blend_equation: true,
            color_write_mask: true,
            alpha_to_coverage_enable: true,
            sample_mask: true,
            ..DynamicState3::default()
        };
        assert!(d.whole_fragment_output());
        d.color_blend_equation = false;
        assert!(!d.whole_fragment_output());
    }

    #[test]
    fn wave_ops_need_every_operation_in_compute_and_pixel_shaders() {
        let all = Caps {
            subgroup_operations: 0xff,
            subgroup_stages: 0x7f,
            ..bare()
        };
        assert!(all.wave_ops());
        let no_quad = Caps {
            subgroup_operations: 0x7f,
            ..all
        };
        assert!(!no_quad.wave_ops());
        let compute_only = Caps {
            subgroup_stages: 0x20,
            ..all
        };
        assert!(!compute_only.wave_ops());
        // The vertex stage needs quad operations in every stage too.
        assert!(!all.wave_ops_in(VERTEX_STAGE | WAVE_STAGES));
        let quad_everywhere = Caps {
            subgroup_quad_all_stages: true,
            ..all
        };
        assert!(quad_everywhere.wave_ops_in(VERTEX_STAGE | WAVE_STAGES));
    }

    #[test]
    fn the_conservative_tier_follows_the_overestimation_and_what_is_drawn() {
        assert_eq!(conservative_tier(false, 0.0, true, true), 0);
        assert_eq!(conservative_tier(true, 0.75, true, true), 0);
        assert_eq!(conservative_tier(true, f32::NAN, true, true), 0);
        assert_eq!(conservative_tier(true, 0.5, true, true), 1);
        assert_eq!(conservative_tier(true, 1.0 / 256.0, false, true), 1);
        assert_eq!(conservative_tier(true, 1.0 / 256.0, true, false), 2);
        assert_eq!(conservative_tier(true, 0.0, true, true), 3);
    }

    #[test]
    fn the_mesh_tier_needs_d3d12s_least_limits() {
        let mesh = Caps {
            mesh_shader: true,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_mesh_work_group_invocations: 128,
            max_task_work_group_invocations: 128,
            max_task_payload_size: 16 << 10,
            max_mesh_shared_memory_size: 28 << 10,
            ..bare()
        };
        assert!(mesh.mesh_tier1_limits());
        let short = Caps {
            max_mesh_output_primitives: 128,
            ..mesh
        };
        assert!(!short.mesh_tier1_limits());
    }

    #[test]
    fn descriptor_buffers_need_mutable_descriptors_and_two_bindings() {
        let d = Caps {
            descriptor_buffer: true,
            mutable_descriptor_type: true,
            max_descriptor_buffer_bindings: 3,
            max_resource_descriptor_buffer_bindings: 1,
            max_sampler_descriptor_buffer_bindings: 1,
            ..bare()
        };
        assert!(d.descriptor_buffers_usable());
        assert!(
            !Caps {
                max_descriptor_buffer_bindings: 1,
                ..d
            }
            .descriptor_buffers_usable()
        );
        assert!(
            !Caps {
                mutable_descriptor_type: false,
                ..d
            }
            .descriptor_buffers_usable()
        );
    }
}
