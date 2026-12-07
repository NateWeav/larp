//! What a card's Vulkan driver offers of what this host uses.
//!
//! Read once per adapter ([`crate::instance`]) and kept as plain data, so
//! every choice made from it (which way pipelines are made, what a device
//! is created with) is a function of this alone and is tested without a
//! card.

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

/// What one physical device offers of what the host uses. `false` where
/// the extension is missing or its feature is off.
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
    /// `VK_EXT_vertex_input_dynamic_state`: no vertex input libraries.
    pub vertex_input_dynamic_state: bool,

    // Descriptors.
    pub descriptor_buffer: bool,
    pub mutable_descriptor_type: bool,

    // Stages and ray tracing.
    pub mesh_shader: bool,
    pub task_shader: bool,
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

    // Waves.
    /// The fewest and most lanes a wave (subgroup) has
    /// (`minSubgroupSize`, `maxSubgroupSize`; 0 where not read).
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,

    // The rest.
    pub fragment_shading_rate: bool,
    pub custom_border_color: bool,
    pub depth_clip_enable: bool,
    pub conservative_rasterization: bool,
    pub swapchain: bool,
    /// Depth and stencil planes in layouts of their own (1.2 core,
    /// optional): a D3D12 barrier on one plane of a depth-stencil texture.
    pub separate_depth_stencil_layouts: bool,
    /// `VK_EXT_robustness2`'s `nullDescriptor`: D3D12's null views.
    pub null_descriptor: bool,
    /// D3D12's `MIRROR_ONCE` addressing and minimum and maximum filters
    /// (1.2 core, optional).
    pub sampler_mirror_clamp_to_edge: bool,
    pub sampler_filter_minmax: bool,
}

/// `VK_API_VERSION_1_3`: the oldest version the host runs on.
pub const MIN_API_VERSION: u32 = make_version(1, 3, 0);

/// A Vulkan version number (`VK_MAKE_API_VERSION` of variant 0).
pub const fn make_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with every core requirement and nothing optional.
    fn bare() -> Caps {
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
        assert_eq!(Caps::default().missing().len(), 22);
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
}
