//! The Vulkan instance and the adapters it lists.
//!
//! The loader (`vulkan-1.dll`) is found at run time: a machine without one
//! gets an error from [`Instance::new`] and nothing else of the process is
//! touched. Each adapter is read once into [`Caps`] and an [`Identity`];
//! what is compiled for one identity is never given to another
//! ([`Identity::scope`]).

use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::caps::{Caps, DynamicState3};

/// The instance, alive as long as anything made from it.
pub struct Instance {
    // Kept for the loader's library, which the instance's functions are in.
    _entry: ash::Entry,
    raw: ash::Instance,
    /// The instance extensions enabled.
    pub surface: bool,
    pub win32_surface: bool,
    pub swapchain_colorspace: bool,
    pub debug_utils: bool,
    /// Where the validation layer's reports go, with validation on.
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

/// Errors the validation layer reported in this process, and the first of
/// their texts: what a test run with validation reads to fail on them.
static VALIDATION_ERRORS: AtomicU64 = AtomicU64::new(0);
static VALIDATION_TEXTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The errors the validation layer reported in this process so far.
pub fn validation_errors() -> u64 {
    VALIDATION_ERRORS.load(Ordering::Acquire)
}

/// The texts of the first errors [`validation_errors`] counts.
pub fn validation_messages() -> Vec<String> {
    VALIDATION_TEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// The validation layer's report: errors and warnings to `tracing`,
/// errors counted.
unsafe extern "system" fn report(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes its report, alive for the call.
    let text = unsafe { data.as_ref() }
        // SAFETY: as above; the message is a null-terminated string.
        .and_then(|d| unsafe { d.message_as_c_str() })
        .map(|m| m.to_string_lossy().into_owned())
        .unwrap_or_default();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ERRORS.fetch_add(1, Ordering::AcqRel);
        let mut texts = VALIDATION_TEXTS.lock().unwrap_or_else(|e| e.into_inner());
        if texts.len() < 32 {
            texts.push(text.clone());
        }
        if tracing::dispatcher::has_been_set() {
            tracing::error!(%text, "vulkan validation");
        } else {
            // A test without a subscriber: said where it is seen.
            eprintln!("vulkan validation: {text}");
        }
    } else {
        tracing::warn!(%text, "vulkan validation");
    }
    vk::FALSE
}

/// Who compiles for an adapter: the card, its driver and the driver's own
/// mark for what it compiled. Two adapters with one identity can share
/// what was compiled; a driver update changes it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Identity {
    pub vendor_id: u32,
    pub device_id: u32,
    /// The driver's version, in the vendor's own encoding.
    pub driver_version: u32,
    /// `VkDriverId` (0 unknown).
    pub driver_id: i32,
    /// `pipelineCacheUUID`: the driver's mark on pipeline cache data.
    pub pipeline_cache_uuid: [u8; 16],
    /// `deviceUUID`: which of two cards of one model this is.
    pub device_uuid: [u8; 16],
    /// A software or remote device: nothing of it is kept on disk.
    pub transient: bool,
}

impl Identity {
    /// The folder what this adapter compiles is kept in, `capture` for a
    /// run under a capture tool (whose pipelines are not the plain ones):
    /// nothing compiled by one driver for one card lies beside what
    /// another compiled. `None` where the identity is incomplete (a
    /// software device, an id or version of zero, no UUID): what is
    /// compiled then lives in the process's memory only, and nothing is
    /// read from or written to disk. The same rule as the D3D12 host's
    /// (`larp-gpu` `pipeline/blobs.rs`).
    pub fn scope(&self, capture: bool) -> Option<String> {
        let blank = |uuid: &[u8; 16]| uuid.iter().all(|&b| b == 0);
        if self.transient
            || self.vendor_id == 0
            || self.device_id == 0
            || self.driver_version == 0
            || blank(&self.pipeline_cache_uuid)
            || blank(&self.device_uuid)
        {
            return None;
        }
        let mut hash = blake3::Hasher::new();
        hash.update(&self.vendor_id.to_le_bytes());
        hash.update(&self.device_id.to_le_bytes());
        hash.update(&self.driver_id.to_le_bytes());
        hash.update(&self.pipeline_cache_uuid);
        hash.update(&self.device_uuid);
        let adapter = &hash.finalize().to_hex()[..16];
        let mode = if capture { "capture" } else { "plain" };
        Some(format!(
            "vulkan-v1-{adapter}-{:016x}-{mode}",
            self.driver_version
        ))
    }
}

/// What a physical device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

/// One physical device, as read at enumeration.
#[derive(Clone, Debug)]
pub struct Adapter {
    pub physical: vk::PhysicalDevice,
    pub name: String,
    pub kind: Kind,
    pub identity: Identity,
    /// The driver's name and its own version text (`driverInfo`).
    pub driver_name: String,
    pub driver_info: String,
    pub caps: Caps,
    /// The memory of the device's own heaps, in bytes.
    pub dedicated_memory: u64,
    /// The adapter's LUID (`deviceLUID`), where the driver gives one: what
    /// DXGI names the same adapter by.
    pub luid: Option<[u8; 8]>,
    /// Nanoseconds a time stamp tick is (`timestampPeriod`).
    pub timestamp_period: f32,
}

impl Instance {
    /// Loads the Vulkan loader and makes an instance for a windowed
    /// program. `validation` asks for the Khronos validation layer and is
    /// an error where the layer is not installed.
    pub fn new(validation: bool) -> Result<Self> {
        // SAFETY: loading the system's Vulkan loader; its initialisers are
        // the loader's own.
        let entry = unsafe { ash::Entry::load() }.context("no Vulkan loader on this system")?;
        // SAFETY: a loaded entry; the query takes no handles.
        let version =
            unsafe { entry.try_enumerate_instance_version() }?.unwrap_or(vk::API_VERSION_1_0);
        if version < crate::caps::MIN_API_VERSION {
            bail!(
                "the Vulkan loader offers {}.{}, the host needs 1.3",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            );
        }
        // SAFETY: as above.
        let offered = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let has = |name: &CStr| {
            offered
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let surface = has(ash::khr::surface::NAME);
        let win32_surface = has(ash::khr::win32_surface::NAME);
        let swapchain_colorspace = has(ash::ext::swapchain_colorspace::NAME);
        let debug_utils = has(ash::ext::debug_utils::NAME);
        let mut extensions = Vec::new();
        for (on, name) in [
            (surface, ash::khr::surface::NAME),
            (win32_surface, ash::khr::win32_surface::NAME),
            (swapchain_colorspace, ash::ext::swapchain_colorspace::NAME),
            (debug_utils, ash::ext::debug_utils::NAME),
        ] {
            if on {
                extensions.push(name.as_ptr());
            }
        }
        const VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";
        let mut layers = Vec::new();
        if validation {
            // SAFETY: as above.
            let installed = unsafe { entry.enumerate_instance_layer_properties() }?;
            if !installed
                .iter()
                .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == VALIDATION))
            {
                bail!("the Vulkan validation layer was asked for and is not installed");
            }
            layers.push(VALIDATION.as_ptr());
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"larp")
            .engine_name(c"larp-vk")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);
        // SAFETY: `info` and all it points to live across the call.
        let raw =
            unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance failed")?;
        let messenger = (validation && debug_utils).then(|| {
            let utils = ash::ext::debug_utils::Instance::new(&entry, &raw);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(report));
            // SAFETY: a live instance with the extension enabled.
            unsafe { utils.create_debug_utils_messenger(&info, None) }
                .ok()
                .map(|m| (utils, m))
        });
        Ok(Self {
            _entry: entry,
            raw,
            surface,
            win32_surface,
            swapchain_colorspace,
            debug_utils,
            messenger: messenger.flatten(),
        })
    }

    /// The instance's functions.
    pub fn raw(&self) -> &ash::Instance {
        &self.raw
    }

    /// Every physical device, in the loader's order.
    pub fn adapters(&self) -> Result<Vec<Adapter>> {
        // SAFETY: a live instance.
        let devices = unsafe { self.raw.enumerate_physical_devices() }?;
        devices
            .into_iter()
            .map(|physical| self.adapter(physical))
            .collect()
    }

    /// The adapter the host runs on when none is named: the first one
    /// that misses nothing, discrete cards before the others, and among
    /// equals the one with the most memory of its own.
    pub fn default_adapter(&self) -> Result<Adapter> {
        let adapters = self.adapters()?;
        let named: Vec<String> = adapters
            .iter()
            .map(|a| format!("{} (missing: {})", a.name, a.caps.missing().join(", ")))
            .collect();
        pick(&adapters)
            .cloned()
            .with_context(|| format!("no Vulkan device the host runs on: {}", named.join("; ")))
    }

    fn adapter(&self, physical: vk::PhysicalDevice) -> Result<Adapter> {
        let instance = &self.raw;
        // SAFETY: `physical` came from this instance.
        let offered = unsafe { instance.enumerate_device_extension_properties(physical) }?;
        let has = |name: &CStr| {
            offered
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };

        let mut v11p = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v12p = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13p = vk::PhysicalDeviceVulkan13Properties::default();
        let mut gplp = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut hostp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v11p)
            .push_next(&mut v12p)
            .push_next(&mut v13p)
            .push_next(&mut gplp)
            .push_next(&mut hostp);
        // SAFETY: a chain of live structures; a driver skips those it
        // does not know and leaves them zeroed.
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let core = props.properties;

        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut vids = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
        let mut dbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rayq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut vrs = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        let mut border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut gpl)
            .push_next(&mut eds2)
            .push_next(&mut eds3)
            .push_next(&mut vids)
            .push_next(&mut dbuf)
            .push_next(&mut mutable)
            .push_next(&mut mesh)
            .push_next(&mut accel)
            .push_next(&mut rayq)
            .push_next(&mut vrs)
            .push_next(&mut border)
            .push_next(&mut clip)
            .push_next(&mut robust2);
        // SAFETY: as for the properties.
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
        let f = features.features;

        // A feature counts with its extension only: a structure a driver
        // does not know stays zeroed, and one it knows for an extension it
        // does not list is not to be enabled.
        let on = |ext: &CStr, feature: vk::Bool32| has(ext) && feature == vk::TRUE;
        let t = |feature: vk::Bool32| feature == vk::TRUE;
        let has_eds3 = has(ash::ext::extended_dynamic_state3::NAME);
        let d3 = |feature: vk::Bool32| has_eds3 && feature == vk::TRUE;
        let descriptor_indexing = t(v12.descriptor_indexing)
            && t(v12.runtime_descriptor_array)
            && t(v12.descriptor_binding_partially_bound)
            && t(v12.descriptor_binding_update_unused_while_pending)
            && t(v12.descriptor_binding_sampled_image_update_after_bind)
            && t(v12.descriptor_binding_storage_image_update_after_bind)
            && t(v12.descriptor_binding_storage_buffer_update_after_bind)
            && t(v12.descriptor_binding_uniform_buffer_update_after_bind)
            && t(v12.shader_sampled_image_array_non_uniform_indexing)
            && t(v12.shader_storage_buffer_array_non_uniform_indexing);
        let caps = Caps {
            api_version: core.api_version,
            dynamic_rendering: t(v13.dynamic_rendering),
            synchronization2: t(v13.synchronization2),
            maintenance4: t(v13.maintenance4),
            timeline_semaphore: t(v12.timeline_semaphore),
            buffer_device_address: t(v12.buffer_device_address),
            descriptor_indexing,
            scalar_block_layout: t(v12.scalar_block_layout),
            sampler_anisotropy: t(f.sampler_anisotropy),
            independent_blend: t(f.independent_blend),
            multi_draw_indirect: t(f.multi_draw_indirect),
            draw_indirect_count: t(v12.draw_indirect_count),
            depth_clamp: t(f.depth_clamp),
            depth_bias_clamp: t(f.depth_bias_clamp),
            depth_bounds: t(f.depth_bounds),
            dual_src_blend: t(f.dual_src_blend),
            sample_rate_shading: t(f.sample_rate_shading),
            shader_int16: t(f.shader_int16),
            shader_int64: t(f.shader_int64),
            shader_float16: t(v12.shader_float16),
            image_cube_array: t(f.image_cube_array),
            texture_compression_bc: t(f.texture_compression_bc),
            geometry_shader: t(f.geometry_shader),
            tessellation_shader: t(f.tessellation_shader),
            fragment_stores_and_atomics: t(f.fragment_stores_and_atomics),
            graphics_pipeline_library: has(ash::khr::pipeline_library::NAME)
                && on(
                    ash::ext::graphics_pipeline_library::NAME,
                    gpl.graphics_pipeline_library,
                ),
            fast_linking: has(ash::ext::graphics_pipeline_library::NAME)
                && t(gplp.graphics_pipeline_library_fast_linking),
            independent_interpolation: has(ash::ext::graphics_pipeline_library::NAME)
                && t(gplp.graphics_pipeline_library_independent_interpolation_decoration),
            dynamic_logic_op: on(
                ash::ext::extended_dynamic_state2::NAME,
                eds2.extended_dynamic_state2_logic_op,
            ),
            dynamic_patch_control_points: on(
                ash::ext::extended_dynamic_state2::NAME,
                eds2.extended_dynamic_state2_patch_control_points,
            ),
            dynamic_state3: DynamicState3 {
                polygon_mode: d3(eds3.extended_dynamic_state3_polygon_mode),
                rasterization_samples: d3(eds3.extended_dynamic_state3_rasterization_samples),
                sample_mask: d3(eds3.extended_dynamic_state3_sample_mask),
                alpha_to_coverage_enable: d3(eds3.extended_dynamic_state3_alpha_to_coverage_enable),
                alpha_to_one_enable: d3(eds3.extended_dynamic_state3_alpha_to_one_enable),
                logic_op_enable: d3(eds3.extended_dynamic_state3_logic_op_enable),
                color_blend_enable: d3(eds3.extended_dynamic_state3_color_blend_enable),
                color_blend_equation: d3(eds3.extended_dynamic_state3_color_blend_equation),
                color_write_mask: d3(eds3.extended_dynamic_state3_color_write_mask),
                depth_clamp_enable: d3(eds3.extended_dynamic_state3_depth_clamp_enable),
                depth_clip_enable: d3(eds3.extended_dynamic_state3_depth_clip_enable),
                conservative_rasterization_mode: d3(
                    eds3.extended_dynamic_state3_conservative_rasterization_mode
                ),
                line_rasterization_mode: d3(eds3.extended_dynamic_state3_line_rasterization_mode),
            },
            vertex_input_dynamic_state: on(
                ash::ext::vertex_input_dynamic_state::NAME,
                vids.vertex_input_dynamic_state,
            ),
            descriptor_buffer: on(ash::ext::descriptor_buffer::NAME, dbuf.descriptor_buffer),
            mutable_descriptor_type: on(
                ash::ext::mutable_descriptor_type::NAME,
                mutable.mutable_descriptor_type,
            ),
            mesh_shader: on(ash::ext::mesh_shader::NAME, mesh.mesh_shader),
            task_shader: on(ash::ext::mesh_shader::NAME, mesh.task_shader),
            acceleration_structure: has(ash::khr::deferred_host_operations::NAME)
                && on(
                    ash::khr::acceleration_structure::NAME,
                    accel.acceleration_structure,
                ),
            ray_query: on(ash::khr::ray_query::NAME, rayq.ray_query),
            external_memory_host: has(ash::ext::external_memory_host::NAME),
            host_pointer_alignment: hostp.min_imported_host_pointer_alignment,
            sparse_binding: t(f.sparse_binding),
            sparse_residency_buffer: t(f.sparse_residency_buffer),
            sparse_residency_image_2d: t(f.sparse_residency_image2_d),
            sparse_residency_image_3d: t(f.sparse_residency_image3_d),
            sparse_residency_aliased: t(f.sparse_residency_aliased),
            min_subgroup_size: v13p.min_subgroup_size,
            max_subgroup_size: v13p.max_subgroup_size,
            fragment_shading_rate: on(
                ash::khr::fragment_shading_rate::NAME,
                vrs.pipeline_fragment_shading_rate,
            ),
            custom_border_color: on(
                ash::ext::custom_border_color::NAME,
                border.custom_border_colors,
            ),
            depth_clip_enable: on(ash::ext::depth_clip_enable::NAME, clip.depth_clip_enable),
            conservative_rasterization: has(ash::ext::conservative_rasterization::NAME),
            swapchain: has(ash::khr::swapchain::NAME),
            separate_depth_stencil_layouts: t(v12.separate_depth_stencil_layouts),
            null_descriptor: on(ash::ext::robustness2::NAME, robust2.null_descriptor),
            sampler_mirror_clamp_to_edge: t(v12.sampler_mirror_clamp_to_edge),
            sampler_filter_minmax: t(v12.sampler_filter_minmax),
        };

        // SAFETY: `physical` came from this instance.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let dedicated_memory = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let text = |s: Result<&CStr, _>| -> String {
            s.map(|s: &CStr| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        Ok(Adapter {
            physical,
            name: text(core.device_name_as_c_str()),
            kind: match core.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => Kind::Discrete,
                vk::PhysicalDeviceType::INTEGRATED_GPU => Kind::Integrated,
                vk::PhysicalDeviceType::VIRTUAL_GPU => Kind::Virtual,
                vk::PhysicalDeviceType::CPU => Kind::Cpu,
                _ => Kind::Other,
            },
            identity: Identity {
                vendor_id: core.vendor_id,
                device_id: core.device_id,
                driver_version: core.driver_version,
                driver_id: v12p.driver_id.as_raw(),
                pipeline_cache_uuid: core.pipeline_cache_uuid,
                device_uuid: v11p.device_uuid,
                transient: !matches!(
                    core.device_type,
                    vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
                ),
            },
            driver_name: text(v12p.driver_name_as_c_str()),
            driver_info: text(v12p.driver_info_as_c_str()),
            caps,
            dedicated_memory,
            luid: (v11p.device_luid_valid == vk::TRUE).then_some(v11p.device_luid),
            timestamp_period: core.limits.timestamp_period,
        })
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if let Some((utils, m)) = self.messenger.take() {
            // SAFETY: made from this instance, which is still alive.
            unsafe { utils.destroy_debug_utils_messenger(m, None) };
        }
        // SAFETY: devices made from the instance hold it ([`crate::Device`]),
        // so none is left when this runs; the messenger goes first.
        unsafe {
            if let Some((utils, messenger)) = self.messenger.take() {
                utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.raw.destroy_instance(None)
        };
    }
}

/// The adapter to run on of `adapters` ([`Instance::default_adapter`]).
pub fn pick(adapters: &[Adapter]) -> Option<&Adapter> {
    let rank = |kind: Kind| match kind {
        Kind::Discrete => 0,
        Kind::Integrated => 1,
        Kind::Virtual => 2,
        Kind::Other => 3,
        Kind::Cpu => 4,
    };
    adapters
        .iter()
        .filter(|a| a.caps.missing().is_empty())
        .min_by_key(|a| (rank(a.kind), std::cmp::Reverse(a.dedicated_memory)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(name: &str, kind: Kind, memory: u64, usable: bool) -> Adapter {
        let full = Caps {
            api_version: crate::caps::MIN_API_VERSION,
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
        };
        Adapter {
            physical: vk::PhysicalDevice::null(),
            name: name.to_owned(),
            kind,
            identity: Identity {
                vendor_id: 0x1002,
                device_id: 0x7550,
                driver_version: 0x0080_01a0,
                driver_id: 1,
                pipeline_cache_uuid: [0xab; 16],
                device_uuid: [0x01; 16],
                transient: false,
            },
            driver_name: String::new(),
            driver_info: String::new(),
            caps: if usable { full } else { Caps::default() },
            dedicated_memory: memory,
            luid: None,
            timestamp_period: 1.0,
        }
    }

    #[test]
    fn a_discrete_card_is_picked_before_an_integrated_one_with_more_memory() {
        let list = [
            adapter("integrated", Kind::Integrated, 32 << 30, true),
            adapter("discrete", Kind::Discrete, 8 << 30, true),
        ];
        assert_eq!(pick(&list).unwrap().name, "discrete");
    }

    #[test]
    fn among_equals_the_one_with_more_memory_is_picked_and_unusable_ones_never() {
        let list = [
            adapter("small", Kind::Discrete, 8 << 30, true),
            adapter("large", Kind::Discrete, 16 << 30, true),
            adapter("largest but unusable", Kind::Discrete, 24 << 30, false),
        ];
        assert_eq!(pick(&list).unwrap().name, "large");
        assert!(pick(&list[2..]).is_none());
    }

    #[test]
    fn the_scope_is_one_per_card_driver_and_capture_mode() {
        let a = adapter("a", Kind::Discrete, 0, true).identity;
        let scope = a.scope(false).unwrap();
        assert!(scope.starts_with("vulkan-v1-") && scope.ends_with("-00000000008001a0-plain"));
        assert_eq!(a.scope(false).unwrap(), scope);
        let others = [
            Identity {
                driver_version: a.driver_version + 1,
                ..a.clone()
            },
            Identity {
                pipeline_cache_uuid: [0xcd; 16],
                ..a.clone()
            },
            Identity {
                device_uuid: [0x02; 16],
                ..a.clone()
            },
            Identity {
                device_id: 0x7551,
                ..a.clone()
            },
            Identity {
                vendor_id: 0x10de,
                ..a.clone()
            },
        ];
        for other in &others {
            assert_ne!(other.scope(false).unwrap(), scope, "{other:?}");
        }
        assert_ne!(a.scope(true).unwrap(), scope);
    }

    #[test]
    fn an_incomplete_identity_has_no_scope_on_disk() {
        let a = adapter("a", Kind::Discrete, 0, true).identity;
        let incomplete = [
            Identity {
                vendor_id: 0,
                ..a.clone()
            },
            Identity {
                device_id: 0,
                ..a.clone()
            },
            Identity {
                driver_version: 0,
                ..a.clone()
            },
            Identity {
                pipeline_cache_uuid: [0; 16],
                ..a.clone()
            },
            Identity {
                device_uuid: [0; 16],
                ..a.clone()
            },
            Identity {
                transient: true,
                ..a.clone()
            },
        ];
        for identity in &incomplete {
            assert_eq!(identity.scope(false), None, "{identity:?}");
            assert_eq!(identity.scope(true), None, "{identity:?}");
        }
    }
}
