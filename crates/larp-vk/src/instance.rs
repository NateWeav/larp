//! The Vulkan instance and the adapters it lists.
//!
//! The loader (`vulkan-1.dll`) is found at run time: a machine without one
//! gets an error from [`Instance::new`] and nothing else of the process is
//! touched. Each adapter is read once into [`Caps`] and an [`Identity`];
//! what is compiled for one identity is never given to another
//! ([`Identity::scope`]).

use std::ffi::{CStr, CString};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::caps::{Caps, DynamicState3, Source};
use crate::vendor::Requirements;

/// The instance, alive as long as anything made from it.
pub struct Instance {
    // Kept for the loader's library, which the instance's functions are in.
    entry: ash::Entry,
    raw: ash::Instance,
    /// The instance extensions enabled.
    pub surface: bool,
    pub win32_surface: bool,
    pub swapchain_colorspace: bool,
    pub debug_utils: bool,
    /// The vendor instance extensions enabled
    /// ([`crate::vendor::Requirements::instance_extensions`]).
    pub granted_extensions: Vec<CString>,
    /// Where the validation layer's reports go, and the reports of
    /// addresses bound ([`crate::device::bindings`]), where either is on.
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

/// Errors the validation layer reported in this process, and the first of
/// their texts: what a test run with validation reads to fail on them.
static VALIDATION_ERRORS: AtomicU64 = AtomicU64::new(0);
static VALIDATION_TEXTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static WARNING_TEXTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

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

/// The texts of the validation layer's warnings in this process so far
/// (the first 256).
pub fn validation_warnings() -> Vec<String> {
    WARNING_TEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// The validation layer's report: errors and warnings to `tracing`,
/// errors counted.
unsafe extern "system" fn report(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if kind.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        // SAFETY: the driver's report of a binding, alive for the call.
        unsafe { crate::device::bindings::heard(data) };
        return vk::FALSE;
    }
    if !severity.intersects(
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
    ) {
        return vk::FALSE;
    }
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
        let mut texts = WARNING_TEXTS.lock().unwrap_or_else(|e| e.into_inner());
        if texts.len() < 256 {
            texts.push(text.clone());
        }
        drop(texts);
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
        Self::with_requirements(validation, &Requirements::default())
    }

    /// [`Instance::new`], with the instance extensions vendor SDKs ask
    /// for, each where the loader offers it ([`Instance::granted_extensions`]).
    pub fn with_requirements(validation: bool, requirements: &Requirements) -> Result<Self> {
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
        let mut names: Vec<&CStr> = Vec::new();
        for (on, name) in [
            (surface, ash::khr::surface::NAME),
            (win32_surface, ash::khr::win32_surface::NAME),
            (swapchain_colorspace, ash::ext::swapchain_colorspace::NAME),
            (debug_utils, ash::ext::debug_utils::NAME),
        ] {
            if on {
                names.push(name);
            }
        }
        let mut granted_extensions = Vec::new();
        for &name in &requirements.instance_extensions {
            if !has(name) {
                tracing::debug!(extension = ?name, "vulkan: a vendor instance extension is not offered");
            } else if !names.contains(&name) {
                names.push(name);
                granted_extensions.push(name.to_owned());
            } else {
                granted_extensions.push(name.to_owned());
            }
        }
        let extensions: Vec<*const std::ffi::c_char> = names.iter().map(|n| n.as_ptr()).collect();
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
        // One messenger: the validation layer's errors and warnings where
        // it is on, and always the addresses bound, which a device made
        // with `VK_EXT_device_address_binding_report` reports at the
        // information level (and nothing else does at that level of that
        // type).
        let messenger = debug_utils.then(|| {
            let utils = ash::ext::debug_utils::Instance::new(&entry, &raw);
            let mut severity = vk::DebugUtilsMessageSeverityFlagsEXT::INFO;
            let mut kinds = vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING;
            if validation {
                severity |= vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING;
                kinds |= vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE;
            }
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(severity)
                .message_type(kinds)
                .pfn_user_callback(Some(report));
            // SAFETY: a live instance with the extension enabled.
            unsafe { utils.create_debug_utils_messenger(&info, None) }
                .ok()
                .map(|m| (utils, m))
        });
        Ok(Self {
            entry,
            raw,
            surface,
            win32_surface,
            swapchain_colorspace,
            debug_utils,
            granted_extensions,
            messenger: messenger.flatten(),
        })
    }

    /// The loader's entry points.
    pub fn entry(&self) -> &ash::Entry {
        &self.entry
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

        // Extension structures go into the queries only where the
        // extension is offered: a driver may answer a structure it knows
        // for an extension it does not list, which is not to be enabled.
        let mut v11p = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v12p = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13p = vk::PhysicalDeviceVulkan13Properties::default();
        let mut gplp = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut hostp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut eds3p = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
        let mut consp = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        let mut divp_khr = vk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR::default();
        let mut divp_ext = vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT::default();
        let mut dbufp = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut meshp = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let divisor = if has(ash::khr::vertex_attribute_divisor::NAME) {
            Source::Khr
        } else if has(ash::ext::vertex_attribute_divisor::NAME) {
            Source::Ext
        } else {
            Source::None
        };
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v11p)
            .push_next(&mut v12p)
            .push_next(&mut v13p);
        if has(ash::ext::graphics_pipeline_library::NAME) {
            props = props.push_next(&mut gplp);
        }
        if has(ash::ext::external_memory_host::NAME) {
            props = props.push_next(&mut hostp);
        }
        if has(ash::ext::extended_dynamic_state3::NAME) {
            props = props.push_next(&mut eds3p);
        }
        if has(ash::ext::conservative_rasterization::NAME) {
            props = props.push_next(&mut consp);
        }
        match divisor {
            Source::Khr => props = props.push_next(&mut divp_khr),
            Source::Ext => props = props.push_next(&mut divp_ext),
            Source::None => {}
        }
        if has(ash::ext::descriptor_buffer::NAME) {
            props = props.push_next(&mut dbufp);
        }
        if has(ash::ext::mesh_shader::NAME) {
            props = props.push_next(&mut meshp);
        }
        // SAFETY: a chain of live structures, each of an extension the
        // device offers.
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let core = props.properties;
        let limits = core.limits;

        let line = if has(ash::khr::line_rasterization::NAME) {
            Source::Khr
        } else if has(ash::ext::line_rasterization::NAME) {
            Source::Ext
        } else {
            Source::None
        };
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
        // `KHR` and `EXT` share these two structures.
        let mut lines = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default();
        let mut div = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        let mut bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut min_lod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        let mut sliced = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut m6 = vk::PhysicalDeviceMaintenance6FeaturesKHR::default();
        let mut smi = vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default();
        let mut unused = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut image64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut binding = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
        // The KHR structure is the NV one's, `sType` and all ([`crate::caps::COMPUTE_DERIVATIVES`]).
        let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        macro_rules! chain {
            ($($on:expr => $s:expr),* $(,)?) => {
                $(if $on { features = features.push_next($s); })*
            };
        }
        chain!(
            has(ash::ext::graphics_pipeline_library::NAME) => &mut gpl,
            has(ash::ext::extended_dynamic_state2::NAME) => &mut eds2,
            has(ash::ext::extended_dynamic_state3::NAME) => &mut eds3,
            has(ash::ext::vertex_input_dynamic_state::NAME) => &mut vids,
            has(ash::ext::descriptor_buffer::NAME) => &mut dbuf,
            has(ash::ext::mutable_descriptor_type::NAME) => &mut mutable,
            has(ash::ext::mesh_shader::NAME) => &mut mesh,
            has(ash::khr::acceleration_structure::NAME) => &mut accel,
            has(ash::khr::ray_query::NAME) => &mut rayq,
            has(ash::khr::fragment_shading_rate::NAME) => &mut vrs,
            has(ash::ext::custom_border_color::NAME) => &mut border,
            has(ash::ext::depth_clip_enable::NAME) => &mut clip,
            line.is_some() => &mut lines,
            divisor.is_some() => &mut div,
            has(ash::ext::depth_bias_control::NAME) => &mut bias,
            has(ash::ext::robustness2::NAME) => &mut robust,
            has(ash::ext::image_view_min_lod::NAME) => &mut min_lod,
            has(ash::ext::image_sliced_view_of_3d::NAME) => &mut sliced,
            has(ash::khr::maintenance5::NAME) => &mut m5,
            has(ash::khr::maintenance6::NAME) => &mut m6,
            has(ash::ext::shader_module_identifier::NAME) => &mut smi,
            has(ash::ext::dynamic_rendering_unused_attachments::NAME) => &mut unused,
            has(ash::khr::fragment_shader_barycentric::NAME) => &mut bary,
            has(ash::ext::fragment_shader_interlock::NAME) => &mut interlock,
            has(ash::ext::shader_image_atomic_int64::NAME) => &mut image64,
            has(ash::ext::device_fault::NAME) => &mut fault,
            has(ash::ext::device_address_binding_report::NAME) => &mut binding,
            has(crate::caps::COMPUTE_DERIVATIVES) => &mut derivatives,
        );
        // SAFETY: as for the properties.
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
        let f = features.features;

        // A feature counts with its extension only (and its structure was
        // queried only then: a structure not asked for stays zeroed).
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
        let calibrated = self.calibration_source(physical, &has);
        let conservative = has(ash::ext::conservative_rasterization::NAME);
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
            draw_indirect_first_instance: t(f.draw_indirect_first_instance),
            image_view_min_lod: on(ash::ext::image_view_min_lod::NAME, min_lod.min_lod),
            image_sliced_view_of_3d: on(
                ash::ext::image_sliced_view_of_3d::NAME,
                sliced.image_sliced_view_of3_d,
            ),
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
            shader_demote_to_helper: t(v13.shader_demote_to_helper_invocation),
            host_query_reset: t(v12.host_query_reset),

            max_push_constants_size: limits.max_push_constants_size,
            max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
            max_color_attachments: limits.max_color_attachments,
            max_vertex_input_bindings: limits.max_vertex_input_bindings,
            max_vertex_input_attributes: limits.max_vertex_input_attributes,
            max_viewports: limits.max_viewports,
            max_sampler_allocation_count: limits.max_sampler_allocation_count,
            min_texel_buffer_offset_alignment: limits.min_texel_buffer_offset_alignment,
            min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,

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
            dynamic_topology_unrestricted: has_eds3
                && t(eds3p.dynamic_primitive_topology_unrestricted),
            vertex_input_dynamic_state: on(
                ash::ext::vertex_input_dynamic_state::NAME,
                vids.vertex_input_dynamic_state,
            ),

            fill_mode_non_solid: t(f.fill_mode_non_solid),
            logic_op: t(f.logic_op),
            multi_viewport: t(f.multi_viewport),
            wide_lines: t(f.wide_lines),
            line_rasterization: line,
            rectangular_lines: line.is_some() && t(lines.rectangular_lines),
            bresenham_lines: line.is_some() && t(lines.bresenham_lines),
            smooth_lines: line.is_some() && t(lines.smooth_lines),
            vertex_attribute_divisor: if divisor.is_some()
                && t(div.vertex_attribute_instance_rate_divisor)
            {
                divisor
            } else {
                Source::None
            },
            vertex_attribute_zero_divisor: divisor.is_some()
                && t(div.vertex_attribute_instance_rate_divisor)
                && t(div.vertex_attribute_instance_rate_zero_divisor),
            max_vertex_attrib_divisor: match divisor {
                Source::Khr => divp_khr.max_vertex_attrib_divisor,
                Source::Ext => divp_ext.max_vertex_attrib_divisor,
                Source::None => 0,
            },
            depth_bias_control: on(ash::ext::depth_bias_control::NAME, bias.depth_bias_control),
            depth_bias_exact: on(ash::ext::depth_bias_control::NAME, bias.depth_bias_control)
                && t(bias.depth_bias_exact),
            depth_clip_enable: on(ash::ext::depth_clip_enable::NAME, clip.depth_clip_enable),
            conservative_rasterization: conservative,
            conservative_tier: crate::caps::conservative_tier(
                conservative,
                consp.primitive_overestimation_size,
                t(consp.degenerate_triangles_rasterized),
                t(consp.fully_covered_fragment_shader_input_variable),
            ),
            multiview: t(v11.multiview),
            vulkan_memory_model: t(v12.vulkan_memory_model),
            vulkan_memory_model_device_scope: t(v12.vulkan_memory_model_device_scope),
            variable_pointers_storage_buffer: t(v11.variable_pointers_storage_buffer),
            variable_pointers: t(v11.variable_pointers),
            storage_buffer_16bit_access: t(v11.storage_buffer16_bit_access),
            maintenance5: on(ash::khr::maintenance5::NAME, m5.maintenance5),
            shader_module_identifier: on(
                ash::ext::shader_module_identifier::NAME,
                smi.shader_module_identifier,
            ),
            alpha8: on(ash::khr::maintenance5::NAME, m5.maintenance5) && {
                let want = vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::STORAGE_IMAGE
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                    | vk::FormatFeatureFlags::TRANSFER_SRC
                    | vk::FormatFeatureFlags::TRANSFER_DST;
                // SAFETY: `physical` came from this instance; a format the
                // device's maintenance5 names.
                let p = unsafe {
                    instance
                        .get_physical_device_format_properties(physical, vk::Format::A8_UNORM_KHR)
                };
                p.optimal_tiling_features.contains(want)
            },
            maintenance6: on(ash::khr::maintenance6::NAME, m6.maintenance6),
            dynamic_rendering_unused_attachments: on(
                ash::ext::dynamic_rendering_unused_attachments::NAME,
                unused.dynamic_rendering_unused_attachments,
            ),

            sampler_mirror_clamp_to_edge: t(v12.sampler_mirror_clamp_to_edge),
            separate_depth_stencil_layouts: t(v12.separate_depth_stencil_layouts),
            sampler_filter_minmax: t(v12.sampler_filter_minmax),
            custom_border_color: on(
                ash::ext::custom_border_color::NAME,
                border.custom_border_colors,
            ),
            custom_border_color_without_format: on(
                ash::ext::custom_border_color::NAME,
                border.custom_border_colors,
            ) && t(border.custom_border_color_without_format),
            null_descriptor: on(ash::ext::robustness2::NAME, robust.null_descriptor),
            robust_buffer_access2: on(ash::ext::robustness2::NAME, robust.robust_buffer_access2)
                && t(f.robust_buffer_access),
            robust_image_access2: on(ash::ext::robustness2::NAME, robust.robust_image_access2),
            texel_buffer_update_after_bind: t(
                v12.descriptor_binding_uniform_texel_buffer_update_after_bind
            ) && t(
                v12.descriptor_binding_storage_texel_buffer_update_after_bind
            ),
            acceleration_structure_update_after_bind: has(ash::khr::acceleration_structure::NAME)
                && t(accel.descriptor_binding_acceleration_structure_update_after_bind),
            variable_descriptor_count: t(v12.descriptor_binding_variable_descriptor_count),
            non_uniform_indexing_all: t(v12.shader_uniform_texel_buffer_array_non_uniform_indexing)
                && t(v12.shader_storage_texel_buffer_array_non_uniform_indexing)
                && t(v12.shader_storage_image_array_non_uniform_indexing)
                && t(v12.shader_uniform_buffer_array_non_uniform_indexing),
            array_dynamic_indexing: t(f.shader_uniform_buffer_array_dynamic_indexing)
                && t(f.shader_sampled_image_array_dynamic_indexing)
                && t(f.shader_storage_buffer_array_dynamic_indexing)
                && t(f.shader_storage_image_array_dynamic_indexing),
            texel_array_dynamic_indexing: t(v12.shader_uniform_texel_buffer_array_dynamic_indexing)
                && t(v12.shader_storage_texel_buffer_array_dynamic_indexing),
            descriptor_buffer: on(ash::ext::descriptor_buffer::NAME, dbuf.descriptor_buffer),
            mutable_descriptor_type: on(
                ash::ext::mutable_descriptor_type::NAME,
                mutable.mutable_descriptor_type,
            ),
            max_descriptor_buffer_bindings: dbufp.max_descriptor_buffer_bindings,
            max_resource_descriptor_buffer_bindings: dbufp.max_resource_descriptor_buffer_bindings,
            max_sampler_descriptor_buffer_bindings: dbufp.max_sampler_descriptor_buffer_bindings,

            shader_draw_parameters: t(v11.shader_draw_parameters),
            subgroup_operations: v11p.subgroup_supported_operations.as_raw(),
            subgroup_stages: v11p.subgroup_supported_stages.as_raw(),
            subgroup_quad_all_stages: t(v11p.subgroup_quad_operations_in_all_stages),
            shader_int8: t(v12.shader_int8),
            shader_float64: t(f.shader_float64),
            storage_image_extended_formats: t(f.shader_storage_image_extended_formats),
            storage_image_read_without_format: t(f.shader_storage_image_read_without_format),
            storage_image_write_without_format: t(f.shader_storage_image_write_without_format),
            storage_image_multisample: t(f.shader_storage_image_multisample),
            image_gather_extended: t(f.shader_image_gather_extended),
            resource_min_lod: t(f.shader_resource_min_lod),
            vertex_stores_and_atomics: t(f.vertex_pipeline_stores_and_atomics),
            clip_distance: t(f.shader_clip_distance),
            cull_distance: t(f.shader_cull_distance),
            buffer_int64_atomics: t(v12.shader_buffer_int64_atomics),
            shared_int64_atomics: t(v12.shader_shared_int64_atomics),
            image_int64_atomics: on(
                ash::ext::shader_image_atomic_int64::NAME,
                image64.shader_image_int64_atomics,
            ),
            fragment_shader_barycentric: on(
                ash::khr::fragment_shader_barycentric::NAME,
                bary.fragment_shader_barycentric,
            ),
            fragment_shader_interlock: on(
                ash::ext::fragment_shader_interlock::NAME,
                interlock.fragment_shader_pixel_interlock,
            ),
            shader_stencil_export: has(ash::ext::shader_stencil_export::NAME),
            compute_derivatives: on(
                crate::caps::COMPUTE_DERIVATIVES,
                derivatives.compute_derivative_group_linear,
            ),
            shader_output_layer: t(v12.shader_output_layer),
            shader_output_viewport_index: t(v12.shader_output_viewport_index),
            occlusion_query_precise: t(f.occlusion_query_precise),
            pipeline_statistics_query: t(f.pipeline_statistics_query),

            mesh_shader: on(ash::ext::mesh_shader::NAME, mesh.mesh_shader),
            task_shader: on(ash::ext::mesh_shader::NAME, mesh.task_shader),
            mesh_primitive_shading_rate: on(
                ash::ext::mesh_shader::NAME,
                mesh.primitive_fragment_shading_rate_mesh_shader,
            ),
            mesh_multiview: on(ash::ext::mesh_shader::NAME, mesh.multiview_mesh_shader),
            max_mesh_output_vertices: meshp.max_mesh_output_vertices,
            max_mesh_output_primitives: meshp.max_mesh_output_primitives,
            max_mesh_work_group_invocations: meshp.max_mesh_work_group_invocations,
            max_task_work_group_invocations: meshp.max_task_work_group_invocations,
            max_task_payload_size: meshp.max_task_payload_size,
            max_mesh_shared_memory_size: meshp.max_mesh_shared_memory_size,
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
            residency_non_resident_strict: t(core.sparse_properties.residency_non_resident_strict),
            min_subgroup_size: v13p.min_subgroup_size,
            max_subgroup_size: v13p.max_subgroup_size,

            calibrated_timestamps: calibrated,
            device_fault: on(ash::ext::device_fault::NAME, fault.device_fault),
            device_fault_vendor_binary: on(ash::ext::device_fault::NAME, fault.device_fault)
                && t(fault.device_fault_vendor_binary),
            // It reports through the debug messenger, which needs
            // `VK_EXT_debug_utils` on the instance.
            address_binding_report: self.debug_utils
                && on(
                    ash::ext::device_address_binding_report::NAME,
                    binding.report_address_binding,
                ),
            buffer_marker: has(ash::amd::buffer_marker::NAME),

            fragment_shading_rate: on(
                ash::khr::fragment_shading_rate::NAME,
                vrs.pipeline_fragment_shading_rate,
            ),
            swapchain: has(ash::khr::swapchain::NAME),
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

    /// The extension `ID3D12CommandQueue::GetClockCalibration` is made
    /// of, where the device offers one whose time domains include both
    /// the device's own and the CPU's performance counter (Windows'
    /// `QueryPerformanceCounter`, D3D12's CPU clock).
    fn calibration_source(
        &self,
        physical: vk::PhysicalDevice,
        has: &dyn Fn(&CStr) -> bool,
    ) -> Source {
        let domains = if has(ash::khr::calibrated_timestamps::NAME) {
            let f = ash::khr::calibrated_timestamps::Instance::new(&self.entry, &self.raw);
            // SAFETY: `physical` came from this instance, which offers the
            // command with the device extension (an instance-level one).
            (Source::Khr, unsafe {
                f.get_physical_device_calibrateable_time_domains(physical)
            })
        } else if has(ash::ext::calibrated_timestamps::NAME) {
            let f = ash::ext::calibrated_timestamps::Instance::new(&self.entry, &self.raw);
            // SAFETY: as above.
            (Source::Ext, unsafe {
                f.get_physical_device_calibrateable_time_domains(physical)
            })
        } else {
            return Source::None;
        };
        match domains {
            (source, Ok(d))
                if d.contains(&vk::TimeDomainKHR::DEVICE)
                    && d.contains(&vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER) =>
            {
                source
            }
            _ => Source::None,
        }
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
            shader_demote_to_helper: true,
            host_query_reset: true,
            max_push_constants_size: crate::caps::PUSH_BYTES,
            max_bound_descriptor_sets: crate::caps::SET_COUNT,
            max_color_attachments: crate::caps::COLOR_TARGETS,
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
