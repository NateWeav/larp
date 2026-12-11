//! The logical device.
//!
//! Made with everything of [`Caps`] the host uses and the adapter offers,
//! and nothing else: what a driver lacks is left out here and answered for
//! where it would have been used (a pipeline state that cannot be dynamic
//! goes into the pipeline's key, [`crate::caps::LinkMode`] says how
//! pipelines are made). What vendor SDKs ask for comes on top
//! ([`crate::vendor`]), each item where offered.
//!
//! Beside the device: the names debuggers and validation messages show
//! for Vulkan objects ([`Device::set_name`]), the clocks of the CPU and
//! the card read together ([`Device::calibrate`]), and what the driver
//! says of a device loss ([`Device::fault_report`]).

use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::caps::{Caps, Source};
use crate::instance::{Adapter, Instance};
use crate::vendor::{FeatureRequest, Granted, GrantedFeatures, Requirements};

/// One queue of the device. Vulkan wants its use from one thread at a
/// time, so it is behind a lock.
pub struct Queue {
    /// The queue's family and what that family runs.
    pub family: u32,
    pub flags: vk::QueueFlags,
    /// The bits of a time stamp the family writes, 0 for none.
    pub timestamp_bits: u32,
    raw: Mutex<vk::Queue>,
}

impl Queue {
    /// Runs `f` with the queue, one caller at a time.
    pub fn with<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        let queue = self.raw.lock().unwrap_or_else(|e| e.into_inner());
        f(*queue)
    }
}

/// `vkGetCalibratedTimestamps` from the extension the device was made
/// with.
enum Calibration {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}

/// A device and its queues. Objects made from it hold it (an `Arc`), so
/// it outlives them all.
pub struct Device {
    raw: ash::Device,
    /// What the device was made on.
    pub adapter: Adapter,
    /// The family of [`Device::with_queue`]'s queue: graphics, compute and
    /// transfer.
    pub queue_family: u32,
    /// The queues ([`queue_plan`]): the first is the one of
    /// [`Device::with_queue`].
    queues: Vec<Queue>,
    /// The queues vendor SDKs asked for, one per request.
    vendor_queues: Vec<Option<Queue>>,
    /// Dedicated queue for `vkQueueBindSparse`, taken from a spare queue of a
    /// `SPARSE_BINDING` family so sparse binds do not drain the rendering queue.
    sparse_queue: Option<Queue>,
    /// What of the vendor [`Requirements`] the device was made with.
    granted: Granted,
    /// `VK_EXT_debug_utils`'s device functions: names and labels.
    debug_utils: Option<ash::ext::debug_utils::Device>,
    calibration: Option<Calibration>,
    fault: Option<ash::ext::device_fault::Device>,
    buffer_marker: Option<ash::amd::buffer_marker::Device>,
    // Dropped after the device: the device's functions are the instance's.
    instance: Arc<Instance>,
}

impl Device {
    /// Makes a device on `adapter`, an error where the adapter misses
    /// something the host cannot run without ([`Caps::missing`]).
    pub fn new(instance: Arc<Instance>, adapter: Adapter) -> Result<Arc<Self>> {
        Self::with_requirements(instance, adapter, &Requirements::default())
    }

    /// [`Device::new`], with what vendor SDKs ask for, each item where the
    /// adapter offers it ([`Device::granted`]).
    pub fn with_requirements(
        instance: Arc<Instance>,
        adapter: Adapter,
        requirements: &Requirements,
    ) -> Result<Arc<Self>> {
        let mut adapter = adapter;
        if robust_off() {
            adapter.caps.robust_buffer_access2 = false;
            adapter.caps.robust_image_access2 = false;
        }
        let c = adapter.caps;
        let missing = c.missing();
        if !missing.is_empty() {
            bail!(
                "{} cannot run the host: no {}",
                adapter.name,
                missing.join(", ")
            );
        }
        let ash_instance = instance.raw();
        // SAFETY: the adapter's physical device came from this instance.
        let families =
            unsafe { ash_instance.get_physical_device_queue_family_properties(adapter.physical) };
        let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let queue_family = families
            .iter()
            .position(|f| f.queue_count > 0 && f.queue_flags.contains(wanted))
            .with_context(|| format!("{} has no graphics and compute queue", adapter.name))?
            as u32;
        let family_list: Vec<(vk::QueueFlags, u32)> = families
            .iter()
            .map(|f| (f.queue_flags, f.queue_count))
            .collect();
        let plan = queue_plan(&family_list, queue_family);
        let asked: Vec<vk::QueueFlags> = requirements.queues.iter().map(|q| q.flags).collect();
        let placed = crate::vendor::place_queues(&family_list, &plan, &asked);

        // The extensions: the host's, then the vendors' the device offers.
        // SAFETY: as above.
        let offered =
            unsafe { ash_instance.enumerate_device_extension_properties(adapter.physical) }?;
        let offers = |name: &CStr| {
            offered
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let mut names = extensions(&c);
        let mut granted = Granted {
            instance_extensions: instance.granted_extensions.clone(),
            ..Granted::default()
        };
        for &name in &requirements.device_extensions {
            if !offers(name) {
                tracing::debug!(extension = ?name, adapter = %adapter.name, "vulkan: a vendor device extension is not offered");
                continue;
            }
            if !names.contains(&name) {
                names.push(name);
            }
            granted.device_extensions.push(name.to_owned());
        }
        let extension_ptrs: Vec<*const std::ffi::c_char> =
            names.iter().map(|n| n.as_ptr()).collect();

        // The vendors' feature structures: what the driver offers of each.
        let mut vendor = vendor_features(&instance, &adapter, &requirements.features, &names);

        let core = vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(c.robust_buffer_access2)
            .sampler_anisotropy(true)
            .independent_blend(true)
            .multi_draw_indirect(true)
            .draw_indirect_first_instance(c.draw_indirect_first_instance)
            .depth_clamp(true)
            .depth_bias_clamp(true)
            .depth_bounds(c.depth_bounds)
            .dual_src_blend(true)
            .sample_rate_shading(true)
            .shader_int16(true)
            .shader_int64(true)
            .image_cube_array(true)
            .texture_compression_bc(true)
            .geometry_shader(c.geometry_shader)
            .tessellation_shader(c.tessellation_shader)
            .fragment_stores_and_atomics(true)
            .sparse_binding(c.sparse_binding)
            .sparse_residency_buffer(c.sparse_residency_buffer)
            .sparse_residency_image2_d(c.sparse_residency_image_2d)
            .sparse_residency_image3_d(c.sparse_residency_image_3d)
            .sparse_residency_aliased(c.sparse_residency_aliased)
            .fill_mode_non_solid(c.fill_mode_non_solid)
            .logic_op(c.logic_op)
            .multi_viewport(c.multi_viewport)
            .wide_lines(c.wide_lines)
            .shader_float64(c.shader_float64)
            .shader_storage_image_extended_formats(c.storage_image_extended_formats)
            .shader_storage_image_read_without_format(c.storage_image_read_without_format)
            .shader_storage_image_write_without_format(c.storage_image_write_without_format)
            .shader_storage_image_multisample(c.storage_image_multisample)
            .shader_image_gather_extended(c.image_gather_extended)
            .shader_resource_min_lod(c.resource_min_lod)
            .vertex_pipeline_stores_and_atomics(c.vertex_stores_and_atomics)
            .shader_uniform_buffer_array_dynamic_indexing(c.array_dynamic_indexing)
            .shader_sampled_image_array_dynamic_indexing(c.array_dynamic_indexing)
            .shader_storage_buffer_array_dynamic_indexing(c.array_dynamic_indexing)
            .shader_storage_image_array_dynamic_indexing(c.array_dynamic_indexing)
            .shader_clip_distance(c.clip_distance)
            .shader_cull_distance(c.cull_distance)
            .occlusion_query_precise(c.occlusion_query_precise)
            .pipeline_statistics_query(c.pipeline_statistics_query);
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(c.shader_draw_parameters)
            .multiview(c.multiview)
            .variable_pointers_storage_buffer(c.variable_pointers_storage_buffer)
            .variable_pointers(c.variable_pointers && c.variable_pointers_storage_buffer)
            .storage_buffer16_bit_access(c.storage_buffer_16bit_access);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_update_unused_while_pending(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .descriptor_binding_storage_buffer_update_after_bind(true)
            .descriptor_binding_uniform_buffer_update_after_bind(true)
            .descriptor_binding_uniform_texel_buffer_update_after_bind(
                c.texel_buffer_update_after_bind,
            )
            .descriptor_binding_storage_texel_buffer_update_after_bind(
                c.texel_buffer_update_after_bind,
            )
            .descriptor_binding_variable_descriptor_count(c.variable_descriptor_count)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_buffer_array_non_uniform_indexing(true)
            .shader_uniform_texel_buffer_array_non_uniform_indexing(c.non_uniform_indexing_all)
            .shader_storage_texel_buffer_array_non_uniform_indexing(c.non_uniform_indexing_all)
            .shader_storage_image_array_non_uniform_indexing(c.non_uniform_indexing_all)
            .shader_uniform_buffer_array_non_uniform_indexing(c.non_uniform_indexing_all)
            .shader_uniform_texel_buffer_array_dynamic_indexing(c.texel_array_dynamic_indexing)
            .shader_storage_texel_buffer_array_dynamic_indexing(c.texel_array_dynamic_indexing)
            .timeline_semaphore(true)
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .draw_indirect_count(true)
            .host_query_reset(true)
            .shader_float16(c.shader_float16)
            .shader_int8(c.shader_int8)
            .sampler_mirror_clamp_to_edge(c.sampler_mirror_clamp_to_edge)
            .sampler_filter_minmax(c.sampler_filter_minmax)
            .separate_depth_stencil_layouts(c.separate_depth_stencil_layouts)
            .shader_buffer_int64_atomics(c.buffer_int64_atomics)
            .shader_shared_int64_atomics(c.shared_int64_atomics)
            .shader_output_layer(c.shader_output_layer)
            .shader_output_viewport_index(c.shader_output_viewport_index)
            .vulkan_memory_model(c.vulkan_memory_model)
            .vulkan_memory_model_device_scope(c.vulkan_memory_model_device_scope);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(true)
            .shader_demote_to_helper_invocation(true)
            // Required of every 1.3 device: the console's shaders are
            // written for 64 lanes and a pipeline asks for them
            // (`pipeline`, `requiredSubgroupSize`).
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            // Required of every 1.3 device; a creation by identifier fails
            // rather than compiles (`pipeline::Engine`).
            .pipeline_creation_cache_control(c.shader_module_identifier);
        let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(true);
        let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(true)
            .extended_dynamic_state2_logic_op(c.dynamic_logic_op)
            .extended_dynamic_state2_patch_control_points(c.dynamic_patch_control_points);
        let d = c.dynamic_state3;
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode(d.polygon_mode)
            .extended_dynamic_state3_rasterization_samples(d.rasterization_samples)
            .extended_dynamic_state3_sample_mask(d.sample_mask)
            .extended_dynamic_state3_alpha_to_coverage_enable(d.alpha_to_coverage_enable)
            .extended_dynamic_state3_alpha_to_one_enable(d.alpha_to_one_enable)
            .extended_dynamic_state3_logic_op_enable(d.logic_op_enable)
            .extended_dynamic_state3_color_blend_enable(d.color_blend_enable)
            .extended_dynamic_state3_color_blend_equation(d.color_blend_equation)
            .extended_dynamic_state3_color_write_mask(d.color_write_mask)
            .extended_dynamic_state3_depth_clamp_enable(d.depth_clamp_enable)
            .extended_dynamic_state3_depth_clip_enable(d.depth_clip_enable)
            .extended_dynamic_state3_conservative_rasterization_mode(
                d.conservative_rasterization_mode,
            )
            .extended_dynamic_state3_line_rasterization_mode(d.line_rasterization_mode);
        let mut vids = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default()
            .vertex_input_dynamic_state(true);
        let mut dbuf =
            vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default()
            .mutable_descriptor_type(true);
        // `multiviewMeshShader` needs `multiview`
        // (VUID-VkPhysicalDeviceMeshShaderFeaturesEXT-multiviewMeshShader-07032);
        // `primitiveFragmentShadingRateMeshShader` needs
        // `primitiveFragmentShadingRate` (-07033), which is not asked for.
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(c.task_shader)
            .multiview_mesh_shader(c.mesh_multiview && c.multiview);
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(
                c.acceleration_structure_update_after_bind,
            );
        let mut rayq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut vrs = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
            .pipeline_fragment_shading_rate(true);
        let mut border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(true)
            .custom_border_color_without_format(c.custom_border_color_without_format);
        let mut clip =
            vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
        let mut lines = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default()
            .rectangular_lines(c.rectangular_lines)
            .bresenham_lines(c.bresenham_lines)
            .smooth_lines(c.smooth_lines);
        let mut divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default()
            .vertex_attribute_instance_rate_divisor(true)
            .vertex_attribute_instance_rate_zero_divisor(c.vertex_attribute_zero_divisor);
        let mut bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
            .depth_bias_control(true)
            .depth_bias_exact(c.depth_bias_exact);
        // Null descriptors, and D3D12's bounds where offered: a read past
        // a view is zero and a write past it dropped, which D3D12 defines
        // and titles count on (`Caps::robust_buffer_access2`).
        let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .null_descriptor(true)
            .robust_buffer_access2(c.robust_buffer_access2)
            .robust_image_access2(c.robust_image_access2);
        let mut min_lod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        let mut sliced = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default()
            .image_sliced_view_of3_d(true);
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut m6 = vk::PhysicalDeviceMaintenance6FeaturesKHR::default().maintenance6(true);
        let mut smi = vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default()
            .shader_module_identifier(true);
        let mut unused = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
            .dynamic_rendering_unused_attachments(true);
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(true);
        let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default()
            .fragment_shader_pixel_interlock(true);
        let mut image64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(true);
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default()
            .device_fault(true)
            .device_fault_vendor_binary(c.device_fault_vendor_binary);
        let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
            .compute_derivative_group_linear(true);
        let mut binding = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default()
            .report_address_binding(true);

        let mut priorities: Vec<(u32, Vec<f32>)> = plan
            .iter()
            .map(|&(family, count)| (family, vec![1.0; count as usize]))
            .collect();
        for (request, place) in requirements.queues.iter().zip(&placed) {
            let Some((family, index)) = *place else {
                tracing::debug!(queue = request.name, adapter = %adapter.name, "vulkan: no queue left for a vendor queue");
                continue;
            };
            match priorities.iter_mut().find(|(f, _)| *f == family) {
                Some((_, list)) => {
                    debug_assert_eq!(list.len(), index as usize);
                    list.push(request.priority);
                }
                None => priorities.push((family, vec![request.priority])),
            }
        }
        // Reserve a spare queue for `vkQueueBindSparse` when available,
        // preferring a non-graphics `SPARSE_BINDING` family so sparse binds
        // neither drain the graphics queue nor share its command processor.
        let sparse_place = if c.sparse_binding {
            let pick = |allow_graphics: bool| -> Option<(u32, u32)> {
                for (i, f) in families.iter().enumerate() {
                    let family = i as u32;
                    if !f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) {
                        continue;
                    }
                    if !allow_graphics && f.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                        continue;
                    }
                    let used = priorities
                        .iter()
                        .find(|(fam, _)| *fam == family)
                        .map_or(0, |(_, list)| list.len() as u32);
                    if used < f.queue_count {
                        return Some((family, used));
                    }
                }
                None
            };
            let chosen = pick(false).or_else(|| pick(true));
            if let Some((family, index)) = chosen {
                match priorities.iter_mut().find(|(f, _)| *f == family) {
                    Some((_, list)) => {
                        debug_assert_eq!(list.len(), index as usize);
                        list.push(1.0);
                    }
                    None => priorities.push((family, vec![1.0])),
                }
            }
            chosen
        } else {
            None
        };
        let queue_infos: Vec<vk::DeviceQueueCreateInfo> = priorities
            .iter()
            .map(|(family, list)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(*family)
                    .queue_priorities(list)
            })
            .collect();
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extension_ptrs)
            .enabled_features(&core)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // A structure goes into the chain with its extension only.
        macro_rules! chain {
            ($($on:expr => $s:expr),* $(,)?) => {
                $(if $on { info = info.push_next($s); })*
            };
        }
        chain!(
            c.graphics_pipeline_library => &mut gpl,
            has_dynamic_state2(&c) => &mut eds2,
            d != Default::default() => &mut eds3,
            c.vertex_input_dynamic_state => &mut vids,
            c.descriptor_buffer => &mut dbuf,
            c.mutable_descriptor_type => &mut mutable,
            c.mesh_shader => &mut mesh,
            c.acceleration_structure => &mut accel,
            c.acceleration_structure && c.ray_query => &mut rayq,
            c.fragment_shading_rate => &mut vrs,
            c.custom_border_color => &mut border,
            c.depth_clip_enable => &mut clip,
            c.line_rasterization.is_some() => &mut lines,
            c.vertex_attribute_divisor.is_some() => &mut divisor,
            c.depth_bias_control => &mut bias,
            c.null_descriptor => &mut robust,
            c.image_view_min_lod => &mut min_lod,
            c.image_sliced_view_of_3d => &mut sliced,
            c.maintenance5 => &mut m5,
            c.maintenance6 => &mut m6,
            c.shader_module_identifier => &mut smi,
            c.dynamic_rendering_unused_attachments => &mut unused,
            c.fragment_shader_barycentric => &mut bary,
            c.fragment_shader_interlock => &mut interlock,
            c.image_int64_atomics => &mut image64,
            c.device_fault => &mut fault,
            c.address_binding_report => &mut binding,
            c.compute_derivatives => &mut derivatives,
        );
        // The vendors' structures: into the host's own of the same type,
        // else onto the chain.
        for v in vendor.iter_mut() {
            // SAFETY: the chain is of live structures, each one's `pNext`
            // null or the next; a structure of the same `sType` has the
            // same layout, so the members' offsets are in it.
            let merged = unsafe { merge_into_chain(info.p_next.cast_mut().cast(), v) };
            if !merged {
                v.words[1] = info.p_next as u64;
                info.p_next = v.words.as_ptr().cast();
            }
        }
        // SAFETY: `info` and its chain live across the call; every
        // feature asked for was reported by this physical device.
        let raw = unsafe { ash_instance.create_device(adapter.physical, &info, None) }
            .with_context(|| format!("vkCreateDevice failed on {}", adapter.name))?;
        granted.features = requirements
            .features
            .iter()
            .map(|r| {
                vendor
                    .iter()
                    .find(|v| v.s_type == r.s_type)
                    .and_then(|v| v.granted_for(r))
            })
            .collect();
        granted.queues = placed;
        let get = |family: u32, index: u32| Queue {
            family,
            flags: families[family as usize].queue_flags,
            timestamp_bits: families[family as usize].timestamp_valid_bits,
            // SAFETY: the family was created with more than `index` queues.
            raw: Mutex::new(unsafe { raw.get_device_queue(family, index) }),
        };
        let queues: Vec<Queue> = plan
            .iter()
            .flat_map(|&(family, count)| (0..count).map(move |index| (family, index)))
            .map(|(family, index)| get(family, index))
            .collect();
        let vendor_queues = granted
            .queues
            .iter()
            .map(|p| p.map(|(family, index)| get(family, index)))
            .collect();
        let sparse_queue = sparse_place.map(|(family, index)| get(family, index));
        let debug_utils = instance
            .debug_utils
            .then(|| ash::ext::debug_utils::Device::new(ash_instance, &raw));
        let calibration = match c.calibrated_timestamps {
            Source::Khr => Some(Calibration::Khr(
                ash::khr::calibrated_timestamps::Device::new(ash_instance, &raw),
            )),
            Source::Ext => Some(Calibration::Ext(
                ash::ext::calibrated_timestamps::Device::new(ash_instance, &raw),
            )),
            Source::None => None,
        };
        let fault = c
            .device_fault
            .then(|| ash::ext::device_fault::Device::new(ash_instance, &raw));
        crate::convert::format::use_alpha8(c.alpha8);
        let buffer_marker = c
            .buffer_marker
            .then(|| ash::amd::buffer_marker::Device::new(ash_instance, &raw));
        tracing::info!(
            adapter = %adapter.name,
            driver = %adapter.driver_info,
            link = ?c.link_mode(),
            descriptor_buffer = c.descriptor_buffer,
            robust_buffers = c.robust_buffer_access2,
            robust_images = c.robust_image_access2,
            mesh_shader = c.mesh_shader,
            ray_query = c.acceleration_structure && c.ray_query,
            vendor_extensions = granted.device_extensions.len(),
            vendor_features = granted.features.iter().flatten().count(),
            "vulkan: device made"
        );
        Ok(Arc::new(Self {
            raw,
            adapter,
            queue_family,
            queues,
            vendor_queues,
            sparse_queue,
            granted,
            debug_utils,
            calibration,
            fault,
            buffer_marker,
            instance,
        }))
    }

    /// The device's functions.
    pub fn raw(&self) -> &ash::Device {
        &self.raw
    }

    /// The instance the device was made from.
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// What the device offers; all of it the host uses is enabled.
    pub fn caps(&self) -> &Caps {
        &self.adapter.caps
    }

    /// What of the vendor requirements the device was made with.
    pub fn granted(&self) -> &Granted {
        &self.granted
    }

    /// The queue made for vendor queue request `i`, where one was.
    pub fn vendor_queue(&self, i: usize) -> Option<&Queue> {
        self.vendor_queues.get(i)?.as_ref()
    }

    /// Runs `f` with the first queue, one caller at a time.
    pub fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        self.queues[0].with(f)
    }

    /// Every queue of the device ([`queue_plan`]).
    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    /// Dedicated queue for sparse bindings, where the device had a spare
    /// `SPARSE_BINDING` queue.
    pub fn sparse_queue(&self) -> Option<&Queue> {
        self.sparse_queue.as_ref()
    }

    /// `VK_EXT_debug_utils`' device functions (labels in command buffers
    /// and on queues), where the instance has the extension.
    pub fn debug_utils(&self) -> Option<&ash::ext::debug_utils::Device> {
        self.debug_utils.as_ref()
    }

    /// `VK_AMD_buffer_marker`'s functions, where the device has it.
    pub fn buffer_marker(&self) -> Option<&ash::amd::buffer_marker::Device> {
        self.buffer_marker.as_ref()
    }

    /// Names a Vulkan object of this device, as debuggers and the
    /// validation layer show it (`ID3D12Object::SetName` reaches here).
    /// Nothing where the instance has no `VK_EXT_debug_utils`.
    pub fn set_name(&self, kind: vk::ObjectType, handle: u64, name: &str) {
        let Some(utils) = &self.debug_utils else {
            return;
        };
        if handle == 0 {
            return;
        }
        let name = CString::new(name.replace('\0', " ")).unwrap_or_default();
        let info = vk::DebugUtilsObjectNameInfoEXT {
            object_type: kind,
            object_handle: handle,
            p_object_name: name.as_ptr(),
            ..Default::default()
        };
        // SAFETY: a live object of this device (the caller's word), the
        // name lives across the call.
        let _ = unsafe { utils.set_debug_utils_object_name(&info) };
    }

    /// The card's time stamp (in ticks of `timestamp_period`) and the
    /// CPU's performance counter (`QueryPerformanceCounter`), read
    /// together, and how far apart the two readings may be, in
    /// nanoseconds. `None` without calibrated time stamps
    /// ([`Caps::calibrated_timestamps`]).
    pub fn calibrate(&self) -> Option<Result<(u64, u64, u64), vk::Result>> {
        let infos = [
            vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default()
                .time_domain(vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER),
        ];
        // SAFETY: a live device made with the extension; both domains
        // were offered ([`crate::instance`]).
        let got = unsafe {
            match self.calibration.as_ref()? {
                Calibration::Khr(f) => f.get_calibrated_timestamps(&infos),
                Calibration::Ext(f) => f.get_calibrated_timestamps(&infos),
            }
        };
        Some(got.map(|(stamps, deviation)| (stamps[0], stamps[1], deviation)))
    }

    /// What the driver knows of why the device was lost
    /// (`VK_EXT_device_fault`): its description, the addresses that
    /// faulted with what was bound around them and what was bound there
    /// lately ([`bindings`]), and the vendor's own records. The Vulkan
    /// side of what D3D12's device-removed extended data tells. To be
    /// called once a call answered `VK_ERROR_DEVICE_LOST`.
    pub fn fault_report(&self) -> String {
        let Some(f) = &self.fault else {
            return "no fault report: the device has no VK_EXT_device_fault".to_owned();
        };
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let get = f.fp().get_device_fault_info_ext;
        // SAFETY: a live device with the extension; the first call fills
        // the counts alone.
        let r = unsafe { get(self.raw.handle(), &mut counts, std::ptr::null_mut()) };
        if r != vk::Result::SUCCESS {
            return format!(
                "no fault report: vkGetDeviceFaultInfoEXT answered {}",
                r.as_raw()
            );
        }
        let mut addresses =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let binary_size = counts.vendor_binary_size;
        // The vendor's binary is not asked for: its size is reported.
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addresses.as_mut_ptr(),
            p_vendor_infos: vendor.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: as above; the arrays hold the counts given.
        let r = unsafe { get(self.raw.handle(), &mut counts, &mut info) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return format!(
                "no fault report: vkGetDeviceFaultInfoEXT answered {}",
                r.as_raw()
            );
        }
        addresses.truncate(counts.address_info_count as usize);
        vendor.truncate(counts.vendor_info_count as usize);
        let text = |c: &[std::ffi::c_char]| {
            // SAFETY: `c_char` and `u8` are one byte.
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(c.as_ptr().cast(), c.len()) };
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        };
        let fault = Fault {
            description: text(&info.description),
            addresses: addresses
                .iter()
                .map(|a| FaultAddress {
                    kind: a.address_type.as_raw(),
                    address: a.reported_address,
                    precision: a.address_precision,
                })
                .collect(),
            vendor: vendor
                .iter()
                .map(|v| {
                    (
                        text(&v.description),
                        v.vendor_fault_code,
                        v.vendor_fault_data,
                    )
                })
                .collect(),
            binary_size,
        };
        fault.report(self.caps().address_binding_report)
    }

    /// Waits until the device has nothing left to run.
    pub fn wait_idle(&self) -> Result<()> {
        let _held: Vec<_> = self
            .queues
            .iter()
            .chain(self.vendor_queues.iter().flatten())
            .chain(self.sparse_queue.iter())
            .map(|q| q.raw.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        // SAFETY: a live device; every queue is held, as the call wants.
        unsafe { self.raw.device_wait_idle() }?;
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: everything made from the device holds it, so nothing is
        // left; waiting first lets work in flight end.
        unsafe {
            let _ = self.raw.device_wait_idle();
            self.raw.destroy_device(None);
        }
    }
}

/// A vendor feature structure being made into the device: the type's
/// words, what the driver offered of the members wanted.
struct VendorFeatures {
    s_type: i32,
    size: usize,
    /// The structure as the device is made with it: each wanted member
    /// the driver offers on, `pNext` set when chained.
    words: Vec<u64>,
    /// The members on.
    members: Vec<usize>,
}

impl VendorFeatures {
    /// What of `r`'s members this structure has on.
    fn granted_for(&self, r: &FeatureRequest) -> Option<GrantedFeatures> {
        let on: Vec<usize> = r
            .members
            .iter()
            .copied()
            .filter(|m| self.members.contains(m))
            .collect();
        if on.is_empty() {
            return None;
        }
        let mut words = r.blank();
        for m in on {
            set_member(&mut words, m);
        }
        Some(GrantedFeatures::new(r, words))
    }
}

fn set_member(words: &mut [u64], offset: usize) {
    let word = &mut words[offset / 8];
    let shift = (offset % 8) * 8;
    *word = (*word & !(0xffff_ffffu64 << shift)) | (u64::from(vk::TRUE) << shift);
}

fn member(words: &[u64], offset: usize) -> bool {
    (words[offset / 8] >> ((offset % 8) * 8)) as u32 == vk::TRUE
}

/// Asks the driver for the vendors' feature structures (one per type,
/// with every member any request wants) and keeps those with a member on.
/// A structure whose extension is not among `enabled`, or that Vulkan 1.1
/// to 1.3 made core ([`crate::vendor::promoted`]), is left out.
fn vendor_features(
    instance: &Instance,
    adapter: &Adapter,
    requests: &[FeatureRequest],
    enabled: &[&CStr],
) -> Vec<VendorFeatures> {
    let mut asked: Vec<VendorFeatures> = Vec::new();
    for r in requests {
        if crate::vendor::promoted(r.s_type) {
            tracing::warn!(
                structure = r.name,
                "vulkan: a vendor asked for a structure made core, which the host enables itself; left out"
            );
            continue;
        }
        if r.extension.is_some_and(|e| !enabled.contains(&e)) {
            continue;
        }
        match asked.iter_mut().find(|a| a.s_type == r.s_type) {
            Some(a) => a.members.extend(&r.members),
            None => asked.push(VendorFeatures {
                s_type: r.s_type,
                size: r.size,
                words: r.blank(),
                members: r.members.clone(),
            }),
        }
    }
    if asked.is_empty() {
        return asked;
    }
    // One query with every structure chained.
    let mut features = vk::PhysicalDeviceFeatures2::default();
    let mut next: *mut std::ffi::c_void = std::ptr::null_mut();
    for a in asked.iter_mut().rev() {
        a.words[1] = next as u64;
        next = a.words.as_mut_ptr().cast();
    }
    features.p_next = next;
    // SAFETY: a chain of zeroed structures of their types, each of an
    // extension the device offers, alive across the call.
    unsafe {
        instance
            .raw()
            .get_physical_device_features2(adapter.physical, &mut features)
    };
    asked
        .into_iter()
        .filter_map(|a| {
            let members: Vec<usize> = a
                .members
                .iter()
                .copied()
                .filter(|&m| member(&a.words, m))
                .collect();
            if members.is_empty() {
                return None;
            }
            let mut words = vec![0u64; a.size.div_ceil(8)];
            words[0] = a.s_type as u32 as u64;
            for &m in &members {
                set_member(&mut words, m);
            }
            Some(VendorFeatures {
                words,
                members,
                ..a
            })
        })
        .collect()
}

/// Turns on `v`'s members in the structure of its type in the chain from
/// `node`, where there is one: `false` where there is none.
///
/// # Safety
/// `node` is null or the head of a chain of live structures, each
/// `pNext` null or the next.
unsafe fn merge_into_chain(mut node: *mut vk::BaseOutStructure<'_>, v: &VendorFeatures) -> bool {
    while !node.is_null() {
        // SAFETY: the caller's word for the chain.
        let s = unsafe { &mut *node };
        if s.s_type.as_raw() == v.s_type {
            for &m in &v.members {
                // SAFETY: a structure of `v`'s type, whose members lie at
                // these offsets inside it.
                unsafe {
                    node.cast::<u8>()
                        .add(m)
                        .cast::<u32>()
                        .write_unaligned(vk::TRUE)
                };
            }
            return true;
        }
        node = s.p_next;
    }
    false
}

/// The queues a device is made with, as (family, count), from its
/// families' flags and counts and the graphics family: two of the graphics
/// family where it has two (D3D12's graphics and compute queues each get
/// one; where there is one they share it), and one of a family that copies
/// and does nothing else where there is such a family (the DMA engine, for
/// the copy queue).
pub fn queue_plan(families: &[(vk::QueueFlags, u32)], graphics: u32) -> Vec<(u32, u32)> {
    let mut plan = vec![(graphics, families[graphics as usize].1.min(2))];
    let copies = families.iter().position(|&(flags, count)| {
        count > 0
            && flags.contains(vk::QueueFlags::TRANSFER)
            && !flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    });
    if let Some(family) = copies {
        plan.push((family as u32, 1));
    }
    plan
}

/// Whether anything of `VK_EXT_extended_dynamic_state2` beyond what 1.3
/// made core is used on a device.
fn has_dynamic_state2(c: &Caps) -> bool {
    c.dynamic_logic_op || c.dynamic_patch_control_points
}

/// The device extensions a device with `c` is made with.
pub fn extensions(c: &Caps) -> Vec<&'static CStr> {
    let mut out = vec![ash::khr::swapchain::NAME];
    let mut add = |on: bool, names: &[&'static CStr]| {
        if on {
            out.extend_from_slice(names);
        }
    };
    let which = |s: Source, khr: &'static CStr, ext: &'static CStr| match s {
        Source::Khr => (true, khr),
        Source::Ext => (true, ext),
        Source::None => (false, khr),
    };
    add(
        c.graphics_pipeline_library,
        &[
            ash::khr::pipeline_library::NAME,
            ash::ext::graphics_pipeline_library::NAME,
        ],
    );
    add(
        has_dynamic_state2(c),
        &[ash::ext::extended_dynamic_state2::NAME],
    );
    add(
        c.dynamic_state3 != Default::default(),
        &[ash::ext::extended_dynamic_state3::NAME],
    );
    add(
        c.vertex_input_dynamic_state,
        &[ash::ext::vertex_input_dynamic_state::NAME],
    );
    add(c.descriptor_buffer, &[ash::ext::descriptor_buffer::NAME]);
    add(
        c.mutable_descriptor_type,
        &[ash::ext::mutable_descriptor_type::NAME],
    );
    add(c.mesh_shader, &[ash::ext::mesh_shader::NAME]);
    add(
        c.acceleration_structure,
        &[
            ash::khr::deferred_host_operations::NAME,
            ash::khr::acceleration_structure::NAME,
        ],
    );
    add(
        c.acceleration_structure && c.ray_query,
        &[ash::khr::ray_query::NAME],
    );
    add(
        c.external_memory_host,
        &[ash::ext::external_memory_host::NAME],
    );
    add(
        c.fragment_shading_rate,
        &[ash::khr::fragment_shading_rate::NAME],
    );
    add(
        c.custom_border_color,
        &[ash::ext::custom_border_color::NAME],
    );
    add(c.depth_clip_enable, &[ash::ext::depth_clip_enable::NAME]);
    add(
        c.conservative_rasterization,
        &[ash::ext::conservative_rasterization::NAME],
    );
    let (on, name) = which(
        c.line_rasterization,
        ash::khr::line_rasterization::NAME,
        ash::ext::line_rasterization::NAME,
    );
    add(on, &[name]);
    let (on, name) = which(
        c.vertex_attribute_divisor,
        ash::khr::vertex_attribute_divisor::NAME,
        ash::ext::vertex_attribute_divisor::NAME,
    );
    add(on, &[name]);
    add(c.depth_bias_control, &[ash::ext::depth_bias_control::NAME]);
    add(c.null_descriptor, &[ash::ext::robustness2::NAME]);
    add(c.image_view_min_lod, &[ash::ext::image_view_min_lod::NAME]);
    add(
        c.image_sliced_view_of_3d,
        &[ash::ext::image_sliced_view_of_3d::NAME],
    );
    add(c.maintenance5, &[ash::khr::maintenance5::NAME]);
    add(c.maintenance6, &[ash::khr::maintenance6::NAME]);
    add(
        c.shader_module_identifier,
        &[ash::ext::shader_module_identifier::NAME],
    );
    add(
        c.dynamic_rendering_unused_attachments,
        &[ash::ext::dynamic_rendering_unused_attachments::NAME],
    );
    add(
        c.fragment_shader_barycentric,
        &[ash::khr::fragment_shader_barycentric::NAME],
    );
    add(c.compute_derivatives, &[crate::caps::COMPUTE_DERIVATIVES]);
    add(
        c.fragment_shader_interlock,
        &[ash::ext::fragment_shader_interlock::NAME],
    );
    add(
        c.shader_stencil_export,
        &[ash::ext::shader_stencil_export::NAME],
    );
    add(
        c.image_int64_atomics,
        &[ash::ext::shader_image_atomic_int64::NAME],
    );
    let (on, name) = which(
        c.calibrated_timestamps,
        ash::khr::calibrated_timestamps::NAME,
        ash::ext::calibrated_timestamps::NAME,
    );
    add(on, &[name]);
    add(c.device_fault, &[ash::ext::device_fault::NAME]);
    add(
        c.address_binding_report,
        &[ash::ext::device_address_binding_report::NAME],
    );
    add(c.buffer_marker, &[ash::amd::buffer_marker::NAME]);
    out
}

/// One address a fault names (`VkDeviceFaultAddressInfoEXT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultAddress {
    /// `VkDeviceFaultAddressTypeEXT`.
    pub kind: i32,
    pub address: u64,
    /// The address is somewhere in the aligned block of this many bytes
    /// around it (a power of two; 0 or 1: exact).
    pub precision: u64,
}

impl FaultAddress {
    /// The range the faulting access lies in.
    pub fn range(&self) -> (u64, u64) {
        let p = self.precision.max(1);
        let base = if p.is_power_of_two() {
            self.address & !(p - 1)
        } else {
            self.address
        };
        (base, base.saturating_add(p))
    }

    fn kind_name(&self) -> &'static str {
        match self.kind {
            0 => "no address",
            1 => "invalid read",
            2 => "invalid write",
            3 => "invalid execution",
            4 => "instruction pointer (unknown)",
            5 => "instruction pointer (invalid)",
            6 => "instruction pointer (at fault)",
            _ => "unknown kind",
        }
    }
}

/// What `VK_EXT_device_fault` gave, to be written out
/// ([`Device::fault_report`]).
#[derive(Clone, Debug, Default)]
pub struct Fault {
    pub description: String,
    pub addresses: Vec<FaultAddress>,
    /// Each record's description, code and data.
    pub vendor: Vec<(String, u64, u64)>,
    pub binary_size: u64,
}

impl Fault {
    /// One line, in the manner of `larp-gpu`'s device-removed data: the
    /// description, each address with what was bound over it and what
    /// was bound there lately (from [`bindings`] where `bindings_on`),
    /// the vendor's records.
    pub fn report(&self, bindings_on: bool) -> String {
        let mut text = format!("device fault: {}", self.description.trim());
        for a in &self.addresses {
            let (start, end) = a.range();
            text.push_str(&format!(
                "; {} at {:#x} (in {start:#x}..{end:#x})",
                a.kind_name(),
                a.address
            ));
            if a.kind == 0 || !bindings_on {
                continue;
            }
            let (inside, freed) = bindings::near(start, end);
            for (what, list) in [("inside", inside), ("inside freed", freed)] {
                if !list.is_empty() {
                    let names: Vec<String> = list.iter().take(8).map(|b| b.describe()).collect();
                    text.push_str(&format!("; {what} {names:?}"));
                }
            }
        }
        if !bindings_on && self.addresses.iter().any(|a| a.kind != 0) {
            text.push_str("; no address binding reports on this device to name what was there");
        }
        for (description, code, data) in &self.vendor {
            text.push_str(&format!(
                "; vendor: {} (code {code:#x}, data {data:#x})",
                description.trim()
            ));
        }
        if self.binary_size > 0 {
            text.push_str(&format!("; a vendor binary of {} bytes", self.binary_size));
        }
        text
    }
}

/// The ranges of addresses objects are bound to, as
/// `VK_EXT_device_address_binding_report` tells the debug messenger:
/// what is bound now, and the last ranges let go. What a fault's address
/// is named by ([`Fault::report`]). One record for the process: the
/// reports do not say which device they are of.
pub mod bindings {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use ash::vk;

    /// One object's range.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Binding {
        /// `VkObjectType`.
        pub kind: i32,
        pub handle: u64,
        pub name: Option<String>,
        pub base: u64,
        pub size: u64,
        /// Internal to the driver (`VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT`).
        pub internal: bool,
    }

    impl Binding {
        pub fn describe(&self) -> String {
            let kind = match self.kind {
                9 => "buffer",
                10 => "image",
                8 => "memory",
                1_000_150_000 => "acceleration structure",
                _ => "object",
            };
            let name = self.name.as_deref().unwrap_or("unnamed");
            let internal = if self.internal { ", the driver's" } else { "" };
            format!(
                "{name} ({kind} {:#x}{internal}, {:#x}..{:#x})",
                self.handle,
                self.base,
                self.base.saturating_add(self.size)
            )
        }

        fn overlaps(&self, start: u64, end: u64) -> bool {
            self.base < end && start < self.base.saturating_add(self.size)
        }
    }

    /// How many ranges let go are remembered.
    const FREED: usize = 1024;

    struct Log {
        live: Vec<Binding>,
        freed: VecDeque<Binding>,
    }

    static LOG: Mutex<Log> = Mutex::new(Log {
        live: Vec::new(),
        freed: VecDeque::new(),
    });

    fn log() -> std::sync::MutexGuard<'static, Log> {
        LOG.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Notes a range bound (`bound`) or let go.
    pub fn note(b: Binding, bound: bool) {
        let mut log = log();
        if bound {
            log.live.push(b);
            return;
        }
        if let Some(at) = log
            .live
            .iter()
            .position(|l| l.handle == b.handle && l.base == b.base && l.size == b.size)
        {
            log.live.swap_remove(at);
        }
        if log.freed.len() == FREED {
            log.freed.pop_front();
        }
        log.freed.push_back(b);
    }

    /// What is bound over `start..end` now, and what was lately (the
    /// latest first).
    pub fn near(start: u64, end: u64) -> (Vec<Binding>, Vec<Binding>) {
        let log = log();
        let live = log
            .live
            .iter()
            .filter(|b| b.overlaps(start, end))
            .cloned()
            .collect();
        let freed = log
            .freed
            .iter()
            .rev()
            .filter(|b| b.overlaps(start, end))
            .cloned()
            .collect();
        (live, freed)
    }

    /// The debug messenger's report of a binding.
    ///
    /// # Safety
    /// `data` is the messenger's callback data, alive for the call.
    pub unsafe fn heard(data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>) {
        // SAFETY: the caller's word.
        let Some(d) = (unsafe { data.as_ref() }) else {
            return;
        };
        let mut next = d.p_next.cast::<vk::BaseInStructure<'_>>();
        let mut found = None;
        while !next.is_null() {
            // SAFETY: a chain of the driver's structures, alive for the call.
            let s = unsafe { &*next };
            if s.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
                // SAFETY: the structure its type names.
                found =
                    Some(unsafe { &*next.cast::<vk::DeviceAddressBindingCallbackDataEXT<'_>>() });
                break;
            }
            next = s.p_next;
        }
        let Some(b) = found else { return };
        let object = (d.object_count > 0 && !d.p_objects.is_null())
            // SAFETY: `object_count` objects.
            .then(|| unsafe { &*d.p_objects });
        let name = object.filter(|o| !o.p_object_name.is_null()).map(|o| {
            // SAFETY: a null-terminated name.
            unsafe { std::ffi::CStr::from_ptr(o.p_object_name) }
                .to_string_lossy()
                .into_owned()
        });
        note(
            Binding {
                kind: object.map_or(0, |o| o.object_type.as_raw()),
                handle: object.map_or(0, |o| o.object_handle),
                name,
                base: b.base_address,
                size: b.size,
                internal: b
                    .flags
                    .contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT),
            },
            b.binding_type == vk::DeviceAddressBindingTypeEXT::BIND,
        );
    }
}

/// `LARP_VK_ROBUST=0`: the device is made without `robustBufferAccess2`
/// and `robustImageAccess2` (to measure what they cost); on otherwise
/// where the driver offers them.
fn robust_off() -> bool {
    std::env::var("LARP_VK_ROBUST").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_queues_are_two_of_the_graphics_family_and_one_that_only_copies() {
        let g = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let c = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let t = vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING;
        assert_eq!(queue_plan(&[(g, 1), (c, 4), (t, 2)], 0), [(0, 1), (2, 1)]);
        assert_eq!(queue_plan(&[(g, 16), (c, 8)], 0), [(0, 2)]);
    }

    #[test]
    fn a_bare_device_is_made_with_the_swapchain_extension_alone() {
        assert_eq!(extensions(&Caps::default()), [ash::khr::swapchain::NAME]);
    }

    #[test]
    fn an_extension_comes_with_what_it_depends_on() {
        let c = Caps {
            graphics_pipeline_library: true,
            ..Caps::default()
        };
        let list = extensions(&c);
        let at = |name: &CStr| list.iter().position(|n| *n == name).unwrap();
        assert!(
            at(ash::khr::pipeline_library::NAME) < at(ash::ext::graphics_pipeline_library::NAME)
        );

        let c = Caps {
            acceleration_structure: true,
            ray_query: true,
            ..Caps::default()
        };
        let list = extensions(&c);
        assert!(list.contains(&ash::khr::deferred_host_operations::NAME));
        assert!(list.contains(&ash::khr::ray_query::NAME));
        // Ray queries without structures to query are not asked for.
        let c = Caps {
            ray_query: true,
            ..Caps::default()
        };
        assert!(!extensions(&c).contains(&ash::khr::ray_query::NAME));
    }

    #[test]
    fn a_promoted_extension_is_asked_for_by_the_name_the_driver_has() {
        let khr = Caps {
            line_rasterization: Source::Khr,
            vertex_attribute_divisor: Source::Ext,
            calibrated_timestamps: Source::Khr,
            ..Caps::default()
        };
        let list = extensions(&khr);
        assert!(list.contains(&ash::khr::line_rasterization::NAME));
        assert!(!list.contains(&ash::ext::line_rasterization::NAME));
        assert!(list.contains(&ash::ext::vertex_attribute_divisor::NAME));
        assert!(!list.contains(&ash::khr::vertex_attribute_divisor::NAME));
        assert!(list.contains(&ash::khr::calibrated_timestamps::NAME));
    }

    #[test]
    fn every_optional_feature_brings_its_extension() {
        let c = Caps {
            null_descriptor: true,
            maintenance5: true,
            maintenance6: true,
            shader_module_identifier: true,
            dynamic_rendering_unused_attachments: true,
            depth_bias_control: true,
            fragment_shader_barycentric: true,
            fragment_shader_interlock: true,
            compute_derivatives: true,
            shader_stencil_export: true,
            image_int64_atomics: true,
            device_fault: true,
            address_binding_report: true,
            buffer_marker: true,
            ..Caps::default()
        };
        let list = extensions(&c);
        for name in [
            ash::ext::robustness2::NAME,
            ash::khr::maintenance5::NAME,
            ash::khr::maintenance6::NAME,
            ash::ext::shader_module_identifier::NAME,
            ash::ext::dynamic_rendering_unused_attachments::NAME,
            ash::ext::depth_bias_control::NAME,
            ash::khr::fragment_shader_barycentric::NAME,
            ash::ext::fragment_shader_interlock::NAME,
            crate::caps::COMPUTE_DERIVATIVES,
            ash::ext::shader_stencil_export::NAME,
            ash::ext::shader_image_atomic_int64::NAME,
            ash::ext::device_fault::NAME,
            ash::ext::device_address_binding_report::NAME,
            ash::amd::buffer_marker::NAME,
        ] {
            assert!(list.contains(&name), "{name:?}");
        }
    }

    #[test]
    fn members_are_set_and_read_at_their_byte_offsets() {
        let mut words = vec![0u64; 3];
        set_member(&mut words, 16);
        set_member(&mut words, 20);
        assert!(member(&words, 16) && member(&words, 20));
        assert_eq!(words[2], u64::from(vk::TRUE) | (u64::from(vk::TRUE) << 32));
        assert!(!member(&words, 8));
    }

    #[test]
    fn a_vendor_structure_merges_into_the_hosts_of_its_type() {
        let mut host = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut other = vk::PhysicalDeviceRayQueryFeaturesKHR {
            p_next: (&raw mut host).cast(),
            ..Default::default()
        };
        let v = VendorFeatures {
            s_type: vk::StructureType::PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR.as_raw(),
            size: size_of::<vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>>(),
            words: Vec::new(),
            members: vec![std::mem::offset_of!(
                vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
                acceleration_structure_host_commands
            )],
        };
        // SAFETY: a chain of two live structures.
        assert!(unsafe { merge_into_chain((&raw mut other).cast(), &v) });
        assert_eq!(host.acceleration_structure, vk::TRUE);
        assert_eq!(host.acceleration_structure_host_commands, vk::TRUE);
        let lone = VendorFeatures {
            s_type: vk::StructureType::PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD.as_raw(),
            ..v
        };
        // SAFETY: as above.
        assert!(!unsafe { merge_into_chain((&raw mut other).cast(), &lone) });
    }

    #[test]
    fn a_fault_report_names_what_was_bound_at_the_address() {
        bindings::note(
            bindings::Binding {
                kind: 9,
                handle: 0xb0,
                name: Some("vertices".into()),
                base: 0x7000_0000,
                size: 0x1_0000,
                internal: false,
            },
            true,
        );
        bindings::note(
            bindings::Binding {
                kind: 9,
                handle: 0xb1,
                name: None,
                base: 0x7100_0000,
                size: 0x1000,
                internal: false,
            },
            false,
        );
        let fault = Fault {
            description: "page fault ".into(),
            addresses: vec![
                FaultAddress {
                    kind: 1,
                    address: 0x7000_1234,
                    precision: 0x1000,
                },
                FaultAddress {
                    kind: 2,
                    address: 0x7100_0010,
                    precision: 0,
                },
            ],
            vendor: vec![("hang".into(), 7, 9)],
            binary_size: 512,
        };
        let text = fault.report(true);
        assert!(text.starts_with("device fault: page fault;"), "{text}");
        assert!(
            text.contains("invalid read at 0x70001234 (in 0x70001000..0x70002000)"),
            "{text}"
        );
        assert!(text.contains("inside [\"vertices (buffer 0xb0"), "{text}");
        assert!(
            text.contains("inside freed [\"unnamed (buffer 0xb1"),
            "{text}"
        );
        assert!(text.contains("vendor: hang (code 0x7, data 0x9)"), "{text}");
        assert!(text.contains("a vendor binary of 512 bytes"), "{text}");
        assert!(fault.report(false).contains("no address binding reports"));
    }
}
