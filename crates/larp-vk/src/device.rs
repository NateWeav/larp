//! The logical device.
//!
//! Made with everything of [`Caps`] the host uses and the adapter offers,
//! and nothing else: what a driver lacks is left out here and answered for
//! where it would have been used (a pipeline state that cannot be dynamic
//! goes into the pipeline's key, [`crate::caps::LinkMode`] says how
//! pipelines are made).

use std::ffi::CStr;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::caps::Caps;
use crate::instance::{Adapter, Instance};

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
    // Dropped after the device: the device's functions are the instance's.
    instance: Arc<Instance>,
}

impl Device {
    /// Makes a device on `adapter`, an error where the adapter misses
    /// something the host cannot run without ([`Caps::missing`]).
    pub fn new(instance: Arc<Instance>, adapter: Adapter) -> Result<Arc<Self>> {
        let c = adapter.caps;
        let missing = c.missing();
        if !missing.is_empty() {
            bail!(
                "{} cannot run the host: no {}",
                adapter.name,
                missing.join(", ")
            );
        }
        // SAFETY: the adapter's physical device came from this instance.
        let families = unsafe {
            instance
                .raw()
                .get_physical_device_queue_family_properties(adapter.physical)
        };
        let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let queue_family = families
            .iter()
            .position(|f| f.queue_count > 0 && f.queue_flags.contains(wanted))
            .with_context(|| format!("{} has no graphics and compute queue", adapter.name))?
            as u32;
        let plan = queue_plan(
            &families
                .iter()
                .map(|f| (f.queue_flags, f.queue_count))
                .collect::<Vec<_>>(),
            queue_family,
        );

        let extensions: Vec<*const std::ffi::c_char> =
            extensions(&c).into_iter().map(CStr::as_ptr).collect();

        let core = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(true)
            .independent_blend(true)
            .multi_draw_indirect(true)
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
            .sparse_residency_aliased(c.sparse_residency_aliased);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_update_unused_while_pending(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .descriptor_binding_storage_buffer_update_after_bind(true)
            .descriptor_binding_uniform_buffer_update_after_bind(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_buffer_array_non_uniform_indexing(true)
            .timeline_semaphore(true)
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .draw_indirect_count(true)
            .shader_float16(c.shader_float16)
            .separate_depth_stencil_layouts(c.separate_depth_stencil_layouts)
            .sampler_mirror_clamp_to_edge(c.sampler_mirror_clamp_to_edge)
            .sampler_filter_minmax(c.sampler_filter_minmax);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(true)
            // Required of every 1.3 device: the console's shaders are
            // written for 64 lanes and a pipeline asks for them
            // (`pipeline`, `requiredSubgroupSize`).
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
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
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(c.task_shader);
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut rayq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut vrs = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
            .pipeline_fragment_shading_rate(true);
        let mut border =
            vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default().custom_border_colors(true);
        let mut clip =
            vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
        let mut robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(true);

        let priorities = [1.0; 2];
        let queues: Vec<vk::DeviceQueueCreateInfo> = plan
            .iter()
            .map(|&(family, count)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities[..count as usize])
            })
            .collect();
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&core)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // A structure goes into the chain with its extension only.
        if c.graphics_pipeline_library {
            info = info.push_next(&mut gpl);
        }
        if has_dynamic_state2(&c) {
            info = info.push_next(&mut eds2);
        }
        if d != Default::default() {
            info = info.push_next(&mut eds3);
        }
        if c.vertex_input_dynamic_state {
            info = info.push_next(&mut vids);
        }
        if c.descriptor_buffer {
            info = info.push_next(&mut dbuf);
        }
        if c.mutable_descriptor_type {
            info = info.push_next(&mut mutable);
        }
        if c.mesh_shader {
            info = info.push_next(&mut mesh);
        }
        if c.acceleration_structure {
            info = info.push_next(&mut accel);
        }
        if c.acceleration_structure && c.ray_query {
            info = info.push_next(&mut rayq);
        }
        if c.fragment_shading_rate {
            info = info.push_next(&mut vrs);
        }
        if c.custom_border_color {
            info = info.push_next(&mut border);
        }
        if c.depth_clip_enable {
            info = info.push_next(&mut clip);
        }
        if c.null_descriptor {
            info = info.push_next(&mut robust2);
        }
        // SAFETY: `info` and its chain live across the call; every
        // feature asked for was reported by this physical device.
        let raw = unsafe { instance.raw().create_device(adapter.physical, &info, None) }
            .with_context(|| format!("vkCreateDevice failed on {}", adapter.name))?;
        let queues: Vec<Queue> = plan
            .iter()
            .flat_map(|&(family, count)| (0..count).map(move |index| (family, index)))
            .map(|(family, index)| Queue {
                family,
                flags: families[family as usize].queue_flags,
                timestamp_bits: families[family as usize].timestamp_valid_bits,
                // SAFETY: the family was created with more than `index` queues.
                raw: Mutex::new(unsafe { raw.get_device_queue(family, index) }),
            })
            .collect();
        tracing::info!(
            adapter = %adapter.name,
            driver = %adapter.driver_info,
            link = ?c.link_mode(),
            descriptor_buffer = c.descriptor_buffer,
            mesh_shader = c.mesh_shader,
            ray_query = c.acceleration_structure && c.ray_query,
            "vulkan: device made"
        );
        Ok(Arc::new(Self {
            raw,
            adapter,
            queue_family,
            queues,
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

    /// Runs `f` with the first queue, one caller at a time.
    pub fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        self.queues[0].with(f)
    }

    /// Every queue of the device ([`queue_plan`]).
    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    /// Waits until the device has nothing left to run.
    pub fn wait_idle(&self) -> Result<()> {
        let _held: Vec<_> = self
            .queues
            .iter()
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
    add(c.null_descriptor, &[ash::ext::robustness2::NAME]);
    add(
        c.conservative_rasterization,
        &[ash::ext::conservative_rasterization::NAME],
    );
    out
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
}
