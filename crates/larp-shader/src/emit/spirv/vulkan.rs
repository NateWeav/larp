//! A compute stand on the host's Vulkan driver for the tests: SPIR-V
//! translations are made into pipelines with the bindings of `larp_bind`
//! and run, their buffers read back.
//!
//! The pipeline layout is a classic descriptor-indexing one: set `k` holds
//! at binding 0 an array of 64 descriptors of the type of heap kind `k`
//! (partially bound), the sampler heap is set 7, the static sampler sets
//! are empty, and the push constants are `larp_bind::PUSH_BYTES` for every
//! stage. Root arguments are written into the push constants as
//! `larp_bind::block` lays them out.
//!
//! Without a Vulkan 1.3 device with the features the translations need,
//! [`Gpu::get`] says so on stderr and gives `None`: the tests that need it
//! pass without running.
//!
//! Used by the crate's unit tests and, by path, its integration tests: it
//! reads nothing of the crate but its public types.

#![allow(dead_code)]

use std::ffi::CStr;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use ash::vk;

/// Descriptors per heap set.
pub const HEAP_SLOTS: u32 = 64;

/// A buffer the shader and the test both see.
pub struct Buffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub words: usize,
    pub address: u64,
    ptr: *mut u32,
}

// SAFETY: the mapping is only touched under the stand's lock.
unsafe impl Send for Buffer {}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    layouts: Vec<vk::DescriptorSetLayout>,
    pub layout: vk::PipelineLayout,
    /// The device's name.
    pub name: String,
    /// The device's subgroup sizes, smallest and largest.
    pub subgroups: (u32, u32),
    /// Mesh shaders are enabled.
    pub meshes: bool,
}

// SAFETY: every use goes through the stand's mutex.
unsafe impl Send for Gpu {}

/// What a run binds.
#[derive(Default)]
pub struct Bindings<'a> {
    /// The push constants' bytes (`larp_bind::PUSH_BYTES` at most).
    pub push: Vec<u8>,
    /// The heap's storage buffers, from slot 0.
    pub storage: Vec<&'a Buffer>,
}

impl Gpu {
    /// The stand, made once; `None` (said on stderr) without a usable
    /// device.
    pub fn get() -> Option<&'static Mutex<Gpu>> {
        static GPU: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();
        GPU.get_or_init(|| match Gpu::new() {
            Ok(g) => Some(Mutex::new(g)),
            Err(e) => {
                eprintln!("no Vulkan device for the SPIR-V GPU tests ({e}): skipped");
                None
            }
        })
        .as_ref()
    }

    fn new() -> Result<Gpu, String> {
        let err = |what: &'static str| move |e: vk::Result| format!("{what}: {e:?}");
        // SAFETY: plain Vulkan calls with valid descriptions; objects are
        // destroyed with the stand (never: it lives as long as the process).
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(err("vkCreateInstance"))?;
            let devices = instance
                .enumerate_physical_devices()
                .map_err(err("devices"))?;
            let pick = devices
                .iter()
                .copied()
                .filter(|&d| {
                    instance.get_physical_device_properties(d).api_version >= vk::API_VERSION_1_3
                })
                .max_by_key(|&d| {
                    let p = instance.get_physical_device_properties(d);
                    u32::from(p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                })
                .ok_or("no Vulkan 1.3 device")?;
            let props = instance.get_physical_device_properties(pick);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut all = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            instance.get_physical_device_features2(pick, &mut all);
            let f = all.features;
            let needed = [
                ("shaderInt64", f.shader_int64),
                ("bufferDeviceAddress", v12.buffer_device_address),
                ("runtimeDescriptorArray", v12.runtime_descriptor_array),
                (
                    "descriptorBindingPartiallyBound",
                    v12.descriptor_binding_partially_bound,
                ),
                (
                    "shaderStorageBufferArrayNonUniformIndexing",
                    v12.shader_storage_buffer_array_non_uniform_indexing,
                ),
                ("subgroupSizeControl", v13.subgroup_size_control),
                ("computeFullSubgroups", v13.compute_full_subgroups),
                (
                    "shaderDemoteToHelperInvocation",
                    v13.shader_demote_to_helper_invocation,
                ),
            ];
            if let Some((what, _)) = needed.iter().find(|n| n.1 == 0) {
                return Err(format!("{name} has no {what}"));
            }
            let mut sub = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
            instance.get_physical_device_properties2(pick, &mut p2);
            let subgroups = (sub.min_subgroup_size, sub.max_subgroup_size);
            let family = instance
                .get_physical_device_queue_family_properties(pick)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("no compute queue")? as u32;
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .robust_buffer_access(f.robust_buffer_access != 0)
                .shader_storage_image_read_without_format(
                    f.shader_storage_image_read_without_format != 0,
                )
                .shader_storage_image_write_without_format(
                    f.shader_storage_image_write_without_format != 0,
                );
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .runtime_descriptor_array(true)
                .descriptor_binding_partially_bound(true)
                .shader_storage_buffer_array_non_uniform_indexing(true)
                .shader_sampled_image_array_non_uniform_indexing(
                    v12.shader_sampled_image_array_non_uniform_indexing != 0,
                )
                .shader_storage_image_array_non_uniform_indexing(
                    v12.shader_storage_image_array_non_uniform_indexing != 0,
                )
                .shader_uniform_texel_buffer_array_non_uniform_indexing(
                    v12.shader_uniform_texel_buffer_array_non_uniform_indexing != 0,
                )
                .shader_storage_texel_buffer_array_non_uniform_indexing(
                    v12.shader_storage_texel_buffer_array_non_uniform_indexing != 0,
                )
                .shader_uniform_buffer_array_non_uniform_indexing(
                    v12.shader_uniform_buffer_array_non_uniform_indexing != 0,
                )
                .shader_buffer_int64_atomics(v12.shader_buffer_int64_atomics != 0)
                .shader_float16(v12.shader_float16 != 0)
                .scalar_block_layout(v12.scalar_block_layout != 0);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_demote_to_helper_invocation(true)
                .dynamic_rendering(v13.dynamic_rendering != 0)
                .maintenance4(v13.maintenance4 != 0);
            let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
                .shader_draw_parameters(v11.shader_draw_parameters != 0);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            // Ray queries, where the device has them (the translations of
            // programs whose structure walks are host ray queries need them).
            let offered: Vec<String> = instance
                .enumerate_device_extension_properties(pick)
                .unwrap_or_default()
                .iter()
                .map(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            let has = |name: &CStr| offered.iter().any(|o| o.as_bytes() == name.to_bytes());
            let rays = [
                ash::khr::deferred_host_operations::NAME,
                ash::khr::acceleration_structure::NAME,
                ash::khr::ray_query::NAME,
            ];
            let mut extensions: Vec<*const std::ffi::c_char> = Vec::new();
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut rayq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&core)
                .push_next(&mut e11)
                .push_next(&mut e12)
                .push_next(&mut e13);
            if rays.iter().all(|&r| has(r)) {
                extensions.extend(rays.iter().map(|r| r.as_ptr()));
                info = info.push_next(&mut accel).push_next(&mut rayq);
            }
            // Mesh shaders, where the device has them.
            let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
            let meshes = has(ash::ext::mesh_shader::NAME);
            if meshes {
                extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
                info = info.push_next(&mut mesh);
            }
            let info = info.enabled_extension_names(&extensions);
            let device = instance
                .create_device(pick, &info, None)
                .map_err(err("vkCreateDevice"))?;
            let queue = device.get_device_queue(family, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(err("command pool"))?;
            let types = [
                Some(vk::DescriptorType::SAMPLED_IMAGE),
                Some(vk::DescriptorType::STORAGE_IMAGE),
                Some(vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
                Some(vk::DescriptorType::STORAGE_TEXEL_BUFFER),
                Some(vk::DescriptorType::UNIFORM_BUFFER),
                Some(vk::DescriptorType::STORAGE_BUFFER),
                None,
                Some(vk::DescriptorType::SAMPLER),
                None,
                None,
            ];
            let mut layouts = Vec::new();
            for (set, ty) in types.into_iter().enumerate() {
                let mut bindings: Vec<vk::DescriptorSetLayoutBinding> = ty
                    .map(|ty| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(larp_bind::HEAP_BINDING)
                            .descriptor_type(ty)
                            .descriptor_count(HEAP_SLOTS)
                            .stage_flags(vk::ShaderStageFlags::ALL)
                    })
                    .into_iter()
                    .collect();
                // (the static sampler sets: sampler `n` at binding `n`)
                if set >= 8 {
                    bindings.extend((0..64).map(|n| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(n)
                            .descriptor_type(vk::DescriptorType::SAMPLER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::ALL)
                    }));
                }
                let flags = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND; bindings.len()];
                let mut flag_info =
                    vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
                let info = vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&bindings)
                    .push_next(&mut flag_info);
                layouts.push(
                    device
                        .create_descriptor_set_layout(&info, None)
                        .map_err(err("set layout"))?,
                );
            }
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::ALL)
                .offset(0)
                .size(larp_bind::PUSH_BYTES)];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .map_err(err("pipeline layout"))?;
            let memory = instance.get_physical_device_memory_properties(pick);
            eprintln!(
                "SPIR-V GPU tests on {name} (subgroups {}..{})",
                subgroups.0, subgroups.1
            );
            Ok(Gpu {
                _entry: entry,
                instance,
                device,
                physical: pick,
                queue,
                family,
                memory,
                pool,
                layouts,
                layout,
                name,
                subgroups,
                meshes,
            })
        }
    }

    /// A buffer holding `words`, host-visible, with a device address.
    pub fn buffer(&self, words: &[u32]) -> Buffer {
        let d = &self.device;
        let bytes = (words.len().max(1) * 4) as u64;
        // SAFETY: valid descriptions; the memory is mapped once, for good.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(bytes).usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    ),
                    None,
                )
                .expect("buffer");
            let req = d.get_buffer_memory_requirements(buffer);
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..self.memory.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits >> i & 1 != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(wanted)
                })
                .expect("host-visible memory");
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty)
                        .push_next(&mut flags),
                    None,
                )
                .expect("memory");
            d.bind_buffer_memory(buffer, memory, 0).expect("bind");
            let ptr = d
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .expect("map") as *mut u32;
            std::ptr::copy_nonoverlapping(words.as_ptr(), ptr, words.len());
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Buffer {
                buffer,
                memory,
                words: words.len(),
                address,
                ptr,
            }
        }
    }

    /// The words of `b` now.
    pub fn read(&self, b: &Buffer) -> Vec<u32> {
        // SAFETY: the mapping covers `words` dwords and no run is in flight.
        unsafe { std::slice::from_raw_parts(b.ptr, b.words).to_vec() }
    }

    /// Frees `b`.
    pub fn free(&self, b: Buffer) {
        // SAFETY: no run is in flight; the buffer is the stand's own.
        unsafe {
            self.device.unmap_memory(b.memory);
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// Makes a compute pipeline of module `words` (local size `local_x`
    /// wide, needing subgroups of `wave` if any) and throws it away: whether
    /// the driver takes it.
    pub fn compute_pipeline(
        &self,
        words: &[u32],
        local_x: u32,
        wave: Option<u32>,
    ) -> Result<(), String> {
        let (module, pipeline) = self.make_compute(words, local_x, wave)?;
        // SAFETY: made just now and used by nothing.
        unsafe {
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_shader_module(module, None);
        }
        Ok(())
    }

    /// Makes a mesh pipeline of module `words` alone (rasterization
    /// discarded: no pixel stage needed) and throws it away: whether the
    /// driver takes it.
    pub fn mesh_pipeline(&self, words: &[u32]) -> Result<(), String> {
        let d = &self.device;
        // SAFETY: valid descriptions; what is made is destroyed.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                .map_err(|e| format!("shader module: {e:?}"))?;
            let stages = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::MESH_EXT)
                .module(module)
                .name(c"main")];
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .rasterizer_discard_enable(true)
                .line_width(1.0);
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .rasterization_state(&raster)
                .layout(self.layout)
                .push_next(&mut rendering);
            let made = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            match made {
                Ok(p) => {
                    d.destroy_pipeline(p[0], None);
                    Ok(())
                }
                Err((_, e)) => Err(format!("mesh pipeline: {e:?}")),
            }
        }
    }

    /// The module and the compute pipeline of [`Self::compute_pipeline`].
    fn make_compute(
        &self,
        words: &[u32],
        local_x: u32,
        wave: Option<u32>,
    ) -> Result<(vk::ShaderModule, vk::Pipeline), String> {
        let d = &self.device;
        // SAFETY: valid descriptions; on failure what was made is destroyed.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                .map_err(|e| format!("shader module: {e:?}"))?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if let Some(w) = wave {
                if w < self.subgroups.0 || w > self.subgroups.1 {
                    d.destroy_shader_module(module, None);
                    return Err(format!("subgroups of {w} lanes are not this device's"));
                }
                size.required_subgroup_size = w;
                stage = stage.push_next(&mut size);
                if local_x.is_multiple_of(w) {
                    stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
            }
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout);
            match d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) {
                Ok(p) => Ok((module, p[0])),
                Err((_, e)) => {
                    d.destroy_shader_module(module, None);
                    Err(format!("compute pipeline: {e:?}"))
                }
            }
        }
    }

    /// Runs compute module `words` (local size `local_x` wide, needing
    /// subgroups of `wave` if any) over `groups` groups with `bind`, and
    /// waits for it.
    pub fn run(
        &self,
        words: &[u32],
        local_x: u32,
        wave: Option<u32>,
        groups: [u32; 3],
        bind: &Bindings,
    ) -> Result<(), String> {
        let d = &self.device;
        let err = |what: &'static str| move |e: vk::Result| format!("{what}: {e:?}");
        let (module, pipeline) = self.make_compute(words, local_x, wave)?;
        // SAFETY: every object made here is destroyed before returning,
        // after the queue is idle.
        unsafe {
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(HEAP_SLOTS)];
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(self.layouts.len() as u32)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(err("descriptor pool"))?;
            let set5 = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&self.layouts[5..6]),
                )
                .map_err(err("descriptor set"))?[0];
            let infos: Vec<vk::DescriptorBufferInfo> = bind
                .storage
                .iter()
                .map(|b| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b.buffer)
                        .range(vk::WHOLE_SIZE)
                })
                .collect();
            if !infos.is_empty() {
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set5)
                    .dst_binding(larp_bind::HEAP_BINDING)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos);
                d.update_descriptor_sets(&[write], &[]);
            }
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(err("command buffer"))?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(err("begin"))?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                5,
                &[set5],
                &[],
            );
            if !bind.push.is_empty() {
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL, 0, &bind.push);
            }
            d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            d.end_command_buffer(cmd).map_err(err("end"))?;
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(err("fence"))?;
            let cmds = [cmd];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
            .map_err(err("submit"))?;
            let waited =
                d.wait_for_fences(&[fence], true, Duration::from_secs(10).as_nanos() as u64);
            let _ = d.device_wait_idle();
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cmds);
            d.destroy_descriptor_pool(pool, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_shader_module(module, None);
            waited.map_err(err("the run"))?;
        }
        Ok(())
    }
}

/// The push constants for a stage's root arguments: `args` laid out by
/// `larp_bind::block`, each argument's value from `values` (constants:
/// their dwords; an address; a table's heap index).
pub fn push_constants(
    stage: larp_bind::Stage,
    args: &[larp_bind::Arg],
    values: &[Value],
) -> Vec<u8> {
    let block = larp_bind::block(stage, args);
    assert!(!block.indirect, "an indirect block in the stand");
    let mut bytes = vec![0u8; (block.push_offset + block.size) as usize];
    for ((arg, &at), value) in args.iter().zip(&block.offsets).zip(values) {
        let at = (block.push_offset + at) as usize;
        match (arg, value) {
            (larp_bind::Arg::Constants(n), Value::Dwords(d)) => {
                for (k, w) in d.iter().take(*n as usize).enumerate() {
                    bytes[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
            (larp_bind::Arg::Address, Value::Address(a)) => {
                bytes[at..at + 8].copy_from_slice(&a.to_le_bytes());
            }
            (larp_bind::Arg::Table, Value::Index(i)) => {
                bytes[at..at + 4].copy_from_slice(&i.to_le_bytes());
            }
            (arg, value) => panic!("{arg:?} given {value:?}"),
        }
    }
    bytes
}

/// The value of one root argument.
#[derive(Clone, Debug)]
pub enum Value {
    Dwords(Vec<u32>),
    Address(u64),
    Index(u32),
}
