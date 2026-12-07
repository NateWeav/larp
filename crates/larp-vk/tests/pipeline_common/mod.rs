//! What the pipeline tests share: the device (with the validation layer
//! where it is installed), test shaders compiled from WGSL, offscreen
//! drawing and reading back, and a small view heap in either descriptor
//! mode.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_vk::ash::vk;
use larp_vk::pipeline::{DescriptorMode, Engine, HeapCapacity, PipelineLayout};
use larp_vk::{Device, Instance};

/// A device to test on, `None` (said on stderr) where this machine has
/// none.
pub struct Gpu {
    pub device: Arc<Device>,
    pub validation: bool,
    errors_before: u64,
}

pub fn gpu() -> Option<Gpu> {
    gpu_with(true)
}

/// A device without the validation layer, for measurements.
pub fn gpu_plain() -> Option<Gpu> {
    gpu_with(false)
}

fn gpu_with(validate: bool) -> Option<Gpu> {
    let tried = if validate {
        Instance::new(true)
    } else {
        Err(anyhow::anyhow!("not asked for"))
    };
    let (instance, validation) = match tried {
        Ok(i) => (i, true),
        Err(e) => {
            eprintln!("validation layer not used: {e:#}");
            match Instance::new(false) {
                Ok(i) => (i, false),
                Err(e) => {
                    eprintln!("skipped: {e:#}");
                    return None;
                }
            }
        }
    };
    let instance = Arc::new(instance);
    let adapter = match instance.default_adapter() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: {e:#}");
            return None;
        }
    };
    let device = Device::new(instance, adapter).expect("the default adapter makes a device");
    Some(Gpu {
        device,
        validation,
        errors_before: larp_vk::instance::validation_errors(),
    })
}

impl Gpu {
    pub fn raw(&self) -> &larp_vk::ash::Device {
        self.device.raw()
    }

    /// Fails where the validation layer reported an error since this
    /// device was made. Tests of one binary run at once and share the
    /// count, so an error is anyone's; the log says whose.
    pub fn assert_valid(&self) {
        if self.validation {
            let now = larp_vk::instance::validation_errors();
            assert_eq!(
                now, self.errors_before,
                "the validation layer reported errors"
            );
        }
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
        let instance = self.device.instance().raw();
        // SAFETY: the device's physical device.
        let props =
            unsafe { instance.get_physical_device_memory_properties(self.device.adapter.physical) };
        (0..props.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .expect("a memory type")
    }
}

/// A test's scratch folder under the target folder, removed at the end.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(tag: &str) -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "larp-vk-{tag}-{}-{}",
                std::process::id(),
                MADE.fetch_add(1, Relaxed)
            ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// SPIR-V of a WGSL module with one entry point, named `main`.
pub fn wgsl(src: &str) -> Vec<u32> {
    let module =
        naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}"));
    let options = naga::back::spv::Options {
        lang_version: (1, 6),
        // Vulkan's coordinates as they are: no flip of y.
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("{e:?}"));
    strip_workgroup_layout(words)
}

/// SPIR-V of a WGSL module whose push constant block is moved `by` bytes:
/// WGSL cannot place a block's first member past offset 0, and the pixel
/// stage's block starts at 128 ([`larp_bind::Stage::push`]), as the
/// emitter writes it.
pub fn wgsl_push_at(src: &str, by: u32) -> Vec<u32> {
    let mut words = wgsl(src);
    let mut at = 5;
    let mut pointee = std::collections::HashMap::new();
    let mut block = None;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        let i = &words[at..at + n];
        match i[0] & 0xffff {
            32 => {
                pointee.insert(i[1], i[3]);
            }
            // OpVariable %ptr %id PushConstant
            59 if i[3] == 9 => block = Some(pointee[&i[1]]),
            _ => {}
        }
        at += n;
    }
    let block = block.expect("a push constant block");
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 72 && words[at + 1] == block && words[at + 3] == 35 {
            words[at + 4] += by;
        }
        at += n;
    }
    words
}

/// Removes the explicit layout (`Offset`, `ArrayStride`) naga writes on
/// the types of workgroup variables (its mesh shader output), which
/// SPIR-V does not allow there ("the Workgroup storage class has an
/// explicit layout from the Offset decoration").
fn strip_workgroup_layout(words: Vec<u32>) -> Vec<u32> {
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        insts.push(&words[at..at + n]);
        at += n;
    }
    let mut pointee = std::collections::HashMap::new();
    let mut members: std::collections::HashMap<u32, Vec<u32>> = Default::default();
    let mut roots = Vec::new();
    for i in &insts {
        match i[0] & 0xffff {
            // OpTypePointer %id Workgroup %type
            32 => {
                pointee.insert(i[1], (i[2], i[3]));
            }
            // OpTypeStruct, OpTypeArray, OpTypeRuntimeArray
            30 => {
                members.insert(i[1], i[2..].to_vec());
            }
            28 | 29 => {
                members.insert(i[1], vec![i[2]]);
            }
            // OpVariable %ptr %id Workgroup
            59 if i[3] == 4 => roots.push(pointee[&i[1]].1),
            _ => {}
        }
    }
    let mut reach = std::collections::HashSet::new();
    while let Some(t) = roots.pop() {
        if reach.insert(t) {
            roots.extend(members.get(&t).cloned().unwrap_or_default());
        }
    }
    let mut out = words[..5].to_vec();
    for i in insts {
        let op = i[0] & 0xffff;
        let drop = (op == 72 && reach.contains(&i[1]) && i[3] == 35)
            || (op == 71 && reach.contains(&i[1]) && i[2] == 6);
        if !drop {
            out.extend_from_slice(i);
        }
    }
    out
}

/// A buffer in host-visible, coherent memory, mapped, with its device
/// address.
pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: u64,
    pub address: u64,
    device: Arc<Device>,
}

impl Buf {
    pub fn new(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags) -> Self {
        let raw = gpu.raw();
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: plain creations and a mapping of a host-visible block.
        unsafe {
            let buffer = raw.create_buffer(&info, None).unwrap();
            let req = raw.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(gpu.memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ))
                .push_next(&mut flags);
            let memory = raw.allocate_memory(&alloc, None).unwrap();
            raw.bind_buffer_memory(buffer, memory, 0).unwrap();
            let ptr = raw
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast();
            std::ptr::write_bytes(ptr, 0, size as usize);
            let address = raw
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Self {
                buffer,
                memory,
                ptr,
                size,
                address,
                device: gpu.device.clone(),
            }
        }
    }

    pub fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.size as usize);
        // SAFETY: inside the mapped block.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at), bytes.len()) };
    }

    pub fn read(&self) -> Vec<u8> {
        // SAFETY: the mapped block, read after the device is done with it.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size as usize).to_vec() }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: the tests wait for the device before dropping.
        unsafe {
            self.device.raw().destroy_buffer(self.buffer, None);
            self.device.raw().free_memory(self.memory, None);
        }
    }
}

/// An image in device memory with a view of all of it.
pub struct Img {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    device: Arc<Device>,
}

impl Img {
    pub fn new(
        gpu: &Gpu,
        format: vk::Format,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        samples: vk::SampleCountFlags,
    ) -> Self {
        let raw = gpu.raw();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        // SAFETY: plain creations.
        unsafe {
            let image = raw.create_image(&info, None).unwrap();
            let req = raw.get_image_memory_requirements(image);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(
                    gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                );
            let memory = raw.allocate_memory(&alloc, None).unwrap();
            raw.bind_image_memory(image, memory, 0).unwrap();
            let view = raw
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range(aspect)),
                    None,
                )
                .unwrap();
            Self {
                image,
                view,
                memory,
                format,
                extent,
                device: gpu.device.clone(),
            }
        }
    }
}

impl Drop for Img {
    fn drop(&mut self) {
        // SAFETY: the tests wait for the device before dropping.
        unsafe {
            self.device.raw().destroy_image_view(self.view, None);
            self.device.raw().destroy_image(self.image, None);
            self.device.raw().free_memory(self.memory, None);
        }
    }
}

pub fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Records `record` into a command buffer, submits it and waits.
pub fn submit(gpu: &Gpu, record: impl FnOnce(vk::CommandBuffer)) {
    let raw = gpu.raw();
    // SAFETY: a pool, buffer and fence of this call alone; the queue is
    // taken through the device.
    unsafe {
        let pool = raw
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.device.queue_family),
                None,
            )
            .unwrap();
        let cmd = raw
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        raw.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        record(cmd);
        raw.end_command_buffer(cmd).unwrap();
        let fence = raw
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        gpu.device
            .with_queue(|q| raw.queue_submit(q, &[submit], fence))
            .unwrap();
        raw.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        raw.destroy_fence(fence, None);
        raw.destroy_command_pool(pool, None);
    }
}

pub fn barrier(
    gpu: &Gpu,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(range(aspect))];
    // SAFETY: a recording command buffer of the test.
    unsafe {
        gpu.raw().cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        )
    };
}

pub const SIZE: vk::Extent2D = vk::Extent2D {
    width: 32,
    height: 32,
};

/// Draws into a cleared `SIZE` colour target of `color` (black, alpha 0)
/// and a depth target of `depth` (cleared to 1) where it is not
/// `UNDEFINED`; `record` binds and draws inside the rendering scope.
/// Returns the colour target's pixels as RGBA floats, row by row.
pub fn draw(
    gpu: &Gpu,
    color: vk::Format,
    depth: vk::Format,
    record: impl FnOnce(vk::CommandBuffer),
) -> Vec<[f32; 4]> {
    let target = Img::new(
        gpu,
        color,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
        vk::SampleCountFlags::TYPE_1,
    );
    let depth_target = (depth != vk::Format::UNDEFINED).then(|| {
        Img::new(
            gpu,
            depth,
            SIZE,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            vk::SampleCountFlags::TYPE_1,
        )
    });
    let texel = texel_size(color);
    let readback = Buf::new(
        gpu,
        (SIZE.width * SIZE.height) as u64 * texel,
        vk::BufferUsageFlags::TRANSFER_DST,
    );
    let raw = gpu.raw();
    submit(gpu, |cmd| {
        barrier(
            gpu,
            cmd,
            target.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        if let Some(d) = &depth_target {
            barrier(
                gpu,
                cmd,
                d.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            );
        }
        let colors = [vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            })];
        let depth_info = depth_target.as_ref().map(|d| {
            vk::RenderingAttachmentInfo::default()
                .image_view(d.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                })
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: SIZE,
            })
            .layer_count(1)
            .color_attachments(&colors);
        if let Some(d) = &depth_info {
            info = info.depth_attachment(d);
        }
        // SAFETY: a recording command buffer; everything drawn with lives
        // until `submit` returns.
        unsafe {
            raw.cmd_begin_rendering(cmd, &info);
            record(cmd);
            raw.cmd_end_rendering(cmd);
        }
        barrier(
            gpu,
            cmd,
            target.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: SIZE.width,
                height: SIZE.height,
                depth: 1,
            });
        // SAFETY: as above.
        unsafe {
            raw.cmd_copy_image_to_buffer(
                cmd,
                target.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[region],
            )
        };
    });
    decode(color, &readback.read())
}

fn texel_size(format: vk::Format) -> u64 {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => 4,
        vk::Format::R16G16B16A16_SFLOAT => 8,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        f => panic!("no test readback of {}", f.as_raw()),
    }
}

fn decode(format: vk::Format, bytes: &[u8]) -> Vec<[f32; 4]> {
    match format {
        vk::Format::R8G8B8A8_UNORM => bytes
            .chunks_exact(4)
            .map(|c| {
                c.iter()
                    .map(|&b| b as f32 / 255.0)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect(),
        vk::Format::R16G16B16A16_SFLOAT => bytes
            .chunks_exact(8)
            .map(|c| std::array::from_fn(|i| half(u16::from_le_bytes([c[2 * i], c[2 * i + 1]]))))
            .collect(),
        vk::Format::R32G32B32A32_SFLOAT => bytes
            .chunks_exact(16)
            .map(|c| {
                std::array::from_fn(|i| f32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
            })
            .collect(),
        f => panic!("no test readback of {}", f.as_raw()),
    }
}

fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as f32;
    sign * match exp {
        0 => frac * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + frac / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// The pixel at `(x, y)` of a `SIZE` picture.
pub fn at(pixels: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
    pixels[(y * SIZE.width + x) as usize]
}

/// Whether two colours are equal within what an 8-bit target rounds.
pub fn near(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1.5 / 255.0)
}

/// A whole-target viewport and scissor.
pub fn viewport() -> ([vk::Viewport; 1], [vk::Rect2D; 1]) {
    (
        [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: SIZE.width as f32,
            height: SIZE.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
        [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: SIZE,
        }],
    )
}

/// A small engine heap capacity: the tests' heaps are made in full.
pub const HEAP: HeapCapacity = HeapCapacity {
    views: 256,
    samplers: 16,
};

/// The view heap and sampler heap of a test, in the engine's descriptor
/// mode.
pub struct TestHeap {
    mode: DescriptorMode,
    views: Option<Buf>,
    samplers: Option<Buf>,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    device: Arc<Device>,
}

impl TestHeap {
    pub fn new(gpu: &Gpu, engine: &Engine) -> Self {
        let heaps = engine.heaps();
        let raw = gpu.raw();
        match heaps.mode {
            DescriptorMode::Buffer => {
                let (v, s) = heaps.buffer_sizes();
                Self {
                    mode: heaps.mode,
                    views: Some(Buf::new(
                        gpu,
                        v,
                        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                    )),
                    samplers: Some(Buf::new(
                        gpu,
                        s,
                        vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                    )),
                    pool: vk::DescriptorPool::null(),
                    sets: Vec::new(),
                    device: gpu.device.clone(),
                }
            }
            DescriptorMode::Classic => {
                let n = heaps.capacity.views;
                let mut sizes: Vec<vk::DescriptorPoolSize> = larp_bind::HeapKind::ALL
                    .iter()
                    .map(|&k| vk::DescriptorPoolSize {
                        ty: larp_vk::pipeline::layout::descriptor_type(k),
                        descriptor_count: n,
                    })
                    .collect();
                sizes.push(vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: heaps.capacity.samplers,
                });
                // SAFETY: plain creations on the test's device.
                unsafe {
                    let pool = raw
                        .create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                                .max_sets(8)
                                .pool_sizes(&sizes),
                            None,
                        )
                        .unwrap();
                    let sets = raw
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(pool)
                                .set_layouts(&heaps.set_layouts),
                        )
                        .unwrap();
                    Self {
                        mode: heaps.mode,
                        views: None,
                        samplers: None,
                        pool,
                        sets,
                        device: gpu.device.clone(),
                    }
                }
            }
        }
    }

    fn put<'a>(
        &self,
        engine: &Engine,
        kind: larp_bind::HeapKind,
        slot: u32,
        get: vk::DescriptorDataEXT<'_>,
        write: impl FnOnce(vk::WriteDescriptorSet<'a>) -> vk::WriteDescriptorSet<'a>,
    ) {
        let heaps = engine.heaps();
        let ty = larp_vk::pipeline::layout::descriptor_type(kind);
        match self.mode {
            DescriptorMode::Buffer => {
                let size = heaps.kind_sizes[kind as usize] as usize;
                let mut bytes = vec![0u8; size];
                let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(get);
                // SAFETY: the engine's device and a descriptor of its kind.
                unsafe {
                    engine
                        .descriptor_buffer()
                        .unwrap()
                        .get_descriptor(&info, &mut bytes)
                };
                self.views
                    .as_ref()
                    .unwrap()
                    .write((slot as u64 * heaps.view_stride) as usize, &bytes);
            }
            DescriptorMode::Classic => {
                let w = write(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.sets[kind.set() as usize])
                        .dst_binding(larp_bind::HEAP_BINDING)
                        .dst_array_element(slot)
                        .descriptor_type(ty),
                );
                // SAFETY: a set of this heap, updated before it is used.
                unsafe { self.device.raw().update_descriptor_sets(&[w], &[]) };
            }
        }
    }

    pub fn put_storage_buffer(&self, engine: &Engine, slot: u32, buf: &Buf) {
        let addr = vk::DescriptorAddressInfoEXT::default()
            .address(buf.address)
            .range(buf.size);
        let info = [vk::DescriptorBufferInfo {
            buffer: buf.buffer,
            offset: 0,
            range: buf.size,
        }];
        self.put(
            engine,
            larp_bind::HeapKind::StorageBuffer,
            slot,
            vk::DescriptorDataEXT {
                p_storage_buffer: &addr,
            },
            |w| w.buffer_info(&info),
        );
    }

    pub fn put_sampled_image(&self, engine: &Engine, slot: u32, view: vk::ImageView) {
        let image = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let infos = [image];
        self.put(
            engine,
            larp_bind::HeapKind::SampledImage,
            slot,
            vk::DescriptorDataEXT {
                p_sampled_image: &image,
            },
            |w| w.image_info(&infos),
        );
    }

    /// Binds the heaps and `layout`'s immediate samplers on `cmd`.
    ///
    /// # Safety
    /// `cmd` is recording on the engine's device.
    pub unsafe fn bind(&self, engine: &Engine, cmd: vk::CommandBuffer, layout: &PipelineLayout) {
        // SAFETY: the caller's word.
        unsafe {
            match self.mode {
                DescriptorMode::Buffer => {
                    let views = self.views.as_ref().unwrap();
                    let samplers = self.samplers.as_ref().unwrap();
                    let infos = [
                        vk::DescriptorBufferBindingInfoEXT::default()
                            .address(views.address)
                            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                        vk::DescriptorBufferBindingInfoEXT::default()
                            .address(samplers.address)
                            .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                    ];
                    let dbuf = engine.descriptor_buffer().unwrap();
                    dbuf.cmd_bind_descriptor_buffers(cmd, &infos);
                    engine
                        .set_heap_offsets(cmd, layout, (0, 0), (1, 0), Some((0, 0)))
                        .unwrap();
                }
                DescriptorMode::Classic => {
                    self.device.raw().cmd_bind_descriptor_sets(
                        cmd,
                        layout.bind_point,
                        layout.raw,
                        0,
                        &self.sets,
                        &[],
                    );
                }
            }
            layout.bind_static_samplers(cmd, engine.descriptor_buffer());
        }
    }
}

impl Drop for TestHeap {
    fn drop(&mut self) {
        if self.pool != vk::DescriptorPool::null() {
            // SAFETY: the tests wait for the device before dropping.
            unsafe { self.device.raw().destroy_descriptor_pool(self.pool, None) };
        }
    }
}
