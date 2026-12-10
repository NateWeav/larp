//! Depth between `D24_UNORM` and `D32_SFLOAT`, for a `D24_UNORM_S8_UINT`
//! texture whose image is `D32_SFLOAT_S8_UINT` ([`crate::d3d12::texture`]'s
//! stand-in, where the driver lacks `D24_UNORM_S8_UINT`, as AMD's do).
//!
//! D3D12 copies the depth plane of `D24_UNORM_S8_UINT` through a buffer as
//! 4 bytes a texel, the 24-bit integer in the low bits
//! (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT` of `R32_TYPELESS`); the stand-in's
//! depth aspect is copied as a 32-bit float (`VkBufferImageCopy`,
//! "Depth/stencil formats"). A copy of it goes through a scratch buffer of
//! the list's: the title's bytes copied in, converted in place by a compute
//! shader, copied on; and the other way round. The shader is assembled
//! here, word by word ([`spirv`]), and reads the scratch buffer by its
//! device address (a push constant), so it needs no descriptors.
//!
//! The conversions are D3D12's: a 24-bit integer `v` is the depth
//! `v / (2^24 - 1)`, and a depth `d` is `round(clamp(d, 0, 1) * (2^24 - 1))`
//! rounded to even, which gives every integer back after the float (checked
//! for all 2^24). Vulkan rounds a division within 2.5 ULP, which loses the
//! last bit, so the quotient is made exactly: `v / (2^24 - 1)` is
//! `v * (2^24 + 1) / (2^48 - 1)`, and `v * (2^24 + 1)` as a 64-bit integer
//! converted to a float (correctly rounded, as Vulkan rounds conversions)
//! then scaled by `2^-48` (exact) is it, correctly rounded. (`floor(x +
//! 0.5)` in 32-bit floats does not round-trip either: the half rounds.)
//!
//! Lists on a queue family that runs no compute (the copy queue) cannot
//! convert: such a copy is made unconverted and said at error level.

use std::sync::Arc;

use ash::vk;

use crate::d3d12::core::Core;
use crate::d3d12::memory::{Kind, Memory};
use crate::d3d12::resource::Resource;
use crate::d3d12::texture::{Image, Shared};

/// The conversion's compute pipeline.
pub struct Converter {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Converter {
    fn new(core: &Core) -> Option<Self> {
        let device = core.vk.raw();
        let code = spirv();
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: a live device; the code is a whole SPIR-V module.
        let module = unsafe { device.create_shader_module(&info, None) }.ok()?;
        let range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 16,
        }];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
        // SAFETY: a plain creation.
        let layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(_) => {
                // SAFETY: made above, used by nothing.
                unsafe { device.destroy_shader_module(module, None) };
                return None;
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: a live device; the module and layout match.
        let made =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        // SAFETY: the module is not needed once the pipeline is made.
        unsafe { device.destroy_shader_module(module, None) };
        match made {
            Ok(p) => Some(Self {
                layout,
                pipeline: p[0],
            }),
            Err(_) => {
                // SAFETY: made above, used by nothing.
                unsafe { device.destroy_pipeline_layout(layout, None) };
                None
            }
        }
    }

    pub fn destroy(self, device: &ash::Device) {
        // SAFETY: the device's last work is done (the caller retires it).
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Scratch buffers are made in multiples of this.
const SCRATCH_STEP: u64 = 64 << 10;
/// The most bytes of scratch buffers [`ScratchPool`] keeps unused; one
/// given back past it is freed. Copies between textures take at most
/// [`crate::d3d12::texwork::SCRATCH_BAND`] a list and a list holds its
/// buffer until its next reset (about 100 ms): in a scene change some 270
/// copies a second went through buffers, 25 or so lists' worth out at
/// once, and with 8 MiB kept nearly every one was allocated and freed
/// again (13,500 allocations in 200 s, up to 107 ms each on the recording
/// thread).
pub(crate) const SCRATCH_KEPT: u64 = 64 << 20;
/// A buffer kept this long unused is freed at the next one given back:
/// what a burst of copies left kept goes again once they are over, so the
/// pool holds about what the copies of the last moments needed.
const SCRATCH_IDLE: std::time::Duration = std::time::Duration::from_secs(2);

/// A scratch buffer and its memory, bound and addressed.
pub(crate) struct Kept {
    pub(crate) buffer: vk::Buffer,
    memory: Memory,
    address: u64,
}

impl Kept {
    fn size(&self) -> u64 {
        self.memory.size
    }

    /// Destroys the buffer and frees its memory.
    ///
    /// # Safety
    /// Nothing submitted uses either any more.
    unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: the caller's word; the buffer goes before its memory.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory.raw, None);
        }
    }
}

/// The scratch buffers no list holds any more and nothing submitted
/// uses, for the next copy through one: copies between depth and colour
/// textures come every frame from several lists, and a buffer made and
/// freed for each costs an allocation of the card's memory on the
/// recording thread and a free on the watcher (each some hundreds of
/// microseconds). At most [`SCRATCH_KEPT`] bytes are kept, none unused
/// for longer than [`SCRATCH_IDLE`] once another is given back.
#[derive(Default)]
pub struct ScratchPool {
    /// With when each was given back, oldest first.
    idle: std::sync::Mutex<Vec<(Kept, std::time::Instant)>>,
}

impl ScratchPool {
    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<(Kept, std::time::Instant)>> {
        self.idle.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The smallest kept buffer of at least `size` bytes and at most twice
    /// that, if any.
    fn take(&self, size: u64) -> Option<Kept> {
        let mut idle = self.idle();
        let best = idle
            .iter()
            .enumerate()
            .filter(|(_, (k, _))| k.size() >= size && k.size() <= size.saturating_mul(2))
            .min_by_key(|(_, (k, _))| k.size())
            .map(|(i, _)| i)?;
        // In order: the oldest stay first.
        Some(idle.remove(best).0)
    }

    /// Keeps `kept` for a later copy, given back at `now`; frees the
    /// buffers kept unused longer than [`SCRATCH_IDLE`], and `kept` itself
    /// past [`SCRATCH_KEPT`].
    ///
    /// # Safety
    /// Nothing submitted uses `kept` any more.
    unsafe fn put(&self, device: &ash::Device, kept: Kept, now: std::time::Instant) {
        let mut idle = self.idle();
        let stale = idle
            .iter()
            .take_while(|(_, at)| now.saturating_duration_since(*at) > SCRATCH_IDLE)
            .count();
        let mut gone: Vec<Kept> = idle.drain(..stale).map(|(k, _)| k).collect();
        let held: u64 = idle.iter().map(|(k, _)| k.size()).sum();
        if held + kept.size() <= SCRATCH_KEPT {
            idle.push((kept, now));
        } else {
            gone.push(kept);
        }
        drop(idle);
        for kept in gone {
            // SAFETY: the caller's word; those kept were given back so.
            unsafe { kept.destroy(device) };
        }
    }

    /// The bytes and buffers kept.
    #[cfg(test)]
    pub(crate) fn held(&self) -> (u64, usize) {
        let idle = self.idle();
        (idle.iter().map(|(k, _)| k.size()).sum(), idle.len())
    }

    /// Frees every buffer kept.
    ///
    /// # Safety
    /// The device is idle.
    pub(crate) unsafe fn clear(&self, device: &ash::Device) {
        for (kept, _) in std::mem::take(&mut *self.idle()) {
            // SAFETY: the caller's word.
            unsafe { kept.destroy(device) };
        }
    }
}

/// A list's scratch buffer, given back to the device's [`ScratchPool`]
/// once nothing submitted uses it.
pub struct Scratch {
    core: Arc<Core>,
    kept: Option<Kept>,
}

impl Scratch {
    pub(crate) fn new(core: &Arc<Core>, size: u64) -> Option<Self> {
        let size = size.max(1).next_multiple_of(SCRATCH_STEP);
        let kept = match core.scratch.take(size) {
            Some(k) => k,
            None => Self::make(core, size)?,
        };
        Some(Self {
            core: core.clone(),
            kept: Some(kept),
        })
    }

    fn make(core: &Core, size: u64) -> Option<Kept> {
        let (buffer, needs) = core.make_buffer(size, false).ok()?;
        let device = core.vk.raw();
        let memory = match core.allocate(needs.size, Kind::Card, needs.memory_type_bits, false) {
            Ok(m) => m.tagged(crate::d3d12::memory::live::What::Scratch),
            Err(_) => {
                // SAFETY: just made, never used.
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        // SAFETY: memory of a type the buffer takes, at 0.
        if unsafe { device.bind_buffer_memory(buffer, memory.raw, 0) }.is_err() {
            // SAFETY: just made, never used.
            unsafe { device.destroy_buffer(buffer, None) };
            core.free(memory, ());
            return None;
        }
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: a buffer made for device addresses, bound to memory.
        let address = unsafe { device.get_buffer_device_address(&info) };
        Some(Kept {
            buffer,
            memory,
            address,
        })
    }

    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.kept.as_ref().map_or(vk::Buffer::null(), |k| k.buffer)
    }

    /// The buffer's bytes.
    pub(crate) fn size(&self) -> u64 {
        self.kept.as_ref().map_or(0, Kept::size)
    }

    fn address(&self) -> u64 {
        self.kept.as_ref().map_or(0, |k| k.address)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let Some(kept) = self.kept.take() else { return };
        let pool = self.core.scratch.clone();
        self.core.retire(move |device| {
            // SAFETY: nothing submitted uses it any more.
            unsafe { pool.put(device, kept, std::time::Instant::now()) };
        });
    }
}

/// A barrier from `src` work to `dst` work, all their writes and reads.
fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    src: vk::PipelineStageFlags2,
    dst: vk::PipelineStageFlags2,
) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(dst)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: recording.
    unsafe {
        device.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&b))
    };
}

/// The bytes a region covers in its buffer, from its offset.
fn span(r: &vk::BufferImageCopy) -> (u64, u64, u64, u64) {
    let row = u64::from(if r.buffer_row_length == 0 {
        r.image_extent.width
    } else {
        r.buffer_row_length
    }) * 4;
    let slice = u64::from(if r.buffer_image_height == 0 {
        r.image_extent.height
    } else {
        r.buffer_image_height
    }) * row;
    let end = r.buffer_offset
        + u64::from(r.image_extent.depth - 1) * slice
        + u64::from(r.image_extent.height - 1) * row
        + u64::from(r.image_extent.width) * 4;
    (r.buffer_offset, end, row, slice)
}

/// A copy of the depth plane between `buffer` and a stand-in `image` in
/// `layout`, converted on the way (the module's notes). `graphics`: the
/// list's family runs compute. `scratch` keeps the buffer it goes
/// through until the list is reset.
#[allow(clippy::too_many_arguments)]
pub fn copy(
    shared: &Shared,
    device: &ash::Device,
    command: vk::CommandBuffer,
    graphics: bool,
    image: &Image,
    layout: vk::ImageLayout,
    buffer: &Resource,
    regions: &[vk::BufferImageCopy],
    to_image: bool,
    scratch: &mut Vec<Scratch>,
) {
    let raw = |device: &ash::Device| {
        // SAFETY: recording; the buffer and image are live, the regions
        // inside both, the image in `layout`.
        unsafe {
            if to_image {
                device.cmd_copy_buffer_to_image(command, buffer.buffer, image.raw, layout, regions)
            } else {
                device.cmd_copy_image_to_buffer(command, image.raw, layout, buffer.buffer, regions)
            }
        }
    };
    let converter = shared
        .d24_convert
        .get_or_init(|| Converter::new(&shared.core));
    let start = regions.iter().map(|r| span(r).0).min().unwrap_or(0);
    let end = regions.iter().map(|r| span(r).1).max().unwrap_or(0);
    let made = (graphics && end > start)
        .then_some(converter.as_ref())
        .flatten()
        .and_then(|c| {
            Scratch::new(&shared.core, (end - start).next_multiple_of(4)).map(|s| (c, s))
        });
    let Some((c, s)) = made else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                "d3d12 on vulkan: a D24 depth copy not converted (a copy queue, or no scratch \
                 buffer or converter): its depth is the stand-in's floats (said once)"
            )
        });
        return raw(device);
    };
    let shifted: Vec<vk::BufferImageCopy> = regions
        .iter()
        .map(|r| vk::BufferImageCopy {
            buffer_offset: r.buffer_offset - start,
            ..*r
        })
        .collect();
    let words = ((end - start) / 4) as u32;
    let convert = |mode: u32| {
        let mut push = [0u8; 16];
        push[..8].copy_from_slice(&s.address().to_le_bytes());
        push[8..12].copy_from_slice(&words.to_le_bytes());
        push[12..].copy_from_slice(&mode.to_le_bytes());
        // SAFETY: recording outside a rendering scope; the pipeline and
        // its layout are live; the scratch buffer holds `words` words.
        unsafe {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, c.pipeline);
            device.cmd_push_constants(command, c.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            device.cmd_dispatch(command, words.div_ceil(64), 1, 1);
        }
    };
    let (copy, compute) = (
        vk::PipelineStageFlags2::ALL_TRANSFER,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
    );
    if to_image {
        let whole = [vk::BufferCopy {
            src_offset: start,
            dst_offset: 0,
            size: end - start,
        }];
        // SAFETY: recording; both buffers live, the range inside both.
        unsafe { device.cmd_copy_buffer(command, buffer.buffer, s.buffer(), &whole) };
        barrier(device, command, copy, compute);
        convert(0);
        barrier(device, command, compute, copy);
        // SAFETY: as `raw`, from the scratch buffer.
        unsafe {
            device.cmd_copy_buffer_to_image(command, s.buffer(), image.raw, layout, &shifted)
        };
    } else {
        // SAFETY: as `raw`, to the scratch buffer.
        unsafe {
            device.cmd_copy_image_to_buffer(command, image.raw, layout, s.buffer(), &shifted)
        };
        barrier(device, command, copy, compute);
        convert(1);
        barrier(device, command, compute, copy);
        // Back row by row: the title's bytes between rows stay its own.
        let mut rows = Vec::new();
        for r in regions {
            let (at, _, row, slice) = span(r);
            for z in 0..u64::from(r.image_extent.depth) {
                for y in 0..u64::from(r.image_extent.height) {
                    let o = at + z * slice + y * row;
                    rows.push(vk::BufferCopy {
                        src_offset: o - start,
                        dst_offset: o,
                        size: u64::from(r.image_extent.width) * 4,
                    });
                }
            }
        }
        // SAFETY: recording; both buffers live, every row inside both.
        unsafe { device.cmd_copy_buffer(command, s.buffer(), buffer.buffer, &rows) };
    }
    scratch.push(s);
}

/// The conversion shader, as SPIR-V 1.5 words:
///
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(push_constant) uniform P { uint64_t address; uint count; uint mode; };
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     if (i < count) {
///         uint* p = (uint*)(address + i * 4);   // a physical storage pointer
///         uint w = *p;
///         uint to_float = floatBitsToUint(float(uint64_t(w & 0xffffff) * 16777217ul) * 0x1p-48);
///         uint to_unorm = uint(roundEven(nclamp(uintBitsToFloat(w), 0.0, 1.0) * 16777215.0));
///         *p = mode == 0 ? to_float : to_unorm;
///     }
/// }
/// ```
pub fn spirv() -> Vec<u32> {
    let mut w = Words::default();
    // Ids.
    let [glsl, main, gid, pc] = [1, 2, 3, 4];
    let [
        void,
        func,
        uint,
        ulong,
        float,
        boolean,
        v3,
        p_in_v3,
        pc_struct,
        p_pc,
    ] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
    let [p_pc_ulong, p_pc_uint, p_psb, p_in_uint] = [20, 21, 22, 23];
    let [c0, c1, c2, c4l, mask, fmax, f0, f1] = [30, 31, 32, 33, 34, 35, 36, 37];
    let [entry, body, end] = [40, 41, 42];
    let [
        gidp,
        x,
        cntp,
        cnt,
        inb,
        addrp,
        addr,
        x64,
        off,
        a,
        p,
        w_,
        modep,
        mode,
    ] = [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63];
    let [low, lf, fl, fw, wf, cl, sc, rd, uw, isz, out, low64, q] =
        [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82];
    let [c_q, c_scale] = [38, 39];
    let bound = 100;
    w.0 = vec![0x0723_0203, 0x0001_0500, 0, bound, 0];
    w.op(17, &[1]); // OpCapability Shader
    w.op(17, &[11]); // OpCapability Int64
    w.op(17, &[5347]); // OpCapability PhysicalStorageBufferAddresses
    w.op_str(11, &[glsl], "GLSL.std.450", &[]); // OpExtInstImport
    w.op(14, &[5348, 1]); // OpMemoryModel PhysicalStorageBuffer64 GLSL450
    w.op_str(15, &[5, main], "main", &[gid, pc]); // OpEntryPoint GLCompute
    w.op(16, &[main, 17, 64, 1, 1]); // OpExecutionMode LocalSize
    w.op(71, &[gid, 11, 28]); // OpDecorate BuiltIn GlobalInvocationId
    w.op(71, &[pc_struct, 2]); // OpDecorate Block
    w.op(72, &[pc_struct, 0, 35, 0]); // OpMemberDecorate Offset
    w.op(72, &[pc_struct, 1, 35, 8]);
    w.op(72, &[pc_struct, 2, 35, 12]);
    w.op(19, &[void]);
    w.op(33, &[func, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(21, &[ulong, 64, 0]);
    w.op(22, &[float, 32]);
    w.op(20, &[boolean]);
    w.op(23, &[v3, uint, 3]);
    w.op(32, &[p_in_v3, 1, v3]); // Input
    w.op(30, &[pc_struct, ulong, uint, uint]);
    w.op(32, &[p_pc, 9, pc_struct]); // PushConstant
    w.op(32, &[p_pc_ulong, 9, ulong]);
    w.op(32, &[p_pc_uint, 9, uint]);
    w.op(32, &[p_psb, 5349, uint]); // PhysicalStorageBuffer
    w.op(32, &[p_in_uint, 1, uint]);
    w.op(43, &[uint, c0, 0]);
    w.op(43, &[uint, c1, 1]);
    w.op(43, &[uint, c2, 2]);
    w.op(43, &[ulong, c4l, 4, 0]);
    w.op(43, &[uint, mask, 0x00ff_ffff]);
    w.op(43, &[float, fmax, 16_777_215f32.to_bits()]);
    w.op(43, &[float, f0, 0f32.to_bits()]);
    w.op(43, &[float, f1, 1f32.to_bits()]);
    w.op(43, &[ulong, c_q, (1 << 24) + 1, 0]);
    w.op(43, &[float, c_scale, (2f32).powi(-48).to_bits()]);
    w.op(59, &[p_in_v3, gid, 1]); // OpVariable Input
    w.op(59, &[p_pc, pc, 9]); // OpVariable PushConstant
    w.op(54, &[void, main, 0, func]); // OpFunction
    w.op(248, &[entry]);
    w.op(65, &[p_in_uint, gidp, gid, c0]); // OpAccessChain
    w.op(61, &[uint, x, gidp]); // OpLoad
    w.op(65, &[p_pc_uint, cntp, pc, c1]);
    w.op(61, &[uint, cnt, cntp]);
    w.op(176, &[boolean, inb, x, cnt]); // OpULessThan
    w.op(247, &[end, 0]); // OpSelectionMerge
    w.op(250, &[inb, body, end]); // OpBranchConditional
    w.op(248, &[body]);
    w.op(65, &[p_pc_ulong, addrp, pc, c0]);
    w.op(61, &[ulong, addr, addrp]);
    w.op(113, &[ulong, x64, x]); // OpUConvert
    w.op(132, &[ulong, off, x64, c4l]); // OpIMul
    w.op(128, &[ulong, a, addr, off]); // OpIAdd
    w.op(120, &[p_psb, p, a]); // OpConvertUToPtr
    w.op(61, &[uint, w_, p, 2, 4]); // OpLoad Aligned 4
    w.op(65, &[p_pc_uint, modep, pc, c2]);
    w.op(61, &[uint, mode, modep]);
    w.op(199, &[uint, low, w_, mask]); // OpBitwiseAnd
    w.op(113, &[ulong, low64, low]); // OpUConvert
    w.op(132, &[ulong, q, low64, c_q]); // OpIMul
    w.op(112, &[float, lf, q]); // OpConvertUToF
    w.op(133, &[float, fl, lf, c_scale]); // OpFMul
    w.op(124, &[uint, fw, fl]); // OpBitcast
    w.op(124, &[float, wf, w_]);
    w.op(12, &[float, cl, glsl, 81, wf, f0, f1]); // NClamp
    w.op(133, &[float, sc, cl, fmax]); // OpFMul
    w.op(12, &[float, rd, glsl, 2, sc]); // RoundEven
    w.op(109, &[uint, uw, rd]); // OpConvertFToU
    w.op(170, &[boolean, isz, mode, c0]); // OpIEqual
    w.op(169, &[uint, out, isz, fw, uw]); // OpSelect
    w.op(62, &[p, out, 2, 4]); // OpStore Aligned 4
    w.op(249, &[end]); // OpBranch
    w.op(248, &[end]);
    w.op(253, &[]); // OpReturn
    w.op(56, &[]); // OpFunctionEnd
    w.0
}

/// SPIR-V words being written.
#[derive(Default)]
struct Words(Vec<u32>);

impl Words {
    fn op(&mut self, code: u32, operands: &[u32]) {
        self.0.push(((operands.len() as u32 + 1) << 16) | code);
        self.0.extend_from_slice(operands);
    }

    /// An instruction with a literal string among its operands: `before`,
    /// the string (nul-terminated, in words), `after`.
    fn op_str(&mut self, code: u32, before: &[u32], s: &str, after: &[u32]) {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let words: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut operands = before.to_vec();
        operands.extend(words);
        operands.extend_from_slice(after);
        self.op(code, &operands);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows_core::Interface;

    /// A device of this crate's, idle, or `None` (said) where none can be made.
    fn idle_device() -> Option<ID3D12Device> {
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return None;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        // Whatever the device's creation submitted has run: a buffer given
        // back goes to the pool at once, not on the watcher.
        ours.core.vk.wait_idle().expect("idle");
        Some(device)
    }

    /// A scratch buffer given back is taken again by the next copy of a
    /// size it holds (not more than twice its need), instead of memory
    /// being allocated for each copy; past what the pool keeps, buffers
    /// given back are freed.
    #[test]
    fn scratch_buffers_given_back_are_reused_and_the_pool_is_bounded() {
        let Some(device) = idle_device() else { return };
        let core = &device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours")
            .core;
        let two = 2 << 20;
        let first = Scratch::new(core, two).expect("a scratch buffer");
        let buffer = first.buffer();
        assert_ne!(buffer, vk::Buffer::null());
        drop(first);
        assert_eq!(core.scratch.held().1, 1);
        let again = Scratch::new(core, two - 1000).expect("a scratch buffer");
        assert_eq!(
            again.buffer(),
            buffer,
            "the buffer given back is taken again"
        );
        assert_eq!(core.scratch.held(), (0, 0));
        // One too small for a request is not taken, nor one more than
        // twice as large as it.
        drop(again);
        let large = Scratch::new(core, two + 1).expect("a scratch buffer");
        assert_ne!(large.buffer(), buffer);
        let small = Scratch::new(core, 512 << 10).expect("a scratch buffer");
        assert_ne!(small.buffer(), buffer);
        assert_eq!(core.scratch.held().1, 1);
        drop((large, small));
        // Past the bound, buffers given back are freed.
        let many: Vec<Scratch> = (0..=SCRATCH_KEPT / two + 2)
            .map(|_| Scratch::new(core, two).expect("a scratch buffer"))
            .collect();
        drop(many);
        let (bytes, _) = core.scratch.held();
        assert!(bytes <= SCRATCH_KEPT, "{bytes} bytes kept");
        assert!(bytes > SCRATCH_KEPT - two - (4 << 20), "{bytes} bytes kept");
    }

    /// A burst of copies leaves buffers kept, which go once another is
    /// given back after they stayed unused for [`SCRATCH_IDLE`]: those
    /// given back since stay, and so does the one given back then.
    #[test]
    fn scratch_buffers_kept_unused_too_long_are_freed_at_the_next_given_back() {
        let Some(device) = idle_device() else { return };
        let core = &device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours")
            .core;
        let raw = core.vk.raw();
        let mib = 1 << 20;
        let t0 = std::time::Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let make = || Scratch::make(core, mib).expect("a scratch buffer");
        // SAFETY: made just now, never submitted.
        unsafe {
            core.scratch.put(raw, make(), at(0));
            core.scratch.put(raw, make(), at(10));
            core.scratch.put(raw, make(), at(1500));
        }
        assert_eq!(core.scratch.held(), (3 * mib, 3));
        let late = SCRATCH_IDLE.as_millis() as u64 + 100;
        // SAFETY: as above.
        unsafe { core.scratch.put(raw, make(), at(late)) };
        assert_eq!(
            core.scratch.held(),
            (2 * mib, 2),
            "the two unused since before {late} ms less {SCRATCH_IDLE:?} are freed"
        );
        // The one taken next is the oldest of those of its size left.
        let taken = core.scratch.take(mib).expect("one kept");
        // SAFETY: as above.
        unsafe { core.scratch.put(raw, taken, at(late)) };
        // SAFETY: the device is idle.
        unsafe { core.scratch.clear(raw) };
        assert_eq!(core.scratch.held(), (0, 0));
    }

    /// A list's copies through a buffer take its one buffer again while it
    /// is large enough (a smaller copy after a larger one too), a larger
    /// one when it is not, in sizes of powers of two; the list keeps every
    /// buffer it took until it is reset, which gives them all back.
    #[test]
    fn a_list_s_copies_take_its_one_scratch_buffer_again_while_it_is_large_enough() {
        let Some(device) = idle_device() else { return };
        let core = &device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours")
            .core;
        let mut t = crate::d3d12::texwork::Textures::default();
        let mib: u64 = 1 << 20;
        let (first, used) = t.scratch_for(core, 3 * mib / 4).expect("a scratch buffer");
        assert!(!used);
        let made = t.scratch[0].size();
        assert!(
            (mib..mib + mib / 4).contains(&made),
            "made in a power of two: {made}"
        );
        for size in [mib / 2, mib, 1000] {
            assert_eq!(
                t.scratch_for(core, size),
                Some((first, true)),
                "{size} bytes"
            );
        }
        let (second, used) = t.scratch_for(core, mib + 1).expect("a scratch buffer");
        assert!(!used);
        assert_ne!(second, first);
        // The larger one is taken from now on; the first stays the list's.
        assert_eq!(t.scratch_for(core, mib / 2), Some((second, true)));
        assert_eq!(t.scratch.len(), 2);
        assert_eq!(core.scratch.held(), (0, 0));
        t.reset();
        assert!(t.scratch.is_empty());
        assert_eq!(core.scratch.held().1, 2, "both given back");
        // The next recording starts afresh, from the pool.
        let (again, used) = t.scratch_for(core, 3 * mib / 4).expect("a scratch buffer");
        assert!(!used);
        assert_eq!(again, first);
    }

    #[test]
    fn the_conversion_shader_is_whole_spirv_with_its_bound_above_every_id() {
        let w = spirv();
        assert_eq!(w[0], 0x0723_0203);
        // Every instruction's length adds up to the module's.
        let mut at = 5;
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            assert!(n > 0, "an instruction of no words at {at}");
            at += n;
        }
        assert_eq!(at, w.len());
        // Where the SDK's validator is, it passes the module.
        let Some(val) = std::env::var_os("VULKAN_SDK")
            .map(|sdk| std::path::Path::new(&sdk).join("Bin").join("spirv-val.exe"))
            .filter(|p| p.exists())
        else {
            eprintln!("spirv-val not found: the module is not validated");
            return;
        };
        let path = std::env::temp_dir().join(format!("larp-vk-d24-{}.spv", std::process::id()));
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let out = std::process::Command::new(val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
