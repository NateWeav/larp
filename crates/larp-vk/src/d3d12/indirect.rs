//! `ID3D12CommandSignature` and `ExecuteIndirect`.
//!
//! **Signatures.** `larp-gpu` makes signatures of one argument and no root
//! arguments: a draw, an indexed draw, a dispatch or a mesh dispatch.
//! Those are made; any other (vertex or index buffer views, constants,
//! root views, rays, more than one argument) is refused by name with
//! `E_INVALIDARG`. As on D3D12, the stride is at least the argument's size
//! and a multiple of 4 (`D3D12_COMMAND_SIGNATURE_DESC::ByteStride`).
//!
//! **Arguments.** D3D12's argument structures are Vulkan's command
//! structures word for word: `D3D12_DRAW_ARGUMENTS` (vertex count,
//! instance count, first vertex, first instance: four `UINT`s) is
//! `VkDrawIndirectCommand`; `D3D12_DRAW_INDEXED_ARGUMENTS` (index count,
//! instance count, first index, `INT` base vertex, first instance) is
//! `VkDrawIndexedIndirectCommand` (its `vertexOffset` an `int32_t`);
//! `D3D12_DISPATCH_ARGUMENTS` and `D3D12_DISPATCH_MESH_ARGUMENTS` (three
//! group counts) are `VkDispatchIndirectCommand` and
//! `VkDrawMeshTasksIndirectCommandEXT`. So the title's buffer is read
//! where it is, with its stride. Both APIs want argument and count
//! offsets that are multiples of 4 (VUID-vkCmdDrawIndirect-offset-02710,
//! VUID-vkCmdDrawIndirectCount-countBufferOffset-02716).
//!
//! **Counts.** Draws are one command each: `vkCmdDraw*Indirect` with the
//! maximum count, or `vkCmdDraw*IndirectCount` with the count buffer,
//! whose count Vulkan, as D3D12, bounds by the maximum. A maximum past the
//! device's `maxDrawIndirectCount` is split into commands of that many.
//! Vulkan has no dispatch of more than one argument and none with a count,
//! so dispatches are a loop of `vkCmdDispatchIndirect`, one per argument
//! (D3D12 runs every argument up to the maximum); with a count buffer a
//! small compute pass ([`Gate`]) first copies the arguments into the
//! allocator's memory, those at and past the count as zero groups, and the
//! loop reads them there.

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, GUID, IUnknownImpl, Interface, Ref, implement};

use crate::d3d12::device::{Device, Device_Impl};
use crate::d3d12::draw::Shape;
use crate::d3d12::list::List;
use crate::d3d12::object::{Base, arg, check_out, device_child, hand_out};
use crate::d3d12::resource::Resource;

/// What a signature's one argument does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Argument {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
}

impl Argument {
    /// The bytes of its arguments (D3D12's structures, the same as
    /// Vulkan's: the module's notes).
    pub fn size(self) -> u32 {
        match self {
            Argument::Draw => 16,
            Argument::DrawIndexed => 20,
            Argument::Dispatch | Argument::DispatchMesh => 12,
        }
    }
}

/// The name of an argument type, for a refusal.
fn argument_name(t: D3D12_INDIRECT_ARGUMENT_TYPE) -> String {
    let name = match t.0 {
        0 => "DRAW",
        1 => "DRAW_INDEXED",
        2 => "DISPATCH",
        3 => "VERTEX_BUFFER_VIEW",
        4 => "INDEX_BUFFER_VIEW",
        5 => "CONSTANT",
        6 => "CONSTANT_BUFFER_VIEW",
        7 => "SHADER_RESOURCE_VIEW",
        8 => "UNORDERED_ACCESS_VIEW",
        9 => "DISPATCH_RAYS",
        10 => "DISPATCH_MESH",
        11 => "INCREMENTING_CONSTANT",
        n => return format!("argument type {n}"),
    };
    format!("D3D12_INDIRECT_ARGUMENT_TYPE_{name}")
}

/// What a signature of `desc` does, or why this host does not make it.
pub fn signature_of(desc: &D3D12_COMMAND_SIGNATURE_DESC, mesh: bool) -> Result<(Argument, u32)> {
    ensure!(
        desc.NumArgumentDescs == 1 && !desc.pArgumentDescs.is_null(),
        "a signature of {} arguments: only one draw or dispatch is made",
        desc.NumArgumentDescs
    );
    // SAFETY: the caller passes `NumArgumentDescs` arguments.
    let t = unsafe { (*desc.pArgumentDescs).Type };
    let a = match t {
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => Argument::Draw,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => Argument::DrawIndexed,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH => Argument::Dispatch,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH if mesh => Argument::DispatchMesh,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH => {
            bail!("{}: the device has no mesh shaders", argument_name(t))
        }
        _ => bail!("{}: not made by this host", argument_name(t)),
    };
    ensure!(
        desc.ByteStride >= a.size() && desc.ByteStride.is_multiple_of(4),
        "a stride of {} for arguments of {} bytes",
        desc.ByteStride,
        a.size()
    );
    Ok((a, desc.ByteStride))
}

/// `ID3D12CommandSignature`.
#[implement(ID3D12CommandSignature, Agile = false)]
pub struct CommandSignature {
    pub base: Base,
    pub device: ComObject<Device>,
    pub argument: Argument,
    pub stride: u32,
}

crate::d3d12::abi::object!(CommandSignature, CommandSignature_Impl, interface1_id3d12commandsignatu: ID3D12CommandSignature_Vtbl {});

impl Drop for CommandSignature {
    fn drop(&mut self) {
        let private = self.base.take();
        self.device.core.retire(move |_| drop(private));
    }
}

device_child!(CommandSignature_Impl);

impl ID3D12Pageable_Impl for CommandSignature_Impl {}

impl ID3D12CommandSignature_Impl for CommandSignature_Impl {}

impl Device_Impl {
    /// `ID3D12Device::CreateCommandSignature` (the module's notes). The
    /// root signature, which D3D12 needs only for root arguments, is not
    /// read.
    pub(crate) fn create_command_signature(
        &self,
        desc: *const D3D12_COMMAND_SIGNATURE_DESC,
        _root: Ref<ID3D12RootSignature>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        check_out(riid, out)?;
        let (argument, stride) =
            signature_of(desc, self.core.vk.caps().mesh_shader).map_err(|e| {
                tracing::warn!(error = %format!("{e:#}"), "CreateCommandSignature: refused");
                E_INVALIDARG
            })?;
        let signature: ID3D12CommandSignature = CommandSignature {
            base: Base::default(),
            device: self.to_object(),
            argument,
            stride,
        }
        .into_com()
        .into_interface();
        hand_out(&signature, riid, out)
    }
}

// ---------------------------------------------------------------------
// The gate of counted dispatches.

/// The push constants of [`gate_shader`]: the arguments', the count's and
/// the copy's addresses, the stride in dwords, the maximum.
const GATE_PUSH: u32 = 32;
/// Its work group: 64 arguments.
const GATE_GROUP: u32 = 64;

/// The compute pass that copies counted dispatch arguments, zeroing those
/// at and past the count.
pub struct Gate {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Gate {
    pub(crate) fn destroy(self, device: &ash::Device) {
        // SAFETY: nothing submitted uses them any more (the caller's
        // deferred destruction).
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// A compute shader copying `max` dispatch arguments `stride` dwords apart
/// to `dst`, three dwords apart, the groups of those at and past `*count`
/// zero; SPIR-V 1.6:
///
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(buffer_reference, std430, buffer_reference_align = 4)
///     buffer Words { uint v[]; };
/// layout(push_constant) uniform P {
///     Words args; Words count; Words dst; uint stride; uint max;
/// } p;
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     if (i < p.max) {
///         bool on = i < p.count.v[0];
///         for (uint k = 0; k < 3; k++)
///             p.dst.v[i * 3 + k] = on ? p.args.v[i * p.stride + k] : 0u;
///     }
/// }
/// ```
pub fn gate_shader() -> Vec<u32> {
    let mut w = vec![larp_bind::SPIRV_MAGIC, 0x0001_0600, 0, 68, 0];
    let mut op = |code: u32, operands: &[u32]| {
        w.push(((operands.len() as u32 + 1) << 16) | code);
        w.extend_from_slice(operands);
    };
    // Capabilities: Shader, PhysicalStorageBufferAddresses.
    op(17, &[1]);
    op(17, &[5347]);
    // OpMemoryModel PhysicalStorageBuffer64 GLSL450.
    op(14, &[5348, 1]);
    // OpEntryPoint GLCompute %1 "main" %7 %16.
    op(15, &[5, 1, 0x6e69_616d, 0, 7, 16]);
    op(16, &[1, 17, GATE_GROUP, 1, 1]);
    // %7 GlobalInvocationId; %10 (P) Block, members at 0, 8, 16, 24, 28;
    // %12 ArrayStride 4; %13 (Words) Block, member at 0.
    op(71, &[7, 11, 28]);
    op(71, &[10, 2]);
    for (m, at) in [0, 8, 16, 24, 28].into_iter().enumerate() {
        op(72, &[10, m as u32, 35, at]);
    }
    op(71, &[12, 6, 4]);
    op(71, &[13, 2]);
    op(72, &[13, 0, 35, 0]);
    op(19, &[2]); // %2 void
    op(33, &[3, 2]); // %3 fn void
    op(21, &[4, 32, 0]); // %4 uint
    op(23, &[5, 4, 3]); // %5 uvec3
    op(32, &[6, 1, 5]); // %6 Input uvec3*
    op(59, &[6, 7, 1]); // %7 gl_GlobalInvocationID
    op(43, &[4, 8, 0]); // %8 0u
    op(39, &[14, 5349]); // forward %14
    op(30, &[10, 14, 14, 14, 4, 4]); // %10 P
    op(29, &[12, 4]); // %12 uint[]
    op(30, &[13, 12]); // %13 Words
    op(32, &[14, 5349, 13]); // %14 Words*
    op(32, &[15, 9, 10]); // %15 PushConstant P*
    op(59, &[15, 16, 9]); // %16 p
    op(21, &[17, 32, 1]); // %17 int
    for (id, v) in [(18, 0), (19, 1), (20, 2), (21, 3), (22, 4)] {
        op(43, &[17, id, v]);
    }
    op(32, &[23, 9, 4]); // %23 PushConstant uint*
    op(32, &[24, 9, 14]); // %24 PushConstant Words**
    op(32, &[25, 5349, 4]); // %25 PhysicalStorageBuffer uint*
    op(20, &[26]); // %26 bool
    op(43, &[4, 27, 1]); // %27 1u
    op(43, &[4, 28, 2]); // %28 2u
    op(43, &[4, 29, 3]); // %29 3u
    op(32, &[30, 1, 4]); // %30 Input uint*
    // main.
    op(54, &[2, 1, 0, 3]);
    op(248, &[31]);
    op(65, &[30, 32, 7, 8]); // &gid.x
    op(61, &[4, 33, 32]); // i
    op(65, &[23, 34, 16, 22]); // &p.max
    op(61, &[4, 35, 34]);
    op(176, &[26, 36, 33, 35]); // i < max
    op(247, &[38, 0]);
    op(250, &[36, 37, 38]);
    op(248, &[37]);
    op(65, &[24, 39, 16, 19]); // &p.count
    op(61, &[14, 40, 39]);
    op(65, &[25, 41, 40, 18, 8]); // &count.v[0]
    op(61, &[4, 42, 41, 2, 4]);
    op(176, &[26, 43, 33, 42]); // on = i < count
    op(65, &[23, 44, 16, 21]); // &p.stride
    op(61, &[4, 45, 44]);
    op(132, &[4, 46, 33, 45]); // src = i * stride
    op(132, &[4, 47, 33, 29]); // at = i * 3
    op(65, &[24, 48, 16, 18]); // &p.args
    op(61, &[14, 49, 48]);
    op(65, &[24, 50, 16, 20]); // &p.dst
    op(61, &[14, 51, 50]);
    // k = 0, 1, 2: (src + k, at + k, &args.v[..], x, select, &dst.v[..]).
    let mut next = 52;
    for k in 0..3u32 {
        let (s, a) = if k == 0 {
            (46, 47)
        } else {
            let c = [0, 27, 28][k as usize];
            op(128, &[4, next, 46, c]);
            op(128, &[4, next + 1, 47, c]);
            next += 2;
            (next - 2, next - 1)
        };
        let (pa, x, y, pd) = (next, next + 1, next + 2, next + 3);
        next += 4;
        op(65, &[25, pa, 49, 18, s]);
        op(61, &[4, x, pa, 2, 4]);
        op(169, &[4, y, 43, x, 8]);
        op(65, &[25, pd, 51, 18, a]);
        op(62, &[pd, y, 2, 4]);
    }
    debug_assert_eq!(next, 68);
    op(249, &[38]);
    op(248, &[38]);
    op(253, &[]);
    op(56, &[]);
    w
}

fn make_gate(device: &ash::Device) -> std::result::Result<Gate, vk::Result> {
    let words = gate_shader();
    let range = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: GATE_PUSH,
    }];
    // SAFETY: a live device; each object made here is destroyed on the
    // way out where a later step fails, and the module once used.
    unsafe {
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
            None,
        )?;
        let module = match device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        {
            Ok(m) => m,
            Err(r) => {
                device.destroy_pipeline_layout(layout, None);
                return Err(r);
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let made = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        device.destroy_shader_module(module, None);
        match made {
            Ok(p) => Ok(Gate {
                layout,
                pipeline: p[0],
            }),
            Err((_, r)) => {
                device.destroy_pipeline_layout(layout, None);
                Err(r)
            }
        }
    }
}

/// Records the gate over `max` arguments at `args` (`stride` bytes apart)
/// with the count at `count`, into `dst`, between a barrier from all
/// writes before and one to the indirect reads after.
///
/// # Safety
/// `command` is recording outside a rendering scope on a queue of
/// compute; the addresses hold what they are said to, alive until the
/// work runs; `dst` holds `max` arguments of 12 bytes.
unsafe fn gate(
    device: &ash::Device,
    command: vk::CommandBuffer,
    g: &Gate,
    (args, count, dst): (u64, u64, u64),
    stride: u32,
    max: u32,
) {
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
        .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
    let mut push = [0u8; GATE_PUSH as usize];
    push[..8].copy_from_slice(&args.to_le_bytes());
    push[8..16].copy_from_slice(&count.to_le_bytes());
    push[16..24].copy_from_slice(&dst.to_le_bytes());
    push[24..28].copy_from_slice(&(stride / 4).to_le_bytes());
    push[28..32].copy_from_slice(&max.to_le_bytes());
    // SAFETY: the caller's word; the pipeline and layout are the device's.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&before),
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, g.pipeline);
        device.cmd_push_constants(command, g.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        device.cmd_dispatch(command, max.div_ceil(GATE_GROUP), 1, 1);
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&after),
        );
    }
}

// ---------------------------------------------------------------------
// ExecuteIndirect.

/// The buffer `resource` is, where it is one of ours.
fn buffer_of<'a>(resource: &'a Ref<'_, ID3D12Resource>) -> Option<&'a Resource> {
    let r = resource.as_ref()?.cast_object_ref::<Resource>().ok()?;
    (r.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then_some(&**r)
}

/// Checks an `ExecuteIndirect`'s buffers: `max` arguments of `argument`
/// `stride` bytes apart from `at` in `args`, the count at `count_at` of
/// `count`.
fn check(
    argument: Argument,
    stride: u32,
    max: u32,
    args: &Resource,
    at: u64,
    count: Option<(&Resource, u64)>,
) -> Result<()> {
    ensure!(
        at.is_multiple_of(4),
        "arguments at offset {at}, not a multiple of 4"
    );
    let end = at + u64::from(stride) * u64::from(max - 1) + u64::from(argument.size());
    ensure!(
        end <= args.desc.Width,
        "{max} arguments from offset {at} end at {end}, past the buffer's {} bytes",
        args.desc.Width
    );
    if let Some((c, at)) = count {
        ensure!(
            at % 4 == 0 && at + 4 <= c.desc.Width,
            "a count at offset {at} of a buffer of {} bytes",
            c.desc.Width
        );
    }
    Ok(())
}

impl List {
    /// `ExecuteIndirect` (the module's notes).
    pub(crate) fn execute_indirect(
        &self,
        signature: Ref<ID3D12CommandSignature>,
        max: u32,
        args: Ref<ID3D12Resource>,
        at: u64,
        count: Ref<ID3D12Resource>,
        count_at: u64,
    ) {
        let Some(sig) = signature
            .as_ref()
            .and_then(|s| s.cast_object_ref::<CommandSignature>().ok())
        else {
            tracing::error!("ExecuteIndirect of a signature not of this device: dropped");
            return self.fail(E_INVALIDARG);
        };
        let Some(args) = buffer_of(&args) else {
            tracing::error!("ExecuteIndirect without an argument buffer of this device: dropped");
            return self.fail(E_INVALIDARG);
        };
        let count = match count.as_ref() {
            None => None,
            Some(_) => match buffer_of(&count) {
                Some(c) => Some((c, count_at)),
                None => {
                    tracing::error!(
                        "ExecuteIndirect with a count buffer not of this device: dropped"
                    );
                    return self.fail(E_INVALIDARG);
                }
            },
        };
        if max == 0 {
            return;
        }
        let (argument, stride) = (sig.argument, sig.stride);
        if let Err(e) = check(argument, stride, max, args, at, count) {
            tracing::error!(error = %format!("{e:#}"), "ExecuteIndirect: dropped");
            return self.fail(E_INVALIDARG);
        }
        let buffer = args.buffer;
        let counted = count.map(|(c, at)| (c.buffer, at));
        match argument {
            Argument::Dispatch => self.dispatch_indirect(stride, max, args, at, count),
            Argument::Draw | Argument::DrawIndexed | Argument::DispatchMesh => {
                let shape = match argument {
                    Argument::Draw => Shape::Vertices,
                    Argument::DrawIndexed => Shape::Indexed,
                    _ => Shape::Mesh,
                };
                self.draw_with("ExecuteIndirect", shape, |device, f, command, _, _| {
                    let mesh = if shape == Shape::Mesh {
                        Some(
                            f.mesh
                                .as_ref()
                                .context("a mesh draw on a device without VK_EXT_mesh_shader")?,
                        )
                    } else {
                        None
                    };
                    // SAFETY: recording in a scope with everything the
                    // pipeline reads bound; the arguments lie inside the
                    // buffer (checked), offsets and strides as Vulkan
                    // asks (multiples of 4, the stride at least the
                    // command's size: VUID-vkCmdDrawIndirect-drawCount-00476,
                    // VUID-vkCmdDrawIndirectCount-stride-03110).
                    unsafe {
                        match counted {
                            Some((cb, cat)) => {
                                let stride_ok = stride;
                                match (shape, mesh) {
                                    (Shape::Vertices, _) => device.cmd_draw_indirect_count(
                                        command, buffer, at, cb, cat, max, stride_ok,
                                    ),
                                    (Shape::Indexed, _) => device.cmd_draw_indexed_indirect_count(
                                        command, buffer, at, cb, cat, max, stride_ok,
                                    ),
                                    (_, Some(m)) => m.cmd_draw_mesh_tasks_indirect_count(
                                        command, buffer, at, cb, cat, max, stride_ok,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            None => {
                                // In commands of at most `maxDrawIndirectCount`.
                                let mut done = 0;
                                while done < max {
                                    let n = (max - done).min(f.max_draw_indirect);
                                    let off = at + u64::from(done) * u64::from(stride);
                                    match (shape, mesh) {
                                        (Shape::Vertices, _) => device
                                            .cmd_draw_indirect(command, buffer, off, n, stride),
                                        (Shape::Indexed, _) => device.cmd_draw_indexed_indirect(
                                            command, buffer, off, n, stride,
                                        ),
                                        (_, Some(m)) => m.cmd_draw_mesh_tasks_indirect(
                                            command, buffer, off, n, stride,
                                        ),
                                        _ => unreachable!(),
                                    }
                                    done += n;
                                }
                            }
                        }
                    }
                    Ok(())
                });
            }
        }
    }

    /// The dispatches of an `ExecuteIndirect`: one `vkCmdDispatchIndirect`
    /// per argument, from the title's buffer, or from the gate's copy
    /// where a count buffer is given.
    fn dispatch_indirect(
        &self,
        stride: u32,
        max: u32,
        args: &Resource,
        at: u64,
        count: Option<(&Resource, u64)>,
    ) {
        if self.kind == D3D12_COMMAND_LIST_TYPE_COPY {
            tracing::error!("ExecuteIndirect of dispatches on a copy list: dropped");
            return self.fail(E_INVALIDARG);
        }
        let functions = &self.device.draws;
        self.bind_outside("ExecuteIndirect", |b, held, core, command, pool| {
            let device = core.vk.raw();
            let (buffer, from, step) = match count {
                None => (args.buffer, at, u64::from(stride)),
                Some((c, count_at)) => {
                    let g = functions
                        .gate
                        .get_or_init(|| make_gate(device))
                        .as_ref()
                        .map_err(|&r| anyhow::Error::new(r))
                        .context("the pass of counted dispatches")?;
                    let bytes = u64::from(max) * 12;
                    let (_, dst, buffer, offset) = pool
                        .transient
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take_in(core, bytes)
                        .map_err(windows_core::Error::from)
                        .context("memory for counted dispatch arguments")?;
                    // SAFETY: recording outside a scope (`bind_outside`)
                    // on a graphics family; the addresses are the buffers'
                    // (checked to hold the arguments and the count), the
                    // copy's bytes taken just now.
                    unsafe {
                        gate(
                            device,
                            command,
                            g,
                            (args.address + at, c.address + count_at, dst),
                            stride,
                            max,
                        )
                    };
                    b.disturbed();
                    (buffer, offset, 12)
                }
            };
            b.flush(held, core, command, pool, false)?;
            for i in 0..u64::from(max) {
                // SAFETY: recording outside a scope with a compute pipeline
                // and all it reads bound; each argument inside its buffer.
                unsafe { device.cmd_dispatch_indirect(command, buffer, from + i * step) };
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(
        arguments: &[D3D12_INDIRECT_ARGUMENT_DESC],
        stride: u32,
    ) -> D3D12_COMMAND_SIGNATURE_DESC {
        D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: arguments.len() as u32,
            pArgumentDescs: arguments.as_ptr(),
            NodeMask: 0,
        }
    }

    fn one(t: D3D12_INDIRECT_ARGUMENT_TYPE) -> [D3D12_INDIRECT_ARGUMENT_DESC; 1] {
        [D3D12_INDIRECT_ARGUMENT_DESC {
            Type: t,
            ..Default::default()
        }]
    }

    #[test]
    fn d3d12_s_argument_structures_are_vulkan_s_commands_in_size() {
        assert_eq!(
            size_of::<D3D12_DRAW_ARGUMENTS>(),
            size_of::<vk::DrawIndirectCommand>()
        );
        assert_eq!(
            size_of::<D3D12_DRAW_INDEXED_ARGUMENTS>(),
            size_of::<vk::DrawIndexedIndirectCommand>()
        );
        assert_eq!(
            size_of::<D3D12_DISPATCH_ARGUMENTS>(),
            size_of::<vk::DispatchIndirectCommand>()
        );
        assert_eq!(
            size_of::<D3D12_DISPATCH_MESH_ARGUMENTS>(),
            size_of::<vk::DrawMeshTasksIndirectCommandEXT>()
        );
        for (a, n) in [
            (Argument::Draw, size_of::<D3D12_DRAW_ARGUMENTS>()),
            (
                Argument::DrawIndexed,
                size_of::<D3D12_DRAW_INDEXED_ARGUMENTS>(),
            ),
            (Argument::Dispatch, size_of::<D3D12_DISPATCH_ARGUMENTS>()),
            (
                Argument::DispatchMesh,
                size_of::<D3D12_DISPATCH_MESH_ARGUMENTS>(),
            ),
        ] {
            assert_eq!(a.size() as usize, n);
        }
    }

    #[test]
    fn the_four_single_argument_signatures_are_made_and_the_rest_refused_by_name() {
        for (t, a) in [
            (D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, Argument::Draw),
            (
                D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                Argument::DrawIndexed,
            ),
            (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, Argument::Dispatch),
            (
                D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
                Argument::DispatchMesh,
            ),
        ] {
            assert_eq!(signature_of(&desc(&one(t), 32), true).unwrap(), (a, 32));
        }
        let e = signature_of(&desc(&one(D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT), 32), true)
            .unwrap_err()
            .to_string();
        assert!(e.contains("D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT"), "{e}");
        let e = signature_of(
            &desc(&one(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH), 12),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("mesh"), "{e}");
        let two = [one(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)[0]; 2];
        assert!(signature_of(&desc(&two, 32), true).is_err());
        // Strides: at least the arguments, a multiple of 4.
        assert!(
            signature_of(
                &desc(&one(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED), 16),
                true
            )
            .is_err()
        );
        assert!(signature_of(&desc(&one(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW), 18), true).is_err());
    }

    #[test]
    fn the_gate_shader_is_a_whole_module() {
        let words = gate_shader();
        assert_eq!(words[0], larp_bind::SPIRV_MAGIC);
        let mut at = 5;
        let mut max_id = 0;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            assert!(n > 0 && at + n <= words.len());
            at += n;
            max_id += 1;
        }
        assert_eq!(at, words.len());
        assert!(max_id > 40);
    }
}
