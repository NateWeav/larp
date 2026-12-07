//! The Vulkan objects behind the D3D12 ones (`larp_vk::vendor::interop`),
//! used as a vendor SDK uses them: a "foreign" compute pass recorded with
//! raw Vulkan calls into a list's command buffer, between the list's own
//! work, with the Vulkan validation layer on.

mod d3d12_common;

use std::mem::ManuallyDrop;

use d3d12_common::pipelines::*;
use d3d12_common::*;
use larp_vk::ash::vk;
use larp_vk::vendor::interop::{self, ffx};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const N: usize = 256;
const GROUPS: u32 = (N / 64) as u32;
const SIDE: u32 = 16;

/// `dst[i] = src[i] * k + b`: root constants `k, b`, a root SRV and a
/// root UAV, by address (the block is 24 bytes).
fn scale_spirv() -> Vec<u8> {
    spirv(
        "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc
OpExecutionMode %main LocalSize 64 1 1
OpModuleProcessed \"larp.block 24 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpMemberDecorate %Push 2 Offset 8
OpMemberDecorate %Push 3 Offset 16
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v3uint = OpTypeVector %uint 3
%arr = OpTypeRuntimeArray %uint
%Buf = OpTypeStruct %arr
%pIn = OpTypePointer Input %v3uint
%gid = OpVariable %pIn Input
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %uint %uint %pBuf %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pk = OpAccessChain %pPushU %pc %c0
%k = OpLoad %uint %pk
%pb = OpAccessChain %pPushU %pc %c1
%b = OpLoad %uint %pb
%psrc = OpAccessChain %pPushB %pc %c2
%src = OpLoad %pBuf %psrc
%pdst = OpAccessChain %pPushB %pc %c3
%dst = OpLoad %pBuf %pdst
%pin = OpAccessChain %pElem %src %c0 %i
%x = OpLoad %uint %pin Aligned 4
%m = OpIMul %uint %x %k
%y = OpIAdd %uint %m %b
%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %y Aligned 4
OpReturn
OpFunctionEnd
",
    )
}

/// The foreign pass: writes `x + 16 y + k` into a storage image, `k` a
/// push constant of its own.
const FOREIGN: &str = "
@group(0) @binding(0) var img: texture_storage_2d<r32uint, write>;
var<immediate> k: u32;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(img, vec2<i32>(id.xy), vec4<u32>(id.x + 16u * id.y + k, 0u, 0u, 0u));
}";

/// A raw Vulkan compute pipeline of [`FOREIGN`] and a descriptor set of
/// one storage image, as an SDK makes its own; destroyed on drop.
struct Foreign {
    device: larp_vk::ash::Device,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl Foreign {
    fn new(device: &larp_vk::ash::Device, view: vk::ImageView) -> Foreign {
        let bytes = wgsl(FOREIGN, &[]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // SAFETY: plain object creation on a live device; every handle
        // used is made here.
        unsafe {
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .expect("a module");
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .expect("a set layout");
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(4)];
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .expect("a pipeline layout");
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .expect("a pipeline")[0];
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
            }];
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .expect("a pool");
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&set_layouts),
                )
                .expect("a set")[0];
            let image = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)];
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&image)],
                &[],
            );
            Foreign {
                device: device.clone(),
                module,
                set_layout,
                layout,
                pipeline,
                pool,
                set,
            }
        }
    }

    /// Records the pass into `command` with `k`.
    fn record(&self, command: vk::CommandBuffer, k: u32) {
        let d = &self.device;
        // SAFETY: a command buffer recording outside a rendering scope;
        // the image of the set is in `GENERAL`.
        unsafe {
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_push_constants(
                command,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &k.to_le_bytes(),
            );
            d.cmd_dispatch(command, SIDE / 8, SIDE / 8, 1);
        }
    }
}

impl Drop for Foreign {
    fn drop(&mut self) {
        let d = &self.device;
        // SAFETY: the work that used them was waited for.
        unsafe {
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

fn storage_texture(device: &ID3D12Device) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    }
    .expect("a texture");
    made.expect("a texture")
}

fn color(mips: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: mips,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// A legacy transition of all of `r`.
fn transition_texture(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        ..Default::default()
    };
    b.Anonymous.Transition = ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        StateBefore: before,
        StateAfter: after,
    });
    // SAFETY: a live resource in `before`.
    unsafe {
        list.ResourceBarrier(&[b.clone()]);
        let mut t = ManuallyDrop::into_inner(b.Anonymous.Transition);
        ManuallyDrop::drop(&mut t.pResource);
    }
}

#[test]
fn a_foreign_compute_pass_in_a_lists_command_buffer_runs_between_the_lists_own_work() {
    on_vulkan_alone(|device| {
        let vk_device = larp_vk::vendor::vulkan_device(&device).expect("our device");
        let rs = root_signature(
            &device,
            &[
                constants(0, 0, 2),
                root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 1),
                root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1),
            ],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(&device, &rs, &scale_spirv(), &[]).expect("a compute pipeline");
        let src: Vec<u32> = (0..N as u32).map(|i| i * 7 + 1).collect();
        let a = upload(&device, &src);
        let out1 = output(&device, N);
        let out2 = output(&device, N);
        let tex = storage_texture(&device);
        let view = interop::image_view(
            &tex,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R32_UINT,
            color(1),
            vk::ImageUsageFlags::STORAGE,
        )
        .expect("a storage view");
        let foreign = Foreign::new(vk_device.raw(), view);
        let pitch = 256u32;
        let back = committed(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            u64::from(pitch * SIDE),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (_allocator, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the arguments are those the root
        // signature declares.
        unsafe {
            l.SetPipelineState(&pso);
            l.SetComputeRootSignature(&rs);
            l.SetComputeRoot32BitConstant(0, 3, 0);
            l.SetComputeRoot32BitConstant(0, 7, 1);
            l.SetComputeRootShaderResourceView(1, address(&a));
            l.SetComputeRootUnorderedAccessView(2, address(&out1));
            l.Dispatch(GROUPS, 1, 1);
        }
        // The texture: untouched by the list, in `COMMON` as the title has
        // it, whose layout (`GENERAL`) FidelityFX calls `COMMON`.
        assert!(
            interop::layout_in_list(&l, &tex, 0)
                .expect("ours")
                .is_none()
        );
        assert_eq!(
            interop::ffx_state_now(&l, &tex, D3D12_RESOURCE_STATE_COMMON).expect("ours"),
            ffx::COMMON
        );
        let layout =
            interop::ready_for_ffx(&l, &tex, D3D12_RESOURCE_STATE_COMMON, ffx::UNORDERED_ACCESS)
                .expect("moved");
        assert!(layout == vk::ImageLayout::GENERAL);
        assert!(
            interop::layout_in_list(&l, &tex, 0).expect("ours") == Some(vk::ImageLayout::GENERAL)
        );
        // A state whose layout the texture may not be in is refused.
        assert!(
            interop::ready_for_ffx(&l, &tex, D3D12_RESOURCE_STATE_COMMON, ffx::RENDER_TARGET)
                .is_err()
        );
        // Moved into a read layout for FidelityFX, then back to the layout
        // of the state the title has it in.
        let moved =
            interop::ready_for_ffx(&l, &tex, D3D12_RESOURCE_STATE_COMMON, ffx::COMPUTE_READ)
                .expect("moved");
        assert!(moved == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(
            interop::ffx_state_now(&l, &tex, D3D12_RESOURCE_STATE_COMMON).expect("ours"),
            ffx::COMPUTE_READ
        );
        interop::back_to_state(&l, &tex, D3D12_RESOURCE_STATE_COMMON).expect("moved back");
        assert!(
            interop::layout_in_list(&l, &tex, 0).expect("ours") == Some(vk::ImageLayout::GENERAL)
        );
        let command = interop::begin_commands(&l).expect("the list's command buffer");
        foreign.record(command, 1000);
        interop::end_commands(&l).expect("handed back");
        // The list goes on: only the output changes; the pipeline and its
        // other arguments were bound before the foreign pass and must be
        // bound again.
        // SAFETY: as above.
        unsafe {
            l.SetComputeRootUnorderedAccessView(2, address(&out2));
            l.Dispatch(GROUPS, 1, 1);
        }
        // A second foreign pass, the SDK leaving the image where it found
        // it, and the list's dispatch again with nothing set: its push
        // constants are pushed again.
        let command = interop::begin_commands(&l).expect("the list's command buffer");
        foreign.record(command, 2000);
        interop::end_commands(&l).expect("handed back");
        interop::left_in(&l, &tex, vk::ImageLayout::GENERAL).expect("told");
        // SAFETY: as above.
        unsafe { l.Dispatch(GROUPS, 1, 1) };
        // The texture read back by a copy, as D3D12 has it: in `COMMON`.
        transition_texture(
            &l,
            &tex,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(back.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_UINT,
                        Width: SIDE,
                        Height: SIDE,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(tex.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        // SAFETY: live resources in the states the copy wants.
        unsafe {
            l.CopyTextureRegion(&dst, 0, 0, 0, &src_loc, None);
            drop(ManuallyDrop::into_inner(dst.pResource));
            drop(ManuallyDrop::into_inner(src_loc.pResource));
        }
        transition_texture(
            &l,
            &tex,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let outs = finish(&device, &l, &[(&out1, N), (&out2, N)]);
        let want: Vec<u32> = src.iter().map(|x| x * 3 + 7).collect();
        assert_eq!(outs[0], want, "the dispatch before the foreign pass");
        assert_eq!(outs[1], want, "the dispatches after it");
        let bytes = read(&back, 0, (pitch * SIDE) as usize);
        for y in 0..SIDE {
            for x in 0..SIDE {
                let at = (y * pitch + x * 4) as usize;
                let v = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                assert_eq!(v, x + SIDE * y + 2000, "texel ({x}, {y})");
            }
        }
        drop(foreign);
    });
}

#[test]
fn a_resource_tells_its_image_buffer_and_views_and_a_queue_its_vulkan_queue() {
    on_vulkan_alone(|device| {
        let tex = storage_texture(&device);
        let facts = interop::image(&tex).expect("an image");
        assert!(facts.format == vk::Format::R32_UINT);
        assert_eq!(
            (facts.extent.width, facts.extent.height, facts.extent.depth),
            (SIDE, SIDE, 1)
        );
        assert_eq!((facts.mips, facts.layers), (1, 1));
        assert!(facts.usage.contains(vk::ImageUsageFlags::STORAGE));
        let info = facts.create_info();
        assert_eq!(info.mip_levels, 1);
        assert!(interop::buffer(&tex).is_err(), "a texture is no buffer");
        let view = |format| {
            interop::image_view(
                &tex,
                vk::ImageViewType::TYPE_2D,
                format,
                color(vk::REMAINING_MIP_LEVELS),
                vk::ImageUsageFlags::STORAGE,
            )
        };
        let v = view(vk::Format::R32_UINT).expect("a view");
        assert_eq!(view(vk::Format::R32_UINT).expect("a view"), v, "made once");
        assert!(view(vk::Format::R8G8B8A8_UNORM).is_err(), "not in its list");
        let b = output(&device, 64);
        let (buffer, size, address) = interop::buffer(&b).expect("a buffer");
        assert!(buffer != vk::Buffer::null());
        assert_eq!((size, address), (256, d3d12_common::pipelines::address(&b)));
        assert!(interop::image(&b).is_err(), "a buffer is no image");
        let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (raw, family) = interop::queue(&q).expect("a queue");
        assert!(raw != vk::Queue::null());
        let vk_device = larp_vk::vendor::vulkan_device(&device).expect("ours");
        // An empty submission of the caller's own, with the queue held.
        let done = interop::with_queue(&q, |raw, f| {
            assert_eq!(f, family);
            // SAFETY: the queue is held.
            unsafe { vk_device.raw().queue_submit(raw, &[], vk::Fence::null()) }.is_ok()
        })
        .expect("held");
        assert!(done);
        let h = interop::handles(&device).expect("handles");
        assert_eq!(h.device, vk_device.raw().handle());
        assert_eq!(h.physical_device, vk_device.adapter.physical);
        // A closed list lends no command buffer.
        let (_allocator, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: an open list.
        unsafe { l.Close() }.expect("closed");
        assert!(interop::begin_commands(&l).is_err());
    });
}

#[test]
fn objects_of_real_d3d12_are_refused() {
    run(|host, device| {
        let tex = storage_texture(device);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let ours = host == Host::Vulkan;
        assert_eq!(interop::image(&tex).is_ok(), ours);
        assert_eq!(interop::queue(&q).is_ok(), ours);
        assert_eq!(interop::handles(device).is_ok(), ours);
        assert_eq!(interop::layout_in_list(&l, &tex, 0).is_ok(), ours);
        if !ours {
            assert!(interop::begin_commands(&l).is_err());
        }
        // SAFETY: an open list.
        unsafe { l.Close() }.expect("closed");
    });
}
