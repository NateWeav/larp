//! A device lost on purpose, and what the host says of it: a dispatch
//! that reads through a null root shader-resource view (a device address
//! of 0 on this host) between two that do not, and the report of the
//! loss naming the list, the dispatch in flight, its pipeline and its
//! root arguments ([`larp_vk::d3d12::crumbs`]).
//!
//! Alone in this file: the loss ends the device, and each file of tests
//! is a process of its own that `cargo test` runs after the one before
//! has ended, so no other test shares the device or the moment. Skipped
//! where the device has no `VK_AMD_buffer_marker` (no breadcrumbs) or no
//! `VK_EXT_device_fault`. The driver may reset the GPU engine to recover
//! from the fault: other programs on the card see a pause.

mod d3d12_common;

use d3d12_common::pipelines::{
    address, compute_pso, constants, output, root_signature, root_view, spirv, upload,
};
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::Interface;

/// `dst[i] = src[i] + k` with the root constant `k` (padded to two
/// dwords), a root SRV `src` and a root UAV `dst`: the block is 24 bytes,
/// the views by address, as the translated shaders read root views.
fn add_spirv() -> Vec<u8> {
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
%psrc = OpAccessChain %pPushB %pc %c2
%src = OpLoad %pBuf %psrc
%pdst = OpAccessChain %pPushB %pc %c3
%dst = OpLoad %pBuf %pdst
%pin = OpAccessChain %pElem %src %c0 %i
%x = OpLoad %uint %pin Aligned 4
%y = OpIAdd %uint %x %k
%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %y Aligned 4
OpReturn
OpFunctionEnd
",
    )
}

fn named(pso: &ID3D12PipelineState, name: &str) {
    // SAFETY: a live object.
    unsafe { pso.SetName(&windows_core::HSTRING::from(name)) }.expect("named");
}

#[test]
fn a_read_through_a_null_root_view_is_reported_with_the_dispatch_in_flight_after_the_last_barrier()
{
    let _serial = serial();
    let options = larp_vk::d3d12::Options {
        breadcrumbs: larp_vk::d3d12::crumbs::Level::Arguments,
        ..Default::default()
    };
    let device = match larp_vk::d3d12::create_device(&options) {
        Ok(d) => d,
        Err(e) => return eprintln!("skipped on vulkan: {e:#}"),
    };
    let vk = larp_vk::vendor::vulkan_device(&device).expect("ours");
    if !vk.caps().buffer_marker || !vk.caps().device_fault {
        return eprintln!("skipped: no VK_AMD_buffer_marker or VK_EXT_device_fault");
    }
    let params = [
        constants(0, 0, 2),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 1),
        root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1),
    ];
    let rs = root_signature(&device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let code = add_spirv();
    let fine = compute_pso(&device, &rs, &code, &[]).expect("a pipeline");
    named(&fine, "reads a buffer");
    let wild = compute_pso(&device, &rs, &code, &[]).expect("a pipeline");
    named(&wild, "reads through a null root view");
    const N: usize = 1 << 16;
    let src = upload(&device, &vec![5; N]);
    let dst = output(&device, N);
    let (_allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: a live list and objects of its device.
    unsafe {
        list.SetName(&windows_core::HSTRING::from("the faulting list"))
            .expect("named");
        list.SetComputeRootSignature(&rs);
        list.SetPipelineState(&fine);
        list.SetComputeRoot32BitConstant(0, 1, 0);
        list.SetComputeRootShaderResourceView(1, address(&src));
        list.SetComputeRootUnorderedAccessView(2, address(&dst));
        list.Dispatch((N / 64) as u32, 1, 1);
        // The breadcrumbs' `done` moves at barriers: the first dispatch
        // is reported done, the second in flight.
        let mut uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        uav.Anonymous.UAV = std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
            pResource: std::mem::ManuallyDrop::new(Some(dst.clone())),
        });
        list.ResourceBarrier(std::slice::from_ref(&uav));
        std::mem::ManuallyDrop::drop(&mut (*uav.Anonymous.UAV).pResource);
        list.SetPipelineState(&wild);
        // The SRV at 0: every thread reads the first pages of the
        // address space, which nothing is bound at.
        list.SetComputeRootShaderResourceView(1, 0);
        list.Dispatch((N / 64) as u32, 1, 1);
    }
    let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(&device, 0);
    submit(&q, &list, &f, 1);
    wait(&f, 1);
    // The fence may reach its value with the dispatch's work dropped:
    // this driver says the device is lost only at a later submission,
    // once it has dealt with the fault. Ask by submitting (nothing) until
    // it says so, for at most 10 s.
    let mut lost = false;
    let (probe_allocator, probe) = d3d12_common::list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: a live list.
    unsafe { probe.Close() }.expect("closed");
    for value in 2..100 {
        // SAFETY: live objects of the device; the empty list runs again
        // and again, as D3D12 allows; a plain query.
        let signalled = unsafe {
            q.ExecuteCommandLists(&[Some(probe.cast().expect("a list"))]);
            q.Signal(&f, value)
        };
        if signalled.is_err() || unsafe { device.GetDeviceRemovedReason() }.is_err() {
            lost = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    drop((probe, probe_allocator));
    if !lost {
        // The driver read something there: nothing faulted, nothing to
        // report.
        return eprintln!("skipped: the read at address 0 did not fault on this driver");
    }
    let report = larp_vk::d3d12::crumbs::loss_report(&device).expect("ours");
    eprintln!("{report}");
    assert!(report.contains("list the faulting list"), "{report}");
    let wild_line = report
        .lines()
        .find(|l| l.contains("#2 "))
        .unwrap_or_else(|| panic!("the second dispatch is in the report: {report}"));
    assert!(wild_line.contains("IN FLIGHT"), "{wild_line}");
    assert!(
        wild_line.contains("pipeline reads through a null root view"),
        "{wild_line}"
    );
    assert!(wild_line.contains("1: address 0x0 (NULL)"), "{wild_line}");
    assert!(wild_line.contains("2: address "), "{wild_line}");
    let fine_line = report
        .lines()
        .find(|l| l.contains("#1 "))
        .expect("the first dispatch");
    assert!(fine_line.contains("done:"), "{fine_line}");
    assert!(fine_line.contains("pipeline reads a buffer"), "{fine_line}");
    assert!(fine_line.contains("in a live buffer"), "{fine_line}");
}
