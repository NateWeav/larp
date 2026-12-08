//! `QueryInterface` of every kind of object D3D12 on Vulkan makes, as
//! D3D12's objects answer it: none of `IInspectable`, `IAgileObject` and
//! `IMarshal` (the interfaces a `windows` crate `#[implement]` object
//! answers unless told otherwise), the out-pointer nulled. The swap
//! chain's are in `swapchain.rs`.

mod d3d12_common;

use d3d12_common::pipelines::{cached_blob, compute_pso, hlsl, root_signature, spirv};
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{IUnknown, Interface};

/// An empty computation of no resources.
fn empty_cs(host: Host) -> Vec<u8> {
    match host {
        Host::D3d12 => hlsl("[numthreads(1, 1, 1)] void main() {}", "cs_5_1"),
        Host::Vulkan => spirv(
            "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%l = OpLabel
OpReturn
OpFunctionEnd",
        ),
    }
}

/// One object of each kind the device makes, by name.
fn every_kind(host: Host, device: &ID3D12Device) -> Vec<(&'static str, IUnknown)> {
    let mut objects: Vec<(&'static str, IUnknown)> = vec![("device", device.cast().unwrap())];
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    objects.push(("queue", q.cast().unwrap()));
    objects.push(("fence", fence(device, 0).cast().unwrap()));
    let (allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    objects.push(("allocator", allocator.cast().unwrap()));
    objects.push(("list", l.cast().unwrap()));
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: 1 << 16,
                Properties: d3d12_common::heap(D3D12_HEAP_TYPE_DEFAULT),
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                ..Default::default()
            },
            &mut heap,
        )
    }
    .expect("a heap");
    let heap = heap.expect("a heap");
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation, in a heap that takes it.
    unsafe {
        device.CreatePlacedResource(
            &heap,
            0,
            &buffer_desc(1 << 16, D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut placed,
        )
    }
    .expect("a placed buffer");
    objects.push(("heap", heap.cast().unwrap()));
    objects.push(("placed resource", placed.unwrap().cast().unwrap()));
    let buffer = committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        1 << 16,
        D3D12_RESOURCE_STATE_COMMON,
    );
    objects.push(("committed resource", buffer.cast().unwrap()));
    // SAFETY: plain object creation.
    let views: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("a descriptor heap");
    objects.push(("descriptor heap", views.cast().unwrap()));
    let rs = root_signature(device, &[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let pso = compute_pso(device, &rs, &empty_cs(host), &[]).expect("a pipeline");
    // SAFETY: a live pipeline state.
    let blob: ID3DBlob = unsafe { pso.GetCachedBlob() }.expect("a cached blob");
    assert!(!cached_blob(&pso).is_empty());
    objects.push(("root signature", rs.cast().unwrap()));
    objects.push(("pipeline state", pso.cast().unwrap()));
    objects.push(("cached blob", blob.cast().unwrap()));
    let mut timestamps: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            },
            &mut timestamps,
        )
    }
    .expect("a query heap");
    objects.push(("query heap", timestamps.unwrap().cast().unwrap()));
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: plain object creation; the description points at a live
    // argument.
    unsafe {
        device.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: 12,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            },
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    }
    .expect("a command signature");
    objects.push(("command signature", signature.unwrap().cast().unwrap()));
    objects
}

#[test]
fn no_object_answers_for_iinspectable_iagileobject_or_imarshal_as_on_d3d12() {
    let results = run(|host, device| {
        every_kind(host, device)
            .iter()
            .map(|(kind, object)| (*kind, answers(object)))
            .collect::<Vec<_>>()
    });
    for (host, kinds) in &results {
        for (kind, answered) in kinds {
            assert_answers_as_d3d12(&format!("{host:?}: the {kind}"), answered);
        }
    }
    same("what every kind of object answers", &results);
}
