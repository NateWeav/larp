//! Root signatures, pipeline states and compute on lists, against D3D12:
//! each body runs on a real D3D12 device and on ours (`d3d12_common`), the
//! same computation written in HLSL for the one and in SPIR-V laid out as
//! `larp-bind` says for the other, and what they compute must match. What
//! only ours can be asked (refusals, the engine's counts) runs on ours
//! alone.

mod d3d12_common;

use d3d12_common::pipelines::*;
use d3d12_common::*;
use windows::Win32::Foundation::{D3D12_ERROR_DRIVER_VERSION_MISMATCH, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

const N: usize = 256;
const GROUPS: u32 = (N / 64) as u32;

fn input(seed: u32) -> Vec<u32> {
    (0..N as u32)
        .map(|i| i.wrapping_mul(2_654_435_761).rotate_left(seed) % 100_000)
        .collect()
}

// ---------------------------------------------------------------------
// Shaders.

/// The opening every compute module shares: 64 lanes, the global
/// invocation id, the notes.
fn compute_head(capabilities: &str, addressing: &str, interface: &str, notes: &str) -> String {
    format!(
        "OpCapability Shader
{capabilities}
OpMemoryModel {addressing} GLSL450
OpEntryPoint GLCompute %main \"main\" %gid {interface}
OpExecutionMode %main LocalSize 64 1 1
{notes}
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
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
%c4 = OpConstant %uint 4
"
    )
}

/// `dst[i] = src[i] * k + b` with root constants `k, b` (2 dwords), a root
/// SRV and a root UAV: the block is 24 bytes, the views by address.
/// `extra` goes into the entry point (a static sampler's load); `plus`,
/// where given, replaces the formula with `src[i] + k`.
fn root_views_spirv(add: bool, sampler: bool) -> Vec<u8> {
    let mut notes = String::from("OpModuleProcessed \"larp.block 24 0\"");
    let mut interface = String::from("%pc");
    if sampler {
        notes.push_str("\nOpModuleProcessed \"larp.samplers 1\"");
        interface.push_str(" %samp");
    }
    let mut text = compute_head(
        "OpCapability PhysicalStorageBufferAddresses",
        "PhysicalStorageBuffer64",
        &interface,
        &notes,
    );
    text.push_str(
        "OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpMemberDecorate %Push 2 Offset 8
OpMemberDecorate %Push 3 Offset 16
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %uint %uint %pBuf %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
",
    );
    if sampler {
        text.push_str(
            "OpDecorate %samp DescriptorSet 8
OpDecorate %samp Binding 0
%sampler = OpTypeSampler
%pSampler = OpTypePointer UniformConstant %sampler
%samp = OpVariable %pSampler UniformConstant
",
        );
    }
    text.push_str(
        "%main = OpFunction %void None %fn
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
",
    );
    if sampler {
        text.push_str("%s = OpLoad %sampler %samp\n");
    }
    if add {
        text.push_str("%y = OpIAdd %uint %x %k\n");
    } else {
        text.push_str("%m = OpIMul %uint %x %k\n%y = OpIAdd %uint %m %b\n");
    }
    text.push_str(
        "%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %y Aligned 4
OpReturn
OpFunctionEnd
",
    );
    spirv(&text)
}

const ROOT_VIEWS_HLSL: &str = "
cbuffer C : register(b0) { uint k; uint b; };
StructuredBuffer<uint> src : register(t0, space1);
RWStructuredBuffer<uint> dst : register(u0, space1);
SamplerState s0 : register(s0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = FORMULA; }";

fn root_views_code(add: bool, sampler: bool) -> Code {
    let formula = if add {
        "src[id.x] + k"
    } else {
        "src[id.x] * k + b"
    };
    Code {
        hlsl: hlsl(&ROOT_VIEWS_HLSL.replace("FORMULA", formula), "cs_5_1"),
        spirv: root_views_spirv(add, sampler),
    }
}

/// `[k, b]` at `b0`, a root SRV at `t0 space1`, a root UAV at `u0 space1`.
fn root_views_params() -> [D3D12_ROOT_PARAMETER1; 3] {
    [
        constants(0, 0, 2),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 1),
        root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1),
    ]
}

/// The opening of a module that reads the view heap: set 5 (storage
/// buffers), indices from the push constants, marked non-uniform (the
/// device has `shaderStorageBufferArrayNonUniformIndexing`).
fn heap_head(block: u32, push: &[u32]) -> String {
    let mut text = compute_head(
        "OpCapability ShaderNonUniform
OpCapability RuntimeDescriptorArray
OpCapability StorageBufferArrayNonUniformIndexing",
        "Logical",
        "%pc %heap",
        &format!("OpModuleProcessed \"larp.block {block} 0\""),
    );
    text.push_str("OpDecorate %Push Block\n");
    for (i, o) in push.iter().enumerate() {
        text.push_str(&format!("OpMemberDecorate %Push {i} Offset {o}\n"));
    }
    text.push_str(&format!(
        "OpDecorate %heap DescriptorSet 5
OpDecorate %heap Binding 0
%heapArr = OpTypeRuntimeArray %Buf
%pHeap = OpTypePointer StorageBuffer %heapArr
%pElem = OpTypePointer StorageBuffer %uint
%Push = OpTypeStruct{}
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pc = OpVariable %pPush PushConstant
%heap = OpVariable %pHeap StorageBuffer
",
        " %uint".repeat(push.len())
    ));
    text
}

/// `dst[i] = src[i] * k + b` through two tables of one view each: the
/// block is `k, b`, then each table's heap index.
fn one_view_tables_spirv() -> Vec<u8> {
    let mut text = heap_head(16, &[0, 4, 8, 12]);
    text.push_str(
        "OpDecorate %is NonUniform
OpDecorate %id NonUniform
OpDecorate %pin NonUniform
OpDecorate %pout NonUniform
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pk = OpAccessChain %pPushU %pc %c0
%k = OpLoad %uint %pk
%pb = OpAccessChain %pPushU %pc %c1
%b = OpLoad %uint %pb
%pis = OpAccessChain %pPushU %pc %c2
%is = OpLoad %uint %pis
%pid = OpAccessChain %pPushU %pc %c3
%id = OpLoad %uint %pid
%pin = OpAccessChain %pElem %heap %is %c0 %i
%x = OpLoad %uint %pin
%m = OpIMul %uint %x %k
%y = OpIAdd %uint %m %b
%pout = OpAccessChain %pElem %heap %id %c0 %i
OpStore %pout %y
OpReturn
OpFunctionEnd
",
    );
    spirv(&text)
}

const ONE_VIEW_TABLES_HLSL: &str = "
cbuffer C : register(b0) { uint k; uint b; };
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * k + b; }";

/// `d[i] = s0[i] * k + s1[i] + b` through one table of three views (two
/// shader resource views, then an unordered access view): the block is
/// `k, b` and the table's heap index; the views are at that index and
/// the two after it.
fn wide_table_spirv() -> Vec<u8> {
    let mut text = heap_head(12, &[0, 4, 8]);
    text.push_str(
        "OpDecorate %base NonUniform
OpDecorate %next NonUniform
OpDecorate %last NonUniform
OpDecorate %p0 NonUniform
OpDecorate %p1 NonUniform
OpDecorate %pout NonUniform
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pk = OpAccessChain %pPushU %pc %c0
%k = OpLoad %uint %pk
%pb = OpAccessChain %pPushU %pc %c1
%b = OpLoad %uint %pb
%pbase = OpAccessChain %pPushU %pc %c2
%base = OpLoad %uint %pbase
%next = OpIAdd %uint %base %c1
%last = OpIAdd %uint %base %c2
%p0 = OpAccessChain %pElem %heap %base %c0 %i
%x0 = OpLoad %uint %p0
%p1 = OpAccessChain %pElem %heap %next %c0 %i
%x1 = OpLoad %uint %p1
%m = OpIMul %uint %x0 %k
%s = OpIAdd %uint %m %x1
%y = OpIAdd %uint %s %b
%pout = OpAccessChain %pElem %heap %last %c0 %i
OpStore %pout %y
OpReturn
OpFunctionEnd
",
    );
    spirv(&text)
}

const WIDE_TABLE_HLSL: &str = "
cbuffer C : register(b0) { uint k; uint b; };
StructuredBuffer<uint> s0 : register(t0);
StructuredBuffer<uint> s1 : register(t1);
RWStructuredBuffer<uint> d : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { d[id.x] = s0[id.x] * k + s1[id.x] + b; }";

/// Twenty pairs of a root constant and a root view, then four
/// constants: 64 dwords of root signature, 336 bytes of block, past the
/// compute stage's 256 bytes of push constants. `dst[i] = src[i] * k0 +
/// k1 + last[i % 4]`, with `dst` pair 0's view and `src` pair 1's.
fn indirect_params() -> Vec<D3D12_ROOT_PARAMETER1> {
    let mut p = Vec::new();
    for j in 0..20 {
        p.push(constants(j, 0, 1));
        p.push(root_view(
            if j % 2 == 0 {
                D3D12_ROOT_PARAMETER_TYPE_UAV
            } else {
                D3D12_ROOT_PARAMETER_TYPE_SRV
            },
            j,
            1,
        ));
    }
    p.push(constants(20, 0, 4));
    p
}

fn indirect_spirv() -> Vec<u8> {
    let mut text = compute_head(
        "OpCapability PhysicalStorageBufferAddresses",
        "PhysicalStorageBuffer64",
        "%pc",
        "OpModuleProcessed \"larp.block 336 1\"",
    );
    text.push_str(
        "OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpDecorate %Args Block
OpMemberDecorate %Args 0 Offset 0
OpMemberDecorate %Args 1 Offset 8
OpMemberDecorate %Args 2 Offset 16
OpMemberDecorate %Args 3 Offset 24
OpMemberDecorate %Args 4 Offset 320
OpDecorate %last4 ArrayStride 4
%last4 = OpTypeArray %uint %c4
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Args = OpTypeStruct %uint %pBuf %uint %pBuf %last4
%pArgs = OpTypePointer PhysicalStorageBuffer %Args
%pArgsB = OpTypePointer PhysicalStorageBuffer %pBuf
%Push = OpTypeStruct %pArgs
%pPush = OpTypePointer PushConstant %Push
%pPushA = OpTypePointer PushConstant %pArgs
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pa = OpAccessChain %pPushA %pc %c0
%args = OpLoad %pArgs %pa
%pk0 = OpAccessChain %pElem %args %c0
%k0 = OpLoad %uint %pk0 Aligned 4
%pdst = OpAccessChain %pArgsB %args %c1
%dst = OpLoad %pBuf %pdst Aligned 8
%pk1 = OpAccessChain %pElem %args %c2
%k1 = OpLoad %uint %pk1 Aligned 4
%psrc = OpAccessChain %pArgsB %args %c3
%src = OpLoad %pBuf %psrc Aligned 8
%j = OpUMod %uint %i %c4
%pl = OpAccessChain %pElem %args %c4 %j
%l = OpLoad %uint %pl Aligned 4
%pin = OpAccessChain %pElem %src %c0 %i
%x = OpLoad %uint %pin Aligned 4
%m = OpIMul %uint %x %k0
%s = OpIAdd %uint %m %k1
%y = OpIAdd %uint %s %l
%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %y Aligned 4
OpReturn
OpFunctionEnd
",
    );
    spirv(&text)
}

const INDIRECT_HLSL: &str = "
cbuffer A0 : register(b0) { uint k0; };
cbuffer A1 : register(b1) { uint k1; };
cbuffer L : register(b20) { uint4 last; };
RWStructuredBuffer<uint> dst : register(u0, space1);
StructuredBuffer<uint> src : register(t1, space1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    dst[i] = src[i] * k0 + k1 + last[i % 4];
}";

// ---------------------------------------------------------------------
// Compute.

/// Tiled resources tier 2, which `larp-gpu` reserves streamed geometry's
/// buffers at: a reserved buffer's NULL tile reads as zeros, through a
/// shader's root view and through a copy, and a copy's writes to it are
/// dropped (the tile mapped afterwards shows the heap's bytes, not the
/// copy's). A shader's read starts in the mapped tile and runs into the
/// NULL one, as a read rounded past a piece's end does. Before, the
/// Vulkan host answered tier 1 and the layer made those buffers whole.
#[test]
fn a_reserved_buffers_null_tile_reads_as_zeros_and_drops_writes_at_tier_2() {
    const TILE: u64 = 64 << 10;
    let code = root_views_code(false, false);
    let data: Vec<u32> = (0..2 * TILE as u32 / 4).map(|i| i | 0x8000_0000).collect();
    let results = run(|host, device| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into `options`, of its size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .unwrap();
        assert!(
            options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0,
            "{host:?}: tiled resources tier {}",
            options.TiledResourcesTier.0
        );
        let mut reserved: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateReservedResource(
                &buffer_desc(2 * TILE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        }
        .unwrap();
        let reserved = reserved.unwrap();
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 2 * TILE,
            Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation; the heap is made zeroed.
        unsafe { device.CreateHeap(&heap_desc, &mut h) }.unwrap();
        let h = h.unwrap();
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // Tile `tile` of the buffer to heap tile `tile`, or to NULL.
        let map = |tile: u32, null: bool| {
            let start = D3D12_TILED_RESOURCE_COORDINATE {
                X: tile,
                ..Default::default()
            };
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: 1,
                ..Default::default()
            };
            let flag = if null {
                D3D12_TILE_RANGE_FLAG_NULL
            } else {
                D3D12_TILE_RANGE_FLAG_NONE
            };
            // SAFETY: a reserved buffer and a heap of this device, arrays
            // of one.
            unsafe {
                q.UpdateTileMappings(
                    &reserved,
                    1,
                    Some(&start),
                    Some(&size),
                    &h,
                    1,
                    Some(&flag),
                    Some(&tile),
                    Some(&1),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        };
        map(0, false);
        map(1, true);
        let src = upload(device, &data);
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            2 * TILE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let rs = root_signature(
            device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap();
        let out = output(device, N);
        let out_back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            N as u64 * 4,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // Half the shader's dwords from the end of tile 0, half from the
        // start of tile 1.
        let read_at = address(&reserved) + TILE - (N as u64 / 2) * 4;
        // SAFETY: live objects; the copies are inside both buffers.
        unsafe {
            l.CopyBufferRegion(&reserved, 0, &src, 0, 2 * TILE);
            transition(
                &l,
                &reserved,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            l.CopyBufferRegion(&back, 0, &reserved, 0, 2 * TILE);
            l.SetPipelineState(&pso);
            l.SetComputeRootSignature(&rs);
            l.SetComputeRoot32BitConstant(0, 1, 0);
            l.SetComputeRoot32BitConstant(0, 0, 1);
            l.SetComputeRootShaderResourceView(1, read_at);
            l.SetComputeRootUnorderedAccessView(2, address(&out));
            l.Dispatch(GROUPS, 1, 1);
            transition(
                &l,
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            l.CopyResource(&out_back, &out);
        }
        // On the queue of the mappings (D3D12 wants a reserved buffer's
        // users on the queue its mappings are in flight on).
        submit(&q, &l, &f, 1);
        wait(&f, 1);
        let words = |bytes: Vec<u8>| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let shader = words(read(&out_back, 0, N * 4));
        let copied = words(read(&back, 0, 2 * TILE as usize));
        // The NULL tile mapped now: the heap's zeros, not the copy's
        // dropped bytes.
        map(1, false);
        let (_a2, l2) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: as above.
        unsafe {
            transition(
                &l2,
                &reserved,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            l2.CopyBufferRegion(&back, 0, &reserved, TILE, TILE);
        }
        submit(&q, &l2, &f, 2);
        wait(&f, 2);
        let mapped_later = words(read(&back, 0, TILE as usize));
        (shader, copied, mapped_later)
    });
    if let Some((shader, copied, mapped_later)) = same(
        "(shader read across tiles 0 and 1, copy of both tiles, tile 1 mapped later)",
        &results,
    ) {
        let t = TILE as usize / 4;
        let half = N / 2;
        assert_eq!(shader[..half], data[t - half..t]);
        assert!(shader[half..].iter().all(|&w| w == 0));
        assert_eq!(copied[..t], data[..t]);
        assert!(copied[t..].iter().all(|&w| w == 0));
        assert!(mapped_later.iter().all(|&w| w == 0));
    }
}

#[test]
fn a_compute_pipeline_reads_and_writes_buffers_by_root_view_address_with_root_constants() {
    let code = root_views_code(false, false);
    let src = input(3);
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let a = upload(device, &src);
        let out = output(device, N);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the arguments are those the root
        // signature declares.
        unsafe {
            // The pipeline before the root signature, the arguments in
            // an order of their own, one set twice: all is read at the
            // dispatch. (D3D12 wants the root signature before its
            // arguments.)
            l.SetPipelineState(&pso);
            l.SetComputeRootSignature(&rs);
            l.SetComputeRootUnorderedAccessView(2, address(&a));
            l.SetComputeRootUnorderedAccessView(2, address(&out));
            l.SetComputeRoot32BitConstant(0, 3, 0);
            l.SetComputeRoot32BitConstant(0, 7, 1);
            l.SetComputeRootShaderResourceView(1, address(&a));
            l.Dispatch(GROUPS, 1, 1);
        }
        finish(device, &l, &[(&out, N)]).remove(0)
    });
    if let Some(out) = same("root views", &results) {
        let want: Vec<u32> = src.iter().map(|x| x * 3 + 7).collect();
        assert_eq!(out, want);
    }
}

#[test]
fn a_compute_pipeline_reads_and_writes_through_one_view_tables_in_a_heap() {
    let code = Code {
        hlsl: hlsl(ONE_VIEW_TABLES_HLSL, "cs_5_1"),
        spirv: one_view_tables_spirv(),
    };
    let src = input(5);
    let results = run(|host, device| {
        let srv = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0)];
        let uav = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0)];
        let params = [constants(0, 0, 2), table(&srv), table(&uav)];
        let rs = root_signature(device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let heap = view_heap(device, host, 16)?;
        let a = upload(device, &src);
        let out = output(device, N);
        // The source at slot 9, the output at 2.
        put_view(device, host, &heap, 9, &a, N as u32, false);
        put_view(device, host, &heap, 2, &out, N as u32, true);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the handles lie in the heap set.
        unsafe {
            l.SetDescriptorHeaps(&heaps_of(&heap));
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.SetComputeRoot32BitConstants(0, 2, [5u32, 11].as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, gpu_handle(device, &heap, 9));
            l.SetComputeRootDescriptorTable(2, gpu_handle(device, &heap, 2));
            l.Dispatch(GROUPS, 1, 1);
        }
        Some(finish(device, &l, &[(&out, N)]).remove(0))
    });
    let results: Vec<_> = results
        .into_iter()
        .filter_map(|(h, r)| Some((h, r?)))
        .collect();
    if let Some(out) = same("one-view tables", &results) {
        let want: Vec<u32> = src.iter().map(|x| x * 5 + 11).collect();
        assert_eq!(out, want);
    }
}

#[test]
fn a_table_of_several_views_is_read_from_the_heap_index_of_its_first() {
    let code = Code {
        hlsl: hlsl(WIDE_TABLE_HLSL, "cs_5_1"),
        spirv: wide_table_spirv(),
    };
    let (x0, x1) = (input(7), input(11));
    let results = run(|host, device| {
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0),
        ];
        let params = [constants(0, 0, 2), table(&ranges)];
        let rs = root_signature(device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let heap = view_heap(device, host, 16)?;
        let (a, b) = (upload(device, &x0), upload(device, &x1));
        let out = output(device, N);
        put_view(device, host, &heap, 3, &a, N as u32, false);
        put_view(device, host, &heap, 4, &b, N as u32, false);
        put_view(device, host, &heap, 5, &out, N as u32, true);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: as above.
        unsafe {
            l.SetDescriptorHeaps(&heaps_of(&heap));
            l.SetPipelineState(&pso);
            l.SetComputeRootSignature(&rs);
            l.SetComputeRootDescriptorTable(1, gpu_handle(device, &heap, 3));
            l.SetComputeRoot32BitConstants(0, 2, [2u32, 9].as_ptr().cast(), 0);
            l.Dispatch(GROUPS, 1, 1);
        }
        Some(finish(device, &l, &[(&out, N)]).remove(0))
    });
    let results: Vec<_> = results
        .into_iter()
        .filter_map(|(h, r)| Some((h, r?)))
        .collect();
    if let Some(out) = same("a table of three views", &results) {
        let want: Vec<u32> = x0.iter().zip(&x1).map(|(a, b)| a * 2 + b + 9).collect();
        assert_eq!(out, want);
    }
}

#[test]
fn a_block_past_the_push_constants_is_read_from_memory_by_its_address() {
    let code = Code {
        hlsl: hlsl(INDIRECT_HLSL, "cs_5_1"),
        spirv: indirect_spirv(),
    };
    let src = input(13);
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &indirect_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let a = upload(device, &src);
        let out = output(device, N);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; every root view is given a live buffer.
        unsafe {
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            for j in 0..20u32 {
                l.SetComputeRoot32BitConstant(2 * j, 1000 + j, 0);
                if j % 2 == 0 {
                    l.SetComputeRootUnorderedAccessView(2 * j + 1, address(&out));
                } else {
                    l.SetComputeRootShaderResourceView(2 * j + 1, address(&a));
                }
            }
            l.SetComputeRoot32BitConstant(0, 4, 0);
            l.SetComputeRoot32BitConstants(40, 4, [10u32, 20, 30, 40].as_ptr().cast(), 0);
            l.Dispatch(GROUPS, 1, 1);
        }
        finish(device, &l, &[(&out, N)]).remove(0)
    });
    if let Some(out) = same("an indirect block", &results) {
        let want: Vec<u32> = src
            .iter()
            .enumerate()
            .map(|(i, x)| x * 4 + 1001 + [10, 20, 30, 40][i % 4])
            .collect();
        assert_eq!(out, want);
    }
}

#[test]
fn root_arguments_survive_a_pipeline_change_with_the_same_root_signature() {
    let (scale, add) = (root_views_code(false, false), root_views_code(true, false));
    let src = input(17);
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let a_pso = compute_pso(device, &rs, scale.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let b_pso = compute_pso(device, &rs, add.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let a = upload(device, &src);
        let (out_a, out_b) = (output(device, N), output(device, N));
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: as above.
        unsafe {
            l.SetComputeRootSignature(&rs);
            l.SetComputeRoot32BitConstants(0, 2, [6u32, 1].as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, address(&a));
            l.SetComputeRootUnorderedAccessView(2, address(&out_a));
            l.SetPipelineState(&a_pso);
            l.Dispatch(GROUPS, 1, 1);
            // Another pipeline, the same root signature set again: the
            // constants and the source stay, the output alone changes.
            l.SetPipelineState(&b_pso);
            l.SetComputeRootSignature(&rs);
            l.SetComputeRootUnorderedAccessView(2, address(&out_b));
            l.Dispatch(GROUPS, 1, 1);
        }
        finish(device, &l, &[(&out_a, N), (&out_b, N)])
    });
    if let Some(out) = same("two pipelines, one root signature", &results) {
        assert_eq!(out[0], src.iter().map(|x| x * 6 + 1).collect::<Vec<_>>());
        assert_eq!(out[1], src.iter().map(|x| x + 6).collect::<Vec<_>>());
    }
}

#[test]
fn a_pipeline_with_a_static_sampler_binds_it_and_dispatches() {
    let code = root_views_code(false, true);
    let src = input(19);
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &root_views_params(),
            &[static_sampler(0)],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let a = upload(device, &src);
        let out = output(device, N);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: as above.
        unsafe {
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.SetComputeRoot32BitConstants(0, 2, [2u32, 3].as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, address(&a));
            l.SetComputeRootUnorderedAccessView(2, address(&out));
            l.Dispatch(GROUPS, 1, 1);
        }
        finish(device, &l, &[(&out, N)]).remove(0)
    });
    if let Some(out) = same("a static sampler", &results) {
        assert_eq!(out, src.iter().map(|x| x * 2 + 3).collect::<Vec<_>>());
    }
}

// ---------------------------------------------------------------------
// Graphics pipelines (made, not drawn: render targets are the textures
// part's).

const VS_HLSL: &str =
    "float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1); }";
const VS_WGSL: &str = "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(p, 0.5, 1.0);
}";
const GS_HLSL: &str = "
struct V { float4 p : SV_Position; };
[maxvertexcount(3)]
void main(triangle V v[3], inout TriangleStream<V> s) { s.Append(v[0]); s.Append(v[1]); s.Append(v[2]); }";
const GS_SPIRV: &str = "OpCapability Geometry
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main \"main\" %in %out
OpExecutionMode %main Triangles
OpExecutionMode %main Invocations 1
OpExecutionMode %main OutputTriangleStrip
OpExecutionMode %main OutputVertices 3
OpDecorate %in BuiltIn Position
OpDecorate %out BuiltIn Position
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%uint = OpTypeInt 32 0
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%arr3 = OpTypeArray %v4 %c3
%pInArr = OpTypePointer Input %arr3
%pInV = OpTypePointer Input %v4
%pOut = OpTypePointer Output %v4
%in = OpVariable %pInArr Input
%out = OpVariable %pOut Output
%main = OpFunction %void None %fn
%entry = OpLabel
%p0 = OpAccessChain %pInV %in %c0
%v0 = OpLoad %v4 %p0
OpStore %out %v0
OpEmitVertex
%p1 = OpAccessChain %pInV %in %c1
%v1 = OpLoad %v4 %p1
OpStore %out %v1
OpEmitVertex
%p2 = OpAccessChain %pInV %in %c2
%v2 = OpLoad %v4 %p2
OpStore %out %v2
OpEmitVertex
OpEndPrimitive
OpReturn
OpFunctionEnd
";

fn vertex() -> Code {
    Code {
        hlsl: hlsl(VS_HLSL, "vs_5_1"),
        spirv: wgsl(VS_WGSL, &["larp.in 0 0 POSITION"]),
    }
}

fn pixel(color: [f32; 3]) -> Code {
    let [r, g, b] = color;
    Code {
        hlsl: hlsl(
            &format!("float4 main() : SV_Target {{ return float4({r:?}, {g:?}, {b:?}, 1); }}"),
            "ps_5_1",
        ),
        spirv: wgsl(
            &format!(
                "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>({r:?}, {g:?}, {b:?}, 1.0); }}"
            ),
            &[],
        ),
    }
}

fn geometry() -> Code {
    Code {
        hlsl: hlsl(GS_HLSL, "gs_5_1"),
        spirv: spirv(GS_SPIRV),
    }
}

/// `POSITION`, two floats in slot 0.
fn position() -> [D3D12_INPUT_ELEMENT_DESC; 1] {
    [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: windows_core::PCSTR(c"POSITION".as_ptr().cast()),
        SemanticIndex: 0,
        Format: DXGI_FORMAT_R32G32_FLOAT,
        InputSlot: 0,
        AlignedByteOffset: 0,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }]
}

fn graphics_root(device: &ID3D12Device) -> ID3D12RootSignature {
    root_signature(
        device,
        &[],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    )
}

/// A graphics pipeline of `vs` and `ps` drawing triangles to one
/// `R8G8B8A8_UNORM` target, no depth.
fn graphics_pso(
    device: &ID3D12Device,
    host: Host,
    rs: &ID3D12RootSignature,
    vs: &Code,
    ps: &Code,
) -> windows_core::Result<ID3D12PipelineState> {
    let elements = position();
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
        VS: vs.bytecode(host),
        PS: ps.bytecode(host),
        BlendState: blend(false),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elements.as_ptr(),
            NumElements: 1,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: the description points at live data.
    let made = unsafe { device.CreateGraphicsPipelineState(&desc) };
    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    made
}

fn blend(on: bool) -> D3D12_BLEND_DESC {
    let rt = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: on.into(),
        LogicOpEnable: false.into(),
        SrcBlend: if on {
            D3D12_BLEND_SRC_ALPHA
        } else {
            D3D12_BLEND_ONE
        },
        DestBlend: if on {
            D3D12_BLEND_INV_SRC_ALPHA
        } else {
            D3D12_BLEND_ZERO
        },
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    D3D12_BLEND_DESC {
        AlphaToCoverageEnable: false.into(),
        IndependentBlendEnable: false.into(),
        RenderTarget: [rt; 8],
    }
}

/// An optimised link is asked for at a pipeline's first draw through its
/// fast link, not when a list sets the state: a state set and never drawn
/// with gets none. (Draws asking for one:
/// `d3d12_draws::a_draw_after_the_optimised_link_lands_binds_it_when_only_the_viewport_changed`.)
#[test]
fn a_pipeline_state_a_list_sets_and_never_draws_with_gets_no_optimised_link() {
    let (vs, red, green) = (vertex(), pixel([1.0, 0.0, 0.0]), pixel([0.0, 1.0, 0.0]));
    on_vulkan_alone(|device| {
        let host = Host::Vulkan;
        let c = larp_vk::d3d12::pso::engine_counts(&device).expect("our device");
        let rs = graphics_root(&device);
        let set = graphics_pso(&device, host, &rs, &vs, &red).expect("a pipeline");
        let _unset = graphics_pso(&device, host, &rs, &vs, &green).expect("a pipeline");
        let made = larp_vk::d3d12::pso::engine_counts(&device).expect("our device");
        if made.fast_links.n == c.fast_links.n {
            eprintln!("skipped: the device does not fast-link");
            return;
        }
        let (_allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: a live list and pipeline state.
        unsafe {
            list.SetPipelineState(&set);
            list.SetPipelineState(&set);
            list.Close().expect("closed");
        }
        larp_vk::d3d12::pso::engine_wait_optimised(&device);
        std::thread::sleep(std::time::Duration::from_millis(200));
        let after = larp_vk::d3d12::pso::engine_counts(&device).expect("our device");
        assert_eq!(after.optimised.n() - c.optimised.n(), 0);
    });
}

/// Made only to have its parts compiled and kept (`warm_only`), a graphics
/// pipeline state is made while a part is new and passed over (`E_ABORT`,
/// nothing linked) once they are all kept; outside `warm_only`, and with
/// a new part, it is made.
#[test]
fn a_pipeline_whose_parts_are_kept_is_passed_over_when_made_only_to_keep_them() {
    use larp_vk::d3d12::pso::{PASSED_OVER, engine_counts, warm_only};
    use std::sync::atomic::Ordering::Relaxed;
    let (vs, ps, other) = (
        vertex(),
        pixel([0.31, 0.62, 0.93]),
        pixel([0.93, 0.62, 0.31]),
    );
    on_vulkan_alone(|device| {
        let host = Host::Vulkan;
        let rs = graphics_root(&device);
        let frag = larp_vk::pipeline::Part::Fragment.index();
        let c = engine_counts(&device).expect("our device");
        let before = PASSED_OVER.load(Relaxed);
        let first = warm_only(|| graphics_pso(&device, host, &rs, &vs, &ps));
        assert!(first.is_ok(), "new parts: made");
        assert_eq!(PASSED_OVER.load(Relaxed), before);
        drop(first);
        let made = engine_counts(&device).expect("our device");
        if made.libraries[frag].compiled.n == c.libraries[frag].compiled.n {
            eprintln!("skipped: the driver kept nothing of the pixel shader's library");
            return;
        }
        let links = made.fast_links.n + made.inline_links.n() + made.whole.n();
        // The names of what was kept, as a warm start asks for them
        // without describing the pipeline (`larp-gpu`'s warm manifest).
        let _ = larp_vk::d3d12::pso::take_kept_names();
        let again = warm_only(|| graphics_pso(&device, host, &rs, &vs, &ps));
        assert_eq!(
            again.as_ref().err().map(|e| e.code()),
            Some(windows::Win32::Foundation::E_ABORT),
            "kept parts: passed over"
        );
        let names = larp_vk::d3d12::pso::take_kept_names().expect("the names described");
        assert!(larp_vk::d3d12::pso::kept(&device, &names), "{names}");
        assert_eq!(larp_vk::d3d12::pso::take_kept_names(), None, "taken");
        assert_eq!(PASSED_OVER.load(Relaxed), before + 1);
        let after = engine_counts(&device).expect("our device");
        assert_eq!(
            after.fast_links.n + after.inline_links.n() + after.whole.n(),
            links,
            "nothing linked"
        );
        assert!(
            graphics_pso(&device, host, &rs, &vs, &ps).is_ok(),
            "outside warm_only: made"
        );
        let _ = larp_vk::d3d12::pso::take_kept_names();
        let new = warm_only(|| graphics_pso(&device, host, &rs, &vs, &other));
        let other_names = larp_vk::d3d12::pso::take_kept_names().expect("the names described");
        assert_ne!(other_names, names);
        assert!(new.is_ok(), "a new pixel shader: made");
        assert_eq!(PASSED_OVER.load(Relaxed), before + 1);
    });
}

#[test]
fn two_pipelines_sharing_a_vertex_shader_compile_it_once() {
    let (vs, red, green) = (vertex(), pixel([1.0, 0.0, 0.0]), pixel([0.0, 1.0, 0.0]));
    let results = run(|host, device| {
        let rs = graphics_root(device);
        let a = graphics_pso(device, host, &rs, &vs, &red);
        let b = graphics_pso(device, host, &rs, &vs, &green);
        if host == Host::Vulkan {
            let c = larp_vk::d3d12::pso::engine_counts(device).expect("our device");
            let pre = larp_vk::pipeline::Part::PreRaster.index();
            let frag = larp_vk::pipeline::Part::Fragment.index();
            assert_eq!(
                c.libraries[pre].n(),
                1,
                "the vertex shader's library, made once"
            );
            assert_eq!(
                c.libraries_reused[pre], 1,
                "and taken by the second pipeline"
            );
            assert_eq!(c.libraries[frag].n(), 2, "a library for each pixel shader");
        }
        (a.is_ok(), b.is_ok())
    });
    same("two pipelines made", &results);
    for (host, made) in results {
        assert_eq!(made, (true, true), "on {host:?}");
    }
}

#[test]
fn pipelines_are_made_from_eight_threads_at_once() {
    let (vs, ps) = (vertex(), [pixel([1.0, 0.0, 0.0]), pixel([0.0, 0.0, 1.0])]);
    let cs = [root_views_code(false, false), root_views_code(true, false)];
    let results = run(|host, device| {
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..8)
                .map(|t| {
                    let (start, vs, ps, cs) = (&start, &vs, &ps, &cs);
                    s.spawn(move || {
                        let compute_rs = root_signature(
                            device,
                            &root_views_params(),
                            &[],
                            D3D12_ROOT_SIGNATURE_FLAG_NONE,
                        );
                        let rs = graphics_root(device);
                        start.wait();
                        let c = compute_pso(device, &compute_rs, cs[t % 2].on(host), &[]);
                        let g = graphics_pso(device, host, &rs, vs, &ps[t / 4]);
                        c.is_ok() && g.is_ok()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().expect("a thread"))
                .collect::<Vec<_>>()
        })
    });
    if let Some(made) = same("pipelines made from eight threads", &results) {
        assert!(made.iter().all(|&m| m));
    }
}

/// A subobject of a stream, as `d3dx12.h` and `larp-gpu` lay one out.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

/// A stream with every subobject `larp-gpu` passes for a graphics
/// pipeline with a geometry stage, depth bounds and a cached blob.
#[repr(C)]
struct Stream {
    root: Sub<*mut core::ffi::c_void>,
    vs: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    gs: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
    input: Sub<D3D12_INPUT_LAYOUT_DESC>,
    strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    dsv: Sub<DXGI_FORMAT>,
    samples: Sub<DXGI_SAMPLE_DESC>,
    node_mask: Sub<u32>,
    flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
    cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
}

/// The same with the plain depth-stencil description and no geometry
/// stage, as a pipeline without depth bounds has it.
#[repr(C)]
struct PlainStream {
    root: Sub<*mut core::ffi::c_void>,
    vs: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
    input: Sub<D3D12_INPUT_LAYOUT_DESC>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    dsv: Sub<DXGI_FORMAT>,
}

fn create_stream<S>(
    device: &ID3D12Device,
    stream: &mut S,
) -> windows_core::Result<ID3D12PipelineState> {
    let device2: ID3D12Device2 = device.cast()?;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    // SAFETY: the stream holds whole subobjects pointing at live data.
    unsafe { device2.CreatePipelineState(&desc) }
}

fn depth(bounds: bool) -> D3D12_DEPTH_STENCIL_DESC1 {
    let face = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_REPLACE,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
        StencilEnable: true.into(),
        StencilReadMask: 0xff,
        StencilWriteMask: 0xff,
        FrontFace: face,
        BackFace: face,
        DepthBoundsTestEnable: bounds.into(),
    }
}

#[test]
fn a_pipeline_stream_with_every_subobject_is_made_and_its_cached_blob_taken_back() {
    let (vs, ps, gs) = (vertex(), pixel([0.5, 0.25, 1.0]), geometry());
    let results = run(|host, device| {
        let rs = graphics_root(device);
        let elements = position();
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let input = D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elements.as_ptr(),
            NumElements: 1,
        };
        let targets = D3D12_RT_FORMAT_ARRAY {
            RTFormats: formats,
            NumRenderTargets: 2,
        };
        let stream = |cached: &[u8]| Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                rs.as_raw(),
            ),
            vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs.bytecode(host)),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps.bytecode(host)),
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, gs.bytecode(host)),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend(true)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 0x0f),
            raster: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
                D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_BACK,
                    FrontCounterClockwise: true.into(),
                    DepthBias: 4,
                    SlopeScaledDepthBias: 0.5,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
            ),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                depth(true),
            ),
            input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, input),
            strip_cut: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
                D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF,
            ),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_D24_UNORM_S8_UINT,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC {
                    Count: 4,
                    Quality: 0,
                },
            ),
            node_mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, 0),
            flags: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
                D3D12_PIPELINE_STATE_FLAG_NONE,
            ),
            cached: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                cached_pso(cached),
            ),
        };
        let first = create_stream(device, &mut stream(&[])).unwrap_or_else(|e| {
            panic!(
                "a stream pipeline: {e}
{}",
                explain(device)
            )
        });
        let blob = cached_blob(&first);
        let again = create_stream(device, &mut stream(&blob));
        let mut plain = PlainStream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                rs.as_raw(),
            ),
            vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs.bytecode(host)),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps.bytecode(host)),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_GREATER,
                    ..Default::default()
                },
            ),
            input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, input),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_D32_FLOAT,
            ),
        };
        let plain = create_stream(device, &mut plain);
        (!blob.is_empty(), again.is_ok(), plain.is_ok())
    });
    if let Some(r) = same("stream pipelines", &results) {
        assert_eq!(r, (true, true, true));
    }
}

#[test]
fn a_cached_blob_is_taken_on_the_same_device() {
    let code = root_views_code(false, false);
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, code.on(host), &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(device)
            )
        });
        let blob = cached_blob(&pso);
        (
            !blob.is_empty(),
            compute_pso(device, &rs, code.on(host), &blob).is_ok(),
        )
    });
    if let Some(r) = same("a cached blob handed back", &results) {
        assert_eq!(r, (true, true));
    }
}

// ---------------------------------------------------------------------
// Ours alone.

#[test]
fn a_damaged_or_foreign_cached_blob_is_refused_with_d3d12_s_codes() {
    let code = root_views_code(false, false);
    let other = root_views_code(true, false);
    on_vulkan_alone(|device| {
        let rs = root_signature(
            &device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(&device, &rs, &code.spirv, &[]).unwrap_or_else(|e| {
            panic!(
                "a compute pipeline: {e}
{}",
                explain(&device)
            )
        });
        let mut blob = cached_blob(&pso);
        // Another description's blob.
        let e = compute_pso(&device, &rs, &other.spirv, &blob).unwrap_err();
        assert_eq!(e.code(), E_INVALIDARG);
        // Damaged.
        let last = blob.len() - 1;
        blob[last] ^= 0x40;
        let e = compute_pso(&device, &rs, &code.spirv, &blob).unwrap_err();
        assert_eq!(e.code(), D3D12_ERROR_DRIVER_VERSION_MISMATCH);
        assert!(compute_pso(&device, &rs, &code.spirv, &[1, 2, 3]).is_err());
    });
}

#[test]
fn bytecode_that_is_not_spirv_is_refused() {
    let dxbc = hlsl(&ROOT_VIEWS_HLSL.replace("FORMULA", "src[id.x]"), "cs_5_1");
    let vs = vertex();
    let ps = pixel([1.0, 1.0, 1.0]);
    on_vulkan_alone(|device| {
        let rs = root_signature(
            &device,
            &root_views_params(),
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let e = compute_pso(&device, &rs, &dxbc, &[]).unwrap_err();
        assert_eq!(e.code(), E_INVALIDARG);
        let rs = graphics_root(&device);
        let dxbc_vs = Code {
            hlsl: Vec::new(),
            spirv: vs.hlsl.clone(),
        };
        let e = graphics_pso(&device, Host::Vulkan, &rs, &dxbc_vs, &ps).unwrap_err();
        assert_eq!(e.code(), E_INVALIDARG);
    });
}

#[test]
fn a_module_whose_notes_disagree_with_the_root_signature_is_refused() {
    let code = root_views_code(false, false);
    on_vulkan_alone(|device| {
        // One root view fewer: a block of 16 bytes, the module reads 24.
        let params = [
            constants(0, 0, 2),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1),
        ];
        let rs = root_signature(&device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let e = compute_pso(&device, &rs, &code.spirv, &[]).unwrap_err();
        assert_eq!(e.code(), E_INVALIDARG);
        // The pixel shader in the vertex slot.
        let rs = graphics_root(&device);
        let ps = pixel([0.0, 0.0, 0.0]);
        let e = graphics_pso(&device, Host::Vulkan, &rs, &ps, &ps).unwrap_err();
        assert_eq!(e.code(), E_INVALIDARG);
    });
}

const MESH_WGSL: &str = "
enable wgpu_mesh_shader;
struct Vertex { @builtin(position) position: vec4<f32>, }
struct Primitive { @builtin(triangle_indices) indices: vec3<u32>, }
struct Output {
    @builtin(vertices) vertices: array<Vertex, 3>,
    @builtin(primitives) primitives: array<Primitive, 1>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}
var<workgroup> out: Output;
@mesh(out) @workgroup_size(1)
fn main() {
    out.vertex_count = 3u;
    out.primitive_count = 1u;
    out.vertices[0].position = vec4<f32>(-1.0, -1.0, 0.5, 1.0);
    out.vertices[1].position = vec4<f32>(3.0, -1.0, 0.5, 1.0);
    out.vertices[2].position = vec4<f32>(-1.0, 3.0, 0.5, 1.0);
    out.primitives[0].indices = vec3<u32>(0u, 1u, 2u);
}";

#[test]
fn a_mesh_pipeline_is_made_from_a_stream() {
    // fxc compiles no mesh shaders: ours alone.
    let ps = pixel([0.0, 1.0, 1.0]);
    on_vulkan_alone(|device| {
        let ms = wgsl(MESH_WGSL, &[]);
        #[repr(C)]
        struct MeshStream {
            root: Sub<*mut core::ffi::c_void>,
            ms: Sub<D3D12_SHADER_BYTECODE>,
            ps: Sub<D3D12_SHADER_BYTECODE>,
            blend: Sub<D3D12_BLEND_DESC>,
            mask: Sub<u32>,
            raster: Sub<D3D12_RASTERIZER_DESC>,
            depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
            targets: Sub<D3D12_RT_FORMAT_ARRAY>,
            dsv: Sub<DXGI_FORMAT>,
            samples: Sub<DXGI_SAMPLE_DESC>,
            topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        }
        let rs = root_signature(&device, &[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
        let mut stream = MeshStream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                rs.as_raw(),
            ),
            ms: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ms.as_ptr().cast(),
                    BytecodeLength: ms.len(),
                },
            ),
            ps: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                ps.bytecode(Host::Vulkan),
            ),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend(false)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
            raster: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
                D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
            ),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                D3D12_DEPTH_STENCIL_DESC::default(),
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                D3D12_RT_FORMAT_ARRAY {
                    RTFormats: formats,
                    NumRenderTargets: 1,
                },
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_UNKNOWN,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
            ),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        let made = create_stream(&device, &mut stream);
        let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: a live device and a structure of the feature's size.
        let mesh = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                std::ptr::from_mut(&mut o7).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
            )
        }
        .is_ok_and(|()| o7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED);
        if mesh {
            made.expect("a mesh pipeline on a device with mesh shaders");
        } else {
            assert!(made.is_err(), "a mesh pipeline on a device without them");
            eprintln!("skipped: no mesh shaders");
        }
    });
}

/// Pipeline states made from the same stage bytes with the same root
/// signature share one parsed stage (and its SPIR-V) while one holds it:
/// two graphics states, each keeping its own description, add the stages
/// of one.
#[test]
fn pipeline_states_of_one_stage_share_its_parsed_shader() {
    let (vs, red) = (vertex(), pixel([1.0, 0.0, 0.0]));
    on_vulkan_alone(|device| {
        let rs = graphics_root(&device);
        // The first may find its stages held already (another test's
        // states still let go of): what the second adds is what counts.
        let a = graphics_pso(&device, Host::Vulkan, &rs, &vs, &red).expect("a pipeline");
        let one = larp_vk::pipeline::spirv_held();
        let b = graphics_pso(&device, Host::Vulkan, &rs, &vs, &red).expect("a pipeline");
        let two = larp_vk::pipeline::spirv_held();
        assert!(one.1 > 0, "stages are held");
        assert_eq!(two, one, "the second state shares the first's stages");
        drop((a, b));
    });
}

/// Writes `(z + 1) * 100 + x + 4 * y` at `(x, y, z)` of the 3D texture
/// `u0` (through a table at the block's start), for each thread of 4 by 4
/// by the groups dispatched.
fn slices_cs() -> Code {
    Code {
        hlsl: hlsl(
            "RWTexture3D<uint> t : register(u0);
             [numthreads(4, 4, 1)] void main(uint3 id : SV_DispatchThreadID) {
                 t[id] = (id.z + 1) * 100 + id.x + id.y * 4;
             }",
            "cs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability RuntimeDescriptorArray
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc %img
OpExecutionMode %main LocalSize 4 4 1
OpModuleProcessed \"larp.block 4 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpDecorate %img DescriptorSet 1
OpDecorate %img Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v3uint = OpTypeVector %uint 3
%v4uint = OpTypeVector %uint 4
%im = OpTypeImage %uint 2 0 0 0 2 33
%imArr = OpTypeRuntimeArray %im
%pImArr = OpTypePointer UniformConstant %imArr
%pIm = OpTypePointer UniformConstant %im
%Push = OpTypeStruct %uint
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pIn = OpTypePointer Input %v3uint
%gid = OpVariable %pIn Input
%pc = OpVariable %pPush PushConstant
%img = OpVariable %pImArr UniformConstant
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c4 = OpConstant %uint 4
%c100 = OpConstant %uint 100
%main = OpFunction %void None %fn
%entry = OpLabel
%pidx = OpAccessChain %pPushU %pc %c0
%idx = OpLoad %uint %pidx
%pi = OpAccessChain %pIm %img %idx
%i = OpLoad %im %pi
%id = OpLoad %v3uint %gid
%x = OpCompositeExtract %uint %id 0
%y = OpCompositeExtract %uint %id 1
%z = OpCompositeExtract %uint %id 2
%z1 = OpIAdd %uint %z %c1
%zz = OpIMul %uint %z1 %c100
%y4 = OpIMul %uint %y %c4
%v0 = OpIAdd %uint %zz %x
%v = OpIAdd %uint %v0 %y4
%val = OpCompositeConstruct %v4uint %v %v %v %v
OpImageWrite %i %id %val
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// An unordered access view of some depth slices of a 3D texture
/// (`FirstWSlice`, `WSize`) writes those slices alone, its slice 0 the
/// first of them. Before, the view was of every slice: writes landed from
/// slice 0. On a device without `VK_EXT_image_sliced_view_of_3d` the view
/// is still of every slice, and this differs from D3D12.
#[test]
fn writes_through_a_view_of_some_slices_of_a_3d_texture_land_in_those_slices() {
    const DEPTH: u32 = 8;
    let cs = slices_cs();
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &[table(&[range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0)])],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, cs.on(host), &[]).expect("a pipeline");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: DEPTH as u16,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut t: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateCommittedResource(
                &heap(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut t,
            )
        }
        .expect("a texture");
        let t = t.expect("a texture");
        let views = view_heap(device, host, 3).expect("a view heap");
        // A raw buffer cleared between the two dispatches, its view in the
        // heap and in one the CPU reads: the clear binds nothing of the
        // list's, so the second dispatch runs on what was set before it.
        let cleared = {
            let mut b: Option<ID3D12Resource> = None;
            // SAFETY: plain object creation.
            unsafe {
                device.CreateCommittedResource(
                    &heap(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..buffer_desc(256, D3D12_RESOURCE_FLAG_NONE)
                    },
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut b,
                )
            }
            .expect("a buffer");
            b.expect("a buffer")
        };
        // SAFETY: plain object creation.
        let cpu_views: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .expect("a heap");
        let raw = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 64,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: views in the heaps.
        let cpu_raw = unsafe {
            let inc = device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let cpu = cpu_views.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&cleared, None, Some(&raw), cpu);
            device.CreateUnorderedAccessView(
                &cleared,
                None,
                Some(&raw),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + 2 * inc,
                },
            );
            cpu
        };
        // Slices 2 to 4, and 6 to the end.
        for (slot, (first, size)) in [(2, 3), (6, u32::MAX)].into_iter().enumerate() {
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_UAV {
                        MipSlice: 0,
                        FirstWSlice: first,
                        WSize: size,
                    },
                },
            };
            // SAFETY: plain view creation in the heap.
            unsafe {
                let start = views.GetCPUDescriptorHandleForHeapStart();
                let inc =
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                device.CreateUnorderedAccessView(
                    &t,
                    None,
                    Some(&uav),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + slot * inc as usize,
                    },
                );
            }
        }
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut total = 0u64;
        // SAFETY: live objects.
        let back = unsafe {
            device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut fp),
                Some(&mut rows),
                None,
                Some(&mut total),
            );
            list.SetDescriptorHeaps(&heaps_of(&views));
            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetComputeRootDescriptorTable(0, gpu_handle(device, &views, 0));
            list.Dispatch(1, 1, 3);
            list.SetComputeRootDescriptorTable(0, gpu_handle(device, &views, 1));
            list.ClearUnorderedAccessViewUint(
                gpu_handle(device, &views, 2),
                cpu_raw,
                &cleared,
                &[7; 4],
                &[],
            );
            list.Dispatch(1, 1, 2);
            transition(
                &list,
                &t,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            let back = committed(
                device,
                D3D12_HEAP_TYPE_READBACK,
                total,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(back.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: fp,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
            drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            back
        };
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        submit(&q, &list, &f, 1);
        wait(&f, 1);
        let pitch = fp.Footprint.RowPitch as usize;
        let all = read(&back, 0, total as usize);
        // Each slice's 16 texels, row by row.
        (0..DEPTH as usize)
            .map(|z| {
                (0..4usize)
                    .flat_map(|y| {
                        let at = (z * rows as usize + y) * pitch;
                        all[at..at + 16]
                            .chunks(4)
                            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<u32>>()
            })
            .collect::<Vec<_>>()
    });
    let Some(slices) = same("slices of a 3D texture", &results) else {
        return;
    };
    let written = |z: u32| (0..16).map(|i| (z + 1) * 100 + i).collect::<Vec<u32>>();
    assert_eq!(slices[0], [0; 16]);
    assert_eq!(slices[1], [0; 16]);
    assert_eq!(slices[2], written(0));
    assert_eq!(slices[3], written(1));
    assert_eq!(slices[4], written(2));
    assert_eq!(slices[5], [0; 16]);
    assert_eq!(slices[6], written(0));
    assert_eq!(slices[7], written(1));
}

// ---------------------------------------------------------------------
// Clears of unordered access views.

/// What a clear of an unordered access view clears.
#[derive(Clone, Copy, Debug)]
enum Cleared {
    /// A 2D texture of the format (8 by 8, two slices), viewed in the view
    /// format as an array of the slices given.
    Texture {
        format: DXGI_FORMAT,
        view: DXGI_FORMAT,
        slices: (u32, u32),
    },
    /// A 3D texture of `R32_UINT` (4 by 4 by 8), viewed from a depth slice
    /// for some.
    Volume { first: u32, size: u32 },
    /// A 256-byte buffer viewed from `first` element, `count` of them: raw
    /// (`R32_TYPELESS`), structured (`stride`) or typed.
    Buffer {
        format: DXGI_FORMAT,
        first: u64,
        count: u32,
        stride: u32,
    },
}

/// A clear's values.
#[derive(Clone, Copy, Debug)]
enum ClearValues {
    Uint([u32; 4]),
    Float([f32; 4]),
}

/// The resource `what` names, cleared by `values` (in `rects` where
/// given), read back whole: every subresource's bytes, or the buffer's.
fn cleared(
    device: &ID3D12Device,
    host: Host,
    what: Cleared,
    values: ClearValues,
    rects: &[windows::Win32::Foundation::RECT],
) -> Vec<u8> {
    let desc = match what {
        Cleared::Texture { format, .. } => D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 8,
            Height: 8,
            DepthOrArraySize: 2,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        Cleared::Volume { .. } => D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 8,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        Cleared::Buffer { .. } => D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut r,
        )
    }
    .expect("a resource");
    let r = r.expect("a resource");
    let uav = match what {
        Cleared::Texture { view, slices, .. } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: view,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: 0,
                    FirstArraySlice: slices.0,
                    ArraySize: slices.1,
                    PlaneSlice: 0,
                },
            },
        },
        Cleared::Volume { first, size } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: 0,
                    FirstWSlice: first,
                    WSize: size,
                },
            },
        },
        Cleared::Buffer {
            format,
            first,
            count,
            stride,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: stride,
                    CounterOffsetInBytes: 0,
                    Flags: if format == DXGI_FORMAT_R32_TYPELESS {
                        D3D12_BUFFER_UAV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_UAV_FLAG_NONE
                    },
                },
            },
        },
    };
    // The view in a heap the CPU reads (the handle D3D12 reads it by) and
    // in the shader-visible one the list has set.
    let visible = view_heap(device, host, 4).expect("a view heap");
    // SAFETY: plain object creation and views in the heaps.
    let cpu_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .expect("a heap");
    // SAFETY: as above.
    let (cpu, gpu) = unsafe {
        let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr + inc,
        };
        let vis = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: visible.GetCPUDescriptorHandleForHeapStart().ptr + inc,
        };
        device.CreateUnorderedAccessView(&r, None, Some(&uav), cpu);
        device.CreateUnorderedAccessView(&r, None, Some(&uav), vis);
        (cpu, gpu_handle(device, &visible, 1))
    };
    let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let subresources = match what {
        Cleared::Texture { .. } => 2,
        _ => 1,
    };
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subresources as usize];
    let mut total = 0u64;
    // SAFETY: live objects; footprints of the resource's subresources.
    let back = unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(fps.as_mut_ptr()),
            None,
            None,
            Some(&mut total),
        );
        list.SetDescriptorHeaps(&heaps_of(&visible));

        match values {
            ClearValues::Uint(v) => list.ClearUnorderedAccessViewUint(gpu, cpu, &r, &v, rects),
            ClearValues::Float(v) => list.ClearUnorderedAccessViewFloat(gpu, cpu, &r, &v, rects),
        }
        transition(
            &list,
            &r,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            total,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        if matches!(what, Cleared::Buffer { .. }) {
            list.CopyResource(&back, &r);
        } else {
            for (sub, fp) in fps.iter().enumerate() {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(back.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: *fp,
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: sub as u32,
                    },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
                drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            }
        }
        back
    };
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    submit(&q, &list, &f, 1);
    wait(&f, 1);
    read(&back, 0, total as usize)
}

/// Clears of unordered access views of textures of each kind of format
/// (float, unorm, snorm, uint, sint, packed), of a view of another format
/// of a typeless texture, of some slices of an array and of a 3D texture,
/// in rectangles, and of raw and typed buffers (elements of
/// one, two, four and sixteen bytes, and ranges of them), by both calls:
/// the bytes read back match D3D12's.
#[test]
fn clears_of_unordered_access_views_of_every_kind_write_what_d3d12_writes() {
    use ClearValues::{Float, Uint};
    let tex = |format, view| Cleared::Texture {
        format,
        view,
        slices: (0, 2),
    };
    let buf = |format, first, count, stride| Cleared::Buffer {
        format,
        first,
        count,
        stride,
    };
    let rect = |left, top, right, bottom| windows::Win32::Foundation::RECT {
        left,
        top,
        right,
        bottom,
    };
    let bits = Uint([0x1234_5678, 0x8000_01ff, 0x7fff_fffe, 0x3f80_0000]);
    let floats = Float([0.25, -0.5, 1.0, 0.1]);
    let cases: Vec<(Cleared, ClearValues, Vec<_>)> = vec![
        (
            tex(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM),
            bits,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R8G8B8A8_SNORM, DXGI_FORMAT_R8G8B8A8_SNORM),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM),
            floats,
            vec![],
        ),
        (
            tex(
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
            floats,
            vec![],
        ),
        (
            tex(
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
            bits,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R16G16_UNORM),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_R32G32B32A32_UINT),
            bits,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R8G8_SINT, DXGI_FORMAT_R8G8_SINT),
            bits,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16_SINT),
            bits,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R10G10B10A2_UINT, DXGI_FORMAT_R10G10B10A2_UINT),
            bits,
            vec![],
        ),
        // A typeless texture through a float view and a uint one.
        (
            tex(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT),
            floats,
            vec![],
        ),
        (
            tex(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT),
            bits,
            vec![],
        ),
        // Rectangles, one past the edge.
        (
            tex(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM),
            bits,
            vec![rect(1, 2, 4, 5), rect(6, 6, 20, 20)],
        ),
        (
            tex(
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
            floats,
            vec![rect(0, 0, 3, 8)],
        ),
        // One slice of two.
        (
            Cleared::Texture {
                format: DXGI_FORMAT_R32_UINT,
                view: DXGI_FORMAT_R32_UINT,
                slices: (1, 1),
            },
            bits,
            vec![],
        ),
        (
            Cleared::Volume {
                first: 0,
                size: u32::MAX,
            },
            bits,
            vec![],
        ),
        (Cleared::Volume { first: 2, size: 3 }, bits, vec![]),
        // Raw (D3D12 clears no structured buffer), typed of 16, 4, 2 and 1
        // bytes.
        (buf(DXGI_FORMAT_R32_TYPELESS, 0, 64, 0), bits, vec![]),
        (
            buf(DXGI_FORMAT_R32_TYPELESS, 4, 20, 0),
            bits,
            vec![rect(3, 0, 9, 1)],
        ),
        (buf(DXGI_FORMAT_R32G32B32A32_FLOAT, 2, 5, 0), floats, vec![]),
        (buf(DXGI_FORMAT_R32_FLOAT, 3, 9, 0), floats, vec![]),
        (buf(DXGI_FORMAT_R16_UINT, 4, 10, 0), bits, vec![]),
        (buf(DXGI_FORMAT_R8_UNORM, 1, 7, 0), floats, vec![]),
    ];
    for (what, values, rects) in cases {
        let results = run(|host, device| cleared(device, host, what, values, &rects));
        let name = format!("{what:?} cleared to {values:?} in {} rects", rects.len());
        let Some(bytes) = same(&name, &results) else {
            continue;
        };
        assert!(bytes.iter().any(|&b| b != 0), "{name}: nothing written");
    }
}
