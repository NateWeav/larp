//! Null views in the view heap, read as every kind a shader may read a
//! slot as.
//!
//! D3D12 gives a slot one view; the heap here is one array of mutable
//! descriptors shown once per kind (`larp_bind::HeapKind`), and a shader
//! reads a slot through the set of the kind it declares. A null view
//! written for one kind may be read through another's set: the layer
//! fills unused slots with a null texture view, a refused view is written
//! null, and a title reads what it reads. Each such read must be safe:
//! no fault, zeros. The bytes of each kind's null are said on stderr (the
//! first test), and a tiny compute program reads a slot holding each
//! kind's null through every kind (the second).

mod d3d12_common;

use std::path::{Path, PathBuf};

use d3d12_common::pipelines::*;
use d3d12_common::*;
use larp_bind::HeapKind;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

/// A null view of `kind` as the layer writes one.
fn write_null(device: &ID3D12Device, kind: HeapKind, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let srv = |dim: D3D12_SRV_DIMENSION, fill: &dyn Fn(&mut D3D12_SHADER_RESOURCE_VIEW_DESC)| {
        let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: dim,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        fill(&mut d);
        // SAFETY: a description of a null view, a handle in a heap.
        unsafe { device.CreateShaderResourceView(None, Some(&d), at) };
    };
    let uav = |dim: D3D12_UAV_DIMENSION, raw: bool| {
        let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: if raw {
                DXGI_FORMAT_R32_TYPELESS
            } else {
                DXGI_FORMAT_R32_FLOAT
            },
            ViewDimension: dim,
            ..Default::default()
        };
        if dim == D3D12_UAV_DIMENSION_BUFFER {
            d.Anonymous.Buffer = D3D12_BUFFER_UAV {
                NumElements: 1,
                Flags: if raw {
                    D3D12_BUFFER_UAV_FLAG_RAW
                } else {
                    D3D12_BUFFER_UAV_FLAG_NONE
                },
                ..Default::default()
            };
        }
        // SAFETY: as above.
        unsafe { device.CreateUnorderedAccessView(None, None, Some(&d), at) };
    };
    match kind {
        HeapKind::SampledImage => srv(D3D12_SRV_DIMENSION_TEXTURE2D, &|_| {}),
        HeapKind::StorageImage => uav(D3D12_UAV_DIMENSION_TEXTURE2D, false),
        HeapKind::UniformTexelBuffer => srv(D3D12_SRV_DIMENSION_BUFFER, &|d| {
            d.Anonymous.Buffer = D3D12_BUFFER_SRV {
                NumElements: 1,
                ..Default::default()
            }
        }),
        HeapKind::StorageTexelBuffer => uav(D3D12_UAV_DIMENSION_BUFFER, false),
        // SAFETY: as above.
        HeapKind::UniformBuffer => unsafe { device.CreateConstantBufferView(None, at) },
        HeapKind::StorageBuffer => srv(D3D12_SRV_DIMENSION_BUFFER, &|d| {
            d.Format = DXGI_FORMAT_R32_TYPELESS;
            d.Anonymous.Buffer = D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            }
        }),
        HeapKind::AccelerationStructure => srv(
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            &|d| {
                d.Format = DXGI_FORMAT_UNKNOWN;
                d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                d.Anonymous.RaytracingAccelerationStructure =
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: 0 };
            },
        ),
    }
}

fn hex(b: &[u8]) -> String {
    b.chunks(4)
        .map(|c| {
            c.iter()
                .rev()
                .map(|x| format!("{x:02x}"))
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn visible_heap(device: &ID3D12Device, n: u32) -> ID3D12DescriptorHeap {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: n,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("a shader-visible heap")
}

/// The bytes of each kind's null, said on stderr, after the slot held a
/// real view of another kind: a null of every kind fills its whole slot
/// (what it does not write, zeros), so nothing of the view before stays
/// for a read through another kind to find.
#[test]
fn the_null_of_every_kind_fills_its_slot() {
    use larp_vk::d3d12::descriptor::DescriptorHeap;
    on_vulkan_alone(|device| {
        let heap = visible_heap(&device, 16);
        let ours = heap.cast_object_ref::<DescriptorHeap>().expect("ours");
        // SAFETY: a live heap.
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        // SAFETY: a live device.
        let inc = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * inc,
        };
        let t = d3d12_common::draws::texture(
            &device,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            (8, 8),
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        if ours.slot_bytes(0).is_none() {
            eprintln!("skipped: the heap holds descriptor sets, not bytes");
            return;
        }
        for (i, kind) in HeapKind::ALL.into_iter().enumerate() {
            // A texture view first: 32 bytes of a descriptor of another
            // kind.
            // SAFETY: a live texture, a handle in the heap.
            unsafe { device.CreateShaderResourceView(&t, None, at(i)) };
            write_null(&device, kind, at(i));
            let (main, accel) = ours.slot_bytes(i as u32).expect("bytes");
            eprintln!(
                "null {kind:?}: {}{}",
                hex(&main),
                if accel.is_empty() {
                    String::new()
                } else {
                    format!(" | structures' slot: {}", hex(&accel))
                }
            );
            assert!(
                main.iter().all(|&b| b == 0),
                "the null of {kind:?} leaves bytes in its slot: {}",
                hex(&main)
            );
            assert!(
                accel.iter().all(|&b| b == 0),
                "the null of {kind:?} leaves bytes in the structures' slot: {}",
                hex(&accel)
            );
        }
    });
}

// ---------------------------------------------------------------------
// Reading each null through every kind.

/// The Vulkan SDK's `glslangValidator`, if any.
fn glslang() -> Option<PathBuf> {
    let sdk = std::env::var_os("VULKAN_SDK")
        .map(PathBuf::from)
        .or_else(|| {
            let mut all: Vec<PathBuf> = std::fs::read_dir(r"C:\VulkanSDK")
                .ok()?
                .filter_map(|e| Some(e.ok()?.path()))
                .collect();
            all.sort();
            all.pop()
        })?;
    let exe = Path::new(&sdk).join("Bin").join("glslangValidator.exe");
    exe.is_file().then_some(exe)
}

/// A compute program reading slot `p.table` of the heap as `kind` and
/// writing what it read (four dwords) at `p.out`.
fn reader(glslang: &Path, kind: HeapKind) -> Vec<u8> {
    let (decl, read) = match kind {
        HeapKind::SampledImage => (
            "layout(set = 0, binding = 0) uniform texture2D heap[];",
            "floatBitsToUint(texelFetch(sampler2D(heap[p.table], s), ivec2(0), 0))",
        ),
        HeapKind::StorageImage => (
            "layout(set = 1, binding = 0, r32f) uniform readonly image2D heap[];",
            "floatBitsToUint(imageLoad(heap[p.table], ivec2(0)))",
        ),
        HeapKind::UniformTexelBuffer => (
            "layout(set = 2, binding = 0) uniform textureBuffer heap[];",
            "floatBitsToUint(texelFetch(samplerBuffer(heap[p.table], s), 0))",
        ),
        HeapKind::StorageTexelBuffer => (
            "layout(set = 3, binding = 0, r32f) uniform readonly imageBuffer heap[];",
            "floatBitsToUint(imageLoad(heap[p.table], 0))",
        ),
        HeapKind::UniformBuffer => (
            "layout(set = 4, binding = 0) uniform U { uvec4 v; } heap[];",
            "heap[p.table].v",
        ),
        HeapKind::StorageBuffer => (
            "layout(set = 5, binding = 0) readonly buffer S { uvec4 v[]; } heap[];",
            "heap[p.table].v[0]",
        ),
        HeapKind::AccelerationStructure => (
            "layout(set = 6, binding = 0) uniform accelerationStructureEXT heap[];",
            "trace(heap[p.table])",
        ),
    };
    let src = format!(
        r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1) in;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Out {{ uvec4 v; }};
layout(push_constant) uniform P {{ uint64_t out_; uint table; }} p;
layout(set = 8, binding = 0) uniform sampler s;
{decl}
uvec4 trace(accelerationStructureEXT a) {{
    rayQueryEXT q;
    rayQueryInitializeEXT(q, a, gl_RayFlagsNoneEXT, 0xff, vec3(0.0), 0.0, vec3(0.0, 0.0, 1.0), 100.0);
    while (rayQueryProceedEXT(q)) {{}}
    return uvec4(rayQueryGetIntersectionTypeEXT(q, true), 0, 0, 0);
}}
void main() {{
    Out(p.out_).v = {read};
}}
"#
    );
    let n = std::process::id();
    let tmp = std::env::temp_dir();
    let (src_path, out_path) = (
        tmp.join(format!("larp-vk-null-{n}-{kind:?}.comp")),
        tmp.join(format!("larp-vk-null-{n}-{kind:?}.spv")),
    );
    std::fs::write(&src_path, src).expect("the source written");
    let done = std::process::Command::new(glslang)
        .args(["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o"])
        .arg(&out_path)
        .arg(&src_path)
        .output()
        .expect("glslang runs");
    let _ = std::fs::remove_file(&src_path);
    assert!(
        done.status.success(),
        "glslang: {}",
        String::from_utf8_lossy(&done.stdout)
    );
    let bytes = std::fs::read(&out_path).expect("the module");
    let _ = std::fs::remove_file(&out_path);
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    words_bytes(&with_notes(words, &["larp.block 16 0", "larp.samplers 1"]))
}

/// Each kind's null, read through every kind's set by a dispatch of its
/// own on a device of its own (a fault loses the device): every read
/// gives zeros (a ray query: no hit), and the device is not lost.
#[test]
fn a_null_of_any_kind_reads_as_zeros_through_every_kind() {
    let Some(glslang) = glslang() else {
        eprintln!("skipped: no glslangValidator.exe (the Vulkan SDK's)");
        return;
    };
    let programs: Vec<(HeapKind, Vec<u8>)> = HeapKind::ALL
        .into_iter()
        .map(|k| (k, reader(&glslang, k)))
        .collect();
    let only: Option<Vec<String>> = std::env::var("LARP_VK_TEST_NULL_PAIRS")
        .ok()
        .map(|v| v.split(',').map(str::to_owned).collect());
    let mut bad = Vec::new();
    for written in HeapKind::ALL {
        for (read, code) in &programs {
            let pair = format!("{written:?}>{read:?}");
            if only.as_ref().is_some_and(|o| !o.contains(&pair)) {
                continue;
            }
            let mut got = None;
            on_vulkan_alone(|device| {
                got = Some(read_one(&device, written, code));
            });
            let Some(got) = got else { return };
            eprintln!("null {written:?} read as {read:?}: {got:?}");
            match got {
                Ok(v) if v == [0; 4] => {}
                other => bad.push(format!("{pair}: {other:?}")),
            }
        }
    }
    assert!(
        bad.is_empty(),
        "reads of a null that are not zeros:\n{}",
        bad.join("\n")
    );
}

/// Reads a slot holding `written`'s null with `code`: the dwords read,
/// or the device's removal reason.
fn read_one(device: &ID3D12Device, written: HeapKind, code: &[u8]) -> Result<[u32; 4], String> {
    let rs = root_signature(
        device,
        &[
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            table(&[range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0)]),
        ],
        &[static_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    );
    let pso = compute_pso(device, &rs, code, &[]).map_err(|e| format!("no pipeline: {e}"))?;
    let heap = visible_heap(device, 4);
    // SAFETY: a live heap.
    let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    // SAFETY: a live device.
    let inc =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) }
            as usize;
    let slot = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: start + 2 * inc,
    };
    // The slot held a view of a texture first (a slot a list recycles):
    // the null must replace all of it.
    let t = d3d12_common::draws::texture(
        device,
        DXGI_FORMAT_R32_FLOAT,
        (8, 8),
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    // SAFETY: a live texture, a handle in the heap.
    unsafe { device.CreateShaderResourceView(&t, None, slot) };
    write_null(device, written, slot);
    let out = output(device, 4);
    let (_allocator, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: live objects.
    unsafe {
        list.SetDescriptorHeaps(&heaps_of(&heap));
        list.SetComputeRootSignature(&rs);
        list.SetPipelineState(&pso);
        list.SetComputeRootUnorderedAccessView(0, address(&out));
        list.SetComputeRootDescriptorTable(1, gpu_handle(device, &heap, 2));
        list.Dispatch(1, 1, 1);
    }
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        16,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    transition(
        &list,
        &out,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // SAFETY: live buffers of one size.
    unsafe { list.CopyResource(&back, &out) };
    submit(&q, &list, &f, 1);
    let event = Event::new();
    // SAFETY: a live fence and event.
    unsafe { f.SetEventOnCompletion(1, event.0) }.expect("an event");
    if !event.set_within(5_000) {
        // SAFETY: a live device.
        let reason = unsafe { device.GetDeviceRemovedReason() };
        return Err(format!("not done in 5 s: {reason:?}"));
    }
    // SAFETY: a live device.
    if let Err(e) = unsafe { device.GetDeviceRemovedReason() } {
        return Err(format!("device removed: {e}"));
    }
    let r = read(&back, 0, 16);
    Ok(std::array::from_fn(|i| {
        u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap())
    }))
}

/// A buffer view the host refuses is written null as the kind its
/// dimension names: a typed buffer's as a texel buffer, a raw or
/// structured one's as a storage buffer, never as a texture (on a device
/// whose nulls are not all zeros, the kind read must be the kind
/// written).
#[test]
fn a_refused_buffer_view_is_written_as_the_null_of_its_kind() {
    use larp_vk::d3d12::descriptor::DescriptorHeap;
    on_vulkan_alone(|device| {
        // SAFETY: plain object creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .expect("a heap");
        let ours = heap.cast_object_ref::<DescriptorHeap>().expect("ours");
        // SAFETY: a live heap and device.
        let (start, inc) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            )
        };
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * inc,
        };
        let b = output(&device, 64);
        // Views from element 1000 of a buffer of 64 dwords: refused.
        let srv = |format, flags| {
            let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            d.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: 1000,
                NumElements: 4,
                StructureByteStride: 0,
                Flags: flags,
            };
            d
        };
        let uav = |format, flags| {
            let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            d.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: 1000,
                NumElements: 4,
                Flags: flags,
                ..Default::default()
            };
            d
        };
        // SAFETY: live objects, handles in the heap.
        unsafe {
            device.CreateShaderResourceView(
                &b,
                Some(&srv(DXGI_FORMAT_R32_FLOAT, D3D12_BUFFER_SRV_FLAG_NONE)),
                at(0),
            );
            device.CreateShaderResourceView(
                &b,
                Some(&srv(DXGI_FORMAT_R32_TYPELESS, D3D12_BUFFER_SRV_FLAG_RAW)),
                at(1),
            );
            device.CreateUnorderedAccessView(
                &b,
                None,
                Some(&uav(DXGI_FORMAT_R32_FLOAT, D3D12_BUFFER_UAV_FLAG_NONE)),
                at(2),
            );
            device.CreateUnorderedAccessView(
                &b,
                None,
                Some(&uav(DXGI_FORMAT_R32_TYPELESS, D3D12_BUFFER_UAV_FLAG_RAW)),
                at(3),
            );
        }
        let got: Vec<(bool, Option<HeapKind>)> = (0..4)
            .map(|i| (ours.slot_is_null(i), ours.slot_kind(i)))
            .collect();
        assert_eq!(
            got,
            [
                (true, Some(HeapKind::UniformTexelBuffer)),
                (true, Some(HeapKind::StorageBuffer)),
                (true, Some(HeapKind::StorageTexelBuffer)),
                (true, Some(HeapKind::StorageBuffer)),
            ]
        );
    });
}
