//! What the pipeline tests share: each computation written twice, HLSL
//! compiled with `D3DCompile` for real D3D12 (as `larp-gpu` compiles its
//! own passes) and SPIR-V laid out as `larp-bind` says for ours (WGSL
//! through naga where naga can say it, [`super::spirv`] where it cannot);
//! root signatures serialized as `larp-gpu` serializes them; buffers,
//! views and heaps on either host.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
use windows_core::{Interface, PCSTR};

use super::{Host, buffer_desc, fence, heap, queue, submit, wait};

/// The bytes of a blob.
fn bytes(blob: &ID3DBlob) -> Vec<u8> {
    // SAFETY: the blob owns its bytes until it is released.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

/// DXBC of `src`'s `main` for `target` (`cs_5_1`, `vs_5_1`, ...).
pub fn hlsl(src: &str, target: &str) -> Vec<u8> {
    let target = format!("{target}\0");
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and strings live across the call.
    let made = unsafe {
        D3DCompile(
            src.as_ptr().cast(),
            src.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(c"main".as_ptr().cast()),
            PCSTR(target.as_ptr()),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = made {
        let text = errors.as_ref().map(bytes).unwrap_or_default();
        panic!("HLSL: {e}\n{}", String::from_utf8_lossy(&text));
    }
    bytes(&code.expect("compiled"))
}

/// SPIR-V words as bytes.
pub fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `notes` (`larp_bind::Notes` strings) put into a module, where
/// `OpModuleProcessed` goes: after the debug names, before the first
/// annotation or type.
pub fn with_notes(words: Vec<u32>, notes: &[&str]) -> Vec<u32> {
    let mut at = 5;
    while at < words.len() {
        let op = words[at] & 0xffff;
        // Capabilities, extensions, imports, memory model, entry points,
        // execution modes, debug strings and names.
        if !matches!(op, 2..=7 | 10 | 11 | 14..=17 | 330 | 331) {
            break;
        }
        at += (words[at] >> 16) as usize;
    }
    let mut out = words[..at].to_vec();
    for n in notes {
        out.extend(larp_bind::processed_instruction(n));
    }
    out.extend_from_slice(&words[at..]);
    out
}

/// SPIR-V of a WGSL module with one entry point named `main`, with
/// `notes`, as bytes.
pub fn wgsl(src: &str, notes: &[&str]) -> Vec<u8> {
    let module =
        naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}"));
    let options = naga::back::spv::Options {
        lang_version: (1, 5),
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("{e:?}"));
    words_bytes(&with_notes(strip_workgroup_layout(words), notes))
}

/// Removes the explicit layout (`Offset`, `ArrayStride`) naga writes on
/// the types of workgroup variables (its mesh shader output), which
/// SPIR-V does not allow there (as `pipeline_common` does).
fn strip_workgroup_layout(words: Vec<u32>) -> Vec<u32> {
    use std::collections::{HashMap, HashSet};
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        insts.push(&words[at..at + n]);
        at += n;
    }
    let mut pointee = HashMap::new();
    let mut members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut roots = Vec::new();
    for i in &insts {
        match i[0] & 0xffff {
            // OpTypePointer %id class %type
            32 => {
                pointee.insert(i[1], i[3]);
            }
            // OpTypeStruct; OpTypeArray, OpTypeRuntimeArray
            30 => {
                members.insert(i[1], i[2..].to_vec());
            }
            28 | 29 => {
                members.insert(i[1], vec![i[2]]);
            }
            // OpVariable %ptr %id Workgroup
            59 if i[3] == 4 => roots.push(pointee[&i[1]]),
            _ => {}
        }
    }
    let mut reach = HashSet::new();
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

/// The SPIR-V of assembly text, as bytes.
pub fn spirv(text: &str) -> Vec<u8> {
    words_bytes(&super::spirv::assemble(text))
}

/// One computation's code for each host.
pub struct Code {
    pub hlsl: Vec<u8>,
    pub spirv: Vec<u8>,
}

impl Code {
    pub fn on(&self, host: Host) -> &[u8] {
        match host {
            Host::D3d12 => &self.hlsl,
            Host::Vulkan => &self.spirv,
        }
    }

    pub fn bytecode(&self, host: Host) -> D3D12_SHADER_BYTECODE {
        let code = self.on(host);
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        }
    }
}

/// Root constants of `dwords` at `b<register>` in `space`, seen by all.
pub fn constants(register: u32, space: u32, dwords: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: register,
                RegisterSpace: space,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A root view of `kind` (`SRV`, `UAV`, `CBV`) at `register` in `space`.
pub fn root_view(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    register: u32,
    space: u32,
) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: space,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A range of a table.
pub fn range(
    kind: D3D12_DESCRIPTOR_RANGE_TYPE,
    count: u32,
    register: u32,
    space: u32,
) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: register,
        RegisterSpace: space,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    }
}

/// A table of `ranges`, which must outlive the root signature's making.
pub fn table(ranges: &[D3D12_DESCRIPTOR_RANGE1]) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: ranges.len() as u32,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A linear clamping static sampler at `s<register>`, space 0.
pub fn static_sampler(register: u32) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
        MaxLOD: D3D12_FLOAT32_MAX,
        ShaderRegister: register,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    }
}

/// A version 1.1 root signature of `params` and `samplers`, serialized
/// and made as `larp-gpu` makes its own.
pub fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> ID3D12RootSignature {
    let blob = serialize_root_signature(params, samplers, flags);
    // SAFETY: a serialized root signature.
    unsafe { device.CreateRootSignature(0, &blob) }.expect("a root signature")
}

/// The serialized root signature.
pub fn serialize_root_signature(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> Vec<u8> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: the description points at live arrays.
    if let Err(e) =
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) }
    {
        let text = error.as_ref().map(bytes).unwrap_or_default();
        panic!("root signature: {e}\n{}", String::from_utf8_lossy(&text));
    }
    bytes(&blob.expect("serialized"))
}

/// A compute pipeline of `code` on `rs`, with `cached` as its cached blob.
pub fn compute_pso(
    device: &ID3D12Device,
    rs: &ID3D12RootSignature,
    code: &[u8],
    cached: &[u8],
) -> windows_core::Result<ID3D12PipelineState> {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        CachedPSO: cached_pso(cached),
        ..Default::default()
    };
    // SAFETY: the description points at live data.
    let made = unsafe { device.CreateComputePipelineState(&desc) };
    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    made
}

/// A cached blob as a description gives it: null for none (D3D12 reads
/// a pointer that is not null as a blob, however long).
pub fn cached_pso(cached: &[u8]) -> D3D12_CACHED_PIPELINE_STATE {
    if cached.is_empty() {
        return D3D12_CACHED_PIPELINE_STATE::default();
    }
    D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: cached.as_ptr().cast(),
        CachedBlobSizeInBytes: cached.len(),
    }
}

/// The bytes of a pipeline state's cached blob.
pub fn cached_blob(pso: &ID3D12PipelineState) -> Vec<u8> {
    // SAFETY: a live pipeline state.
    bytes(&unsafe { pso.GetCachedBlob() }.expect("a cached blob"))
}

/// A buffer of `data` the CPU wrote, in an upload heap.
pub fn upload(device: &ID3D12Device, data: &[u32]) -> ID3D12Resource {
    let b = super::committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        (data.len() * 4) as u64,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    super::write(&b, 0, &words_bytes(data));
    b
}

/// A buffer of `n` dwords shaders write, in the card's memory (common: a
/// buffer's first use as an unordered access view promotes it).
pub fn output(device: &ID3D12Device, n: usize) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc((n * 4) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    }
    .expect("an output buffer");
    made.expect("an output buffer")
}

/// A buffer's GPU address.
pub fn address(b: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { b.GetGPUVirtualAddress() }
}

/// A transition barrier of a whole buffer.
pub fn transition(
    list: &ID3D12GraphicsCommandList,
    b: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        ..Default::default()
    };
    barrier.Anonymous.Transition = std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(b.clone())),
        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        StateBefore: before,
        StateAfter: after,
    });
    // SAFETY: a live list and buffer.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

/// Records the copy of each output (written as unordered access views)
/// to a buffer the CPU reads, runs `list`, and gives each output's
/// dwords.
pub fn finish(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    outputs: &[(&ID3D12Resource, usize)],
) -> Vec<Vec<u32>> {
    let backs: Vec<ID3D12Resource> = outputs
        .iter()
        .map(|&(o, n)| {
            transition(
                list,
                o,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            let back = super::committed(
                device,
                D3D12_HEAP_TYPE_READBACK,
                (n * 4) as u64,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            // SAFETY: live buffers of one size.
            unsafe { list.CopyResource(&back, o) };
            back
        })
        .collect();
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    submit(&q, list, &f, 1);
    wait(&f, 1);
    backs
        .iter()
        .zip(outputs)
        .map(|(b, &(_, n))| {
            super::read(b, 0, n * 4)
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        })
        .collect()
}

/// A shader-visible heap of `n` views on either host: D3D12's own, or on
/// ours the stand-in until the descriptor heaps part lands (`None` where
/// the device has no descriptor buffers).
pub fn view_heap(device: &ID3D12Device, host: Host, n: u32) -> Option<ID3D12DescriptorHeap> {
    match host {
        // SAFETY: plain object creation.
        Host::D3d12 => Some(
            unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: n,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .expect("a view heap"),
        ),
        Host::Vulkan => match larp_vk::d3d12::bind::stand_in_heap(device, n) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("skipped on vulkan: no stand-in view heap ({e})");
                None
            }
        },
    }
}

/// The step between two handles of a view heap.
fn increment(device: &ID3D12Device) -> u64 {
    // SAFETY: a live device.
    u64::from(unsafe {
        device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    })
}

/// The GPU handle of slot `slot` of `heap`.
pub fn gpu_handle(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    slot: u32,
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: a live heap.
    let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: start.ptr + u64::from(slot) * increment(device),
    }
}

/// Puts a structured view of `n` dwords of `b` at slot `slot` of `heap`:
/// read only (a shader resource view) or written (an unordered access
/// view). On ours both are a storage buffer by address.
pub fn put_view(
    device: &ID3D12Device,
    host: Host,
    heap: &ID3D12DescriptorHeap,
    slot: u32,
    b: &ID3D12Resource,
    n: u32,
    written: bool,
) {
    if host == Host::Vulkan {
        larp_vk::d3d12::bind::stand_in_storage_buffer(heap, slot, address(b), u64::from(n) * 4)
            .expect("a view in the stand-in heap");
        return;
    }
    // SAFETY: a live heap.
    let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: start.ptr + slot as usize * increment(device) as usize,
    };
    // SAFETY: live objects; the handle is in the heap.
    unsafe {
        if written {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: n,
                        StructureByteStride: 4,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                    },
                },
            };
            device.CreateUnorderedAccessView(b, None, Some(&desc), cpu);
        } else {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: n,
                        StructureByteStride: 4,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };
            device.CreateShaderResourceView(b, Some(&desc), cpu);
        }
    }
}

/// The list as the interface `SetDescriptorHeaps` takes.
pub fn heaps_of(heap: &ID3D12DescriptorHeap) -> [Option<ID3D12DescriptorHeap>; 1] {
    [Some(heap.cast().expect("a heap"))]
}

/// What the D3D12 debug layer said (nothing on ours): for a refusal's
/// message.
pub fn explain(device: &ID3D12Device) -> String {
    let Ok(q) = device.cast::<ID3D12InfoQueue>() else {
        return String::new();
    };
    let mut out = String::new();
    // SAFETY: a live info queue; each message is read into a buffer of
    // the size the first call says.
    unsafe {
        for i in 0..q.GetNumStoredMessages() {
            let mut size = 0usize;
            if q.GetMessage(i, None, &mut size).is_err() {
                continue;
            }
            let mut buf = vec![0u64; size.div_ceil(8)];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut size).is_ok() {
                let m = &*m;
                let text = std::slice::from_raw_parts(
                    m.pDescription,
                    m.DescriptionByteLength.saturating_sub(1),
                );
                out.push_str(&String::from_utf8_lossy(text));
                out.push('\n');
            }
        }
    }
    out
}
