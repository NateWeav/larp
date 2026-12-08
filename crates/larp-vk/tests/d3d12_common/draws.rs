//! What the draw tests share: render targets and depth buffers with their
//! views, reading a target back, vertex and index buffers, pipelines made
//! from a few choices, and the shaders most tests draw with (written in
//! HLSL for D3D12 and WGSL or SPIR-V text for ours, as
//! [`super::pipelines`] says).

use std::ffi::CStr;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::{Interface, PCSTR};

use super::pipelines::{Code, hlsl, root_signature, wgsl};
use super::{Host, fence, heap, queue, submit, wait};

/// A 2D texture of `format`, `w` by `h`, `samples` per pixel, made in
/// `state` with `flags`.
pub fn texture(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    (w, h): (u32, u32),
    samples: u32,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: samples,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
    }
    .expect("a texture");
    made.expect("a texture")
}

/// A render target of `format` in `RENDER_TARGET`.
pub fn render_target(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    size: (u32, u32),
    samples: u32,
) -> ID3D12Resource {
    texture(
        device,
        format,
        size,
        samples,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    )
}

/// A depth buffer of `format` in `DEPTH_WRITE`.
pub fn depth_buffer(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    size: (u32, u32),
) -> ID3D12Resource {
    texture(
        device,
        format,
        size,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    )
}

/// A heap of `n` descriptors of `ty` the CPU writes (render target and
/// depth-stencil views).
pub fn cpu_heap(
    device: &ID3D12Device,
    ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    n: u32,
) -> ID3D12DescriptorHeap {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: n,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .expect("a descriptor heap")
}

/// The CPU handle of slot `slot` of `heap` of `ty`.
pub fn cpu_at(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    slot: u32,
) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: live objects.
    unsafe {
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + slot as usize * device.GetDescriptorHandleIncrementSize(ty) as usize,
        }
    }
}

/// Render target views of `targets` in slots 0.. of a heap of their own.
pub struct Rtvs {
    pub heap: ID3D12DescriptorHeap,
    pub handles: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
}

pub fn rtvs(device: &ID3D12Device, targets: &[&ID3D12Resource]) -> Rtvs {
    let heap = cpu_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, targets.len() as u32);
    let handles = targets
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let h = cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, i as u32);
            // SAFETY: live objects; the handle is in the heap.
            unsafe { device.CreateRenderTargetView(*t, None, h) };
            h
        })
        .collect();
    Rtvs { heap, handles }
}

/// A depth-stencil view of `depth` with `flags`, in a heap of its own.
pub fn dsv(
    device: &ID3D12Device,
    depth: &ID3D12Resource,
    flags: D3D12_DSV_FLAGS,
) -> (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE) {
    let heap = cpu_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
    let h = cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 0);
    // SAFETY: the texture's own description.
    let desc = unsafe { depth.GetDesc() };
    let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: if desc.SampleDesc.Count > 1 {
            D3D12_DSV_DIMENSION_TEXTURE2DMS
        } else {
            D3D12_DSV_DIMENSION_TEXTURE2D
        },
        Flags: flags,
        ..Default::default()
    };
    // SAFETY: live objects; the handle is in the heap.
    unsafe { device.CreateDepthStencilView(depth, Some(&view), h) };
    (heap, h)
}

/// A transition of subresource `sub` of `r`.
pub fn barrier_sub(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    sub: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                Subresource: sub,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: a live list and resource.
    unsafe { list.ResourceBarrier(std::slice::from_ref(&b)) };
    let t = std::mem::ManuallyDrop::into_inner(unsafe { b.Anonymous.Transition });
    drop(std::mem::ManuallyDrop::into_inner(t.pResource));
}

/// A transition of every subresource of `r`.
pub fn barrier(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    super::pipelines::transition(list, r, before, after);
}

/// A target's pixels copied to a buffer the CPU reads: the copy is
/// recorded by [`ReadBack::record`] (the target in `COPY_SOURCE`), the
/// bytes read after the list ran by [`ReadBack::pixels`].
pub struct ReadBack {
    pub buffer: ID3D12Resource,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub rows: u32,
    pub row_bytes: u64,
}

impl ReadBack {
    pub fn record(
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        t: &ID3D12Resource,
    ) -> Self {
        Self::record_sub(device, list, t, 0)
    }

    /// Subresource `sub`'s read-back (a plane of a depth-stencil texture).
    pub fn record_sub(
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        t: &ID3D12Resource,
        sub: u32,
    ) -> Self {
        // SAFETY: live objects; one subresource of a 2D texture.
        unsafe {
            let desc = t.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rows = 0u32;
            let mut row_bytes = 0u64;
            let mut total = 0u64;
            device.GetCopyableFootprints(
                &desc,
                sub,
                1,
                0,
                Some(&mut fp),
                Some(&mut rows),
                Some(&mut row_bytes),
                Some(&mut total),
            );
            let buffer = super::committed(
                device,
                D3D12_HEAP_TYPE_READBACK,
                total,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: fp,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: sub,
                },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
            drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            Self {
                buffer,
                footprint: fp,
                rows,
                row_bytes,
            }
        }
    }

    /// The rows' bytes, without the pitch's padding.
    pub fn pixels(&self) -> Vec<u8> {
        let pitch = self.footprint.Footprint.RowPitch as usize;
        let all = super::read(
            &self.buffer,
            self.footprint.Offset as usize,
            pitch * self.rows as usize,
        );
        (0..self.rows as usize)
            .flat_map(|r| all[r * pitch..r * pitch + self.row_bytes as usize].to_vec())
            .collect()
    }
}

/// Runs `list` (open) on a new direct queue and waits for it.
pub fn execute(device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    submit(&q, list, &f, 1);
    wait(&f, 1);
}

/// A buffer in an upload heap holding `bytes`.
pub fn upload_bytes(device: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
    let b = super::committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        bytes.len().max(4) as u64,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    super::write(&b, 0, bytes);
    b
}

/// The bytes of plain values.
pub fn bytes_of<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain values of `size_of::<T>() * len` bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

/// A vertex buffer view of `b` from `offset`.
pub fn vbv(b: &ID3D12Resource, offset: u64, size: u32, stride: u32) -> D3D12_VERTEX_BUFFER_VIEW {
    D3D12_VERTEX_BUFFER_VIEW {
        // SAFETY: a live buffer.
        BufferLocation: unsafe { b.GetGPUVirtualAddress() } + offset,
        SizeInBytes: size,
        StrideInBytes: stride,
    }
}

pub fn viewport(x: f32, y: f32, w: f32, h: f32) -> D3D12_VIEWPORT {
    D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }
}

pub fn rect(left: i32, top: i32, right: i32, bottom: i32) -> RECT {
    RECT {
        left,
        top,
        right,
        bottom,
    }
}

/// Sets one viewport and scissor of the whole `w` by `h`.
pub fn whole(list: &ID3D12GraphicsCommandList, (w, h): (u32, u32)) {
    // SAFETY: a live list.
    unsafe {
        list.RSSetViewports(&[viewport(0.0, 0.0, w as f32, h as f32)]);
        list.RSSetScissorRects(&[rect(0, 0, w as i32, h as i32)]);
    }
}

/// An input element.
pub fn element(
    name: &'static CStr,
    index: u32,
    format: DXGI_FORMAT,
    slot: u32,
    offset: u32,
    step: Option<u32>,
) -> D3D12_INPUT_ELEMENT_DESC {
    D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(name.as_ptr().cast()),
        SemanticIndex: index,
        Format: format,
        InputSlot: slot,
        AlignedByteOffset: offset,
        InputSlotClass: if step.is_some() {
            D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
        } else {
            D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA
        },
        InstanceDataStepRate: step.unwrap_or(0),
    }
}

/// A root signature of nothing but the input assembler.
pub fn ia_root(device: &ID3D12Device) -> ID3D12RootSignature {
    root_signature(
        device,
        &[],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    )
}

/// `CD3DX12_BLEND_DESC(D3D12_DEFAULT)`.
pub fn no_blend() -> D3D12_BLEND_DESC {
    let rt = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: false.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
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

/// A rasteriser of solid fill, no culling, depth clip on.
pub fn raster(cull: D3D12_CULL_MODE, front_ccw: bool) -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: cull,
        FrontCounterClockwise: front_ccw.into(),
        DepthClipEnable: true.into(),
        ..Default::default()
    }
}

/// A graphics pipeline's choices; [`Pso::make`] makes it through a
/// pipeline state stream (so depth bounds and both stencil masks can be
/// given).
#[derive(Clone)]
pub struct Pso<'a> {
    pub vs: Option<&'a Code>,
    pub ms: Option<&'a Code>,
    pub ps: Option<&'a Code>,
    pub input: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub targets: Vec<DXGI_FORMAT>,
    pub dsv: DXGI_FORMAT,
    pub samples: u32,
    pub sample_mask: u32,
    pub blend: D3D12_BLEND_DESC,
    pub raster: D3D12_RASTERIZER_DESC,
    pub depth: D3D12_DEPTH_STENCIL_DESC1,
    pub strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub flags: D3D12_PIPELINE_STATE_FLAGS,
}

impl Default for Pso<'_> {
    fn default() -> Self {
        Self {
            vs: None,
            ms: None,
            ps: None,
            input: Vec::new(),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            dsv: DXGI_FORMAT_UNKNOWN,
            samples: 1,
            sample_mask: u32::MAX,
            blend: no_blend(),
            raster: raster(D3D12_CULL_MODE_NONE, false),
            depth: D3D12_DEPTH_STENCIL_DESC1::default(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        }
    }
}

/// One subobject of a stream: its type, then its payload, aligned as
/// `d3dx12.h` aligns them.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

#[repr(C)]
struct Stream {
    root: Sub<*mut core::ffi::c_void>,
    first: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
    input: Sub<D3D12_INPUT_LAYOUT_DESC>,
    cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    dsv: Sub<DXGI_FORMAT>,
    samples: Sub<DXGI_SAMPLE_DESC>,
    flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
}

impl Pso<'_> {
    pub fn make(
        &self,
        device: &ID3D12Device,
        host: Host,
        rs: &ID3D12RootSignature,
    ) -> windows_core::Result<ID3D12PipelineState> {
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[..self.targets.len()].copy_from_slice(&self.targets);
        let none = D3D12_SHADER_BYTECODE::default();
        let (first_type, first) = match (self.vs, self.ms) {
            (Some(vs), _) => (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs.bytecode(host)),
            (None, Some(ms)) => (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms.bytecode(host)),
            (None, None) => panic!("a pipeline without a vertex or mesh shader"),
        };
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                rs.as_raw(),
            ),
            first: Sub(first_type, first),
            ps: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                self.ps.map_or(none, |p| p.bytecode(host)),
            ),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, self.blend),
            mask: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
                self.sample_mask,
            ),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, self.raster),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                self.depth,
            ),
            input: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
                D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: self.input.as_ptr(),
                    NumElements: self.input.len() as u32,
                },
            ),
            cut: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
                self.strip_cut,
            ),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                self.topology,
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                D3D12_RT_FORMAT_ARRAY {
                    RTFormats: formats,
                    NumRenderTargets: self.targets.len() as u32,
                },
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                self.dsv,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC {
                    Count: self.samples,
                    Quality: 0,
                },
            ),
            flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, self.flags),
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<Stream>(),
            pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
        };
        let device2: ID3D12Device2 = device.cast()?;
        // SAFETY: the stream points at live data.
        unsafe { device2.CreatePipelineState(&desc) }
    }
}

// ---------------------------------------------------------------------
// The shaders most tests draw with.

/// `POSITION` (three floats) and `COLOR` (four floats) in slot 0: 28
/// bytes a vertex.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Vertex {
    pub p: [f32; 3],
    pub c: [f32; 4],
}

pub const VERTEX_BYTES: u32 = 28;

pub fn v(x: f32, y: f32, z: f32, c: [f32; 4]) -> Vertex {
    Vertex { p: [x, y, z], c }
}

pub fn colored_input() -> Vec<D3D12_INPUT_ELEMENT_DESC> {
    vec![
        element(c"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, None),
        element(c"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, None),
    ]
}

/// Passes the position on as is and the colour unchanged (flat).
pub fn colored_vs() -> Code {
    Code {
        hlsl: hlsl(
            "struct O { float4 p : SV_Position; nointerpolation float4 c : COLOR; };
             O main(float3 p : POSITION, float4 c : COLOR) { O o; o.p = float4(p, 1); o.c = c; return o; }",
            "vs_5_1",
        ),
        spirv: wgsl(
            "struct O { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) c: vec4<f32> }
             @vertex fn main(@location(0) p: vec3<f32>, @location(1) c: vec4<f32>) -> O {
                 return O(vec4<f32>(p, 1.0), c);
             }",
            &["larp.in 0 0 POSITION", "larp.in 1 0 COLOR"],
        ),
    }
}

/// Writes the colour to target 0.
pub fn colored_ps() -> Code {
    Code {
        hlsl: hlsl(
            "float4 main(float4 p : SV_Position, nointerpolation float4 c : COLOR) : SV_Target { return c; }",
            "ps_5_1",
        ),
        spirv: wgsl(
            "@fragment fn main(@location(0) @interpolate(flat) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }",
            &[],
        ),
    }
}

/// The colour to target 0 and its blue, green, red, alpha to target 1.
pub fn two_targets_ps() -> Code {
    Code {
        hlsl: hlsl(
            "struct T { float4 a : SV_Target0; float4 b : SV_Target1; };
             T main(float4 p : SV_Position, nointerpolation float4 c : COLOR) { T t; t.a = c; t.b = c.bgra; return t; }",
            "ps_5_1",
        ),
        spirv: wgsl(
            "struct T { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
             @fragment fn main(@location(0) @interpolate(flat) c: vec4<f32>) -> T { return T(c, c.bgra); }",
            &[],
        ),
    }
}

/// A vertex buffer of `vertices` in an upload heap and its view.
pub fn vertices(
    device: &ID3D12Device,
    vertices: &[Vertex],
) -> (ID3D12Resource, D3D12_VERTEX_BUFFER_VIEW) {
    let b = upload_bytes(device, &bytes_of(vertices));
    let view = vbv(&b, 0, VERTEX_BYTES * vertices.len() as u32, VERTEX_BYTES);
    (b, view)
}

/// Clears each of `rtvs` to `color`.
pub fn clear(list: &ID3D12GraphicsCommandList, rtvs: &Rtvs, color: [f32; 4]) {
    for h in &rtvs.handles {
        // SAFETY: a live list and view.
        unsafe { list.ClearRenderTargetView(*h, &color, None) };
    }
}

/// Sets `topology` and the vertex buffer in slot 0.
pub fn ia(
    list: &ID3D12GraphicsCommandList,
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vb: &D3D12_VERTEX_BUFFER_VIEW,
) {
    // SAFETY: a live list.
    unsafe {
        list.IASetPrimitiveTopology(topology);
        list.IASetVertexBuffers(0, Some(std::slice::from_ref(vb)));
    }
}

/// The RGBA8 pixel at `(x, y)` of a `w`-wide image.
pub fn px(image: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * w + x) * 4) as usize;
    image[at..at + 4].try_into().unwrap()
}

/// Compares two images of `w`-wide RGBA8 pixels with a tolerance per
/// channel; on a mismatch, says where.
pub fn close(what: &str, a: &[u8], b: &[u8], w: u32, tolerance: u8) {
    assert_eq!(a.len(), b.len(), "{what}: sizes");
    let mut bad = Vec::new();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.abs_diff(*y) > tolerance {
            let p = (i / 4) as u32;
            bad.push(format!(
                "({}, {}) channel {}: {x} vs {y}",
                p % w,
                p / w,
                i % 4
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{what}: {} channels differ by more than {tolerance}:\n{}",
        bad.len(),
        bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}
