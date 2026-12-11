//! Draws against D3D12: each body runs on a real D3D12 device and on ours
//! (`d3d12_common`), the same picture drawn with HLSL on the one and WGSL
//! or SPIR-V text on the other, and the pixels read back must match.
//! Rasterisation rules are the same on both (one adapter), so flat
//! coloured geometry matches exactly; where interpolation or blending may
//! round differently in the last bit, a tolerance is stated.

mod d3d12_common;

use d3d12_common::draws::*;
use d3d12_common::pipelines::*;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 0.0];

/// A triangle of `c` at depth `z` from three corners.
fn tri(a: (f32, f32), b: (f32, f32), c: (f32, f32), z: f32, color: [f32; 4]) -> [Vertex; 3] {
    [
        v(a.0, a.1, z, color),
        v(b.0, b.1, z, color),
        v(c.0, c.1, z, color),
    ]
}

/// A rectangle of `c` at depth `z`, two triangles wound clockwise on
/// screen (D3D12's front faces by default).
fn quad(l: f32, t: f32, r: f32, b: f32, z: f32, color: [f32; 4]) -> Vec<Vertex> {
    let mut out = tri((l, t), (r, t), (l, b), z, color).to_vec();
    out.extend(tri((r, t), (r, b), (l, b), z, color));
    out
}

#[test]
fn a_triangle_covers_the_same_pixels_the_right_way_up_and_culls_by_winding() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut desc = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            raster: raster(D3D12_CULL_MODE_BACK, false),
            ..Default::default()
        };
        let cw_front = desc.make(device, host, &rs).expect("a pipeline");
        desc.raster = raster(D3D12_CULL_MODE_BACK, true);
        let ccw_front = desc.make(device, host, &rs).expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        // Red: the top-left corner, clockwise on screen. Green: the
        // bottom-right, counter-clockwise. Blue: a thin sliver along the
        // left edge low down, clockwise; an odd shape so that a flip or a
        // mirror shows.
        let mut all = tri((-1.0, 1.0), (0.0, 1.0), (-1.0, 0.0), 0.5, RED).to_vec();
        all.extend(tri((1.0, -1.0), (1.0, 0.0), (0.0, -1.0), 0.5, GREEN));
        all.extend(tri((-1.0, -0.25), (-0.5, -0.5), (-1.0, -1.0), 0.5, BLUE));
        let (_vb, view) = vertices(device, &all);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.SetPipelineState(&cw_front);
            list.DrawInstanced(9, 1, 0, 0);
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, None);
            list.SetPipelineState(&ccw_front);
            list.DrawInstanced(9, 1, 0, 0);
            barrier(
                &list,
                &a,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            barrier(
                &list,
                &b,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
        }
        let ra = ReadBack::record(device, &list, &a);
        let rb = ReadBack::record(device, &list, &b);
        execute(device, &list);
        (ra.pixels(), rb.pixels())
    });
    let Some((a, b)) = same("the triangles", &results) else {
        return;
    };
    let w = SIZE.0;
    // The picture is the right way up: red at the top left, blue low on
    // the left; the counter-clockwise green culled.
    assert_eq!(px(&a, w, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&a, w, 15, 0), [0, 0, 0, 0]);
    assert_eq!(px(&a, w, 0, 14), [0, 0, 255, 255]);
    assert_eq!(px(&a, w, 15, 15), [0, 0, 0, 0]);
    // With counter-clockwise front faces, only green is drawn.
    assert_eq!(px(&b, w, 0, 0), [0, 0, 0, 0]);
    assert_eq!(px(&b, w, 15, 15), [0, 255, 0, 255]);
    assert_eq!(px(&b, w, 0, 14), [0, 0, 0, 0]);
}

/// Runs `body` with an open direct list, executes it and gives what
/// `body` read back (its read-backs record their copies in it).
fn drawn<R>(device: &ID3D12Device, body: impl FnOnce(&ID3D12GraphicsCommandList) -> R) -> R {
    let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let r = body(&list);
    execute(device, &list);
    r
}

/// Moves `t` from `RENDER_TARGET` to `COPY_SOURCE` and records its read-back.
fn read_target(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    t: &ID3D12Resource,
) -> ReadBack {
    barrier(
        list,
        t,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    ReadBack::record(device, list, t)
}

// ---------------------------------------------------------------------
// Vertex and instance ids, input layouts, strips.

/// Writes `(SV_VertexID, SV_InstanceID, X, ROW)` to an integer target at
/// the pixel `(X, ROW)`, drawing points. Ours reads Vulkan's vertex and
/// instance indices less the draw's bases, as the translator's emitter
/// does.
fn ids_code() -> (Code, Code) {
    let vs = Code {
        hlsl: hlsl(
            "struct O { float4 p : SV_Position; nointerpolation uint4 c : COLOR; };
             O main(float x : X, float row : ROW, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
                 O o;
                 o.p = float4((x + 0.5) * 0.25 - 1, 1 - (row + 0.5) * 0.5, 0.5, 1);
                 o.c = uint4(vid, iid, (uint)x, (uint)row);
                 return o;
             }",
            "vs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability DrawParameters
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main \"main\" %x %row %vi %ii %bv %bi %pos %col
OpModuleProcessed \"larp.in 0 0 X\"
OpModuleProcessed \"larp.in 1 0 ROW\"
OpDecorate %x Location 0
OpDecorate %row Location 1
OpDecorate %vi BuiltIn VertexIndex
OpDecorate %ii BuiltIn InstanceIndex
OpDecorate %bv BuiltIn BaseVertex
OpDecorate %bi BuiltIn BaseInstance
OpDecorate %pos BuiltIn Position
OpDecorate %col Location 0
OpDecorate %col Flat
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%v4f = OpTypeVector %float 4
%v4u = OpTypeVector %uint 4
%pInF = OpTypePointer Input %float
%pInI = OpTypePointer Input %int
%pOutF = OpTypePointer Output %v4f
%pOutU = OpTypePointer Output %v4u
%x = OpVariable %pInF Input
%row = OpVariable %pInF Input
%vi = OpVariable %pInI Input
%ii = OpVariable %pInI Input
%bv = OpVariable %pInI Input
%bi = OpVariable %pInI Input
%pos = OpVariable %pOutF Output
%col = OpVariable %pOutU Output
%half = OpConstant %float 0.5
%quarter = OpConstant %float 0.25
%one = OpConstant %float 1.0
%main = OpFunction %void None %fn
%e = OpLabel
%xv = OpLoad %float %x
%rv = OpLoad %float %row
%x1 = OpFAdd %float %xv %half
%x2 = OpFMul %float %x1 %quarter
%nx = OpFSub %float %x2 %one
%r1 = OpFAdd %float %rv %half
%r2 = OpFMul %float %r1 %half
%ny = OpFSub %float %one %r2
%p = OpCompositeConstruct %v4f %nx %ny %half %one
OpStore %pos %p
%a = OpLoad %int %vi
%b = OpLoad %int %bv
%c = OpISub %int %a %b
%d = OpLoad %int %ii
%f = OpLoad %int %bi
%g = OpISub %int %d %f
%vu = OpBitcast %uint %c
%iu = OpBitcast %uint %g
%xu = OpConvertFToU %uint %xv
%ru = OpConvertFToU %uint %rv
%cv = OpCompositeConstruct %v4u %vu %iu %xu %ru
OpStore %col %cv
OpReturn
OpFunctionEnd
",
        ),
    };
    let ps = Code {
        hlsl: hlsl(
            "uint4 main(float4 p : SV_Position, nointerpolation uint4 c : COLOR) : SV_Target { return c; }",
            "ps_5_1",
        ),
        spirv: wgsl(
            "@fragment fn main(@location(0) @interpolate(flat) c: vec4<u32>) -> @location(0) vec4<u32> { return c; }",
            &[],
        ),
    };
    (vs, ps)
}

/// The `(x, y)` pixel of an image of `w`-wide four-dword pixels.
fn px4(image: &[u8], w: u32, x: u32, y: u32) -> [u32; 4] {
    let at = ((y * w + x) * 16) as usize;
    std::array::from_fn(|i| {
        u32::from_le_bytes(image[at + 4 * i..at + 4 * i + 4].try_into().unwrap())
    })
}

fn index_view(b: &ID3D12Resource, size: u32, format: DXGI_FORMAT) -> D3D12_INDEX_BUFFER_VIEW {
    D3D12_INDEX_BUFFER_VIEW {
        // SAFETY: a live buffer.
        BufferLocation: unsafe { b.GetGPUVirtualAddress() },
        SizeInBytes: size,
        Format: format,
    }
}

#[test]
fn shaders_see_d3d12_s_vertex_and_instance_ids_with_base_vertex_and_start_instance() {
    const SIZE: (u32, u32) = (8, 4);
    let (vs, ps) = ids_code();
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: vec![
                element(c"X", 0, DXGI_FORMAT_R32_FLOAT, 0, 0, None),
                element(c"ROW", 0, DXGI_FORMAT_R32_FLOAT, 1, 0, Some(1)),
            ],
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            targets: vec![DXGI_FORMAT_R32G32B32A32_UINT],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R32G32B32A32_UINT, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let xs: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let rows: Vec<f32> = (0..4).map(|i| i as f32).collect();
        let xb = upload_bytes(device, &bytes_of(&xs));
        let rb = upload_bytes(device, &bytes_of(&rows));
        // A word before the indices: the draw starts at index 1.
        let indices: [u16; 6] = [9, 0, 3, 1, 2, 0];
        let ib = upload_bytes(device, &bytes_of(&indices));
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            list.IASetVertexBuffers(0, Some(&[vbv(&xb, 0, 32, 4), vbv(&rb, 0, 16, 4)]));
            list.IASetIndexBuffer(Some(&index_view(&ib, 12, DXGI_FORMAT_R16_UINT)));
            // Indices 0 3 1 2 from base vertex 2: columns 2 5 3 4; two
            // instances from 1: rows 1 and 2.
            list.DrawIndexedInstanced(4, 2, 1, 2, 1);
            // Vertices 5 6 7, instance 3: row 3.
            list.DrawInstanced(3, 1, 5, 3);
            // Vertices 0 1, instance 0: row 0.
            list.DrawInstanced(2, 1, 0, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let Some(image) = same("vertex and instance ids", &results) else {
        return;
    };
    let w = SIZE.0;
    // D3D12's ids (as its driver gives them here): an indexed draw's
    // vertex id is the index, without the base vertex; a draw's counts
    // from 0, not from its start vertex; instance ids start at 0 whatever
    // the start instance. Vulkan's indices less the bases are the same.
    assert_eq!(px4(&image, w, 5, 1), [3, 0, 5, 1]);
    assert_eq!(px4(&image, w, 4, 2), [2, 1, 4, 2]);
    assert_eq!(px4(&image, w, 0, 0), [0, 0, 0, 0]);
    assert_eq!(px4(&image, w, 1, 0), [1, 0, 1, 0]);
    assert_eq!(px4(&image, w, 5, 3), [0, 0, 5, 3]);
    assert_eq!(px4(&image, w, 7, 3), [2, 0, 7, 3]);
}

#[test]
fn several_vertex_buffers_at_offsets_with_an_instance_step_rate_feed_the_input_layout() {
    const SIZE: (u32, u32) = (16, 16);
    let vs = Code {
        hlsl: hlsl(
            "struct O { float4 p : SV_Position; nointerpolation float4 c : COLOR; };
             O main(float2 p : POSITION, float4 c : COLOR, float2 o : OFFSET) {
                 O r; r.p = float4(p + o, 0.5, 1); r.c = c; return r;
             }",
            "vs_5_1",
        ),
        spirv: wgsl(
            "struct O { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) c: vec4<f32> }
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec4<f32>, @location(2) o: vec2<f32>) -> O {
                 return O(vec4<f32>(p + o, 0.5, 1.0), c);
             }",
            &[
                "larp.in 0 0 POSITION",
                "larp.in 1 0 COLOR",
                "larp.in 2 0 OFFSET",
            ],
        ),
    };
    let ps = colored_ps();
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: vec![
                element(c"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, None),
                element(c"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, Some(2)),
                element(c"OFFSET", 0, DXGI_FORMAT_R32G32_FLOAT, 2, 8, Some(1)),
            ],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // Slot 0 at byte 64 of its buffer: a small triangle at the top left.
        let mut positions = vec![0f32; 16];
        positions.extend([-1.0, 1.0, -0.5, 1.0, -1.0, 0.5]);
        let pb = upload_bytes(device, &bytes_of(&positions));
        // Slot 1 at byte 4: two colours, each for two instances.
        let colors: [u32; 3] = [0xdead_beef, 0xff00_80ff, 0xff40_ff00];
        let cb = upload_bytes(device, &bytes_of(&colors));
        // Slot 2: 16-byte records, the offset at byte 8 of each.
        let offsets: [f32; 16] = [
            9.0, 9.0, 0.0, 0.0, 9.0, 9.0, 1.0, 0.0, 9.0, 9.0, 0.0, -1.0, 9.0, 9.0, 1.0, -1.0,
        ];
        let ob = upload_bytes(device, &bytes_of(&offsets));
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.IASetVertexBuffers(
                0,
                Some(&[vbv(&pb, 64, 24, 8), vbv(&cb, 4, 8, 4), vbv(&ob, 0, 64, 16)]),
            );
            list.DrawInstanced(3, 4, 0, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let Some(image) = same("vertex buffers", &results) else {
        return;
    };
    // Instances 0 and 1 (top) in the first colour, 2 and 3 in the second.
    assert_eq!(px(&image, 16, 0, 0), [0xff, 0x80, 0x00, 0xff]);
    assert_eq!(px(&image, 16, 8, 0), [0xff, 0x80, 0x00, 0xff]);
    assert_eq!(px(&image, 16, 0, 8), [0x00, 0xff, 0x40, 0xff]);
    assert_eq!(px(&image, 16, 8, 8), [0x00, 0xff, 0x40, 0xff]);
    assert_eq!(px(&image, 16, 7, 7), [0, 0, 0, 0]);
}

#[test]
fn a_strip_cut_index_restarts_triangle_strips_of_both_index_sizes() {
    const SIZE: (u32, u32) = (16, 8);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut desc = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF,
            ..Default::default()
        };
        let cut16 = desc.make(device, host, &rs).expect("a pipeline");
        desc.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
        let cut32 = desc.make(device, host, &rs).expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        // Two quads as strips (top left, top right, bottom left, bottom
        // right), a gap between them.
        let (_vb, view) = vertices(
            device,
            &[
                v(-1.0, 1.0, 0.5, RED),
                v(-0.25, 1.0, 0.5, RED),
                v(-1.0, -1.0, 0.5, RED),
                v(-0.25, -1.0, 0.5, RED),
                v(0.25, 1.0, 0.5, GREEN),
                v(1.0, 1.0, 0.5, GREEN),
                v(0.25, -1.0, 0.5, GREEN),
                v(1.0, -1.0, 0.5, GREEN),
            ],
        );
        let i16: [u16; 10] = [0, 1, 2, 3, 0xffff, 4, 5, 6, 7, 0];
        let i32: [u32; 9] = [0, 1, 2, 3, 0xffff_ffff, 4, 5, 6, 7];
        let b16 = upload_bytes(device, &bytes_of(&i16));
        let b32 = upload_bytes(device, &bytes_of(&i32));
        // SAFETY: live objects.
        let (ra, rb) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, &view);
            list.SetPipelineState(&cut16);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.IASetIndexBuffer(Some(&index_view(&b16, 18, DXGI_FORMAT_R16_UINT)));
            list.DrawIndexedInstanced(9, 1, 0, 0, 0);
            list.SetPipelineState(&cut32);
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, None);
            list.IASetIndexBuffer(Some(&index_view(&b32, 36, DXGI_FORMAT_R32_UINT)));
            list.DrawIndexedInstanced(9, 1, 0, 0, 0);
            (read_target(device, list, &a), read_target(device, list, &b))
        });
        (ra.pixels(), rb.pixels())
    });
    let Some((a, b)) = same("strips", &results) else {
        return;
    };
    for image in [&a, &b] {
        assert_eq!(px(image, 16, 0, 0), [255, 0, 0, 255]);
        assert_eq!(px(image, 16, 15, 7), [0, 255, 0, 255]);
        // The gap: no triangle joins the strips.
        assert_eq!(px(image, 16, 8, 4), [0, 0, 0, 0]);
    }
}

// ---------------------------------------------------------------------
// Depth, stencil, blending, multisampling, scissors, rasteriser state.

fn face(func: D3D12_COMPARISON_FUNC, pass: D3D12_STENCIL_OP) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: pass,
        StencilFunc: func,
    }
}

/// A depth-stencil state: depth tested with `func` where given (written
/// where `write`), stencil tested with `stencil` on both faces where
/// given, depth bounds tested where `bounds`.
fn depth_state(
    func: Option<D3D12_COMPARISON_FUNC>,
    write: bool,
    stencil: Option<D3D12_DEPTH_STENCILOP_DESC>,
    bounds: bool,
) -> D3D12_DEPTH_STENCIL_DESC1 {
    let keep = face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_KEEP);
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: func.is_some().into(),
        DepthWriteMask: if write {
            D3D12_DEPTH_WRITE_MASK_ALL
        } else {
            D3D12_DEPTH_WRITE_MASK_ZERO
        },
        DepthFunc: func.unwrap_or(D3D12_COMPARISON_FUNC_ALWAYS),
        StencilEnable: stencil.is_some().into(),
        StencilReadMask: 0xff,
        StencilWriteMask: 0xff,
        FrontFace: stencil.unwrap_or(keep),
        BackFace: stencil.unwrap_or(keep),
        DepthBoundsTestEnable: bounds.into(),
    }
}

/// Whether `device` sets different front and back stencil references
/// (`OPTIONS14`).
fn independent_stencil_refs(device: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS14::default();
    // SAFETY: a live device and a structure of the feature's size.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS14,
            std::ptr::from_mut(&mut o).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS14>() as u32,
        )
    }
    .is_ok_and(|()| o.IndependentFrontAndBackStencilRefMaskSupported.as_bool())
}

#[test]
fn an_indexed_draw_reads_no_index_past_its_view() {
    const SIZE: (u32, u32) = (8, 8);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let geometry = quad(-1.0, 1.0, 1.0, -1.0, 0.5, RED);
        let (_vb, vb) = vertices(device, &geometry);
        // Two triangles' indices in the buffer, one in the view.
        let indices = upload_bytes(device, &bytes_of(&[0u16, 1, 2, 3, 4, 5]));
        let view = index_view(&indices, 6, DXGI_FORMAT_R16_UINT);
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.IASetIndexBuffer(Some(&view));
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawIndexedInstanced(6, 1, 0, 0, 0);
            // Wholly past the view: nothing.
            list.DrawIndexedInstanced(3, 1, 3, 0, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let Some(image) = same("indices past the view", &results) else {
        return;
    };
    let w = SIZE.0;
    // The first triangle (top left) only.
    assert_eq!(px(&image, w, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&image, w, 7, 7), [0, 0, 0, 0]);
}

/// Indices past the index buffer view are fetched as index 0 on D3D12:
/// points from vertex 0 where the view ends early. On a device with
/// robust buffer access ours does the same; without, it draws no index
/// past the view (said on stderr, not failed).
#[test]
fn indices_past_the_view_are_index_zero() {
    const SIZE: (u32, u32) = (8, 8);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // Points at the centres of pixels (0, 0), (2, 2), (4, 4).
        let at = |p: f32| -1.0 + (2.0 * p + 1.0) / 8.0;
        let points = [
            v(at(0.0), -at(0.0), 0.5, GREEN),
            v(at(2.0), -at(2.0), 0.5, RED),
            v(at(4.0), -at(4.0), 0.5, BLUE),
        ];
        let (_vb, vb) = vertices(device, &points);
        // The view holds indices 1 and 2; the draw reads three.
        let indices = upload_bytes(device, &bytes_of(&[1u16, 2, 0, 0]));
        let view = index_view(&indices, 4, DXGI_FORMAT_R16_UINT);
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &vb);
            list.IASetIndexBuffer(Some(&view));
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawIndexedInstanced(3, 1, 0, 0, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let w = SIZE.0;
    for (host, image) in &results {
        let zero = px(image, w, 0, 0);
        eprintln!("{host:?}: pixel (0, 0) {zero:?}");
        assert_eq!(px(image, w, 2, 2), [255, 0, 0, 255], "{host:?}: index 1");
        assert_eq!(px(image, w, 4, 4), [0, 0, 255, 255], "{host:?}: index 2");
    }
    // Robust access is on unless `LARP_VK_ROBUST=0` turns it off.
    if std::env::var("LARP_VK_ROBUST").map_or(true, |v| v.trim() != "0") {
        same("indices past the view", &results);
    }
}

/// Whether `device` takes a depth bias from the list (`OPTIONS16`).
fn dynamic_depth_bias(device: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: a live device and a structure of the feature's size.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            std::ptr::from_mut(&mut o).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
        )
    }
    .is_ok_and(|()| o.DynamicDepthBiasSupported.as_bool())
}

#[test]
fn a_depth_bias_the_list_sets_holds_until_the_pipeline_state_is_set_again() {
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT;
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        if !dynamic_depth_bias(device) {
            eprintln!("no dynamic depth bias on {host:?}");
            return None;
        }
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            dsv: DS,
            depth: depth_state(Some(D3D12_COMPARISON_FUNC_LESS), false, None, false),
            flags: D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let other = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            dsv: DS,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let d = depth_buffer(device, DS, SIZE);
        let (_dh, dview) = dsv(device, &d, D3D12_DSV_FLAG_NONE);
        // Three quads at the depth the buffer is cleared to: drawn only
        // where a bias brings them nearer.
        let mut geometry = quad(-1.0, 1.0, 0.0, 0.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, 0.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 0.0, 0.0, -1.0, 0.5, BLUE));
        let (_vb, vb) = vertices(device, &geometry);
        // SAFETY: live objects.
        Some(
            drawn(device, |list| unsafe {
                let l9: ID3D12GraphicsCommandList9 = list.cast().expect("a list");
                clear(list, &views, CLEAR);
                list.ClearDepthStencilView(dview, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.SetGraphicsRootSignature(&rs);
                list.SetPipelineState(&pso);
                whole(list, SIZE);
                ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
                list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&dview));
                // Nearer by a bias: drawn.
                l9.RSSetDepthBias(-1000.0, 0.0, 0.0);
                list.DrawInstanced(6, 1, 0, 0);
                // The pipeline state set again: its own bias (none), not drawn.
                // (Another one first: real D3D12 on the driver this was written on
                // keeps the list's bias where the same pipeline state is set twice
                // in a row, which the specification's own example says it may not:
                // DirectX-Specs, *VulkanOn12*, DDI 0099.)
                list.SetPipelineState(&other);
                list.SetPipelineState(&pso);
                list.DrawInstanced(6, 1, 6, 0);
                // A slope-scaled bias does nothing to a flat quad; a constant
                // one draws it.
                l9.RSSetDepthBias(0.0, 0.0, -4.0);
                l9.RSSetDepthBias(-2000.0, 0.0, 0.0);
                list.DrawInstanced(6, 1, 12, 0);
                read_target(device, list, &t)
            })
            .pixels(),
        )
    });
    let Some(Some(image)) = same("a dynamic depth bias", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(px(&image, w, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&image, w, 15, 0), [0, 0, 0, 0]);
    assert_eq!(px(&image, w, 0, 15), [0, 0, 255, 255]);
}

#[test]
fn depth_tests_and_writes_stencil_references_per_face_and_depth_bounds_match() {
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D24_UNORM_S8_UINT;
    let (vs, ps) = (colored_vs(), colored_ps());
    // Different front and back references where real D3D12 sets them
    // (ours always does); one reference for both where it does not.
    let independent = std::sync::atomic::AtomicBool::new(true);
    let results = run(|host, device| {
        use std::sync::atomic::Ordering::Relaxed;
        if host == Host::D3d12 {
            independent.store(independent_stencil_refs(device), Relaxed);
        }
        let independent = independent.load(Relaxed);
        eprintln!("front and back stencil references on {host:?}: {independent}");
        let rs = ia_root(device);
        let base = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            dsv: DS,
            ..Default::default()
        };
        let make = |depth| {
            Pso {
                depth,
                ..base.clone()
            }
            .make(device, host, &rs)
            .expect("a pipeline")
        };
        let replace = face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE);
        let equal = face(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_KEEP);
        let write = make(depth_state(
            Some(D3D12_COMPARISON_FUNC_LESS),
            true,
            Some(replace),
            false,
        ));
        let stencil = make(depth_state(
            Some(D3D12_COMPARISON_FUNC_LESS),
            false,
            Some(equal),
            false,
        ));
        let bounds = make(depth_state(None, false, None, true));
        let less = make(depth_state(
            Some(D3D12_COMPARISON_FUNC_LESS),
            false,
            None,
            false,
        ));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let d = depth_buffer(device, DS, SIZE);
        let (_dh, dview) = dsv(device, &d, D3D12_DSV_FLAG_NONE);
        // The top half at depth 0.25: its left half wound clockwise (front
        // faces), its right half counter-clockwise (back faces).
        let mut geometry = quad(-1.0, 1.0, 0.0, 0.0, 0.25, RED);
        geometry.extend(tri((0.0, 1.0), (0.0, 0.0), (1.0, 1.0), 0.25, RED));
        geometry.extend(tri((1.0, 1.0), (0.0, 0.0), (1.0, 0.0), 0.25, RED));
        let all_green = geometry.len() as u32;
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.1, GREEN));
        let left_blue = geometry.len() as u32;
        geometry.extend(quad(-1.0, 1.0, -0.5, -1.0, 0.9, BLUE));
        let all_white = geometry.len() as u32;
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.3, WHITE));
        let (_vb, view) = vertices(device, &geometry);
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.ClearDepthStencilView(
                dview,
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                0.5,
                0,
                None,
            );
            list.SetGraphicsRootSignature(&rs);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&dview));
            // Depth 0.25 and stencil 3 (front) or 5 (back) in the top half.
            list.SetPipelineState(&write);
            if independent {
                let l8: ID3D12GraphicsCommandList8 = list.cast().expect("a list");
                l8.OMSetFrontAndBackStencilRef(3, 5);
            } else {
                list.OMSetStencilRef(5);
            }
            list.DrawInstanced(12, 1, 0, 0);
            // Green where the stencil is 5 and the depth past 0.1.
            list.SetPipelineState(&stencil);
            list.OMSetStencilRef(5);
            list.DrawInstanced(6, 1, all_green, 0);
            // Blue on the left where the depth is between 0.2 and 0.3.
            list.SetPipelineState(&bounds);
            let l1: ID3D12GraphicsCommandList1 = list.cast().expect("a list");
            l1.OMSetDepthBounds(0.2, 0.3);
            list.DrawInstanced(6, 1, left_blue, 0);
            // White where the depth is past 0.3: what no draw wrote.
            list.SetPipelineState(&less);
            list.DrawInstanced(6, 1, all_white, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let Some(image) = same("depth and stencil", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(px(&image, w, 0, 0), [0, 0, 255, 255], "depth bounds pass");
    assert_eq!(
        px(&image, w, 15, 0),
        [0, 255, 0, 255],
        "back faces' reference"
    );
    if independent.into_inner() {
        assert_eq!(
            px(&image, w, 6, 0),
            [255, 0, 0, 255],
            "front faces' reference"
        );
    }
    assert_eq!(px(&image, w, 0, 15), [255, 255, 255, 255], "depth written");
    assert_eq!(px(&image, w, 15, 15), [255, 255, 255, 255]);
}

fn blend_target(
    enable: bool,
    src: D3D12_BLEND,
    dst: D3D12_BLEND,
    mask: D3D12_COLOR_WRITE_ENABLE,
) -> D3D12_RENDER_TARGET_BLEND_DESC {
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: enable.into(),
        LogicOpEnable: false.into(),
        SrcBlend: src,
        DestBlend: dst,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: mask.0 as u8,
    }
}

#[test]
fn a_blend_factor_independent_blending_on_two_targets_and_a_write_mask_match() {
    const SIZE: (u32, u32) = (4, 4);
    let (vs, ps) = (colored_vs(), two_targets_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut blend = no_blend();
        blend.IndependentBlendEnable = true.into();
        blend.RenderTarget[0] = blend_target(
            true,
            D3D12_BLEND_BLEND_FACTOR,
            D3D12_BLEND_INV_BLEND_FACTOR,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        );
        blend.RenderTarget[1] = blend_target(
            true,
            D3D12_BLEND_SRC_ALPHA,
            D3D12_BLEND_INV_SRC_ALPHA,
            D3D12_COLOR_WRITE_ENABLE(
                D3D12_COLOR_WRITE_ENABLE_RED.0 | D3D12_COLOR_WRITE_ENABLE_GREEN.0,
            ),
        );
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM; 2],
            blend,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        let k = |x: u32| x as f32 / 255.0;
        let color = [k(128), k(64), k(32), k(128)];
        let (_vb, view) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, color));
        // SAFETY: live objects.
        let (ra, rb) = drawn(device, |list| unsafe {
            clear(list, &views, [k(64), k(128), k(192), 1.0]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(2, Some(views.handles.as_ptr()), false, None);
            list.OMSetBlendFactor(Some(&[0.5, 0.25, 1.0, 0.0]));
            list.DrawInstanced(6, 1, 0, 0);
            (read_target(device, list, &a), read_target(device, list, &b))
        });
        (ra.pixels(), rb.pixels())
    });
    // The blend units round their products in the last bit as the
    // hardware does; both hosts run on one, so they agree, but neither
    // specification pins the rounding: one step is allowed.
    for (host, (a, b)) in &results {
        eprintln!("blending on {host:?}: {:?} {:?}", &a[..4], &b[..4]);
    }
    let Some((_, (a0, b0))) = results.first() else {
        return;
    };
    for (_, (a, b)) in &results[1..] {
        close("target 0", a, a0, SIZE.0, 1);
        close("target 1", b, b0, SIZE.0, 1);
    }
    let (a, b) = &results.last().unwrap().1;
    // 128 * 0.5 + 64 * 0.5, 64 * 0.25 + 128 * 0.75, 32 * 1 + 192 * 0,
    // alpha one and zero.
    close("target 0", &px(a, 4, 1, 1), &[96, 112, 32, 128], 1, 1);
    // Blue and alpha masked: the clear's; red and green blended by alpha
    // one half.
    close("target 1", &px(b, 4, 2, 2), &[48, 96, 192, 255], 1, 1);
}

#[test]
fn an_alpha_only_target_takes_the_alpha_of_clears_and_draws() {
    // A mask drawn into an `A8_UNORM` target, as an interface draws the
    // region its scrolled text shows through: the target keeps alpha,
    // not red.
    const SIZE: (u32, u32) = (4, 4);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_A8_UNORM],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // The left half.
        let (_vb, view) = vertices(
            device,
            &quad(-1.0, 1.0, 0.0, -1.0, 0.5, [0.25, 0.5, 0.75, 0.6]),
        );
        // SAFETY: live objects.
        let back = drawn(device, |list| unsafe {
            clear(list, &views, [0.9, 0.9, 0.9, 0.25]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(views.handles.as_ptr()), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            read_target(device, list, &t)
        });
        back.pixels()
    });
    let Some(texels) = same("an alpha-only target", &results) else {
        return;
    };
    assert_eq!(texels.len(), 16, "one byte a texel");
    // 0.6 and 0.25 of 255.
    for row in texels.chunks(4) {
        assert_eq!(row, [153, 153, 64, 64]);
    }
}

#[test]
fn alpha_to_coverage_on_a_multisampled_target_resolves_alike() {
    const SIZE: (u32, u32) = (16, 4);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut blend = no_blend();
        blend.AlphaToCoverageEnable = true.into();
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            samples: 4,
            blend,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let ms = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 4);
        let single = texture(
            device,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SIZE,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        );
        let views = rtvs(device, &[&ms]);
        // Four bands of alpha 0, 0.25, 0.5 and 1.
        let mut geometry = Vec::new();
        for (i, alpha) in [0.0, 0.25, 0.5, 1.0].into_iter().enumerate() {
            let l = -1.0 + 0.5 * i as f32;
            geometry.extend(quad(l, 1.0, l + 0.5, -1.0, 0.5, [1.0, 1.0, 1.0, alpha]));
        }
        let (_vb, view) = vertices(device, &geometry);
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, [0.0, 0.0, 0.0, 1.0]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(24, 1, 0, 0);
            barrier(
                list,
                &ms,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
            );
            list.ResolveSubresource(&single, 0, &ms, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
            barrier(
                list,
                &single,
                D3D12_RESOURCE_STATE_RESOLVE_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            ReadBack::record(device, list, &single)
        })
        .pixels()
    });
    for (host, image) in &results {
        eprintln!("alpha to coverage on {host:?}: {:?}", &image[..64]);
    }
    let Some((_, first)) = results.first() else {
        return;
    };
    // Which samples a fraction of coverage lights is the driver's
    // dithering, which its D3D12 and Vulkan drivers need not share: each
    // pixel may differ by a sample (64 of 255), the mean of each band by
    // a little; the bands of no and full coverage exactly.
    let mean = |image: &[u8], band: u32| -> f64 {
        let mut sum = 0u32;
        for y in 0..SIZE.1 {
            for x in band * 4..band * 4 + 4 {
                sum += u32::from(px(image, SIZE.0, x, y)[0]);
            }
        }
        f64::from(sum) / 16.0
    };
    for (host, image) in &results[1..] {
        close("alpha to coverage", image, first, SIZE.0, 64);
        for band in 0..4 {
            let (a, b) = (mean(image, band), mean(first, band));
            assert!(
                (a - b).abs() <= 8.0,
                "band {band} on {host:?}: mean {a} against {b}"
            );
        }
    }
    let image = &results.last().unwrap().1;
    assert_eq!(px(image, SIZE.0, 0, 0), [0, 0, 0, 255]);
    assert_eq!(px(image, SIZE.0, 15, 3), [255, 255, 255, 255]);
    assert!((mean(image, 2) - 127.5).abs() <= 33.0);
}

#[test]
fn scissors_and_viewports_with_offsets_clip_alike_and_an_empty_scissor_draws_nothing() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // The upper left half of the viewport, then all of it twice.
        let mut geometry = tri((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), 0.5, RED).to_vec();
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.5, BLUE));
        let (_vb, view) = vertices(device, &geometry);
        // SAFETY: live objects.
        drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            // Two viewports and scissors; the shader writes no viewport
            // index, so the first is drawn: the bottom right quarter,
            // clipped at x 10.
            list.RSSetViewports(&[viewport(8.0, 8.0, 8.0, 8.0), viewport(0.0, 0.0, 8.0, 8.0)]);
            list.RSSetScissorRects(&[rect(10, 8, 16, 16), rect(0, 0, 16, 16)]);
            list.DrawInstanced(3, 1, 0, 0);
            // The top left quarter, clipped to 4 by 4.
            list.RSSetViewports(&[viewport(0.0, 0.0, 8.0, 8.0)]);
            list.RSSetScissorRects(&[rect(0, 0, 4, 4)]);
            list.DrawInstanced(6, 1, 3, 0);
            // An empty scissor: nothing.
            list.RSSetViewports(&[viewport(0.0, 0.0, 16.0, 16.0)]);
            list.RSSetScissorRects(&[rect(5, 5, 5, 9)]);
            list.DrawInstanced(6, 1, 9, 0);
            read_target(device, list, &t)
        })
        .pixels()
    });
    let Some(image) = same("scissors and viewports", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(px(&image, w, 10, 8), [255, 0, 0, 255]);
    assert_eq!(px(&image, w, 9, 8), [0, 0, 0, 0], "scissored");
    assert_eq!(px(&image, w, 15, 15), [0, 0, 0, 0], "the lower right half");
    assert_eq!(px(&image, w, 3, 3), [0, 255, 0, 255]);
    assert_eq!(px(&image, w, 4, 3), [0, 0, 0, 0]);
    assert!(image.chunks(4).all(|p| p[2] == 0), "nothing blue");
}

#[test]
fn wireframe_and_depth_bias_rasterise_alike() {
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT;
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let base = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        };
        let mut wire = base.clone();
        wire.raster.FillMode = D3D12_FILL_MODE_WIREFRAME;
        let wire = wire.make(device, host, &rs).expect("a pipeline");
        let depth = Pso {
            dsv: DS,
            depth: depth_state(Some(D3D12_COMPARISON_FUNC_LESS), true, None, false),
            ..base.clone()
        };
        let flat = depth.make(device, host, &rs).expect("a pipeline");
        let mut biased = depth.clone();
        biased.raster.DepthBias = -10_000;
        let biased = biased.make(device, host, &rs).expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        let d = depth_buffer(device, DS, SIZE);
        let (_dh, dview) = dsv(device, &d, D3D12_DSV_FLAG_NONE);
        let mut geometry = tri((-0.8, 0.8), (0.9, 0.3), (-0.2, -0.9), 0.5, WHITE).to_vec();
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.5, GREEN));
        // Behind the green by less than the bias: drawn with it.
        geometry.extend(quad(-1.0, 1.0, 1.0, 0.0, 0.5002, RED));
        // Behind what the red wrote, without bias: not drawn.
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.5001, BLUE));
        let (_vb, view) = vertices(device, &geometry);
        // SAFETY: live objects.
        let (ra, rb) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.ClearDepthStencilView(dview, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            list.SetGraphicsRootSignature(&rs);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &view);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.SetPipelineState(&wire);
            list.DrawInstanced(3, 1, 0, 0);
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, Some(&dview));
            list.SetPipelineState(&flat);
            list.DrawInstanced(6, 1, 3, 0);
            list.SetPipelineState(&biased);
            list.DrawInstanced(6, 1, 9, 0);
            list.SetPipelineState(&flat);
            list.DrawInstanced(6, 1, 15, 0);
            (read_target(device, list, &a), read_target(device, list, &b))
        });
        (ra.pixels(), rb.pixels())
    });
    let Some((wire, bias)) = same("wireframe and depth bias", &results) else {
        return;
    };
    let lit = wire.chunks(4).filter(|p| p[0] != 0).count();
    assert!(lit > 20 && lit < 100, "{lit} pixels of lines");
    assert_eq!(px(&bias, 16, 0, 0), [255, 0, 0, 255], "the bias");
    assert_eq!(px(&bias, 16, 0, 15), [0, 255, 0, 255], "the green");
}

/// Writes the colour's red, green and blue to target 0 and its alpha as
/// the depth (`SV_Depth`).
fn depth_out_ps() -> Code {
    Code {
        hlsl: hlsl(
            "struct O { float4 c : SV_Target; float d : SV_Depth; };
             O main(float4 p : SV_Position, nointerpolation float4 c : COLOR) { O o; o.c = float4(c.rgb, 1); o.d = c.a; return o; }",
            "ps_5_1",
        ),
        spirv: wgsl(
            "struct O { @location(0) c: vec4<f32>, @builtin(frag_depth) d: f32 }
             @fragment fn main(@location(0) @interpolate(flat) c: vec4<f32>) -> O { return O(vec4<f32>(c.rgb, 1.0), c.a); }",
            &[],
        ),
    }
}

/// D3D12 clamps every depth to the viewport's range, clipped or not
/// (a pixel shader's depth too), and clips only with `DepthClipEnable`.
/// Before clipping was set apart from clamping, a clipped draw's depth
/// was not clamped here, and a pixel shader's depth past the range was
/// written as it was.
#[test]
fn depth_is_clamped_to_the_viewport_s_range_and_clipped_only_where_the_rasterizer_clips() {
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT;
    let (vs, ps, depth_ps) = (colored_vs(), colored_ps(), depth_out_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let make = |ps: &Code, clip: bool| {
            let mut p = Pso {
                vs: Some(&vs),
                ps: Some(ps),
                input: colored_input(),
                dsv: DS,
                depth: depth_state(Some(D3D12_COMPARISON_FUNC_ALWAYS), true, None, false),
                ..Default::default()
            };
            p.raster.DepthClipEnable = clip.into();
            p.make(device, host, &rs).expect("a pipeline")
        };
        let (clipped, unclipped) = (make(&ps, true), make(&ps, false));
        let (clipped_depth, unclipped_depth) = (make(&depth_ps, true), make(&depth_ps, false));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let d = depth_buffer(device, DS, SIZE);
        let (_dh, dview) = dsv(device, &d, D3D12_DSV_FLAG_NONE);
        // Top left: a shader's depth past the far end; top right and
        // bottom left: geometry past the far plane; bottom right: before
        // the near plane, written as the alpha where a shader writes it.
        let mut geometry = quad(-1.0, 1.0, 0.0, 0.0, 0.5, [1.0, 0.0, 0.0, 0.95]);
        geometry.extend(quad(0.0, 1.0, 1.0, 0.0, 0.5, [0.0, 1.0, 0.0, 0.05]));
        geometry.extend(quad(0.0, 1.0, 1.0, 0.0, 1.5, GREEN));
        geometry.extend(quad(-1.0, 0.0, 0.0, -1.0, 1.5, BLUE));
        geometry.extend(quad(0.0, 0.0, 1.0, -1.0, -0.5, WHITE));
        let (_vb, vb) = vertices(device, &geometry);
        let (image, depth) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.ClearDepthStencilView(dview, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            list.SetGraphicsRootSignature(&rs);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                MinDepth: 0.25,
                MaxDepth: 0.75,
                ..viewport(0.0, 0.0, SIZE.0 as f32, SIZE.1 as f32)
            }]);
            list.RSSetScissorRects(&[rect(0, 0, SIZE.0 as i32, SIZE.1 as i32)]);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&dview));
            // A shader's depth, clipping on: clamped to 0.75.
            list.SetPipelineState(&clipped_depth);
            list.DrawInstanced(6, 1, 0, 0);
            // A shader's depth, clipping off: clamped to 0.25.
            list.SetPipelineState(&unclipped_depth);
            list.DrawInstanced(6, 1, 6, 0);
            // Past the far plane, clipping on: not drawn over the green.
            list.SetPipelineState(&clipped);
            list.DrawInstanced(6, 1, 12, 0);
            // Past the far plane, clipping off: drawn, at 0.75.
            list.SetPipelineState(&unclipped);
            list.DrawInstanced(6, 1, 18, 0);
            // Before the near plane, clipping off: drawn, at 0.25.
            list.DrawInstanced(6, 1, 24, 0);
            barrier(
                list,
                &d,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            (
                read_target(device, list, &t),
                ReadBack::record(device, list, &d),
            )
        });
        let depth: Vec<u32> = depth
            .pixels()
            .chunks(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let corner = |x: u32, y: u32| f32::from_bits(depth[(y * SIZE.0 + x) as usize]);
        let colours =
            [(0, 0), (15, 0), (0, 15), (15, 15)].map(|(x, y)| px(&image.pixels(), 16, x, y));
        let depths = [(0, 0), (15, 0), (0, 15), (15, 15)].map(|(x, y)| corner(x, y));
        (colours, depths)
    });
    let Some((colours, depths)) = same("depth clip and clamp", &results) else {
        return;
    };
    assert_eq!(depths, [0.75, 0.25, 0.75, 0.25]);
    assert_eq!(
        colours,
        [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255]
        ]
    );
}

// ---------------------------------------------------------------------
// Textures through the heap, and what interrupts a rendering scope.

/// A range of one descriptor of `kind` at register 0, no flags (samplers
/// take no data flags).
fn one(kind: D3D12_DESCRIPTOR_RANGE_TYPE) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    }
}

/// A table of `ranges` the pixel shader sees.
fn pixel_table(ranges: &[D3D12_DESCRIPTOR_RANGE1]) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        ..table(ranges)
    }
}

/// Samples texture `t0` with sampler `s0` at the pixel's centre over 4:
/// on a target of the texture's size, each pixel its texel. Ours reads
/// the texture's and the sampler's heap indices from the pixel block
/// (`heap_sampler`), or the texture's alone and the pixel stage's first
/// immediate sampler.
fn sampling_ps(heap_sampler: bool) -> Code {
    let hlsl_src = "Texture2D t : register(t0); SamplerState s : register(s0);
        float4 main(float4 p : SV_Position, nointerpolation float4 c : COLOR) : SV_Target {
            return t.SampleLevel(s, p.xy * 0.25, 0);
        }";
    let (notes, push, sampler) = if heap_sampler {
        (
            "OpModuleProcessed \"larp.block 8 0\"",
            "%Push = OpTypeStruct %uint %uint
OpMemberDecorate %Push 0 Offset 128
OpMemberDecorate %Push 1 Offset 132
%smpArr = OpTypeRuntimeArray %smpT
%pSmps = OpTypePointer UniformConstant %smpArr
%smp = OpVariable %pSmps UniformConstant
OpDecorate %smp DescriptorSet 7
OpDecorate %smp Binding 0
OpDecorate %sidx NonUniform
OpDecorate %ps NonUniform",
            "%psi = OpAccessChain %pPushU %pc %c1
%sidx = OpLoad %uint %psi
%ps = OpAccessChain %pSmp %smp %sidx
%s = OpLoad %smpT %ps",
        )
    } else {
        (
            "OpModuleProcessed \"larp.block 4 0\"
OpModuleProcessed \"larp.samplers 1\"",
            "%Push = OpTypeStruct %uint
OpMemberDecorate %Push 0 Offset 128
%smp = OpVariable %pSmp UniformConstant
OpDecorate %smp DescriptorSet 9
OpDecorate %smp Binding 0",
            "%s = OpLoad %smpT %smp",
        )
    };
    let text = format!(
        "OpCapability Shader
OpCapability RuntimeDescriptorArray
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main \"main\" %fc %out %pc %tex %smp
OpExecutionMode %main OriginUpperLeft
{notes}
OpDecorate %fc BuiltIn FragCoord
OpDecorate %out Location 0
OpDecorate %Push Block
OpDecorate %tex DescriptorSet 0
OpDecorate %tex Binding 0
OpDecorate %ti NonUniform
OpDecorate %pt NonUniform
OpDecorate %t NonUniform
OpDecorate %s NonUniform
OpDecorate %sim NonUniform
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v2f = OpTypeVector %float 2
%v4f = OpTypeVector %float 4
%img = OpTypeImage %float 1 0 0 0 1 0
%imgArr = OpTypeRuntimeArray %img
%smpT = OpTypeSampler
%si = OpTypeSampledImage %img
%pImgs = OpTypePointer UniformConstant %imgArr
%pImg = OpTypePointer UniformConstant %img
%pSmp = OpTypePointer UniformConstant %smpT
{push}
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pIn4 = OpTypePointer Input %v4f
%pOut4 = OpTypePointer Output %v4f
%fc = OpVariable %pIn4 Input
%out = OpVariable %pOut4 Output
%pc = OpVariable %pPush PushConstant
%tex = OpVariable %pImgs UniformConstant
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%quarter = OpConstant %float 0.25
%zero = OpConstant %float 0.0
%main = OpFunction %void None %fn
%e = OpLabel
%pti = OpAccessChain %pPushU %pc %c0
%ti = OpLoad %uint %pti
%pt = OpAccessChain %pImg %tex %ti
%t = OpLoad %img %pt
{sampler}
%sim = OpSampledImage %si %t %s
%f = OpLoad %v4f %fc
%x = OpCompositeExtract %float %f 0
%y = OpCompositeExtract %float %f 1
%u = OpFMul %float %x %quarter
%v = OpFMul %float %y %quarter
%uv = OpCompositeConstruct %v2f %u %v
%col = OpImageSampleExplicitLod %v4f %sim %uv Lod %zero
OpStore %out %col
OpReturn
OpFunctionEnd
"
    );
    Code {
        hlsl: hlsl(hlsl_src, "ps_5_1"),
        spirv: spirv(&text),
    }
}

/// A 4 by 4 RGBA8 texture holding `texels` (row by row), in
/// `PIXEL_SHADER_RESOURCE` once `list` has run.
fn uploaded_texture(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texels: &[u32; 16],
) -> (ID3D12Resource, ID3D12Resource) {
    let t = texture(
        device,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        (4, 4),
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let mut rows = vec![0u8; 256 * 4];
    for r in 0..4 {
        rows[r * 256..r * 256 + 16].copy_from_slice(&bytes_of(&texels[r * 4..r * 4 + 4]));
    }
    let up = upload_bytes(device, &rows);
    // SAFETY: live objects; the footprint lies in the buffer.
    unsafe {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
        drop(std::mem::ManuallyDrop::into_inner(src.pResource));
    }
    barrier(
        list,
        &t,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    (t, up)
}

fn point_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: D3D12_FLOAT32_MAX,
        ..Default::default()
    }
}

#[test]
fn a_texture_is_sampled_through_a_view_in_the_heap_with_a_heap_sampler_and_a_static_one() {
    const SIZE: (u32, u32) = (4, 4);
    let vs = colored_vs();
    let (heap_ps, static_ps) = (sampling_ps(true), sampling_ps(false));
    let texels: [u32; 16] = std::array::from_fn(|i| 0xff00_0000 | (i as u32 * 0x0011_0d07));
    let results = run(|host, device| {
        let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
        let smp = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER)];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let heap_rs = root_signature(device, &[pixel_table(&srv), pixel_table(&smp)], &[], flags);
        let mut fixed = static_sampler(0);
        fixed.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        fixed.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        let static_rs = root_signature(device, &[pixel_table(&srv)], &[fixed], flags);
        let base = Pso {
            vs: Some(&vs),
            input: colored_input(),
            ..Default::default()
        };
        let heap_pso = Pso {
            ps: Some(&heap_ps),
            ..base.clone()
        }
        .make(device, host, &heap_rs)
        .expect("a pipeline");
        let static_pso = Pso {
            ps: Some(&static_ps),
            ..base.clone()
        }
        .make(device, host, &static_rs)
        .expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, WHITE));
        let views_heap = view_heap(device, host, 8).expect("a view heap");
        // SAFETY: plain object creation.
        let samplers: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a sampler heap");
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (tex, _up) = uploaded_texture(device, &list, &texels);
        // SAFETY: live objects; the handles lie in their heaps.
        let (ra, rb) = unsafe {
            device.CreateShaderResourceView(
                &tex,
                None,
                cpu_at(
                    device,
                    &views_heap,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    3,
                ),
            );
            device.CreateSampler(
                &point_sampler(),
                cpu_at(device, &samplers, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 2),
            );
            let smp_inc = u64::from(
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
            );
            let smp_at = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: samplers.GetGPUDescriptorHandleForHeapStart().ptr + 2 * smp_inc,
            };
            clear(&list, &views, CLEAR);
            list.SetDescriptorHeaps(&[Some(views_heap.clone()), Some(samplers.clone())]);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.SetGraphicsRootSignature(&heap_rs);
            list.SetPipelineState(&heap_pso);
            list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &views_heap, 3));
            list.SetGraphicsRootDescriptorTable(1, smp_at);
            list.DrawInstanced(6, 1, 0, 0);
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, None);
            list.SetGraphicsRootSignature(&static_rs);
            list.SetPipelineState(&static_pso);
            list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &views_heap, 3));
            list.DrawInstanced(6, 1, 0, 0);
            (
                read_target(device, &list, &a),
                read_target(device, &list, &b),
            )
        };
        execute(device, &list);
        (ra.pixels(), rb.pixels())
    });
    let Some((a, b)) = same("sampled", &results) else {
        return;
    };
    assert_eq!(a, bytes_of(&texels), "through the heap's sampler");
    assert_eq!(b, bytes_of(&texels), "through the static sampler");
}

/// Loads texel `p.xy` of texture `t0` (through a table at the pixel
/// block's start) and writes it to target 0: the float of a depth plane,
/// or (`uint`) the stencil of a stencil plane, which D3D12's views give
/// as green.
fn plane_fetch_ps(uint: bool) -> Code {
    let hlsl_src = if uint {
        "Texture2D<uint2> t : register(t0);
         uint main(float4 p : SV_Position) : SV_Target { return t.Load(int3(p.xy, 0)).g; }"
    } else {
        "Texture2D<float> t : register(t0);
         float main(float4 p : SV_Position) : SV_Target { return t.Load(int3(p.xy, 0)); }"
    };
    // The texel's vector: the float one the position is read as, or one
    // of its own.
    let (ty, comp, texel, vec4) = if uint {
        ("%uint", 1, "%v4u", "%v4u = OpTypeVector %uint 4")
    } else {
        ("%float", 0, "%v4f", "")
    };
    let text = format!(
        "OpCapability Shader
OpCapability RuntimeDescriptorArray
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main \"main\" %fc %out %pc %tex
OpExecutionMode %main OriginUpperLeft
OpModuleProcessed \"larp.block 4 0\"
OpDecorate %fc BuiltIn FragCoord
OpDecorate %out Location 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 128
OpDecorate %tex DescriptorSet 0
OpDecorate %tex Binding 0
OpDecorate %ti NonUniform
OpDecorate %pt NonUniform
OpDecorate %t NonUniform
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v2f = OpTypeVector %float 2
%v2u = OpTypeVector %uint 2
%v4f = OpTypeVector %float 4
{vec4}
%img = OpTypeImage {ty} 1 0 0 0 1 0
%imgArr = OpTypeRuntimeArray %img
%pImgs = OpTypePointer UniformConstant %imgArr
%pImg = OpTypePointer UniformConstant %img
%Push = OpTypeStruct %uint
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pIn4 = OpTypePointer Input %v4f
%pOutT = OpTypePointer Output {ty}
%fc = OpVariable %pIn4 Input
%out = OpVariable %pOutT Output
%pc = OpVariable %pPush PushConstant
%tex = OpVariable %pImgs UniformConstant
%c0 = OpConstant %uint 0
%main = OpFunction %void None %fn
%e = OpLabel
%pti = OpAccessChain %pPushU %pc %c0
%ti = OpLoad %uint %pti
%pt = OpAccessChain %pImg %tex %ti
%t = OpLoad %img %pt
%f = OpLoad %v4f %fc
%x = OpCompositeExtract %float %f 0
%y = OpCompositeExtract %float %f 1
%xy = OpCompositeConstruct %v2f %x %y
%ixy = OpConvertFToU %v2u %xy
%texel = OpImageFetch {texel} %t %ixy Lod %c0
%v = OpCompositeExtract {ty} %texel {comp}
OpStore %out %v
OpReturn
OpFunctionEnd
"
    );
    Code {
        hlsl: hlsl(hlsl_src, "ps_5_1"),
        spirv: spirv(&text),
    }
}

/// Runs one draw writing one plane of a depth-stencil texture, then
/// (with that plane moved to `DEPTH_READ | PIXEL_SHADER_RESOURCE` and a
/// view read-only for it) a draw writing the other plane while its pixel
/// shader reads the first; gives the target the shader wrote and the
/// other plane's bytes. `read_depth`: the depth plane is the one read.
fn one_plane_read_one_written(
    host: Host,
    device: &ID3D12Device,
    read_depth: bool,
) -> (Vec<u8>, Vec<u8>) {
    const SIZE: (u32, u32) = (8, 8);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    let vs = colored_vs();
    let ps = plane_fetch_ps(!read_depth);
    let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
    let rs = root_signature(device, &[pixel_table(&srv)], &[], flags);
    let target_format = if read_depth {
        DXGI_FORMAT_R32_FLOAT
    } else {
        DXGI_FORMAT_R32_UINT
    };
    let replace = face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE);
    let base = Pso {
        vs: Some(&vs),
        input: colored_input(),
        dsv: DS,
        targets: vec![],
        ..Default::default()
    };
    // The first draw: the plane the shader reads later, written.
    let first = Pso {
        depth: if read_depth {
            depth_state(Some(D3D12_COMPARISON_FUNC_ALWAYS), true, None, false)
        } else {
            depth_state(None, false, Some(replace), false)
        },
        ..base.clone()
    }
    .make(device, host, &rs)
    .expect("a pipeline");
    // The second: the other plane written, this one only read (stencil
    // tested for equality where stencil is the one read).
    let second = Pso {
        ps: Some(&ps),
        targets: vec![target_format],
        depth: if read_depth {
            depth_state(
                Some(D3D12_COMPARISON_FUNC_ALWAYS),
                false,
                Some(replace),
                false,
            )
        } else {
            depth_state(
                Some(D3D12_COMPARISON_FUNC_ALWAYS),
                true,
                Some(face(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_KEEP)),
                false,
            )
        },
        ..base.clone()
    }
    .make(device, host, &rs)
    .expect("a pipeline");
    let t = render_target(device, target_format, SIZE, 1);
    let views = rtvs(device, &[&t]);
    let d = texture(
        device,
        DXGI_FORMAT_R32G8X24_TYPELESS,
        SIZE,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let dsvs = cpu_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2);
    let dsv_at = |slot, flags| {
        let h = cpu_at(device, &dsvs, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, slot);
        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DS,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: flags,
            ..Default::default()
        };
        // SAFETY: live objects; the handle is in the heap.
        unsafe { device.CreateDepthStencilView(&d, Some(&desc), h) };
        h
    };
    let writable = dsv_at(0, D3D12_DSV_FLAG_NONE);
    let read_only = dsv_at(
        1,
        if read_depth {
            D3D12_DSV_FLAG_READ_ONLY_DEPTH
        } else {
            D3D12_DSV_FLAG_READ_ONLY_STENCIL
        },
    );
    let heap = view_heap(device, host, 4).expect("a view heap");
    let (plane, srv_format) = if read_depth {
        (0, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
    } else {
        (1, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: srv_format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: plane,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: live objects; the handle is in the heap.
    unsafe {
        device.CreateShaderResourceView(
            &d,
            Some(&srv_desc),
            cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2),
        )
    };
    // The first draw covers the left half, the second all.
    let mut geometry = quad(-1.0, 1.0, 0.0, -1.0, 0.625, WHITE);
    geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.375, WHITE));
    let (_vb, vb) = vertices(device, &geometry);
    let other = 1 - plane;
    let read = D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    // SAFETY: live objects.
    let (colour, written) = drawn(device, |list| unsafe {
        list.ClearRenderTargetView(views.handles[0], &CLEAR, None);
        list.ClearDepthStencilView(
            writable,
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            0.0,
            0,
            None,
        );
        list.SetDescriptorHeaps(&heaps_of(&heap));
        list.SetGraphicsRootSignature(&rs);
        whole(list, SIZE);
        ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
        list.OMSetStencilRef(9);
        list.OMSetRenderTargets(0, None, false, Some(&writable));
        list.SetPipelineState(&first);
        list.DrawInstanced(6, 1, 0, 0);
        barrier_sub(list, &d, plane, D3D12_RESOURCE_STATE_DEPTH_WRITE, read);
        list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &heap, 2));
        list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&read_only));
        list.SetPipelineState(&second);
        list.DrawInstanced(6, 1, 6, 0);
        barrier_sub(
            list,
            &d,
            other,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (
            read_target(device, list, &t),
            ReadBack::record_sub(device, list, &d, other),
        )
    });
    (colour.pixels(), written.pixels())
}

/// D3D12's depth-stencil views make depth and stencil read-only each
/// apart: a draw may write stencil through a view of read-only depth
/// while its pixel shader reads the depth plane, and the reverse. Each
/// plane is attached here in a layout of its own use; one write bit for
/// both attached the plane read as writable, in another layout than the
/// one its shader view names (an error of the validation layer).
#[test]
fn a_draw_writes_one_plane_of_a_depth_stencil_target_while_its_shader_reads_the_other() {
    const W: u32 = 8;
    let dwords = |b: &[u8]| -> Vec<u32> {
        b.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let at = |x: u32| (x + W * 3) as usize;
    let results = run(|host, device| one_plane_read_one_written(host, device, true));
    if let Some((colour, stencil)) = same("depth read, stencil written", &results) {
        let depth = dwords(&colour);
        assert_eq!(
            f32::from_bits(depth[at(0)]),
            0.625,
            "the depth drawn first, read"
        );
        assert_eq!(f32::from_bits(depth[at(7)]), 0.0, "the depth cleared, read");
        assert!(
            stencil.iter().all(|&s| s == 9),
            "stencil written everywhere"
        );
    }
    let results = run(|host, device| one_plane_read_one_written(host, device, false));
    if let Some((colour, depth)) = same("stencil read, depth written", &results) {
        let stencil = dwords(&colour);
        assert_eq!(stencil[at(0)], 9, "the stencil drawn first, read");
        assert_eq!(stencil[at(7)], 0, "not drawn where the stencil test fails");
        let depth = dwords(&depth);
        assert_eq!(f32::from_bits(depth[at(0)]), 0.375, "depth written");
        assert_eq!(f32::from_bits(depth[at(7)]), 0.0, "depth not written");
    }
}

/// A texture of `desc` placed at the start of a heap of its own (a heap
/// of non-target textures, zeroed as D3D12 makes heaps), in `state`.
fn placed_texture(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> (ID3D12Heap, ID3D12Resource) {
    // SAFETY: plain object creation.
    unsafe {
        let info = device.GetResourceAllocationInfo(0, &[*desc]);
        let mut made_heap: Option<ID3D12Heap> = None;
        device
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: info.SizeInBytes,
                    Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                },
                &mut made_heap,
            )
            .expect("a heap");
        let heap = made_heap.expect("a heap");
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreatePlacedResource(&heap, 0, desc, state, None, &mut made)
            .expect("a placed texture");
        (heap, made.expect("a placed texture"))
    }
}

/// A texture no command ever wrote reads as zeros, as a new D3D12 texture
/// does: copied from in the list that first touches it (each mip and
/// slice), placed in a new heap, and sampled by a shader through the heap
/// without any list touching it at all. Before, a new texture was in
/// `UNDEFINED` until the first list touching it moved it, and one only
/// sampled was read in `UNDEFINED`.
#[test]
fn a_texture_never_written_reads_as_zeros_copied_or_sampled() {
    const SIZE: (u32, u32) = (8, 8);
    let vs = colored_vs();
    let ps = plane_fetch_ps(false);
    let results = run(|host, device| {
        // Copied: two mips of two slices, in `COPY_SOURCE` from the start.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 2,
            MipLevels: 2,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut copied: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateCommittedResource(
                &heap(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                None,
                &mut copied,
            )
        }
        .expect("a texture");
        let copied = copied.expect("a texture");
        let (_heap, placed) = placed_texture(
            device,
            &D3D12_RESOURCE_DESC {
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..desc
            },
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        // Sampled: never named by a command.
        let sampled = texture(
            device,
            DXGI_FORMAT_R32_FLOAT,
            SIZE,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
        let rs = root_signature(device, &[pixel_table(&srv)], &[], flags);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R32_FLOAT],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R32_FLOAT, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let heap = view_heap(device, host, 2).expect("a view heap");
        // SAFETY: live objects; the handle is in the heap.
        unsafe {
            device.CreateShaderResourceView(
                &sampled,
                None,
                cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1),
            )
        };
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, WHITE));
        // SAFETY: live objects.
        let (subs, placed_back, drawn_back) = drawn(device, |list| unsafe {
            let subs: Vec<ReadBack> = (0..4)
                .map(|sub| ReadBack::record_sub(device, list, &copied, sub))
                .collect();
            let placed_back = ReadBack::record(device, list, &placed);
            list.ClearRenderTargetView(views.handles[0], &[1.0, 1.0, 1.0, 1.0], None);
            list.SetDescriptorHeaps(&heaps_of(&heap));
            list.SetGraphicsRootSignature(&rs);
            list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &heap, 1));
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            (subs, placed_back, read_target(device, list, &t))
        });
        let subs: Vec<Vec<u8>> = subs.iter().map(ReadBack::pixels).collect();
        (subs, placed_back.pixels(), drawn_back.pixels())
    });
    let Some((subs, placed, sampled)) = same("textures never written", &results) else {
        return;
    };
    for (i, s) in subs.iter().enumerate() {
        assert!(
            s.iter().all(|&b| b == 0),
            "subresource {i} of the copied texture"
        );
    }
    assert!(placed.iter().all(|&b| b == 0), "the placed texture");
    assert!(sampled.iter().all(|&b| b == 0), "the sampled texture");
}

/// A texture placed on heap memory a texture of a list still running used,
/// sampled by a shader through the heap before any list touches it: D3D12
/// gives contents (undefined) and no error. The host starts it after the
/// work submitted before it, so the draw reads it in its home layout and
/// the validation layer, which reports a read of a texture in
/// `UNDEFINED`, says nothing; the contents are not compared.
#[test]
fn a_texture_placed_on_memory_used_before_is_sampled_before_any_list_touches_it() {
    const SIZE: (u32, u32) = (8, 8);
    let vs = colored_vs();
    let ps = plane_fetch_ps(false);
    let results = run(|host, device| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: SIZE.0.into(),
            Height: SIZE.1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let (memory, first) = placed_texture(device, &desc, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // The first texture read by a list still running when the second
        // is placed on its memory (both kept: D3D12 lets placed resources
        // alias).
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let (_a, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _back = ReadBack::record(device, &l, &first);
        submit(&q, &l, &f, 1);
        let mut second: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation, where the first one was.
        unsafe {
            device.CreatePlacedResource(
                &memory,
                0,
                &desc,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
                &mut second,
            )
        }
        .expect("a texture placed where the first was");
        let second = second.expect("a placed texture");
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
        let rs = root_signature(device, &[pixel_table(&srv)], &[], flags);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R32_FLOAT],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R32_FLOAT, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let heap = view_heap(device, host, 2).expect("a view heap");
        // SAFETY: live objects; the handle is in the heap.
        unsafe {
            device.CreateShaderResourceView(
                &second,
                None,
                cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1),
            )
        };
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, WHITE));
        // SAFETY: live objects; the second texture is named by no command.
        let drawn_back = drawn(device, |list| unsafe {
            list.ClearRenderTargetView(views.handles[0], &[1.0, 1.0, 1.0, 1.0], None);
            list.SetDescriptorHeaps(&heaps_of(&heap));
            list.SetGraphicsRootSignature(&rs);
            list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &heap, 1));
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            read_target(device, list, &t)
        });
        wait(&f, 1);
        drop(first);
        drawn_back.pixels().len()
    });
    same("the drawn picture's size", &results);
}

#[test]
fn a_scope_interrupted_by_copies_keeps_every_pixel_drawn_before_and_after() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let snapshot = texture(
            device,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SIZE,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let views = rtvs(device, &[&t]);
        let mut geometry = quad(-1.0, 1.0, 0.0, -1.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, -1.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 1.0, 1.0, 0.5, 0.5, BLUE));
        let (_vb, vb) = vertices(device, &geometry);
        let src = upload_bytes(device, &[7; 64]);
        let dst = output(device, 16);
        // SAFETY: live objects.
        let (rt, rs_) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            // A copy out of the target between two draws into it.
            barrier(
                list,
                &t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyResource(&snapshot, &t);
            barrier(
                list,
                &t,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            list.DrawInstanced(6, 1, 6, 0);
            // A copy of nothing drawn, no barrier on the target.
            list.CopyBufferRegion(&dst, 0, &src, 0, 64);
            list.DrawInstanced(6, 1, 12, 0);
            barrier(
                list,
                &snapshot,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            (
                read_target(device, list, &t),
                ReadBack::record(device, list, &snapshot),
            )
        });
        (rt.pixels(), rs_.pixels())
    });
    let Some((image, snap)) = same("draw, copy, draw", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(px(&snap, w, 0, 8), [255, 0, 0, 255]);
    assert_eq!(px(&snap, w, 15, 8), [0, 0, 0, 0]);
    assert_eq!(px(&image, w, 0, 8), [255, 0, 0, 255], "the first draw kept");
    assert_eq!(px(&image, w, 15, 8), [0, 255, 0, 255], "the second");
    assert_eq!(px(&image, w, 0, 0), [0, 0, 255, 255], "the third");
    assert_eq!(px(&image, w, 15, 15), [0, 255, 0, 255]);
}

/// A transition of every subresource of `r` with `flags` (the halves of
/// a split barrier).
fn split(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_BARRIER_FLAGS,
) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: flags,
        ..Default::default()
    };
    barrier.Anonymous.Transition = std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        StateBefore: before,
        StateAfter: after,
    });
    // SAFETY: a live list and resource.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

#[test]
fn markers_targets_set_again_and_barriers_vulkan_needs_none_of_keep_one_scope() {
    use larp_vk::d3d12::draw::{End, list_scope_counts};
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        // Read by nothing; its barriers are what the test is about.
        let sampled = texture(
            device,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SIZE,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        let mut geometry = quad(-1.0, 1.0, 0.0, 0.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, 0.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 0.0, 0.0, -1.0, 0.5, BLUE));
        geometry.extend(quad(0.0, 0.0, 1.0, -1.0, 0.5, WHITE));
        let (_vb, vb) = vertices(device, &geometry);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let text = "marker\0"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<u8>>();
        // SAFETY: live objects; the marker's bytes live across the calls.
        let (ra, rb) = unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            // Markers, and the same target set again.
            list.BeginEvent(0, Some(text.as_ptr().cast()), text.len() as u32);
            list.SetMarker(0, Some(text.as_ptr().cast()), text.len() as u32);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 6, 0);
            list.EndEvent();
            // A transition from reads to reads, and the begin half of a
            // split one.
            barrier(
                &list,
                &sampled,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            split(
                &list,
                &sampled,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY,
            );
            list.DrawInstanced(6, 1, 12, 0);
            // Another target: a scope of its own.
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, None);
            list.DrawInstanced(6, 1, 18, 0);
            split(
                &list,
                &sampled,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_BARRIER_FLAG_END_ONLY,
            );
            (
                read_target(device, &list, &a),
                read_target(device, &list, &b),
            )
        };
        execute(device, &list);
        if host == Host::Vulkan {
            let n = list_scope_counts(&list).expect("a list of ours");
            assert_eq!(n.begun, 2, "{n:?}");
            assert_eq!(n.ended_by(End::Targets), 1, "{n:?}");
            assert_eq!(n.ended_by(End::Barrier), 1, "{n:?}");
            assert_eq!(n.ended(), 2, "{n:?}");
            assert_eq!(n.kept_by(End::Marker), 3, "{n:?}");
            assert_eq!(n.kept_by(End::Targets), 1, "{n:?}");
            assert_eq!(n.kept_by(End::Barrier), 2, "{n:?}");
        }
        (ra.pixels(), rb.pixels())
    });
    let Some((a, b)) = same("draws between calls that keep a scope", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(px(&a, w, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&a, w, 15, 0), [0, 255, 0, 255]);
    assert_eq!(px(&a, w, 0, 15), [0, 0, 255, 255]);
    assert_eq!(px(&a, w, 15, 15), [0, 0, 0, 0]);
    assert_eq!(px(&b, w, 15, 15), [255, 255, 255, 255]);
    assert_eq!(px(&b, w, 0, 0), [0, 0, 0, 0]);
}

/// A time stamp between two draws is written inside the scope, its reset
/// ahead of the list; the same query written again in the recording ends
/// the scope (it needs a reset between the writes). Run twice, the list's
/// stamps are reset each time and rise; the targets are drawn whole.
#[test]
fn time_stamps_between_draws_keep_the_scope_and_rise_each_run() {
    use larp_vk::d3d12::draw::{End, list_scope_counts};
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a]);
        let mut geometry = quad(-1.0, 1.0, 0.0, 0.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, 0.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 0.0, 0.0, -1.0, 0.5, BLUE));
        let (_vb, vb) = vertices(device, &geometry);
        let mut made: Option<ID3D12QueryHeap> = None;
        // SAFETY: a plain creation.
        unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2,
                    NodeMask: 0,
                },
                &mut made,
            )
        }
        .expect("a query heap");
        let heap = made.expect("a query heap");
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            16,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects, alive until the work has run.
        let ra = unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            list.DrawInstanced(6, 1, 6, 0);
            // Written again: Vulkan resets it first, outside the scope.
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            list.DrawInstanced(6, 1, 12, 0);
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &back, 0);
            let ra = read_target(device, &list, &a);
            // Back to a target, for the second run.
            barrier(
                &list,
                &a,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            ra
        };
        let stamps = || {
            let b = read(&back, 0, 16);
            let w = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
            (w(0), w(1))
        };
        execute(device, &list);
        let first = stamps();
        // Run again, closed as it is.
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // SAFETY: a closed list of the queue's type, on live objects.
        unsafe {
            q.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            q.Signal(&f, 1).expect("signalled");
        }
        wait(&f, 1);
        let second = stamps();
        if host == Host::Vulkan {
            let n = list_scope_counts(&list).expect("a list of ours");
            assert_eq!(n.begun, 2, "{n:?}");
            // The second write of query 0 and the resolve.
            assert_eq!(n.ended_by(End::Query), 2, "{n:?}");
            // The first write of query 0 and the write of query 1.
            assert_eq!(n.kept_by(End::Query), 2, "{n:?}");
        }
        let rising = |(t0, t1): (u64, u64)| t0 != 0 && t0 <= t1;
        (
            rising(first),
            rising(second),
            second.0 > first.1,
            ra.pixels(),
        )
    });
    let Some((first, second, later, pixels)) = same("time stamps between draws", &results) else {
        return;
    };
    assert!(first && second && later, "{first} {second} {later}");
    let w = SIZE.0;
    assert_eq!(px(&pixels, w, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&pixels, w, 15, 0), [0, 255, 0, 255]);
    assert_eq!(px(&pixels, w, 0, 15), [0, 0, 255, 255]);
}

#[test]
fn clears_of_the_targets_drawn_to_between_draws_stay_in_the_scope_and_match() {
    use larp_vk::d3d12::draw::{End, list_scope_counts};
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D32_FLOAT;
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            dsv: DS,
            depth: depth_state(Some(D3D12_COMPARISON_FUNC_LESS), true, None, false),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let d = depth_buffer(device, DS, SIZE);
        let (_dh, dview) = dsv(device, &d, D3D12_DSV_FLAG_NONE);
        let mut geometry = quad(-1.0, 1.0, 1.0, -1.0, 0.5, RED);
        geometry.extend(quad(-1.0, 1.0, 1.0, -1.0, 0.7, GREEN));
        let (_vb, vb) = vertices(device, &geometry);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let read = unsafe {
            clear(&list, &views, CLEAR);
            list.ClearDepthStencilView(dview, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&dview));
            // Red at 0.5 everywhere.
            list.DrawInstanced(6, 1, 0, 0);
            // The left half's depth back to 1, a blue square on the right.
            list.ClearDepthStencilView(
                dview,
                D3D12_CLEAR_FLAG_DEPTH,
                1.0,
                0,
                Some(&[rect(0, 0, 8, 16)]),
            );
            list.ClearRenderTargetView(views.handles[0], &BLUE, Some(&[rect(10, 2, 14, 6)]));
            // Green at 0.7: drawn on the left only.
            list.DrawInstanced(6, 1, 6, 0);
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if host == Host::Vulkan {
            let n = list_scope_counts(&list).expect("a list of ours");
            assert_eq!(n.begun, 1, "{n:?}");
            assert_eq!(n.kept_by(End::Clear), 2, "{n:?}");
            assert_eq!(n.ended(), 1, "{n:?}");
        }
        read.pixels()
    });
    let Some(image) = same("clears between draws", &results) else {
        return;
    };
    let w = SIZE.0;
    assert_eq!(
        px(&image, w, 2, 8),
        [0, 255, 0, 255],
        "drawn past the cleared depth"
    );
    assert_eq!(
        px(&image, w, 15, 15),
        [255, 0, 0, 255],
        "kept by the depth test"
    );
    assert_eq!(px(&image, w, 11, 3), [0, 0, 255, 255], "the cleared square");
}

#[test]
fn pipelines_whose_targets_differ_from_those_bound_draw_what_d3d12_draws() {
    use larp_vk::d3d12::draw::{End, list_scope_counts};
    const SIZE: (u32, u32) = (8, 8);
    const RGBA: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
    let (vs, one, two) = (colored_vs(), colored_ps(), two_targets_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let base = Pso {
            vs: Some(&vs),
            ps: Some(&two),
            input: colored_input(),
            ..Default::default()
        };
        let make = |p: Pso| p.make(device, host, &rs).expect("a pipeline");
        // One target declared, two bound: the second is not written.
        let fewer = make(Pso {
            ps: Some(&one),
            targets: vec![RGBA],
            ..base.clone()
        });
        // The first slot without a format, two bound: only the second.
        // (D3D12 wants the slot's write mask 0 with a target bound there.)
        let mut masked = no_blend();
        masked.IndependentBlendEnable = true.into();
        masked.RenderTarget[1] = masked.RenderTarget[0];
        masked.RenderTarget[0].RenderTargetWriteMask = 0;
        let unknown = make(Pso {
            targets: vec![DXGI_FORMAT_UNKNOWN, RGBA],
            blend: masked,
            ..base.clone()
        });
        // Two declared, only the first bound: its writes alone land.
        let unbound = make(Pso {
            targets: vec![RGBA, RGBA],
            ..base.clone()
        });
        let t: Vec<ID3D12Resource> = (0..4)
            .map(|_| render_target(device, RGBA, SIZE, 1))
            .collect();
        let views = rtvs(device, &[&t[0], &t[1], &t[2], &t[3]]);
        let mut geometry = quad(-1.0, 1.0, 0.0, -1.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, -1.0, 0.5, GREEN));
        geometry.extend(quad(-1.0, 1.0, 1.0, 0.0, 0.5, BLUE));
        let (_vb, vb) = vertices(device, &geometry);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let reads = unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(2, Some(&views.handles[0]), true, None);
            list.SetPipelineState(&fewer);
            list.DrawInstanced(6, 1, 0, 0);
            list.SetPipelineState(&unknown);
            list.DrawInstanced(6, 1, 6, 0);
            list.OMSetRenderTargets(1, Some(&views.handles[2]), true, None);
            list.SetPipelineState(&unbound);
            list.DrawInstanced(6, 1, 12, 0);
            t.iter()
                .map(|t| read_target(device, &list, t))
                .collect::<Vec<_>>()
        };
        // SAFETY: a list of the queue's type.
        let closed = unsafe { list.Close() };
        assert!(closed.is_ok(), "{host:?}: Close answered {closed:?}");
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // SAFETY: a closed list of the queue's type.
        unsafe {
            q.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            q.Signal(&f, 1).expect("signalled");
        }
        wait(&f, 1);
        if host == Host::Vulkan {
            let n = list_scope_counts(&list).expect("a list of ours");
            // The two pipelines on the first targets declare other slots:
            // a scope each.
            assert!(n.ended_by(End::Pipeline) >= 1, "{n:?}");
        }
        reads.iter().map(ReadBack::pixels).collect::<Vec<_>>()
    });
    let Some(images) = same("pipelines and targets that differ", &results) else {
        return;
    };
    let w = SIZE.0;
    // Target 0: red from the first pipeline, nothing of the second.
    assert_eq!(px(&images[0], w, 0, 7), [255, 0, 0, 255]);
    assert_eq!(px(&images[0], w, 7, 7), [0, 0, 0, 0]);
    // Target 1: green's second output (blue and red swapped) alone.
    assert_eq!(px(&images[1], w, 7, 7), [0, 255, 0, 255]);
    assert_eq!(px(&images[1], w, 0, 7), [0, 0, 0, 0]);
    // Target 2: blue in the top half; target 3, never bound, untouched.
    assert_eq!(px(&images[2], w, 0, 0), [0, 0, 255, 255]);
    assert_eq!(px(&images[3], w, 0, 0), [0, 0, 0, 0]);
}

#[test]
fn a_draw_vulkan_cannot_make_for_its_targets_is_skipped_and_the_list_closes() {
    use larp_vk::d3d12::draw::list_scope_counts;
    const SIZE: (u32, u32) = (8, 8);
    let (vs, ps) = (colored_vs(), colored_ps());
    // Ours alone: D3D12 leaves a target of another format than the
    // pipeline's undefined, and its debug layer reports it.
    on_vulkan_alone(|device| {
        let host = Host::Vulkan;
        let rs = ia_root(&device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            dsv: DXGI_FORMAT_D32_FLOAT,
            ..Default::default()
        }
        .make(&device, host, &rs)
        .expect("a pipeline");
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let d = depth_buffer(&device, DXGI_FORMAT_D16_UNORM, SIZE);
        let (_dh, dview) = dsv(&device, &d, D3D12_DSV_FLAG_NONE);
        let (_vb, vb) = vertices(&device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, RED));
        let (_alloc, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            // A depth target of another format than the pipeline's.
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&dview));
            list.DrawInstanced(6, 1, 0, 0);
            list.DrawInstanced(6, 1, 0, 0);
            // SAFETY: an open list.
            assert!(
                list.Close().is_ok(),
                "a skipped draw is no error of the list"
            );
        }
        let n = list_scope_counts(&list).expect("a list of ours");
        assert_eq!(n.begun, 0, "nothing drawn: {n:?}");
    });
}

/// `dst[i] = src[i]` with a root SRV and a root UAV: a block of two
/// addresses.
fn copy_cs() -> Code {
    Code {
        hlsl: hlsl(
            "StructuredBuffer<uint> src : register(t0); RWStructuredBuffer<uint> dst : register(u0);
             [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }",
            "cs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc
OpExecutionMode %main LocalSize 64 1 1
OpModuleProcessed \"larp.block 16 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 8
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
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %pBuf %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%psrc = OpAccessChain %pPushB %pc %c0
%src = OpLoad %pBuf %psrc
%pdst = OpAccessChain %pPushB %pc %c1
%dst = OpLoad %pBuf %pdst
%pin = OpAccessChain %pElem %src %c0 %i
%x = OpLoad %uint %pin Aligned 4
%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %x Aligned 4
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// The dwords of a buffer written as unordered access, copied back (the
/// buffer moved to `COPY_SOURCE`).
fn read_buffer(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    b: &ID3D12Resource,
    n: usize,
) -> ID3D12Resource {
    transition(
        list,
        b,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        (n * 4) as u64,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: live buffers of one size.
    unsafe { list.CopyResource(&back, b) };
    back
}

fn dwords(b: &ID3D12Resource, n: usize) -> Vec<u32> {
    read(b, 0, n * 4)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn a_draw_after_a_dispatch_and_a_dispatch_after_a_draw_in_one_list() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), colored_ps(), copy_cs());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let gfx = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let crs = root_signature(
            device,
            &[
                root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0),
                root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            ],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let compute = compute_pso(device, &crs, cs.on(host), &[]).expect("a compute pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // The compute pass makes the vertices of a red triangle.
        let mut first: Vec<u32> = bytes_of(&tri((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), 0.5, RED))
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        first.resize(64, 0);
        let second: Vec<u32> = (0..64).map(|i| i * 3 + 1).collect();
        let (s1, s2) = (upload(device, &first), upload(device, &second));
        let (d1, d2) = (output(device, 64), output(device, 64));
        let (_vb, blue) = vertices(
            device,
            &tri((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), 0.5, BLUE),
        );
        // SAFETY: live objects.
        let (image, back) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetComputeRootSignature(&crs);
            list.SetPipelineState(&compute);
            list.SetComputeRootShaderResourceView(0, address(&s1));
            list.SetComputeRootUnorderedAccessView(1, address(&d1));
            list.Dispatch(1, 1, 1);
            transition(
                list,
                &d1,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            );
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&gfx);
            whole(list, SIZE);
            ia(
                list,
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                &vbv(&d1, 0, 84, VERTEX_BYTES),
            );
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(3, 1, 0, 0);
            // A dispatch with the scope open, then a draw again.
            list.SetPipelineState(&compute);
            list.SetComputeRootShaderResourceView(0, address(&s2));
            list.SetComputeRootUnorderedAccessView(1, address(&d2));
            list.Dispatch(1, 1, 1);
            list.SetPipelineState(&gfx);
            list.IASetVertexBuffers(0, Some(&[blue]));
            list.DrawInstanced(3, 1, 0, 0);
            (
                read_target(device, list, &t),
                read_buffer(device, list, &d2, 64),
            )
        });
        (image.pixels(), dwords(&back, 64))
    });
    let Some((image, back)) = same("dispatch, draw, dispatch, draw", &results) else {
        return;
    };
    assert_eq!(back, (0..64).map(|i| i * 3 + 1).collect::<Vec<u32>>());
    assert_eq!(px(&image, 16, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&image, 16, 15, 15), [0, 0, 255, 255]);
}

#[test]
fn two_lists_drawing_into_one_target_run_in_order() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let mut geometry = quad(-1.0, 1.0, 0.25, -1.0, 0.5, RED);
        geometry.extend(quad(-0.25, 1.0, 1.0, -1.0, 0.5, GREEN));
        let (_vb, vb) = vertices(device, &geometry);
        let (_a1, first) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (_a2, second) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        for (l, at) in [(&first, 0), (&second, 6)] {
            // SAFETY: live objects.
            unsafe {
                if at == 0 {
                    clear(l, &views, CLEAR);
                }
                l.SetGraphicsRootSignature(&rs);
                l.SetPipelineState(&pso);
                whole(l, SIZE);
                ia(l, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
                l.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
                l.DrawInstanced(6, 1, at, 0);
                l.Close().expect("closed");
            }
        }
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // SAFETY: closed lists of the queue's type.
        unsafe {
            q.ExecuteCommandLists(&[
                Some(first.cast().expect("a list")),
                Some(second.cast().expect("a list")),
            ]);
            q.Signal(&f, 1).expect("signalled");
        }
        let (_a3, third) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let back = read_target(device, &third, &t);
        submit(&q, &third, &f, 2);
        wait(&f, 2);
        back.pixels()
    });
    let Some(image) = same("two lists", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 0, 0), [255, 0, 0, 255]);
    assert_eq!(
        px(&image, 16, 8, 8),
        [0, 255, 0, 255],
        "the second list's, over the first's"
    );
    assert_eq!(px(&image, 16, 15, 15), [0, 255, 0, 255]);
}

// ---------------------------------------------------------------------
// Indirect draws and dispatches, queries, mesh shaders.

/// A command signature of one argument of `kind`, records `stride` apart.
fn signature(
    device: &ID3D12Device,
    kind: D3D12_INDIRECT_ARGUMENT_TYPE,
    stride: u32,
) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument and no root arguments.
    unsafe { device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut made) }
        .expect("a command signature");
    made.expect("a command signature")
}

#[test]
fn indirect_draws_and_indexed_draws_with_and_without_a_count_buffer() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let targets: Vec<ID3D12Resource> = (0..4)
            .map(|_| render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1))
            .collect();
        let views = rtvs(device, &targets.iter().collect::<Vec<_>>());
        let mut geometry = tri((-1.0, 1.0), (0.0, 1.0), (-1.0, 0.0), 0.5, RED).to_vec();
        geometry.extend(tri((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), 0.5, GREEN));
        geometry.extend(tri((-1.0, -1.0), (0.0, 0.0), (1.0, -1.0), 0.5, BLUE));
        let (_vb, vb) = vertices(device, &geometry);
        let indices: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0];
        let ib = upload_bytes(device, &bytes_of(&indices));
        // Draws: a word, then three records of 20 bytes (16 and a pad).
        let draws: [u32; 16] = [99, 3, 1, 0, 0, 77, 3, 1, 3, 0, 77, 3, 1, 6, 0, 77];
        // Indexed draws: two words, then three of 24 bytes; the third
        // reaches its triangle by its base vertex.
        let indexed: [u32; 20] = [
            99, 99, 3, 1, 0, 0, 0, 77, 3, 1, 3, 0, 0, 77, 3, 1, 0, 6, 0, 77,
        ];
        let draw_args = upload_bytes(device, &bytes_of(&draws));
        let indexed_args = upload_bytes(device, &bytes_of(&indexed));
        let counts = upload_bytes(device, &bytes_of(&[2u32, 1, 7, 0]));
        let draw_sig = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 20);
        let indexed_sig = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 24);
        // SAFETY: live objects.
        let backs = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.IASetIndexBuffer(Some(&index_view(&ib, 20, DXGI_FORMAT_R16_UINT)));
            let at = |i: usize| Some(&views.handles[i] as *const _);
            list.OMSetRenderTargets(1, at(0), false, None);
            list.ExecuteIndirect(&draw_sig, 3, &draw_args, 4, None, 0);
            list.OMSetRenderTargets(1, at(1), false, None);
            list.ExecuteIndirect(&draw_sig, 3, &draw_args, 4, &counts, 0);
            list.OMSetRenderTargets(1, at(2), false, None);
            list.ExecuteIndirect(&indexed_sig, 3, &indexed_args, 8, None, 0);
            list.OMSetRenderTargets(1, at(3), false, None);
            list.ExecuteIndirect(&indexed_sig, 3, &indexed_args, 8, &counts, 4);
            targets
                .iter()
                .map(|t| read_target(device, list, t))
                .collect::<Vec<_>>()
        });
        backs.iter().map(ReadBack::pixels).collect::<Vec<_>>()
    });
    let Some(images) = same("indirect draws", &results) else {
        return;
    };
    let lit = |image: &[u8]| {
        [
            px(image, 16, 1, 1) == [255, 0, 0, 255],
            px(image, 16, 14, 1) == [0, 255, 0, 255],
            px(image, 16, 8, 14) == [0, 0, 255, 255],
        ]
    };
    assert_eq!(lit(&images[0]), [true, true, true], "three draws");
    assert_eq!(lit(&images[1]), [true, true, false], "counted two");
    assert_eq!(lit(&images[2]), [true, true, true], "three indexed draws");
    assert_eq!(lit(&images[3]), [true, false, false], "counted one");
}

/// `InterlockedAdd(dst[id], 1)` with a root UAV: a block of an address.
fn count_cs() -> Code {
    Code {
        hlsl: hlsl(
            "RWStructuredBuffer<uint> dst : register(u0);
             [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { InterlockedAdd(dst[id.x], 1); }",
            "cs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc
OpExecutionMode %main LocalSize 64 1 1
OpModuleProcessed \"larp.block 8 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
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
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pdst = OpAccessChain %pPushB %pc %c0
%dst = OpLoad %pBuf %pdst
%pout = OpAccessChain %pElem %dst %c0 %i
%old = OpAtomicIAdd %uint %pout %c1 %c0 %c1
OpReturn
OpFunctionEnd
",
        ),
    }
}

fn count_root(device: &ID3D12Device) -> ID3D12RootSignature {
    root_signature(
        device,
        &[root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )
}

#[test]
fn indirect_dispatches_run_each_argument_up_to_the_count() {
    let cs = count_cs();
    let results = run(|host, device| {
        let rs = count_root(device);
        let pso = compute_pso(device, &rs, cs.on(host), &[]).expect("a compute pipeline");
        // Three records of 16 bytes: 2, 1 and 3 groups.
        let args = upload_bytes(device, &bytes_of(&[2u32, 1, 1, 0, 1, 1, 1, 0, 3, 1, 1, 0]));
        let counts = upload_bytes(device, &bytes_of(&[2u32, 7]));
        let sig = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 16);
        let outs: Vec<ID3D12Resource> = (0..3).map(|_| output(device, 256)).collect();
        // SAFETY: live objects.
        let backs = drawn(device, |list| unsafe {
            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, address(&outs[0]));
            list.ExecuteIndirect(&sig, 3, &args, 0, None, 0);
            list.SetComputeRootUnorderedAccessView(0, address(&outs[1]));
            list.ExecuteIndirect(&sig, 3, &args, 0, &counts, 0);
            // A count past the maximum: the maximum.
            list.SetComputeRootUnorderedAccessView(0, address(&outs[2]));
            list.ExecuteIndirect(&sig, 2, &args, 0, &counts, 4);
            outs.iter()
                .map(|o| read_buffer(device, list, o, 256))
                .collect::<Vec<_>>()
        });
        backs.iter().map(|b| dwords(b, 256)).collect::<Vec<_>>()
    });
    let Some(outs) = same("indirect dispatches", &results) else {
        return;
    };
    let bands = |o: &[u32]| [o[0], o[64], o[128], o[192]];
    assert_eq!(bands(&outs[0]), [3, 2, 1, 0]);
    assert_eq!(bands(&outs[1]), [2, 1, 0, 0]);
    assert_eq!(bands(&outs[2]), [2, 1, 0, 0]);
}

/// One list passed twice in one `ExecuteCommandLists`, between two others.
/// D3D12's debug layer refuses that (a list may not run again before its
/// last run is done: the caller's error), so this runs on Vulkan alone.
/// Its command buffer, not for simultaneous use, may not go twice into one
/// submission nor be submitted while pending: the call is split before
/// the repeat, which waits for the first run, and the lists run in order,
/// each as often as passed, with no validation error.
#[test]
fn a_list_passed_twice_in_one_execution_runs_twice_on_vulkan() {
    let cs = count_cs();
    on_vulkan_alone(|device| {
        let device = &device;
        let rs = count_root(device);
        let pso = compute_pso(device, &rs, cs.on(Host::Vulkan), &[]).expect("a compute pipeline");
        let out = output(device, 256);
        let lists: Vec<_> = [1u32, 2]
            .iter()
            .map(|&groups| {
                let (alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                // SAFETY: live objects.
                unsafe {
                    list.SetComputeRootSignature(&rs);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(0, address(&out));
                    list.Dispatch(groups, 1, 1);
                    list.Close().expect("closed");
                }
                (alloc, list)
            })
            .collect();
        let (one, two) = (&lists[0].1, &lists[1].1);
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        let as_list =
            |l: &ID3D12GraphicsCommandList| Some(l.cast::<ID3D12CommandList>().expect("a list"));
        // SAFETY: closed lists of the queue's type, on live objects.
        unsafe {
            q.ExecuteCommandLists(&[as_list(two), as_list(one), as_list(one), as_list(two)]);
            q.Signal(&f, 1).expect("signalled");
        }
        wait(&f, 1);
        let back = drawn(device, |list| read_buffer(device, list, &out, 256));
        let out = dwords(&back, 256);
        // Group 0: four runs; group 1: the two runs of the list of two
        // groups.
        assert_eq!([out[0], out[64], out[128]], [4, 2, 0]);
    });
}

#[test]
fn occlusion_queries_count_exact_samples_and_binary_ones_say_whether_any() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), colored_ps(), count_cs());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let crs = count_root(device);
        let compute = compute_pso(device, &crs, cs.on(host), &[]).expect("a compute pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // Pixels 2 to 5 each way: 16.
        let (_vb, vb) = vertices(device, &quad(-0.75, 0.75, -0.25, 0.25, 0.5, RED));
        let mut made: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
                    Count: 4,
                    NodeMask: 0,
                },
                &mut made,
            )
        }
        .expect("a query heap");
        let qh = made.expect("a query heap");
        let results = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            32,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let out = output(device, 64);
        // SAFETY: live objects.
        let back = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.BeginQuery(&qh, D3D12_QUERY_TYPE_OCCLUSION, 0);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_OCCLUSION, 0);
            list.BeginQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
            // Scissored away: nothing.
            list.RSSetScissorRects(&[rect(10, 10, 16, 16)]);
            list.BeginQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 2);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 2);
            whole(list, SIZE);
            list.BeginQuery(&qh, D3D12_QUERY_TYPE_OCCLUSION, 3);
            list.DrawInstanced(6, 1, 0, 0);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_OCCLUSION, 3);
            // A dispatch, the binary resolve (ours runs a compute pass of
            // its own there), and a dispatch again with what was set.
            list.SetComputeRootSignature(&crs);
            list.SetPipelineState(&compute);
            list.SetComputeRootUnorderedAccessView(0, address(&out));
            list.Dispatch(1, 1, 1);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, &results, 0);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1, 2, &results, 8);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_OCCLUSION, 3, 1, &results, 24);
            list.Dispatch(1, 1, 1);
            read_buffer(device, list, &out, 64)
        });
        let counts: Vec<u64> = read(&results, 0, 32)
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (counts, dwords(&back, 64))
    });
    let Some((counts, out)) = same("occlusion queries", &results) else {
        return;
    };
    assert_eq!(counts, [16, 1, 0, 32]);
    assert!(out.iter().all(|&x| x == 2), "both dispatches ran: {out:?}");
}

/// Occlusion queries around draws, each used for the first time in the
/// recording, are begun and ended inside the draws' scope: four of them
/// split nothing. A query whose scope ends between its draws (a barrier
/// Vulkan needs, other render targets) counts the draws on both sides; a
/// query begun with no draw counts none; a query used a second time in
/// the recording (resolved between) counts its second use. Resolved in
/// the list and in a later one, and the list run twice, the counts are
/// D3D12's each time.
#[test]
fn occlusion_queries_around_draws_keep_the_scope_and_count_across_its_ends() {
    use larp_vk::d3d12::draw::{End, list_scope_counts};
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let t2 = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t, &t2]);
        // Pixels 2 to 5 each way: 16.
        let (_vb, vb) = vertices(device, &quad(-0.75, 0.75, -0.25, 0.25, 0.5, RED));
        let mut made: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
                    Count: 9,
                    NodeMask: 0,
                },
                &mut made,
            )
        }
        .expect("a query heap");
        let qh = made.expect("a query heap");
        let results = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            128,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let later = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            16,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let occ = D3D12_QUERY_TYPE_OCCLUSION;
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects, alive until the work has run.
        unsafe {
            list.ClearRenderTargetView(views.handles[0], &CLEAR, None);
            list.ClearRenderTargetView(views.handles[1], &CLEAR, None);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            // Four queries around four draws: one scope.
            for q in 0..3 {
                list.BeginQuery(&qh, occ, q);
                list.DrawInstanced(6, 1, 0, 0);
                list.EndQuery(&qh, occ, q);
            }
            list.BeginQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 3);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 3);
            // A barrier Vulkan needs between the draws of one query.
            list.BeginQuery(&qh, occ, 4);
            list.DrawInstanced(6, 1, 0, 0);
            barrier(
                &list,
                &t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );
            barrier(
                &list,
                &t,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, occ, 4);
            // Other render targets between the draws of one query.
            list.BeginQuery(&qh, occ, 5);
            list.DrawInstanced(6, 1, 0, 0);
            list.OMSetRenderTargets(1, Some(&views.handles[1]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, occ, 5);
            // Query 0 resolved, then used again with three draws.
            list.ResolveQueryData(&qh, occ, 0, 1, &results, 64);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.BeginQuery(&qh, occ, 0);
            for _ in 0..3 {
                list.DrawInstanced(6, 1, 0, 0);
            }
            list.EndQuery(&qh, occ, 0);
            // No draw at all.
            list.BeginQuery(&qh, occ, 6);
            list.EndQuery(&qh, occ, 6);
            // A binary query whose scope ends between its draws: the two
            // parts added, then said as one.
            let binary = D3D12_QUERY_TYPE_BINARY_OCCLUSION;
            let there_and_back = || {
                barrier(
                    &list,
                    &t,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
                barrier(
                    &list,
                    &t,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                );
            };
            list.BeginQuery(&qh, binary, 7);
            list.DrawInstanced(6, 1, 0, 0);
            there_and_back();
            list.DrawInstanced(6, 1, 0, 0);
            list.EndQuery(&qh, binary, 7);
            // A query whose scope ends after its draw, ended with no draw
            // more.
            list.BeginQuery(&qh, occ, 8);
            list.DrawInstanced(6, 1, 0, 0);
            there_and_back();
            list.EndQuery(&qh, occ, 8);
            list.ResolveQueryData(&qh, occ, 0, 3, &results, 0);
            list.ResolveQueryData(&qh, binary, 3, 1, &results, 24);
            list.ResolveQueryData(&qh, occ, 4, 3, &results, 32);
            list.ResolveQueryData(&qh, binary, 7, 1, &results, 56);
            list.ResolveQueryData(&qh, occ, 8, 1, &results, 72);
        }
        let counts = || -> Vec<u64> {
            read(&results, 0, 80)
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        execute(device, &list);
        let first = counts();
        if host == Host::Vulkan {
            let n = list_scope_counts(&list).expect("a list of ours");
            // One scope for the first six draws, ended by the barrier; the
            // queries continued past a scope's end (begun outside) end the
            // scopes after it, as does query 0's second use; the first
            // resolve finds none open.
            // Then query 7: a scope the barrier ends and one its end ends;
            // query 8: a scope the barrier ends, its end finding none.
            assert_eq!(n.begun, 8, "{n:?}");
            assert_eq!(n.ended_by(End::Barrier), 3, "{n:?}");
            assert_eq!(n.ended_by(End::Targets), 1, "{n:?}");
            assert_eq!(n.ended_by(End::Query), 4, "{n:?}");
            assert_eq!(n.ended(), 8, "{n:?}");
        }
        // Every query used with no draw and resolved: the counts the heap
        // keeps are zeros, so those after the second run are that run's
        // and not what the first left.
        let (_alloc0, zeros) = d3d12_common::list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            for q in 0..9 {
                zeros.BeginQuery(&qh, occ, q);
                zeros.EndQuery(&qh, occ, q);
            }
            zeros.ResolveQueryData(&qh, occ, 0, 9, &results, 0);
            zeros.ResolveQueryData(&qh, occ, 8, 1, &results, 72);
        }
        execute(device, &zeros);
        let between = counts();
        // Run again, closed as it is: reset ahead of it again.
        let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f = fence(device, 0);
        // SAFETY: a closed list of the queue's type, on live objects.
        unsafe {
            q.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            q.Signal(&f, 1).expect("signalled");
        }
        wait(&f, 1);
        let second = counts();
        // A later list resolves what the first ended.
        let (_alloc2, other) = d3d12_common::list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe { other.ResolveQueryData(&qh, occ, 4, 2, &later, 0) };
        execute(device, &other);
        let later: Vec<u64> = read(&later, 0, 16)
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (first, between, second, later)
    });
    let Some((first, between, second, later)) = same("occlusion queries around draws", &results)
    else {
        return;
    };
    // 0: its second use; 3: binary; 4 and 5: both draws; 6: none; 7:
    // binary, both draws; query 0's first use; 8: its one draw.
    assert_eq!(first, [48, 16, 16, 1, 32, 32, 0, 1, 16, 16]);
    assert_eq!(between, [0; 10]);
    assert_eq!(second, first);
    assert_eq!(later, [32, 32]);
}

/// A mesh shader drawing, for each group, the upper left half of a
/// column a quarter of the target wide (the group's).
const COLUMNS_MESH: &str = "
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
fn main(@builtin(workgroup_id) group: vec3<u32>) {
    let l = -1.0 + 0.5 * f32(group.x);
    out.vertex_count = 3u;
    out.primitive_count = 1u;
    out.vertices[0].position = vec4<f32>(l, 1.0, 0.5, 1.0);
    out.vertices[1].position = vec4<f32>(l + 0.5, 1.0, 0.5, 1.0);
    out.vertices[2].position = vec4<f32>(l, -1.0, 0.5, 1.0);
    out.primitives[0].indices = vec3<u32>(0u, 1u, 2u);
}";

#[test]
fn mesh_draws_direct_and_indirect_with_and_without_a_count() {
    const SIZE: (u32, u32) = (16, 16);
    // FXC compiles no mesh shaders, and D3D12 takes no unsigned DXIL:
    // ours alone.
    let ps = Code {
        hlsl: Vec::new(),
        spirv: wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 1.0, 0.0, 1.0); }",
            &[],
        ),
    };
    on_vulkan_alone(|device| {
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
        if !mesh {
            eprintln!("skipped: no mesh shaders");
            return;
        }
        let ms = Code {
            hlsl: Vec::new(),
            spirv: wgsl(COLUMNS_MESH, &[]),
        };
        let rs = root_signature(&device, &[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = Pso {
            ms: Some(&ms),
            ps: Some(&ps),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a mesh pipeline");
        let targets: Vec<ID3D12Resource> = (0..3)
            .map(|_| render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1))
            .collect();
        let views = rtvs(&device, &targets.iter().collect::<Vec<_>>());
        // Two records of 12 bytes: 1 group, then 4.
        let args = upload_bytes(&device, &bytes_of(&[1u32, 1, 1, 4, 1, 1]));
        let counts = upload_bytes(&device, &bytes_of(&[1u32]));
        let sig = signature(&device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, 12);
        // SAFETY: live objects.
        let images: Vec<Vec<u8>> = drawn(&device, |list| unsafe {
            let l6: ID3D12GraphicsCommandList6 = list.cast().expect("a list");
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            let at = |i: usize| Some(&views.handles[i] as *const _);
            list.OMSetRenderTargets(1, at(0), false, None);
            l6.DispatchMesh(2, 1, 1);
            list.OMSetRenderTargets(1, at(1), false, None);
            list.ExecuteIndirect(&sig, 2, &args, 0, None, 0);
            list.OMSetRenderTargets(1, at(2), false, None);
            list.ExecuteIndirect(&sig, 2, &args, 0, &counts, 0);
            targets
                .iter()
                .map(|t| read_target(&device, list, t))
                .collect::<Vec<_>>()
        })
        .iter()
        .map(ReadBack::pixels)
        .collect();
        let columns = |image: &[u8]| -> Vec<bool> {
            (0..4)
                .map(|c| px(image, 16, c * 4 + 1, 2) == [255, 255, 0, 255])
                .collect()
        };
        assert_eq!(
            columns(&images[0]),
            [true, true, false, false],
            "two groups"
        );
        assert_eq!(
            columns(&images[1]),
            [true, true, true, true],
            "one and four"
        );
        assert_eq!(
            columns(&images[2]),
            [true, false, false, false],
            "counted one"
        );
    });
}

/// A mesh shader drawing one triangle over the whole target at depth 0.5,
/// each vertex of the colour [`MESH_COLOUR`] (flat).
const COVER_MESH: &str = "
enable wgpu_mesh_shader;
struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) colour: vec4<f32>,
}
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
    let c = vec4<f32>(0.25, 0.5, 0.75, 0.5);
    out.vertex_count = 3u;
    out.primitive_count = 1u;
    out.vertices[0] = Vertex(vec4<f32>(-1.0, 1.0, 0.5, 1.0), c);
    out.vertices[1] = Vertex(vec4<f32>(3.0, 1.0, 0.5, 1.0), c);
    out.vertices[2] = Vertex(vec4<f32>(-1.0, -3.0, 0.5, 1.0), c);
    out.primitives[0].indices = vec3<u32>(0u, 1u, 2u);
}";

const MESH_COLOUR: [f32; 4] = [0.25, 0.5, 0.75, 0.5];

/// A mesh pipeline draws with the output-merger state of its own and of
/// the list as a vertex pipeline of the same state does: blending, depth
/// test, stencil test against the list's reference, with vertex draws of
/// other states before and after it in one list (the states a pipeline
/// of the other kind leaves or lacks, the topology and the vertex
/// buffers, set again for the vertex draw after it). The same list with
/// a vertex pipeline in the middle is the reference, whose output-merger
/// paths the tests against D3D12 above hold. FXC compiles no mesh
/// shaders and D3D12 takes no unsigned DXIL: ours alone.
#[test]
fn a_mesh_draw_between_vertex_draws_blends_and_tests_as_a_vertex_draw_does() {
    const SIZE: (u32, u32) = (16, 16);
    const DS: DXGI_FORMAT = DXGI_FORMAT_D24_UNORM_S8_UINT;
    let (vs, ps) = (colored_vs(), colored_ps());
    let ms = Code {
        hlsl: Vec::new(),
        spirv: wgsl(COVER_MESH, &[]),
    };
    on_vulkan_alone(|device| {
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
        if !mesh {
            eprintln!("skipped: no mesh shaders");
            return;
        }
        let rs = ia_root(&device);
        let base = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            dsv: DS,
            ..Default::default()
        };
        // First: depth written at 0.25 and stencil 1 over the left half.
        let first = Pso {
            depth: depth_state(
                Some(D3D12_COMPARISON_FUNC_LESS),
                true,
                Some(face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE)),
                false,
            ),
            ..base.clone()
        };
        // Middle: blended by its alpha, depth tested, stencil equal to the
        // reference (0: the right half only, where the depth also passes).
        let mut blend = no_blend();
        blend.RenderTarget[0] = blend_target(
            true,
            D3D12_BLEND_SRC_ALPHA,
            D3D12_BLEND_INV_SRC_ALPHA,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        );
        let middle = Pso {
            blend,
            depth: depth_state(
                Some(D3D12_COMPARISON_FUNC_LESS),
                false,
                Some(face(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_INCR_SAT)),
                false,
            ),
            ..base.clone()
        };
        // Last: added by the list's blend factor, red and green only, over
        // the top half.
        let mut add = no_blend();
        add.RenderTarget[0] = blend_target(
            true,
            D3D12_BLEND_BLEND_FACTOR,
            D3D12_BLEND_ONE,
            D3D12_COLOR_WRITE_ENABLE(
                D3D12_COLOR_WRITE_ENABLE_RED.0 | D3D12_COLOR_WRITE_ENABLE_GREEN.0,
            ),
        );
        let last = Pso {
            blend: add,
            ..base.clone()
        };
        let make = |p: &Pso| p.make(&device, Host::Vulkan, &rs).expect("a pipeline");
        let (first, last) = (make(&first), make(&last));
        let middle_vertex = make(&middle);
        let middle_mesh = make(&Pso {
            vs: None,
            ms: Some(&ms),
            input: Vec::new(),
            ..middle.clone()
        });
        let mut geometry = quad(-1.0, 1.0, 0.0, -1.0, 0.25, RED);
        geometry.extend(tri((-1.0, 1.0), (3.0, 1.0), (-1.0, -3.0), 0.5, MESH_COLOUR));
        geometry.extend(quad(-1.0, 1.0, 1.0, 0.0, 0.75, GREEN));
        let (_vb, vb) = vertices(&device, &geometry);
        let draw = |mesh: bool| -> Vec<u8> {
            let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
            let views = rtvs(&device, &[&t]);
            let depth = depth_buffer(&device, DS, SIZE);
            let (_dh, ds) = dsv(&device, &depth, D3D12_DSV_FLAG_NONE);
            // SAFETY: live objects.
            drawn(&device, |list| unsafe {
                let l6: ID3D12GraphicsCommandList6 = list.cast().expect("a list");
                clear(list, &views, [0.0, 0.0, 0.25, 1.0]);
                list.ClearDepthStencilView(
                    ds,
                    D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                    1.0,
                    0,
                    None,
                );
                list.SetGraphicsRootSignature(&rs);
                whole(list, SIZE);
                list.OMSetRenderTargets(1, Some(&views.handles[0]), false, Some(&ds));
                ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
                list.OMSetStencilRef(1);
                list.SetPipelineState(&first);
                list.DrawInstanced(6, 1, 0, 0);
                list.OMSetStencilRef(0);
                if mesh {
                    list.SetPipelineState(&middle_mesh);
                    l6.DispatchMesh(1, 1, 1);
                } else {
                    list.SetPipelineState(&middle_vertex);
                    list.DrawInstanced(3, 1, 6, 0);
                }
                list.OMSetBlendFactor(Some(&[0.5, 0.25, 1.0, 1.0]));
                list.SetPipelineState(&last);
                list.DrawInstanced(6, 1, 9, 0);
                read_target(&device, list, &t)
            })
            .pixels()
        };
        let (by_vertices, by_mesh) = (draw(false), draw(true));
        assert_eq!(
            by_mesh, by_vertices,
            "the mesh draw differs from the vertex draw"
        );
        // Bottom left: the first draw's red alone (the middle fails the
        // depth and stencil tests there); bottom right: the middle blended
        // over the clear; top right: and the last added in red and green.
        let (bl, br, tr) = (
            px(&by_mesh, 16, 2, 13),
            px(&by_mesh, 16, 13, 13),
            px(&by_mesh, 16, 13, 2),
        );
        assert_eq!(bl, [255, 0, 0, 255], "bottom left");
        let near = |a: u8, b: u8| a.abs_diff(b) <= 1;
        // 0.5 * (0.25, 0.5, 0.75) + 0.5 * (0, 0, 0.25)
        assert!(
            near(br[0], 32) && near(br[1], 64) && near(br[2], 128),
            "bottom right {br:?}"
        );
        // Red + 0.5 * 0 (green's red), green + 0.25 * 1: blue unwritten.
        assert!(
            near(tr[0], br[0]) && near(tr[1], 128) && near(tr[2], br[2]),
            "top right {tr:?}"
        );
    });
}

#[test]
fn a_foreign_pass_between_two_draws_ends_the_scope_and_every_state_is_set_again() {
    use larp_vk::ash::vk;
    use larp_vk::vendor::interop;
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    on_vulkan_alone(|device| {
        let vk_device = larp_vk::vendor::vulkan_device(&device).expect("our device");
        let rs = ia_root(&device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a pipeline");
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let mut geometry = quad(-1.0, 1.0, 0.0, -1.0, 0.5, RED);
        geometry.extend(quad(0.0, 1.0, 1.0, -1.0, 0.5, GREEN));
        let (_vb, vb) = vertices(&device, &geometry);
        // SAFETY: live objects.
        let image = drawn(&device, |list| unsafe {
            clear(list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            // Someone else's commands set state of their own (and record
            // a barrier, which may not be inside a rendering scope).
            let command = interop::begin_commands(list).expect("the list's command buffer");
            let raw = vk_device.raw();
            raw.cmd_set_viewport_with_count(
                command,
                &[vk::Viewport {
                    x: 15.0,
                    y: 15.0,
                    width: 1.0,
                    height: 1.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            raw.cmd_set_scissor_with_count(command, &[vk::Rect2D::default()]);
            raw.cmd_set_primitive_topology(command, vk::PrimitiveTopology::POINT_LIST);
            raw.cmd_bind_vertex_buffers2(command, 0, &[vk::Buffer::null()], &[0], None, None);
            interop::end_commands(list).expect("handed back");
            // Nothing set again by the list: its state must hold.
            list.DrawInstanced(6, 1, 6, 0);
            read_target(&device, list, &t)
        })
        .pixels();
        assert_eq!(px(&image, 16, 0, 0), [255, 0, 0, 255], "the draw before");
        assert_eq!(px(&image, 16, 15, 15), [0, 255, 0, 255], "the draw after");
        assert_eq!(px(&image, 16, 8, 8), [0, 255, 0, 255]);
    });
}

/// Reads `Buffer<float3>` `t0` from a table in the view heap at the
/// thread's index and stores the three floats at `u0`, a root view.
fn float3_cs() -> Code {
    Code {
        hlsl: hlsl(
            "Buffer<float3> src : register(t0); RWByteAddressBuffer dst : register(u0);
             [numthreads(4, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
                 dst.Store3(id.x * 12, asuint(src[id.x]));
             }",
            "cs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability SampledBuffer
OpCapability RuntimeDescriptorArray
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc %bufs
OpExecutionMode %main LocalSize 4 1 1
OpModuleProcessed \"larp.block 16 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %bufs DescriptorSet 2
OpDecorate %bufs Binding 0
OpDecorate %arr ArrayStride 4
OpDecorate %Out Block
OpMemberDecorate %Out 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 8
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v3uint = OpTypeVector %uint 3
%v4f = OpTypeVector %float 4
%img = OpTypeImage %float 5 0 0 0 1 0
%imgArr = OpTypeRuntimeArray %img
%pImgs = OpTypePointer UniformConstant %imgArr
%pImg = OpTypePointer UniformConstant %img
%arr = OpTypeRuntimeArray %uint
%Out = OpTypeStruct %arr
%pOut = OpTypePointer PhysicalStorageBuffer %Out
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %uint %pOut
%pPush = OpTypePointer PushConstant %Push
%pPushU = OpTypePointer PushConstant %uint
%pPushO = OpTypePointer PushConstant %pOut
%pIn = OpTypePointer Input %v3uint
%gid = OpVariable %pIn Input
%pc = OpVariable %pPush PushConstant
%bufs = OpVariable %pImgs UniformConstant
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pt = OpAccessChain %pPushU %pc %c0
%t = OpLoad %uint %pt
%pim = OpAccessChain %pImg %bufs %t
%im = OpLoad %img %pim
%v = OpImageFetch %v4f %im %i
%po = OpAccessChain %pPushO %pc %c1
%out = OpLoad %pOut %po
%base = OpIMul %uint %i %c3
%x = OpCompositeExtract %float %v 0
%y = OpCompositeExtract %float %v 1
%z = OpCompositeExtract %float %v 2
%xu = OpBitcast %uint %x
%yu = OpBitcast %uint %y
%zu = OpBitcast %uint %z
%px = OpAccessChain %pElem %out %c0 %base
OpStore %px %xu Aligned 4
%b1 = OpIAdd %uint %base %c1
%py = OpAccessChain %pElem %out %c0 %b1
OpStore %py %yu Aligned 4
%b2 = OpIAdd %uint %base %c2
%pz = OpAccessChain %pElem %out %c0 %b2
OpStore %pz %zu Aligned 4
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// A typed buffer view of three floats a texel may start on any element:
/// its start is a multiple of 12 bytes, which Vulkan's single-texel
/// alignment takes as a multiple of one component (4 bytes). Moving such a
/// view down to a multiple of 12 bytes of the device address would read
/// other elements.
#[test]
fn a_view_of_three_floats_a_texel_reads_from_its_first_element() {
    let cs = float3_cs();
    let floats: Vec<u32> = (0..48u32).map(|i| (i as f32 + 0.5).to_bits()).collect();
    let results = run(|host, device| {
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0)];
        let rs = root_signature(
            device,
            &[
                table(&ranges),
                root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            ],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = compute_pso(device, &rs, cs.on(host), &[]).expect("a compute pipeline");
        let src = upload(device, &floats);
        let heap = view_heap(device, host, 4).expect("a view heap");
        let mut out = Vec::new();
        for first in [1u64, 2, 5] {
            let dst = output(device, 12);
            // SAFETY: a live heap.
            let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
            // SAFETY: a live device.
            let step = unsafe {
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            } as usize;
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };
            let (_allocator, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            // SAFETY: live objects; the handle lies in the heap.
            unsafe {
                device.CreateShaderResourceView(
                    &src,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + step,
                    },
                );
                list.SetDescriptorHeaps(&heaps_of(&heap));
                list.SetComputeRootSignature(&rs);
                list.SetPipelineState(&pso);
                list.SetComputeRootDescriptorTable(0, gpu_handle(device, &heap, 1));
                list.SetComputeRootUnorderedAccessView(1, address(&dst));
                list.Dispatch(1, 1, 1);
            }
            let got = finish(device, &list, &[(&dst, 12)]).remove(0);
            out.push((first, got));
        }
        out
    });
    let Some(out) = same("views of three floats", &results) else {
        return;
    };
    for (first, got) in out {
        let at = first as usize * 3;
        assert_eq!(got, floats[at..at + 12], "the view from element {first}");
    }
}

// ---------------------------------------------------------------------
// Root arguments at one bind point across work at the other.

/// The dwords of root constants the accumulating dispatch takes.
const ADDED: usize = 40;

/// `dst[i] += c[i]` for the 40 root constants after a root UAV: a block
/// of 168 bytes, the constants reaching into the bytes of the push
/// constants the pixel stage's block lies in (128 on).
fn accumulate_cs() -> Code {
    Code {
        hlsl: hlsl(
            "RWStructuredBuffer<uint> dst : register(u0); cbuffer C : register(b0) { uint4 c[10]; };
             [numthreads(40, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
                 dst[id.x] += c[id.x / 4][id.x % 4];
             }",
            "cs_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc
OpExecutionMode %main LocalSize 40 1 1
OpModuleProcessed \"larp.block 168 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %consts ArrayStride 4
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 8
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v3uint = OpTypeVector %uint 3
%arr = OpTypeRuntimeArray %uint
%Buf = OpTypeStruct %arr
%c40 = OpConstant %uint 40
%consts = OpTypeArray %uint %c40
%pIn = OpTypePointer Input %v3uint
%gid = OpVariable %pIn Input
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %pBuf %consts
%pPush = OpTypePointer PushConstant %Push
%pPushB = OpTypePointer PushConstant %pBuf
%pPushU = OpTypePointer PushConstant %uint
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pdst = OpAccessChain %pPushB %pc %c0
%dst = OpLoad %pBuf %pdst
%pci = OpAccessChain %pPushU %pc %c1 %i
%ci = OpLoad %uint %pci
%pout = OpAccessChain %pElem %dst %c0 %i
%old = OpLoad %uint %pout Aligned 4
%new = OpIAdd %uint %old %ci
OpStore %pout %new Aligned 4
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// Writes the four root constants the pixel stage sees as the colour:
/// ours reads them at the pixel block's offset, 128.
fn constant_colour_ps() -> Code {
    Code {
        hlsl: hlsl(
            "cbuffer C : register(b0) { float4 colour; };
             float4 main(float4 p : SV_Position) : SV_Target { return colour; }",
            "ps_5_1",
        ),
        spirv: spirv(
            "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main \"main\" %out %pc
OpExecutionMode %main OriginUpperLeft
OpModuleProcessed \"larp.block 16 0\"
OpDecorate %out Location 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 128
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v4f = OpTypeVector %float 4
%Push = OpTypeStruct %v4f
%pPush = OpTypePointer PushConstant %Push
%pPush4 = OpTypePointer PushConstant %v4f
%pOut4 = OpTypePointer Output %v4f
%out = OpVariable %pOut4 Output
%pc = OpVariable %pPush PushConstant
%c0 = OpConstant %uint 0
%main = OpFunction %void None %fn
%e = OpLabel
%p = OpAccessChain %pPush4 %pc %c0
%col = OpLoad %v4f %p
OpStore %out %col
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// What the tests of root arguments across bind points draw and
/// dispatch with.
struct TwoPoints {
    gfx_rs: ID3D12RootSignature,
    gfx: ID3D12PipelineState,
    cs_rs: ID3D12RootSignature,
    cs: ID3D12PipelineState,
    added: Vec<u32>,
}

/// The colour the draws set as root constants.
const SET_COLOUR: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

impl TwoPoints {
    fn new(device: &ID3D12Device, host: Host, (vs, ps, cs): (&Code, &Code, &Code)) -> Self {
        let gfx_rs = root_signature(
            device,
            &[D3D12_ROOT_PARAMETER1 {
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..constants(0, 0, 4)
            }],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        );
        let gfx = Pso {
            vs: Some(vs),
            ps: Some(ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &gfx_rs)
        .expect("a pipeline");
        let cs_rs = root_signature(
            device,
            &[
                root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
                constants(0, 0, ADDED as u32),
            ],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let cs = compute_pso(device, &cs_rs, cs.on(host), &[]).expect("a compute pipeline");
        Self {
            gfx_rs,
            gfx,
            cs_rs,
            cs,
            added: (0..ADDED as u32).map(|i| 1000 + i * 7).collect(),
        }
    }

    /// Sets the compute root signature, pipeline and arguments.
    fn set_compute(&self, list: &ID3D12GraphicsCommandList, dst: &ID3D12Resource) {
        // SAFETY: live objects; the constants are the parameter's size.
        unsafe {
            list.SetComputeRootSignature(&self.cs_rs);
            list.SetPipelineState(&self.cs);
            list.SetComputeRootUnorderedAccessView(0, address(dst));
            list.SetComputeRoot32BitConstants(1, ADDED as u32, self.added.as_ptr().cast(), 0);
        }
    }

    /// Sets the graphics root signature, pipeline, arguments, the
    /// viewport and `views`' target.
    fn set_graphics(&self, list: &ID3D12GraphicsCommandList, views: &Rtvs, size: (u32, u32)) {
        // SAFETY: live objects; the constants are the parameter's size.
        unsafe {
            list.SetGraphicsRootSignature(&self.gfx_rs);
            list.SetPipelineState(&self.gfx);
            list.SetGraphicsRoot32BitConstants(0, 4, SET_COLOUR.as_ptr().cast(), 0);
            whole(list, size);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
        }
    }

    /// The dispatch's output after it ran twice.
    fn twice(&self) -> Vec<u32> {
        self.added.iter().map(|a| a * 2).collect()
    }
}

/// A UAV barrier on `b` (one dispatch's writes before the next's reads).
fn uav_barrier(list: &ID3D12GraphicsCommandList, b: &ID3D12Resource) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    barrier.Anonymous.UAV = std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(b.clone())),
    });
    // SAFETY: a live list and buffer.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.UAV).pResource);
    }
}

/// D3D12 keeps the root arguments of the graphics and the compute bind
/// points apart: a dispatch after a draw, with nothing set again, runs
/// with the arguments set before the draw, and a draw after a dispatch
/// with those set before the dispatch. Push constants are the command
/// buffer's, and the graphics blocks lie in the bytes the compute block
/// does: each point's must be pushed again after a push at the other.
#[test]
fn root_arguments_of_one_bind_point_survive_draws_and_dispatches_at_the_other() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let dst = output(device, ADDED);
        let (_l, left) = vertices(
            device,
            &tri((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), 0.5, RED),
        );
        let (_r, right) = vertices(
            device,
            &tri((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), 0.5, RED),
        );
        // SAFETY: live objects.
        let (image, back) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            // Dispatch, draw, dispatch with nothing set again.
            p.set_compute(list, &dst);
            list.Dispatch(1, 1, 1);
            uav_barrier(list, &dst);
            p.set_graphics(list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[left]));
            list.DrawInstanced(3, 1, 0, 0);
            list.SetPipelineState(&p.cs);
            list.Dispatch(1, 1, 1);
            // And a draw with nothing set again but the pipeline state
            // and its vertices.
            list.SetPipelineState(&p.gfx);
            list.IASetVertexBuffers(0, Some(&[right]));
            list.DrawInstanced(3, 1, 0, 0);
            (
                read_target(device, list, &t),
                read_buffer(device, list, &dst, ADDED),
            )
        });
        (image.pixels(), dwords(&back, ADDED), p.twice())
    });
    let Some((image, back, twice)) = same("dispatch, draw, dispatch, draw", &results) else {
        return;
    };
    assert_eq!(back, twice, "the second dispatch's root constants");
    assert_eq!(px(&image, 16, 0, 0), [0, 255, 0, 255], "the first draw");
    assert_eq!(px(&image, 16, 15, 15), [0, 255, 0, 255], "the second draw");
}

/// The location of a whole buffer at a footprint, or of subresource 0 of
/// a texture.
fn location(
    r: &ID3D12Resource,
    footprint: Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
) -> D3D12_TEXTURE_COPY_LOCATION {
    match footprint {
        Some(f) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
        },
        None => D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        },
    }
}

/// `CopyTextureRegion` of whole subresources, the locations let go after.
fn copy_region(
    list: &ID3D12GraphicsCommandList,
    to: D3D12_TEXTURE_COPY_LOCATION,
    from: D3D12_TEXTURE_COPY_LOCATION,
) {
    // SAFETY: live resources in the copy states; one subresource.
    unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    drop(std::mem::ManuallyDrop::into_inner(to.pResource));
    drop(std::mem::ManuallyDrop::into_inner(from.pResource));
}

/// The depth plane of a 24-bit depth texture copied in from a buffer and
/// out to one, between dispatches and between draws with nothing set
/// again: on a device without `D24_UNORM_S8_UINT` each copy is a compute
/// pass of the host's own, which binds its pipeline and pushes its
/// constants; the list's pipeline and root arguments must be what they
/// were.
#[test]
fn root_arguments_and_the_compute_pipeline_survive_copies_of_a_24_bit_depth_plane() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    // 24-bit depths, the top byte 0, in rows of 16 texels.
    let depths: Vec<u32> = (0..256u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 8)
        .collect();
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let dst = output(device, ADDED);
        let (_l, left) = vertices(
            device,
            &tri((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), 0.5, RED),
        );
        let (_r, right) = vertices(
            device,
            &tri((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), 0.5, RED),
        );
        let depth = texture(
            device,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            SIZE,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: a live texture; its depth plane, subresource 0.
        let (fp, total) = unsafe {
            let desc = depth.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut fp),
                None,
                None,
                Some(&mut total),
            );
            (fp, total)
        };
        let pitch = fp.Footprint.RowPitch as usize;
        let mut staged = vec![0u8; total as usize];
        for (row, texels) in depths.chunks_exact(SIZE.0 as usize).enumerate() {
            staged[row * pitch..row * pitch + texels.len() * 4].copy_from_slice(&bytes_of(texels));
        }
        let src = upload_bytes(device, &staged);
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            total,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: live objects.
        let (image, out) = drawn(device, |list| unsafe {
            clear(list, &views, CLEAR);
            // Dispatch, copy in, dispatch.
            p.set_compute(list, &dst);
            list.Dispatch(1, 1, 1);
            uav_barrier(list, &dst);
            copy_region(list, location(&depth, None), location(&src, Some(fp)));
            list.Dispatch(1, 1, 1);
            barrier(
                list,
                &depth,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            // Draw, copy out, draw.
            p.set_graphics(list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[left]));
            list.DrawInstanced(3, 1, 0, 0);
            copy_region(list, location(&back, Some(fp)), location(&depth, None));
            list.IASetVertexBuffers(0, Some(&[right]));
            list.DrawInstanced(3, 1, 0, 0);
            (
                read_target(device, list, &t),
                read_buffer(device, list, &dst, ADDED),
            )
        });
        let copied = read(&back, 0, total as usize);
        let depths_back: Vec<u32> = (0..SIZE.1 as usize)
            .flat_map(|row| {
                copied[row * pitch..row * pitch + SIZE.0 as usize * 4]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()) & 0x00ff_ffff)
                    .collect::<Vec<_>>()
            })
            .collect();
        (image.pixels(), dwords(&out, ADDED), depths_back, p.twice())
    });
    let Some((image, back, depths_back, twice)) = same("around depth-plane copies", &results)
    else {
        return;
    };
    assert_eq!(
        back, twice,
        "the second dispatch's pipeline and root constants"
    );
    assert_eq!(depths_back, depths, "the depth plane, in and out");
    assert_eq!(px(&image, 16, 0, 0), [0, 255, 0, 255], "the first draw");
    assert_eq!(px(&image, 16, 15, 15), [0, 255, 0, 255], "the second draw");
}

// ---------------------------------------------------------------------
// The optimised link.

/// A pipeline's optimised link that lands between two draws differing in
/// their viewport alone: the second binds it. The draw path set only the
/// dynamic states then, and once took the pipeline's new handle as bound
/// without binding it, so the list kept the fast link for the rest of
/// its draws. The engine counts the draws of a list let go of by the
/// pipeline bound for them.
#[test]
fn a_draw_after_the_optimised_link_lands_binds_it_when_only_the_viewport_changed() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (colored_vs(), colored_ps());
    on_vulkan_alone(|device| {
        let counts = || larp_vk::d3d12::pso::engine_counts(&device).expect("our device");
        let before = counts();
        let rs = ia_root(&device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a pipeline");
        if counts().fast_links.n == before.fast_links.n {
            eprintln!("skipped: the device does not fast-link");
            return;
        }
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let (_vb, vb) = vertices(
            &device,
            &tri((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), 0.5, RED),
        );
        let (allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(3, 1, 0, 0);
        }
        // The first draw asked for its optimised link: made now.
        larp_vk::d3d12::pso::engine_wait_optimised(&device);
        assert_eq!(
            counts().optimised.n() - before.optimised.n(),
            1,
            "the draw asked for one optimised link"
        );
        // How long the pipeline was drawn on its fast link is counted.
        assert_eq!(counts().on_fast_link.n - before.on_fast_link.n, 1);
        assert!(counts().on_fast_link_max_ms >= 0.0);
        // SAFETY: live objects.
        unsafe {
            list.RSSetViewports(&[viewport(0.0, 0.0, 8.0, 8.0)]);
            list.DrawInstanced(3, 1, 0, 0);
        }
        execute(&device, &list);
        // Let go of the recording: its draws are counted.
        // SAFETY: the list ran (`execute` waited for it).
        unsafe {
            allocator.Reset().expect("the allocator resets");
            list.Reset(&allocator, None).expect("the list resets");
            list.Close().expect("closed");
        }
        let after = counts();
        assert_eq!(
            (
                after.draws_fast - before.draws_fast,
                after.draws_final - before.draws_final
            ),
            (1, 1),
            "draws through the fast link and through the optimised one"
        );
    });
}

// ---------------------------------------------------------------------
// Repeated draws.
//
// A draw after one that readied the command buffer, with nothing it
// readied changed since, takes the quick path (`Binder::ready` in the
// crate): only root arguments flushed and a scope begun again where one
// ended. Each test draws one column of a 16-pixel target per draw, the
// colour from root constants, and counts (ours) the draws readied in full.

/// The colours the repeated draws set, one per column, and as read back.
const COLUMN_COLOURS: [[f32; 4]; 4] = [RED, GREEN, BLUE, WHITE];
const COLUMN_BYTES: [[u8; 4]; 4] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 255, 255],
];

/// Four quads, one per column of the target (vertex colours: for a
/// pipeline that draws them; the constant colour one does not).
fn columns() -> Vec<Vertex> {
    let tints = [
        [1.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [0.5, 0.5, 0.5, 1.0],
    ];
    (0..4)
        .flat_map(|i| {
            let l = -1.0 + 0.5 * i as f32;
            quad(l, 1.0, l + 0.5, -1.0, 0.5, tints[i])
        })
        .collect()
}

/// The middle pixel of each column of a 16-pixel-wide image.
fn column_pixels(image: &[u8]) -> Vec<[u8; 4]> {
    (0..4).map(|c| px(image, 16, c * 4 + 1, 8)).collect()
}

/// Sets `c` as the graphics root constants (parameter 0).
fn colour(list: &ID3D12GraphicsCommandList, c: [f32; 4]) {
    // SAFETY: a live list; four dwords, the parameter's size.
    unsafe { list.SetGraphicsRoot32BitConstants(0, 4, c.as_ptr().cast(), 0) };
}

/// Draws column `i` of [`columns`].
fn draw_column(list: &ID3D12GraphicsCommandList, i: u32) {
    // SAFETY: a live list, the vertices bound.
    unsafe { list.DrawInstanced(6, 1, 6 * i, 0) };
}

/// The draws of `list`'s last recording, and those readied in full; on
/// D3D12, `None`.
fn readied(host: Host, list: &ID3D12GraphicsCommandList) -> Option<(u64, u64)> {
    use larp_vk::d3d12::draw::list_scope_counts;
    (host == Host::Vulkan).then(|| {
        let n = list_scope_counts(list).expect("a list of ours");
        (n.draws, n.readied)
    })
}

#[test]
fn draws_that_change_only_root_constants_are_readied_once_and_match() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let (_vb, vb) = vertices(device, &columns());
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            for (i, c) in COLUMN_COLOURS.iter().enumerate() {
                colour(&list, *c);
                draw_column(&list, i as u32);
            }
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 1), "draws, readied in full");
        }
        back.pixels()
    });
    let Some(image) = same("draws changing root constants", &results) else {
        return;
    };
    assert_eq!(column_pixels(&image), COLUMN_BYTES);
}

#[test]
fn state_set_again_to_the_same_values_between_draws_leaves_them_ready_and_they_match() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let (_vb, vb) = vertices(device, &columns());
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            list.OMSetStencilRef(0);
            list.OMSetBlendFactor(Some(&[0.5; 4]));
            for (i, c) in COLUMN_COLOURS.iter().enumerate() {
                // Everything a draw reads set again as it is.
                list.SetGraphicsRootSignature(&p.gfx_rs);
                list.SetPipelineState(&p.gfx);
                whole(&list, SIZE);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.IASetVertexBuffers(0, Some(&[vb]));
                list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
                list.OMSetStencilRef(0);
                list.OMSetBlendFactor(Some(&[0.5; 4]));
                colour(&list, *c);
                draw_column(&list, i as u32);
            }
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 1), "draws, readied in full");
        }
        back.pixels()
    });
    let Some(image) = same("state set again between draws", &results) else {
        return;
    };
    assert_eq!(column_pixels(&image), COLUMN_BYTES);
}

/// A dispatch between two draws sets a compute pipeline state and the
/// graphics one back, and its push constants overwrite the graphics
/// block's bytes: the draw after it pushes the graphics root constants
/// again, set before the dispatch and not since, and needs nothing else.
#[test]
fn a_dispatch_between_draws_leaves_them_ready_and_they_keep_their_root_constants() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let dst = output(device, ADDED);
        let (_vb, vb) = vertices(device, &columns());
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let (image, back) = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            colour(&list, COLUMN_COLOURS[0]);
            draw_column(&list, 0);
            p.set_compute(&list, &dst);
            list.Dispatch(1, 1, 1);
            uav_barrier(&list, &dst);
            list.SetPipelineState(&p.gfx);
            // The constants of column 0 again: pushed again.
            draw_column(&list, 1);
            colour(&list, COLUMN_COLOURS[2]);
            draw_column(&list, 2);
            list.SetPipelineState(&p.cs);
            list.Dispatch(1, 1, 1);
            list.SetPipelineState(&p.gfx);
            colour(&list, COLUMN_COLOURS[3]);
            draw_column(&list, 3);
            (
                read_target(device, &list, &t),
                read_buffer(device, &list, &dst, ADDED),
            )
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 1), "draws, readied in full");
        }
        (image.pixels(), dwords(&back, ADDED), p.twice())
    });
    let Some((image, back, twice)) = same("draws around dispatches", &results) else {
        return;
    };
    assert_eq!(back, twice, "both dispatches ran with their root constants");
    assert_eq!(
        column_pixels(&image),
        [
            COLUMN_BYTES[0],
            COLUMN_BYTES[0],
            COLUMN_BYTES[2],
            COLUMN_BYTES[3]
        ]
    );
}

#[test]
fn a_pipeline_state_changed_and_set_back_readies_each_draw_after_the_change() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let tinted_ps = colored_ps();
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        // Vertex colours, on the same root signature.
        let tinted = Pso {
            vs: Some(&vs),
            ps: Some(&tinted_ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &p.gfx_rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let (_vb, vb) = vertices(device, &columns());
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            colour(&list, COLUMN_COLOURS[0]);
            draw_column(&list, 0);
            list.SetPipelineState(&tinted);
            draw_column(&list, 1);
            list.SetPipelineState(&p.gfx);
            draw_column(&list, 2);
            colour(&list, COLUMN_COLOURS[3]);
            draw_column(&list, 3);
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 3), "draws, readied in full");
        }
        back.pixels()
    });
    let Some(image) = same("a pipeline state changed and back", &results) else {
        return;
    };
    assert_eq!(
        column_pixels(&image),
        [
            COLUMN_BYTES[0],
            [0, 255, 255, 255],
            COLUMN_BYTES[0],
            COLUMN_BYTES[3]
        ]
    );
}

#[test]
fn render_targets_changed_and_set_back_ready_each_draw_after_the_change() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t0 = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let t1 = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t0, &t1]);
        let (_vb, vb) = vertices(device, &columns());
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let at = |i: usize| Some(&views.handles[i] as *const _);
        // SAFETY: live objects.
        let backs = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            colour(&list, COLUMN_COLOURS[0]);
            draw_column(&list, 0);
            list.OMSetRenderTargets(1, at(1), false, None);
            colour(&list, COLUMN_COLOURS[1]);
            draw_column(&list, 1);
            list.OMSetRenderTargets(1, at(0), false, None);
            colour(&list, COLUMN_COLOURS[2]);
            draw_column(&list, 2);
            colour(&list, COLUMN_COLOURS[3]);
            draw_column(&list, 3);
            [
                read_target(device, &list, &t0),
                read_target(device, &list, &t1),
            ]
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 3), "draws, readied in full");
        }
        backs.map(|b| b.pixels())
    });
    let Some([first, second]) = same("render targets changed and back", &results) else {
        return;
    };
    let none = [0, 0, 0, 0];
    assert_eq!(
        column_pixels(&first),
        [COLUMN_BYTES[0], none, COLUMN_BYTES[2], COLUMN_BYTES[3]]
    );
    assert_eq!(column_pixels(&second), [none, COLUMN_BYTES[1], none, none]);
}

#[test]
fn indirect_draws_after_direct_ones_are_ready_and_match() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let (_vb, vb) = vertices(device, &columns());
        // Columns 1 and 2: 6 vertices, 1 instance, from vertex 6 and 12.
        let args = upload_bytes(device, &bytes_of(&[6u32, 1, 6, 0, 6, 1, 12, 0]));
        let sig = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            colour(&list, COLUMN_COLOURS[0]);
            draw_column(&list, 0);
            colour(&list, COLUMN_COLOURS[1]);
            list.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            colour(&list, COLUMN_COLOURS[2]);
            list.ExecuteIndirect(&sig, 1, &args, 16, None, 0);
            colour(&list, COLUMN_COLOURS[3]);
            draw_column(&list, 3);
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (4, 1), "draws, readied in full");
        }
        back.pixels()
    });
    let Some(image) = same("indirect draws after direct ones", &results) else {
        return;
    };
    assert_eq!(column_pixels(&image), COLUMN_BYTES);
}

/// One enhanced `Barrier` call of a global group (a dispatch's writes to
/// the copy after it) and a texture group (a target drawn to, to a copy's
/// source layout): both are recorded as one barrier, and both the order
/// and the layout move hold.
#[test]
fn one_barrier_call_of_a_global_and_a_texture_group_orders_both() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    let results = run(|host, device| {
        let p = TwoPoints::new(device, host, (&vs, &ps, &cs));
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let dst = output(device, ADDED);
        let (_vb, vb) = vertices(device, &columns());
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            (ADDED * 4) as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // D3D12 has a texture that enhanced barriers move begin a list in
        // the common state: a list of its own moves it there first.
        drawn(device, |l| {
            barrier(
                l,
                &t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COMMON,
            )
        });
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let list7: ID3D12GraphicsCommandList7 = list.cast().expect("a list");
        let single = |sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
                      access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
                      layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT)| {
            let mut b = [D3D12_TEXTURE_BARRIER {
                SyncBefore: sync.0,
                SyncAfter: sync.1,
                AccessBefore: access.0,
                AccessAfter: access.1,
                LayoutBefore: layout.0,
                LayoutAfter: layout.1,
                pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: 0xffff_ffff,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            }];
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: b.as_ptr(),
                },
            };
            // SAFETY: a live list and texture.
            unsafe {
                list7.Barrier(&[group]);
                std::mem::ManuallyDrop::drop(&mut b[0].pResource);
            }
        };
        let global = [D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        }];
        let mut texture = [D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            LayoutBefore: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            LayoutAfter: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: 0xffff_ffff,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }];
        let groups = [
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: global.as_ptr(),
                },
            },
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: texture.as_ptr(),
                },
            },
        ];
        // SAFETY: live objects.
        let image = unsafe {
            single(
                (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET),
                (
                    D3D12_BARRIER_ACCESS_NO_ACCESS,
                    D3D12_BARRIER_ACCESS_RENDER_TARGET,
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMMON,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                ),
            );
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
            for (i, c) in COLUMN_COLOURS.iter().enumerate() {
                colour(&list, *c);
                draw_column(&list, i as u32);
            }
            p.set_compute(&list, &dst);
            list.Dispatch(1, 1, 1);
            list7.Barrier(&groups);
            std::mem::ManuallyDrop::drop(&mut texture[0].pResource);
            list.CopyResource(&back, &dst);
            let image = ReadBack::record(device, &list, &t);
            single(
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_NONE),
                (
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_NO_ACCESS,
                ),
                (
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    D3D12_BARRIER_LAYOUT_COMMON,
                ),
            );
            image
        };
        execute(device, &list);
        (image.pixels(), dwords(&back, ADDED), p.added.clone())
    });
    let Some((image, back, added)) = same("one barrier of two groups", &results) else {
        return;
    };
    assert_eq!(back, added, "the dispatch's writes, copied after the barrier");
    assert_eq!(column_pixels(&image), COLUMN_BYTES);
}

/// Moves each vertex by the four root constants the vertex stage sees:
/// ours reads them at the vertex block's offset, 0.
fn offset_vs() -> Code {
    Code {
        hlsl: hlsl(
            "cbuffer V : register(b0) { float4 off; };
             float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1) + off; }",
            "vs_5_1",
        ),
        spirv: wgsl(
            "struct P { off: vec4<f32> }
             var<immediate> pc: P;
             @vertex fn main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
                 return vec4<f32>(p, 1.0) + pc.off;
             }",
            &["larp.block 16 0", "larp.in 0 0 POSITION"],
        ),
    }
}

/// Root constants for the vertex stage (parameter 0, an offset) and for
/// the pixel stage (parameter 1, the colour), each changed alone between
/// draws: each draw sees the other stage's as set before. Only the
/// blocks of the stages whose values changed are pushed again.
#[test]
fn root_constants_of_one_stage_changed_alone_keep_the_other_stage_s() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps) = (offset_vs(), constant_colour_ps());
    let results = run(|host, device| {
        let rs = root_signature(
            device,
            &[
                D3D12_ROOT_PARAMETER1 {
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
                    ..constants(0, 0, 4)
                },
                D3D12_ROOT_PARAMETER1 {
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                    ..constants(0, 0, 4)
                },
            ],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        );
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // Column 0's quad; the vertex constants move it right.
        let (_vb, vb) = vertices(device, &columns()[..6]);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let offset = |column: f32| {
            let o = [0.5 * column, 0.0, 0.0, 0.0];
            // SAFETY: a live list; four dwords, the parameter's size.
            unsafe { list.SetGraphicsRoot32BitConstants(0, 4, o.as_ptr().cast(), 0) };
        };
        let pixel = |c: [f32; 4]| {
            // SAFETY: as above.
            unsafe { list.SetGraphicsRoot32BitConstants(1, 4, c.as_ptr().cast(), 0) };
        };
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            offset(0.0);
            pixel(RED);
            list.DrawInstanced(6, 1, 0, 0);
            offset(1.0);
            list.DrawInstanced(6, 1, 0, 0);
            pixel(GREEN);
            list.DrawInstanced(6, 1, 0, 0);
            offset(2.0);
            list.DrawInstanced(6, 1, 0, 0);
            offset(3.0);
            pixel(WHITE);
            list.DrawInstanced(6, 1, 0, 0);
            read_target(device, &list, &t)
        };
        execute(device, &list);
        if let Some(n) = readied(host, &list) {
            assert_eq!(n, (5, 1), "draws, readied in full");
        }
        back.pixels()
    });
    let Some(image) = same("root constants of one stage changed alone", &results) else {
        return;
    };
    assert_eq!(
        column_pixels(&image),
        [
            COLUMN_BYTES[0],
            COLUMN_BYTES[1],
            COLUMN_BYTES[1],
            COLUMN_BYTES[3]
        ]
    );
}

/// Mesh draws, direct and indirect, changing only root constants, with a
/// dispatch between two of them (ours alone: FXC makes no mesh shaders).
/// Draw `i` covers columns `i..4` ([`COLUMNS_MESH`] draws one per group
/// from the left), so each column shows the last draw over it.
#[test]
fn mesh_draws_that_change_only_root_constants_are_readied_once() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    on_vulkan_alone(|device| {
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
        if !mesh {
            eprintln!("skipped: no mesh shaders");
            return;
        }
        let p = TwoPoints::new(&device, Host::Vulkan, (&vs, &ps, &cs));
        let ms = Code {
            hlsl: Vec::new(),
            spirv: wgsl(COLUMNS_MESH, &[]),
        };
        let rs = root_signature(
            &device,
            &[D3D12_ROOT_PARAMETER1 {
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..constants(0, 0, 4)
            }],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let pso = Pso {
            ms: Some(&ms),
            ps: Some(&ps),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a mesh pipeline");
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let dst = output(&device, ADDED);
        // Records of 12 bytes: 3 groups, then 1.
        let args = upload_bytes(&device, &bytes_of(&[3u32, 1, 1, 1, 1, 1]));
        let sig = signature(&device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, 12);
        let (_alloc, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let (image, back) = unsafe {
            let l6: ID3D12GraphicsCommandList6 = list.cast().expect("a list");
            clear(&list, &views, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, SIZE);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            colour(&list, COLUMN_COLOURS[3]);
            l6.DispatchMesh(4, 1, 1);
            colour(&list, COLUMN_COLOURS[2]);
            list.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            // A dispatch: its pipeline state, and the mesh one back.
            p.set_compute(&list, &dst);
            list.Dispatch(1, 1, 1);
            list.SetPipelineState(&pso);
            colour(&list, COLUMN_COLOURS[1]);
            l6.DispatchMesh(2, 1, 1);
            colour(&list, COLUMN_COLOURS[0]);
            list.ExecuteIndirect(&sig, 1, &args, 12, None, 0);
            (
                read_target(&device, &list, &t),
                read_buffer(&device, &list, &dst, ADDED),
            )
        };
        execute(&device, &list);
        assert_eq!(
            readied(Host::Vulkan, &list),
            Some((4, 1)),
            "draws, readied in full"
        );
        assert_eq!(dwords(&back, ADDED), p.added, "the dispatch");
        assert_eq!(column_pixels(&image.pixels()), COLUMN_BYTES);
    });
}

/// A pipeline's optimised link that lands between two draws differing in
/// their root constants alone: the second takes the quick path, which
/// binds the optimised link.
#[test]
fn a_ready_draw_after_the_optimised_link_lands_binds_it() {
    const SIZE: (u32, u32) = (16, 16);
    let (vs, ps, cs) = (colored_vs(), constant_colour_ps(), accumulate_cs());
    on_vulkan_alone(|device| {
        let counts = || larp_vk::d3d12::pso::engine_counts(&device).expect("our device");
        let before = counts();
        let p = TwoPoints::new(&device, Host::Vulkan, (&vs, &ps, &cs));
        if counts().fast_links.n == before.fast_links.n {
            eprintln!("skipped: the device does not fast-link");
            return;
        }
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let (_vb, vb) = vertices(&device, &columns());
        let (allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            clear(&list, &views, CLEAR);
            p.set_graphics(&list, &views, SIZE);
            list.IASetVertexBuffers(0, Some(&[vb]));
        }
        colour(&list, COLUMN_COLOURS[0]);
        draw_column(&list, 0);
        // The first draw asked for its optimised link: made now.
        larp_vk::d3d12::pso::engine_wait_optimised(&device);
        colour(&list, COLUMN_COLOURS[1]);
        draw_column(&list, 1);
        let back = read_target(&device, &list, &t);
        execute(&device, &list);
        assert_eq!(
            readied(Host::Vulkan, &list),
            Some((2, 1)),
            "draws, readied in full"
        );
        assert_eq!(
            column_pixels(&back.pixels())[..2],
            COLUMN_BYTES[..2],
            "both draws"
        );
        // Let go of the recording: its draws are counted.
        // SAFETY: the list ran (`execute` waited for it).
        unsafe {
            allocator.Reset().expect("the allocator resets");
            list.Reset(&allocator, None).expect("the list resets");
            list.Close().expect("closed");
        }
        let after = counts();
        assert_eq!(
            (
                after.draws_fast - before.draws_fast,
                after.draws_final - before.draws_final
            ),
            (1, 1),
            "draws through the fast link and through the optimised one"
        );
    });
}

// ---------------------------------------------------------------------
// Border colours and targets without alpha.

/// A sampler of `BORDER` addressing whose border colour is none of
/// Vulkan's three: texels sampled outside [0, 1] are that colour, on
/// D3D12 and here where the device keeps colours of their own.
#[test]
fn a_sampler_s_own_border_colour_is_sampled_outside_the_texture() {
    const SIZE: (u32, u32) = (8, 8);
    let vs = colored_vs();
    let ps = sampling_ps(true);
    let texels: [u32; 16] = std::array::from_fn(|i| 0xff00_0000 | (i as u32 * 0x0011_0d07));
    let border = [0.25f32, 0.5, 0.75, 1.0];
    let results = run(|host, device| {
        let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
        let smp = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER)];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let rs = root_signature(device, &[pixel_table(&srv), pixel_table(&smp)], &[], flags);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, WHITE));
        let views_heap = view_heap(device, host, 4).expect("a view heap");
        // SAFETY: plain object creation.
        let samplers: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a sampler heap");
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (tex, _up) = uploaded_texture(device, &list, &texels);
        let sampler = D3D12_SAMPLER_DESC {
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            BorderColor: border,
            ..point_sampler()
        };
        // SAFETY: live objects; the handles lie in their heaps.
        let back = unsafe {
            device.CreateShaderResourceView(
                &tex,
                None,
                cpu_at(
                    device,
                    &views_heap,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    0,
                ),
            );
            device.CreateSampler(
                &sampler,
                cpu_at(device, &samplers, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 0),
            );
            clear(&list, &views, CLEAR);
            list.SetDescriptorHeaps(&[Some(views_heap.clone()), Some(samplers.clone())]);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &views_heap, 0));
            list.SetGraphicsRootDescriptorTable(1, samplers.GetGPUDescriptorHandleForHeapStart());
            list.DrawInstanced(6, 1, 0, 0);
            read_target(device, &list, &t)
        };
        execute(device, &list);
        back.pixels()
    });
    let Some(image) = same("sampled with a border colour", &results) else {
        return;
    };
    assert_eq!(px(&image, 8, 0, 0), texels[0].to_le_bytes(), "inside");
    let edge = px(&image, 8, 7, 7);
    assert_ne!(
        edge,
        [0, 0, 0, 0],
        "the border is the sampler's, not transparent black"
    );
    for (got, want) in edge.iter().zip(border) {
        assert!(
            (f32::from(*got) - want * 255.0).abs() <= 1.0,
            "the border colour: {edge:?}"
        );
    }
}

/// A `B8G8R8X8_UNORM` target has no alpha: D3D12 blends with its
/// destination alpha 1, whatever a clear gave for alpha. Ours is a
/// `B8G8R8A8` image whose alpha byte the clear wrote as 0.
#[test]
fn destination_alpha_of_a_target_without_alpha_is_one_when_blending() {
    const SIZE: (u32, u32) = (4, 4);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut blend = no_blend();
        blend.RenderTarget[0] = blend_target(
            true,
            D3D12_BLEND_DEST_ALPHA,
            D3D12_BLEND_INV_DEST_ALPHA,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        );
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_B8G8R8X8_UNORM],
            blend,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let t = render_target(device, DXGI_FORMAT_B8G8R8X8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&t]);
        // Red over a clear of blue with alpha 0, on the left half.
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 0.0, -1.0, 0.5, RED));
        // SAFETY: live objects.
        let back = drawn(device, |list| unsafe {
            clear(list, &views, [0.0, 0.0, 1.0, 0.0]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            read_target(device, list, &t)
        });
        // The X byte is undefined: blue, green, red only.
        back.pixels()
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<_>>()
    });
    let Some(image) = same("blended over a target without alpha", &results) else {
        return;
    };
    assert_eq!(image[0], [0, 0, 255], "the source, at destination alpha 1");
    assert_eq!(image[3], [255, 0, 0], "the clear where nothing was drawn");
}

// ---------------------------------------------------------------------
// A view's least mip.

/// A texture view's `ResourceMinLODClamp`: sampled at LOD 0, a view
/// clamped at 1 reads mip 1, at 1.5 mip 2 (the point mip filter rounds),
/// at 2 the last, and one clamped past its last mip reads zeros.
#[test]
fn a_view_clamped_to_a_least_mip_samples_no_mip_before_it() {
    const SIZE: (u32, u32) = (4, 4);
    let vs = colored_vs();
    let ps = sampling_ps(true);
    // Mip 0 red, mip 1 green, mip 2 blue (RGBA8, opaque).
    let colours = [0xff00_00ffu32, 0xff00_ff00, 0xffff_0000];
    let results = run(|host, device| {
        let srv = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV)];
        let smp = [one(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER)];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let rs = root_signature(device, &[pixel_table(&srv), pixel_table(&smp)], &[], flags);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 3,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateCommittedResource(
                &heap(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut made,
            )
        }
        .expect("a texture");
        let tex = made.expect("a texture");
        let clamps = [0.0f32, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 7.0];
        let targets: Vec<ID3D12Resource> = clamps
            .iter()
            .map(|_| render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1))
            .collect();
        let views = rtvs(device, &targets.iter().collect::<Vec<_>>());
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, WHITE));
        let views_heap = view_heap(device, host, 8).expect("a view heap");
        // SAFETY: plain object creation.
        let samplers: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a sampler heap");
        // Each mip's texels, in rows of 256 bytes.
        let mut staged = vec![0u8; 256 * 4 * 3];
        for (mip, colour) in colours.iter().enumerate() {
            let side = 4usize >> mip;
            for row in 0..side {
                for x in 0..side {
                    let at = mip * 1024 + row * 256 + x * 4;
                    staged[at..at + 4].copy_from_slice(&colour.to_le_bytes());
                }
            }
        }
        let up = upload_bytes(device, &staged);
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the footprints lie in the buffer, the
        // handles in their heaps.
        let backs = unsafe {
            for mip in 0..3u32 {
                let side = 4 >> mip;
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: mip,
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: u64::from(mip) * 1024,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: side,
                                Height: side,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
                drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            }
            barrier(
                &list,
                &tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );
            for (i, &clamp) in clamps.iter().enumerate() {
                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    ..Default::default()
                };
                d.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 3,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: clamp,
                };
                device.CreateShaderResourceView(
                    &tex,
                    Some(&d),
                    cpu_at(
                        device,
                        &views_heap,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        i as u32,
                    ),
                );
            }
            device.CreateSampler(
                &point_sampler(),
                cpu_at(device, &samplers, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 0),
            );
            clear(&list, &views, CLEAR);
            list.SetDescriptorHeaps(&[Some(views_heap.clone()), Some(samplers.clone())]);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetGraphicsRootDescriptorTable(1, samplers.GetGPUDescriptorHandleForHeapStart());
            for i in 0..clamps.len() {
                list.OMSetRenderTargets(1, Some(&views.handles[i]), false, None);
                list.SetGraphicsRootDescriptorTable(0, gpu_handle(device, &views_heap, i as u32));
                list.DrawInstanced(6, 1, 0, 0);
            }
            targets
                .iter()
                .map(|t| read_target(device, &list, t))
                .collect::<Vec<_>>()
        };
        execute(device, &list);
        backs
            .iter()
            .map(|b| px(&b.pixels(), 4, 1, 1))
            .collect::<Vec<_>>()
    });
    let Some(got) = same("sampled through clamped views", &results) else {
        return;
    };
    let c = |i: usize| colours[i].to_le_bytes();
    assert_eq!(
        got,
        vec![c(0), c(1), c(2), c(2), [0; 4], [0; 4], [0; 4], [0; 4]]
    );
}

/// A render target bound in a slot the pixel shader does not write keeps
/// what it held on D3D12, whatever the write mask: here a clear, under a
/// draw whose shader writes target 0 alone.
#[test]
fn a_target_the_pixel_shader_does_not_write_keeps_its_contents() {
    const SIZE: (u32, u32) = (4, 4);
    let (vs, ps) = (colored_vs(), colored_ps());
    let results = run(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let a = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let b = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(device, &[&a, &b]);
        let (_vb, vb) = vertices(device, &quad(-1.0, 1.0, 1.0, -1.0, 0.5, RED));
        // SAFETY: live objects.
        let (ra, rb) = drawn(device, |list| unsafe {
            clear(list, &views, [0.0, 0.0, 1.0, 1.0]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(list, SIZE);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
            list.OMSetRenderTargets(2, Some(&views.handles[0]), true, None);
            list.DrawInstanced(6, 1, 0, 0);
            (read_target(device, list, &a), read_target(device, list, &b))
        });
        (px(&ra.pixels(), 4, 1, 1), px(&rb.pixels(), 4, 1, 1))
    });
    let Some((a, b)) = same("two targets, one written", &results) else {
        return;
    };
    assert_eq!(a, [255, 0, 0, 255], "the target written");
    assert_eq!(
        b,
        [0, 0, 255, 255],
        "the target the shader has no output for"
    );
}
// ---------------------------------------------------------------------
// Resolves.

/// What a resolve test draws into and resolves.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Resolved {
    /// `R32_FLOAT` colour.
    Float,
    /// `R32_UINT` colour.
    Uint,
    /// `R32_TYPELESS` drawn as `D32_FLOAT` depth, resolved as
    /// `R32_FLOAT` (D3D12 resolves no depth or stencil format, and no
    /// stencil at all).
    Depth,
}

/// Writes 7 to an integer target.
fn seven_ps() -> Code {
    Code {
        hlsl: hlsl(
            "uint main(float4 p : SV_Position) : SV_Target { return 7; }",
            "ps_5_1",
        ),
        spirv: wgsl(
            "@fragment fn main() -> @location(0) u32 { return 7u; }",
            &[],
        ),
    }
}

/// A 4-sample 16 by 16 texture of `what`, cleared (colour 0.75 or 3,
/// depth 1), with a triangle drawn over its upper left half (colour 0.25
/// or 7, depth 0.25), so the pixels its edge crosses hold samples of both;
/// resolved with `mode` to a single-sampled texture at `at` (`rect` of
/// the source); the destination's bytes.
fn resolved(
    host: Host,
    device: &ID3D12Device,
    what: Resolved,
    mode: D3D12_RESOLVE_MODE,
    at: (u32, u32),
    rect: Option<windows::Win32::Foundation::RECT>,
) -> Vec<u8> {
    const SIZE: (u32, u32) = (16, 16);
    let vs = colored_vs();
    let (ps, ps_uint) = (colored_ps(), seven_ps());
    let depthy = what == Resolved::Depth;
    let (resource_format, view_format) = match what {
        Resolved::Float => (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT),
        Resolved::Uint => (DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT),
        Resolved::Depth => (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT),
    };
    let rs = ia_root(device);
    let pso = Pso {
        vs: Some(&vs),
        ps: (!depthy).then_some(if what == Resolved::Uint {
            &ps_uint
        } else {
            &ps
        }),
        input: colored_input(),
        targets: if depthy {
            vec![]
        } else {
            vec![resource_format]
        },
        dsv: if depthy {
            DXGI_FORMAT_D32_FLOAT
        } else {
            DXGI_FORMAT_UNKNOWN
        },
        samples: 4,
        depth: if depthy {
            depth_state(Some(D3D12_COMPARISON_FUNC_ALWAYS), true, None, false)
        } else {
            D3D12_DEPTH_STENCIL_DESC1::default()
        },
        ..Default::default()
    }
    .make(device, host, &rs)
    .expect("a pipeline");
    let flags = if depthy {
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    } else {
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    };
    let ms_state = if depthy {
        D3D12_RESOURCE_STATE_DEPTH_WRITE
    } else {
        D3D12_RESOURCE_STATE_RENDER_TARGET
    };
    let ms = texture(device, resource_format, SIZE, 4, flags, ms_state);
    let one = texture(
        device,
        resource_format,
        SIZE,
        1,
        flags,
        D3D12_RESOURCE_STATE_RESOLVE_DEST,
    );
    let (_vb, vb) = vertices(
        device,
        &tri(
            (-1.0, 1.0),
            (0.9, 1.0),
            (-1.0, -0.7),
            0.25,
            [0.25, 0.0, 0.0, 1.0],
        ),
    );
    let views = (!depthy).then(|| rtvs(device, &[&ms]));
    let ds = depthy.then(|| {
        let heap = cpu_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
        let h = cpu_at(device, &heap, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 0);
        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS,
            ..Default::default()
        };
        // SAFETY: live objects; the handle is in the heap.
        unsafe { device.CreateDepthStencilView(&ms, Some(&desc), h) };
        (heap, h)
    });
    let back = drawn(device, |list| unsafe {
        let l1: ID3D12GraphicsCommandList1 = list.cast().expect("list 1");
        match (&views, &ds) {
            (Some(v), _) => {
                if what == Resolved::Uint {
                    list.ClearRenderTargetView(v.handles[0], &[3.0, 0.0, 0.0, 0.0], None);
                } else {
                    list.ClearRenderTargetView(v.handles[0], &[0.75, 0.0, 0.0, 0.0], None);
                }
                list.OMSetRenderTargets(1, Some(&v.handles[0]), false, None);
            }
            (_, Some((_, h))) => {
                list.ClearDepthStencilView(*h, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                list.OMSetRenderTargets(0, None, false, Some(h));
            }
            _ => unreachable!(),
        }
        list.SetGraphicsRootSignature(&rs);
        list.SetPipelineState(&pso);
        whole(list, SIZE);
        ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb);
        list.DrawInstanced(3, 1, 0, 0);
        barrier(list, &ms, ms_state, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        let rect = rect.as_ref().map(std::ptr::from_ref);
        l1.ResolveSubresourceRegion(&one, 0, at.0, at.1, &ms, 0, rect, view_format, mode);
        barrier(
            list,
            &one,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        ReadBack::record(device, list, &one)
    });
    back.pixels()
}

/// Resolves of colour and depth with the modes Vulkan's resolves make,
/// whole and of a region (colour: to another place), read back alike. Before, an average of depth took sample zero's depth where
/// D3D12 averages. A min or max of colour (which D3D12 on the card this
/// was written on makes) is not made here: Vulkan resolves colour by
/// average alone, and the resolve is dropped as an error of the list.
#[test]
fn resolves_of_colour_and_depth_match() {
    let region = windows::Win32::Foundation::RECT {
        left: 2,
        top: 3,
        right: 12,
        bottom: 11,
    };
    let cases = [
        (Resolved::Float, D3D12_RESOLVE_MODE_AVERAGE, (0, 0), None),
        (
            Resolved::Float,
            D3D12_RESOLVE_MODE_AVERAGE,
            (4, 1),
            Some(region),
        ),
        (Resolved::Depth, D3D12_RESOLVE_MODE_AVERAGE, (0, 0), None),
        (Resolved::Depth, D3D12_RESOLVE_MODE_MIN, (0, 0), None),
        (Resolved::Depth, D3D12_RESOLVE_MODE_MAX, (0, 0), None),
        (
            Resolved::Depth,
            D3D12_RESOLVE_MODE_MAX,
            (2, 3),
            Some(region),
        ),
    ];
    for (what, mode, at, rect) in cases {
        let results = run(|host, device| resolved(host, device, what, mode, at, rect));
        let name = format!("{what:?} resolved by mode {} to {at:?}", mode.0);
        let Some(bytes) = same(&name, &results) else {
            continue;
        };
        // Something was resolved: the edge's pixels are neither value.
        let distinct: std::collections::BTreeSet<&[u8]> = bytes.chunks(4).collect();
        assert!(distinct.len() > 1, "{name}: one value");
    }
}

/// Dual-source blending: a pixel shader that writes `SV_Target0` and
/// `SV_Target1` (emitted as `Location 0` and `Location 1`, the same
/// shader a two-target pass uses) blended into one target with `SRC1_*`
/// factors uses its second output as `Index 1` of target 0, as D3D12
/// does, without interfering with two-target pipelines built from the
/// same shader bytecode, on both UNORM and HDR float targets and after
/// optimised pipeline links land.
#[test]
fn dual_source_blending_uses_output_one_as_src1() {
    const SIZE: (u32, u32) = (4, 4);
    let (vs, ps) = (colored_vs(), two_targets_ps());
    // Target cleared to [0.5, 0.5, 0.5, 1.0].
    // Vertex colour c = [0.4, 0.1, 0.0, 1.0]:
    //   SV_Target0 = c      = [0.4, 0.1, 0.0, 1.0]
    //   SV_Target1 = c.bgra = [0.0, 0.1, 0.4, 1.0]
    // With ONE * src0 + SRC1_COLOR * dst:
    //   R = 0.4 + 0.0 * 0.5 = 0.40 (102)
    //   G = 0.1 + 0.1 * 0.5 = 0.15 (38)
    //   B = 0.0 + 0.4 * 0.5 = 0.20 (51)
    // Without rewriting Location 1 to Location 0 Index 1, SRC1_COLOR reads
    // src0 instead of src1 on AMD ([153, 38, 0, 255]) and trips
    // VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239.
    let results = run(|host, device| {
        let rs = ia_root(device);
        let mut blend = no_blend();
        blend.RenderTarget[0] = blend_target(
            true,
            D3D12_BLEND_ONE,
            D3D12_BLEND_SRC1_COLOR,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        );
        let ds_unorm = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            blend,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a UNORM dual-source pipeline");
        // Same shader bytecode in an HDR RGBA16F dual-source pipeline (the
        // format of the scene colour buffer), with values past 1.0.
        let ds_hdr = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R16G16B16A16_FLOAT],
            blend,
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("an RGBA16F dual-source pipeline");
        // Same shader bytecode in a normal two-target pipeline: its
        // Location 1 output must remain target 1, not Index 1 of target 0.
        let mrt = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            targets: vec![DXGI_FORMAT_R8G8B8A8_UNORM; 2],
            blend: no_blend(),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a two-target pipeline sharing the same pixel shader");
        // Wait for background optimised links so both fast-link and
        // optimised-link paths are covered.
        larp_vk::d3d12::pso::engine_wait_optimised(device);

        let t_unorm = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let t_hdr = render_target(device, DXGI_FORMAT_R16G16B16A16_FLOAT, SIZE, 1);
        let t_mrt0 = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let t_mrt1 = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let v_unorm = rtvs(device, &[&t_unorm]);
        let v_hdr = rtvs(device, &[&t_hdr]);
        let v_mrt = rtvs(device, &[&t_mrt0, &t_mrt1]);
        let (_vb_u, vb_u) = vertices(
            device,
            &quad(-1.0, 1.0, 1.0, -1.0, 0.5, [0.4, 0.1, 0.0, 1.0]),
        );
        // HDR: c = [2.0, 0.5, 0.25, 1.0] -> src0 = [2.0, 0.5, 0.25, 1.0],
        // src1 = [0.25, 0.5, 2.0, 1.0]. Over dst = [12.0, 4.0, 2.0, 1.0]:
        //   R = 2.0 + 0.25 * 12.0 = 5.0
        //   G = 0.5 + 0.50 *  4.0 = 2.5
        //   B = 0.25 + 2.0 *  2.0 = 4.25
        let (_vb_h, vb_h) = vertices(
            device,
            &quad(-1.0, 1.0, 1.0, -1.0, 0.5, [2.0, 0.5, 0.25, 1.0]),
        );
        // SAFETY: live objects.
        let (ru, rh, rm0, rm1) = drawn(device, |list| unsafe {
            clear(list, &v_unorm, [0.5, 0.5, 0.5, 1.0]);
            clear(list, &v_hdr, [12.0, 4.0, 2.0, 1.0]);
            clear(list, &v_mrt, CLEAR);
            list.SetGraphicsRootSignature(&rs);
            whole(list, SIZE);
            list.SetPipelineState(&ds_unorm);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb_u);
            list.OMSetRenderTargets(1, Some(&v_unorm.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);

            list.SetPipelineState(&ds_hdr);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb_h);
            list.OMSetRenderTargets(1, Some(&v_hdr.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);

            list.SetPipelineState(&mrt);
            ia(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vb_u);
            list.OMSetRenderTargets(2, Some(v_mrt.handles.as_ptr()), false, None);
            list.DrawInstanced(6, 1, 0, 0);

            (
                read_target(device, list, &t_unorm),
                read_target(device, list, &t_hdr),
                read_target(device, list, &t_mrt0),
                read_target(device, list, &t_mrt1),
            )
        });
        (ru.pixels(), rh.pixels(), rm0.pixels(), rm1.pixels())
    });
    let Some((_, (u0, h0, m00, m10))) = results.first() else {
        return;
    };
    for (_, (u, h, m0, m1)) in &results[1..] {
        close("dual-source UNORM", u, u0, SIZE.0, 1);
        assert_eq!(h, h0, "dual-source RGBA16F");
        close("two-target 0", m0, m00, SIZE.0, 1);
        close("two-target 1", m1, m10, SIZE.0, 1);
    }
    let (u, h, m0, m1) = &results.last().unwrap().1;
    close(
        "dual-source UNORM expected",
        &px(u, 4, 1, 1),
        &[102, 38, 51, 255],
        1,
        1,
    );
    // Exact half-float values: 5.0 = 0x4500, 2.5 = 0x4100, 4.25 = 0x4440, 1.0 = 0x3c00.
    let f16_px: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes([h[2 * i], h[2 * i + 1]]));
    assert_eq!(f16_px, [0x4500, 0x4100, 0x4440, 0x3c00]);
    close(
        "two-target 0 expected",
        &px(m0, 4, 1, 1),
        &[102, 26, 0, 255],
        1,
        1,
    );
    close(
        "two-target 1 expected",
        &px(m1, 4, 1, 1),
        &[0, 26, 102, 255],
        1,
        1,
    );
}
