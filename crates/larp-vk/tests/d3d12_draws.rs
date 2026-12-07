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
