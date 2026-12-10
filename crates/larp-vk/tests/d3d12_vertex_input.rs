//! Vertex input against D3D12, on both of ours: the input layout set at
//! the draw (`VK_EXT_vertex_input_dynamic_state`) and the input layout in
//! the pipeline with only the strides set at the draw. The device picks
//! one of them (`chosen` in the pipeline engine: static on AMD's own
//! driver), so each body here runs on both whatever the card
//! ([`run_vertex_inputs`]), and every picture must match real D3D12's.

mod d3d12_common;

use d3d12_common::draws::*;
use d3d12_common::pipelines::*;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SIZE: (u32, u32) = (16, 16);
const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// A 2-D position (`POSITION`) and a colour (`COLOR`), passed on flat.
fn position_color_vs() -> Code {
    Code {
        hlsl: hlsl(
            "struct O { float4 p : SV_Position; nointerpolation float4 c : COLOR; };
             O main(float2 p : POSITION, float4 c : COLOR) { O o; o.p = float4(p, 0.5, 1); o.c = c; return o; }",
            "vs_5_1",
        ),
        spirv: wgsl(
            "struct O { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) c: vec4<f32> }
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec4<f32>) -> O {
                 return O(vec4<f32>(p, 0.5, 1.0), c);
             }",
            &["larp.in 0 0 POSITION", "larp.in 1 0 COLOR"],
        ),
    }
}

/// The input layout of [`position_color_vs`]: positions in slot 0 per
/// vertex, colours in slot 1 (per instance with `step`).
fn position_color(step: Option<u32>) -> Vec<D3D12_INPUT_ELEMENT_DESC> {
    vec![
        element(c"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, None),
        element(c"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, step),
    ]
}

/// Packs a colour of `r g b a` bytes as `R8G8B8A8_UNORM` reads it.
fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

/// Draws with `body` into one cleared `SIZE` target and reads it back.
fn picture(
    device: &ID3D12Device,
    rs: &ID3D12RootSignature,
    clear_to: [f32; 4],
    body: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Vec<u8> {
    let t = render_target(device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
    let views = rtvs(device, &[&t]);
    let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: live objects.
    unsafe {
        clear(&list, &views, clear_to);
        list.SetGraphicsRootSignature(rs);
        whole(&list, SIZE);
        list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }
    body(&list);
    barrier(
        &list,
        &t,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let back = ReadBack::record(device, &list, &t);
    execute(device, &list);
    back.pixels()
}

/// Every picture the same as D3D12's; D3D12's, if there was one.
fn agreed(what: &str, results: &[(VertexInput, Vec<u8>)]) -> Option<Vec<u8>> {
    let image = same(what, results)?;
    // A picture of nothing would agree as well as any.
    assert!(
        image.chunks(4).any(|p| p != image[..4].as_ref()),
        "{what}: nothing was drawn"
    );
    Some(image)
}

#[test]
fn an_indexed_draw_from_two_vertex_buffers_of_different_strides() {
    let (vs, ps) = (position_color_vs(), colored_ps());
    let results = run_vertex_inputs(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: position_color(None),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        // Positions in 12-byte records (a float of padding each) from byte
        // 16, colours in 4-byte ones: a vertex of nothing first, the base
        // vertex skips it.
        let mut p = vec![0f32; 4];
        for (x, y) in [
            (9.0, 9.0),
            (-1.0, 1.0),
            (0.0, 1.0),
            (-1.0, -0.5),
            (0.0, -0.5),
        ] {
            p.extend([x, y, 7.0]);
        }
        let pb = upload_bytes(device, &bytes_of(&p));
        let colors = [
            rgba(9, 9, 9, 9),
            rgba(255, 0, 0, 255),
            rgba(0, 255, 0, 255),
            rgba(0, 0, 255, 255),
            rgba(255, 255, 0, 255),
        ];
        let cb = upload_bytes(device, &bytes_of(&colors));
        // Two triangles of the quad: the first is red (its first vertex),
        // the second blue.
        let indices: [u16; 6] = [0, 1, 2, 2, 1, 3];
        let ib = upload_bytes(device, &bytes_of(&indices));
        picture(device, &rs, CLEAR, |list| unsafe {
            // SAFETY: live objects.
            list.SetPipelineState(&pso);
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 16, 60, 12), vbv(&cb, 0, 20, 4)]));
            list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: ib.GetGPUVirtualAddress(),
                SizeInBytes: 12,
                Format: DXGI_FORMAT_R16_UINT,
            }));
            list.DrawIndexedInstanced(6, 1, 0, 1, 0);
        })
    });
    let Some(image) = agreed("two strides, indexed", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 0, 0), [255, 0, 0, 255]);
    assert_eq!(px(&image, 16, 7, 10), [0, 0, 255, 255]);
    assert_eq!(px(&image, 16, 15, 15), [0, 0, 0, 0]);
}

#[test]
fn a_stride_changed_between_two_draws_of_one_pipeline() {
    let (vs, ps) = (position_color_vs(), colored_ps());
    let results = run_vertex_inputs(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: position_color(Some(1)),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        // Read 8 bytes apart, the first three positions make a triangle at
        // the top left; 16 apart (positions 0, 2, 4), a narrow one along
        // the left edge; 8 apart from position 3, one at the bottom.
        let p: [[f32; 2]; 6] = [
            [-1.0, 1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, -1.0],
            [-0.5, 0.0],
            [0.0, -1.0],
        ];
        let pb = upload_bytes(device, &bytes_of(&p));
        let colors = [
            rgba(255, 0, 0, 255),
            rgba(0, 255, 0, 255),
            rgba(0, 0, 255, 255),
            rgba(255, 255, 0, 255),
        ];
        let cb = upload_bytes(device, &bytes_of(&colors));
        picture(device, &rs, CLEAR, |list| unsafe {
            // SAFETY: live objects.
            list.SetPipelineState(&pso);
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 0, 48, 8), vbv(&cb, 0, 16, 4)]));
            // Red.
            list.DrawInstanced(3, 1, 0, 0);
            // The same views but for their strides: positions 0, 2, 4;
            // colours 8 bytes apart, instance 1's the third (blue).
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 0, 48, 16), vbv(&cb, 0, 16, 8)]));
            list.DrawInstanced(3, 1, 0, 1);
            // Back to 8 and 4 apart: from position 3, yellow.
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 0, 48, 8), vbv(&cb, 0, 16, 4)]));
            list.DrawInstanced(3, 1, 3, 3);
        })
    });
    let Some(image) = agreed("a stride changed", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 4, 1), [255, 0, 0, 255]);
    assert_eq!(px(&image, 16, 0, 6), [0, 0, 255, 255]);
    assert_eq!(px(&image, 16, 9, 14), [255, 255, 0, 255]);
}

#[test]
fn an_instanced_draw_with_step_rates() {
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
    let results = run_vertex_inputs(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: vec![
                element(c"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, None),
                element(c"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, Some(3)),
                element(c"OFFSET", 0, DXGI_FORMAT_R32G32_FLOAT, 2, 4, Some(1)),
            ],
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        // A small square at the top left, moved by each instance's offset
        // to one of 3 by 2 places; a colour per 3 instances.
        let p: [[f32; 2]; 6] = [
            [-1.0, 1.0],
            [-0.5, 1.0],
            [-1.0, 0.5],
            [-0.5, 1.0],
            [-0.5, 0.5],
            [-1.0, 0.5],
        ];
        let pb = upload_bytes(device, &bytes_of(&p));
        let colors = [
            rgba(255, 0, 0, 255),
            rgba(0, 255, 0, 255),
            rgba(0, 0, 255, 255),
        ];
        let cb = upload_bytes(device, &bytes_of(&colors));
        // 12-byte records, the offset at byte 4 of each.
        let mut o = Vec::new();
        for (x, y) in [
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.0, -0.5),
            (0.5, -0.5),
            (1.0, -0.5),
        ] {
            o.extend([9.0f32, x, y]);
        }
        let ob = upload_bytes(device, &bytes_of(&o));
        picture(device, &rs, CLEAR, |list| unsafe {
            // SAFETY: live objects.
            list.SetPipelineState(&pso);
            list.IASetVertexBuffers(
                0,
                Some(&[vbv(&pb, 0, 48, 8), vbv(&cb, 0, 12, 4), vbv(&ob, 0, 72, 12)]),
            );
            // Instances 1..6 (the first place left empty). A step rate
            // counts from the start instance: instances 1, 2, 3 take
            // colour 1, instances 4 and 5 colour 2.
            list.DrawInstanced(6, 5, 0, 1);
        })
    });
    let Some(image) = agreed("step rates", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 1, 1), [0, 0, 0, 0]);
    assert_eq!(px(&image, 16, 5, 1), [0, 255, 0, 255]);
    assert_eq!(px(&image, 16, 9, 1), [0, 255, 0, 255]);
    assert_eq!(px(&image, 16, 1, 5), [0, 255, 0, 255]);
    assert_eq!(px(&image, 16, 5, 5), [0, 0, 255, 255]);
    assert_eq!(px(&image, 16, 9, 5), [0, 0, 255, 255]);
}

#[test]
fn a_pipeline_without_vertex_input_between_two_draws_with_it() {
    let (vs, ps) = (position_color_vs(), colored_ps());
    // A triangle at the bottom left from the vertex id alone, white.
    let bare = Code {
        hlsl: hlsl(
            "struct O { float4 p : SV_Position; nointerpolation float4 c : COLOR; };
             O main(uint i : SV_VertexID) {
                 O o; o.p = float4(i == 1 ? -0.5 : -1, i == 2 ? -0.5 : -1, 0.5, 1); o.c = 1; return o;
             }",
            "vs_5_1",
        ),
        spirv: wgsl(
            "struct O { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) c: vec4<f32> }
             @vertex fn main(@builtin(vertex_index) i: u32) -> O {
                 let x = select(-1.0, -0.5, i == 1u);
                 let y = select(-1.0, -0.5, i == 2u);
                 return O(vec4<f32>(x, y, 0.5, 1.0), vec4<f32>(1.0));
             }",
            &[],
        ),
    };
    let results = run_vertex_inputs(|host, device| {
        let rs = ia_root(device);
        let with = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: position_color(None),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let without = Pso {
            vs: Some(&bare),
            ps: Some(&ps),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let p: [[f32; 2]; 9] = [
            [-1.0, 1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, -1.0],
            [0.0, -1.0],
            [1.0, 0.0],
        ];
        // The same positions 16 bytes apart (a float pair of padding).
        let wide: Vec<f32> = p.iter().flat_map(|&[x, y]| [x, y, 9.0, 9.0]).collect();
        let pb = upload_bytes(device, &bytes_of(&p));
        let wb = upload_bytes(device, &bytes_of(&wide));
        let colors: Vec<u32> = (0..9)
            .map(|i| {
                [
                    rgba(255, 0, 0, 255),
                    rgba(0, 255, 0, 255),
                    rgba(0, 0, 255, 255),
                ][i / 3]
            })
            .collect();
        let cb = upload_bytes(device, &bytes_of(&colors));
        picture(device, &rs, CLEAR, |list| unsafe {
            // SAFETY: live objects.
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 0, 72, 8), vbv(&cb, 0, 36, 4)]));
            list.SetPipelineState(&with);
            // Red, top left.
            list.DrawInstanced(3, 1, 0, 0);
            list.SetPipelineState(&without);
            list.DrawInstanced(3, 1, 0, 0);
            // The buffers bound before the pipeline without input: green,
            // top right.
            list.SetPipelineState(&with);
            list.DrawInstanced(3, 1, 3, 0);
            // Buffers of another stride set while the pipeline without
            // input is bound: blue, bottom right.
            list.SetPipelineState(&without);
            list.IASetVertexBuffers(0, Some(&[vbv(&wb, 0, 144, 16)]));
            list.DrawInstanced(3, 1, 0, 0);
            list.SetPipelineState(&with);
            list.DrawInstanced(3, 1, 6, 0);
        })
    });
    let Some(image) = agreed("a pipeline without input between", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 1, 1), [255, 0, 0, 255]);
    assert_eq!(px(&image, 16, 14, 1), [0, 255, 0, 255]);
    assert_eq!(px(&image, 16, 14, 14), [0, 0, 255, 255]);
    assert_eq!(px(&image, 16, 1, 14), [255, 255, 255, 255]);
}

#[test]
fn an_input_slot_given_a_null_view_reads_zeros() {
    let (vs, ps) = (position_color_vs(), colored_ps());
    let results = run_vertex_inputs(|host, device| {
        let rs = ia_root(device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: position_color(None),
            ..Default::default()
        }
        .make(device, host, &rs)
        .expect("a pipeline");
        let p: [[f32; 2]; 3] = [[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]];
        let pb = upload_bytes(device, &bytes_of(&p));
        let colors = [rgba(0, 255, 0, 255); 3];
        let cb = upload_bytes(device, &bytes_of(&colors));
        picture(device, &rs, WHITE, |list| unsafe {
            // SAFETY: live objects.
            list.SetPipelineState(&pso);
            list.IASetVertexBuffers(0, Some(&[vbv(&pb, 0, 24, 8), vbv(&cb, 0, 12, 4)]));
            list.DrawInstanced(3, 1, 0, 0);
            // The colour slot's view made null: the colours read as zeros.
            list.IASetVertexBuffers(1, Some(&[D3D12_VERTEX_BUFFER_VIEW::default()]));
            list.DrawInstanced(3, 1, 0, 0);
        })
    });
    let Some(image) = agreed("a null view", &results) else {
        return;
    };
    assert_eq!(px(&image, 16, 1, 1), [0, 0, 0, 0]);
    assert_eq!(px(&image, 16, 15, 15), [255, 255, 255, 255]);
}
