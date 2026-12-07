//! Pipeline states that need a device feature: wireframe, logic ops,
//! instance step rates, several viewports, line modes and null vertex
//! buffers, drawn on this machine's card (whole and from libraries) where
//! it has the feature, and refused where it has not. Passes without a
//! card (said on stderr).

mod pipeline_common;

use std::sync::Arc;

use larp_bind::{Stage, block};
use larp_vk::LinkMode;
use larp_vk::ash::vk;
use larp_vk::pipeline::*;
use pipeline_common::*;

fn shader(stage: Stage, src: &str) -> Arc<Shader> {
    Arc::new(Shader::new(stage, wgsl(src), block(stage, &[])))
}

/// Positions scaled by `scale`.
fn vs_scaled(scale: f32) -> Arc<Shader> {
    shader(
        Stage::Vertex,
        &format!(
            "@vertex fn main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {{
                return vec4<f32>(pos * {scale:?}, 0.5, 1.0);
            }}"
        ),
    )
}

/// Positions, and a colour per instance passed on.
fn vs_colored() -> Arc<Shader> {
    shader(
        Stage::Vertex,
        "struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }
        @vertex fn main(@location(0) pos: vec2<f32>, @location(1) color: vec4<f32>) -> Out {
            return Out(vec4<f32>(pos, 0.5, 1.0), color);
        }",
    )
}

fn ps_constant(c: [f32; 4]) -> Arc<Shader> {
    shader(
        Stage::Pixel,
        &format!(
            "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>({:?}, {:?}, {:?}, {:?}); }}",
            c[0], c[1], c[2], c[3]
        ),
    )
}

fn ps_input() -> Arc<Shader> {
    shader(
        Stage::Pixel,
        "@fragment fn main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> { return color; }",
    )
}

const TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

fn floats(f: &[f32]) -> Vec<u8> {
    f.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn buffer(gpu: &Gpu, data: &[f32]) -> Buf {
    let b = Buf::new(
        gpu,
        (data.len() * 4).max(16) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    b.write(0, &floats(data));
    b
}

fn input(bindings: &[(vk::VertexInputRate, u32)], attributes: &[(u32, vk::Format)]) -> VertexInput {
    VertexInput {
        bindings: bindings
            .iter()
            .enumerate()
            .map(|(i, &(rate, divisor))| VertexBinding {
                binding: i as u32,
                rate,
                divisor,
            })
            .collect(),
        attributes: attributes
            .iter()
            .enumerate()
            .map(|(i, &(binding, format))| VertexAttribute {
                location: i as u32,
                binding,
                format,
                offset: 0,
            })
            .collect(),
    }
}

fn desc(
    vs: Arc<Shader>,
    ps: Arc<Shader>,
    input: VertexInput,
    primitive: PrimitiveClass,
) -> GraphicsDesc {
    let mut d = GraphicsDesc::new(
        Geometry::Vertex {
            shader: vs,
            input,
            primitive,
            geometry: None,
        },
        Some(ps),
    );
    d.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
    d
}

/// The engines to draw with: whole pipelines, and fast-linked libraries
/// where the device has them.
fn engines(gpu: &Gpu) -> Vec<Engine> {
    let mut modes = vec![LinkMode::Whole];
    if gpu.device.caps().graphics_pipeline_library {
        modes.push(LinkMode::FastLink);
    }
    modes
        .into_iter()
        .map(|mode| {
            Engine::new(
                gpu.device.clone(),
                EngineOptions {
                    link_mode: Some(mode),
                    heap_capacity: HEAP,
                    ..EngineOptions::default()
                },
            )
            .expect("an engine")
        })
        .collect()
}

/// Draws `vertices` x `instances` with `p` from `buffers`, with `values`
/// for the rest.
#[allow(clippy::too_many_arguments)]
fn render(
    gpu: &Gpu,
    engine: &Engine,
    p: &Pipeline,
    buffers: &[VertexBuffer],
    topology: vk::PrimitiveTopology,
    viewports: &[vk::Viewport],
    scissors: &[vk::Rect2D],
    (vertices, instances): (u32, u32),
) -> Vec<[f32; 4]> {
    draw(
        gpu,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::UNDEFINED,
        |cmd| {
            let values = DrawValues {
                viewports,
                scissors,
                vertex_buffers: buffers,
                topology,
                ..DrawValues::default()
            };
            // SAFETY: a recording command buffer inside a rendering scope;
            // the pipeline and buffers live across the submission.
            unsafe {
                engine.bind(cmd, p, &values);
                gpu.raw().cmd_draw(cmd, vertices, instances, 0, 0);
            }
        },
    )
}

fn vb(b: &Buf, stride: u64) -> VertexBuffer {
    VertexBuffer {
        buffer: b.buffer,
        offset: 0,
        size: b.size,
        stride,
    }
}

#[test]
fn wireframe_draws_the_edges_only_where_fill_mode_non_solid_is_on() {
    let Some(gpu) = gpu() else { return };
    let tri = buffer(&gpu, &TRIANGLE);
    let (v, s) = viewport();
    for engine in engines(&gpu) {
        let mut d = desc(
            vs_scaled(0.5),
            ps_constant(RED),
            input(
                &[(vk::VertexInputRate::VERTEX, 1)],
                &[(0, vk::Format::R32G32_SFLOAT)],
            ),
            PrimitiveClass::Triangle,
        );
        d.raster.polygon_mode = vk::PolygonMode::LINE;
        if !gpu.device.caps().fill_mode_non_solid {
            assert!(engine.graphics(&d).is_err());
            eprintln!("skipped: no fillModeNonSolid (refused)");
            continue;
        }
        let p = engine.graphics(&d).expect("a wireframe pipeline");
        let px = render(
            &gpu,
            &engine,
            &p,
            &[vb(&tri, 8)],
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &v,
            &s,
            (3, 1),
        );
        // The triangle spans pixels 8.. on both axes: its inside is
        // empty, its left edge drawn.
        assert_eq!(at(&px, 12, 12), [0.0; 4], "the inside");
        assert!(
            (7..=8).any(|x| near(at(&px, x, 12), RED)),
            "the left edge: {:?} {:?}",
            at(&px, 7, 12),
            at(&px, 8, 12)
        );
        d.raster.polygon_mode = vk::PolygonMode::FILL;
        let filled = engine.graphics(&d).unwrap();
        let px = render(
            &gpu,
            &engine,
            &filled,
            &[vb(&tri, 8)],
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &v,
            &s,
            (3, 1),
        );
        assert!(near(at(&px, 12, 12), RED));
        gpu.device.wait_idle().unwrap();
    }
    gpu.assert_valid();
}

#[test]
fn a_logic_op_replaces_blending_where_the_device_has_logic_op() {
    let Some(gpu) = gpu() else { return };
    let tri = buffer(&gpu, &TRIANGLE);
    let (v, s) = viewport();
    for engine in engines(&gpu) {
        for (op, expected) in [(vk::LogicOp::SET, [1.0; 4]), (vk::LogicOp::CLEAR, [0.0; 4])] {
            let mut d = desc(
                vs_scaled(1.0),
                ps_constant([0.25, 0.5, 0.75, 1.0]),
                input(
                    &[(vk::VertexInputRate::VERTEX, 1)],
                    &[(0, vk::Format::R32G32_SFLOAT)],
                ),
                PrimitiveClass::Triangle,
            );
            d.blend.logic_op = Some(op);
            if !gpu.device.caps().logic_op {
                assert!(engine.graphics(&d).is_err());
                eprintln!("skipped: no logicOp (refused)");
                continue;
            }
            let p = engine.graphics(&d).expect("a pipeline with a logic op");
            let px = render(
                &gpu,
                &engine,
                &p,
                &[vb(&tri, 8)],
                vk::PrimitiveTopology::TRIANGLE_LIST,
                &v,
                &s,
                (3, 1),
            );
            assert!(
                near(at(&px, 16, 16), expected),
                "{:?}: {:?}",
                op.as_raw(),
                at(&px, 16, 16)
            );
        }
        gpu.device.wait_idle().unwrap();
    }
    gpu.assert_valid();
}

#[test]
fn an_instance_step_rate_repeats_each_element_for_that_many_instances() {
    let Some(gpu) = gpu() else { return };
    let caps = *gpu.device.caps();
    let tri = buffer(&gpu, &TRIANGLE);
    // Two instances, added: element 0 is (0.25, 0, 0, 0.25), element 1
    // (0, 0.5, 0, 0.5).
    let colors = buffer(&gpu, &[0.25, 0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.5]);
    let (v, s) = viewport();
    for engine in engines(&gpu) {
        for (divisor, expected) in [
            (1, [0.25, 0.5, 0.0, 0.75]),
            (2, [0.5, 0.0, 0.0, 0.5]),
            (0, [0.5, 0.0, 0.0, 0.5]),
        ] {
            let mut d = desc(
                vs_colored(),
                ps_input(),
                input(
                    &[
                        (vk::VertexInputRate::VERTEX, 1),
                        (vk::VertexInputRate::INSTANCE, divisor),
                    ],
                    &[
                        (0, vk::Format::R32G32_SFLOAT),
                        (1, vk::Format::R32G32B32A32_SFLOAT),
                    ],
                ),
                PrimitiveClass::Triangle,
            );
            d.blend.attachments = vec![AttachmentBlend {
                enable: true,
                src_color: vk::BlendFactor::ONE,
                dst_color: vk::BlendFactor::ONE,
                src_alpha: vk::BlendFactor::ONE,
                dst_alpha: vk::BlendFactor::ONE,
                ..AttachmentBlend::default()
            }];
            let offered = divisor == 1
                || (caps.vertex_attribute_divisor.is_some()
                    && (divisor != 0 || caps.vertex_attribute_zero_divisor));
            if !offered {
                assert!(engine.graphics(&d).is_err());
                eprintln!("skipped: no step rate of {divisor} (refused)");
                continue;
            }
            let p = engine.graphics(&d).expect("a pipeline with a step rate");
            let px = render(
                &gpu,
                &engine,
                &p,
                &[vb(&tri, 8), vb(&colors, 16)],
                vk::PrimitiveTopology::TRIANGLE_LIST,
                &v,
                &s,
                (3, 2),
            );
            assert!(
                near(at(&px, 16, 16), expected),
                "step rate {divisor}: {:?}",
                at(&px, 16, 16)
            );
        }
        gpu.device.wait_idle().unwrap();
    }
    gpu.assert_valid();
}

#[test]
fn several_viewports_are_set_where_the_device_has_them_and_the_first_is_drawn_to() {
    let Some(gpu) = gpu() else { return };
    let tri = buffer(&gpu, &TRIANGLE);
    let half = |x: f32| vk::Viewport {
        x,
        y: 0.0,
        width: SIZE.width as f32 / 2.0,
        height: SIZE.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let viewports = [half(0.0), half(SIZE.width as f32 / 2.0)];
    let scissor = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: SIZE,
    };
    let scissors = [scissor, scissor];
    for engine in engines(&gpu) {
        let d = desc(
            vs_scaled(1.0),
            ps_constant(RED),
            input(
                &[(vk::VertexInputRate::VERTEX, 1)],
                &[(0, vk::Format::R32G32_SFLOAT)],
            ),
            PrimitiveClass::Triangle,
        );
        let p = engine.graphics(&d).unwrap();
        let px = render(
            &gpu,
            &engine,
            &p,
            &[vb(&tri, 8)],
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &viewports,
            &scissors,
            (3, 1),
        );
        // Without a viewport index from the shader, viewport 0: the left half.
        assert!(near(at(&px, 8, 16), RED));
        assert_eq!(at(&px, 24, 16), [0.0; 4]);
        gpu.device.wait_idle().unwrap();
    }
    eprintln!("multiViewport: {}", gpu.device.caps().multi_viewport);
    gpu.assert_valid();
}

#[test]
fn every_line_mode_draws_a_line_and_one_the_device_lacks_draws_the_default() {
    let Some(gpu) = gpu() else { return };
    // A line across the middle of row 16.
    let y = -1.0 + 16.5 / 16.0;
    let line = buffer(&gpu, &[-0.9, y, 0.9, y]);
    let (v, s) = viewport();
    let caps = *gpu.device.caps();
    eprintln!(
        "lines: {:?}, rectangular {}, bresenham {}, smooth {}, wide {}",
        caps.line_rasterization,
        caps.rectangular_lines,
        caps.bresenham_lines,
        caps.smooth_lines,
        caps.wide_lines
    );
    for engine in engines(&gpu) {
        for mode in [
            None,
            Some(LineMode::Aliased),
            Some(LineMode::AlphaAntialiased),
            Some(LineMode::Quadrilateral { wide: false }),
            Some(LineMode::Quadrilateral { wide: true }),
        ] {
            let mut d = desc(
                vs_scaled(1.0),
                ps_constant(RED),
                input(
                    &[(vk::VertexInputRate::VERTEX, 1)],
                    &[(0, vk::Format::R32G32_SFLOAT)],
                ),
                PrimitiveClass::Line,
            );
            d.raster.line = mode;
            let p = engine.graphics(&d).expect("a line pipeline");
            let px = render(
                &gpu,
                &engine,
                &p,
                &[vb(&line, 8)],
                vk::PrimitiveTopology::LINE_LIST,
                &v,
                &s,
                (2, 1),
            );
            let drawn = at(&px, 16, 16);
            assert!(drawn[0] > 0.0, "{mode:?}: {drawn:?}");
            assert_eq!(at(&px, 16, 4), [0.0; 4], "{mode:?}: far from the line");
        }
        gpu.device.wait_idle().unwrap();
    }
    gpu.assert_valid();
}

#[test]
fn a_null_vertex_buffer_reads_zeros_where_the_device_has_null_descriptors() {
    let Some(gpu) = gpu() else { return };
    if !gpu.device.caps().null_descriptor {
        eprintln!("skipped: no nullDescriptor (a null buffer is left unbound)");
        return;
    }
    let tri = buffer(&gpu, &TRIANGLE);
    let colors = buffer(&gpu, &[0.0, 1.0, 0.0, 1.0]);
    let (v, s) = viewport();
    for engine in engines(&gpu) {
        let d = desc(
            vs_colored(),
            ps_input(),
            input(
                &[
                    (vk::VertexInputRate::VERTEX, 1),
                    (vk::VertexInputRate::INSTANCE, 1),
                ],
                &[
                    (0, vk::Format::R32G32_SFLOAT),
                    (1, vk::Format::R32G32B32A32_SFLOAT),
                ],
            ),
            PrimitiveClass::Triangle,
        );
        let p = engine.graphics(&d).unwrap();
        let with = render(
            &gpu,
            &engine,
            &p,
            &[vb(&tri, 8), vb(&colors, 16)],
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &v,
            &s,
            (3, 1),
        );
        assert!(near(at(&with, 16, 16), [0.0, 1.0, 0.0, 1.0]));
        let null = VertexBuffer {
            buffer: vk::Buffer::null(),
            offset: 0,
            size: 0,
            stride: 16,
        };
        let without = render(
            &gpu,
            &engine,
            &p,
            &[vb(&tri, 8), null],
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &v,
            &s,
            (3, 1),
        );
        let got = at(&without, 16, 16);
        assert_eq!(got[..3], [0.0; 3], "a null buffer reads zeros: {got:?}");
        gpu.device.wait_idle().unwrap();
    }
    gpu.assert_valid();
}
