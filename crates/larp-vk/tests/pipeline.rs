//! Pipelines made from libraries on this machine's card, drawn with and
//! read back. Passes without a card (said on stderr).

mod pipeline_common;

use std::collections::HashSet;
use std::sync::Arc;

use larp_bind::{Arg, Stage, block};
use larp_vk::LinkMode;
use larp_vk::ash::vk;
use larp_vk::pipeline::*;
use pipeline_common::*;

const VS: &str = "
@vertex fn main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos * SCALE, 0.5, 1.0);
}";

fn vertex(scale: &str) -> Arc<Shader> {
    let src = VS.replace("SCALE", scale);
    Arc::new(Shader::new(
        Stage::Vertex,
        wgsl(&src),
        block(Stage::Vertex, &[]),
    ))
}

fn pixel_constant(color: [f32; 4]) -> Arc<Shader> {
    let src = format!(
        "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>({:?}, {:?}, {:?}, {:?}); }}",
        color[0], color[1], color[2], color[3]
    );
    Arc::new(Shader::new(
        Stage::Pixel,
        wgsl(&src),
        block(Stage::Pixel, &[]),
    ))
}

/// A pixel shader that returns the root constants of its block: four
/// floats at the pixel stage's offset (128) of the push constants.
fn pixel_push() -> Arc<Shader> {
    let src = "
struct Push { color: vec4<f32> }
var<immediate> pc: Push;
@fragment fn main() -> @location(0) vec4<f32> { return pc.color; }";
    Arc::new(Shader::new(
        Stage::Pixel,
        wgsl_push_at(src, 128),
        block(Stage::Pixel, &[Arg::Constants(4)]),
    ))
}

const PUSH_COLOR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

/// A triangle over the whole target, clockwise in framebuffer
/// coordinates: front-facing with `FrontFace::CLOCKWISE`.
const TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

fn vertex_geometry(shader: Arc<Shader>) -> Geometry {
    Geometry::Vertex {
        shader,
        input: VertexInput {
            bindings: vec![VertexBinding {
                binding: 0,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            }],
            attributes: vec![VertexAttribute {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            }],
        },
        primitive: PrimitiveClass::Triangle,
        geometry: None,
    }
}

/// One permutation and the colour it leaves at the target's centre.
struct Permutation {
    desc: GraphicsDesc,
    expected: [f32; 4],
}

fn permutations() -> Vec<Permutation> {
    let vertices = [vertex("1.0"), vertex("0.75")];
    let pixels = [
        (pixel_constant([1.0, 0.0, 0.0, 0.5]), [1.0, 0.0, 0.0, 0.5]),
        (pixel_constant([0.0, 1.0, 0.0, 0.5]), [0.0, 1.0, 0.0, 0.5]),
        (pixel_push(), PUSH_COLOR),
    ];
    let mut out = Vec::new();
    for vs in &vertices {
        for (ps, color) in &pixels {
            for blend in [false, true] {
                for depth_fails in [false, true] {
                    for cull in [vk::CullModeFlags::NONE, vk::CullModeFlags::FRONT] {
                        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT]
                        {
                            let mut desc =
                                GraphicsDesc::new(vertex_geometry(vs.clone()), Some(ps.clone()));
                            desc.targets.colors = vec![format];
                            desc.targets.depth = vk::Format::D32_SFLOAT;
                            desc.raster.cull = cull;
                            desc.raster.front_face = vk::FrontFace::CLOCKWISE;
                            if blend {
                                desc.blend.attachments = vec![AttachmentBlend {
                                    enable: true,
                                    src_color: vk::BlendFactor::SRC_ALPHA,
                                    dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                                    ..AttachmentBlend::default()
                                }];
                            }
                            if depth_fails {
                                desc.depth_stencil.depth_test = true;
                                desc.depth_stencil.depth_write = true;
                                desc.depth_stencil.depth_compare = vk::CompareOp::GREATER;
                            }
                            let drawn = !depth_fails && cull == vk::CullModeFlags::NONE;
                            let expected = match (drawn, blend) {
                                (false, _) => [0.0; 4],
                                (true, false) => *color,
                                (true, true) => {
                                    let a = color[3];
                                    [color[0] * a, color[1] * a, color[2] * a, a]
                                }
                            };
                            out.push(Permutation { desc, expected });
                        }
                    }
                }
            }
        }
    }
    out
}

/// Draws the triangle with `handle` (a pipeline of `p`) and the root
/// constants of the pixel stage.
fn render(
    gpu: &Gpu,
    engine: &Engine,
    p: &Pipeline,
    handle: vk::Pipeline,
    vb: &Buf,
) -> Vec<[f32; 4]> {
    let desc = p.graphics_desc().unwrap();
    let (viewports, scissors) = viewport();
    draw(gpu, desc.targets.colors[0], desc.targets.depth, |cmd| {
        let buffers = [VertexBuffer {
            buffer: vb.buffer,
            offset: 0,
            size: vk::WHOLE_SIZE,
            stride: 8,
        }];
        let values = DrawValues {
            viewports: &viewports,
            scissors: &scissors,
            vertex_buffers: &buffers,
            ..DrawValues::default()
        };
        let layout = p.layout();
        let bytes: Vec<u8> = PUSH_COLOR.iter().flat_map(|f| f.to_le_bytes()).collect();
        // SAFETY: a recording command buffer inside a rendering scope; the
        // pipeline and buffer live across the submission.
        unsafe {
            gpu.raw()
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, handle);
            engine.record_dynamic(cmd, p, &values);
            let range = layout.push_ranges[1];
            gpu.raw()
                .cmd_push_constants(cmd, layout.raw, range.stage_flags, range.offset, &bytes);
            gpu.raw().cmd_draw(cmd, 3, 1, 0, 0);
        }
    })
}

fn triangle(gpu: &Gpu) -> Buf {
    let vb = Buf::new(gpu, 64, vk::BufferUsageFlags::VERTEX_BUFFER);
    let bytes: Vec<u8> = TRIANGLE.iter().flat_map(|f| f.to_le_bytes()).collect();
    vb.write(0, &bytes);
    vb
}

fn engine(gpu: &Gpu, mode: LinkMode) -> Option<Engine> {
    if mode != LinkMode::Whole && !gpu.device.caps().graphics_pipeline_library {
        eprintln!("skipped {mode:?}: no VK_EXT_graphics_pipeline_library");
        return None;
    }
    Some(
        Engine::new(
            gpu.device.clone(),
            EngineOptions {
                link_mode: Some(mode),
                heap_capacity: HEAP,
                ..EngineOptions::default()
            },
        )
        .expect("an engine"),
    )
}

#[test]
fn permutations_share_their_libraries_and_draw_alike_fast_linked_optimised_and_whole() {
    let Some(gpu) = gpu() else { return };
    let perms = permutations();
    let vb = triangle(&gpu);
    let Some(fast) = engine(&gpu, LinkMode::FastLink) else {
        return;
    };
    eprintln!(
        "dynamics: {:?}, descriptors {:?}",
        fast.dynamics(),
        fast.descriptor_mode()
    );

    let pipelines: Vec<Pipeline> = perms
        .iter()
        .map(|p| fast.graphics(&p.desc).expect("a fast-linked pipeline"))
        .collect();
    let mut distinct: [HashSet<Key>; 4] = Default::default();
    for p in &perms {
        let parts = fast.parts(&p.desc);
        for part in Part::ALL {
            if let Some(k) = parts.get(part) {
                distinct[part.index()].insert(k);
            }
        }
    }
    let c = fast.counts();
    eprintln!("{c:#?}");
    let made: Vec<u64> = c.libraries.iter().map(|m| m.n()).collect();
    let want: Vec<u64> = distinct.iter().map(|d| d.len() as u64).collect();
    assert_eq!(made, want, "one library per distinct part");
    // Two vertex shaders, three pixel shaders, whatever the blend, depth,
    // cull and formats.
    assert_eq!(distinct[Part::PreRaster.index()].len(), 2);
    assert_eq!(distinct[Part::Fragment.index()].len(), 3);
    // One link per distinct set of parts: permutations that differ only
    // in dynamic state share it.
    let links: HashSet<Key> = perms
        .iter()
        .map(|p| fast.parts(&p.desc).pipeline("fast"))
        .collect();
    assert_eq!(c.pipelines, perms.len() as u64);
    assert_eq!(c.fast_links.n, links.len() as u64);
    assert_eq!(c.shared_links, (perms.len() - links.len()) as u64);
    eprintln!(
        "{} permutations: {} libraries, {} links",
        perms.len(),
        c.libraries_made(),
        links.len()
    );

    // Drawn with the fast-linked pipelines before any is replaced.
    let first: Vec<Vec<[f32; 4]>> = pipelines
        .iter()
        .map(|p| render(&gpu, &fast, p, p.first_handle(), &vb))
        .collect();
    // Nothing optimised behind before something asks to draw.
    fast.wait_optimised();
    assert_eq!(fast.counts().optimised.n(), 0);
    for p in &pipelines {
        fast.wanted(p);
    }
    fast.wait_optimised();
    let c = fast.counts();
    assert_eq!(c.optimised.n(), links.len() as u64);
    assert!(
        pipelines
            .iter()
            .all(|p| p.is_final() && p.handle() != p.first_handle())
    );
    let optimised: Vec<Vec<[f32; 4]>> = pipelines
        .iter()
        .map(|p| render(&gpu, &fast, p, p.handle(), &vb))
        .collect();

    let whole = engine(&gpu, LinkMode::Whole).unwrap();
    let whole_pipelines: Vec<Pipeline> = perms
        .iter()
        .map(|p| whole.graphics(&p.desc).expect("a whole pipeline"))
        .collect();
    let wholes: Vec<Vec<[f32; 4]>> = whole_pipelines
        .iter()
        .map(|p| render(&gpu, &whole, p, p.handle(), &vb))
        .collect();
    assert_eq!(whole.counts().pipelines, perms.len() as u64);
    assert_eq!(whole.counts().whole.n(), links.len() as u64);

    let centre = (SIZE.width / 2, SIZE.height / 2);
    for (i, p) in perms.iter().enumerate() {
        let got = at(&first[i], centre.0, centre.1);
        assert!(
            near(got, p.expected),
            "permutation {i}: {got:?}, expected {:?}",
            p.expected
        );
        for (what, other) in [("optimised", &optimised[i]), ("whole", &wholes[i])] {
            let same = first[i].iter().zip(other.iter()).all(|(a, b)| near(*a, *b));
            assert!(
                same,
                "permutation {i}: the {what} pipeline draws otherwise than the fast-linked one"
            );
        }
    }
    drop(pipelines);
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn libraries_mode_links_with_optimisation_and_draws_the_same() {
    let Some(gpu) = gpu() else { return };
    let Some(engine) = engine(&gpu, LinkMode::Libraries) else {
        return;
    };
    let vb = triangle(&gpu);
    let perms = permutations();
    let mut held = Vec::new();
    for (i, p) in perms.iter().enumerate().step_by(7) {
        let pipeline = engine.graphics(&p.desc).unwrap();
        held.push(pipeline.clone());
        assert!(pipeline.is_final());
        let got = at(
            &render(&gpu, &engine, &pipeline, pipeline.handle(), &vb),
            16,
            16,
        );
        assert!(
            near(got, p.expected),
            "permutation {i}: {got:?}, expected {:?}",
            p.expected
        );
    }
    let c = engine.counts();
    let links: HashSet<Key> = perms
        .iter()
        .step_by(7)
        .map(|p| engine.parts(&p.desc).pipeline("optimised"))
        .collect();
    assert_eq!(c.fast_links.n, 0);
    assert_eq!(c.pipelines, perms.len().div_ceil(7) as u64);
    assert_eq!(c.inline_links.n(), links.len() as u64);
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn threads_asking_for_one_missing_library_wait_for_one_compile() {
    let Some(gpu) = gpu() else { return };
    let Some(engine) = engine(&gpu, LinkMode::FastLink) else {
        return;
    };
    let desc = &permutations()[0].desc;
    let start = std::sync::Barrier::new(8);
    let made: Vec<Pipeline> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    engine.graphics(desc).unwrap()
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let c = engine.counts();
    // One of the eight made the libraries and the link; the others waited
    // for that link and share it.
    assert_eq!(c.libraries_made(), 4, "{c:#?}");
    assert_eq!(c.fast_links.n, 1);
    assert_eq!(c.shared_links, 7);
    assert!(made.iter().all(|p| p.shares_link_with(&made[0])));
    drop(made);
    engine.wait_optimised();
    gpu.assert_valid();
}

#[test]
fn a_pipeline_without_a_pixel_shader_links_with_an_empty_fragment_stage() {
    let Some(gpu) = gpu() else { return };
    let vb = triangle(&gpu);
    for mode in [LinkMode::FastLink, LinkMode::Whole] {
        let Some(engine) = engine(&gpu, mode) else {
            continue;
        };
        let mut desc = GraphicsDesc::new(vertex_geometry(vertex("1.0")), None);
        desc.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
        desc.targets.depth = vk::Format::D32_SFLOAT;
        desc.depth_stencil.depth_test = true;
        desc.depth_stencil.depth_write = true;
        let p = engine.graphics(&desc).unwrap();
        render(&gpu, &engine, &p, p.handle(), &vb);
    }
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

const MESH: &str = "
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
fn a_mesh_pipeline_has_no_vertex_input_library_and_draws() {
    let Some(gpu) = gpu() else { return };
    if !gpu.device.caps().mesh_shader {
        eprintln!("skipped: no VK_EXT_mesh_shader");
        return;
    }
    let ms = Arc::new(Shader::new(
        Stage::Mesh,
        wgsl(MESH),
        block(Stage::Mesh, &[]),
    ));
    let mesh_fns =
        larp_vk::ash::ext::mesh_shader::Device::new(gpu.device.instance().raw(), gpu.raw());
    for mode in [LinkMode::FastLink, LinkMode::Whole] {
        let Some(engine) = engine(&gpu, mode) else {
            continue;
        };
        let mut desc = GraphicsDesc::new(
            Geometry::Mesh { shader: ms.clone() },
            Some(pixel_constant([0.0, 0.0, 1.0, 1.0])),
        );
        desc.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
        let p = engine.graphics(&desc).unwrap();
        assert!(p.parts().is_none_or(|parts| parts.vertex_input.is_none()));
        if mode == LinkMode::FastLink {
            assert_eq!(engine.counts().libraries_made(), 3);
        }
        let (viewports, scissors) = viewport();
        let pixels = draw(
            &gpu,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            |cmd| {
                let values = DrawValues {
                    viewports: &viewports,
                    scissors: &scissors,
                    ..DrawValues::default()
                };
                // SAFETY: a recording command buffer in a rendering scope.
                unsafe {
                    engine.bind(cmd, &p, &values);
                    mesh_fns.cmd_draw_mesh_tasks(cmd, 1, 1, 1);
                }
            },
        );
        assert!(near(at(&pixels, 16, 16), [0.0, 0.0, 1.0, 1.0]), "{mode:?}");
    }
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn a_compute_pipeline_runs_with_the_subgroup_size_it_asks_for() {
    let Some(gpu) = gpu() else { return };
    let engine = engine(&gpu, LinkMode::Whole).unwrap();
    let src = "
@group(5) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(subgroup_size) size: u32, @builtin(local_invocation_index) i: u32) {
    if (i == 0u) { out[0] = size; }
}";
    let code = wgsl(src);
    let heap = TestHeap::new(&gpu, &engine);
    let out = Buf::new(&gpu, 16, vk::BufferUsageFlags::STORAGE_BUFFER);
    heap.put_storage_buffer(&engine, 0, &out);
    let props = {
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v13);
        // SAFETY: the device's own physical device.
        unsafe {
            gpu.device
                .instance()
                .raw()
                .get_physical_device_properties2(gpu.device.adapter.physical, &mut p2)
        };
        (v13.min_subgroup_size, v13.max_subgroup_size)
    };
    let sizes: Vec<u32> = [32, 64]
        .into_iter()
        .filter(|&s| s >= props.0 && s <= props.1)
        .collect();
    assert!(!sizes.is_empty(), "the device offers {props:?}");
    for size in sizes {
        let shader = Shader::new(Stage::Compute, code.clone(), block(Stage::Compute, &[]))
            .with_subgroup_size(Some(size));
        let p = engine
            .compute(&ComputeDesc {
                shader: Arc::new(shader),
            })
            .unwrap();
        submit(&gpu, |cmd| {
            // SAFETY: a recording command buffer; the heap and buffer live
            // across the submission.
            unsafe {
                gpu.raw()
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.handle());
                heap.bind(&engine, cmd, p.layout());
                gpu.raw().cmd_dispatch(cmd, 1, 1, 1);
            }
        });
        let got = u32::from_le_bytes(out.read()[..4].try_into().unwrap());
        assert_eq!(got, size);
    }
    // A size the device does not offer is refused, not made.
    let shader =
        Shader::new(Stage::Compute, code, block(Stage::Compute, &[])).with_subgroup_size(Some(48));
    assert!(
        engine
            .compute(&ComputeDesc {
                shader: Arc::new(shader)
            })
            .is_err()
    );
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

/// A 2x2 texture: red, green / blue, white.
const TEXELS: [[u8; 4]; 4] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 255, 255],
];

fn sampled_pixel() -> Arc<Shader> {
    let src = "
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(9) @binding(0) var smp: sampler;
@fragment fn main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, p.xy / 32.0);
}";
    let sampler = StaticSampler {
        mag_filter: vk::Filter::NEAREST,
        min_filter: vk::Filter::NEAREST,
        mipmap_mode: vk::SamplerMipmapMode::NEAREST,
        ..StaticSampler::default()
    };
    Arc::new(
        Shader::new(Stage::Pixel, wgsl(src), block(Stage::Pixel, &[Arg::Table]))
            .with_static_samplers(vec![sampler]),
    )
}

#[test]
fn a_pipeline_samples_through_its_static_sampler_in_either_descriptor_mode() {
    let Some(gpu) = gpu() else { return };
    let vb = triangle(&gpu);
    let mut modes = vec![
        (LinkMode::FastLink, DescriptorMode::Classic),
        (LinkMode::Whole, DescriptorMode::Classic),
    ];
    if DescriptorMode::of(gpu.device.caps()) == DescriptorMode::Buffer {
        modes.push((LinkMode::FastLink, DescriptorMode::Buffer));
        modes.push((LinkMode::Whole, DescriptorMode::Buffer));
    }
    let texture = Img::new(
        &gpu,
        vk::Format::R8G8B8A8_UNORM,
        vk::Extent2D {
            width: 2,
            height: 2,
        },
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
        vk::SampleCountFlags::TYPE_1,
    );
    let upload = Buf::new(&gpu, 16, vk::BufferUsageFlags::TRANSFER_SRC);
    upload.write(0, TEXELS.as_flattened());
    submit(&gpu, |cmd| {
        barrier(
            &gpu,
            cmd,
            texture.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            });
        // SAFETY: a recording command buffer of the test.
        unsafe {
            gpu.raw().cmd_copy_buffer_to_image(
                cmd,
                upload.buffer,
                texture.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
        barrier(
            &gpu,
            cmd,
            texture.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    });
    for (link, descriptors) in modes {
        if link != LinkMode::Whole && !gpu.device.caps().graphics_pipeline_library {
            continue;
        }
        let engine = Engine::new(
            gpu.device.clone(),
            EngineOptions {
                link_mode: Some(link),
                descriptors: Some(descriptors),
                heap_capacity: HEAP,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let heap = TestHeap::new(&gpu, &engine);
        heap.put_sampled_image(&engine, 0, texture.view);
        let mut desc = GraphicsDesc::new(vertex_geometry(vertex("1.0")), Some(sampled_pixel()));
        desc.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
        let p = engine.graphics(&desc).unwrap();
        assert_eq!(p.layout().static_sets.len(), 1);
        let (viewports, scissors) = viewport();
        let pixels = draw(
            &gpu,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            |cmd| {
                let buffers = [VertexBuffer {
                    buffer: vb.buffer,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                    stride: 8,
                }];
                let values = DrawValues {
                    viewports: &viewports,
                    scissors: &scissors,
                    vertex_buffers: &buffers,
                    ..DrawValues::default()
                };
                // SAFETY: a recording command buffer in a rendering scope.
                unsafe {
                    engine.bind(cmd, &p, &values);
                    heap.bind(&engine, cmd, p.layout());
                    gpu.raw().cmd_draw(cmd, 3, 1, 0, 0);
                }
            },
        );
        for (x, y, texel) in [(4, 4, 0), (28, 4, 1), (4, 28, 2), (28, 28, 3)] {
            let want = TEXELS[texel].map(|b| b as f32 / 255.0);
            let got = at(&pixels, x, y);
            assert!(
                near(got, want),
                "{link:?} {descriptors:?} at ({x}, {y}): {got:?}, expected {want:?}"
            );
        }
    }
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn a_pixel_stage_with_an_indirect_block_reads_the_address_at_its_offset() {
    let Some(gpu) = gpu() else { return };
    let Some(engine) = engine(&gpu, LinkMode::FastLink) else {
        return;
    };
    let vb = triangle(&gpu);
    // More root constants than the pixel stage's 128 bytes: the block lies
    // in memory and the push constants hold its 64-bit address.
    let b = block(Stage::Pixel, &[Arg::Constants(40)]);
    assert!(b.indirect && b.push_offset == 128 && b.push_bytes == 8);
    // The shader reads the address and shows its low bytes.
    let src = "
struct Push { address: vec2<u32> }
var<immediate> pc: Push;
@fragment fn main() -> @location(0) vec4<f32> {
    let lo = pc.address.x;
    return vec4<f32>(f32(lo & 0xffu) / 255.0, f32((lo >> 8u) & 0xffu) / 255.0, f32(pc.address.y & 0xffu) / 255.0, 1.0);
}";
    let ps = Arc::new(Shader::new(Stage::Pixel, wgsl_push_at(src, 128), b));
    let mut desc = GraphicsDesc::new(vertex_geometry(vertex("1.0")), Some(ps));
    desc.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
    let p = engine.graphics(&desc).unwrap();
    let address: u64 = 0x0000_0040_0000_80ff;
    let (viewports, scissors) = viewport();
    let pixels = draw(
        &gpu,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::UNDEFINED,
        |cmd| {
            let buffers = [VertexBuffer {
                buffer: vb.buffer,
                offset: 0,
                size: vk::WHOLE_SIZE,
                stride: 8,
            }];
            let values = DrawValues {
                viewports: &viewports,
                scissors: &scissors,
                vertex_buffers: &buffers,
                ..DrawValues::default()
            };
            let range = p.layout().push_ranges[1];
            // SAFETY: a recording command buffer in a rendering scope.
            unsafe {
                engine.bind(cmd, &p, &values);
                gpu.raw().cmd_push_constants(
                    cmd,
                    p.layout().raw,
                    range.stage_flags,
                    128,
                    &address.to_le_bytes(),
                );
                gpu.raw().cmd_draw(cmd, 3, 1, 0, 0);
            }
        },
    );
    assert!(
        near(at(&pixels, 16, 16), [1.0, 128.0 / 255.0, 64.0 / 255.0, 1.0]),
        "{:?}",
        at(&pixels, 16, 16)
    );
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn the_heaps_report_their_strides_and_where_acceleration_structures_lie() {
    let Some(gpu) = gpu() else { return };
    let engine = engine(&gpu, LinkMode::Whole).unwrap();
    let h = engine.heaps();
    eprintln!(
        "mode {:?}, view stride {}, sampler stride {}, kind sizes {:?}, acceleration {:?}, alignment {}, set sizes {:?}",
        h.mode,
        h.view_stride,
        h.sampler_stride,
        h.kind_sizes,
        h.acceleration,
        h.offset_alignment,
        h.buffer_sizes()
    );
    if h.mode == DescriptorMode::Buffer {
        // One stride serves every kind in the mutable list.
        let in_list = if h.acceleration == AccelerationHeap::Mutable {
            7
        } else {
            6
        };
        assert!(h.kind_sizes[..in_list].iter().all(|&s| s <= h.view_stride));
        assert_eq!(h.buffer_sizes().0, h.view_stride * HEAP.views as u64);
        // Every view set is one layout.
        assert!(h.set_layouts[..6].iter().all(|&l| l == h.set_layouts[0]));
    }
    // Whether the driver takes acceleration structures in a mutable list,
    // with and without descriptor buffers, and alone.
    let caps = gpu.device.caps();
    if caps.mutable_descriptor_type && caps.acceleration_structure {
        let all = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        ];
        let lists: [(&str, &[vk::DescriptorType]); 3] = [
            ("every kind", &all),
            ("buffers and structures", &all[4..]),
            ("structures alone", &all[6..]),
        ];
        for (what, types) in lists {
            for flags in [
                vk::DescriptorSetLayoutCreateFlags::empty(),
                vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT,
            ] {
                let type_lists =
                    [vk::MutableDescriptorTypeListEXT::default().descriptor_types(types)];
                let mut mutable = vk::MutableDescriptorTypeCreateInfoEXT::default()
                    .mutable_descriptor_type_lists(&type_lists);
                let bindings = [vk::DescriptorSetLayoutBinding::default()
                    .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                    .descriptor_count(16)
                    .stage_flags(vk::ShaderStageFlags::ALL)];
                let info = vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(flags)
                    .bindings(&bindings)
                    .push_next(&mut mutable);
                let mut support = vk::DescriptorSetLayoutSupport::default();
                // SAFETY: a query on the test's device.
                unsafe {
                    gpu.raw()
                        .get_descriptor_set_layout_support(&info, &mut support)
                };
                eprintln!(
                    "mutable list of {what}, descriptor buffer {}: supported {}",
                    !flags.is_empty(),
                    support.supported == vk::TRUE
                );
            }
        }
    }
    gpu.assert_valid();
}

#[test]
fn libraries_go_with_the_last_pipeline_linked_from_them_and_come_back_from_the_store() {
    let Some(gpu) = gpu() else { return };
    let Some(engine) = engine(&gpu, LinkMode::FastLink) else {
        return;
    };
    let perms = permutations();
    let made: Vec<Pipeline> = perms[..4]
        .iter()
        .map(|p| engine.graphics(&p.desc).unwrap())
        .collect();
    assert!(engine.library_count() > 0);
    let first = engine.counts();
    drop(made);
    assert_eq!(engine.library_count(), 0, "every library let go");
    // Asked for again: made anew, from the store's copy of what the
    // driver compiled (nothing compiled twice).
    let again: Vec<Pipeline> = perms[..4]
        .iter()
        .map(|p| engine.graphics(&p.desc).unwrap())
        .collect();
    let c = engine.counts();
    assert_eq!(c.libraries_made(), 2 * first.libraries_made());
    assert_eq!(c.compiled(), first.compiled(), "{c:#?}");
    assert!(engine.library_count() > 0);
    drop(again);
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}
