//! Compiled libraries kept on disk and found again, on this machine's
//! card. Passes without a card (said on stderr).

mod pipeline_common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use larp_bind::{Stage, block};
use larp_vk::ash::vk;
use larp_vk::pipeline::*;
use larp_vk::{Device, LinkMode};
use pipeline_common::*;

/// A number of this run's own, put into the shaders so that the driver's
/// own shader cache has none of them and compiles each: a driver may keep
/// nothing in an application's pipeline cache for what it finds in its
/// own (the AMD driver does so).
fn run_nonce() -> f32 {
    static NONCE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *NONCE.get_or_init(|| {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        ((t ^ u128::from(std::process::id())) % 1_000_000) as f32 * 1e-12
    })
}

fn vertex(scale: f32, salt: u32) -> Arc<Shader> {
    let src = format!(
        "@vertex fn main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {{
            return vec4<f32>(pos * {scale:?}, 0.5 + {:?}, 1.0);
        }}",
        run_nonce() + salt as f32 * 1e-7
    );
    Arc::new(Shader::new(
        Stage::Vertex,
        wgsl(&src),
        block(Stage::Vertex, &[]),
    ))
}

fn pixel(color: [f32; 4], salt: u32) -> Arc<Shader> {
    let src = format!(
        "@fragment fn main() -> @location(0) vec4<f32> {{ return vec4<f32>({:?}, {:?}, {:?}, {:?}); }}",
        color[0],
        color[1],
        color[2] + run_nonce() + salt as f32 * 1e-7,
        color[3]
    );
    Arc::new(Shader::new(
        Stage::Pixel,
        wgsl(&src),
        block(Stage::Pixel, &[]),
    ))
}

/// Two vertex shaders, two pixel shaders, two target formats, two cull
/// modes: 16 pipelines over 7 libraries.
fn descs(salt: u32) -> Vec<GraphicsDesc> {
    let mut out = Vec::new();
    for vs in [vertex(1.0, salt), vertex(0.75, salt)] {
        for ps in [
            pixel([1.0, 0.0, 0.0, 1.0], salt),
            pixel([0.0, 1.0, 0.0, 1.0], salt),
        ] {
            for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT] {
                for cull in [vk::CullModeFlags::NONE, vk::CullModeFlags::BACK] {
                    let mut d = GraphicsDesc::new(
                        Geometry::Vertex {
                            shader: vs.clone(),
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
                        },
                        Some(ps.clone()),
                    );
                    d.targets.colors = vec![format];
                    d.raster.cull = cull;
                    out.push(d);
                }
            }
        }
    }
    out
}

fn engine(device: &Arc<Device>, mode: LinkMode, dir: &Path, capture: bool) -> Engine {
    Engine::new(
        device.clone(),
        EngineOptions {
            link_mode: Some(mode),
            pipelines_dir: Some(dir.to_path_buf()),
            capture,
            heap_capacity: HEAP,
            ..EngineOptions::default()
        },
    )
    .expect("an engine")
}

/// Makes every pipeline of `descs()` and waits for what is made behind and
/// kept.
fn make_all(engine: &Engine, salt: u32) -> Vec<Pipeline> {
    let made: Vec<Pipeline> = descs(salt)
        .iter()
        .map(|d| engine.graphics(d).unwrap())
        .collect();
    for p in &made {
        engine.wanted(p);
    }
    engine.wait_optimised();
    engine.flush();
    made
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(files(&p));
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Draws the centre of the picture with `p`.
fn centre(gpu: &Gpu, engine: &Engine, p: &Pipeline) -> [f32; 4] {
    let vb = Buf::new(gpu, 64, vk::BufferUsageFlags::VERTEX_BUFFER);
    let tri: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    vb.write(
        0,
        &tri.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(),
    );
    let desc = p.graphics_desc().unwrap();
    let (viewports, scissors) = viewport();
    let pixels = draw(gpu, desc.targets.colors[0], vk::Format::UNDEFINED, |cmd| {
        let buffers = [VertexBuffer {
            buffer: vb.buffer,
            offset: 0,
            size: 64,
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
            engine.bind(cmd, p, &values);
            gpu.raw().cmd_draw(cmd, 3, 1, 0, 0);
        }
    });
    at(&pixels, 16, 16)
}

#[test]
fn a_second_engine_on_the_same_scope_compiles_nothing() {
    let Some(gpu) = gpu() else { return };
    if gpu.device.adapter.identity.scope(false).is_none() {
        eprintln!("skipped: the adapter's identity is incomplete, nothing is kept on disk");
        return;
    }
    let scratch = Scratch::new("store-round-trip");
    let modes: &[LinkMode] = if gpu.device.caps().graphics_pipeline_library {
        &[LinkMode::FastLink, LinkMode::Libraries, LinkMode::Whole]
    } else {
        &[LinkMode::Whole]
    };
    for (salt, &mode) in modes.iter().enumerate() {
        // Shaders of this mode's own, so that one mode finds nothing of
        // another's.
        let salt = salt as u32;
        let first = engine(&gpu.device, mode, &scratch.0, false);
        let made = make_all(&first, salt);
        let c = first.counts();
        eprintln!("{mode:?}, first run: {c:#?}");
        // Everything the driver compiled into a cache is kept; with
        // libraries there is something (what a driver keeps of whole and
        // linked pipelines is its own affair: the AMD driver keeps
        // nothing of them in an application's cache).
        assert_eq!(c.store.written, c.compiled(), "{mode:?}");
        if mode != LinkMode::Whole {
            assert!(c.store.written > 0, "{mode:?}");
        }
        assert_eq!(c.refused, 0);
        assert_eq!(c.loaded(), 0);
        let kept = c.store.written;
        drop(made);
        drop(first);

        let second = engine(&gpu.device, mode, &scratch.0, false);
        let made = make_all(&second, salt);
        let c = second.counts();
        eprintln!("{mode:?}, second run: {c:#?}");
        // Everything the first run kept is loaded; what the driver keeps
        // nothing of in a pipeline cache is made again, compiling nothing.
        assert_eq!(c.compiled(), 0, "{mode:?}: the second engine compiled");
        assert_eq!(c.refused, 0, "{mode:?}");
        assert_eq!(c.store.written, 0, "{mode:?}: nothing is written again");
        assert_eq!(c.loaded(), kept, "{mode:?}: everything kept is loaded");
        assert_eq!(c.store.found, kept, "{mode:?}");
        if mode != LinkMode::Whole {
            assert_eq!(c.libraries_made(), 7);
        }
        // What was loaded draws.
        let red = made
            .iter()
            .find(|p| p.graphics_desc().unwrap().raster.cull == vk::CullModeFlags::NONE)
            .unwrap();
        let got = centre(&gpu, &second, red);
        assert!(near(got, [1.0, 0.0, 0.0, 1.0]), "{mode:?}: {got:?}");
    }
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

/// A compute shader of this run's own (`salt` apart): a loop the driver
/// compiles for a while.
fn compute_shader(salt: u32) -> Arc<Shader> {
    let src = format!(
        "@group(5) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    var x = id.x + {}u;
    for (var i = 0u; i < 16u; i++) {{ x = x * 1664525u + 1013904223u; }}
    out[id.x] = x + u32({:?} * 1e12);
}}",
        salt,
        run_nonce()
    );
    Arc::new(Shader::new(
        Stage::Compute,
        wgsl(&src),
        block(Stage::Compute, &[]),
    ))
}

#[test]
fn compute_pipelines_are_shared_made_at_once_on_many_threads_and_loaded_by_the_next_engine() {
    let Some(gpu) = gpu() else { return };
    if gpu.device.adapter.identity.scope(false).is_none() {
        eprintln!("skipped: the adapter's identity is incomplete, nothing is kept on disk");
        return;
    }
    const N: u32 = 16;
    let scratch = Scratch::new("store-compute");
    let first = engine(&gpu.device, LinkMode::Whole, &scratch.0, false);
    // Made on eight threads at once, each description twice.
    let made: Vec<Pipeline> = std::thread::scope(|t| {
        let first = &first;
        let workers: Vec<_> = (0..8u32)
            .map(|w| {
                t.spawn(move || {
                    (0..N)
                        .filter(|i| i % 4 == w % 4)
                        .map(|i| {
                            first
                                .compute(&ComputeDesc {
                                    shader: compute_shader(i),
                                })
                                .unwrap()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    first.flush();
    let c = first.counts();
    eprintln!(
        "first engine: {:?}, shared {}",
        c.compute, c.shared_computes
    );
    assert_eq!(made.len() as u32, 2 * N);
    assert_eq!(
        c.compute.n(),
        u64::from(N),
        "one VkPipeline per description"
    );
    assert_eq!(c.shared_computes, u64::from(N));
    let handles: std::collections::HashSet<_> = made.iter().map(Pipeline::handle).collect();
    assert_eq!(handles.len() as u32, N);
    assert_eq!(c.compute.loaded.n, 0);
    let compiled = c.compute.compiled.n;
    drop(made);
    drop(first);

    // The next engine on the scope takes what was compiled from the store.
    let second = engine(&gpu.device, LinkMode::Whole, &scratch.0, false);
    let again: Vec<Pipeline> = (0..N)
        .map(|i| {
            second
                .compute(&ComputeDesc {
                    shader: compute_shader(i),
                })
                .unwrap()
        })
        .collect();
    let c = second.counts();
    eprintln!(
        "second engine: {:?}, by identifier {}",
        c.compute, c.by_identifier
    );
    assert_eq!(c.compute.compiled.n, 0, "the second engine compiled");
    assert_eq!(c.compute.loaded.n, compiled, "everything kept is loaded");
    if gpu.device.caps().shader_module_identifier {
        // Without handing the driver a module: by the shaders' identifiers.
        assert_eq!(c.by_identifier, compiled, "loaded by identifier");
    }
    drop(again);
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn a_damaged_entry_is_compiled_again_and_replaced_once() {
    let Some(gpu) = gpu() else { return };
    if gpu.device.adapter.identity.scope(false).is_none()
        || !gpu.device.caps().graphics_pipeline_library
    {
        eprintln!("skipped: no scope or no pipeline libraries");
        return;
    }
    let scratch = Scratch::new("store-damage");
    let first = engine(&gpu.device, LinkMode::Libraries, &scratch.0, false);
    drop(make_all(&first, 10));
    let dir = first.store_dir().unwrap().to_path_buf();
    drop(first);
    let entries = files(&dir);
    assert!(!entries.is_empty());
    // One entry cut short, one with a flipped byte, one of another driver.
    let short = &entries[0];
    let bytes = std::fs::read(short).unwrap();
    std::fs::write(short, &bytes[..bytes.len() / 2]).unwrap();
    let flipped = &entries[1];
    let mut bytes = std::fs::read(flipped).unwrap();
    *bytes.last_mut().unwrap() ^= 0x55;
    std::fs::write(flipped, &bytes).unwrap();
    let foreign = &entries[2];
    let mut bytes = std::fs::read(foreign).unwrap();
    // The driver header's vendor id, behind our 32-byte header; our hash
    // made anew so the entry is whole but of another vendor.
    let data = &mut bytes[larp_vk::pipeline::store::HEADER..];
    data[8] ^= 0xff;
    let data = data.to_vec();
    let whole = [larp_vk::pipeline::store::header(&data).as_slice(), &data].concat();
    std::fs::write(foreign, &whole).unwrap();

    let second = engine(&gpu.device, LinkMode::Libraries, &scratch.0, false);
    drop(make_all(&second, 10));
    let c = second.counts();
    eprintln!("{c:#?}");
    assert_eq!(c.store.damaged, 2);
    assert_eq!(c.store.foreign, 1);
    assert_eq!(c.compiled(), 3, "the three entries are compiled again");
    assert_eq!(c.store.written, 3, "and replaced");
    drop(second);

    let third = engine(&gpu.device, LinkMode::Libraries, &scratch.0, false);
    drop(make_all(&third, 10));
    let c = third.counts();
    assert_eq!(
        (c.store.damaged, c.store.foreign, c.store.written),
        (0, 0, 0)
    );
    assert_eq!(c.compiled(), 0);
    let left: Vec<_> = files(&scratch.0)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

#[test]
fn another_scope_neither_reads_nor_touches_this_one_and_no_scope_keeps_nothing_on_disk() {
    let Some(gpu) = gpu() else { return };
    if gpu.device.adapter.identity.scope(false).is_none() {
        eprintln!("skipped: the adapter's identity is incomplete");
        return;
    }
    let scratch = Scratch::new("store-scope");
    // A folder of another layout beside the scopes: never read or touched.
    let legacy = scratch.0.join("blobs").join("ab").join("cdef");
    std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    std::fs::write(&legacy, b"an entry of another layout").unwrap();

    let plain = engine(&gpu.device, LinkMode::Whole, &scratch.0, false);
    drop(make_all(&plain, 20));
    let plain_dir = plain.store_dir().unwrap().to_path_buf();
    drop(plain);
    let plain_files: Vec<(PathBuf, Vec<u8>)> = files(&plain_dir)
        .into_iter()
        .map(|p| {
            let b = std::fs::read(&p).unwrap();
            (p, b)
        })
        .collect();

    // A capture run has a scope of its own: it finds nothing of the plain
    // run's and leaves it as it was.
    let capture = engine(&gpu.device, LinkMode::Whole, &scratch.0, true);
    drop(make_all(&capture, 20));
    let c = capture.counts();
    assert_eq!(c.loaded(), 0);
    assert_eq!(c.store.found, 0, "nothing of the plain scope is read");
    assert_ne!(capture.store_dir().unwrap(), plain_dir);
    drop(capture);
    for (p, b) in &plain_files {
        assert_eq!(&std::fs::read(p).unwrap(), b);
    }

    // An adapter whose identity is incomplete: nothing on disk is read or
    // written, and what one engine compiles a second one compiles again.
    let instance = Arc::new(larp_vk::Instance::new(false).unwrap());
    let mut adapter = instance.default_adapter().unwrap();
    adapter.identity.transient = true;
    let device = Device::new(instance, adapter).unwrap();
    let before = files(&scratch.0);
    for _ in 0..2 {
        let e = engine(&device, LinkMode::Whole, &scratch.0, false);
        assert!(e.store_dir().is_none());
        drop(make_all(&e, 30));
        let c = e.counts();
        assert_eq!(c.loaded(), 0);
        assert_eq!(c.store.written, 0);
    }
    assert_eq!(files(&scratch.0), before);
    assert_eq!(
        std::fs::read(&legacy).unwrap(),
        b"an entry of another layout"
    );
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}

/// What [`Engine::kept_names`] names is what [`Engine::stored`] asks the
/// store for: once a pipeline is made and kept, an engine on the same
/// scope finds every name kept ([`Engine::kept`], what a warm start asks
/// without describing the pipeline again), and one on another folder, a
/// name of a part not kept, or anything not names, is not.
#[test]
fn the_names_of_a_pipelines_kept_parts_are_found_by_the_next_engine_and_only_then() {
    let Some(gpu) = gpu() else { return };
    if gpu.device.adapter.identity.scope(false).is_none() {
        eprintln!("skipped: the adapter's identity is incomplete, nothing is kept on disk");
        return;
    }
    let (scratch, other) = (Scratch::new("kept-names"), Scratch::new("kept-names-other"));
    let modes: &[(LinkMode, usize)] = if gpu.device.caps().graphics_pipeline_library {
        &[
            (LinkMode::FastLink, 2),
            (LinkMode::Libraries, 3),
            (LinkMode::Whole, 1),
        ]
    } else {
        &[(LinkMode::Whole, 1)]
    };
    for (salt, &(mode, n)) in modes.iter().enumerate() {
        let salt = 100 + salt as u32;
        let first = engine(&gpu.device, mode, &scratch.0, false);
        let descs = descs(salt);
        let before: Vec<String> = descs.iter().map(|d| first.kept_names(d)).collect();
        for names in &before {
            assert_eq!(names.split('+').count(), n, "{mode:?}: {names}");
            assert!(!first.kept(names), "{mode:?}: nothing made yet");
        }
        let made = make_all(&first, salt);
        drop(made);
        drop(first);
        let second = engine(&gpu.device, mode, &scratch.0, false);
        let elsewhere = engine(&gpu.device, mode, &other.0, false);
        for (d, names) in descs.iter().zip(&before) {
            assert_eq!(&second.kept_names(d), names, "{mode:?}: the same names");
            if mode == LinkMode::Whole {
                // AMD's driver keeps nothing of a whole pipeline in an
                // application's cache: there may be nothing to find.
                assert_eq!(second.kept(names), second.stored(d), "{mode:?}");
                continue;
            }
            assert!(second.kept(names), "{mode:?}: {names}");
            assert!(second.stored(d), "{mode:?}");
            assert!(!elsewhere.kept(names), "{mode:?}: another folder");
            let mut one_off: Vec<&str> = names.split('+').collect();
            let unknown = "0123456789abcdef0123456789abcdef".to_owned();
            one_off[0] = &unknown;
            assert!(
                !second.kept(&one_off.join("+")),
                "{mode:?}: a part not kept"
            );
        }
        for bad in ["", "+", "abc", "0123456789ABCDEF0123456789ABCDEF"] {
            assert!(!second.kept(bad), "{bad:?}");
        }
    }
    gpu.device.wait_idle().unwrap();
    gpu.assert_valid();
}
