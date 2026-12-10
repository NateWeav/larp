//! How long a few hundred permutations over a handful of shaders take to
//! make, whole and from libraries. Ignored by default; run with
//! `cargo test -p larp-vk --test pipeline_timing -- --ignored --nocapture`.

mod pipeline_common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use larp_bind::{Stage, block};
use larp_vk::LinkMode;
use larp_vk::ash::vk;
use larp_vk::pipeline::*;
use pipeline_common::*;

const VERTEX_SHADERS: usize = 4;
const PIXEL_SHADERS: usize = 6;
/// The threads making pipelines, as `larp-gpu`'s pool does.
const THREADS: usize = 8;

/// A number of this run's own in every shader, so that the driver's own
/// shader cache (which keeps what earlier runs compiled) has none of them.
fn nonce() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    t ^ u64::from(std::process::id())
}

fn vertex(n: usize, salt: u64) -> Arc<Shader> {
    let src = format!(
        "@vertex fn main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {{
            var p = vec4<f32>(pos, 0.5, 1.0);
            for (var i = 0; i < {}; i++) {{
                p = vec4<f32>(p.xy * cos(p.zw * {}.0 + f32(i)), p.zw);
            }}
            return vec4<f32>(p.xy, 0.5 + f32({}u) * 1e-20, 1.0);
        }}",
        4 + n,
        n + 1,
        salt % 1_000_000
    );
    Arc::new(Shader::new(
        Stage::Vertex,
        wgsl(&src),
        block(Stage::Vertex, &[]),
    ))
}

fn pixel(n: usize, salt: u64) -> Arc<Shader> {
    let src = format!(
        "@fragment fn main(@builtin(position) q: vec4<f32>) -> @location(0) vec4<f32> {{
            var c = vec4<f32>(0.{n}, 0.5, f32({}u) * 1e-20, 1.0);
            for (var i = 0; i < {}; i++) {{
                c = sin(c * 1.37 + vec4<f32>(f32(i))) * cos(c.yzwx + q.xyxy * 0.01);
                c = c + textureless(c, i);
            }}
            return c;
        }}
        fn textureless(c: vec4<f32>, i: i32) -> vec4<f32> {{
            return fract(c * f32(i + {n}) * 0.618);
        }}",
        salt % 1_000_000,
        8 + 2 * n
    );
    Arc::new(Shader::new(
        Stage::Pixel,
        wgsl(&src),
        block(Stage::Pixel, &[]),
    ))
}

fn permutations(salt: u64) -> Vec<GraphicsDesc> {
    let vertices: Vec<_> = (0..VERTEX_SHADERS).map(|n| vertex(n, salt)).collect();
    let pixels: Vec<_> = (0..PIXEL_SHADERS).map(|n| pixel(n, salt)).collect();
    let mut out = Vec::new();
    for vs in &vertices {
        for ps in &pixels {
            for blend in [false, true] {
                for depth in [false, true] {
                    for cull in [vk::CullModeFlags::NONE, vk::CullModeFlags::BACK] {
                        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT]
                        {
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
                            d.targets.depth = vk::Format::D32_SFLOAT;
                            d.raster.cull = cull;
                            d.depth_stencil.depth_test = depth;
                            d.depth_stencil.depth_write = depth;
                            if blend {
                                d.blend.attachments = vec![AttachmentBlend {
                                    enable: true,
                                    src_color: vk::BlendFactor::SRC_ALPHA,
                                    dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                                    ..AttachmentBlend::default()
                                }];
                            }
                            out.push(d);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Makes every description on `THREADS` threads; the wall time.
fn make(engine: &Engine, descs: &[GraphicsDesc]) -> (Vec<Pipeline>, Duration) {
    let next = AtomicUsize::new(0);
    let began = Instant::now();
    let mut made: Vec<(usize, Pipeline)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(d) = descs.get(i) else { break mine };
                        mine.push((i, engine.graphics(d).expect("a pipeline")));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let took = began.elapsed();
    made.sort_by_key(|(i, _)| *i);
    (made.into_iter().map(|(_, p)| p).collect(), took)
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn permutations_made_whole_and_fast_linked_from_libraries() {
    let Some(gpu) = gpu_plain() else { return };
    let caps = gpu.device.caps();
    eprintln!(
        "{} ({}), validation layer {}",
        gpu.device.adapter.name,
        gpu.device.adapter.driver_info,
        if gpu.validation { "on" } else { "off" }
    );
    let base = nonce();
    // Whole pipelines, each compiled (the D3D12 host's way), then shared
    // by permutations that differ only in dynamic state, then libraries.
    let mut modes = vec![(LinkMode::Whole, false), (LinkMode::Whole, true)];
    if caps.graphics_pipeline_library {
        modes.push((LinkMode::FastLink, true));
        modes.push((LinkMode::Libraries, true));
    }
    for (i, (mode, share)) in modes.into_iter().enumerate() {
        // Shaders of this mode's own: no mode is helped by the driver's
        // cache of another's.
        let descs = permutations(base.wrapping_add(i as u64 * 7919));
        let engine = Engine::new(
            gpu.device.clone(),
            EngineOptions {
                link_mode: Some(mode),
                heap_capacity: HEAP,
                no_link_sharing: !share,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let (made, took) = make(&engine, &descs);
        let returned = took.as_secs_f64() * 1e3;
        let began = Instant::now();
        for p in &made {
            engine.wanted(p);
        }
        engine.wait_optimised();
        let behind = began.elapsed().as_secs_f64() * 1e3;
        let c = engine.counts();
        eprintln!(
            "{mode:?}{}: {} pipelines over {} shaders on {THREADS} threads: all returned in {returned:.0} ms{}",
            if share { "" } else { ", every one compiled" },
            made.len(),
            VERTEX_SHADERS + PIXEL_SHADERS,
            if mode == LinkMode::FastLink {
                format!(", all optimised {behind:.0} ms later")
            } else {
                String::new()
            }
        );
        eprintln!(
            "  libraries made {} by part {:?} ({:.0} ms summed over threads), links {} fast ({:.1} ms) / {} optimised behind ({:.0} ms) / {} optimised inline ({:.0} ms), shared links {}, whole {} ({:.0} ms)",
            c.libraries_made(),
            c.libraries.map(|m| m.n()),
            c.libraries.iter().map(Made::ms).sum::<f64>(),
            c.fast_links.n,
            c.fast_links.ms,
            c.optimised.n(),
            c.optimised.ms(),
            c.inline_links.n(),
            c.inline_links.ms(),
            c.shared_links,
            c.whole.n(),
            c.whole.ms(),
        );
        drop(made);
    }
    gpu.assert_valid();
}

fn compute_shader(n: usize, salt: u64) -> Arc<Shader> {
    let src = format!(
        "@group(5) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    var x = id.x + {n}u;
    for (var i = 0u; i < 64u; i++) {{ x = x * 1664525u + 1013904223u + (x >> {}u); }}
    out[id.x] = x + {}u;
}}",
        n % 7 + 1,
        salt % 1_000_000
    );
    Arc::new(Shader::new(
        Stage::Compute,
        wgsl(&src),
        block(Stage::Compute, &[]),
    ))
}

/// The time to make `shaders`' compute pipelines on `threads` threads.
fn make_computes(engine: &Engine, shaders: &[Arc<Shader>], threads: usize) -> Duration {
    let began = Instant::now();
    let next = AtomicUsize::new(0);
    std::thread::scope(|t| {
        for _ in 0..threads {
            t.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(shader) = shaders.get(i) else { break };
                    engine
                        .compute(&ComputeDesc {
                            shader: shader.clone(),
                        })
                        .unwrap();
                }
            });
        }
    });
    began.elapsed()
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn compute_pipelines_made_cold_and_from_the_store() {
    let Some(gpu) = gpu() else { return };
    const N: usize = 96;
    let salt = nonce();
    let scratch = Scratch::new("timing-compute");
    let options = || EngineOptions {
        link_mode: Some(LinkMode::Whole),
        pipelines_dir: Some(scratch.0.clone()),
        ..EngineOptions::default()
    };
    for threads in [1, THREADS] {
        // Shaders of their own for each thread count: the driver's own
        // cache has none of them.
        let shaders: Vec<_> = (0..N)
            .map(|i| compute_shader(i, salt + threads as u64))
            .collect();
        let cold = Engine::new(gpu.device.clone(), options()).unwrap();
        let t_cold = make_computes(&cold, &shaders, threads);
        cold.flush();
        let c = cold.counts();
        drop(cold);
        let warm = Engine::new(gpu.device.clone(), options()).unwrap();
        let t_warm = make_computes(&warm, &shaders, threads);
        let w = warm.counts();
        let per = |d: Duration| d.as_secs_f64() * 1e3 / N as f64;
        eprintln!(
            "{N} compute pipelines on {threads} thread(s): cold {:.2} ms each \
             ({:.2} ms of compiling each, summed over threads; {} compiled), \
             from the store {:.2} ms each ({} loaded, {} compiled)",
            per(t_cold),
            c.compute.ms() / N as f64,
            c.compute.compiled.n,
            per(t_warm),
            w.compute.loaded.n,
            w.compute.compiled.n
        );
    }
}

/// Makes `descs` fast-linked, asks for every optimised link and waits for
/// them: the engine's counts after.
fn optimise_all(engine: &Engine, descs: &[GraphicsDesc]) -> Counts {
    let (made, _) = make(engine, descs);
    for p in &made {
        engine.wanted(p);
    }
    engine.wait_optimised();
    engine.flush();
    engine.counts()
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn optimised_links_made_cold_from_the_store_and_from_the_driver_alone() {
    let Some(gpu) = gpu() else { return };
    if !gpu.device.caps().graphics_pipeline_library {
        return eprintln!("skipped: no graphics pipeline libraries");
    }
    let descs = permutations(nonce());
    let kept = Scratch::new("timing-optimised");
    let empty = Scratch::new("timing-optimised-empty");
    let engine = |dir: &Scratch| {
        Engine::new(
            gpu.device.clone(),
            EngineOptions {
                link_mode: Some(LinkMode::FastLink),
                pipelines_dir: Some(dir.0.clone()),
                heap_capacity: HEAP,
                ..EngineOptions::default()
            },
        )
        .unwrap()
    };
    let say = |what: &str, c: &Counts| {
        let o = &c.optimised;
        eprintln!(
            "{what}: {} optimised links, {:.1} ms each summed over the workers \
             (compiled {} in {:.0} ms, loaded {} in {:.0} ms, uncached {} in {:.0} ms); \
             libraries {:.1} ms each",
            o.n(),
            o.ms() / o.n().max(1) as f64,
            o.compiled.n,
            o.compiled.ms,
            o.loaded.n,
            o.loaded.ms,
            o.uncached.n,
            o.uncached.ms,
            c.libraries.iter().map(Made::ms).sum::<f64>() / c.libraries_made().max(1) as f64,
        );
    };
    let cold = engine(&kept);
    say("cold", &optimise_all(&cold, &descs));
    drop(cold);
    let stored = engine(&kept);
    say("from the store", &optimise_all(&stored, &descs));
    drop(stored);
    let driver = engine(&empty);
    say(
        "no store, the driver having made them",
        &optimise_all(&driver, &descs),
    );
}

/// Whether an optimised link of a vertex pipeline leaves the driver
/// anything to keep in the pipeline cache it is made with, with the vertex
/// input set at the draw and with it in the vertex input library.
#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn optimised_links_of_vertex_pipelines_with_and_without_dynamic_vertex_input() {
    let Some(gpu) = gpu() else { return };
    let caps = *gpu.device.caps();
    if !caps.graphics_pipeline_library || !caps.vertex_input_dynamic_state {
        return eprintln!("skipped: no graphics pipeline libraries or dynamic vertex input");
    }
    for dynamic in [true, false] {
        let descs = permutations(nonce());
        let kept = Scratch::new(if dynamic {
            "timing-vi-dynamic"
        } else {
            "timing-vi-static"
        });
        let engine = || {
            let mut dynamics = Dynamics::of(&caps);
            dynamics.vertex_input = dynamic;
            Engine::new(
                gpu.device.clone(),
                EngineOptions {
                    link_mode: Some(LinkMode::FastLink),
                    pipelines_dir: Some(kept.0.clone()),
                    heap_capacity: HEAP,
                    dynamics: Some(dynamics),
                    ..EngineOptions::default()
                },
            )
            .unwrap()
        };
        for round in ["cold", "from the store"] {
            let e = engine();
            let o = optimise_all(&e, &descs).optimised;
            eprintln!(
                "vertex input dynamic {dynamic}, {round}: {} optimised links {:.1} ms each                  (compiled {}, loaded {}, uncached {})",
                o.n(),
                o.ms() / o.n().max(1) as f64,
                o.compiled.n,
                o.loaded.n,
                o.uncached.n
            );
        }
    }
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn whole_pipelines_made_cold_and_from_the_store() {
    let Some(gpu) = gpu() else { return };
    let descs = permutations(nonce());
    let kept = Scratch::new("timing-whole");
    let engine = || {
        Engine::new(
            gpu.device.clone(),
            EngineOptions {
                link_mode: Some(LinkMode::Whole),
                pipelines_dir: Some(kept.0.clone()),
                heap_capacity: HEAP,
                ..EngineOptions::default()
            },
        )
        .unwrap()
    };
    for what in ["cold", "from the store"] {
        let e = engine();
        let (made, took) = make(&e, &descs);
        e.flush();
        let w = e.counts().whole;
        eprintln!(
            "{what}: {} whole pipelines in {:.0} ms on {THREADS} threads, {:.1} ms each summed over them \
             (compiled {} in {:.0} ms, loaded {} in {:.0} ms, uncached {} in {:.0} ms)",
            made.len(),
            took.as_secs_f64() * 1e3,
            w.ms() / w.n().max(1) as f64,
            w.compiled.n,
            w.compiled.ms,
            w.loaded.n,
            w.loaded.ms,
            w.uncached.n,
            w.uncached.ms,
        );
    }
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn an_optimised_link_against_a_whole_pipeline_of_the_same_shaders() {
    let Some(gpu) = gpu() else { return };
    if !gpu.device.caps().graphics_pipeline_library {
        return eprintln!("skipped: no graphics pipeline libraries");
    }
    for round in 0..2 {
        // Shaders of their own each time: the driver's cache has none.
        let salt = nonce().wrapping_add(round);
        let options = |mode| EngineOptions {
            link_mode: Some(mode),
            heap_capacity: HEAP,
            ..EngineOptions::default()
        };
        let whole = Engine::new(gpu.device.clone(), options(LinkMode::Whole)).unwrap();
        let (_, took) = make(&whole, &permutations(salt));
        let w = whole.counts().whole;
        drop(whole);
        let fast = Engine::new(gpu.device.clone(), options(LinkMode::FastLink)).unwrap();
        let c = optimise_all(&fast, &permutations(salt.wrapping_add(7)));
        eprintln!(
            "round {round}: {} whole pipelines {:.1} ms each ({:.0} ms on {THREADS} threads); \
             {} optimised links {:.1} ms each, their libraries {:.1} ms each",
            w.n(),
            w.ms() / w.n().max(1) as f64,
            took.as_secs_f64() * 1e3,
            c.optimised.n(),
            c.optimised.ms() / c.optimised.n().max(1) as f64,
            c.libraries.iter().map(Made::ms).sum::<f64>() / c.libraries_made().max(1) as f64,
        );
    }
}
