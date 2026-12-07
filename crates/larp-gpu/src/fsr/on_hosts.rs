//! FSR upscaling through the path the title's calls take ([`super::make`],
//! [`super::record`]), on the Vulkan host with AMD's `_vk` runtime and on
//! real D3D12 with its `_dx12` runtime, from the same synthetic frames: a
//! scene that moves by a known shift each frame, at half the output's size
//! each side, its motion vectors saying the shift and its depth flat.
//!
//! What is held, on each host: the context is made and every dispatch
//! returns OK; on Vulkan, the validation layer reports nothing in the
//! layer's own commands (what it reports inside the SDK's calls is said,
//! not failed on); the list goes on after the dispatch (a copy recorded
//! after it reads back what it copied); the frames after the first are
//! dispatched with the history the earlier ones left; and the last frame's
//! output is an upscaled picture of the input. The measure is the mean
//! absolute difference over the colour channels in 8-bit levels, 8 pixels
//! in from each edge (where the moving scene uncovers what no frame had):
//! the output against the scene drawn at the output's size is to be within
//! [`NO_WORSE`] of a plain bilinear upscale's difference from it, the
//! output and the bilinear upscale within [`NEAR_BILINEAR`] of each other,
//! and the two hosts' outputs within [`NEAR_HOSTS`] of each other (the same
//! upscaler from two builds on two APIs: not bit-identical).
//!
//! The last frame's context is let go by its owner before its list runs,
//! the list holding it as [`super::dispatch`]'s list holds it: it is
//! destroyed only after the list ran.

use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{CreateUpscale, DESTROYED, DispatchUpscale, Header, ffx, gpu_memory, make, record};
use crate::ffx::tests::*;

const FRAMES: u32 = 6;
/// The scene moves this many output pixels a frame along each axis: one
/// render pixel.
const SHIFT: f32 = 2.0;
/// Edges left out of the measures.
const MARGIN: u32 = 8;
/// How much more the output may differ from the scene than a bilinear
/// upscale does, in 8-bit levels.
const NO_WORSE: f64 = 3.0;
/// How far the output may be from a bilinear upscale.
const NEAR_BILINEAR: f64 = 12.0;
/// How far the two hosts' outputs may be from each other.
const NEAR_HOSTS: f64 = 6.0;

/// What one host gave.
struct Upscaled {
    host: Host,
    /// The version the runtime runs, and the versions it offers.
    provider: String,
    versions: Vec<String>,
    /// The card memory the context took, by the runtime's count.
    memory: u64,
    /// The last frame's input and output.
    input: Vec<u8>,
    output: Vec<u8>,
    /// Vulkan validation errors: the layer's own commands', the SDK's.
    layer_errors: u64,
    sdk_errors: u64,
    d3d12_errors: Vec<String>,
}

fn upscale(host: Host, device: &ID3D12Device) -> Upscaled {
    let what = format!("FSR upscaling on {host:?}");
    let api = runtime(host).expect("the runtime");
    let ((provider, versions, memory, input, output), layer_errors, sdk_errors) =
        validated(&what, || {
            let backend = ffx::Backend::of(device);
            assert_eq!(
                backend.is_vulkan(),
                host == Host::Vulkan,
                "the backend is the device's host's"
            );
            let versions: Vec<String> = ffx::versions_on(api, device, ffx::CREATE_UPSCALE)
                .into_iter()
                .map(|(_, name)| name)
                .collect();
            assert!(
                !versions.is_empty(),
                "{what}: the runtime offers no upscaler on this device"
            );
            let title = CreateUpscale {
                header: Header::new(ffx::CREATE_UPSCALE),
                flags: 0,
                max_render: [RENDER.0, RENDER.1],
                max_upscale: [OUTPUT.0, OUTPUT.1],
                message: None,
            };
            let (context, code) = make(api, ffx::Library::Amd, backend, &title, None);
            assert_eq!(code, ffx::OK, "{what}: the context is made");
            let runtime = context.runtime.clone().expect("a context");
            let (provider, memory) = {
                let mut handle = runtime.context.lock().unwrap();
                (
                    ffx::provider_of(api, &mut handle).unwrap_or_default(),
                    gpu_memory(api, &mut handle),
                )
            };
            let mut context = Some(context);
            let colour = texture(
                device,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                RENDER,
                1,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let vectors_t = texture(
                device,
                DXGI_FORMAT_R16G16_FLOAT,
                RENDER,
                1,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let check = texture(
                device,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                RENDER,
                1,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let output_t = texture(
                device,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                OUTPUT,
                1,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let mut depth_t = None;
            let destroyed = DESTROYED.load(Relaxed);
            let (mut input, mut output) = (Vec::new(), Vec::new());
            for f in 0..FRAMES {
                let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                let shift = [SHIFT * f as f32; 2];
                input = picture(RENDER, shift);
                let mut uploads = Vec::new();
                if f == 0 {
                    depth_t = Some(depth(device, &l, RENDER, 0.5));
                    // The scene moves by `SHIFT` output pixels, half that in
                    // render pixels: a pixel was that much up and left a frame
                    // ago (FSR's vectors point from now to then).
                    let v = -SHIFT * RENDER.0 as f32 / OUTPUT.0 as f32;
                    uploads.push(upload(
                        device,
                        &l,
                        &vectors_t,
                        &vectors(RENDER, [v, v]),
                        RENDER.0 as usize * 4,
                    ));
                    transition(
                        &l,
                        &vectors_t,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    );
                } else {
                    transition(
                        &l,
                        &colour,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                }
                uploads.push(upload(device, &l, &colour, &input, RENDER.0 as usize * 4));
                transition(
                    &l,
                    &colour,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                let depth_t = depth_t.as_ref().expect("made");
                let d = DispatchUpscale {
                    header: Header::new(ffx::DISPATCH_UPSCALE),
                    command_list: std::ptr::null_mut(),
                    resources: [ffx::Resource::NONE; 7],
                    jitter: [0.0, 0.0],
                    vectors_scale: [1.0, 1.0],
                    render: [RENDER.0, RENDER.1],
                    upscale: [OUTPUT.0, OUTPUT.1],
                    sharpen: 0,
                    sharpness: 0.0,
                    frame_ms: 16.7,
                    pre_exposure: 1.0,
                    reset: u8::from(f == 0),
                    planes: [0.1, 100.0],
                    fov: 1.0,
                    meters: 1.0,
                    flags: 0,
                };
                let read = ffx::STATE_COMPUTE_READ;
                let named = [
                    Some((&colour, read)),
                    Some((depth_t, read)),
                    Some((&vectors_t, read)),
                    None,
                    None,
                    None,
                    Some((&output_t, ffx::STATE_UNORDERED_ACCESS)),
                ];
                let result = record(&runtime, &l, d, named).expect("recorded");
                assert_eq!(result, ffx::OK, "{what}: frame {f}'s dispatch");
                // The list goes on: a copy after the dispatch.
                transition(
                    &l,
                    &colour,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                // SAFETY: live textures of one description, in the copy's states.
                unsafe { l.CopyResource(&check, &colour) };
                transition(
                    &l,
                    &colour,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                transition(
                    &l,
                    &check,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                let checked = ReadBack::record(device, &l, &check);
                transition(
                    &l,
                    &check,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                transition(
                    &l,
                    &output_t,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                let back = ReadBack::record(device, &l, &output_t);
                transition(
                    &l,
                    &output_t,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                if f + 1 == FRAMES {
                    // The title lets its context go with the dispatch still to
                    // run: the list's share keeps it.
                    drop(context.take());
                    assert_eq!(
                        DESTROYED.load(Relaxed),
                        destroyed,
                        "{what}: destroyed before its list ran"
                    );
                }
                execute(device, &l);
                assert_eq!(
                    checked.pixels(),
                    input,
                    "{what}: frame {f}: the copy after the dispatch"
                );
                output = back.pixels();
            }
            drop(runtime);
            assert_eq!(
                DESTROYED.load(Relaxed),
                destroyed + 1,
                "{what}: destroyed once its list ran"
            );
            (provider, versions, memory, input, output)
        });
    let d3d12_errors = match device.cast::<ID3D12InfoQueue>() {
        Ok(q) => d3d12_errors(&q),
        Err(_) => Vec::new(),
    };
    Upscaled {
        host,
        provider,
        versions,
        memory,
        input,
        output,
        layer_errors,
        sdk_errors,
        d3d12_errors,
    }
}

use windows::core::Interface;

#[test]
fn fsr_upscales_a_moving_frame_on_the_vulkan_host_as_on_d3d12() {
    let what = "FSR upscaling";
    let Some(devices) = devices(what) else { return };
    let results: Vec<Upscaled> = devices
        .list
        .iter()
        .map(|(host, device)| upscale(*host, device))
        .collect();
    let truth = picture(OUTPUT, [SHIFT * (FRAMES - 1) as f32; 2]);
    for r in &results {
        let plain = bilinear(&r.input, RENDER, OUTPUT);
        let upscaled = mean_difference(&r.output, &truth, OUTPUT, MARGIN);
        let bilinear_off = mean_difference(&plain, &truth, OUTPUT, MARGIN);
        let from_bilinear = mean_difference(&r.output, &plain, OUTPUT, MARGIN);
        eprintln!(
            "{what} on {:?}: runs {} (offered: {}); the context took {:.1} MiB of the card by the runtime's count; \
             against the scene {upscaled:.2} levels (bilinear {bilinear_off:.2}); from bilinear {from_bilinear:.2}; \
             Vulkan validation errors in the layer's commands {}, in the SDK's {}; D3D12 debug layer errors {}",
            r.host,
            r.provider,
            r.versions.join(", "),
            r.memory as f64 / (1u64 << 20) as f64,
            r.layer_errors,
            r.sdk_errors,
            r.d3d12_errors.len(),
        );
        for e in &r.d3d12_errors {
            eprintln!("  D3D12 debug layer: {e}");
        }
        assert!(
            upscaled <= bilinear_off + NO_WORSE,
            "{what} on {:?}: the output is {upscaled:.2} levels from the scene, a bilinear upscale {bilinear_off:.2}",
            r.host
        );
        assert!(
            from_bilinear <= NEAR_BILINEAR,
            "{what} on {:?}: {from_bilinear:.2} levels from a bilinear upscale",
            r.host
        );
        if r.host == Host::Vulkan {
            assert_eq!(
                r.layer_errors, 0,
                "{what}: the Vulkan validation layer reported errors in the layer's own commands"
            );
        }
    }
    if let [d3d12, vulkan] = &results[..] {
        let apart = mean_difference(&d3d12.output, &vulkan.output, OUTPUT, MARGIN);
        eprintln!("{what}: the Vulkan host's output is {apart:.2} levels from D3D12's");
        assert!(
            apart <= NEAR_HOSTS,
            "{what}: the hosts' outputs are {apart:.2} levels apart"
        );
    }
}
