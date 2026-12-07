//! FSR frame generation through [`super::Context`], the path
//! [`crate::dlssfg`] drives, on the Vulkan host with AMD's `_vk` runtime and
//! on real D3D12 with its `_dx12` runtime: three pictures of a scene that
//! moves by [`STEP`] pixels a frame along each axis, each with its motion
//! vectors and depth, and the frame generated between the last two read
//! back.
//!
//! What is held, on each host: the context is made and each generation
//! returns OK; on Vulkan, the validation layer reports nothing in the
//! layer's own commands (what it reports inside the SDK's calls is said,
//! not failed on); and the generated frame lies between the two it is
//! generated from. The measure is the shift of the scene the generated
//! frame matches best (the least mean absolute difference over the colour
//! channels, [`MARGIN`] pixels in from each edge, among shifts a quarter
//! pixel apart from the earlier frame's to the later's): it is to be within
//! [`MIDDLE`] pixels of halfway, and match there better than either frame
//! it was made from does. The two hosts' generated frames are said, with
//! how far apart they are, and held to [`NEAR_HOSTS`].

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{Context, Frame, flags};
use crate::ffx;
use crate::ffx::tests::*;

/// The scene moves this many pixels a frame along each axis.
const STEP: f32 = 8.0;
/// Edges left out of the measures: what the moving scene uncovers.
const MARGIN: u32 = 16;
/// How far from halfway the best-matching shift may be, in pixels.
const MIDDLE: f32 = 2.0;
/// How far the two hosts' generated frames may be from each other.
const NEAR_HOSTS: f64 = 8.0;
const FRAMES: u32 = 3;

struct Generated {
    host: Host,
    provider: String,
    memory: u64,
    /// The generated frame between the last two pictures.
    output: Vec<u8>,
    layer_errors: u64,
    sdk_errors: u64,
    d3d12_errors: Vec<String>,
}

fn generate(host: Host, device: &ID3D12Device) -> Generated {
    let what = format!("FSR frame generation on {host:?}");
    let api = runtime(host).expect("the runtime");
    let size = OUTPUT;
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let ((provider, memory, output), layer_errors, sdk_errors) = validated(&what, || {
        let backend = ffx::Backend::of(device);
        let vulkan = larp_vk::vendor::vulkan_device(device);
        if let Some(v) = &vulkan {
            assert!(
                larp_vk::vendor::amd::frame_generation_format(v),
                "{what}: the card loads R16G16B16A16_UNORM storage images"
            );
        }
        let context = Context::make_on(
            api,
            ffx::Library::Amd,
            backend,
            vulkan.as_deref(),
            [size.0, size.1],
            format,
            [size.0, size.1],
            flags(false, false, false, format),
        )
        .unwrap_or_else(|why| panic!("{what}: {why}"));
        let picture_t = texture(
            device,
            format,
            size,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let vectors_t = texture(
            device,
            DXGI_FORMAT_R16G16_FLOAT,
            size,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let output_t = texture(
            device,
            format,
            size,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let mut depth_t = None;
        let mut output = Vec::new();
        for f in 0..FRAMES {
            let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let mut uploads = Vec::new();
            if f == 0 {
                depth_t = Some(depth(device, &l, size, 0.5));
                // A pixel was `STEP` up and left a frame ago.
                uploads.push(upload(
                    device,
                    &l,
                    &vectors_t,
                    &vectors(size, [-STEP, -STEP]),
                    size.0 as usize * 4,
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
                    &picture_t,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
            }
            let shift = STEP * f as f32;
            uploads.push(upload(
                device,
                &l,
                &picture_t,
                &picture(size, [shift, shift]),
                size.0 as usize * 4,
            ));
            transition(
                &l,
                &picture_t,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            let frame = Frame {
                swap_chain: std::ptr::null_mut(),
                depth: depth_t.as_ref().expect("made"),
                vectors: &vectors_t,
                picture: &picture_t,
                output: &output_t,
                size: [size.0, size.1],
                format,
                render: [size.0, size.1],
                jitter: [0.0, 0.0],
                vectors_scale: [1.0, 1.0],
                planes: [0.1, 100.0],
                fov: 1.0,
                frame_ms: 16.7,
                reset: f == 0,
                position: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                forward: [0.0, 0.0, 1.0],
                hudless: None,
            };
            context
                .generate(&l, &frame)
                .unwrap_or_else(|why| panic!("{what}: frame {f}: {why}"));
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
            execute(device, &l);
            output = back.pixels();
        }
        let (provider, memory) = (context.provider.clone(), context.memory);
        drop(context);
        (provider, memory, output)
    });
    let d3d12_errors = match device.cast::<ID3D12InfoQueue>() {
        Ok(q) => d3d12_errors(&q),
        Err(_) => Vec::new(),
    };
    Generated {
        host,
        provider,
        memory,
        output,
        layer_errors,
        sdk_errors,
        d3d12_errors,
    }
}

/// The shift (each axis) of the scene `output` matches best between `from`
/// and `to`, a quarter pixel apart, and how far it is from it there.
fn best_shift(output: &[u8], from: f32, to: f32) -> (f32, f64) {
    let mut best = (from, f64::MAX);
    let mut s = from;
    while s <= to + 1e-3 {
        let d = mean_difference(output, &picture(OUTPUT, [s, s]), OUTPUT, MARGIN);
        if d < best.1 {
            best = (s, d);
        }
        s += 0.25;
    }
    best
}

#[test]
fn fsr_frame_generation_makes_the_frame_between_two_on_the_vulkan_host_as_on_d3d12() {
    let what = "FSR frame generation";
    let Some(devices) = devices(what) else { return };
    let results: Vec<Generated> = devices
        .list
        .iter()
        .map(|(host, device)| generate(*host, device))
        .collect();
    let (earlier, later) = (STEP * (FRAMES - 2) as f32, STEP * (FRAMES - 1) as f32);
    let halfway = (earlier + later) / 2.0;
    for r in &results {
        let (shift, off) = best_shift(&r.output, earlier, later);
        let at = |s: f32| mean_difference(&r.output, &picture(OUTPUT, [s, s]), OUTPUT, MARGIN);
        let (from_earlier, from_later) = (at(earlier), at(later));
        eprintln!(
            "{what} on {:?}: runs {}; the context took {:.1} MiB by the runtime's count; the generated frame matches the \
             scene shifted by {shift:.2} px best ({off:.2} levels; the frames it is made from, shifted {earlier} and \
             {later}: {from_earlier:.2} and {from_later:.2}); Vulkan validation errors in the layer's commands {}, in \
             the SDK's {}; D3D12 debug layer errors {}",
            r.host,
            r.provider,
            r.memory as f64 / (1u64 << 20) as f64,
            r.layer_errors,
            r.sdk_errors,
            r.d3d12_errors.len(),
        );
        for e in &r.d3d12_errors {
            eprintln!("  D3D12 debug layer: {e}");
        }
        assert!(
            (shift - halfway).abs() <= MIDDLE,
            "{what} on {:?}: the generated frame is at {shift:.2}, not near {halfway}",
            r.host
        );
        assert!(
            off < from_earlier && off < from_later,
            "{what} on {:?}: it matches no better between than at the frames",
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
        eprintln!("{what}: the Vulkan host's generated frame is {apart:.2} levels from D3D12's");
        assert!(
            apart <= NEAR_HOSTS,
            "{what}: the hosts' generated frames are {apart:.2} levels apart"
        );
    }
}
