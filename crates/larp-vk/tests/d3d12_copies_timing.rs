//! What the copies of streamed mip levels cost the CPU to record on ours
//! and on real D3D12: textures with full chains moved to the copy state,
//! each level copied from an upload buffer, half of them then copied
//! texture to texture, and all moved back, as `larp-gpu`'s
//! `Host::mips_send` records them. Ignored by default; run with
//! `cargo test --release -p larp-vk --test d3d12_copies_timing -- --ignored --nocapture`.

mod d3d12_common;

use std::time::{Duration, Instant};

use d3d12_common::draws::barrier;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
};

const TEXTURES: usize = 64;
const SIZE: u32 = 512;
const ROUNDS: usize = 7;

fn devices() -> Vec<(&'static str, ID3D12Device)> {
    let mut out = Vec::new();
    let ours = match larp_vk::d3d12::create_device(&larp_vk::d3d12::Options::default()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return out;
        }
    };
    // SAFETY: a live device.
    let luid = unsafe { ours.GetAdapterLuid() };
    // SAFETY: plain object creation.
    let theirs = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| {
                f.EnumAdapterByLuid::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>(luid)
            })
            .ok()
            .and_then(|a| {
                let mut d: Option<ID3D12Device> = None;
                D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d)
                    .ok()
                    .and(d)
            })
    };
    match theirs {
        Some(d) => out.push(("D3D12", d)),
        None => eprintln!("skipped on d3d12"),
    }
    out.push(("Vulkan", ours));
    out
}

fn chain(device: &ID3D12Device, format: DXGI_FORMAT) -> (ID3D12Resource, D3D12_RESOURCE_DESC) {
    let levels = SIZE.ilog2() as u16 + 1;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIZE),
        Height: SIZE,
        DepthOrArraySize: 1,
        MipLevels: levels,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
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
    (made.expect("a texture"), desc)
}

fn location(r: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer for the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: sub,
        },
    }
}

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn streamed_level_copies_recorded_on_ours_and_on_d3d12() {
    let read =
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    for (name, device) in devices() {
        for format in [DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM] {
            let textures: Vec<_> = (0..TEXTURES).map(|_| chain(&device, format)).collect();
            let (_, desc) = &textures[0];
            let levels = u32::from(desc.MipLevels);
            let mut footprints =
                vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels as usize];
            let mut total = 0u64;
            // SAFETY: arrays of `levels` entries.
            unsafe {
                device.GetCopyableFootprints(
                    desc,
                    0,
                    levels,
                    0,
                    Some(footprints.as_mut_ptr()),
                    None,
                    None,
                    Some(&mut total),
                )
            };
            let upload = committed(
                &device,
                D3D12_HEAP_TYPE_UPLOAD,
                total,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            // Each texture to the shader-read state first, as one drained.
            {
                let (_a, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                for (t, _) in &textures {
                    barrier(&list, t, D3D12_RESOURCE_STATE_COPY_DEST, read);
                }
                let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                let f = fence(&device, 0);
                submit(&q, &list, &f, 1);
                wait(&f, 1);
            }
            let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let f = fence(&device, 0);
            let mut best = (Duration::MAX, 0u32, 0u32);
            for round in 0..ROUNDS {
                let (_a, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                let (mut copies, mut barriers) = (0u32, 0u32);
                let began = Instant::now();
                // SAFETY: live objects; footprints inside the buffer.
                unsafe {
                    for (i, (t, _)) in textures.iter().enumerate() {
                        barrier(&list, t, read, D3D12_RESOURCE_STATE_COPY_DEST);
                        barriers += 1;
                        for (sub, fp) in footprints.iter().enumerate() {
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(&upload),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: *fp,
                                },
                            };
                            list.CopyTextureRegion(&location(t, sub as u32), 0, 0, 0, &from, None);
                            copies += 1;
                        }
                        if i % 2 == 1 {
                            // The levels a change keeps, from the texture before it.
                            let (prev, _) = &textures[i - 1];
                            barrier(
                                &list,
                                prev,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            );
                            barriers += 1;
                            for sub in 1..levels {
                                list.CopyTextureRegion(
                                    &location(t, sub),
                                    0,
                                    0,
                                    0,
                                    &location(prev, sub),
                                    None,
                                );
                                copies += 1;
                            }
                            barrier(&list, prev, D3D12_RESOURCE_STATE_COPY_SOURCE, read);
                            barrier(&list, t, D3D12_RESOURCE_STATE_COPY_DEST, read);
                            barriers += 2;
                        }
                    }
                }
                let took = began.elapsed();
                if took < best.0 {
                    best = (took, copies, barriers);
                }
                submit(&q, &list, &f, round as u64 + 1);
                wait(&f, round as u64 + 1);
            }
            let (took, copies, barriers) = best;
            eprintln!(
                "{name} {format:?}: {copies} copies and {barriers} barriers in {:.2} ms, {:.2} us a copy with its share of barriers",
                took.as_secs_f64() * 1e3,
                took.as_secs_f64() * 1e6 / f64::from(copies)
            );
        }
    }
}

/// What making and letting go of committed buffers costs on ours and on
/// real D3D12, of 64 KiB and of 2 MiB, in the card's memory.
#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn committed_buffers_made_and_let_go_on_ours_and_on_d3d12() {
    const N: usize = 300;
    for (name, device) in devices() {
        for size in [64u64 << 10, 2 << 20] {
            let mut made = Vec::with_capacity(N);
            let began = Instant::now();
            for _ in 0..N {
                made.push(committed(
                    &device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    size,
                    D3D12_RESOURCE_STATE_COMMON,
                ));
            }
            let make = began.elapsed();
            let began = Instant::now();
            drop(made);
            let free = began.elapsed();
            eprintln!(
                "{name}: {N} committed buffers of {} KiB made in {:.1} us each, let go in {:.1} us each",
                size >> 10,
                make.as_secs_f64() * 1e6 / N as f64,
                free.as_secs_f64() * 1e6 / N as f64
            );
        }
    }
}
