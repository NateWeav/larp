//! The passes that read textures or draw, against D3D12: written for both hosts and ignored until the Vulkan host
//! has what they need (textures, their views, descriptor heaps, render and depth targets, draws), each saying which.
//! Run with `--ignored` they run on D3D12 and stop on Vulkan where the first of those is missing.
//!
//! These passes compute in floats with `log2`, `pow`, `length`, divisions and filtered samples, whose last bits the
//! two hosts' compilers and drivers may round otherwise: their 8-bit results are compared within 2 of 255 a channel
//! (`near`), their depths, which are one multiply or a copy, exactly.

use super::d3d12_common::pipelines::{explain, transition, upload};
use super::d3d12_common::{Host, committed, fence, heap, list, queue, read, run, submit, wait};
use super::{both, ready, uav_barrier, words};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const WAITING: &str = "the Vulkan host has no textures, views or descriptor heaps yet (CreateDescriptorHeap, \
                       CreateShaderResourceView and CreateUnorderedAccessView are stubs, textures are not made)";
const WAITING_DRAWS: &str = "the Vulkan host has no textures, views, descriptor heaps or render targets yet, and draws \
                             arrive with another part";

/// A 2D texture of the card's memory, in the common state.
fn texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    }
    .unwrap_or_else(|e| panic!("a texture: {e}\n{}", explain(device)));
    made.expect("a texture")
}

/// Where a texture's one subresource lies in a buffer, its rows and their bytes, and the buffer's bytes.
fn footprint(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64) {
    let mut placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row, mut total) = (0u32, 0u64, 0u64);
    // SAFETY: a live texture and device; one subresource's out places.
    unsafe {
        device.GetCopyableFootprints(
            &texture.GetDesc(),
            0,
            1,
            0,
            Some(&mut placed),
            Some(&mut rows),
            Some(&mut row),
            Some(&mut total),
        )
    };
    (placed, rows, row, total)
}

fn location(
    resource: &ID3D12Resource,
    placed: Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Type: if placed.is_some() {
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT
        } else {
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
        },
        Anonymous: match placed {
            Some(p) => D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: p },
            None => D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        },
    }
}

/// Records the copy of `texture` (in `state`) to a buffer the CPU reads, and gives the buffer and how to read it.
fn take(
    device: &ID3D12Device,
    l: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
) -> Taken {
    let (placed, rows, row, total) = footprint(device, texture);
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        total,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    transition(l, texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let (to, from) = (location(&back, Some(placed)), location(texture, None));
    // SAFETY: an open list; live resources of the footprint's shape.
    unsafe { l.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    for mut loc in [to, from] {
        // SAFETY: the reference the location took.
        unsafe { std::mem::ManuallyDrop::drop(&mut loc.pResource) };
    }
    Taken {
        back,
        pitch: placed.Footprint.RowPitch as usize,
        rows: rows as usize,
        row: row as usize,
    }
}

/// A texture's bytes in a buffer the CPU reads.
struct Taken {
    back: ID3D12Resource,
    pitch: usize,
    rows: usize,
    row: usize,
}

impl Taken {
    fn bytes(&self) -> Vec<u8> {
        (0..self.rows)
            .flat_map(|r| read(&self.back, r * self.pitch, self.row))
            .collect()
    }
}

/// Records the upload of `bytes` (rows packed) into `texture`, which goes from the common state to `state`.
fn put(
    device: &ID3D12Device,
    l: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    bytes: &[u8],
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let (placed, rows, row, total) = footprint(device, texture);
    let from = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        total,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    for r in 0..rows as usize {
        let row = row as usize;
        super::d3d12_common::write(
            &from,
            r * placed.Footprint.RowPitch as usize,
            &bytes[r * row..][..row],
        );
    }
    let (to, src) = (location(texture, None), location(&from, Some(placed)));
    // SAFETY: an open list; live resources of the footprint's shape; the copy promotes `texture` from common.
    unsafe { l.CopyTextureRegion(&to, 0, 0, 0, &src, None) };
    for mut loc in [to, src] {
        // SAFETY: the reference the location took.
        unsafe { std::mem::ManuallyDrop::drop(&mut loc.pResource) };
    }
    transition(l, texture, D3D12_RESOURCE_STATE_COPY_DEST, state);
    from
}

/// Runs `l` and waits for it.
fn run_list(device: &ID3D12Device, l: &ID3D12GraphicsCommandList) {
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    submit(&q, l, &f, 1);
    wait(&f, 1);
}

/// A heap of `n` descriptors of `kind`, shader-visible where `visible`.
fn descriptors(
    device: &ID3D12Device,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    n: u32,
    visible: bool,
) -> ID3D12DescriptorHeap {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: n,
            Flags: if visible {
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
            } else {
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE
            },
            NodeMask: 0,
        })
    }
    .unwrap_or_else(|e| panic!("a descriptor heap: {e}"))
}

/// The CPU handle of slot `at` of `heap`.
fn cpu(device: &ID3D12Device, heap: &ID3D12DescriptorHeap, at: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: live objects.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(heap.GetDesc().Type);
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (at * step) as usize,
        }
    }
}

/// The GPU handle of slot 0 of `heap`.
fn gpu(heap: &ID3D12DescriptorHeap) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: a live shader-visible heap.
    unsafe { heap.GetGPUDescriptorHandleForHeapStart() }
}

fn srv(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    format: DXGI_FORMAT,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a live texture and a slot of a live heap.
    unsafe { device.CreateShaderResourceView(texture, Some(&desc), at) };
}

fn uav(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    format: DXGI_FORMAT,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    // SAFETY: a live texture and a slot of a live heap.
    unsafe { device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&desc), at) };
}

/// Asserts two pictures of 8-bit channels differ by no more than 2 in any channel.
fn near(what: &str, a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len(), "{what}: sizes");
    let worst = a
        .iter()
        .zip(b)
        .enumerate()
        .max_by_key(|(_, (x, y))| x.abs_diff(**y));
    if let Some((i, (x, y))) = worst {
        assert!(
            x.abs_diff(*y) <= 2,
            "{what}: byte {i} is {x} on D3D12 and {y} on Vulkan"
        );
    }
}

/// Little-endian halves of `f32`s, as an `R16G16B16A16_FLOAT` texture holds them.
fn halves(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|v| half(v).to_le_bytes()).collect()
}

/// `v` as an IEEE half (rounded toward zero; the inputs here are exact or far from the edges).
fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if v == 0.0 || exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | (exp as u16) << 10 | ((b >> 13) & 0x3ff) as u16
}

// ---------------------------------------------------------------------------------------------------------------------
// The frame generator (crate::mvfg) and NIS (crate::sharpen): compute that reads and writes textures.

#[test]
#[ignore = "waits for textures and their views on the Vulkan host (see WAITING)"]
fn the_frame_generator_s_passes_make_the_same_frame_on_both_hosts() {
    const WHAT: &str = "MVFG frame generation";
    if !ready(WHAT) {
        return;
    }
    eprintln!("{WHAT}: {WAITING}");
    const S: u32 = 32;
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let wide = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let picture = |seed| {
        words((S * S) as usize, seed)
            .iter()
            .flat_map(|w| (w | 0xff00_0000).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    // Depth: a near square on a far field; motion: the square moves 3 texels right, the field 1 down.
    let depth = || {
        (0..S * S).flat_map(|i| {
            let (x, y) = (i % S, i / S);
            (if (8..20).contains(&x) && (10..22).contains(&y) {
                0.9f32
            } else {
                0.2
            })
            .to_le_bytes()
        })
    };
    let motion = |k: f32| {
        halves((0..S * S).flat_map(move |i| {
            let (x, y) = (i % S, i / S);
            if (8..20).contains(&x) && (10..22).contains(&y) {
                [-3.0 * k, 0.0, 0.0, 1.0]
            } else {
                [0.0, -k, 0.0, 1.0]
            }
        }))
    };
    let results = run(|host, device| {
        let vulkan = host == Host::Vulkan;
        let root = crate::mvfg::root_signature(device).unwrap();
        let pipelines = crate::mvfg::pipelines(device, &root, vulkan)
            .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let written = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let uav_flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let mut keep = Vec::new();
        let mut input = |format, bytes: Vec<u8>| {
            let t = texture(device, [S, S], format, D3D12_RESOURCE_FLAG_NONE);
            keep.push(put(device, &l, &t, &bytes, read));
            t
        };
        let frame_a = input(rgba, picture(1));
        let frame_b = input(rgba, picture(2));
        let depth_b = input(DXGI_FORMAT_R32_FLOAT, depth().collect());
        let mv_b = input(wide, motion(1.0));
        let depth_a = input(DXGI_FORMAT_R32_FLOAT, depth().collect());
        let mv_a = input(wide, motion(0.5));
        let dilated = texture(device, [S, S], wide, uav_flag);
        let keys = super::output(device, (S * S) as usize);
        let mut sizes = vec![[S, S]];
        for _ in 0..6 {
            let s = sizes.last().unwrap();
            sizes.push([s[0].div_ceil(2), s[1].div_ceil(2)]);
        }
        let levels: Vec<ID3D12Resource> = sizes
            .iter()
            .map(|&s| texture(device, s, wide, uav_flag))
            .collect();
        let out = texture(device, [S, S], rgba, uav_flag);
        let shown = texture(device, [S, S], rgba, uav_flag);
        let views = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 32, true);
        for (i, (t, f)) in [
            (&frame_a, rgba),
            (&frame_b, rgba),
            (&depth_b, DXGI_FORMAT_R32_FLOAT),
            (&mv_b, wide),
            (&depth_a, DXGI_FORMAT_R32_FLOAT),
            (&mv_a, wide),
        ]
        .into_iter()
        .enumerate()
        {
            srv(device, t, f, cpu(device, &views, i as u32));
        }
        uav(device, &dilated, wide, cpu(device, &views, 6));
        let keys_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: S * S,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a live buffer and a slot of a live heap.
        unsafe {
            device.CreateUnorderedAccessView(
                &keys,
                None::<&ID3D12Resource>,
                Some(&keys_view),
                cpu(device, &views, 7),
            )
        };
        for (i, level) in levels.iter().enumerate() {
            uav(device, level, wide, cpu(device, &views, 8 + i as u32));
        }
        uav(device, &out, rgba, cpu(device, &views, 15));
        // The interface pass's table: the same but for frame B, the output and the picture shown.
        uav(device, &shown, rgba, cpu(device, &views, 16 + 15));
        for (i, (t, f)) in [(&frame_a, rgba), (&frame_b, rgba)].into_iter().enumerate() {
            srv(device, t, f, cpu(device, &views, 16 + i as u32));
        }
        for t in [&dilated, &out, &shown].into_iter().chain(&levels) {
            transition(&l, t, D3D12_RESOURCE_STATE_COMMON, written);
        }
        let constants = |t: f32, level: u32, flags: u32| -> [u32; 16] {
            [
                S,
                S,
                S,
                S,
                S,
                S,
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                t.to_bits(),
                level,
                flags,
                0.1f32.to_bits(),
                1000.0f32.to_bits(),
                0,
            ]
        };
        let pass = |p: usize, c: [u32; 16], table: u32, size: [u32; 2]| {
            // SAFETY: an open list; live objects; the constants and table the root signature declares.
            unsafe {
                l.SetPipelineState(&pipelines[p]);
                l.SetComputeRoot32BitConstants(0, 16, c.as_ptr().cast(), 0);
                let step = u64::from(
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                );
                l.SetComputeRootDescriptorTable(
                    1,
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: gpu(&views).ptr + u64::from(table) * step,
                    },
                );
                l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            }
            uav_barrier(&l);
        };
        // SAFETY: an open list; live heap and root signature.
        unsafe {
            l.SetDescriptorHeaps(&[Some(views.clone())]);
            l.SetComputeRootSignature(&root);
        }
        // As `Context::generate` records one generated frame halfway, then the interface over it.
        pass(1, constants(0.5, 0, 0), 0, [S, S]);
        pass(0, constants(0.5, 0, 0), 0, [S, S]);
        pass(2, constants(0.5, 0, 0), 0, [S, S]);
        pass(3, constants(0.5, 0, 0), 0, [S, S]);
        for level in 0..6 {
            pass(4, constants(0.5, level, 0), 0, sizes[level as usize + 1]);
        }
        for level in (0..6).rev() {
            pass(5, constants(0.5, level, 0), 0, sizes[level as usize]);
        }
        pass(6, constants(0.5, 0, 0), 0, [S, S]);
        pass(7, constants(0.5, 0, 0), 16, [S, S]);
        let taken = [
            take(device, &l, &out, written),
            take(device, &l, &shown, written),
        ];
        run_list(device, &l);
        drop(keep);
        taken.iter().map(Taken::bytes).collect::<Vec<_>>()
    });
    if let Some((d3d, vk)) = both(WHAT, results) {
        near("the generated frame", &d3d[0], &vk[0]);
        near("the interface over it", &d3d[1], &vk[1]);
    }
}

#[test]
#[ignore = "waits for textures and their views on the Vulkan host (see WAITING)"]
fn nis_sharpens_the_same_picture_alike_on_both_hosts() {
    const WHAT: &str = "NIS sharpening";
    if !ready(WHAT) {
        return;
    }
    eprintln!("{WHAT}: {WAITING}");
    const S: u32 = 64;
    let results = run(|host, device| {
        let vulkan = host == Host::Vulkan;
        let root = crate::sharpen::root_signature(device).unwrap();
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let mut out = Vec::new();
        let mut keep = Vec::new();
        // The heaps and pipelines the list sets live until it has run.
        let mut heaps = Vec::new();
        let mut pipelines = Vec::new();
        for (hdr, format, bytes) in [
            (
                false,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                words((S * S) as usize, 4)
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            (
                true,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                halves(
                    words((S * S * 4) as usize, 6)
                        .iter()
                        .map(|w| (w % 4096) as f32 / 512.0),
                ),
            ),
        ] {
            let pso = crate::sharpen::pipeline(device, &root, vulkan, hdr)
                .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
            let input = texture(device, [S, S], format, D3D12_RESOURCE_FLAG_NONE);
            keep.push(put(
                device,
                &l,
                &input,
                &bytes,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            let output = texture(
                device,
                [S, S],
                format,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            transition(
                &l,
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let views = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, true);
            srv(device, &input, format, cpu(device, &views, 0));
            uav(device, &output, format, cpu(device, &views, 1));
            let constants = crate::sharpen::config(0.75, S, S, hdr);
            // SAFETY: an open list; live objects; NISConfig's 28 constants and the table the root signature declares.
            unsafe {
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRoot32BitConstants(0, 28, (&raw const constants).cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu(&views));
                let block = crate::sharpen::BLOCK;
                l.Dispatch(S.div_ceil(block), S.div_ceil(block), 1);
            }
            out.push(take(
                device,
                &l,
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            keep.extend([input, output]);
            heaps.push(views);
            pipelines.push(pso);
        }
        run_list(device, &l);
        drop((keep, heaps, pipelines));
        out.iter().map(Taken::bytes).collect::<Vec<_>>()
    });
    if let Some((d3d, vk)) = both(WHAT, results) {
        near("SDR", &d3d[0], &vk[0]);
        // Halves: compared as the floats they are, to within 1/256 of their size.
        for (i, (a, b)) in d3d[1].chunks(2).zip(vk[1].chunks(2)).enumerate() {
            let (a, b) = (
                u16::from_le_bytes([a[0], a[1]]),
                u16::from_le_bytes([b[0], b[1]]),
            );
            assert!(
                a.abs_diff(b) <= 4,
                "linear HDR: half {i} is {a:#06x} on D3D12 and {b:#06x} on Vulkan"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The graphics passes: drawn.

/// Records the viewport and scissor of a target of `size`.
fn whole(l: &ID3D12GraphicsCommandList, size: [u32; 2]) {
    // SAFETY: an open list.
    unsafe {
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: size[0] as i32,
            bottom: size[1] as i32,
        }]);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
    }
}

#[test]
#[ignore = "waits for textures, views, depth targets and draws on the Vulkan host (see WAITING_DRAWS)"]
fn the_depth_plane_pass_draws_the_same_depths_on_both_hosts() {
    const WHAT: &str = "depth planes";
    if !ready(WHAT) {
        return;
    }
    eprintln!("{WHAT}: {WAITING_DRAWS}");
    const S: u32 = 16;
    let steps: Vec<u8> = (0..S * S)
        .flat_map(|i| ((i * 257) as u16).to_le_bytes())
        .collect();
    let floats: Vec<u8> = (0..S * S)
        .flat_map(|i| (i as f32 / 300.0).to_le_bytes())
        .collect();
    let results = run(|host, device| {
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let mut out = Vec::new();
        let mut keep = Vec::new();
        // The heaps, root signatures and pipelines the list sets or names live until it has run.
        let mut heaps = Vec::new();
        let mut pipelines = Vec::new();
        for (is_steps, format, bytes) in [
            (true, DXGI_FORMAT_R16_UINT, &steps),
            (false, DXGI_FORMAT_R32_FLOAT, &floats),
        ] {
            let (root, pso) = crate::host::plane_pipeline(
                device,
                host == Host::Vulkan,
                is_steps,
                DXGI_FORMAT_D32_FLOAT,
            )
            .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
            let twin = texture(device, [S, S], format, D3D12_RESOURCE_FLAG_NONE);
            keep.push(put(
                device,
                &l,
                &twin,
                bytes,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ));
            let depth = texture(
                device,
                [S, S],
                DXGI_FORMAT_D32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            );
            transition(
                &l,
                &depth,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            );
            let views = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true);
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let dsvs = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false);
            // SAFETY: an open list; live objects; the table and target the root signature and pipeline declare.
            unsafe {
                device.CreateShaderResourceView(&twin, Some(&view), cpu(device, &views, 0));
                device.CreateDepthStencilView(&depth, None, cpu(device, &dsvs, 0));
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetGraphicsRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetGraphicsRootDescriptorTable(0, gpu(&views));
                l.OMSetRenderTargets(0, None, false, Some(&cpu(device, &dsvs, 0)));
                whole(&l, [S, S]);
                l.DrawInstanced(3, 1, 0, 0);
            }
            out.push(take(device, &l, &depth, D3D12_RESOURCE_STATE_DEPTH_WRITE));
            keep.extend([twin, depth]);
            heaps.extend([views, dsvs]);
            pipelines.push((root, pso));
        }
        run_list(device, &l);
        drop((keep, heaps, pipelines));
        out.iter().map(Taken::bytes).collect::<Vec<_>>()
    });
    if let Some((d3d, vk)) = both(WHAT, results) {
        assert_eq!(
            d3d, vk,
            "{WHAT}: one multiply, or a copy, of the twin's texel"
        );
    }
}

#[test]
#[ignore = "waits for textures, views, render targets and draws on the Vulkan host (see WAITING_DRAWS)"]
fn the_present_planes_and_the_overlay_draw_the_same_pictures_on_both_hosts() {
    const WHAT: &str = "present planes and overlay";
    if !ready(WHAT) {
        return;
    }
    eprintln!("{WHAT}: {WAITING_DRAWS}");
    const S: u32 = 16;
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let plane: Vec<u8> = words(8 * 8, 12)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let painted = words(8 * 8, 13);
    let results = run(|host, device| {
        let vulkan = host == Host::Vulkan;
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let back = texture(
            device,
            [S, S],
            rgba,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        transition(
            &l,
            &back,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let rtvs = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
        // SAFETY: a live texture and a slot of a live heap.
        unsafe { device.CreateRenderTargetView(&back, None, cpu(device, &rtvs, 0)) };
        let target = cpu(device, &rtvs, 0);
        // The plane, stretched over the target, then blended over itself with exposure.
        let root = crate::planes::root_signature(device).unwrap();
        let source = texture(device, [8, 8], rgba, D3D12_RESOURCE_FLAG_NONE);
        let up = put(
            device,
            &l,
            &source,
            &plane,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        let views = descriptors(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true);
        srv(device, &source, rgba, cpu(device, &views, 0));
        let mut pipelines = Vec::new();
        for (blend, exposure) in [(false, 1.0f32), (true, 1.5)] {
            let pso = crate::planes::pipeline(device, &root, vulkan, rgba, blend)
                .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
            let constants = [exposure.to_bits(), 200.0f32.to_bits(), 0];
            // SAFETY: an open list; live objects; the table and constants the root signature declares.
            unsafe {
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetGraphicsRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetGraphicsRootDescriptorTable(0, gpu(&views));
                l.SetGraphicsRoot32BitConstants(1, 3, constants.as_ptr().cast(), 0);
                l.OMSetRenderTargets(1, Some(&target), false, None);
                whole(&l, [S, S]);
                l.DrawInstanced(3, 1, 0, 0);
            }
            pipelines.push(pso);
        }
        // The overlay's picture blended over part of it.
        let pass = crate::overlay::blend::make(device, vulkan).unwrap_or_else(|e| panic!("{e}"));
        let pso = crate::overlay::blend::create(device, &pass, rgba)
            .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
        let picture = upload(device, &painted);
        let constants = [3u32, 4, 32, 0, 8, 8, 0, 200.0f32.to_bits()];
        // SAFETY: an open list; live objects; the constants and root view the root signature declares.
        unsafe {
            l.SetGraphicsRootSignature(pass.root());
            l.SetPipelineState(&pso);
            l.SetGraphicsRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            l.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
            whole(&l, [S, S]);
            l.RSSetScissorRects(&[RECT {
                left: 3,
                top: 4,
                right: 11,
                bottom: 12,
            }]);
            l.DrawInstanced(3, 1, 0, 0);
        }
        let taken = take(device, &l, &back, D3D12_RESOURCE_STATE_RENDER_TARGET);
        run_list(device, &l);
        drop((
            up, picture, views, rtvs, pipelines, pso, pass, root, source, back,
        ));
        taken.bytes()
    });
    if let Some((d3d, vk)) = both(WHAT, results) {
        near(WHAT, &d3d, &vk);
    }
}
