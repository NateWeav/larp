//! Textures, views and descriptor heaps of D3D12 on Vulkan against D3D12:
//! each body runs on a real D3D12 device and on this crate's, on the same
//! adapter, and what they give must match (`d3d12_common`).

mod d3d12_common;

use std::mem::ManuallyDrop;

use d3d12_common::*;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

/// Bytes compared whole, shown by their length and where two differ.
#[derive(Clone, PartialEq)]
struct Bytes(Vec<u8>);

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let h = blake3::hash(&self.0);
        write!(f, "{} bytes, {}", self.0.len(), &h.to_hex()[..16])
    }
}

/// [`same`] of bytes, saying first where they differ.
fn same_bytes(what: &str, results: &[(Host, Vec<u8>)]) -> Option<Vec<u8>> {
    if let [(_, a), (_, b), ..] = results
        && let Some(i) = a.iter().zip(b).position(|(x, y)| x != y)
    {
        eprintln!(
            "{what}: first difference at byte {i}: {:?} against {:?}",
            &a[i..(i + 16).min(a.len())],
            &b[i..(i + 16).min(b.len())]
        );
    }
    let wrapped: Vec<(Host, Bytes)> = results
        .iter()
        .map(|(h, b)| (*h, Bytes(b.clone())))
        .collect();
    same(what, &wrapped).map(|b| b.0)
}

/// A texture's description.
fn tex(
    dimension: D3D12_RESOURCE_DIMENSION,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: width,
        Height: height,
        DepthOrArraySize: depth,
        MipLevels: mips,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    }
}

const T1: D3D12_RESOURCE_DIMENSION = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
const T2: D3D12_RESOURCE_DIMENSION = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
const T3: D3D12_RESOURCE_DIMENSION = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
const NONE: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_NONE;
const RT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
const DS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

/// A committed texture in the card's memory, in `state`.
fn texture(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<D3D12_CLEAR_VALUE>,
) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            clear.as_ref().map(|c| c as *const _),
            &mut made,
        )
    }
    .unwrap_or_else(|e| panic!("a texture of format {}: {e}", desc.Format.0));
    made.expect("a texture")
}

/// Every subresource's footprint, rows and row bytes, and the total.
struct Footprints {
    placed: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    row_bytes: Vec<u64>,
    total: u64,
}

fn subresources(desc: &D3D12_RESOURCE_DESC) -> u32 {
    let mips = u32::from(desc.MipLevels);
    let layers = if desc.Dimension == T3 {
        1
    } else {
        u32::from(desc.DepthOrArraySize)
    };
    let planes = match desc.Format.0 {
        19..=22 | 44..=47 => 2,
        _ => 1,
    };
    mips * layers * planes
}

fn footprints(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Footprints {
    let n = subresources(desc) as usize;
    let mut f = Footprints {
        placed: vec![Default::default(); n],
        rows: vec![0; n],
        row_bytes: vec![0; n],
        total: 0,
    };
    // SAFETY: arrays of `n` entries.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            n as u32,
            0,
            Some(f.placed.as_mut_ptr()),
            Some(f.rows.as_mut_ptr()),
            Some(f.row_bytes.as_mut_ptr()),
            Some(&mut f.total),
        )
    };
    f
}

/// A copy location of a subresource.
fn at_sub(r: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: sub,
        },
    }
}

/// A copy location of a footprint in a buffer.
fn at_footprint(
    r: &ID3D12Resource,
    fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: fp,
        },
    }
}

/// Lets go of a location's reference.
fn drop_location(mut l: D3D12_TEXTURE_COPY_LOCATION) {
    // SAFETY: the reference the location was made with.
    unsafe { ManuallyDrop::drop(&mut l.pResource) };
}

fn copy_region(
    list: &ID3D12GraphicsCommandList,
    dst: D3D12_TEXTURE_COPY_LOCATION,
    at: (u32, u32, u32),
    src: D3D12_TEXTURE_COPY_LOCATION,
    region: Option<D3D12_BOX>,
) {
    // SAFETY: live resources in the states the copy wants.
    unsafe {
        list.CopyTextureRegion(
            &dst,
            at.0,
            at.1,
            at.2,
            &src,
            region.as_ref().map(|b| b as *const _),
        )
    };
    drop_location(dst);
    drop_location(src);
}

/// A legacy transition of `sub` of `r`.
fn transition(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    sub: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        ..Default::default()
    };
    b.Anonymous.Transition = ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: ManuallyDrop::new(Some(r.clone())),
        Subresource: sub,
        StateBefore: before,
        StateAfter: after,
    });
    // SAFETY: a live resource in `before`.
    unsafe {
        list.ResourceBarrier(&[b.clone()]);
        let mut t = ManuallyDrop::into_inner(b.Anonymous.Transition);
        ManuallyDrop::drop(&mut t.pResource);
    }
}

/// An enhanced texture barrier of all of `r`.
#[allow(clippy::too_many_arguments)]
fn texture_barrier(
    list: &ID3D12GraphicsCommandList,
    r: &ID3D12Resource,
    sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
    access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
    layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT),
) {
    let list7: ID3D12GraphicsCommandList7 = list.cast().expect("ID3D12GraphicsCommandList7");
    let mut b = [D3D12_TEXTURE_BARRIER {
        SyncBefore: sync.0,
        SyncAfter: sync.1,
        AccessBefore: access.0,
        AccessAfter: access.1,
        LayoutBefore: layout.0,
        LayoutAfter: layout.1,
        pResource: ManuallyDrop::new(Some(r.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 0xffff_ffff,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }];
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: b.as_ptr(),
        },
    };
    // SAFETY: a live texture in the layout before.
    unsafe {
        list7.Barrier(&[group]);
        ManuallyDrop::drop(&mut b[0].pResource);
    }
}

/// Records with `body` on a direct list, runs it and waits.
fn run_list(device: &ID3D12Device, body: impl FnOnce(&ID3D12GraphicsCommandList)) {
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    body(&l);
    submit(&q, &l, &f, 1);
    wait(&f, 1);
}

/// What a subresource's bytes are made of in a test: depth planes hold
/// what a depth texture keeps (floats in [0, 1], 24-bit integers),
/// everything else any bits.
fn fill(format: DXGI_FORMAT, plane: u32, n: usize, seed: u8) -> Vec<u8> {
    let p = pattern(n, seed);
    match (format.0, plane) {
        // D32_FLOAT, R32_TYPELESS as depth, the depth plane of D32S8.
        (39 | 40 | 19..=22, 0) => p
            .chunks(4)
            .flat_map(|c| {
                let v = u32::from_le_bytes([c[0], c.get(1).copied().unwrap_or(0), 0, 0]);
                (v as f32 / 65535.0).to_le_bytes()
            })
            .take(n)
            .collect(),
        // The depth plane of D24S8: 24 bits, the top byte 0.
        (44..=47, 0) => p
            .chunks(4)
            .flat_map(|c| [c[0], c[1 % c.len()], c[2 % c.len()], 0])
            .take(n)
            .collect(),
        _ => p,
    }
}

/// Uploads `data` (in footprint order) into every subresource of `t`,
/// in `COPY_DEST`, and reads every subresource back after it moves to
/// `COPY_SOURCE`: the bytes of each row, in order.
fn round_trip(device: &ID3D12Device, t: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Vec<u8> {
    let f = footprints(device, desc);
    let n = f.placed.len();
    let mut data = vec![0u8; f.total as usize];
    for i in 0..n {
        let plane = i as u32
            / (subresources(desc)
                / if matches!(desc.Format.0, 19..=22 | 44..=47) {
                    2
                } else {
                    1
                });
        let fp = f.placed[i];
        let fmt = fp.Footprint.Format;
        let _ = fmt;
        for z in 0..fp.Footprint.Depth as usize {
            for r in 0..f.rows[i] as usize {
                let at = fp.Offset as usize
                    + (z * f.rows[i] as usize + r) * fp.Footprint.RowPitch as usize;
                let row = fill(
                    desc.Format,
                    plane,
                    f.row_bytes[i] as usize,
                    (i * 31 + z * 7 + r) as u8,
                );
                data[at..at + row.len()].copy_from_slice(&row);
            }
        }
    }
    let up = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        f.total,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    write(&up, 0, &data);
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        f.total,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    run_list(device, |l| {
        for i in 0..n {
            copy_region(
                l,
                at_sub(t, i as u32),
                (0, 0, 0),
                at_footprint(&up, f.placed[i]),
                None,
            );
        }
        transition(
            l,
            t,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        for i in 0..n {
            copy_region(
                l,
                at_footprint(&back, f.placed[i]),
                (0, 0, 0),
                at_sub(t, i as u32),
                None,
            );
        }
    });
    let got = read(&back, 0, f.total as usize);
    let mut rows_got = Vec::new();
    for i in 0..n {
        let fp = f.placed[i];
        for z in 0..fp.Footprint.Depth as usize {
            for r in 0..f.rows[i] as usize {
                let at = fp.Offset as usize
                    + (z * f.rows[i] as usize + r) * fp.Footprint.RowPitch as usize;
                let len = f.row_bytes[i] as usize;
                assert_eq!(
                    &got[at..at + len],
                    &data[at..at + len],
                    "format {}: subresource {i}, slice {z}, row {r} came back otherwise",
                    desc.Format.0
                );
                rows_got.extend_from_slice(&got[at..at + len]);
            }
        }
    }
    rows_got
}

#[test]
fn every_kind_of_texture_uploaded_and_read_back_comes_back_the_same() {
    let cases = [
        tex(T2, 67, 33, 1, 3, DXGI_FORMAT_R8G8B8A8_UNORM, NONE),
        tex(T2, 64, 64, 3, 2, DXGI_FORMAT_R16G16B16A16_FLOAT, NONE),
        tex(T2, 64, 64, 1, 7, DXGI_FORMAT_BC1_UNORM, NONE),
        tex(T2, 36, 20, 2, 3, DXGI_FORMAT_BC7_UNORM_SRGB, NONE),
        tex(T2, 32, 32, 1, 1, DXGI_FORMAT_BC5_SNORM, NONE),
        tex(T1, 100, 1, 4, 2, DXGI_FORMAT_R32_FLOAT, NONE),
        tex(T3, 16, 8, 4, 2, DXGI_FORMAT_R8_UNORM, NONE),
        tex(T2, 32, 32, 6, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE),
        tex(T2, 32, 32, 12, 2, DXGI_FORMAT_B8G8R8A8_UNORM, NONE),
        tex(T2, 40, 24, 1, 1, DXGI_FORMAT_R10G10B10A2_UNORM, NONE),
        tex(T2, 17, 9, 1, 1, DXGI_FORMAT_R32G32B32A32_UINT, NONE),
        tex(T2, 33, 18, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, NONE),
        tex(T2, 33, 18, 1, 1, DXGI_FORMAT_R11G11B10_FLOAT, RT),
        tex(T2, 48, 30, 1, 1, DXGI_FORMAT_D32_FLOAT, DS),
        tex(T2, 48, 30, 2, 1, DXGI_FORMAT_R32_TYPELESS, DS),
        tex(T2, 48, 30, 1, 1, DXGI_FORMAT_D16_UNORM, DS),
        tex(T2, 48, 30, 1, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, DS),
        tex(T2, 48, 30, 1, 1, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DS),
    ];
    for desc in cases {
        let results = run(|_, device| {
            let t = texture(device, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None);
            round_trip(device, &t, &desc).len()
        });
        same(&format!("format {} round trip", desc.Format.0), &results);
    }
}

/// The bytes of a 2D RGBA8 texture of `w` by `h` after `record` ran on
/// it (in `COPY_DEST` before, left in `COPY_SOURCE` or as `record` says).
fn rgba_after(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<D3D12_CLEAR_VALUE>,
    record: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12Resource),
) -> Vec<u8> {
    let t = texture(device, desc, state, clear);
    let f = footprints(device, desc);
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        f.total,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    run_list(device, |l| {
        record(l, &t);
        for i in 0..f.placed.len() {
            copy_region(
                l,
                at_footprint(&back, f.placed[i]),
                (0, 0, 0),
                at_sub(&t, i as u32),
                None,
            );
        }
    });
    let got = read(&back, 0, f.total as usize);
    let mut out = Vec::new();
    for i in 0..f.placed.len() {
        let fp = f.placed[i];
        for r in 0..f.rows[i] as usize {
            let at = fp.Offset as usize + r * fp.Footprint.RowPitch as usize;
            out.extend_from_slice(&got[at..at + f.row_bytes[i] as usize]);
        }
    }
    out
}

#[test]
fn a_box_copied_between_textures_lands_where_d3d12_puts_it() {
    let desc = tex(T2, 64, 48, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE);
    let results = run(|_, device| {
        let src = texture(device, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None);
        round_trip(device, &src, &desc);
        let f = footprints(device, &desc);
        let zeros = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            f.total,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        rgba_after(
            device,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            |l, dst| {
                copy_region(
                    l,
                    at_sub(dst, 0),
                    (0, 0, 0),
                    at_footprint(&zeros, f.placed[0]),
                    None,
                );
                let b = D3D12_BOX {
                    left: 5,
                    top: 7,
                    front: 0,
                    right: 37,
                    bottom: 29,
                    back: 1,
                };
                copy_region(l, at_sub(dst, 0), (10, 3, 0), at_sub(&src, 0), Some(b));
                // Past the edge: clamped by neither side, so inside both.
                let b2 = D3D12_BOX {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: 8,
                    bottom: 8,
                    back: 1,
                };
                copy_region(l, at_sub(dst, 0), (56, 40, 0), at_sub(&src, 0), Some(b2));
                transition(
                    l,
                    dst,
                    0,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        )
    });
    same_bytes("a box copied", &results);
}

/// A render target view heap with one view of `t`, and a depth-stencil
/// one.
fn view_heap(
    device: &ID3D12Device,
    ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    n: u32,
) -> ID3D12DescriptorHeap {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: n,
            ..Default::default()
        })
    }
    .expect("a descriptor heap")
}

#[test]
fn clears_of_targets_with_and_without_rects_read_back_the_same() {
    let rgba = tex(T2, 32, 32, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, RT);
    let colours = run(|_, device| {
        let rtvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
        rgba_after(
            device,
            &rgba,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
            |l, t| {
                // SAFETY: a live texture and heap.
                unsafe {
                    let h = rtvs.GetCPUDescriptorHandleForHeapStart();
                    device.CreateRenderTargetView(t, None, h);
                    l.ClearRenderTargetView(h, &[0.25, 0.5, 0.75, 1.0], None);
                    let rects = [
                        RECT {
                            left: 4,
                            top: 4,
                            right: 12,
                            bottom: 20,
                        },
                        RECT {
                            left: 30,
                            top: 30,
                            right: 40,
                            bottom: 40,
                        },
                    ];
                    l.ClearRenderTargetView(h, &[1.0, 0.0, 0.0, 0.5], Some(&rects));
                }
                transition(
                    l,
                    t,
                    0,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        )
    });
    let c = same_bytes("colour clears", &colours);
    if let Some(c) = c {
        assert_eq!(&c[..4], &[64, 128, 191, 255]);
    }
    let d32 = tex(T2, 24, 16, 1, 1, DXGI_FORMAT_D32_FLOAT, DS);
    let depths = run(|_, device| {
        let dsvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
        rgba_after(
            device,
            &d32,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            |l, t| {
                // SAFETY: a live texture and heap.
                unsafe {
                    let h = dsvs.GetCPUDescriptorHandleForHeapStart();
                    device.CreateDepthStencilView(t, None, h);
                    l.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None);
                    let rect = [RECT {
                        left: 2,
                        top: 3,
                        right: 9,
                        bottom: 11,
                    }];
                    l.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH, 0.75, 0, Some(&rect));
                }
                transition(
                    l,
                    t,
                    0,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        )
    });
    same_bytes("depth clears", &depths);
    // The stencil plane of a depth-stencil texture.
    let d24 = tex(T2, 24, 16, 1, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, DS);
    let stencils = run(|_, device| {
        let dsvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
        let all = rgba_after(
            device,
            &d24,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            |l, t| {
                // SAFETY: a live texture and heap.
                unsafe {
                    let h = dsvs.GetCPUDescriptorHandleForHeapStart();
                    device.CreateDepthStencilView(t, None, h);
                    l.ClearDepthStencilView(
                        h,
                        D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                        1.0,
                        7,
                        None,
                    );
                    let rect = [RECT {
                        left: 0,
                        top: 0,
                        right: 5,
                        bottom: 5,
                    }];
                    l.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_STENCIL, 0.0, 200, Some(&rect));
                }
                transition(
                    l,
                    t,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        );
        // The depth plane (24-bit integers) then the stencil plane.
        all
    });
    let both = same_bytes("depth and stencil clears", &stencils);
    if let Some(b) = both {
        // Depth 1.0 is all ones in 24 bits; the stencil rect is 200.
        assert_eq!(&b[..4], &[0xff, 0xff, 0xff, 0]);
        assert_eq!(b[24 * 16 * 4], 200);
        assert_eq!(b[24 * 16 * 4 + 23], 7);
    }
}

/// A multisampled 2D texture's description.
fn msaa(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, samples: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: samples,
            Quality: 0,
        },
        ..tex(T2, 16, 16, 1, 1, format, flags)
    }
}

#[test]
fn resolves_of_multisampled_colour_and_depth_read_back_the_same() {
    let colour = run(|_, device| {
        let rtvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
        let ms = texture(
            device,
            &msaa(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 4),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        );
        let one = tex(T2, 16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE);
        rgba_after(
            device,
            &one,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            None,
            |l, t| {
                // SAFETY: live textures and heap.
                unsafe {
                    let h = rtvs.GetCPUDescriptorHandleForHeapStart();
                    device.CreateRenderTargetView(&ms, None, h);
                    l.ClearRenderTargetView(h, &[0.2, 0.4, 0.6, 0.8], None);
                    let rect = [RECT {
                        left: 3,
                        top: 3,
                        right: 9,
                        bottom: 7,
                    }];
                    l.ClearRenderTargetView(h, &[1.0, 1.0, 0.0, 1.0], Some(&rect));
                }
                transition(
                    l,
                    &ms,
                    0,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
                );
                // SAFETY: as above, in the resolve states.
                unsafe { l.ResolveSubresource(t, 0, &ms, 0, DXGI_FORMAT_R8G8B8A8_UNORM) };
                transition(
                    l,
                    t,
                    0,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        )
    });
    same_bytes("a colour resolve", &colour);
    let region = run(|_, device| {
        let rtvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
        let ms = texture(
            device,
            &msaa(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 4),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        );
        let one = tex(T2, 16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE);
        let f = footprints(device, &one);
        let zeros = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            f.total,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        rgba_after(
            device,
            &one,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            |l, t| {
                copy_region(
                    l,
                    at_sub(t, 0),
                    (0, 0, 0),
                    at_footprint(&zeros, f.placed[0]),
                    None,
                );
                transition(
                    l,
                    t,
                    0,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                );
                // SAFETY: live textures and heap.
                unsafe {
                    let h = rtvs.GetCPUDescriptorHandleForHeapStart();
                    device.CreateRenderTargetView(&ms, None, h);
                    l.ClearRenderTargetView(h, &[0.0, 1.0, 0.0, 1.0], None);
                }
                transition(
                    l,
                    &ms,
                    0,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
                );
                let l1: ID3D12GraphicsCommandList1 = l.cast().expect("list 1");
                let rect = RECT {
                    left: 2,
                    top: 2,
                    right: 10,
                    bottom: 6,
                };
                // SAFETY: as above.
                unsafe {
                    l1.ResolveSubresourceRegion(
                        t,
                        0,
                        5,
                        8,
                        &ms,
                        0,
                        Some(&rect),
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        D3D12_RESOLVE_MODE_AVERAGE,
                    )
                };
                transition(
                    l,
                    t,
                    0,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        )
    });
    same_bytes("a colour resolve of a region", &region);
}

#[test]
fn a_texture_placed_in_a_heap_holds_what_is_uploaded_to_it() {
    let desc = tex(T2, 64, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE);
    let results = run(|_, device| {
        let mut h: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 1 << 20,
                    Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                },
                &mut h,
            )
        }
        .expect("a heap");
        let h = h.expect("a heap");
        // SAFETY: a plain query.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
        let mut out = Vec::new();
        for offset in [0, info.SizeInBytes.next_multiple_of(info.Alignment)] {
            let mut t: Option<ID3D12Resource> = None;
            // SAFETY: a live heap with room at `offset`.
            unsafe {
                device.CreatePlacedResource(
                    &h,
                    offset,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut t,
                )
            }
            .expect("a placed texture");
            out.push(round_trip(device, &t.expect("a placed texture"), &desc).len());
        }
        out
    });
    same("placed textures", &results);
}

#[test]
fn footprints_and_alignments_of_textures_match_the_runtime() {
    let descs = [
        tex(T2, 67, 33, 1, 0, DXGI_FORMAT_R8G8B8A8_UNORM, NONE),
        tex(T2, 1024, 512, 4, 3, DXGI_FORMAT_BC3_UNORM, NONE),
        tex(T2, 256, 256, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, RT),
        tex(T2, 600, 4, 1, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, DS),
        tex(T3, 64, 32, 16, 0, DXGI_FORMAT_R8_UNORM, NONE),
        tex(T1, 4096, 1, 8, 1, DXGI_FORMAT_R32_FLOAT, NONE),
        msaa(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 4),
        D3D12_RESOURCE_DESC {
            Alignment: 4096,
            ..tex(T2, 64, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, NONE)
        },
    ];
    let results = run(|_, device| {
        descs
            .iter()
            .map(|d| {
                let d = D3D12_RESOURCE_DESC {
                    MipLevels: if d.MipLevels == 0 {
                        let largest = d.Width.max(u64::from(d.Height));
                        (64 - largest.leading_zeros()) as u16
                    } else {
                        d.MipLevels
                    },
                    ..*d
                };
                let f = footprints(device, &d);
                // SAFETY: a plain query.
                let info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
                let fp: Vec<_> = f
                    .placed
                    .iter()
                    .zip(&f.rows)
                    .zip(&f.row_bytes)
                    .map(|((p, r), b)| {
                        (
                            p.Offset,
                            p.Footprint.Format.0,
                            p.Footprint.Width,
                            p.Footprint.Height,
                            p.Footprint.Depth,
                            p.Footprint.RowPitch,
                            *r,
                            *b,
                        )
                    })
                    .collect();
                assert!(info.SizeInBytes != u64::MAX && info.SizeInBytes > 0);
                (fp, f.total, info.Alignment)
            })
            .collect::<Vec<_>>()
    });
    same("footprints and alignments", &results);
}

#[test]
fn views_of_every_kind_are_made_without_complaint() {
    let results = run(|_, device| {
        let n = 32;
        // SAFETY: plain object creation.
        let views: ID3D12DescriptorHeap =
            view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, n);
        let visible: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4096,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a shader-visible heap");
        let samplers: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a sampler heap");
        let typeless = texture(
            device,
            &tex(
                T2,
                64,
                64,
                6,
                3,
                DXGI_FORMAT_R8G8B8A8_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_STATE_COMMON,
            None,
        );
        let depth = texture(
            device,
            &tex(T2, 32, 32, 1, 1, DXGI_FORMAT_R24G8_TYPELESS, DS),
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
        );
        let buffer = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            1 << 16,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: live resources; handles inside the heaps.
        unsafe {
            let inc = device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let start = views.GetCPUDescriptorHandleForHeapStart();
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + i * inc,
            };
            let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 1,
                MipLevels: 2,
                FirstArraySlice: 2,
                ArraySize: 3,
                ..Default::default()
            };
            device.CreateShaderResourceView(&typeless, Some(&srv), at(0));
            srv.Format = DXGI_FORMAT_R8G8B8A8_UINT;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            srv.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                MostDetailedMip: 0,
                MipLevels: u32::MAX,
                ResourceMinLODClamp: 0.0,
            };
            device.CreateShaderResourceView(&typeless, Some(&srv), at(1));
            let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            d.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            };
            device.CreateShaderResourceView(&depth, Some(&d), at(2));
            d.Format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
            d.Anonymous.Texture2D.PlaneSlice = 1;
            device.CreateShaderResourceView(&depth, Some(&d), at(3));
            let mut uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                ..Default::default()
            };
            uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                MipSlice: 2,
                FirstArraySlice: 0,
                ArraySize: 6,
                PlaneSlice: 0,
            };
            device.CreateUnorderedAccessView(&typeless, None, Some(&uav), at(4));
            // Buffers: raw, structured, typed; a constant buffer.
            let mut b = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            b.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: 4,
                NumElements: 1000,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            device.CreateShaderResourceView(&buffer, Some(&b), at(5));
            b.Format = DXGI_FORMAT_UNKNOWN;
            b.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: 3,
                NumElements: 100,
                StructureByteStride: 24,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            };
            device.CreateShaderResourceView(&buffer, Some(&b), at(6));
            b.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            b.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: 8,
                NumElements: 64,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            };
            device.CreateShaderResourceView(&buffer, Some(&b), at(7));
            device.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: buffer.GetGPUVirtualAddress() + 256,
                    SizeInBytes: 512,
                }),
                at(8),
            );
            // Null views.
            device.CreateShaderResourceView(None, Some(&srv), at(9));
            device.CreateShaderResourceView(None, Some(&b), at(10));
            device.CreateUnorderedAccessView(None, None, Some(&uav), at(11));
            device.CreateConstantBufferView(None, at(12));
            // Copied into the shader-visible heap, at an offset.
            let gpu = visible.GetCPUDescriptorHandleForHeapStart();
            device.CopyDescriptorsSimple(
                13,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: gpu.ptr + 100 * inc,
                },
                start,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            // Two ranges into one: slots 3..5 then 0..2 into 200..205.
            let dst = [D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + 200 * inc,
            }];
            let src = [at(3), at(0)];
            device.CopyDescriptors(
                1,
                dst.as_ptr(),
                Some([5u32].as_ptr()),
                2,
                src.as_ptr(),
                Some([3u32, 2].as_ptr()),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            // Samplers.
            let sinc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                as usize;
            let s0 = samplers.GetCPUDescriptorHandleForHeapStart();
            for (i, filter) in [
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_FILTER_ANISOTROPIC,
                D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR,
            ]
            .into_iter()
            .enumerate()
            {
                device.CreateSampler(
                    &D3D12_SAMPLER_DESC {
                        Filter: filter,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
                        MaxAnisotropy: 8,
                        ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                        BorderColor: [0.0, 0.0, 0.0, 1.0],
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    },
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: s0.ptr + i * sinc,
                    },
                );
            }
            // What both say of the heaps.
            let gs = visible.GetGPUDescriptorHandleForHeapStart().ptr;
            (
                gs != 0,
                visible.GetDesc().NumDescriptors,
                views.GetDesc().Flags.0,
            )
        }
    });
    same("views and heaps", &results);
}

#[test]
fn legacy_and_enhanced_barriers_on_one_texture_across_two_lists_run_in_either_order() {
    let desc = tex(T2, 32, 32, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM, RT);
    for order in [[0usize, 1], [1, 0]] {
        let results = run(|_, device| {
            let t = texture(device, &desc, D3D12_RESOURCE_STATE_COMMON, None);
            let f = footprints(device, &desc);
            let up: Vec<ID3D12Resource> = (0..2)
                .map(|i| {
                    let u = committed(
                        device,
                        D3D12_HEAP_TYPE_UPLOAD,
                        f.total,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                    );
                    write(&u, 0, &pattern(f.total as usize, 40 + i as u8));
                    u
                })
                .collect();
            let back: Vec<ID3D12Resource> = (0..2)
                .map(|_| {
                    committed(
                        device,
                        D3D12_HEAP_TYPE_READBACK,
                        f.total,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )
                })
                .collect();
            let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let fe = fence(device, 0);
            let (_a0, l0) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let (_a1, l1) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let rtvs = view_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
            // List 0, legacy: upload, then a target clear of mip 1, then
            // read back; COMMON at both ends.
            transition(
                &l0,
                &t,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            for i in 0..2 {
                copy_region(
                    &l0,
                    at_sub(&t, i),
                    (0, 0, 0),
                    at_footprint(&up[0], f.placed[i as usize]),
                    None,
                );
            }
            transition(
                &l0,
                &t,
                1,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            // SAFETY: a live texture and heap, mip 1 a target.
            unsafe {
                let h = rtvs.GetCPUDescriptorHandleForHeapStart();
                let mut v = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                v.Anonymous.Texture2D = D3D12_TEX2D_RTV {
                    MipSlice: 1,
                    PlaneSlice: 0,
                };
                device.CreateRenderTargetView(&t, Some(&v), h);
                l0.ClearRenderTargetView(h, &[0.0, 0.0, 1.0, 1.0], None);
            }
            transition(
                &l0,
                &t,
                1,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            transition(
                &l0,
                &t,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            for i in 0..2 {
                copy_region(
                    &l0,
                    at_footprint(&back[0], f.placed[i as usize]),
                    (0, 0, 0),
                    at_sub(&t, i),
                    None,
                );
            }
            transition(
                &l0,
                &t,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
            // List 1, enhanced: COMMON to COPY_DEST, upload, to
            // COPY_SOURCE, read back, to COMMON.
            texture_barrier(
                &l1,
                &t,
                // Not NONE: the other list may have used it in this call.
                (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY),
                (D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST),
                (D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_DEST),
            );
            for i in 0..2 {
                copy_region(
                    &l1,
                    at_sub(&t, i),
                    (0, 0, 0),
                    at_footprint(&up[1], f.placed[i as usize]),
                    None,
                );
            }
            texture_barrier(
                &l1,
                &t,
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY),
                (
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                ),
                (
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
            );
            for i in 0..2 {
                copy_region(
                    &l1,
                    at_footprint(&back[1], f.placed[i as usize]),
                    (0, 0, 0),
                    at_sub(&t, i),
                    None,
                );
            }
            texture_barrier(
                &l1,
                &t,
                // Not NONE after: the other list may use it in this call.
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL),
                (
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                ),
                (
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    D3D12_BARRIER_LAYOUT_COMMON,
                ),
            );
            let lists = [l0, l1];
            // SAFETY: closed lists of the queue's type.
            unsafe {
                for l in &lists {
                    l.Close().expect("closed");
                }
                let ordered: Vec<Option<ID3D12CommandList>> = order
                    .iter()
                    .map(|&i| Some(lists[i].cast().expect("a list")))
                    .collect();
                q.ExecuteCommandLists(&ordered);
                q.Signal(&fe, 1).expect("signalled");
            }
            wait(&fe, 1);
            let read_rows = |b: &ID3D12Resource| {
                let got = read(b, 0, f.total as usize);
                let mut out = Vec::new();
                for i in 0..2 {
                    let fp = f.placed[i];
                    for r in 0..f.rows[i] as usize {
                        let at = fp.Offset as usize + r * fp.Footprint.RowPitch as usize;
                        out.extend_from_slice(&got[at..at + f.row_bytes[i] as usize]);
                    }
                }
                out
            };
            let (a, b) = (read_rows(&back[0]), read_rows(&back[1]));
            // Mip 1 of list 0's was cleared blue.
            assert_eq!(&a[32 * 32 * 4..32 * 32 * 4 + 4], &[0, 0, 255, 255]);
            (Bytes(a), Bytes(b))
        });
        same(&format!("two lists in order {order:?}"), &results);
    }
}

#[test]
fn descriptors_copied_into_a_shader_visible_heap_are_the_bytes_written_there_directly() {
    use larp_vk::d3d12::descriptor::DescriptorHeap;
    on_vulkan_alone(|device| {
        let cpu = view_heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        // SAFETY: plain object creation.
        let gpu: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 64,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("a shader-visible heap");
        let ours = gpu
            .cast_object_ref::<DescriptorHeap>()
            .expect("a heap of this crate");
        let t = texture(
            &device,
            &tex(T2, 16, 16, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM, NONE),
            D3D12_RESOURCE_STATE_COMMON,
            None,
        );
        let b = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            4096,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: live resources; handles inside the heaps.
        unsafe {
            let inc = device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let c0 = cpu.GetCPUDescriptorHandleForHeapStart().ptr;
            let g0 = gpu.GetCPUDescriptorHandleForHeapStart().ptr;
            let at = |base: usize, i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + i * inc,
            };
            // Each view written into the CPU heap at i and the visible
            // heap at 40 + i directly; then copied to 10 + i.
            let write = |base: usize, i: usize| match i {
                0 => device.CreateShaderResourceView(&t, None, at(base, i)),
                1 => device.CreateConstantBufferView(
                    Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                        BufferLocation: b.GetGPUVirtualAddress() + 256,
                        SizeInBytes: 256,
                    }),
                    at(base, i),
                ),
                2 => {
                    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        ..Default::default()
                    };
                    d.Anonymous.Buffer = D3D12_BUFFER_SRV {
                        FirstElement: 16,
                        NumElements: 64,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    };
                    device.CreateShaderResourceView(&b, Some(&d), at(base, i))
                }
                _ => device.CreateConstantBufferView(None, at(base, i)),
            };
            for i in 0..4 {
                write(c0, i);
                write(g0 + 40 * inc, i);
            }
            device.CopyDescriptorsSimple(
                4,
                at(g0, 10),
                at(c0, 0),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            if ours.slot_bytes(10).is_none() {
                // Descriptor sets (no `VK_EXT_descriptor_buffer`, or the
                // classic path forced): no bytes to compare; the copies
                // are checked by what shaders read through them.
                eprintln!("skipped: the heap holds descriptor sets, not bytes");
                return;
            }
            for i in 0..4u32 {
                let copied = ours.slot_bytes(10 + i).expect("bytes");
                let direct = ours.slot_bytes(40 + i).expect("bytes");
                assert_eq!(
                    copied, direct,
                    "slot {i}: a copy differs from a direct write"
                );
                if i < 3 {
                    assert!(
                        copied.0.iter().any(|&x| x != 0),
                        "slot {i}: an empty descriptor"
                    );
                }
            }
            // Handles: slot i is i increments from the start, CPU and GPU.
            assert_eq!(
                ours.index_of(D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu.GetGPUDescriptorHandleForHeapStart().ptr + 13 * inc as u64
                }),
                Some(13)
            );
        }
    });
}

#[test]
fn a_texture_s_name_goes_to_its_image_views_made_before_and_after() {
    use d3d12_common::draws::{render_target, rtvs};
    use larp_vk::d3d12::resource::view_names;
    on_vulkan_alone(|device| {
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, (8, 8), 1);
        // A view made before the name takes it when it is given.
        let _before = rtvs(&device, &[&t]);
        let (_, made) = view_names(&t).expect("a texture of ours");
        assert!(made >= 1, "a render target view makes an image view");
        // SAFETY: a live resource and a null-terminated name.
        unsafe { t.SetName(windows_core::w!("shadow map")) }.expect("named");
        assert_eq!(view_names(&t).unwrap().0, "shadow map");
        // SAFETY: as above.
        unsafe { t.SetName(windows_core::w!("lights")) }.expect("named again");
        // One made after takes the name too, and the views are not counted
        // over again on each name (the list of names does not grow).
        let _after = rtvs(&device, &[&t]);
        let (name, n) = view_names(&t).unwrap();
        assert_eq!(name, "lights");
        assert_eq!(n, made, "the same view, from the image's cache");
    });
}

#[test]
fn barriers_on_a_3d_target_name_its_slices_alike_with_and_without_maintenance9() {
    on_vulkan_alone(|device| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: 8,
            Height: 8,
            DepthOrArraySize: 4,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut t: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateCommittedResource(
                &heap(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut t,
            )
        }
        .expect("a 3D render target");
        let t = t.expect("a texture");
        let (_alloc, l) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        d3d12_common::draws::barrier(
            &l,
            &t,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        d3d12_common::draws::barrier(
            &l,
            &t,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        d3d12_common::draws::execute(&device, &l);
        let warned: Vec<String> = larp_vk::instance::validation_warnings()
            .into_iter()
            .filter(|w| w.contains("maintenance9"))
            .collect();
        assert!(warned.is_empty(), "{warned:#?}");
    });
}

/// D3D12 copies between a texture made for depth and one made for colour
/// when both are of one typeless format (the title copies its
/// `R16_TYPELESS` shadow maps between the two that way). Vulkan copies
/// images of one aspect kind only, so these go through a buffer: every
/// texel must come out as it went in, whole and by subresource.
#[test]
fn copies_between_depth_and_colour_textures_of_one_format_keep_every_texel() {
    for (format, width, height, layers) in [
        (DXGI_FORMAT_R16_TYPELESS, 24, 16, 6),
        (DXGI_FORMAT_R32_TYPELESS, 20, 12, 1),
    ] {
        let colour = tex(T2, width, height, layers, 1, format, NONE);
        let depth = tex(T2, width, height, layers, 1, format, DS);
        let results = run(|_, device| {
            let src = texture(device, &colour, D3D12_RESOURCE_STATE_COPY_DEST, None);
            let sent = round_trip(device, &src, &colour);
            let d = texture(device, &depth, D3D12_RESOURCE_STATE_COPY_DEST, None);
            let got = rgba_after(
                device,
                &colour,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                |l, back| {
                    // SAFETY: an open list; both textures live and of one shape.
                    unsafe { l.CopyResource(&d, &src) };
                    transition(
                        l,
                        &d,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                    for i in 0..subresources(&colour) {
                        copy_region(l, at_sub(back, i), (0, 0, 0), at_sub(&d, i), None);
                    }
                    transition(
                        l,
                        back,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                },
            );
            assert!(
                got == sent,
                "format {}: colour to depth and back changed the texels",
                format.0
            );
            got
        });
        same_bytes(&format!("format {} through depth", format.0), &results);
    }
}

/// D3D12 copies the depth plane of a `D32_FLOAT_S8X24_UINT` texture into
/// an `R32_TYPELESS` texture made for depth (the title copies its depth
/// buffer that way every frame). Here they are `D32_SFLOAT_S8_UINT` and
/// `D32_SFLOAT`, depth images of two formats, which Vulkan does not copy
/// between (VUID-vkCmdCopyImage-srcImage-01548): the copy goes through a
/// buffer, and every depth value must come out as it went in.
#[test]
fn the_depth_plane_of_a_d32s8_texture_copies_into_an_r32_depth_texture() {
    let (width, height) = (40, 24);
    let source = tex(T2, width, height, 1, 1, DXGI_FORMAT_R32G8X24_TYPELESS, DS);
    let target = tex(T2, width, height, 1, 1, DXGI_FORMAT_R32_TYPELESS, DS);
    let results = run(|_, device| {
        let src = texture(device, &source, D3D12_RESOURCE_STATE_COPY_DEST, None);
        // The depth plane's rows come first, then the stencil plane's.
        let sent = round_trip(device, &src, &source);
        let got = rgba_after(
            device,
            &target,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            |l, d| {
                copy_region(l, at_sub(d, 0), (0, 0, 0), at_sub(&src, 0), None);
                transition(
                    l,
                    d,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            },
        );
        assert_eq!(got.len(), width as usize * height as usize * 4);
        assert!(
            got[..] == sent[..got.len()],
            "the depth plane changed on its way into the R32 texture"
        );
        got
    });
    same_bytes("depth plane into R32", &results);
}

/// `CopyResource` of a texture onto itself (the title's depth buffer, as
/// the layer forwards it in play) changes no texel. Vulkan forbids that
/// copy as such (source and destination overlapping, one subresource in
/// two layouts at once), so it records nothing. On Vulkan alone: D3D12's
/// debug layer refuses the call.
#[test]
fn a_texture_copied_onto_itself_keeps_every_texel() {
    let desc = tex(T2, 40, 24, 1, 1, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DS);
    on_vulkan_alone(|device| {
        let t = texture(&device, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None);
        let sent = round_trip(&device, &t, &desc);
        let f = footprints(&device, &desc);
        let back = committed(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            f.total,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        run_list(&device, |l| {
            // SAFETY: an open list; the texture is live.
            unsafe { l.CopyResource(&t, &t) };
            for i in 0..f.placed.len() {
                copy_region(
                    l,
                    at_footprint(&back, f.placed[i]),
                    (0, 0, 0),
                    at_sub(&t, i as u32),
                    None,
                );
            }
        });
        let got = read(&back, 0, f.total as usize);
        let mut rows = Vec::new();
        for i in 0..f.placed.len() {
            let fp = f.placed[i];
            for r in 0..f.rows[i] as usize {
                let at = fp.Offset as usize + r * fp.Footprint.RowPitch as usize;
                rows.extend_from_slice(&got[at..at + f.row_bytes[i] as usize]);
            }
        }
        assert!(rows == sent, "a copy onto itself changed the texture");
    });
}

/// Every subresource's rows of `t` (in `state`), read back after it moves
/// to `COPY_SOURCE`.
fn rows_of(
    device: &ID3D12Device,
    t: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Vec<u8> {
    let f = footprints(device, desc);
    let back = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        f.total,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    run_list(device, |l| {
        if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            transition(
                l,
                t,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
        }
        for i in 0..f.placed.len() {
            copy_region(
                l,
                at_footprint(&back, f.placed[i]),
                (0, 0, 0),
                at_sub(t, i as u32),
                None,
            );
        }
    });
    let got = read(&back, 0, f.total as usize);
    let mut out = Vec::new();
    for i in 0..f.placed.len() {
        let fp = f.placed[i];
        for z in 0..fp.Footprint.Depth as usize {
            for r in 0..f.rows[i] as usize {
                let at = fp.Offset as usize
                    + (z * f.rows[i] as usize + r) * fp.Footprint.RowPitch as usize;
                out.extend_from_slice(&got[at..at + f.row_bytes[i] as usize]);
            }
        }
    }
    out
}

/// The sizes of [`copies_through_a_buffer_in_one_list_keep_every_texel`]:
/// small ones and ones of more bytes than a copy stages at once (a
/// 1100x1000 plane of 4-byte texels is 4.2 MiB), larger after smaller
/// and smaller after larger, and an array of six layers whose whole is
/// larger but each layer not.
const THROUGH_SIZES: [(u64, u32, u16); 5] = [
    (24, 16, 1),
    (1100, 1000, 1),
    (40, 24, 1),
    (520, 400, 6),
    (1280, 1024, 1),
];

/// Copies through a buffer one after another in one list, as the title
/// records several a list every frame (colour into depth, depth into
/// colour, and the depth plane of a `D32_FLOAT_S8X24_UINT` texture into
/// an `R32_TYPELESS` depth texture): whatever buffer they go through, and
/// in however many pieces, every texel of each lands where it should.
fn copies_through_a_buffer_in_one_list(device: &ID3D12Device) -> Vec<u8> {
    let r32 = DXGI_FORMAT_R32_TYPELESS;
    let mut sent = Vec::new();
    let mut colours = Vec::new();
    let mut stencilled = Vec::new();
    for (w, h, layers) in THROUGH_SIZES {
        let d = tex(T2, w, h, layers, 1, r32, NONE);
        let t = texture(device, &d, D3D12_RESOURCE_STATE_COPY_DEST, None);
        sent.push(round_trip(device, &t, &d));
        colours.push((t, d));
        let d = tex(T2, w, h, 1, 1, DXGI_FORMAT_R32G8X24_TYPELESS, DS);
        let t = texture(device, &d, D3D12_RESOURCE_STATE_COPY_DEST, None);
        let rows = round_trip(device, &t, &d);
        // The depth plane's rows come first.
        sent.push(rows[..w as usize * h as usize * 4].to_vec());
        stencilled.push(t);
    }
    let made = |flags, layers| {
        THROUGH_SIZES
            .iter()
            .map(|&(w, h, n)| {
                let d = tex(T2, w, h, if layers { n } else { 1 }, 1, r32, flags);
                (texture(device, &d, D3D12_RESOURCE_STATE_COPY_DEST, None), d)
            })
            .collect::<Vec<_>>()
    };
    let depths = made(DS, true);
    let planes = made(DS, false);
    let backs = made(NONE, true);
    run_list(device, |l| {
        // Colour into depth, and the depth planes into R32 depth, in turns.
        for i in 0..THROUGH_SIZES.len() {
            // SAFETY: an open list; both textures live and of one shape.
            unsafe { l.CopyResource(&depths[i].0, &colours[i].0) };
            copy_region(
                l,
                at_sub(&planes[i].0, 0),
                (0, 0, 0),
                at_sub(&stencilled[i], 0),
                None,
            );
        }
        for (t, _) in &depths {
            transition(
                l,
                t,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
        }
        // Depth into colour, the other way round.
        for i in (0..THROUGH_SIZES.len()).rev() {
            // SAFETY: as above.
            unsafe { l.CopyResource(&backs[i].0, &depths[i].0) };
        }
    });
    let mut got = Vec::new();
    for i in 0..THROUGH_SIZES.len() {
        let back = rows_of(
            device,
            &backs[i].0,
            &backs[i].1,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        assert!(
            back == sent[2 * i],
            "copy {i}: colour to depth and back changed texels"
        );
        let plane = rows_of(
            device,
            &planes[i].0,
            &planes[i].1,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        assert!(
            plane == sent[2 * i + 1],
            "copy {i}: the depth plane changed on its way"
        );
        got.extend(back);
        got.extend(plane);
    }
    got
}

/// [`copies_through_a_buffer_in_one_list`], against D3D12.
#[test]
fn copies_through_a_buffer_in_one_list_keep_every_texel() {
    let results = run(|_, device| copies_through_a_buffer_in_one_list(device));
    same_bytes("copies through a buffer in one list", &results);
}

/// [`copies_through_a_buffer_in_one_list`] with the validation layer's
/// synchronization checks: the list's one scratch buffer, written and
/// read by band after band and copy after copy, is never written while an
/// earlier band or copy may still read or write it. On Vulkan alone.
#[test]
fn copies_through_a_buffer_in_one_list_have_no_hazard() {
    on_vulkan_alone_synced(|device| {
        copies_through_a_buffer_in_one_list(&device);
    });
}

/// A compressed texture made where another texture's memory was reads as
/// zeros, as a new committed texture does on D3D12: committed textures
/// share blocks of memory on the Vulkan host, a compressed format cannot
/// be cleared as an image, and the second texture here takes the piece
/// the first one filled and let go (a third keeps their block alive).
#[test]
fn a_compressed_texture_made_where_another_was_reads_as_zeros() {
    let desc = tex(T2, 256, 256, 1, 1, DXGI_FORMAT_BC1_UNORM, NONE);
    let results = run(|_, device| {
        let keeper = texture(device, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None);
        let first = texture(device, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None);
        round_trip(device, &first, &desc);
        drop(first);
        let second = texture(device, &desc, D3D12_RESOURCE_STATE_COPY_SOURCE, None);
        let f = footprints(device, &desc);
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            f.total,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        run_list(device, |l| {
            copy_region(
                l,
                at_footprint(&back, f.placed[0]),
                (0, 0, 0),
                at_sub(&second, 0),
                None,
            );
        });
        drop(keeper);
        let got = read(&back, 0, f.total as usize);
        let pitch = f.placed[0].Footprint.RowPitch as usize;
        (0..f.rows[0] as usize)
            .flat_map(|r| got[r * pitch..r * pitch + f.row_bytes[0] as usize].to_vec())
            .collect::<Vec<u8>>()
    });
    if let Some(bytes) = same_bytes("a new compressed texture on used memory", &results) {
        assert!(
            bytes.iter().all(|&b| b == 0),
            "{} of {} bytes are not zero",
            bytes.iter().filter(|&&b| b != 0).count(),
            bytes.len()
        );
    }
}
