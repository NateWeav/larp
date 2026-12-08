//! What the FidelityFX tests share (`crate::fsr`'s and `crate::fsrfg`'s):
//! AMD's runtime of each host from the SDK on this machine, a device of
//! each host made with what the runtime needs, a synthetic frame (a scene
//! that moves by a known shift each frame, its depth and motion vectors),
//! the textures' uploads and read-backs, and the measures the outputs are
//! held to.
//!
//! The runtime is found through `LARP_FSR_PATH`, else the SDK 2.4.0's
//! `signedbin` folder under the user's Documents; the devices through
//! larp-vk's differential harness (`crate::shaders::tests::d3d12_common`).
//! A test is skipped, said on stderr, where the runtime, the Vulkan
//! validation layer or a Vulkan device is missing; its D3D12 half alone
//! where no D3D12 device or `_dx12` runtime is there.

use std::path::PathBuf;
use std::sync::{MutexGuard, OnceLock};

use larp_vk::vendor::amd;
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

pub(crate) use crate::shaders::tests::d3d12_common::draws::{
    ReadBack, execute, texture, upload_bytes,
};
pub(crate) use crate::shaders::tests::d3d12_common::pipelines::transition;
pub(crate) use crate::shaders::tests::d3d12_common::{Host, d3d12_errors, list};
use crate::shaders::tests::d3d12_common::{d3d12, serial, vulkan_with};

use super::{Api, LOADER_DX12, LOADER_VK};

/// The folder of AMD's runtime: `LARP_FSR_PATH`, else the SDK's signed
/// binaries under Documents.
pub(crate) fn sdk_folder() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_FSR_PATH").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    let home = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(r"Documents\FidelityFX-SDK-v2.4.0\Kits\FidelityFX\signedbin")
}

/// AMD's runtime for `host`, loaded once (and kept: the process keeps the
/// module); `None` where its loader is not in [`sdk_folder`].
pub(crate) fn runtime(host: Host) -> Option<&'static Api> {
    static LOADED: [OnceLock<Option<&'static Api>>; 2] = [OnceLock::new(), OnceLock::new()];
    let (slot, name) = match host {
        Host::D3d12 => (0, LOADER_DX12),
        Host::Vulkan => (1, LOADER_VK),
    };
    *LOADED[slot].get_or_init(|| {
        let path = sdk_folder().join(name);
        if !path.is_file() {
            return None;
        }
        match super::open(&path.display().to_string()) {
            Ok(api) => Some(Box::leak(Box::new(api))),
            Err(why) => {
                eprintln!("{why}");
                None
            }
        }
    })
}

/// The devices a FidelityFX test runs on, D3D12's first, made with what
/// AMD's SDKs need of a Vulkan device ([`amd::all`]), one test at a time;
/// `None`, said on stderr, where the test cannot run.
pub(crate) struct Devices {
    pub list: Vec<(Host, ID3D12Device)>,
    _serial: MutexGuard<'static, ()>,
}

pub(crate) fn devices(what: &str) -> Option<Devices> {
    if runtime(Host::Vulkan).is_none() {
        eprintln!(
            "{what}: skipped: no {LOADER_VK} in {} (LARP_FSR_PATH)",
            sdk_folder().display()
        );
        return None;
    }
    if let Err(e) = larp_vk::Instance::new(true) {
        eprintln!("{what}: skipped: no Vulkan validation layer ({e:#})");
        return None;
    }
    let guard = serial();
    let Some(vulkan) = vulkan_with(&amd::all()) else {
        eprintln!("{what}: skipped: no Vulkan device");
        return None;
    };
    // SAFETY: a live device.
    let luid: LUID = unsafe { vulkan.GetAdapterLuid() };
    let mut list = Vec::new();
    match (runtime(Host::D3d12), d3d12(Some(luid))) {
        (Some(_), Some(device)) => {
            keep_driver(&device);
            list.push((Host::D3d12, device))
        }
        (None, _) => eprintln!(
            "{what}: its D3D12 half skipped: no {LOADER_DX12} in {}",
            sdk_folder().display()
        ),
        (_, None) => eprintln!("{what}: its D3D12 half skipped: no D3D12 device"),
    }
    list.push((Host::Vulkan, vulkan));
    Some(Devices {
        list,
        _serial: guard,
    })
}

/// Keeps the first D3D12 device the `_dx12` runtime runs on for the life of the process, as the runtime is kept. The
/// runtime keeps entry points of the card's D3D12 driver it first met (AMD's driver extensions), and D3D12 unloads the
/// driver when the process's last device goes: a later test, on a device of the driver loaded anew, would have the
/// runtime call into the unloaded one.
fn keep_driver(device: &ID3D12Device) {
    static KEPT: OnceLock<ID3D12Device> = OnceLock::new();
    KEPT.get_or_init(|| device.clone());
}

/// The Vulkan validation errors raised while `f` ran, those inside the
/// runtime's calls apart: (the layer's, the SDK's). Both are said on
/// stderr with their texts.
pub(crate) fn validated<R>(what: &str, f: impl FnOnce() -> R) -> (R, u64, u64) {
    let before = larp_vk::instance::validation_errors();
    let sdk_before = super::testing::sdk_errors();
    let out = f();
    let all = larp_vk::instance::validation_errors() - before;
    let sdk = super::testing::sdk_errors() - sdk_before;
    if all != 0 {
        eprintln!(
            "{what}: Vulkan validation: {} errors in the layer's own commands, {sdk} inside the SDK's calls:\n{}",
            all - sdk,
            larp_vk::instance::validation_messages().join("\n")
        );
    } else {
        eprintln!("{what}: Vulkan validation: no errors");
    }
    (out, all - sdk, sdk)
}

// ---------------------------------------------------------------------------------------------------------------------
// The synthetic frame.

/// The render size and the output size: the upscaler's inputs are half
/// the output's size each side.
pub(crate) const RENDER: (u32, u32) = (64, 64);
pub(crate) const OUTPUT: (u32, u32) = (128, 128);

/// The scene at a point of the output's pixel space (each side 0 to 128),
/// as 8-bit RGBA: a smooth field of colour under a hard-edged disc and
/// stripes, so an upscale has both gradients and edges to get right.
pub(crate) fn scene(u: f32, v: f32) -> [u8; 4] {
    let r = 0.5 + 0.4 * (u * 0.09).sin() * (v * 0.07).cos();
    let g = 0.5 + 0.4 * ((u + v) * 0.045).sin();
    let mut b = 0.25 + 0.2 * (v * 0.05).cos();
    let (du, dv) = (u - 64.0, v - 60.0);
    let disc = du * du + dv * dv < 26.0 * 26.0;
    if disc {
        b = 0.95;
    }
    let stripe = ((u + 2.0 * v) / 14.0).floor().rem_euclid(2.0) == 0.0;
    let k = if stripe && !disc { 0.6 } else { 1.0 };
    let q = |x: f32| ((x * k).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [q(r), q(g), q(b), 255]
}

/// The picture of `size` of the scene moved by `shift` output pixels, each
/// pixel sampled at its centre in the output's space.
pub(crate) fn picture(size: (u32, u32), shift: [f32; 2]) -> Vec<u8> {
    let scale = OUTPUT.0 as f32 / size.0 as f32;
    let mut out = Vec::with_capacity((size.0 * size.1 * 4) as usize);
    for y in 0..size.1 {
        for x in 0..size.0 {
            let u = (x as f32 + 0.5) * scale - shift[0];
            let v = (y as f32 + 0.5) * scale - shift[1];
            out.extend_from_slice(&scene(u, v));
        }
    }
    out
}

/// A plain bilinear upscale of an RGBA8 `from` picture to `to`, edges
/// clamped: what an upscaler is to do better than, or no worse.
pub(crate) fn bilinear(pixels: &[u8], from: (u32, u32), to: (u32, u32)) -> Vec<u8> {
    let at = |x: i64, y: i64, c: usize| {
        let x = x.clamp(0, from.0 as i64 - 1) as usize;
        let y = y.clamp(0, from.1 as i64 - 1) as usize;
        f32::from(pixels[(y * from.0 as usize + x) * 4 + c])
    };
    let mut out = Vec::with_capacity((to.0 * to.1 * 4) as usize);
    for y in 0..to.1 {
        for x in 0..to.0 {
            let sx = (x as f32 + 0.5) * from.0 as f32 / to.0 as f32 - 0.5;
            let sy = (y as f32 + 0.5) * from.1 as f32 / to.1 as f32 - 0.5;
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            for c in 0..4 {
                let top = at(x0, y0, c) * (1.0 - fx) + at(x0 + 1, y0, c) * fx;
                let bottom = at(x0, y0 + 1, c) * (1.0 - fx) + at(x0 + 1, y0 + 1, c) * fx;
                out.push((top * (1.0 - fy) + bottom * fy + 0.5) as u8);
            }
        }
    }
    out
}

/// The mean absolute difference of two RGBA8 pictures of `size`, over the
/// colour channels of the pixels at least `margin` from each edge, in 8-bit
/// levels.
pub(crate) fn mean_difference(a: &[u8], b: &[u8], size: (u32, u32), margin: u32) -> f64 {
    let (mut sum, mut n) = (0u64, 0u64);
    for y in margin..size.1 - margin {
        for x in margin..size.0 - margin {
            let i = ((y * size.0 + x) * 4) as usize;
            for c in 0..3 {
                sum += u64::from(a[i + c].abs_diff(b[i + c]));
                n += 1;
            }
        }
    }
    sum as f64 / n as f64
}

/// Motion vectors of `size`, every one `(x, y)` pixels, as `R16G16_FLOAT`.
pub(crate) fn vectors(size: (u32, u32), v: [f32; 2]) -> Vec<u8> {
    let (x, y) = (half(v[0]), half(v[1]));
    (0..size.0 * size.1)
        .flat_map(|_| [x.to_le_bytes(), y.to_le_bytes()].concat())
        .collect()
}

/// An `f32` of a small exact value (a multiple of 1/64 under 1024) as a
/// half float.
fn half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let sign = if v < 0.0 { 0x8000 } else { 0 };
    let a = v.abs();
    let e = a.log2().floor() as i32;
    let mantissa = ((a / 2f32.powi(e) - 1.0) * 1024.0).round() as u16;
    sign | (((e + 15) as u16) << 10) | mantissa
}

/// Copies `rows` (tight, `row_bytes` each) into subresource 0 of `t` (in
/// `COPY_DEST`), from an upload buffer the caller keeps until the list ran.
pub(crate) fn upload(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    t: &ID3D12Resource,
    rows: &[u8],
    row_bytes: usize,
) -> ID3D12Resource {
    // SAFETY: live objects; one subresource of a 2D texture.
    unsafe {
        let desc = t.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut count = 0u32;
        let mut total = 0u64;
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut fp),
            Some(&mut count),
            None,
            Some(&mut total),
        );
        let pitch = fp.Footprint.RowPitch as usize;
        let mut bytes = vec![0u8; total as usize];
        for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
            bytes[r * pitch..r * pitch + row_bytes].copy_from_slice(row);
        }
        let buffer = upload_bytes(device, &bytes);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(t.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: fp,
            },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
        drop(std::mem::ManuallyDrop::into_inner(src.pResource));
        buffer
    }
}

/// A depth texture of `size` (`R32_TYPELESS`, viewed as `D32_FLOAT` and
/// read as `R32_FLOAT`, as the title's are) cleared to `depth` on `list`,
/// and left in `NON_PIXEL_SHADER_RESOURCE`.
pub(crate) fn depth(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    size: (u32, u32),
    depth: f32,
) -> ID3D12Resource {
    let t = texture(
        device,
        DXGI_FORMAT_R32_TYPELESS,
        size,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let heap = crate::shaders::tests::d3d12_common::draws::cpu_heap(
        device,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
    );
    // SAFETY: live objects; the handle is the heap's first.
    unsafe {
        let h = heap.GetCPUDescriptorHandleForHeapStart();
        let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateDepthStencilView(&t, Some(&view), h);
        list.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH, depth, 0, None);
    }
    transition(
        list,
        &t,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    t
}

/// The D3D12 device a test of the `_dx12` runtime ran on is still there for the next ([`keep_driver`]): what the first
/// put on it, the next finds, so the driver the runtime met was never unloaded between them.
#[test]
fn the_d3d12_device_the_dx12_runtime_ran_on_outlives_its_test() {
    const WHAT: &str = "the device kept for the dx12 runtime";
    const MARK: windows_core::GUID = windows_core::GUID::from_u128(0x6c61_7270_6b65_7074_8000_0000_0000_0001);
    let d3d12_of = |devices: &Devices| devices.list.iter().find(|(h, _)| *h == Host::D3d12).map(|(_, d)| d.clone());
    let Some(first) = devices(WHAT) else { return };
    let Some(device) = d3d12_of(&first) else { return };
    let mark = 0x5eed_u32;
    // SAFETY: a live device; four bytes from a live value.
    unsafe { device.SetPrivateData(&MARK, 4, Some((&raw const mark).cast())) }.expect("private data set");
    drop(device);
    drop(first);
    let Some(second) = devices(WHAT) else { return };
    let device = d3d12_of(&second).expect("the D3D12 half, as the first time");
    let (mut read, mut size) = (0u32, 4u32);
    // SAFETY: a live device; `read` takes the four bytes `size` says.
    unsafe { device.GetPrivateData(&MARK, &mut size, Some((&raw mut read).cast())) }
        .expect("the mark the first test put");
    assert_eq!(read, mark);
}

#[test]
fn a_half_float_of_small_values_is_exact() {
    assert_eq!(half(1.0), 0x3C00);
    assert_eq!(half(-1.0), 0xBC00);
    assert_eq!(half(-4.0), 0xC400);
    assert_eq!(half(0.5), 0x3800);
    assert_eq!(half(0.0), 0);
}

#[test]
fn a_bilinear_upscale_of_a_flat_picture_is_flat() {
    let flat: Vec<u8> = (0..4 * 4).flat_map(|_| [10, 20, 30, 255]).collect();
    let up = bilinear(&flat, (4, 4), (8, 8));
    assert!(up.chunks_exact(4).all(|p| p == [10, 20, 30, 255]));
    assert_eq!(mean_difference(&up, &up, (8, 8), 1), 0.0);
}

#[test]
fn the_vulkan_host_looks_for_amds_vulkan_loader_and_names_a_dx12_only_folder() {
    let dir = std::env::temp_dir().join(format!("larp-ffx-loader-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let folder = dir.display().to_string();
    let err = super::vk_loader_in(&folder, true).expect_err("an empty folder");
    assert!(err.contains(LOADER_VK), "{err}");
    std::fs::write(dir.join(LOADER_DX12), b"").expect("written");
    let err =
        super::vk_loader_in(&format!("{folder}\\"), true).expect_err("the D3D12 runtime alone");
    assert!(
        err.contains(LOADER_DX12) && err.contains("no amd_fidelityfx_loader_vk.dll"),
        "{err}"
    );
    std::fs::write(dir.join(LOADER_VK), b"").expect("written");
    assert_eq!(
        super::vk_loader_in(&folder, true),
        Ok(format!(r"{folder}\{LOADER_VK}"))
    );
    let _ = std::fs::remove_dir_all(&dir);
    let err = super::library_path_vk(super::Library::Ditto).expect_err("DittoSR");
    assert!(err.contains("DittoSR has no Vulkan build"), "{err}");
}

#[test]
fn a_vulkan_image_is_described_by_a_typed_format_and_its_usage() {
    use larp_vk::ash::vk;
    let facts =
        |format, usage, view_formats: Vec<vk::Format>| larp_vk::vendor::interop::ImageFacts {
            image: vk::Image::null(),
            format,
            ty: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 64,
                height: 32,
                depth: 1,
            },
            mips: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            view_formats,
        };
    // A typeless colour texture is an image of a typed member: named so.
    let d = super::vk_description(&facts(
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        vec![vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB],
    ))
    .expect("described");
    assert_eq!(
        (d.kind, d.format, d.width, d.height, d.depth, d.mip_count),
        (2, 10, 64, 32, 1, 1)
    );
    assert_eq!(d.usage, super::USAGE_UAV, "storage usage is a UAV");
    // A depth image (D3D12's D24S8 stands as D32S8 on AMD): depth and
    // stencil usage, the 32-bit float format.
    let d = super::vk_description(&facts(
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageUsageFlags::SAMPLED,
        vec![],
    ))
    .expect("described");
    assert_eq!(
        (d.format, d.usage),
        (28, super::USAGE_DEPTH_TARGET | super::USAGE_STENCIL_TARGET)
    );
    // A format FidelityFX names none of: not described.
    assert!(
        super::vk_description(&facts(
            vk::Format::BC1_RGB_UNORM_BLOCK,
            vk::ImageUsageFlags::SAMPLED,
            vec![]
        ))
        .is_none()
    );
}

#[test]
fn the_vulkan_backend_description_has_the_headers_type_and_layout() {
    // `FFX_API_MAKE_BACKEND_SUB_ID(FFX_API_BACKEND_ID_VK, 0x03)`.
    assert_eq!(super::CREATE_BACKEND_VK, 0x0100_0000 | 0x03);
    // Header (16), then `VkDeviceContext`'s three handles.
    assert_eq!(std::mem::offset_of!(super::BackendVk, device), 16);
    assert_eq!(std::mem::size_of::<super::BackendVk>(), 40);
}
