//! The methods that return a structure return its address, as C++ calls
//! them (`larp_vk::d3d12::abi`): each through every interface each kind
//! of object answers for, on real D3D12 (which does, as this documents)
//! and on this crate's device; and `abi::METHODS`, the list the objects'
//! tables are made from, is every such method of every interface the
//! crate implements, as the `windows` crate's tables say.

mod d3d12_common;

use std::collections::{BTreeMap, BTreeSet};

use d3d12_common::rax::through_rax;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

/// What a run gives: the (interface, method) called, and the interfaces
/// it was called through, for each object.
type Calls = Vec<((&'static str, &'static str), Vec<&'static str>)>;

const ALL_DEVICES: [&str; 15] = [
    "ID3D12Device",
    "ID3D12Device1",
    "ID3D12Device2",
    "ID3D12Device3",
    "ID3D12Device4",
    "ID3D12Device5",
    "ID3D12Device6",
    "ID3D12Device7",
    "ID3D12Device8",
    "ID3D12Device9",
    "ID3D12Device10",
    "ID3D12Device11",
    "ID3D12Device12",
    "ID3D12Device13",
    "ID3D12Device14",
];

fn texture(dimension: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, depth: u16) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: w,
        Height: h,
        DepthOrArraySize: depth,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

fn desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        ..Default::default()
    }
}

/// `GetDesc` and `GetDesc1` of a resource, through each of its
/// interfaces.
fn resource(calls: &mut Calls, r: &ID3D12Resource) {
    let through = through_rax!(
        r, ID3D12Resource::GetDesc -> D3D12_RESOURCE_DESC, (),
        [ID3D12Resource, ID3D12Resource1, ID3D12Resource2],
        |o| o.GetDesc()
    );
    calls.push((("ID3D12Resource", "GetDesc"), through));
    if let Ok(r2) = r.cast::<ID3D12Resource2>() {
        let through = through_rax!(
            r2, ID3D12Resource2::GetDesc1 -> D3D12_RESOURCE_DESC1, (),
            [ID3D12Resource2],
            |o| o.GetDesc1()
        );
        calls.push((("ID3D12Resource2", "GetDesc1"), through));
    }
}

/// Every method that returns a structure, on every kind of object that
/// has one, made every way it can be.
fn every_call(host: Host, device: &ID3D12Device) -> Calls {
    let mut calls = Calls::new();
    let buffer = buffer_desc(64 * 1024, D3D12_RESOURCE_FLAG_NONE);
    let tex2d = texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1);
    let descs = [buffer, tex2d];
    let descs1 = [desc1(&buffer), desc1(&tex2d)];
    let mut infos = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];

    // The device.
    let through = through_rax!(
        device, ID3D12Device::GetResourceAllocationInfo -> D3D12_RESOURCE_ALLOCATION_INFO,
        (0 => u32, 2 => u32, descs.as_ptr() => *const D3D12_RESOURCE_DESC),
        [ID3D12Device, ID3D12Device1, ID3D12Device2, ID3D12Device3, ID3D12Device4,
         ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8, ID3D12Device9,
         ID3D12Device10, ID3D12Device11, ID3D12Device12, ID3D12Device13, ID3D12Device14],
        |o| o.GetResourceAllocationInfo(0, &descs)
    );
    calls.push((("ID3D12Device", "GetResourceAllocationInfo"), through));
    let through = through_rax!(
        device, ID3D12Device::GetCustomHeapProperties -> D3D12_HEAP_PROPERTIES,
        (0 => u32, D3D12_HEAP_TYPE_UPLOAD => D3D12_HEAP_TYPE),
        [ID3D12Device, ID3D12Device1, ID3D12Device2, ID3D12Device3, ID3D12Device4,
         ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8, ID3D12Device9,
         ID3D12Device10, ID3D12Device11, ID3D12Device12, ID3D12Device13, ID3D12Device14],
        |o| o.GetCustomHeapProperties(0, D3D12_HEAP_TYPE_UPLOAD)
    );
    calls.push((("ID3D12Device", "GetCustomHeapProperties"), through));
    let through = through_rax!(
        device, ID3D12Device::GetAdapterLuid -> windows::Win32::Foundation::LUID, (),
        [ID3D12Device, ID3D12Device1, ID3D12Device2, ID3D12Device3, ID3D12Device4,
         ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8, ID3D12Device9,
         ID3D12Device10, ID3D12Device11, ID3D12Device12, ID3D12Device13, ID3D12Device14],
        |o| o.GetAdapterLuid()
    );
    calls.push((("ID3D12Device", "GetAdapterLuid"), through));
    if let Ok(d4) = device.cast::<ID3D12Device4>() {
        let through = through_rax!(
            d4, ID3D12Device4::GetResourceAllocationInfo1 -> D3D12_RESOURCE_ALLOCATION_INFO,
            (0 => u32, 2 => u32, descs.as_ptr() => *const D3D12_RESOURCE_DESC,
             infos.as_mut_ptr() => *mut D3D12_RESOURCE_ALLOCATION_INFO1),
            [ID3D12Device4, ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8,
             ID3D12Device9, ID3D12Device10, ID3D12Device11, ID3D12Device12, ID3D12Device13,
             ID3D12Device14],
            |o| o.GetResourceAllocationInfo1(0, 2, descs.as_ptr(), None)
        );
        calls.push((("ID3D12Device4", "GetResourceAllocationInfo1"), through));
    }
    if let Ok(d8) = device.cast::<ID3D12Device8>() {
        let through = through_rax!(
            d8, ID3D12Device8::GetResourceAllocationInfo2 -> D3D12_RESOURCE_ALLOCATION_INFO,
            (0 => u32, 2 => u32, descs1.as_ptr() => *const D3D12_RESOURCE_DESC1,
             infos.as_mut_ptr() => *mut D3D12_RESOURCE_ALLOCATION_INFO1),
            [ID3D12Device8, ID3D12Device9, ID3D12Device10, ID3D12Device11, ID3D12Device12,
             ID3D12Device13, ID3D12Device14],
            |o| o.GetResourceAllocationInfo2(0, 2, descs1.as_ptr(), None)
        );
        calls.push((("ID3D12Device8", "GetResourceAllocationInfo2"), through));
    }
    if let Ok(d12) = device.cast::<ID3D12Device12>() {
        // Eight arguments: the last four on the stack.
        let through = through_rax!(
            d12, ID3D12Device12::GetResourceAllocationInfo3 -> D3D12_RESOURCE_ALLOCATION_INFO,
            (0 => u32, 2 => u32, descs1.as_ptr() => *const D3D12_RESOURCE_DESC1,
             std::ptr::null() => *const u32, std::ptr::null() => *const *const DXGI_FORMAT,
             infos.as_mut_ptr() => *mut D3D12_RESOURCE_ALLOCATION_INFO1),
            [ID3D12Device12, ID3D12Device13, ID3D12Device14],
            |o| o.GetResourceAllocationInfo3(0, 2, descs1.as_ptr(), None, None, None)
        );
        calls.push((("ID3D12Device12", "GetResourceAllocationInfo3"), through));
    }

    // Queues of each kind.
    for kind in [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    ] {
        let q = queue(device, kind);
        let through = through_rax!(
            q, ID3D12CommandQueue::GetDesc -> D3D12_COMMAND_QUEUE_DESC, (),
            [ID3D12CommandQueue],
            |o| o.GetDesc()
        );
        calls.push((("ID3D12CommandQueue", "GetDesc"), through));
    }

    // Heaps, and resources placed in them.
    let mut heaps = Vec::new();
    for flags in [
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    ] {
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 1 << 20,
                    Properties: d3d12_common::heap(D3D12_HEAP_TYPE_DEFAULT),
                    Flags: flags,
                    ..Default::default()
                },
                &mut heap,
            )
        }
        .expect("a heap");
        let heap = heap.expect("a heap");
        let through = through_rax!(
            heap, ID3D12Heap::GetDesc -> D3D12_HEAP_DESC, (),
            [ID3D12Heap, ID3D12Heap1],
            |o| o.GetDesc()
        );
        calls.push((("ID3D12Heap", "GetDesc"), through));
        heaps.push(heap);
    }
    for (heap, desc) in heaps.iter().zip([buffer, tex2d]) {
        let mut placed: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation, in a heap that takes it.
        unsafe {
            device.CreatePlacedResource(
                heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
        }
        .expect("a placed resource");
        resource(&mut calls, &placed.expect("a placed resource"));
    }

    // Committed resources of each dimension.
    for (kind, desc) in [
        (D3D12_HEAP_TYPE_UPLOAD, buffer),
        (D3D12_HEAP_TYPE_DEFAULT, buffer),
        (
            D3D12_HEAP_TYPE_DEFAULT,
            texture(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 256, 1, 4),
        ),
        (D3D12_HEAP_TYPE_DEFAULT, tex2d),
        (
            D3D12_HEAP_TYPE_DEFAULT,
            texture(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 16, 16, 4),
        ),
    ] {
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
            D3D12_RESOURCE_STATE_GENERIC_READ
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateCommittedResource(
                &d3d12_common::heap(kind),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
        }
        .expect("a committed resource");
        resource(&mut calls, &made.expect("a committed resource"));
    }

    // A reserved texture, where the device has them.
    let reserved = D3D12_RESOURCE_DESC {
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        ..texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 256, 256, 1)
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    match unsafe {
        device.CreateReservedResource(&reserved, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
    } {
        Ok(()) => resource(&mut calls, &made.expect("a reserved resource")),
        Err(e) => eprintln!("no reserved resource on {host:?}: {e}"),
    }

    // Descriptor heaps of each type, shader visible where they can be.
    for (kind, visible) in [
        (D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true),
        (D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, false),
        (D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, true),
        (D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, false),
        (D3D12_DESCRIPTOR_HEAP_TYPE_RTV, false),
        (D3D12_DESCRIPTOR_HEAP_TYPE_DSV, false),
    ] {
        // SAFETY: plain object creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: 16,
                Flags: if visible {
                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                } else {
                    D3D12_DESCRIPTOR_HEAP_FLAG_NONE
                },
                NodeMask: 0,
            })
        }
        .expect("a descriptor heap");
        let through = through_rax!(
            heap, ID3D12DescriptorHeap::GetDesc -> D3D12_DESCRIPTOR_HEAP_DESC, (),
            [ID3D12DescriptorHeap],
            |o| o.GetDesc()
        );
        calls.push((("ID3D12DescriptorHeap", "GetDesc"), through));
        let through = through_rax!(
            heap, ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart
                -> D3D12_CPU_DESCRIPTOR_HANDLE, (),
            [ID3D12DescriptorHeap],
            |o| o.GetCPUDescriptorHandleForHeapStart()
        );
        calls.push((
            ("ID3D12DescriptorHeap", "GetCPUDescriptorHandleForHeapStart"),
            through,
        ));
        // D3D12 says it is an error on a heap shaders do not see.
        if visible {
            let through = through_rax!(
                heap, ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart
                    -> D3D12_GPU_DESCRIPTOR_HANDLE, (),
                [ID3D12DescriptorHeap],
                |o| o.GetGPUDescriptorHandleForHeapStart()
            );
            calls.push((
                ("ID3D12DescriptorHeap", "GetGPUDescriptorHandleForHeapStart"),
                through,
            ));
        }
    }
    calls
}

#[test]
fn every_method_that_returns_a_structure_returns_its_address_through_every_interface() {
    let results = run(every_call);
    for (host, calls) in &results {
        let mut by_method: BTreeMap<_, BTreeSet<&str>> = BTreeMap::new();
        for (method, through) in calls {
            by_method.entry(*method).or_default().extend(through);
        }
        for ((interface, method), through) in &by_method {
            eprintln!("{host:?}: {interface}::{method} through {through:?}");
        }
        if *host != Host::Vulkan {
            continue;
        }
        // Ours answers for every interface of each object, and every
        // method of the list was called.
        let called: BTreeSet<_> = by_method.keys().copied().collect();
        let listed: BTreeSet<_> = larp_vk::d3d12::abi::METHODS.iter().copied().collect();
        assert_eq!(called, listed, "the methods called are not the list");
        for (method, through) in calls {
            let expected = match method.0 {
                "ID3D12Device" => &ALL_DEVICES[..],
                "ID3D12Device4" => &ALL_DEVICES[4..],
                "ID3D12Device8" => &ALL_DEVICES[8..],
                "ID3D12Device12" => &ALL_DEVICES[12..],
                "ID3D12Resource" => &["ID3D12Resource", "ID3D12Resource1", "ID3D12Resource2"][..],
                "ID3D12Heap" => &["ID3D12Heap", "ID3D12Heap1"][..],
                other => &[other][..],
            };
            assert_eq!(through, expected, "{method:?} is not answered for by all");
        }
    }
}

/// The pattern C++ uses and the allocator `larp-gpu` bundles
/// (`D3D12MemAlloc.cpp`, a helper returning `GetResourceAllocationInfo`'s
/// result by value) compiles to: the structure read through the address
/// the method returns, never through the one passed.
#[test]
fn an_allocation_info_read_through_the_address_returned_is_the_one_the_device_gives() {
    on_vulkan_alone(|device| {
        let desc = texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1024, 1024, 1);
        type Slot = unsafe extern "system" fn(
            *mut core::ffi::c_void,
            *mut D3D12_RESOURCE_ALLOCATION_INFO,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *const D3D12_RESOURCE_ALLOCATION_INFO;
        // SAFETY: the device's table and the slot's own arguments, as
        // C++ calls it.
        let read = unsafe {
            let slot: Slot = std::mem::transmute(device.vtable().GetResourceAllocationInfo);
            let mut room = std::mem::MaybeUninit::uninit();
            *slot(device.as_raw(), room.as_mut_ptr(), 0, 1, &desc)
        };
        // SAFETY: a live device.
        let want = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
        assert_eq!(
            (read.SizeInBytes, read.Alignment),
            (want.SizeInBytes, want.Alignment)
        );
        assert!(read.SizeInBytes >= 4 << 20);
    });
}

// ---------------------------------------------------------------------
// The list against the `windows` crate's tables.

/// The folder of the `windows` crate's source this crate is built with,
/// as `cargo metadata` says.
fn windows_source() -> std::path::PathBuf {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc)
        .arg("-vV")
        .output()
        .expect("rustc -vV");
    let version = String::from_utf8(version.stdout).expect("rustc version");
    let host = version
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("rustc host triple");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = std::process::Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--filter-platform",
            host,
            "--manifest-path",
        ])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .output()
        .expect("cargo metadata");
    assert!(
        out.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8(out.stdout).expect("cargo metadata's JSON");
    let package = json
        .find(r#""name":"windows","version":""#)
        .expect("the windows crate in cargo metadata");
    let key = r#""manifest_path":""#;
    let at = package + json[package..].find(key).expect("its manifest path") + key.len();
    let end = at + json[at..].find('"').expect("its manifest path's end");
    let manifest = json[at..end].replace(r"\\", r"\");
    std::path::Path::new(&manifest)
        .parent()
        .expect("the windows crate's folder")
        .join("src/Windows/Win32/Graphics")
}

/// Every `#[implement(..)]` interface in this crate's source.
fn implemented() -> BTreeSet<String> {
    fn walk(dir: &std::path::Path, out: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("the source folder") {
            let path = entry.expect("a source entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).expect("a source file");
                for line in text.lines() {
                    let line = line.trim();
                    if let Some(rest) = line.strip_prefix("#[implement(") {
                        let list = rest.trim_end_matches(")]");
                        // The interfaces, not the options (`Agile = false`).
                        out.extend(
                            list.split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.contains('=')),
                        );
                    }
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")),
        &mut out,
    );
    out
}

#[test]
fn the_list_is_every_method_returning_a_structure_of_every_interface_implemented() {
    let root = windows_source();
    let text: String = ["Direct3D12/mod.rs", "Dxgi/mod.rs", "Direct3D/mod.rs"]
        .iter()
        .map(|f| std::fs::read_to_string(root.join(f)).expect("a windows crate source file"))
        .collect();
    let implemented = implemented();
    assert!(implemented.contains("ID3D12Device14"), "{implemented:?}");

    // Each interface implemented, and those it derives from.
    let mut interfaces = BTreeSet::new();
    for name in &implemented {
        // An alias (`ID3DBlob` is `ID3D10Blob`) is its interface.
        let alias = format!("pub type {name} = ");
        let name = match text.find(&alias) {
            Some(at) => {
                let rest = &text[at + alias.len()..];
                rest[..rest.find(';').expect("an alias")].to_string()
            }
            None => name.clone(),
        };
        let key = format!("interface_hierarchy!({name},");
        let at = text
            .find(&key)
            .unwrap_or_else(|| panic!("{name}'s hierarchy in the windows crate"));
        let rest = &text[at + key.len() - 1..];
        let chain = &rest[..rest.find(')').expect("a hierarchy's end")];
        interfaces.insert(name.clone());
        interfaces.extend(
            chain
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.contains("IUnknown") && !s.contains("IInspectable"))
                .map(String::from),
        );
    }

    // The `windows` crate's methods of those that write a structure to a
    // hidden pointer after `this` and return nothing (the methods whose
    // C++ declaration returns a structure).
    let mut found = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("unsafe extern \"system\" fn ") else {
            continue;
        };
        let Some((method, rest)) = rest.split_once("<Identity: ") else {
            continue;
        };
        let Some((interface, rest)) = rest.split_once("_Impl, const OFFSET: isize>(") else {
            continue;
        };
        let returns_nothing = rest.ends_with(") {");
        if returns_nothing && rest.contains("result__: *mut ") && interfaces.contains(interface) {
            found.insert((interface.to_string(), method.to_string()));
        }
    }
    let listed: BTreeSet<_> = larp_vk::d3d12::abi::METHODS
        .iter()
        .map(|&(i, m)| (i.to_string(), m.to_string()))
        .collect();
    eprintln!("interfaces implemented: {interfaces:?}");
    eprintln!("methods returning a structure: {found:?}");
    assert!(!found.is_empty());
    assert_eq!(
        found, listed,
        "abi::METHODS is not every method that returns a structure"
    );
}
