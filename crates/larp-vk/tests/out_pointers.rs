//! What a method that fails leaves in its out-pointer, on D3D12 and on
//! D3D12 on Vulkan: each call made through the object's table as C++
//! makes it, the out-pointer set first to a value that is no object, and
//! the two hosts' answers compared (whether the call failed, and whether
//! the out-pointer was left null). The swap chain's methods are in
//! `swapchain.rs`.
//!
//! D3D12's side runs without its debug layer (the calls are wrong on
//! purpose, and the layer would report them), on a device of its own:
//! this file is a process of its own, and nothing in it turns the layer
//! on.

mod d3d12_common;

use core::ffi::c_void;

use d3d12_common::*;
use windows::Win32::Foundation::{HANDLE, LUID};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows_core::{GUID, IUnknown, Interface};

/// What no out-pointer is ever left holding by a call.
const SET: *mut c_void = 0x10 as *mut c_void;

/// A D3D12 device without the debug layer, on the adapter of `luid`.
fn reference(luid: LUID) -> Option<ID3D12Device> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid).ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        device
    }
}

/// Runs `body` on a D3D12 device and on ours, as `run` does but on
/// [`reference`]'s device.
fn both<R>(body: impl Fn(Host, &ID3D12Device) -> R) -> Vec<(Host, R)> {
    let mut out = Vec::new();
    on_vulkan_alone(|device| {
        // SAFETY: a live device.
        let luid = unsafe { device.GetAdapterLuid() };
        if let Some(real) = reference(luid) {
            out.push((Host::D3d12, body(Host::D3d12, &real)));
        }
        out.push((Host::Vulkan, body(Host::Vulkan, &device)));
    });
    out
}

/// A call's answer: whether it failed, and whether the out-pointer was
/// left null (an object it handed out released).
fn answer(hr: windows_core::HRESULT, out: *mut c_void) -> (bool, bool) {
    if hr.is_ok() && !out.is_null() && out != SET {
        // SAFETY: the reference the call handed out.
        drop(unsafe { IUnknown::from_raw(out) });
    }
    (hr.is_err(), out.is_null())
}

/// Every call made, by name: whether it failed and whether it left its
/// out-pointer null.
fn calls(device: &ID3D12Device) -> Vec<(&'static str, (bool, bool))> {
    let raw = device.as_raw();
    let d = device.vtable();
    let mut out = Vec::new();
    let mut call = |name, f: &mut dyn FnMut(*mut *mut c_void) -> windows_core::HRESULT| {
        let mut p = SET;
        let hr = f(&mut p);
        out.push((name, answer(hr, p)));
    };
    let iid_resource = ID3D12Resource::IID;
    // SAFETY: each call through the device's table with the arguments its
    // slot takes; the descriptions are wrong on purpose, never unsafe.
    unsafe {
        let empty = buffer_desc(0, D3D12_RESOURCE_FLAG_NONE);
        call("CreateCommittedResource of no bytes", &mut |p| {
            (d.CreateCommittedResource)(
                raw,
                &heap(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &empty,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &iid_resource,
                p,
            )
        });
        let iid = ID3D12Heap::IID;
        call("CreateHeap of no bytes", &mut |p| {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: 0,
                Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                ..Default::default()
            };
            (d.CreateHeap)(raw, &desc, &iid, p)
        });
        let iid = ID3D12DescriptorHeap::IID;
        call(
            "CreateDescriptorHeap of render targets shaders see",
            &mut |p| {
                let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                };
                (d.CreateDescriptorHeap)(raw, &desc, &iid, p)
            },
        );
        let iid = ID3D12CommandQueue::IID;
        call("CreateCommandQueue of no type", &mut |p| {
            let desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE(99),
                ..Default::default()
            };
            (d.CreateCommandQueue)(raw, &desc, &iid, p)
        });
        let iid = ID3D12CommandAllocator::IID;
        call("CreateCommandAllocator of no type", &mut |p| {
            (d.CreateCommandAllocator)(raw, D3D12_COMMAND_LIST_TYPE(99), &iid, p)
        });
        let (allocator, _l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let iid = ID3D12GraphicsCommandList::IID;
        call(
            "CreateCommandList of another type than its allocator",
            &mut |p| {
                (d.CreateCommandList)(
                    raw,
                    0,
                    D3D12_COMMAND_LIST_TYPE_COPY,
                    allocator.as_raw(),
                    std::ptr::null_mut(),
                    &iid,
                    p,
                )
            },
        );
        let iid = ID3D12PipelineState::IID;
        call("CreateGraphicsPipelineState of nothing", &mut |p| {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
            (d.CreateGraphicsPipelineState)(raw, &desc, &iid, p)
        });
        let buffers = {
            let mut h: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 1 << 16,
                        Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                        ..Default::default()
                    },
                    &mut h,
                )
                .expect("a heap");
            h.expect("a heap")
        };
        let buffer = buffer_desc(256, D3D12_RESOURCE_FLAG_NONE);
        call("CreatePlacedResource at an offset not aligned", &mut |p| {
            (d.CreatePlacedResource)(
                raw,
                buffers.as_raw(),
                1,
                &buffer,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &iid_resource,
                p,
            )
        });
        call("CreateReservedResource of no bytes", &mut |p| {
            (d.CreateReservedResource)(
                raw,
                &empty,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &iid_resource,
                p,
            )
        });
        let iid = ID3D12Fence::IID;
        call("CreateFence of unknown flags", &mut |p| {
            (d.CreateFence)(raw, 0, D3D12_FENCE_FLAGS(0x100), &iid, p)
        });
        if let Ok(d2) = device.cast::<ID3D12Device2>() {
            let iid = ID3D12PipelineState::IID;
            call("CreatePipelineState of an empty stream", &mut |p| {
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC::default();
                (d2.vtable().CreatePipelineState)(d2.as_raw(), &desc, &iid, p)
            });
        }
        if let Ok(d4) = device.cast::<ID3D12Device4>() {
            let v = d4.vtable();
            let iid = ID3D12GraphicsCommandList::IID;
            call("CreateCommandList1 of no type", &mut |p| {
                (v.CreateCommandList1)(
                    d4.as_raw(),
                    0,
                    D3D12_COMMAND_LIST_TYPE(99),
                    D3D12_COMMAND_LIST_FLAG_NONE,
                    &iid,
                    p,
                )
            });
            call("CreateCommittedResource1 of no bytes", &mut |p| {
                (v.CreateCommittedResource1)(
                    d4.as_raw(),
                    &heap(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &empty,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &iid_resource,
                    p,
                )
            });
            let iid = ID3D12Heap::IID;
            call("CreateHeap1 of no bytes", &mut |p| {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: 0,
                    Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                    ..Default::default()
                };
                (v.CreateHeap1)(d4.as_raw(), &desc, std::ptr::null_mut(), &iid, p)
            });
            call("CreateReservedResource1 of no bytes", &mut |p| {
                (v.CreateReservedResource1)(
                    d4.as_raw(),
                    &empty,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &iid_resource,
                    p,
                )
            });
        }
        let empty1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 0,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let buffer1 = D3D12_RESOURCE_DESC1 {
            Width: 256,
            ..empty1
        };
        if let Ok(d8) = device.cast::<ID3D12Device8>() {
            let v = d8.vtable();
            call("CreateCommittedResource2 of no bytes", &mut |p| {
                (v.CreateCommittedResource2)(
                    d8.as_raw(),
                    &heap(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &empty1,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &iid_resource,
                    p,
                )
            });
            call("CreatePlacedResource1 at an offset not aligned", &mut |p| {
                (v.CreatePlacedResource1)(
                    d8.as_raw(),
                    buffers.as_raw(),
                    1,
                    &buffer1,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &iid_resource,
                    p,
                )
            });
        }
        if let Ok(d9) = device.cast::<ID3D12Device9>() {
            let iid = ID3D12CommandQueue::IID;
            let creator = GUID::from_u128(0x6c61_7270_6372_6561_746f_7200_0000_0001);
            call("CreateCommandQueue1 of no type", &mut |p| {
                let desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE(99),
                    ..Default::default()
                };
                (d9.vtable().CreateCommandQueue1)(d9.as_raw(), &desc, &creator, &iid, p)
            });
        }
        if let Ok(d10) = device.cast::<ID3D12Device10>() {
            let v = d10.vtable();
            call("CreateCommittedResource3 of no bytes", &mut |p| {
                (v.CreateCommittedResource3)(
                    d10.as_raw(),
                    &heap(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &empty1,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &iid_resource,
                    p,
                )
            });
            call("CreatePlacedResource2 at an offset not aligned", &mut |p| {
                (v.CreatePlacedResource2)(
                    d10.as_raw(),
                    buffers.as_raw(),
                    1,
                    &buffer1,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    &iid_resource,
                    p,
                )
            });
            call("CreateReservedResource2 of no bytes", &mut |p| {
                (v.CreateReservedResource2)(
                    d10.as_raw(),
                    &empty,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &iid_resource,
                    p,
                )
            });
        }
        let iid = GUID::from_u128(0x6c61_7270_6e6f_7468_696e_6700_0000_0002);
        if let Ok(h1) = buffers.cast::<ID3D12Heap1>() {
            call(
                "GetProtectedResourceSession of a heap not protected",
                &mut |p| (h1.vtable().GetProtectedResourceSession)(h1.as_raw(), &iid, p),
            );
        }
        let iid = ID3D12RootSignature::IID;
        call("CreateRootSignature of no signature", &mut |p| {
            let junk = [0u8; 64];
            (d.CreateRootSignature)(raw, 0, junk.as_ptr().cast(), junk.len(), &iid, p)
        });
        let iid = ID3D12QueryHeap::IID;
        call("CreateQueryHeap of no queries", &mut |p| {
            let desc = D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 0,
                NodeMask: 0,
            };
            (d.CreateQueryHeap)(raw, &desc, &iid, p)
        });
        let iid = ID3D12PipelineState::IID;
        call("CreateComputePipelineState of no code", &mut |p| {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
            (d.CreateComputePipelineState)(raw, &desc, &iid, p)
        });
        let iid = ID3D12CommandSignature::IID;
        call("CreateCommandSignature of no arguments", &mut |p| {
            let desc = D3D12_COMMAND_SIGNATURE_DESC::default();
            (d.CreateCommandSignature)(raw, &desc, std::ptr::null_mut(), &iid, p)
        });
        let iid = ID3D12Fence::IID;
        call("OpenSharedHandle of no handle", &mut |p| {
            (d.OpenSharedHandle)(raw, HANDLE(0x1234 as *mut c_void), &iid, p)
        });
        let iid = GUID::from_u128(0x6c61_7270_6e6f_7468_696e_6700_0000_0001);
        call("GetDevice of no interface", &mut |p| {
            let fence = fence(device, 0);
            let f = fence.vtable();
            (f.base__.base__.GetDevice)(fence.as_raw(), &iid, p)
        });
        if let Ok(d1) = device.cast::<ID3D12Device1>() {
            let iid = ID3D12PipelineLibrary::IID;
            call("CreatePipelineLibrary of no library", &mut |p| {
                let junk = [1u8; 64];
                (d1.vtable().CreatePipelineLibrary)(
                    d1.as_raw(),
                    junk.as_ptr().cast(),
                    junk.len(),
                    &iid,
                    p,
                )
            });
        }
        let card = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_STATE_COMMON,
        );
        call("Map of a buffer in the card's memory", &mut |p| {
            (card.vtable().Map)(card.as_raw(), 0, std::ptr::null(), p)
        });
        call("CreateSharedHandle of an object not shared", &mut |p| {
            let mut handle = HANDLE(SET);
            let hr = (d.CreateSharedHandle)(
                raw,
                card.as_raw(),
                std::ptr::null(),
                0x1000_0000,
                windows_core::PCWSTR::null(),
                &mut handle,
            );
            *p = handle.0;
            hr
        });
    }
    out
}

#[test]
fn a_failed_call_leaves_its_out_pointer_as_d3d12_does() {
    let results = both(|_, device| calls(device));
    for (host, calls) in &results {
        for (name, (failed, nulled)) in calls {
            eprintln!("{host:?}: {name}: failed {failed}, out-pointer null {nulled}");
        }
    }
    same("what each call leaves", &results);
}
