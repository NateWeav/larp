//! The D3D12 objects the layer calls, on Vulkan.
//!
//! `larp-gpu` holds an `ID3D12Device` and calls it; here that device is a
//! COM object of this crate's, made by [`create_device`], and every object
//! it makes is one too. They are real COM objects with D3D12's tables of
//! methods (the `windows` crate's `#[implement]`), so code that calls
//! through a raw slot of a table, or C++ that takes an `ID3D12Device*`
//! (the bundled allocator), finds what it expects.
//!
//! **The objects.** One struct per D3D12 object, each answering
//! `QueryInterface` for every version of its interface up to the newest
//! the `windows` crate has (`#[implement(ID3D12Device14)]` answers
//! `ID3D12Device` to `ID3D12Device14`, `ID3D12Object` and `IUnknown`):
//!
//! | struct | interfaces |
//! |---|---|
//! | [`device::Device`] | `ID3D12Device` .. `ID3D12Device14` |
//! | [`queue::Queue`] | `ID3D12CommandQueue` |
//! | [`fence::Fence`] | `ID3D12Fence`, `ID3D12Fence1` |
//! | [`list::Allocator`] | `ID3D12CommandAllocator` |
//! | [`list::List`] | `ID3D12CommandList`, `ID3D12GraphicsCommandList` .. `10` |
//! | [`memory::Heap`] | `ID3D12Heap`, `ID3D12Heap1` |
//! | [`resource::Resource`] | `ID3D12Resource` .. `ID3D12Resource2` |
//! | [`descriptor::DescriptorHeap`] | `ID3D12DescriptorHeap` |
//! | [`root::RootSignature`] | `ID3D12RootSignature` |
//! | [`pso::PipelineState`] | `ID3D12PipelineState` |
//! | [`query::QueryHeap`] | `ID3D12QueryHeap` |
//! | [`indirect::CommandSignature`] | `ID3D12CommandSignature` |
//! | [`swapchain::SwapChain`] | `IDXGISwapChain` .. `IDXGISwapChain4` ([`create_swap_chain`]) |
//!
//! Every one has `ID3D12Object` from [`object::Base`] (name, private
//! data) and, but the device, `ID3D12DeviceChild` from
//! [`object::device_child`]: it holds the device (a `ComObject`), as a
//! D3D12 object holds its device, and through it the [`core::Core`] all
//! objects of a device share. A method's body is a call to a method of
//! the object's struct with D3D12's arguments; one not written yet is
//! [`object::stub`]: it says so once, by name, and answers `E_NOTIMPL`
//! (or nothing, or zero), so a missing method shows and never crashes.
//! Vulkan's errors become D3D12's by [`object::hresult`].
//!
//! **Lifetimes.** D3D12 lets go of an object when its last reference
//! goes, even while work submitted uses it; the Vulkan objects it owns are
//! destroyed once every queue has run all that was submitted before
//! that ([`core`], the deferred-destruction rule), and its private data is
//! released right after them. An object no work can be using goes inside
//! its final `Release`, as on D3D12.
//!
//! **Adding to it.** A method: replace its `stub!` with a call to a
//! method of the struct. An object: a struct with `base: Base` and
//! `device: ComObject<Device>`, `#[implement]` of its newest interface,
//! `device_child!` for the two base interfaces, the rest of its methods
//! as stubs, and a `Drop` that hands what it owns of Vulkan to
//! `Core::retire` with its private data (`Base::take`) behind it.
//!
//! **Every object is made by `into_com`** ([`abi::object!`]), never
//! `ComObject::new` or `.into()`, and its `#[implement]` says
//! `Agile = false`: only so does it answer `QueryInterface` as D3D12's
//! objects do (none of `IInspectable`, `IAgileObject`, `IMarshal`; the
//! `query_interface` test), and do its methods that return a structure
//! (`GetDesc`, `GetResourceAllocationInfo`) return its address as C++
//! expects. An interface implemented with such a method has it in
//! [`abi::METHODS`], or the `struct_return` test fails.

pub mod abi;
pub mod bind;
mod convert24;
pub mod core;
pub mod crumbs;
pub mod descriptor;
pub mod device;
pub mod draw;
pub(crate) mod exclusive;
pub mod features;
pub mod fence;
pub mod foreign;
pub mod indirect;
pub mod layout;
pub mod list;
pub mod memory;
pub mod object;
pub mod pso;
pub mod query;
pub mod queue;
pub mod raytracing;
pub mod rayquery;
pub mod resource;
pub mod root;
pub mod swapchain;
pub mod texture;
pub mod texwork;
pub mod transient;
pub mod uavclear;
pub mod view;

pub use swapchain::create_swap_chain;

use std::sync::Arc;

use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Device14};
use windows_core::Interface;

use crate::Instance;

/// How [`create_device`] makes the device.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The Khronos validation layer, its reports to `tracing`
    /// ([`crate::instance::validation_errors`] counts its errors). An
    /// error where the layer is not installed.
    pub validation: bool,
    /// The adapter whose LUID this is (as DXGI names adapters), else the
    /// one [`Instance::default_adapter`] picks.
    pub luid: Option<[u8; 8]>,
    /// The folder compiled pipelines are kept in, each adapter's under
    /// its own scope ([`crate::Identity::scope`]); `None`: kept in this
    /// process only.
    pub pipelines_dir: Option<std::path::PathBuf>,
    /// A run under a capture tool: its pipelines are kept apart.
    pub capture: bool,
    /// What vendor SDKs need of the instance and device
    /// ([`crate::vendor`]), each item where offered.
    pub requirements: crate::vendor::Requirements,
    /// How much the breadcrumbs keep of what the lists did, for the
    /// report of a lost device ([`crumbs`]); on by default where the
    /// device has `VK_AMD_buffer_marker`. Off, the device is also made
    /// without `VK_EXT_device_address_binding_report`
    /// ([`crate::Caps::address_binding_report`]), and the report names no
    /// resource at a faulting address.
    pub breadcrumbs: crumbs::Level,
    /// Where the driver makes something once per device at its first
    /// present (AMD's), make it while the application starts, on threads
    /// of ours, and let presents show nothing until it is made rather than
    /// wait for it ([`swapchain::warm_presentation`]).
    pub warm_presentation: bool,
}

/// A D3D12 device on Vulkan: the instance, the adapter, the Vulkan device
/// and its queues, as an `ID3D12Device` that answers for every version
/// `larp-gpu` asks for.
pub fn create_device(options: &Options) -> Result<ID3D12Device> {
    create_device_with(options, &crate::pipeline::EngineOptions::default())
}

/// Whether the host runs on the adapter with this LUID, asked without making
/// a device: `Err` says why not (no Vulkan loader, no Vulkan adapter with the
/// LUID, or what the adapter lacks, by name). `requirements` as
/// [`Options::requirements`]. What decides the host before it is made asks
/// this, so that a card the host cannot run on is never sent here.
pub fn runs_on(luid: [u8; 8], requirements: &crate::vendor::Requirements) -> Result<()> {
    let instance = Instance::with_requirements(false, requirements)?;
    let adapter = instance
        .adapters()?
        .into_iter()
        .find(|a| a.luid == Some(luid))
        .context("no Vulkan adapter has that LUID")?;
    let missing = adapter.caps.missing();
    if missing.is_empty() {
        Ok(())
    } else {
        anyhow::bail!("{} lacks {}", adapter.name, missing.join(", "))
    }
}

/// [`create_device`] with the pipeline engine forced to other choices
/// than the device's (tests and measurements: descriptor sets in place of
/// descriptor buffers, fewer dynamic states, a link mode). The engine's
/// folder and capture flag are `options`', whatever `engine` says.
pub fn create_device_with(
    options: &Options,
    engine: &crate::pipeline::EngineOptions,
) -> Result<ID3D12Device> {
    let instance = Arc::new(Instance::with_requirements(
        options.validation,
        &options.requirements,
    )?);
    let mut adapter = match options.luid {
        Some(luid) => instance
            .adapters()?
            .into_iter()
            .find(|a| a.luid == Some(luid) && a.caps.missing().is_empty())
            .context("no Vulkan adapter the host runs on has that LUID")?,
        None => instance.default_adapter()?,
    };
    // The addresses bound are heard only where the breadcrumbs are kept:
    // both serve the report of a lost device, and with the report on
    // AMD's driver walks every range bound in a memory object at each
    // bind into it (a texture placed in a heap of thousands of small
    // ones took 50-600 us instead of 2).
    if options.breadcrumbs == crumbs::Level::Off {
        adapter.caps.address_binding_report = false;
    }
    let warm = options.warm_presentation && swapchain::warms_presentation(&adapter);
    // The driver's D3D12 side loads while the Vulkan device is made.
    let loading = warm.then(|| swapchain::load_d3d12_driver(adapter.luid));
    let vk = crate::Device::with_requirements(instance, adapter, &options.requirements)?;
    let core = core::Core::new(vk, options, engine)?;
    let device: ID3D12Device14 = device::Device::new(core).into_com().into_interface();
    let device: ID3D12Device = device.cast()?;
    if let Some(loading) = loading {
        swapchain::warm_presentation(&device, loading);
    }
    Ok(device)
}
