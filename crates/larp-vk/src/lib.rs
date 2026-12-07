//! The host side on Vulkan.
//!
//! `larp-gpu` runs the title's command streams on a host graphics API;
//! this crate is that host on Vulkan, in place of D3D12. [`instance`]
//! lists the adapters and reads what each offers into [`caps`],
//! [`device`] makes the logical device. [`d3d12`] is the host API itself:
//! the D3D12 interfaces `larp-gpu` calls, implemented on that device, so
//! the layer runs on either host without knowing which; [`convert`] reads
//! D3D12's descriptions into Vulkan's, and [`pipeline`] makes pipelines.
//!
//! Graphics pipelines are the reason for it. The title creates every
//! permutation of its materials (tens of thousands of pipelines over a
//! few thousand shaders), and a host that compiles each pipeline whole
//! compiles the same shaders over and over. Here a pipeline's parts are
//! compiled once into libraries (`VK_EXT_graphics_pipeline_library`) and
//! a pipeline is linked from them, without compiling where the driver
//! links fast ([`caps::LinkMode`]); the optimised pipeline is made behind
//! it and takes its place.

pub mod caps;
pub mod convert;
pub mod d3d12;
pub mod device;
pub mod instance;
pub mod pipeline;
pub mod vendor;

pub use ash;
pub use caps::{Caps, LinkMode};
pub use device::Device;
pub use instance::{Adapter, Identity, Instance};
