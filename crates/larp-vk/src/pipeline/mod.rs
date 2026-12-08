//! Pipelines made from libraries and linked.
//!
//! The title creates about 83,000 graphics pipelines over a few thousand
//! shaders: it creates every permutation of its materials and binds what
//! it needs. A host that compiles each pipeline whole compiles the same
//! shaders tens of times over (the D3D12 host took 3.5 minutes on 32
//! threads for the batch the title gives 23 seconds). Here
//! (`VK_EXT_graphics_pipeline_library`) each part of a pipeline is
//! compiled once into a library, every state the device can set at record
//! time is left out of the parts so that permutations share them
//! ([`split`]), and a pipeline is a link of four libraries ([`engine`]).
//!
//! The D3D12 layer reads a pipeline state description into a
//! [`GraphicsDesc`] or [`ComputeDesc`] and asks the [`Engine`] for a
//! [`Pipeline`]; at a draw it binds [`Pipeline::handle`] and sets the
//! dynamic states ([`Engine::bind`]). The layouts ([`layout`]) follow
//! `larp-bind`; compiled libraries are kept on disk ([`store`]).

pub mod desc;
pub mod dynamic;
pub mod engine;
pub mod layout;
pub mod split;
pub mod store;

pub use desc::{
    AttachmentBlend, Blend, ComputeDesc, DepthBias, DepthStencil, Geometry, GraphicsDesc, LineMode,
    Multisample, PrimitiveClass, Raster, Shader, StaticSampler, StencilFace, Targets,
    VertexAttribute, VertexBinding, VertexInput, spirv_held,
};
pub use dynamic::{DrawValues, VertexBuffer};
pub use engine::{Count, Counts, Engine, EngineOptions, Made, Origin, Pipeline, check};
pub use layout::{AccelerationHeap, DescriptorMode, HeapCapacity, Heaps, PipelineLayout};
pub use split::{Dynamics, Flavour, Key, Part, Parts};
pub use store::{CacheIdentity, Found, Store, StoreCounts};
