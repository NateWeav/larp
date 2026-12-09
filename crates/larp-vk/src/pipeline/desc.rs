//! What a pipeline is made of, in Vulkan's terms.
//!
//! The D3D12 layer reads a title's pipeline state into these
//! ([`GraphicsDesc`], [`ComputeDesc`]); the engine splits them into the
//! parts of a pipeline library ([`super::split`]) and makes them. Plain
//! data: everything here is a value, compared and hashed as such, and a
//! shader is shared by every description that uses it (`Arc`).

use std::sync::Arc;

use ash::vk;
use larp_bind::{Block, Stage};

pub use crate::convert::state::LineMode;

/// A translated shader: SPIR-V words and what the host needs beside them.
#[derive(Clone)]
pub struct Shader {
    /// The stage the module runs as. Its entry point is `main`.
    pub stage: Stage,
    /// The SPIR-V module.
    pub code: Arc<[u32]>,
    /// BLAKE3 of the module's bytes: what a library of it is known by.
    pub hash: [u8; 32],
    /// The stage's block of root arguments ([`larp_bind::block`]).
    pub block: Block,
    /// The stage's immediate samplers, sampler `n` at binding `n` of
    /// [`Stage::static_sampler_set`].
    pub static_samplers: Vec<StaticSampler>,
    /// The subgroup size the code needs (`requiredSubgroupSize`), `None`
    /// where any size the driver picks will do.
    pub subgroup_size: Option<u32>,
    /// The module's bytes in [`spirv_held`] while a clone of the shader
    /// holds them (read by nothing: dropped with the last clone); `None`
    /// for a shader without its module ([`Shader::without_code`]).
    #[allow(dead_code)]
    held: Option<Arc<Held>>,
}

/// The bytes of SPIR-V the shaders made with [`Shader::new`] hold, and
/// how many: what the engine's periodic log line says.
static SPIRV: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// The bytes of SPIR-V held by shaders, and the shaders holding them.
pub fn spirv_held() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SPIRV[0].load(Relaxed), SPIRV[1].load(Relaxed))
}

/// One shader's module in [`SPIRV`]'s counts.
struct Held(u64);

impl Held {
    fn new(bytes: u64) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        SPIRV[0].fetch_add(bytes, Relaxed);
        SPIRV[1].fetch_add(1, Relaxed);
        Self(bytes)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        SPIRV[0].fetch_sub(self.0, Relaxed);
        SPIRV[1].fetch_sub(1, Relaxed);
    }
}

impl Shader {
    /// A shader of `code`, its subgroup size read from the module's notes
    /// ([`larp_bind::Notes::wave`]).
    pub fn new(stage: Stage, code: impl Into<Arc<[u32]>>, block: Block) -> Self {
        let code: Arc<[u32]> = code.into();
        let hash = hash_words(&code);
        Self::with_hash(stage, code, block, hash)
    }

    /// [`Shader::new`] with the module's hash already known (BLAKE3 of its
    /// bytes, [`hash_words`]'s).
    pub fn with_hash(
        stage: Stage,
        code: impl Into<Arc<[u32]>>,
        block: Block,
        hash: [u8; 32],
    ) -> Self {
        let code: Arc<[u32]> = code.into();
        debug_assert_eq!(hash, hash_words(&code));
        let subgroup_size = larp_bind::Notes::read(&code).and_then(|n| n.wave);
        let held = Some(Arc::new(Held::new(code.len() as u64 * 4)));
        Self {
            stage,
            code,
            hash,
            block,
            static_samplers: Vec::new(),
            subgroup_size,
            held,
        }
    }

    pub fn with_static_samplers(mut self, samplers: Vec<StaticSampler>) -> Self {
        self.static_samplers = samplers;
        self
    }

    pub fn with_subgroup_size(mut self, size: Option<u32>) -> Self {
        self.subgroup_size = size;
        self
    }

    /// The shader without its module: everything else, the hash
    /// included. What a pipeline keeps of its shaders once it is made
    /// (`Engine::graphics`): its libraries are compiled, and recording
    /// reads the rest.
    pub fn without_code(&self) -> Self {
        Self {
            code: Arc::from(&[][..]),
            held: None,
            ..self.clone()
        }
    }
}

/// BLAKE3 of SPIR-V words as little-endian bytes.
pub fn hash_words(words: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for w in words {
        h.update(&w.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// A root signature's immediate sampler, as Vulkan makes it.
#[derive(Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub mip_lod_bias: f32,
    /// `None`: no anisotropic filtering.
    pub max_anisotropy: Option<f32>,
    /// `None`: no comparison.
    pub compare: Option<vk::CompareOp>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: vk::BorderColor,
    pub unnormalized_coordinates: bool,
}

impl Default for StaticSampler {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: None,
            compare: None,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            unnormalized_coordinates: false,
        }
    }
}

/// The kind of primitive a vertex pipeline draws; the exact topology
/// (list or strip, with or without adjacency) is set at the draw.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveClass {
    Point,
    Line,
    Triangle,
}

impl PrimitiveClass {
    /// The topology a library of this class is made with: with the
    /// topology dynamic, a draw may use any of the same class.
    pub fn topology(self) -> vk::PrimitiveTopology {
        match self {
            PrimitiveClass::Point => vk::PrimitiveTopology::POINT_LIST,
            PrimitiveClass::Line => vk::PrimitiveTopology::LINE_LIST,
            PrimitiveClass::Triangle => vk::PrimitiveTopology::TRIANGLE_LIST,
        }
    }
}

/// A vertex buffer slot the input layout reads. Its stride comes with the
/// buffer at the draw ([`super::DrawValues::vertex_buffers`]), as on
/// D3D12.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexBinding {
    pub binding: u32,
    pub rate: vk::VertexInputRate,
    /// Instances per element of per-instance data (D3D12's
    /// `InstanceDataStepRate`): 1 for per-vertex data; another value needs
    /// `VK_KHR_vertex_attribute_divisor`, 0 its zero divisor (the engine
    /// refuses either where the device lacks it).
    pub divisor: u32,
}

/// One element of the input layout.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
}

/// The input layout.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct VertexInput {
    pub bindings: Vec<VertexBinding>,
    pub attributes: Vec<VertexAttribute>,
}

/// The stages before the rasteriser.
#[derive(Clone)]
pub enum Geometry {
    /// A vertex shader fed by the input assembler, and the geometry stage
    /// the host adds for rectangle lists.
    Vertex {
        shader: Arc<Shader>,
        input: VertexInput,
        primitive: PrimitiveClass,
        geometry: Option<Arc<Shader>>,
    },
    /// A mesh shader (`VK_EXT_mesh_shader`): no input assembly.
    Mesh { shader: Arc<Shader> },
}

impl Geometry {
    /// The vertex or mesh shader.
    pub fn shader(&self) -> &Arc<Shader> {
        match self {
            Geometry::Vertex { shader, .. } | Geometry::Mesh { shader } => shader,
        }
    }
}

/// D3D12's depth bias: on where any of it is not zero.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct DepthBias {
    pub constant: f32,
    pub clamp: f32,
    pub slope: f32,
}

impl DepthBias {
    pub fn enabled(&self) -> bool {
        self.constant != 0.0 || self.slope != 0.0
    }
}

/// The rasteriser.
#[derive(Clone, Copy, PartialEq)]
pub struct Raster {
    pub cull: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias: DepthBias,
    /// D3D12's `DepthClipEnable`. Off, depth is clamped to the viewport's
    /// range and not clipped, which is Vulkan's depth clamp.
    pub depth_clip: bool,
    /// Overestimating conservative rasterisation
    /// (`VK_EXT_conservative_rasterization`).
    pub conservative: bool,
    /// D3D12's fill mode: `LINE` for `WIREFRAME`, which needs
    /// `fillModeNonSolid` (refused without it).
    pub polygon_mode: vk::PolygonMode,
    /// How lines are drawn (D3D12's line flags), `None` for the driver's
    /// default. A mode the device lacks is drawn as the default.
    pub line: Option<LineMode>,
}

impl Default for Raster {
    fn default() -> Self {
        Self {
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_bias: DepthBias::default(),
            depth_clip: true,
            conservative: false,
            polygon_mode: vk::PolygonMode::FILL,
            line: None,
        }
    }
}

/// One face's stencil operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for StencilFace {
    fn default() -> Self {
        Self {
            fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::KEEP,
            depth_fail: vk::StencilOp::KEEP,
            compare: vk::CompareOp::ALWAYS,
            read_mask: 0xff,
            write_mask: 0xff,
        }
    }
}

/// Depth and stencil tests.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds_test: bool,
    pub stencil_test: bool,
    pub front: StencilFace,
    pub back: StencilFace,
}

impl Default for DepthStencil {
    fn default() -> Self {
        Self {
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::LESS,
            depth_bounds_test: false,
            stencil_test: false,
            front: StencilFace::default(),
            back: StencilFace::default(),
        }
    }
}

/// One colour target's blending.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttachmentBlend {
    pub enable: bool,
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
    pub write_mask: vk::ColorComponentFlags,
}

impl Default for AttachmentBlend {
    fn default() -> Self {
        Self {
            enable: false,
            src_color: vk::BlendFactor::ONE,
            dst_color: vk::BlendFactor::ZERO,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ZERO,
            alpha_op: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
}

/// Blending, one entry per colour target ([`Targets::colors`]); a target
/// without an entry is not blended and written whole.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct Blend {
    pub alpha_to_coverage: bool,
    pub attachments: Vec<AttachmentBlend>,
    /// D3D12's `LogicOpEnable` and `LogicOp` (of target 0, for all), which
    /// need `logicOp` (refused without it).
    pub logic_op: Option<vk::LogicOp>,
}

impl Blend {
    /// The blending of colour target `i`.
    pub fn attachment(&self, i: usize) -> AttachmentBlend {
        self.attachments.get(i).copied().unwrap_or_default()
    }
}

/// The formats drawn to (dynamic rendering: no render pass objects).
/// `UNDEFINED` for a colour slot left empty and for no depth or stencil.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Targets {
    pub colors: Vec<vk::Format>,
    pub depth: vk::Format,
    pub stencil: vk::Format,
}

impl Default for Targets {
    fn default() -> Self {
        Self {
            colors: Vec::new(),
            depth: vk::Format::UNDEFINED,
            stencil: vk::Format::UNDEFINED,
        }
    }
}

/// Multisampling.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Multisample {
    pub samples: vk::SampleCountFlags,
    pub sample_mask: u32,
    /// `sampleShadingEnable` with `minSampleShading` 1. Not needed for a
    /// shader that reads the sample index or interpolates at samples: that
    /// runs per sample by itself. On, the multisample state is part of the
    /// fragment shader library too and cannot be dynamic (VUID-06633..06637
    /// of `VkGraphicsPipelineCreateInfo`).
    pub sample_shading: bool,
}

impl Default for Multisample {
    fn default() -> Self {
        Self {
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            sample_shading: false,
        }
    }
}

/// A graphics pipeline.
#[derive(Clone)]
pub struct GraphicsDesc {
    pub geometry: Geometry,
    /// `None`: no pixel shader (depth only).
    pub pixel: Option<Arc<Shader>>,
    pub raster: Raster,
    pub depth_stencil: DepthStencil,
    pub blend: Blend,
    pub targets: Targets,
    pub multisample: Multisample,
}

impl GraphicsDesc {
    /// A pipeline of `geometry` and `pixel` with every state at its
    /// default.
    pub fn new(geometry: Geometry, pixel: Option<Arc<Shader>>) -> Self {
        Self {
            geometry,
            pixel,
            raster: Raster::default(),
            depth_stencil: DepthStencil::default(),
            blend: Blend::default(),
            targets: Targets::default(),
            multisample: Multisample::default(),
        }
    }

    /// Whether the stages before the rasteriser are a mesh shader.
    pub fn is_mesh(&self) -> bool {
        matches!(self.geometry, Geometry::Mesh { .. })
    }

    /// The description with every shader [`Shader::without_code`].
    pub fn without_code(&self) -> Self {
        let bare = |s: &Arc<Shader>| Arc::new(s.without_code());
        let geometry = match &self.geometry {
            Geometry::Vertex {
                shader,
                input,
                primitive,
                geometry,
            } => Geometry::Vertex {
                shader: bare(shader),
                input: input.clone(),
                primitive: *primitive,
                geometry: geometry.as_ref().map(bare),
            },
            Geometry::Mesh { shader } => Geometry::Mesh {
                shader: bare(shader),
            },
        };
        Self {
            geometry,
            pixel: self.pixel.as_ref().map(bare),
            ..self.clone()
        }
    }
}

/// A compute pipeline.
#[derive(Clone)]
pub struct ComputeDesc {
    pub shader: Arc<Shader>,
}
