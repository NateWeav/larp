//! A graphics pipeline cut into the four parts of a pipeline library, and
//! the key of each.
//!
//! `VK_EXT_graphics_pipeline_library` divides a pipeline's state into four
//! subsets (the specification's "Graphics Pipeline Libraries" and
//! `pipelines-graphics-subsets`):
//!
//! * **vertex input**: `VkPipelineVertexInputStateCreateInfo` and
//!   `VkPipelineInputAssemblyStateCreateInfo`. A mesh pipeline has none.
//! * **pre-rasterization shaders**: the vertex, geometry or mesh shader,
//!   the layout's sets those use, viewport, rasterization (and its
//!   extension structures), `viewMask`.
//! * **fragment shader**: the pixel shader, the layout's sets it uses,
//!   depth/stencil, `viewMask`, and the multisample state where sample
//!   shading is on.
//! * **fragment output**: blending, multisample state, the attachment
//!   formats.
//!
//! Every state the device can set at record time is dynamic here, so it is
//! absent from the key of its part, and the permutations of a material
//! (blend, depth, cull, targets) share one pre-rasterization library per
//! (vertex or mesh shader, layout) and one fragment library per (pixel
//! shader, layout). A state the device cannot make dynamic goes into the
//! key of the part it belongs to, and only that part splits.
//!
//! A part's key is BLAKE3 of exactly what its library is made from: a
//! version of this scheme, the part, the creation flags every library of
//! the engine shares ([`Flavour`]), and the part's state.

use ash::vk;

use super::desc::{Geometry, GraphicsDesc, Shader, StaticSampler};
use crate::caps::Caps;

/// Changed whenever what a key covers changes, so that a library kept on
/// disk under an older scheme is never taken for a newer one.
const KEY_VERSION: u32 = 3;

/// A key: BLAKE3 of what a library or pipeline is made from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(pub [u8; 32]);

impl Key {
    /// The first 32 hex digits: a file's name in the store.
    pub fn name(&self) -> String {
        self.0[..16].iter().map(|b| format!("{b:02x}")).collect()
    }
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key({})", &self.name()[..12])
    }
}

/// The parts of a graphics pipeline library.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    VertexInput,
    PreRaster,
    Fragment,
    Output,
}

impl Part {
    pub const ALL: [Part; 4] = [
        Part::VertexInput,
        Part::PreRaster,
        Part::Fragment,
        Part::Output,
    ];

    pub fn flag(self) -> vk::GraphicsPipelineLibraryFlagsEXT {
        match self {
            Part::VertexInput => vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
            Part::PreRaster => vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS,
            Part::Fragment => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            Part::Output => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    fn tag(self) -> &'static str {
        match self {
            Part::VertexInput => "vertex-input",
            Part::PreRaster => "pre-raster",
            Part::Fragment => "fragment",
            Part::Output => "output",
        }
    }
}

/// Which pipeline states a device sets at record time beyond what Vulkan
/// 1.3 always can. Read from [`Caps`] ([`Dynamics::of`]); a test builds
/// one by hand to see what a device lacking a state would share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dynamics {
    /// `VK_EXT_vertex_input_dynamic_state`: the input layout is set at the
    /// draw, and a vertex input library is one per primitive class.
    pub vertex_input: bool,
    /// `VK_EXT_depth_clip_enable`: clipping is set apart from clamping,
    /// so depth is always clamped to the viewport's range as D3D12 clamps
    /// it (a pixel shader's depth and a biased depth included) and
    /// `depthClipEnable` is D3D12's `DepthClipEnable`. Without it, clamping
    /// is `!DepthClipEnable` (Vulkan clips exactly where it does not
    /// clamp), and a clipped draw's depth past the range is not clamped.
    /// Not a dynamic state, but it changes what a pre-rasterization
    /// library is made of, so it is in that part's key.
    pub clip_control: bool,
    /// `depthClampEnable` set at record time (without `clip_control`:
    /// with it, clamping is always on).
    pub depth_clamp: bool,
    /// `depthClipEnable` set at record time (with `clip_control` only).
    pub depth_clip: bool,
    pub conservative: bool,
    pub samples: bool,
    pub sample_mask: bool,
    pub alpha_to_coverage: bool,
    pub blend_enable: bool,
    pub blend_equation: bool,
    pub write_mask: bool,
}

impl Dynamics {
    /// What `caps` lets be dynamic.
    ///
    /// Left static even where the device could set them: polygon mode,
    /// logic op, alpha-to-one and line rasterisation mode. A title's
    /// wireframe, logic op and line modes are rare enough that a library
    /// of their own costs less than a call at every draw; they are in the
    /// keys ([`split`]).
    pub fn of(caps: &Caps) -> Self {
        let d = caps.dynamic_state3;
        Self {
            vertex_input: caps.vertex_input_dynamic_state,
            clip_control: caps.depth_clip_enable,
            depth_clamp: !caps.depth_clip_enable && d.depth_clamp_enable,
            depth_clip: caps.depth_clip_enable && d.depth_clip_enable,
            conservative: caps.conservative_rasterization && d.conservative_rasterization_mode,
            samples: d.rasterization_samples,
            sample_mask: d.sample_mask,
            alpha_to_coverage: d.alpha_to_coverage_enable,
            blend_enable: d.color_blend_enable,
            blend_equation: d.color_blend_equation,
            write_mask: d.color_write_mask,
        }
    }

    /// Nothing beyond Vulkan 1.3: what a device without the extended
    /// dynamic state extensions offers.
    pub fn core() -> Self {
        Self::default()
    }
}

/// What every library an engine makes is created with, beyond its state:
/// part of every key, so a library made one way is never handed to a link
/// of another (VUID-VkGraphicsPipelineCreateInfo-flags-12355/12356 for the
/// descriptor buffer flag, -flags-06610 for retaining link-time
/// optimisation information).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Flavour {
    /// `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` and layouts of
    /// descriptor buffers.
    pub descriptor_buffer: bool,
    /// Libraries kept for a link with link-time optimisation.
    pub retain: bool,
    /// Layouts with `VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT`.
    pub independent_sets: bool,
    /// Push constant ranges include the mesh stage.
    pub mesh: bool,
}

/// The key of each part of a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Parts {
    /// `None` for a mesh pipeline.
    pub vertex_input: Option<Key>,
    pub pre_raster: Key,
    pub fragment: Key,
    pub output: Key,
}

impl Parts {
    pub fn get(&self, part: Part) -> Option<Key> {
        match part {
            Part::VertexInput => self.vertex_input,
            Part::PreRaster => Some(self.pre_raster),
            Part::Fragment => Some(self.fragment),
            Part::Output => Some(self.output),
        }
    }

    /// The key of the pipeline linked from these parts, `what` saying how
    /// (`"fast"`, `"optimised"`, `"whole"`).
    pub fn pipeline(&self, what: &str) -> Key {
        let mut h = Hasher::new("pipeline", Flavour::default());
        h.str(what);
        for part in Part::ALL {
            match self.get(part) {
                Some(key) => h.bytes(&key.0),
                None => h.u32(0),
            }
        }
        h.finish()
    }
}

/// A [`blake3::Hasher`] fed field by field, every variable length behind
/// its length.
pub(crate) struct Hasher(blake3::Hasher);

impl Hasher {
    pub(crate) fn new(tag: &str, flavour: Flavour) -> Self {
        let mut h = Hasher(blake3::Hasher::new());
        h.u32(KEY_VERSION);
        h.str(tag);
        h.bool(flavour.descriptor_buffer);
        h.bool(flavour.retain);
        h.bool(flavour.independent_sets);
        h.bool(flavour.mesh);
        h
    }

    pub(crate) fn u32(&mut self, v: u32) {
        self.0.update(&v.to_le_bytes());
    }

    pub(crate) fn i32(&mut self, v: i32) {
        self.0.update(&v.to_le_bytes());
    }

    pub(crate) fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    pub(crate) fn bool(&mut self, v: bool) {
        self.0.update(&[u8::from(v)]);
    }

    pub(crate) fn bytes(&mut self, v: &[u8]) {
        self.0.update(&(v.len() as u64).to_le_bytes());
        self.0.update(v);
    }

    pub(crate) fn str(&mut self, v: &str) {
        self.bytes(v.as_bytes());
    }

    pub(crate) fn finish(&self) -> Key {
        Key(*self.0.finalize().as_bytes())
    }

    /// A shader as a library sees it: its code and the subgroup size asked
    /// for. Its block is not here: the push constant ranges are each
    /// stage's whole share whatever the block ([`super::layout`]).
    pub(crate) fn shader(&mut self, shader: &Shader) {
        self.u32(stage_tag(shader.stage));
        self.bytes(&shader.hash);
        self.u32(shader.subgroup_size.unwrap_or(0));
    }

    pub(crate) fn samplers(&mut self, samplers: &[StaticSampler]) {
        self.u32(samplers.len() as u32);
        for s in samplers {
            self.sampler(s);
        }
    }

    pub(crate) fn sampler(&mut self, s: &StaticSampler) {
        self.i32(s.mag_filter.as_raw());
        self.i32(s.min_filter.as_raw());
        self.i32(s.mipmap_mode.as_raw());
        for a in s.address {
            self.i32(a.as_raw());
        }
        self.f32(s.mip_lod_bias);
        self.f32(s.max_anisotropy.unwrap_or(0.0));
        self.i32(s.compare.map_or(-1, |c| c.as_raw()));
        self.f32(s.min_lod);
        self.f32(s.max_lod);
        self.i32(s.border.as_raw());
        self.bool(s.unnormalized_coordinates);
    }
}

fn stage_tag(stage: larp_bind::Stage) -> u32 {
    use larp_bind::Stage::*;
    match stage {
        Vertex => 1,
        Mesh => 2,
        Pixel => 3,
        Compute => 4,
        Geometry => 5,
    }
}

/// The keys of `desc`'s parts on a device that makes `dynamics` dynamic,
/// for libraries made as `flavour` says.
pub fn split(desc: &GraphicsDesc, dynamics: &Dynamics, flavour: Flavour) -> Parts {
    let d = dynamics;
    let ms = desc.multisample;

    let vertex_input = match &desc.geometry {
        Geometry::Mesh { .. } => None,
        Geometry::Vertex {
            input, primitive, ..
        } => {
            let mut h = Hasher::new(Part::VertexInput.tag(), flavour);
            // The topology and primitive restart are dynamic; the class of
            // the topology is not (without
            // `dynamicPrimitiveTopologyUnrestricted`, a draw's topology must
            // be of the class the pipeline was made with).
            h.u32(*primitive as u32);
            if !d.vertex_input {
                h.u32(input.bindings.len() as u32);
                for b in &input.bindings {
                    h.u32(b.binding);
                    h.i32(b.rate.as_raw());
                    h.u32(b.divisor);
                }
                h.u32(input.attributes.len() as u32);
                for a in &input.attributes {
                    h.u32(a.location);
                    h.u32(a.binding);
                    h.i32(a.format.as_raw());
                    h.u32(a.offset);
                }
            }
            Some(h.finish())
        }
    };

    let pre_raster = {
        let mut h = Hasher::new(Part::PreRaster.tag(), flavour);
        match &desc.geometry {
            Geometry::Vertex {
                shader, geometry, ..
            } => {
                h.shader(shader);
                h.samplers(&shader.static_samplers);
                match geometry {
                    Some(gs) => h.shader(gs),
                    None => h.u32(0),
                }
            }
            Geometry::Mesh { shader } => {
                h.shader(shader);
                h.samplers(&shader.static_samplers);
            }
        }
        h.bool(d.clip_control);
        let clip_dynamic = if d.clip_control {
            d.depth_clip
        } else {
            d.depth_clamp
        };
        if !clip_dynamic {
            h.bool(desc.raster.depth_clip);
        }
        if !d.conservative {
            h.bool(desc.raster.conservative);
        }
        h.i32(desc.raster.polygon_mode.as_raw());
        // The line mode drawn, which the output state can turn off
        // (`engine::line_mode_allowed`).
        h.i32(
            desc.raster
                .line
                .filter(|&l| super::engine::line_mode_allowed(l, desc))
                .map_or(-1, |l| l.vk().as_raw()),
        );
        h.finish()
    };

    let fragment = {
        let mut h = Hasher::new(Part::Fragment.tag(), flavour);
        match &desc.pixel {
            Some(ps) => {
                h.shader(ps);
                h.samplers(&ps.static_samplers);
            }
            None => h.u32(0),
        }
        h.bool(ms.sample_shading);
        if ms.sample_shading {
            // VUID-VkGraphicsPipelineCreateInfo-pLibraries-06636: the
            // multisample state of both fragment libraries is one.
            multisample(&mut h, desc);
        }
        h.finish()
    };

    let output = {
        let mut h = Hasher::new(Part::Output.tag(), flavour);
        let t = &desc.targets;
        h.u32(t.colors.len() as u32);
        for f in &t.colors {
            h.i32(f.as_raw());
        }
        h.i32(t.depth.as_raw());
        h.i32(t.stencil.as_raw());
        h.i32(desc.blend.logic_op.map_or(-1, |op| op.as_raw()));
        h.bool(ms.sample_shading);
        if ms.sample_shading {
            multisample(&mut h, desc);
        } else {
            if !d.samples {
                h.u32(ms.samples.as_raw());
            }
            if !d.sample_mask {
                h.u32(ms.sample_mask);
            }
            if !d.alpha_to_coverage {
                h.bool(desc.blend.alpha_to_coverage);
            }
        }
        for i in 0..t.colors.len() {
            let a = desc.blend.attachment(i);
            if !d.blend_enable {
                h.bool(a.enable);
            }
            if !d.blend_equation {
                for v in [
                    a.src_color.as_raw(),
                    a.dst_color.as_raw(),
                    a.color_op.as_raw(),
                    a.src_alpha.as_raw(),
                    a.dst_alpha.as_raw(),
                    a.alpha_op.as_raw(),
                ] {
                    h.i32(v);
                }
            }
            if !d.write_mask {
                h.u32(a.write_mask.as_raw());
            }
        }
        h.finish()
    };

    Parts {
        vertex_input,
        pre_raster,
        fragment,
        output,
    }
}

fn multisample(h: &mut Hasher, desc: &GraphicsDesc) {
    h.u32(desc.multisample.samples.as_raw());
    h.u32(desc.multisample.sample_mask);
    h.bool(desc.blend.alpha_to_coverage);
}

/// Whether `desc` is a vertex pipeline whose input layout names a buffer.
fn has_vertex_bindings(desc: &GraphicsDesc) -> bool {
    matches!(&desc.geometry, Geometry::Vertex { input, .. } if !input.bindings.is_empty())
}

/// The dynamic states of `part` of a pipeline of `desc`. Each state is
/// declared by the part it belongs to only, so that a state dynamic in one
/// library is dynamic in every library it applies to (the specification's
/// `pipelines-graphics-subsets-dynamic-state`).
pub fn dynamic_states(part: Part, desc: &GraphicsDesc, d: &Dynamics) -> Vec<vk::DynamicState> {
    use vk::DynamicState as S;
    let mut out = Vec::new();
    match part {
        Part::VertexInput => {
            // VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065..07067:
            // none of these on a mesh pipeline, which has no such part.
            if desc.is_mesh() {
                return out;
            }
            out.extend([S::PRIMITIVE_TOPOLOGY, S::PRIMITIVE_RESTART_ENABLE]);
            if d.vertex_input {
                out.push(S::VERTEX_INPUT_EXT);
            } else if has_vertex_bindings(desc) {
                // Not where the input layout names no buffer: the state
                // asks for a `vkCmdBindVertexBuffers2` with strides before
                // every draw (VUID-vkCmdDraw-pStrides-04913), and a draw
                // of such a pipeline (a triangle made from the vertex
                // index) binds none.
                out.push(S::VERTEX_INPUT_BINDING_STRIDE);
            }
        }
        Part::PreRaster => {
            out.extend([
                S::VIEWPORT_WITH_COUNT,
                S::SCISSOR_WITH_COUNT,
                S::LINE_WIDTH,
                S::DEPTH_BIAS,
                S::DEPTH_BIAS_ENABLE,
                S::CULL_MODE,
                S::FRONT_FACE,
                S::RASTERIZER_DISCARD_ENABLE,
            ]);
            if d.depth_clamp {
                out.push(S::DEPTH_CLAMP_ENABLE_EXT);
            }
            if d.depth_clip {
                out.push(S::DEPTH_CLIP_ENABLE_EXT);
            }
            if d.conservative {
                out.push(S::CONSERVATIVE_RASTERIZATION_MODE_EXT);
            }
        }
        Part::Fragment => out.extend([
            S::DEPTH_TEST_ENABLE,
            S::DEPTH_WRITE_ENABLE,
            S::DEPTH_COMPARE_OP,
            S::DEPTH_BOUNDS_TEST_ENABLE,
            S::DEPTH_BOUNDS,
            S::STENCIL_TEST_ENABLE,
            S::STENCIL_OP,
            S::STENCIL_COMPARE_MASK,
            S::STENCIL_WRITE_MASK,
            S::STENCIL_REFERENCE,
        ]),
        Part::Output => {
            out.push(S::BLEND_CONSTANTS);
            // With sample shading the multisample state is in the fragment
            // library too and must be one with this part's (see `split`):
            // static in both.
            if !desc.multisample.sample_shading {
                if d.samples {
                    out.push(S::RASTERIZATION_SAMPLES_EXT);
                }
                if d.sample_mask {
                    out.push(S::SAMPLE_MASK_EXT);
                }
                if d.alpha_to_coverage {
                    out.push(S::ALPHA_TO_COVERAGE_ENABLE_EXT);
                }
            }
            if !desc.targets.colors.is_empty() {
                if d.blend_enable {
                    out.push(S::COLOR_BLEND_ENABLE_EXT);
                }
                if d.blend_equation {
                    out.push(S::COLOR_BLEND_EQUATION_EXT);
                }
                if d.write_mask {
                    out.push(S::COLOR_WRITE_MASK_EXT);
                }
            }
        }
    }
    out
}

/// Every dynamic state of a pipeline of `desc`: the union of its parts'.
pub fn all_dynamic_states(desc: &GraphicsDesc, d: &Dynamics) -> Vec<vk::DynamicState> {
    Part::ALL
        .iter()
        .flat_map(|&p| dynamic_states(p, desc, d))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::caps::DynamicState3;
    use crate::pipeline::desc::*;
    use larp_bind::{Stage, block};

    fn shader(stage: Stage, seed: u32) -> Arc<Shader> {
        // Not a module: the keys read the hash, not the code.
        Arc::new(Shader::new(
            stage,
            vec![larp_bind::SPIRV_MAGIC, seed],
            block(stage, &[]),
        ))
    }

    fn desc() -> GraphicsDesc {
        let mut d = GraphicsDesc::new(
            Geometry::Vertex {
                shader: shader(Stage::Vertex, 1),
                input: VertexInput {
                    bindings: vec![VertexBinding {
                        binding: 0,
                        rate: vk::VertexInputRate::VERTEX,
                        divisor: 1,
                    }],
                    attributes: vec![VertexAttribute {
                        location: 0,
                        binding: 0,
                        format: vk::Format::R32G32B32_SFLOAT,
                        offset: 0,
                    }],
                },
                primitive: PrimitiveClass::Triangle,
                geometry: None,
            },
            Some(shader(Stage::Pixel, 2)),
        );
        d.targets.colors = vec![vk::Format::R8G8B8A8_UNORM];
        d.targets.depth = vk::Format::D32_SFLOAT;
        d
    }

    /// A device with every extended dynamic state the host uses.
    fn full() -> Dynamics {
        Dynamics::of(&Caps {
            vertex_input_dynamic_state: true,
            conservative_rasterization: true,
            dynamic_state3: DynamicState3 {
                polygon_mode: true,
                rasterization_samples: true,
                sample_mask: true,
                alpha_to_coverage_enable: true,
                alpha_to_one_enable: true,
                logic_op_enable: true,
                color_blend_enable: true,
                color_blend_equation: true,
                color_write_mask: true,
                depth_clamp_enable: true,
                depth_clip_enable: true,
                conservative_rasterization_mode: true,
                line_rasterization_mode: true,
            },
            ..Caps::default()
        })
    }

    const FLAVOUR: Flavour = Flavour {
        descriptor_buffer: true,
        retain: true,
        independent_sets: true,
        mesh: true,
    };

    /// What a pipeline keeps of its description once made has no SPIR-V
    /// and splits into the same parts with the same dynamic states: the
    /// keys read the shaders' hashes, not their code.
    #[test]
    fn a_description_without_its_modules_keeps_its_parts_and_states() {
        let d = desc();
        let bare = d.without_code();
        assert!(bare.geometry.shader().code.is_empty());
        assert!(bare.pixel.as_ref().is_some_and(|p| p.code.is_empty()));
        assert_eq!(bare.geometry.shader().hash, d.geometry.shader().hash);
        assert!(
            changed(
                &split(&bare, &full(), FLAVOUR),
                &split(&d, &full(), FLAVOUR)
            )
            .is_empty()
        );
        assert!(all_dynamic_states(&bare, &full()) == all_dynamic_states(&d, &full()));
    }

    /// Which parts differ between two splits.
    fn changed(a: &Parts, b: &Parts) -> Vec<Part> {
        Part::ALL
            .into_iter()
            .filter(|&p| a.get(p) != b.get(p))
            .collect()
    }

    /// Every state a D3D12 pipeline sets that is dynamic on a device with
    /// the extended dynamic states, changed at once.
    fn dynamic_variation(mut d: GraphicsDesc) -> GraphicsDesc {
        d.raster.cull = vk::CullModeFlags::BACK;
        d.raster.front_face = vk::FrontFace::COUNTER_CLOCKWISE;
        d.raster.depth_bias = DepthBias {
            constant: 4.0,
            clamp: 0.0,
            slope: 1.5,
        };
        d.raster.depth_clip = false;
        d.raster.conservative = true;
        d.depth_stencil.depth_test = true;
        d.depth_stencil.depth_write = true;
        d.depth_stencil.depth_compare = vk::CompareOp::GREATER_OR_EQUAL;
        d.depth_stencil.stencil_test = true;
        d.depth_stencil.front.pass = vk::StencilOp::REPLACE;
        d.blend.alpha_to_coverage = true;
        d.blend.attachments = vec![AttachmentBlend {
            enable: true,
            src_color: vk::BlendFactor::SRC_ALPHA,
            dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            write_mask: vk::ColorComponentFlags::R
                | vk::ColorComponentFlags::G
                | vk::ColorComponentFlags::B,
            ..AttachmentBlend::default()
        }];
        d.multisample.samples = vk::SampleCountFlags::TYPE_4;
        d.multisample.sample_mask = 0b0101;
        if let Geometry::Vertex { input, .. } = &mut d.geometry {
            input.attributes[0].format = vk::Format::R16G16B16A16_SFLOAT;
            input.attributes[0].offset = 4;
        }
        d
    }

    #[test]
    fn descriptions_that_differ_only_in_dynamic_state_share_all_four_parts() {
        let a = desc();
        let b = dynamic_variation(desc());
        let pa = split(&a, &full(), FLAVOUR);
        let pb = split(&b, &full(), FLAVOUR);
        assert_eq!(pa, pb);
        // Depth and stencil and the vertex input are dynamic on Vulkan 1.3
        // core and with `VK_EXT_vertex_input_dynamic_state` alone: a
        // difference there splits nothing either.
        let mut c = desc();
        c.depth_stencil.depth_test = true;
        c.depth_stencil.depth_compare = vk::CompareOp::EQUAL;
        c.raster.cull = vk::CullModeFlags::FRONT;
        assert_eq!(split(&c, &Dynamics::core(), FLAVOUR).fragment, {
            split(&desc(), &Dynamics::core(), FLAVOUR).fragment
        });
        assert_eq!(
            split(&c, &Dynamics::core(), FLAVOUR).pre_raster,
            split(&desc(), &Dynamics::core(), FLAVOUR).pre_raster
        );
    }

    #[test]
    fn a_difference_in_static_state_changes_exactly_the_part_it_belongs_to() {
        let dynamics = full();
        let base = split(&desc(), &dynamics, FLAVOUR);
        let cases: Vec<(GraphicsDesc, Vec<Part>)> = vec![
            (
                {
                    let mut d = desc();
                    d.pixel = Some(shader(Stage::Pixel, 3));
                    d
                },
                vec![Part::Fragment],
            ),
            (
                {
                    let mut d = desc();
                    d.pixel = None;
                    d
                },
                vec![Part::Fragment],
            ),
            (
                {
                    let mut d = desc();
                    if let Geometry::Vertex { shader: s, .. } = &mut d.geometry {
                        *s = shader(Stage::Vertex, 9);
                    }
                    d
                },
                vec![Part::PreRaster],
            ),
            (
                {
                    let mut d = desc();
                    if let Geometry::Vertex { geometry, .. } = &mut d.geometry {
                        *geometry = Some(shader(Stage::Geometry, 7));
                    }
                    d
                },
                vec![Part::PreRaster],
            ),
            (
                {
                    let mut d = desc();
                    d.raster.polygon_mode = vk::PolygonMode::LINE;
                    d
                },
                vec![Part::PreRaster],
            ),
            (
                {
                    let mut d = desc();
                    d.raster.line = Some(crate::convert::state::LineMode::AlphaAntialiased);
                    d
                },
                vec![Part::PreRaster],
            ),
            (
                {
                    let mut d = desc();
                    d.blend.logic_op = Some(vk::LogicOp::XOR);
                    d
                },
                vec![Part::Output],
            ),
            (
                {
                    let mut d = desc();
                    let ps = (**d.pixel.as_ref().unwrap())
                        .clone()
                        .with_static_samplers(vec![StaticSampler::default()]);
                    d.pixel = Some(Arc::new(ps));
                    d
                },
                vec![Part::Fragment],
            ),
            (
                {
                    let mut d = desc();
                    let ps = (**d.pixel.as_ref().unwrap())
                        .clone()
                        .with_subgroup_size(Some(64));
                    d.pixel = Some(Arc::new(ps));
                    d
                },
                vec![Part::Fragment],
            ),
            (
                {
                    let mut d = desc();
                    d.targets.colors = vec![vk::Format::R16G16B16A16_SFLOAT];
                    d
                },
                vec![Part::Output],
            ),
            (
                {
                    let mut d = desc();
                    d.targets.depth = vk::Format::D24_UNORM_S8_UINT;
                    d.targets.stencil = vk::Format::D24_UNORM_S8_UINT;
                    d
                },
                vec![Part::Output],
            ),
            (
                {
                    let mut d = desc();
                    if let Geometry::Vertex { primitive, .. } = &mut d.geometry {
                        *primitive = PrimitiveClass::Line;
                    }
                    d
                },
                vec![Part::VertexInput],
            ),
            (
                {
                    let mut d = desc();
                    d.multisample.sample_shading = true;
                    d
                },
                vec![Part::Fragment, Part::Output],
            ),
        ];
        for (i, (d, parts)) in cases.iter().enumerate() {
            let got = changed(&base, &split(d, &dynamics, FLAVOUR));
            assert_eq!(&got, parts, "case {i}");
        }
        // Without the extended dynamic states, the state that would have
        // been dynamic splits the part it belongs to and only that one.
        let core = Dynamics::core();
        let base = split(&desc(), &core, FLAVOUR);
        let mut d = desc();
        d.raster.depth_clip = false;
        assert_eq!(
            changed(&base, &split(&d, &core, FLAVOUR)),
            [Part::PreRaster]
        );
        let mut d = desc();
        if let Geometry::Vertex { input, .. } = &mut d.geometry {
            input.attributes[0].offset = 12;
        }
        assert_eq!(
            changed(&base, &split(&d, &core, FLAVOUR)),
            [Part::VertexInput]
        );
        let mut d = desc();
        d.multisample.samples = vk::SampleCountFlags::TYPE_4;
        assert_eq!(changed(&base, &split(&d, &core, FLAVOUR)), [Part::Output]);
    }

    #[test]
    fn without_dynamic_blend_state_only_the_output_key_follows_the_blend_state() {
        let mut caps = Caps {
            vertex_input_dynamic_state: true,
            dynamic_state3: DynamicState3 {
                rasterization_samples: true,
                sample_mask: true,
                alpha_to_coverage_enable: true,
                depth_clamp_enable: true,
                ..DynamicState3::default()
            },
            ..Caps::default()
        };
        assert!(!caps.dynamic_state3.whole_fragment_output());
        let dynamics = Dynamics::of(&caps);
        let base = split(&desc(), &dynamics, FLAVOUR);
        let blends = [
            AttachmentBlend {
                enable: true,
                ..AttachmentBlend::default()
            },
            AttachmentBlend {
                write_mask: vk::ColorComponentFlags::R,
                ..AttachmentBlend::default()
            },
            AttachmentBlend {
                src_alpha: vk::BlendFactor::ZERO,
                ..AttachmentBlend::default()
            },
        ];
        for (i, blend) in blends.into_iter().enumerate() {
            let mut d = desc();
            d.blend.attachments = vec![blend];
            assert_eq!(
                changed(&base, &split(&d, &dynamics, FLAVOUR)),
                [Part::Output],
                "blend {i}"
            );
        }
        // The same blend states share everything once they are dynamic.
        caps.dynamic_state3.color_blend_enable = true;
        caps.dynamic_state3.color_blend_equation = true;
        caps.dynamic_state3.color_write_mask = true;
        let dynamics = Dynamics::of(&caps);
        let base = split(&desc(), &dynamics, FLAVOUR);
        for blend in blends {
            let mut d = desc();
            d.blend.attachments = vec![blend];
            assert_eq!(split(&d, &dynamics, FLAVOUR), base);
        }
    }

    #[test]
    fn the_flavour_of_the_libraries_is_in_every_key() {
        let a = split(&desc(), &full(), FLAVOUR);
        let b = split(
            &desc(),
            &full(),
            Flavour {
                descriptor_buffer: false,
                ..FLAVOUR
            },
        );
        assert_eq!(changed(&a, &b), Part::ALL);
    }

    #[test]
    fn a_mesh_pipeline_has_no_vertex_input_part_nor_its_dynamic_states() {
        let mut d = desc();
        d.geometry = Geometry::Mesh {
            shader: shader(Stage::Mesh, 5),
        };
        let parts = split(&d, &full(), FLAVOUR);
        assert_eq!(parts.vertex_input, None);
        let states = all_dynamic_states(&d, &full());
        for s in [
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::VERTEX_INPUT_EXT,
            vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
        ] {
            assert!(!states.contains(&s), "{}", s.as_raw());
        }
    }

    /// Where the vertex input is not dynamic, the strides are, but only
    /// of a pipeline whose input layout names a buffer: the state asks for
    /// vertex buffers bound with strides before every draw
    /// (VUID-vkCmdDraw-pStrides-04913), and a draw of a pipeline without
    /// vertex input binds none.
    #[test]
    fn strides_are_dynamic_only_where_the_input_layout_names_a_buffer() {
        let fixed = Dynamics {
            vertex_input: false,
            ..full()
        };
        let stride = vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE;
        let with = all_dynamic_states(&desc(), &fixed);
        assert!(with.contains(&stride));
        assert!(!with.contains(&vk::DynamicState::VERTEX_INPUT_EXT));
        let mut none = desc();
        let Geometry::Vertex { input, .. } = &mut none.geometry else {
            unreachable!("a vertex pipeline")
        };
        input.bindings.clear();
        input.attributes.clear();
        let without = all_dynamic_states(&none, &fixed);
        assert!(!without.contains(&stride));
        assert!(!without.contains(&vk::DynamicState::VERTEX_INPUT_EXT));
        assert!(without.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
        // Dynamic vertex input is declared either way.
        assert!(all_dynamic_states(&none, &full()).contains(&vk::DynamicState::VERTEX_INPUT_EXT));
    }

    #[test]
    fn depth_clip_is_its_own_state_where_the_device_sets_it_apart_from_clamping() {
        let with_clip = |dynamic: bool| {
            Dynamics::of(&Caps {
                depth_clip_enable: true,
                dynamic_state3: DynamicState3 {
                    depth_clamp_enable: dynamic,
                    depth_clip_enable: dynamic,
                    ..DynamicState3::default()
                },
                ..Caps::default()
            })
        };
        let mut unclipped = desc();
        unclipped.raster.depth_clip = false;
        // Dynamic: clipping is set at the draw, clamping is always on, and
        // the libraries are shared.
        let d = with_clip(true);
        assert!(d.clip_control && d.depth_clip && !d.depth_clamp);
        let states = dynamic_states(Part::PreRaster, &desc(), &d);
        assert!(states.contains(&vk::DynamicState::DEPTH_CLIP_ENABLE_EXT));
        assert!(!states.contains(&vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT));
        assert_eq!(split(&desc(), &d, FLAVOUR), split(&unclipped, &d, FLAVOUR));
        // Static: only the pre-rasterization part splits.
        let d = with_clip(false);
        assert!(d.clip_control && !d.depth_clip && !d.depth_clamp);
        assert_eq!(
            changed(
                &split(&desc(), &d, FLAVOUR),
                &split(&unclipped, &d, FLAVOUR)
            ),
            [Part::PreRaster]
        );
        // A library made with clipping set apart is not one made without,
        // though its state is the same.
        let without = Dynamics {
            clip_control: false,
            ..d
        };
        assert_eq!(
            changed(
                &split(&desc(), &d, FLAVOUR),
                &split(&desc(), &without, FLAVOUR)
            ),
            [Part::PreRaster]
        );
    }

    #[test]
    fn every_dynamic_state_is_declared_by_one_part_only() {
        for d in [full(), Dynamics::core()] {
            let states = all_dynamic_states(&desc(), &d);
            let mut unique = states.clone();
            unique.sort_by_key(|s| s.as_raw());
            unique.dedup();
            assert_eq!(unique.len(), states.len());
        }
    }
}
