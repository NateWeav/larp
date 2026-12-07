//! D3D12's fixed-function state read into Vulkan's.
//!
//! Each D3D12 enum has a total function here, with a stated answer for a
//! value D3D12 does not define (the runtime would have refused it; the
//! answer is the harmless one, not a guess at intent). The descriptions
//! are read into plain values that hash, so a pipeline's key is built from
//! them; values Vulkan ignores in a state (blend factors of an attachment
//! that does not blend, stencil ops with the test off) are set to one
//! value, so two D3D12 descriptions that draw alike make one key.

use std::ffi::CStr;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::{F32, debug_struct, format};

// ---------------------------------------------------------------------
// The enums.

/// `D3D12_COMPARISON_FUNC`. `NONE` (a sampler that does not compare, a
/// depth test that is off) and values D3D12 does not define read as
/// `NEVER`.
pub fn compare_op(func: D3D12_COMPARISON_FUNC) -> vk::CompareOp {
    match func.0 {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::NEVER,
    }
}

/// `D3D12_STENCIL_OP`; undefined values keep the stencil.
pub fn stencil_op(op: D3D12_STENCIL_OP) -> vk::StencilOp {
    match op.0 {
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

/// `D3D12_BLEND`. One table serves the colour and the alpha factors: a
/// colour factor in the alpha equation takes its alpha in both APIs
/// (`CONSTANT_COLOR` there is the blend factor's alpha), and
/// `ALPHA_FACTOR` is `CONSTANT_ALPHA` in both equations. Undefined values
/// read as `ZERO`.
pub fn blend_factor(blend: D3D12_BLEND) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match blend.0 {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ZERO,
    }
}

/// `D3D12_BLEND_OP`; undefined values add. `MIN` and `MAX` ignore the
/// factors in both APIs.
pub fn blend_op(op: D3D12_BLEND_OP) -> vk::BlendOp {
    match op.0 {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// `D3D12_LOGIC_OP` (D3D12's names: `AND_REVERSE` is `s & !d` in both,
/// `AND_INVERTED` is `!s & d`). Undefined values copy.
pub fn logic_op(op: D3D12_LOGIC_OP) -> vk::LogicOp {
    use vk::LogicOp as L;
    match op.0 {
        0 => L::CLEAR,
        1 => L::SET,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        _ => L::COPY,
    }
}

/// `D3D12_FILL_MODE`; undefined values fill.
pub fn polygon_mode(fill: D3D12_FILL_MODE) -> vk::PolygonMode {
    match fill.0 {
        2 => vk::PolygonMode::LINE,
        _ => vk::PolygonMode::FILL,
    }
}

/// `D3D12_CULL_MODE`; undefined values cull nothing.
pub fn cull_mode(cull: D3D12_CULL_MODE) -> vk::CullModeFlags {
    match cull.0 {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

/// The front face for D3D12's `FrontCounterClockwise`. Both APIs decide
/// winding in framebuffer coordinates, Y down; with the viewport's Y
/// flipped by a negative height ([`viewport`]) the vertices land where
/// D3D12 puts them, so the winding needs no flip.
pub fn front_face(counter_clockwise: bool) -> vk::FrontFace {
    if counter_clockwise {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    }
}

// ---------------------------------------------------------------------
// Blending.

/// One colour attachment's blending and write mask.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Attachment {
    pub blend: bool,
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
    pub write_mask: vk::ColorComponentFlags,
}

debug_struct!(Attachment { blend; src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op, write_mask });

impl Attachment {
    /// No blending, every channel written: what a factor that does not
    /// blend is set to.
    pub const OPAQUE: Attachment = Attachment {
        blend: false,
        src_color: vk::BlendFactor::ONE,
        dst_color: vk::BlendFactor::ZERO,
        color_op: vk::BlendOp::ADD,
        src_alpha: vk::BlendFactor::ONE,
        dst_alpha: vk::BlendFactor::ZERO,
        alpha_op: vk::BlendOp::ADD,
        write_mask: vk::ColorComponentFlags::RGBA,
    };

    /// Whether the attachment reads the shader's second output.
    pub fn dual_source(&self) -> bool {
        use vk::BlendFactor as B;
        self.blend
            && [
                self.src_color,
                self.dst_color,
                self.src_alpha,
                self.dst_alpha,
            ]
            .iter()
            .any(|f| {
                matches!(
                    *f,
                    B::SRC1_COLOR
                        | B::ONE_MINUS_SRC1_COLOR
                        | B::SRC1_ALPHA
                        | B::ONE_MINUS_SRC1_ALPHA
                )
            })
    }
}

/// `D3D12_BLEND_DESC` as Vulkan has it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Blend {
    pub alpha_to_coverage: bool,
    /// The pipeline's logic op, from render target 0 (D3D12 takes it from
    /// there). Vulkan applies it to every integer and normalised
    /// attachment and to none of the float or sRGB ones, which is D3D12's
    /// rule for the formats a logic op is defined on.
    pub logic_op: Option<vk::LogicOp>,
    /// All eight; the caller takes the first as many as the pipeline has
    /// render targets, and gives a target of format `UNKNOWN` a write mask
    /// of nothing.
    pub attachments: [Attachment; 8],
    /// Attachment 0 blends with the shader's second output: the fragment
    /// shader's output 0 then has index 0 and 1, and Vulkan allows one
    /// attachment (`maxFragmentDualSrcAttachments`), as D3D12 does.
    pub dual_source: bool,
}

debug_struct!(Blend { alpha_to_coverage, attachments, dual_source; logic_op });

/// `D3D12_BLEND_DESC` as Vulkan has it. Without `IndependentBlendEnable`
/// every attachment takes render target 0's state, as D3D12 does. What
/// remains the caller's: the blend constants (`OMSetBlendFactor`, dynamic
/// in Vulkan), the sample mask, and a target whose format reads alpha as 1
/// (`B8G8R8X8`, [`format::Support::Swizzled`]), whose destination alpha
/// factors D3D12 reads as 1 and Vulkan reads from memory.
pub fn blend(desc: &D3D12_BLEND_DESC) -> Blend {
    let attachment = |rt: &D3D12_RENDER_TARGET_BLEND_DESC| {
        let write_mask =
            vk::ColorComponentFlags::from_raw(u32::from(rt.RenderTargetWriteMask) & 0xf);
        if !rt.BlendEnable.as_bool() {
            return Attachment {
                write_mask,
                ..Attachment::OPAQUE
            };
        }
        Attachment {
            blend: true,
            src_color: blend_factor(rt.SrcBlend),
            dst_color: blend_factor(rt.DestBlend),
            color_op: blend_op(rt.BlendOp),
            src_alpha: blend_factor(rt.SrcBlendAlpha),
            dst_alpha: blend_factor(rt.DestBlendAlpha),
            alpha_op: blend_op(rt.BlendOpAlpha),
            write_mask,
        }
    };
    let independent = desc.IndependentBlendEnable.as_bool();
    let attachments =
        std::array::from_fn(|i| attachment(&desc.RenderTarget[if independent { i } else { 0 }]));
    let rt0 = &desc.RenderTarget[0];
    Blend {
        alpha_to_coverage: desc.AlphaToCoverageEnable.as_bool(),
        logic_op: rt0.LogicOpEnable.as_bool().then(|| logic_op(rt0.LogicOp)),
        dual_source: attachments[0].dual_source(),
        attachments,
    }
}

// ---------------------------------------------------------------------
// Rasterization.

/// How lines are drawn (`VK_EXT_line_rasterization`'s modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LineMode {
    /// Bresenham lines (`BRESENHAM`).
    Aliased,
    /// Smooth lines with coverage in alpha (`RECTANGULAR_SMOOTH`).
    AlphaAntialiased,
    /// Lines drawn as quadrilaterals (`RECTANGULAR`): D3D12's wide ones are
    /// 1.4 pixels across, its narrow ones 1; Vulkan's are as wide as the
    /// line width, which is 1 here, so the wide ones are drawn narrower.
    Quadrilateral { wide: bool },
}

impl LineMode {
    pub fn vk(self) -> vk::LineRasterizationModeKHR {
        match self {
            LineMode::Aliased => vk::LineRasterizationModeKHR::BRESENHAM,
            LineMode::AlphaAntialiased => vk::LineRasterizationModeKHR::RECTANGULAR_SMOOTH,
            LineMode::Quadrilateral { .. } => vk::LineRasterizationModeKHR::RECTANGULAR,
        }
    }
}

/// Depth bias as D3D12 gives it.
///
/// # The constant factor
///
/// D3D12 counts `DepthBias` in units of `r`, "the minimum representable
/// value > 0 in the depth-buffer format converted to float32" for UNORM
/// depth (D3D11.3 functional specification, 15.10 "Depth Bias"), that is
/// `1 / (2^n - 1)` for `n` bits, and for float depth in units of
/// `2^(e - 23)` where `e` is the largest exponent of the primitive's depth.
/// Vulkan counts `depthBiasConstantFactor` in units of the format's
/// "minimum resolvable difference" `r` (the specification's "Depth Bias"):
/// for float depth exactly `2^(e - n)` with `n` = 23 mantissa bits, the
/// same as D3D12's; for UNORM depth at most `2 × 2^-n`, the
/// implementation's choice, unless `VK_EXT_depth_bias_control` is enabled
/// with `depthBiasExact` and the representation
/// `LEAST_REPRESENTABLE_VALUE_FORMAT`, which make it exactly `2^-n`.
///
/// So the factor for float depth (and for no depth target) is `DepthBias`
/// as it is, and for UNORM depth `DepthBias × 2^n / (2^n - 1)` under
/// `depthBiasExact` ([`depth_bias_constant`]). Without that extension a
/// driver may use twice the unit; DXVK and vkd3d-proton pass `DepthBias`
/// unscaled and live with it. The difference of the two UNORM units is
/// a relative `2^-24` for 24-bit depth (below a float's precision) and
/// `2^-16` for 16-bit depth.
///
/// The slope factor and the clamp are the same in both APIs: the bias is
/// `m × SlopeScaledDepthBias + r × DepthBias`, clamped from above by a
/// positive clamp and from below by a negative one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthBias {
    /// D3D12 applies a bias whenever one is given; Vulkan wants it enabled
    /// (`depthBiasEnable`, dynamic in 1.3).
    pub enable: bool,
    /// D3D12's `DepthBias`, in its units (see above).
    pub constant: F32,
    pub clamp: F32,
    pub slope: F32,
}

/// The `depthBiasConstantFactor` for D3D12's `depth_bias` with a depth
/// target of format `dsv` (`UNKNOWN` without one), for a device with
/// `VK_EXT_depth_bias_control`'s `depthBiasExact` enabled and the
/// representation `LEAST_REPRESENTABLE_VALUE_FORMAT` ([`DepthBias`]).
pub fn depth_bias_constant(depth_bias: f32, dsv: DXGI_FORMAT) -> f32 {
    let bits = match dsv.0 {
        // D24_UNORM_S8_UINT and its family.
        44..=47 => 24,
        // D16_UNORM.
        55 => 16,
        _ => return depth_bias,
    };
    let scale = f64::from(1u32 << bits) / f64::from((1u32 << bits) - 1);
    (f64::from(depth_bias) * scale) as f32
}

/// `D3D12_RASTERIZER_DESC` (and its later forms) as Vulkan has it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Raster {
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    /// Always on: D3D12 clamps every fragment's depth to the viewport's
    /// range, clipped or not. Vulkan does that with `depthClampEnable`.
    pub depth_clamp: bool,
    /// D3D12's `DepthClipEnable`, for `VK_EXT_depth_clip_enable`'s
    /// `depthClipEnable`. A device without that extension clips exactly
    /// when it does not clamp: the caller sets `depthClampEnable` to
    /// `!depth_clip` there, and fragments a clipped primitive writes past
    /// the range are then not clamped.
    pub depth_clip: bool,
    pub depth_bias: DepthBias,
    /// Overestimating conservative rasterization
    /// (`VK_EXT_conservative_rasterization`, with an extra size of 0).
    pub conservative: bool,
    pub line: LineMode,
    /// D3D12's `ForcedSampleCount`: rasterising at a sample count of its
    /// own with no depth target. Vulkan has that only with
    /// `VK_EXT_multisampled_render_to_single_sampled` or mixed-sample
    /// extensions; a caller without them refuses a nonzero count.
    pub forced_sample_count: u32,
}

debug_struct!(Raster { depth_clamp, depth_clip, depth_bias, conservative, line, forced_sample_count; polygon_mode, cull_mode, front_face });

#[allow(clippy::too_many_arguments)]
fn raster_from(
    fill: D3D12_FILL_MODE,
    cull: D3D12_CULL_MODE,
    counter_clockwise: bool,
    depth_bias: f32,
    clamp: f32,
    slope: f32,
    clip: bool,
    line: LineMode,
    forced: u32,
    conservative: D3D12_CONSERVATIVE_RASTERIZATION_MODE,
) -> Raster {
    Raster {
        polygon_mode: polygon_mode(fill),
        cull_mode: cull_mode(cull),
        front_face: front_face(counter_clockwise),
        depth_clamp: true,
        depth_clip: clip,
        depth_bias: DepthBias {
            enable: depth_bias != 0.0 || slope != 0.0,
            constant: F32(depth_bias),
            clamp: F32(clamp),
            slope: F32(slope),
        },
        conservative: conservative.0 == 1,
        line,
        forced_sample_count: forced,
    }
}

/// D3D12's line mode of the first two rasterizer descriptions, from their
/// two flags (the table in `D3D12_RASTERIZER_DESC`'s documentation):
/// multisampling draws quadrilaterals, anti-aliasing without it smooth
/// lines, neither Bresenham lines.
fn line_from_flags(multisample: bool, antialiased: bool) -> LineMode {
    match (multisample, antialiased) {
        (true, _) => LineMode::Quadrilateral { wide: true },
        (false, true) => LineMode::AlphaAntialiased,
        (false, false) => LineMode::Aliased,
    }
}

/// `D3D12_RASTERIZER_DESC`.
pub fn raster(d: &D3D12_RASTERIZER_DESC) -> Raster {
    raster_from(
        d.FillMode,
        d.CullMode,
        d.FrontCounterClockwise.as_bool(),
        d.DepthBias as f32,
        d.DepthBiasClamp,
        d.SlopeScaledDepthBias,
        d.DepthClipEnable.as_bool(),
        line_from_flags(
            d.MultisampleEnable.as_bool(),
            d.AntialiasedLineEnable.as_bool(),
        ),
        d.ForcedSampleCount,
        d.ConservativeRaster,
    )
}

/// `D3D12_RASTERIZER_DESC1`: a float depth bias.
pub fn raster1(d: &D3D12_RASTERIZER_DESC1) -> Raster {
    raster_from(
        d.FillMode,
        d.CullMode,
        d.FrontCounterClockwise.as_bool(),
        d.DepthBias,
        d.DepthBiasClamp,
        d.SlopeScaledDepthBias,
        d.DepthClipEnable.as_bool(),
        line_from_flags(
            d.MultisampleEnable.as_bool(),
            d.AntialiasedLineEnable.as_bool(),
        ),
        d.ForcedSampleCount,
        d.ConservativeRaster,
    )
}

/// `D3D12_RASTERIZER_DESC2`: the line mode named. Undefined modes draw
/// aliased lines.
pub fn raster2(d: &D3D12_RASTERIZER_DESC2) -> Raster {
    let line = match d.LineRasterizationMode.0 {
        1 => LineMode::AlphaAntialiased,
        2 => LineMode::Quadrilateral { wide: true },
        3 => LineMode::Quadrilateral { wide: false },
        _ => LineMode::Aliased,
    };
    raster_from(
        d.FillMode,
        d.CullMode,
        d.FrontCounterClockwise.as_bool(),
        d.DepthBias,
        d.DepthBiasClamp,
        d.SlopeScaledDepthBias,
        d.DepthClipEnable.as_bool(),
        line,
        d.ForcedSampleCount,
        d.ConservativeRaster,
    )
}

// ---------------------------------------------------------------------
// Depth and stencil.

/// One face's stencil state.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail_op: vk::StencilOp,
    pub pass_op: vk::StencilOp,
    pub depth_fail_op: vk::StencilOp,
    pub compare_op: vk::CompareOp,
    /// D3D12's read mask.
    pub compare_mask: u32,
    pub write_mask: u32,
}

debug_struct!(StencilFace { compare_mask, write_mask; fail_op, pass_op, depth_fail_op, compare_op });

impl StencilFace {
    /// What a face is with the stencil test off.
    pub const OFF: StencilFace = StencilFace {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::KEEP,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0,
        write_mask: 0,
    };
}

/// `D3D12_DEPTH_STENCIL_DESC` (and its later forms) as Vulkan has it. The
/// stencil reference and the depth bounds are dynamic in both APIs
/// (`OMSetStencilRef`, `OMSetDepthBounds`) and the caller's.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    pub depth_test: bool,
    /// Off whenever the test is: D3D12's `DepthEnable` off writes nothing.
    pub depth_write: bool,
    /// `ALWAYS` with the test off.
    pub depth_compare: vk::CompareOp,
    pub stencil_test: bool,
    /// Both faces [`StencilFace::OFF`] with the test off.
    pub front: StencilFace,
    pub back: StencilFace,
    /// `depthBoundsTestEnable` (Vulkan's `depthBounds` feature).
    pub depth_bounds_test: bool,
}

debug_struct!(DepthStencil { depth_test, depth_write, stencil_test, front, back, depth_bounds_test; depth_compare });

fn face(op: &D3D12_DEPTH_STENCILOP_DESC, read: u8, write: u8) -> StencilFace {
    StencilFace {
        fail_op: stencil_op(op.StencilFailOp),
        pass_op: stencil_op(op.StencilPassOp),
        depth_fail_op: stencil_op(op.StencilDepthFailOp),
        compare_op: compare_op(op.StencilFunc),
        compare_mask: u32::from(read),
        write_mask: u32::from(write),
    }
}

#[allow(clippy::too_many_arguments)]
fn depth_stencil_from(
    depth: bool,
    write: D3D12_DEPTH_WRITE_MASK,
    func: D3D12_COMPARISON_FUNC,
    stencil: bool,
    front: StencilFace,
    back: StencilFace,
    bounds: bool,
) -> DepthStencil {
    DepthStencil {
        depth_test: depth,
        depth_write: depth && write.0 == 1,
        depth_compare: if depth {
            compare_op(func)
        } else {
            vk::CompareOp::ALWAYS
        },
        stencil_test: stencil,
        front: if stencil { front } else { StencilFace::OFF },
        back: if stencil { back } else { StencilFace::OFF },
        depth_bounds_test: bounds,
    }
}

/// `D3D12_DEPTH_STENCIL_DESC`.
pub fn depth_stencil(d: &D3D12_DEPTH_STENCIL_DESC) -> DepthStencil {
    let (r, w) = (d.StencilReadMask, d.StencilWriteMask);
    depth_stencil_from(
        d.DepthEnable.as_bool(),
        d.DepthWriteMask,
        d.DepthFunc,
        d.StencilEnable.as_bool(),
        face(&d.FrontFace, r, w),
        face(&d.BackFace, r, w),
        false,
    )
}

/// `D3D12_DEPTH_STENCIL_DESC1`: the depth bounds test.
pub fn depth_stencil1(d: &D3D12_DEPTH_STENCIL_DESC1) -> DepthStencil {
    let (r, w) = (d.StencilReadMask, d.StencilWriteMask);
    depth_stencil_from(
        d.DepthEnable.as_bool(),
        d.DepthWriteMask,
        d.DepthFunc,
        d.StencilEnable.as_bool(),
        face(&d.FrontFace, r, w),
        face(&d.BackFace, r, w),
        d.DepthBoundsTestEnable.as_bool(),
    )
}

/// `D3D12_DEPTH_STENCIL_DESC2`: masks per face.
pub fn depth_stencil2(d: &D3D12_DEPTH_STENCIL_DESC2) -> DepthStencil {
    let face1 = |f: &D3D12_DEPTH_STENCILOP_DESC1| {
        face(
            &D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: f.StencilFailOp,
                StencilDepthFailOp: f.StencilDepthFailOp,
                StencilPassOp: f.StencilPassOp,
                StencilFunc: f.StencilFunc,
            },
            f.StencilReadMask,
            f.StencilWriteMask,
        )
    };
    depth_stencil_from(
        d.DepthEnable.as_bool(),
        d.DepthWriteMask,
        d.DepthFunc,
        d.StencilEnable.as_bool(),
        face1(&d.FrontFace),
        face1(&d.BackFace),
        d.DepthBoundsTestEnable.as_bool(),
    )
}

// ---------------------------------------------------------------------
// Topology.

/// What a pipeline's primitives are, which is what a Vulkan pipeline (or
/// its vertex input library) is made for; the topology within the class
/// is dynamic (`vkCmdSetPrimitiveTopology`, core in 1.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TopologyClass {
    Point,
    Line,
    Triangle,
    Patch,
}

impl TopologyClass {
    /// A topology of the class, for the pipeline's creation.
    pub fn vk(self) -> vk::PrimitiveTopology {
        match self {
            TopologyClass::Point => vk::PrimitiveTopology::POINT_LIST,
            TopologyClass::Line => vk::PrimitiveTopology::LINE_LIST,
            TopologyClass::Triangle => vk::PrimitiveTopology::TRIANGLE_LIST,
            TopologyClass::Patch => vk::PrimitiveTopology::PATCH_LIST,
        }
    }
}

/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`; `None` for `UNDEFINED` (which a
/// graphics pipeline does not have) and undefined values.
pub fn topology_class(t: D3D12_PRIMITIVE_TOPOLOGY_TYPE) -> Option<TopologyClass> {
    match t.0 {
        1 => Some(TopologyClass::Point),
        2 => Some(TopologyClass::Line),
        3 => Some(TopologyClass::Triangle),
        4 => Some(TopologyClass::Patch),
        _ => None,
    }
}

/// A draw's topology.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Topology {
    pub vk: vk::PrimitiveTopology,
    pub class: TopologyClass,
    /// A patch list's control points (1 to 32, dynamic with
    /// `extendedDynamicState2PatchControlPoints`), 0 otherwise.
    pub control_points: u32,
    /// A strip or fan, where an index can restart it.
    pub strip: bool,
}

debug_struct!(Topology { class, control_points, strip; vk });

/// `D3D_PRIMITIVE_TOPOLOGY` (`IASetPrimitiveTopology`); `None` for
/// `UNDEFINED` and undefined values.
pub fn topology(t: D3D_PRIMITIVE_TOPOLOGY) -> Option<Topology> {
    use TopologyClass::{Line, Patch, Point, Triangle};
    use vk::PrimitiveTopology as P;
    let (vk, class, strip) = match t.0 {
        1 => (P::POINT_LIST, Point, false),
        2 => (P::LINE_LIST, Line, false),
        3 => (P::LINE_STRIP, Line, true),
        4 => (P::TRIANGLE_LIST, Triangle, false),
        5 => (P::TRIANGLE_STRIP, Triangle, true),
        6 => (P::TRIANGLE_FAN, Triangle, true),
        10 => (P::LINE_LIST_WITH_ADJACENCY, Line, false),
        11 => (P::LINE_STRIP_WITH_ADJACENCY, Line, true),
        12 => (P::TRIANGLE_LIST_WITH_ADJACENCY, Triangle, false),
        13 => (P::TRIANGLE_STRIP_WITH_ADJACENCY, Triangle, true),
        n @ 33..=64 => {
            return Some(Topology {
                vk: P::PATCH_LIST,
                class: Patch,
                control_points: n as u32 - 32,
                strip: false,
            });
        }
        _ => return None,
    };
    Some(Topology {
        vk,
        class,
        control_points: 0,
        strip,
    })
}

/// `primitiveRestartEnable` for a draw of `topology` with the pipeline's
/// `IBStripCutValue`. D3D12 cuts strips at the all-ones index of the index
/// buffer's format (the value must match the format) and lists never;
/// Vulkan restarts at the all-ones index of the bound index type, and on
/// lists only with a feature this host does not ask for, so restart is on
/// for strips with a cut value only. It is dynamic in Vulkan 1.3, so the
/// caller sets it per draw.
pub fn primitive_restart(cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE, topology: &Topology) -> bool {
    cut.0 != 0 && topology.strip
}

// ---------------------------------------------------------------------
// Vertex input.

/// `D3D12_INPUT_ELEMENT_DESC`, owned.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InputElement {
    pub semantic: String,
    pub index: u32,
    /// The DXGI format.
    pub format: u32,
    pub slot: u32,
    /// `D3D12_APPEND_ALIGNED_ELEMENT` (all ones) or the offset.
    pub offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

/// The elements of an input layout, owned.
///
/// # Safety
///
/// Each element's `SemanticName` points at a NUL-terminated string (or is
/// null, read as an empty name).
pub unsafe fn input_elements(descs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<InputElement> {
    descs
        .iter()
        .map(|d| {
            let semantic = if d.SemanticName.is_null() {
                String::new()
            } else {
                // SAFETY: the caller's promise: a NUL-terminated string.
                unsafe { CStr::from_ptr(d.SemanticName.0.cast()) }
                    .to_string_lossy()
                    .into_owned()
            };
            InputElement {
                semantic,
                index: d.SemanticIndex,
                format: d.Format.0 as u32,
                slot: d.InputSlot,
                offset: d.AlignedByteOffset,
                per_instance: d.InputSlotClass.0 == 1,
                step_rate: d.InstanceDataStepRate,
            }
        })
        .collect()
}

/// A vertex buffer binding. Its stride is set with the buffer
/// (`vkCmdBindVertexBuffers2` with dynamic strides), as D3D12 sets it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexBinding {
    /// The input slot.
    pub binding: u32,
    pub rate: vk::VertexInputRate,
    /// Instances per element: 1 for per-vertex data, D3D12's step rate for
    /// per-instance data. A divisor other than 1 needs
    /// `VK_EXT_vertex_attribute_divisor` (0, every instance reading the
    /// first element, its `vertexAttributeInstanceRateZeroDivisor`).
    pub divisor: u32,
}

debug_struct!(VertexBinding { binding, divisor; rate });

/// A vertex attribute.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
}

debug_struct!(VertexAttribute { location, binding, offset; format });

/// An input layout as Vulkan has it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VertexInput {
    /// By slot.
    pub bindings: Vec<VertexBinding>,
    /// By location.
    pub attributes: Vec<VertexAttribute>,
}

/// `D3D12_APPEND_ALIGNED_ELEMENT`.
pub const APPEND_ALIGNED: u32 = u32::MAX;

/// The input layout `elements` for a vertex shader that reads `inputs`
/// (`larp_bind::Notes::inputs`: semantic name, index, location).
///
/// An element's offset `D3D12_APPEND_ALIGNED_ELEMENT` follows the previous
/// element of its slot, aligned to its format's size or 4 bytes, whichever
/// is less (as vkd3d-proton and the D3D runtime place it), every element
/// of the layout counting whether the shader reads it or not. Elements
/// match inputs by name, without regard to case as D3D12 matches, and
/// index; elements the shader does not read are dropped, and an input
/// without an element is an error (D3D12 refuses such a pipeline).
///
/// A slot's elements share one rate and step rate (Vulkan binds rates per
/// buffer; D3D12 wants it too). Slots are D3D12's 0 to 31; Vulkan's
/// `maxVertexInputBindings` is at least 16, which the caller checks.
pub fn vertex_input(
    elements: &[InputElement],
    inputs: &[(String, u32, u32)],
) -> Result<VertexInput> {
    let mut ends = [0u32; 32];
    let mut bindings: Vec<VertexBinding> = Vec::new();
    let mut attributes: Vec<VertexAttribute> = Vec::new();
    for e in elements {
        ensure!(
            e.slot < 32,
            "{}{}: input slot {}",
            e.semantic,
            e.index,
            e.slot
        );
        let bytes = format::info(DXGI_FORMAT(e.format as i32)).block_bytes;
        let offset = if e.offset == APPEND_ALIGNED {
            ends[e.slot as usize].next_multiple_of(bytes.clamp(1, 4))
        } else {
            e.offset
        };
        ends[e.slot as usize] = offset
            .checked_add(bytes)
            .with_context(|| format!("{}{}: an offset past 2^32", e.semantic, e.index))?;
        let Some(&(_, _, location)) = inputs
            .iter()
            .find(|(name, index, _)| *index == e.index && name.eq_ignore_ascii_case(&e.semantic))
        else {
            continue;
        };
        let format = format::vertex_format(DXGI_FORMAT(e.format as i32))
            .with_context(|| format!("{}{}", e.semantic, e.index))?;
        let binding = VertexBinding {
            binding: e.slot,
            rate: if e.per_instance {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            },
            divisor: if e.per_instance { e.step_rate } else { 1 },
        };
        match bindings.iter().find(|b| b.binding == e.slot) {
            Some(b) if *b != binding => bail!(
                "{}{}: slot {} holds per-vertex and per-instance data, or two step rates",
                e.semantic,
                e.index,
                e.slot
            ),
            Some(_) => {}
            None => bindings.push(binding),
        }
        ensure!(
            attributes.iter().all(|a| a.location != location),
            "{}{}: two elements for location {location}",
            e.semantic,
            e.index
        );
        attributes.push(VertexAttribute {
            location,
            binding: e.slot,
            format,
            offset,
        });
    }
    for (name, index, location) in inputs {
        ensure!(
            attributes.iter().any(|a| a.location == *location),
            "the shader reads {name}{index}, which the input layout lacks"
        );
    }
    bindings.sort_by_key(|b| b.binding);
    attributes.sort_by_key(|a| a.location);
    Ok(VertexInput {
        bindings,
        attributes,
    })
}

// ---------------------------------------------------------------------
// Samplers.

/// A sampler's border as D3D12 names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BorderDesc {
    /// `D3D12_STATIC_BORDER_COLOR`.
    Static(u32),
    /// The colour of a heap sampler.
    Float([F32; 4]),
    /// The colour of a heap sampler with `D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR`.
    Uint([u32; 4]),
}

/// Any of D3D12's sampler descriptions, as plain values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: F32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: BorderDesc,
    pub min_lod: F32,
    pub max_lod: F32,
    /// `D3D12_SAMPLER_FLAGS`.
    pub flags: u32,
}

impl From<&D3D12_SAMPLER_DESC> for SamplerDesc {
    fn from(d: &D3D12_SAMPLER_DESC) -> Self {
        SamplerDesc {
            filter: d.Filter.0 as u32,
            address: [
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
            ],
            mip_lod_bias: F32(d.MipLODBias),
            max_anisotropy: d.MaxAnisotropy,
            comparison: d.ComparisonFunc.0 as u32,
            border: BorderDesc::Float(d.BorderColor.map(F32)),
            min_lod: F32(d.MinLOD),
            max_lod: F32(d.MaxLOD),
            flags: 0,
        }
    }
}

impl From<&D3D12_SAMPLER_DESC2> for SamplerDesc {
    fn from(d: &D3D12_SAMPLER_DESC2) -> Self {
        let uint = d.Flags.0 & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR.0 != 0;
        // SAFETY: the union's two members are four 32-bit values each;
        // the flag says which.
        let border = unsafe {
            if uint {
                BorderDesc::Uint(d.Anonymous.UintBorderColor)
            } else {
                BorderDesc::Float(d.Anonymous.FloatBorderColor.map(F32))
            }
        };
        SamplerDesc {
            filter: d.Filter.0 as u32,
            address: [
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
            ],
            mip_lod_bias: F32(d.MipLODBias),
            max_anisotropy: d.MaxAnisotropy,
            comparison: d.ComparisonFunc.0 as u32,
            border,
            min_lod: F32(d.MinLOD),
            max_lod: F32(d.MaxLOD),
            flags: d.Flags.0 as u32,
        }
    }
}

impl From<&D3D12_STATIC_SAMPLER_DESC> for SamplerDesc {
    fn from(d: &D3D12_STATIC_SAMPLER_DESC) -> Self {
        SamplerDesc {
            filter: d.Filter.0 as u32,
            address: [
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
            ],
            mip_lod_bias: F32(d.MipLODBias),
            max_anisotropy: d.MaxAnisotropy,
            comparison: d.ComparisonFunc.0 as u32,
            border: BorderDesc::Static(d.BorderColor.0 as u32),
            min_lod: F32(d.MinLOD),
            max_lod: F32(d.MaxLOD),
            flags: 0,
        }
    }
}

impl From<&D3D12_STATIC_SAMPLER_DESC1> for SamplerDesc {
    fn from(d: &D3D12_STATIC_SAMPLER_DESC1) -> Self {
        SamplerDesc {
            filter: d.Filter.0 as u32,
            address: [
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
            ],
            mip_lod_bias: F32(d.MipLODBias),
            max_anisotropy: d.MaxAnisotropy,
            comparison: d.ComparisonFunc.0 as u32,
            border: BorderDesc::Static(d.BorderColor.0 as u32),
            min_lod: F32(d.MinLOD),
            max_lod: F32(d.MaxLOD),
            flags: d.Flags.0 as u32,
        }
    }
}

/// A sampler as Vulkan makes it. Hashable: equal samplers are one object.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub mip_lod_bias: F32,
    pub min_lod: F32,
    pub max_lod: F32,
    /// The anisotropy limit, where anisotropic (1 to 16; the caller clamps
    /// it to `maxSamplerAnisotropy`).
    pub anisotropy: Option<u32>,
    pub compare: Option<vk::CompareOp>,
    /// Minimum and maximum filtering need `samplerFilterMinmax`.
    pub reduction: vk::SamplerReductionMode,
    /// `FLOAT_CUSTOM_EXT` or `INT_CUSTOM_EXT` where the colour is none of
    /// the three Vulkan names.
    pub border_color: vk::BorderColor,
    /// The colour of a custom border (`VkSamplerCustomBorderColorCreateInfoEXT`,
    /// `VK_EXT_custom_border_color`), as bits: floats or integers as
    /// [`Sampler::border_color`] says. Made without a format, which needs
    /// `customBorderColorWithoutFormat`.
    pub custom_border: Option<[u32; 4]>,
    /// `D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES`.
    pub unnormalized: bool,
}

debug_struct!(Sampler { mip_lod_bias, min_lod, max_lod, anisotropy, custom_border, unnormalized; mag_filter, min_filter, mipmap_mode, address, compare, reduction, border_color });

impl Sampler {
    /// Whether the address modes read the border.
    pub fn uses_border(&self) -> bool {
        self.address
            .contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER)
    }

    /// Whether an unnormalised sampler is one Vulkan makes: one filter
    /// for both, nearest mips, clamped addressing, no anisotropy or
    /// comparison (`VkSamplerCreateInfo`'s valid usage; D3D12 asks the same
    /// of the filter, and [`sampler`] sets the LOD clamps to 0). A sampler
    /// that is not unnormalised passes.
    pub fn unnormalized_valid(&self) -> bool {
        !self.unnormalized
            || (self.min_filter == self.mag_filter
                && self.mipmap_mode == vk::SamplerMipmapMode::NEAREST
                && self.min_lod.0 == 0.0
                && self.max_lod.0 == 0.0
                && self.anisotropy.is_none()
                && self.compare.is_none()
                && self.address.iter().all(|a| {
                    matches!(
                        *a,
                        vk::SamplerAddressMode::CLAMP_TO_EDGE
                            | vk::SamplerAddressMode::CLAMP_TO_BORDER
                    )
                }))
    }
}

/// `D3D12_TEXTURE_ADDRESS_MODE`. `MIRROR_ONCE` is
/// `MIRROR_CLAMP_TO_EDGE` (core in 1.2 behind `samplerMirrorClampToEdge`).
/// Undefined values clamp.
pub fn address_mode(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

/// A sampler from any of D3D12's descriptions.
///
/// The filter's bits are D3D12's encoding (`D3D12_ENCODE_BASIC_FILTER`):
/// mip in bits 0-1, magnification 2-3, minification 4-5, anisotropy bit
/// 6, reduction 7-8 (standard, comparison, minimum, maximum). D3D12's
/// anisotropic filters carry linear minification and magnification bits;
/// Vulkan's anisotropy with nearest filters is the implementation's, so
/// the bits are kept as given.
///
/// The differences that matter:
/// * The comparison function is read only for a comparison filter;
///   `compare` is `None` otherwise, as D3D12 ignores it.
/// * Vulkan wants `maxLod >= minLod`; a D3D12 `MaxLOD` below `MinLOD` is
///   raised to it. A NaN `MinLOD` reads as 0 and a NaN `MaxLOD` as
///   `VK_LOD_CLAMP_NONE`. D3D12's "no limit" is `D3D12_FLOAT32_MAX`,
///   which Vulkan takes as it is.
/// * `MipLODBias` is D3D12's (-16 to 15.99); the caller clamps it to
///   `maxSamplerLodBias`.
/// * An unnormalised sampler (`D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES`)
///   samples level 0 only; both APIs want its LOD clamps 0 (D3D12 its bias
///   too), and they are set so. Whether the rest is one Vulkan makes is
///   [`Sampler::unnormalized_valid`]'s to say, and the caller's to refuse.
/// * The border is read only where an address mode uses it (otherwise
///   it is transparent black, so samplers that differ in it alone are one).
///   A static colour or a heap colour equal to one of Vulkan's three named
///   ones is that name; any other is custom.
pub fn sampler(d: &SamplerDesc) -> Sampler {
    let filter = d.filter;
    let linear = |bits: u32| {
        if bits & 3 == 1 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let reduction_bits = (filter >> 7) & 3;
    let compare =
        (reduction_bits == 1).then(|| compare_op(D3D12_COMPARISON_FUNC(d.comparison as i32)));
    let reduction = match reduction_bits {
        2 => vk::SamplerReductionMode::MIN,
        3 => vk::SamplerReductionMode::MAX,
        _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
    };
    let anisotropy = (filter & 0x40 != 0).then(|| d.max_anisotropy.clamp(1, 16));
    let address = d.address.map(address_mode);
    let min_lod = if d.min_lod.0.is_nan() {
        0.0
    } else {
        d.min_lod.0
    };
    let max_lod = if d.max_lod.0.is_nan() {
        vk::LOD_CLAMP_NONE
    } else {
        d.max_lod.0
    }
    .max(min_lod);
    let mut s = Sampler {
        mag_filter: linear(filter >> 2),
        min_filter: linear(filter >> 4),
        mipmap_mode: if filter & 3 == 1 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address,
        mip_lod_bias: d.mip_lod_bias,
        min_lod: F32(min_lod),
        max_lod: F32(max_lod),
        anisotropy,
        compare,
        reduction,
        border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        custom_border: None,
        unnormalized: d.flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES.0 as u32 != 0,
    };
    if s.uses_border() {
        (s.border_color, s.custom_border) = border(&d.border);
    }
    if s.unnormalized {
        // Vulkan samples level 0 only and wants both clamps 0
        // (`VkSamplerCreateInfo`, `unnormalizedCoordinates`).
        (s.min_lod, s.max_lod) = (F32(0.0), F32(0.0));
    }
    s
}

/// The Vulkan border of a D3D12 one.
fn border(b: &BorderDesc) -> (vk::BorderColor, Option<[u32; 4]>) {
    use vk::BorderColor as C;
    match *b {
        BorderDesc::Static(c) => (
            match c {
                1 => C::FLOAT_OPAQUE_BLACK,
                2 => C::FLOAT_OPAQUE_WHITE,
                3 => C::INT_OPAQUE_BLACK,
                4 => C::INT_OPAQUE_WHITE,
                _ => C::FLOAT_TRANSPARENT_BLACK,
            },
            None,
        ),
        BorderDesc::Float(c) => {
            let c = c.map(|f| f.0);
            match c {
                [0.0, 0.0, 0.0, 0.0] => (C::FLOAT_TRANSPARENT_BLACK, None),
                [0.0, 0.0, 0.0, 1.0] => (C::FLOAT_OPAQUE_BLACK, None),
                [1.0, 1.0, 1.0, 1.0] => (C::FLOAT_OPAQUE_WHITE, None),
                _ => (C::FLOAT_CUSTOM_EXT, Some(c.map(f32::to_bits))),
            }
        }
        BorderDesc::Uint(c) => match c {
            [0, 0, 0, 0] => (C::INT_TRANSPARENT_BLACK, None),
            [0, 0, 0, 1] => (C::INT_OPAQUE_BLACK, None),
            [1, 1, 1, 1] => (C::INT_OPAQUE_WHITE, None),
            _ => (C::INT_CUSTOM_EXT, Some(c)),
        },
    }
}

// ---------------------------------------------------------------------
// Viewports and scissors.

/// A D3D12 viewport as Vulkan's, Y flipped by a negative height (core
/// since 1.1): `y` is the bottom edge, so a vertex lands where D3D12 puts
/// it and neither the winding ([`front_face`]) nor the shader changes. The
/// depth range is clamped to [0, 1], D3D12's range (Vulkan wants it
/// without `VK_EXT_depth_range_unrestricted`); a range with `MinDepth`
/// above `MaxDepth` is allowed in both. `None` for a viewport of no area,
/// which draws nothing on D3D12 and is invalid on Vulkan: the caller gives
/// that viewport an empty scissor instead.
pub fn viewport(v: &D3D12_VIEWPORT) -> Option<vk::Viewport> {
    if !(v.Width > 0.0 && v.Height > 0.0) {
        return None;
    }
    let depth = |d: f32| if d.is_nan() { 0.0 } else { d.clamp(0.0, 1.0) };
    Some(vk::Viewport {
        x: v.TopLeftX,
        y: v.TopLeftY + v.Height,
        width: v.Width,
        height: -v.Height,
        min_depth: depth(v.MinDepth),
        max_depth: depth(v.MaxDepth),
    })
}

/// A D3D12 scissor rectangle as Vulkan's: the part at or right and below
/// the origin (Vulkan wants offsets of 0 or more), empty where right or
/// bottom is not past left or top.
pub fn scissor(r: &RECT) -> vk::Rect2D {
    let left = r.left.max(0);
    let top = r.top.max(0);
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: r.right.saturating_sub(left).max(0) as u32,
            height: r.bottom.saturating_sub(top).max(0) as u32,
        },
    }
}

// ---------------------------------------------------------------------
// Barriers.

/// `D3D12_BARRIER_LAYOUT`. The common layouts and those of reading,
/// writing as unordered access and the video queues are `GENERAL`, which
/// every use allows; a swapchain image's `COMMON` (`PRESENT`) is the
/// caller's to make `PRESENT_SRC_KHR` where it presents. Undefined values
/// are `GENERAL`.
pub fn layout(l: D3D12_BARRIER_LAYOUT) -> vk::ImageLayout {
    use vk::ImageLayout as L;
    match l.0 {
        -1 => L::UNDEFINED,
        2 => L::COLOR_ATTACHMENT_OPTIMAL,
        4 => L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        5 => L::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        6 | 21 | 27 => L::SHADER_READ_ONLY_OPTIMAL,
        7 | 9 | 22 | 28 => L::TRANSFER_SRC_OPTIMAL,
        8 | 10 | 23 | 29 => L::TRANSFER_DST_OPTIMAL,
        11 => L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
        // COMMON, GENERIC_READ, UNORDERED_ACCESS, the video layouts, the
        // queues' COMMON, GENERIC_READ and UNORDERED_ACCESS.
        _ => L::GENERAL,
    }
}

const ALL_SHADERS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
);

/// `D3D12_BARRIER_SYNC`, bit by bit.
///
/// * `RAYTRACING` is `COMPUTE_SHADER`: this host has no ray-tracing
///   pipelines (`VK_KHR_ray_tracing_pipeline` is not enabled, and its
///   stage is invalid without it); what it traces, it traces with ray
///   queries in compute shaders.
/// * Copies of acceleration structures are in their build stage (Vulkan
///   gives them a stage of their own only with
///   `VK_KHR_ray_tracing_maintenance1`).
/// * `RENDER_TARGET` is the attachment stage, and so a render target is
///   cleared as an attachment (`vkCmdClearAttachments` or a load op), not
///   by `vkCmdClearColorImage`, whose stage is `CLEAR`.
/// * `SPLIT` (a split barrier's half) has no stage: the caller makes the
///   two halves an event's set and wait.
/// * The video stages and undefined bits are `ALL_COMMANDS`.
pub fn sync(s: D3D12_BARRIER_SYNC) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    let bits = s.0 as u32;
    if bits & 1 != 0 {
        return S::ALL_COMMANDS;
    }
    let mut out = S::NONE;
    let mut rest = bits & !0x8000_0000;
    while rest != 0 {
        let bit = rest & rest.wrapping_neg();
        rest &= !bit;
        out |= match bit {
            0x2 => S::ALL_GRAPHICS,
            0x4 => S::INDEX_INPUT,
            0x8 => S::VERTEX_ATTRIBUTE_INPUT | S::PRE_RASTERIZATION_SHADERS,
            0x10 => S::FRAGMENT_SHADER,
            0x20 => S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            0x40 => S::COLOR_ATTACHMENT_OUTPUT,
            0x80 | 0x100 => S::COMPUTE_SHADER,
            0x200 => S::COPY,
            0x400 => S::RESOLVE,
            0x800 => S::DRAW_INDIRECT,
            0x1000 => ALL_SHADERS,
            0x2000 => S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER,
            0x4000 | 0x80_0000 | 0x100_0000 => S::ACCELERATION_STRUCTURE_BUILD_KHR,
            0x8000 => S::CLEAR | S::COMPUTE_SHADER,
            _ => S::ALL_COMMANDS,
        };
    }
    out
}

/// `D3D12_BARRIER_ACCESS`, bit by bit. `COMMON` (0) is any access the
/// layout allows: all reads and writes. `NO_ACCESS` is nothing. A
/// constant buffer is read as a uniform buffer from the heap and through
/// its address as a root descriptor ([`larp_bind::Arg::Address`]), so it
/// is both reads; a shader resource is sampled or read as storage. Stream
/// output, the video accesses and undefined bits are all reads and
/// writes.
pub fn access(a: D3D12_BARRIER_ACCESS) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    let bits = a.0 as u32;
    if bits & 0x8000_0000 != 0 {
        return A::NONE;
    }
    if bits == 0 {
        return A::MEMORY_READ | A::MEMORY_WRITE;
    }
    let mut out = A::NONE;
    let mut rest = bits;
    while rest != 0 {
        let bit = rest & rest.wrapping_neg();
        rest &= !bit;
        out |= match bit {
            0x1 => A::VERTEX_ATTRIBUTE_READ,
            0x2 => A::UNIFORM_READ | A::SHADER_STORAGE_READ,
            0x4 => A::INDEX_READ,
            0x8 => A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            0x10 => A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            0x20 => A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            0x40 => A::DEPTH_STENCIL_ATTACHMENT_READ,
            0x80 => A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            0x200 => A::INDIRECT_COMMAND_READ,
            0x400 | 0x1000 => A::TRANSFER_WRITE,
            0x800 | 0x2000 => A::TRANSFER_READ,
            0x4000 => A::ACCELERATION_STRUCTURE_READ_KHR,
            0x8000 => A::ACCELERATION_STRUCTURE_WRITE_KHR,
            0x1_0000 => A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR,
            _ => A::MEMORY_READ | A::MEMORY_WRITE,
        };
    }
    out
}

/// A legacy resource state as one side of a Vulkan barrier.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Legacy {
    /// The layout a texture in the state is in (a buffer has none).
    pub layout: vk::ImageLayout,
    pub stages: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

debug_struct!(Legacy { ; layout, stages, access });

/// `D3D12_RESOURCE_STATES`: the layout, stages and accesses of a
/// transition's side. `larp-gpu` mixes these with enhanced barriers.
///
/// `COMMON` (`PRESENT`) is any use: all commands, all reads and writes,
/// `GENERAL` (D3D12 promotes a common resource to a state on first use
/// and decays it at the end of a submission, which the caller keeps track
/// of where it cares). A read state is its reads at their stages; a
/// combination of read states (`GENERIC_READ`, `ALL_SHADER_RESOURCE`) is
/// the union, in the one layout that serves every part: a shader read of a
/// depth texture in `DEPTH_READ` is `DEPTH_STENCIL_READ_ONLY_OPTIMAL`, any
/// other mix `GENERAL`. Unordered access is shader storage and clears at
/// every shader stage. Stream output, the video states and undefined bits
/// are all commands, all accesses.
pub fn legacy(states: D3D12_RESOURCE_STATES) -> Legacy {
    use vk::AccessFlags2 as A;
    use vk::ImageLayout as L;
    use vk::PipelineStageFlags2 as S;
    let bits = states.0 as u32;
    let everything = Legacy {
        layout: L::GENERAL,
        stages: S::ALL_COMMANDS,
        access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    if bits == 0 {
        return everything;
    }
    let mut out = Legacy {
        layout: L::UNDEFINED,
        stages: S::NONE,
        access: A::NONE,
    };
    let mut layouts: Vec<L> = Vec::new();
    let mut rest = bits;
    while rest != 0 {
        let bit = rest & rest.wrapping_neg();
        rest &= !bit;
        let (layout, stages, access) = match bit {
            0x1 => (
                None,
                S::VERTEX_ATTRIBUTE_INPUT | ALL_SHADERS,
                A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ | A::SHADER_STORAGE_READ,
            ),
            0x2 => (None, S::INDEX_INPUT, A::INDEX_READ),
            0x4 => (
                Some(L::COLOR_ATTACHMENT_OPTIMAL),
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            ),
            0x8 => (
                Some(L::GENERAL),
                ALL_SHADERS | S::CLEAR,
                A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            ),
            0x10 => (
                Some(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            0x20 => (
                Some(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
            0x40 => (
                Some(L::SHADER_READ_ONLY_OPTIMAL),
                S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER,
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            ),
            0x80 => (
                Some(L::SHADER_READ_ONLY_OPTIMAL),
                S::FRAGMENT_SHADER,
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
            ),
            0x200 => (None, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
            0x400 => (Some(L::TRANSFER_DST_OPTIMAL), S::COPY, A::TRANSFER_WRITE),
            0x800 => (Some(L::TRANSFER_SRC_OPTIMAL), S::COPY, A::TRANSFER_READ),
            0x1000 => (Some(L::TRANSFER_DST_OPTIMAL), S::RESOLVE, A::TRANSFER_WRITE),
            0x2000 => (Some(L::TRANSFER_SRC_OPTIMAL), S::RESOLVE, A::TRANSFER_READ),
            0x40_0000 => (
                Some(L::GENERAL),
                S::ACCELERATION_STRUCTURE_BUILD_KHR | ALL_SHADERS,
                A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR,
            ),
            0x100_0000 => (
                Some(L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR),
                S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
                A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR,
            ),
            _ => return everything,
        };
        out.stages |= stages;
        out.access |= access;
        if let Some(l) = layout
            && !layouts.contains(&l)
        {
            layouts.push(l);
        }
    }
    out.layout = match layouts[..] {
        [] => L::GENERAL,
        [one] => one,
        _ if layouts.iter().all(|l| {
            matches!(
                *l,
                L::DEPTH_STENCIL_READ_ONLY_OPTIMAL | L::SHADER_READ_ONLY_OPTIMAL
            )
        }) =>
        {
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        }
        _ => L::GENERAL,
    };
    out
}

/// A legacy unordered access barrier (`D3D12_RESOURCE_BARRIER_TYPE_UAV`):
/// shader storage writes and clears before shader storage reads and
/// writes, at every shader stage. A barrier with no resource is a memory
/// barrier; with one, the caller may narrow it to that buffer or image.
pub fn uav_barrier() -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    (
        ALL_SHADERS | vk::PipelineStageFlags2::CLEAR,
        vk::AccessFlags2::SHADER_STORAGE_READ
            | vk::AccessFlags2::SHADER_STORAGE_WRITE
            | vk::AccessFlags2::TRANSFER_WRITE,
    )
}

/// A legacy aliasing barrier: everything before, everything after. The
/// resource after is in an undefined layout (D3D12 wants it cleared,
/// copied over or discarded before it is read).
pub fn aliasing_barrier() -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    (
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    )
}

#[cfg(test)]
mod tests;
