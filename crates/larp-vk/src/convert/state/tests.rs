use super::*;
use crate::convert::Raw;
use windows_core::BOOL;

/// `assert_eq!` for values whose `Debug` is [`Raw`]'s.
macro_rules! same {
    ($a:expr, $b:expr $(,)?) => {{
        let (a, b) = (&$a, &$b);
        assert!(a == b, "{:?} != {:?}", a.raw(), b.raw());
    }};
}

#[test]
fn every_enum_answers_every_value() {
    for v in -1000..1000 {
        compare_op(D3D12_COMPARISON_FUNC(v));
        stencil_op(D3D12_STENCIL_OP(v));
        blend_factor(D3D12_BLEND(v));
        blend_op(D3D12_BLEND_OP(v));
        logic_op(D3D12_LOGIC_OP(v));
        polygon_mode(D3D12_FILL_MODE(v));
        cull_mode(D3D12_CULL_MODE(v));
        topology(D3D_PRIMITIVE_TOPOLOGY(v));
        topology_class(D3D12_PRIMITIVE_TOPOLOGY_TYPE(v));
        layout(D3D12_BARRIER_LAYOUT(v));
        address_mode(v as u32);
    }
    for v in [i32::MIN, i32::MAX, -1, 0] {
        sync(D3D12_BARRIER_SYNC(v));
        access(D3D12_BARRIER_ACCESS(v));
        legacy(D3D12_RESOURCE_STATES(v));
    }
}

#[test]
fn the_enums_map_one_to_one_where_both_apis_have_the_value() {
    use vk::CompareOp as C;
    let compares = [
        C::NEVER,
        C::LESS,
        C::EQUAL,
        C::LESS_OR_EQUAL,
        C::GREATER,
        C::NOT_EQUAL,
        C::GREATER_OR_EQUAL,
        C::ALWAYS,
    ];
    for (i, c) in compares.iter().enumerate() {
        same!(compare_op(D3D12_COMPARISON_FUNC(i as i32 + 1)), *c);
    }
    same!(compare_op(D3D12_COMPARISON_FUNC_NONE), C::NEVER);
    same!(
        stencil_op(D3D12_STENCIL_OP_INCR_SAT),
        vk::StencilOp::INCREMENT_AND_CLAMP
    );
    same!(
        stencil_op(D3D12_STENCIL_OP_DECR),
        vk::StencilOp::DECREMENT_AND_WRAP
    );
    same!(stencil_op(D3D12_STENCIL_OP(0)), vk::StencilOp::KEEP);
    same!(
        blend_factor(D3D12_BLEND_INV_DEST_COLOR),
        vk::BlendFactor::ONE_MINUS_DST_COLOR
    );
    same!(
        blend_factor(D3D12_BLEND_ALPHA_FACTOR),
        vk::BlendFactor::CONSTANT_ALPHA
    );
    same!(
        blend_factor(D3D12_BLEND_INV_SRC1_ALPHA),
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
    );
    // 12 and 13 are gaps in D3D12's numbering.
    same!(blend_factor(D3D12_BLEND(12)), vk::BlendFactor::ZERO);
    same!(
        blend_op(D3D12_BLEND_OP_REV_SUBTRACT),
        vk::BlendOp::REVERSE_SUBTRACT
    );
    let logic: Vec<vk::LogicOp> = (0..16).map(|i| logic_op(D3D12_LOGIC_OP(i))).collect();
    let mut distinct = logic.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 16);
    same!(
        logic_op(D3D12_LOGIC_OP_AND_REVERSE),
        vk::LogicOp::AND_REVERSE
    );
    same!(logic_op(D3D12_LOGIC_OP_EQUIV), vk::LogicOp::EQUIVALENT);
    same!(
        polygon_mode(D3D12_FILL_MODE_WIREFRAME),
        vk::PolygonMode::LINE
    );
    same!(cull_mode(D3D12_CULL_MODE_BACK), vk::CullModeFlags::BACK);
    same!(cull_mode(D3D12_CULL_MODE(0)), vk::CullModeFlags::NONE);
    same!(front_face(false), vk::FrontFace::CLOCKWISE);
}

fn rt(
    enable: bool,
    src: D3D12_BLEND,
    dst: D3D12_BLEND,
    mask: u8,
) -> D3D12_RENDER_TARGET_BLEND_DESC {
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: BOOL::from(enable),
        LogicOpEnable: BOOL(0),
        SrcBlend: src,
        DestBlend: dst,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_MAX,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: mask,
    }
}

#[test]
fn without_independent_blend_every_target_takes_the_first_one_s_state() {
    let mut d = D3D12_BLEND_DESC::default();
    d.RenderTarget[0] = rt(true, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA, 0xf);
    d.RenderTarget[3] = rt(false, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 0x1);
    let b = blend(&d);
    assert!(b.attachments.iter().all(|a| *a == b.attachments[0]));
    assert!(b.attachments[0].blend);
    same!(b.attachments[0].src_color, vk::BlendFactor::SRC_ALPHA);
    same!(b.attachments[0].alpha_op, vk::BlendOp::MAX);
    d.IndependentBlendEnable = BOOL(1);
    let b = blend(&d);
    assert!(!b.attachments[3].blend);
    same!(b.attachments[3].write_mask, vk::ColorComponentFlags::R);
    // A target that does not blend is one key whatever its factors.
    assert_eq!(
        b.attachments[1],
        Attachment {
            write_mask: vk::ColorComponentFlags::empty(),
            ..Attachment::OPAQUE
        }
    );
    let mut other = d;
    other.RenderTarget[3].SrcBlend = D3D12_BLEND_DEST_COLOR;
    assert_eq!(blend(&other), b);
}

#[test]
fn dual_source_logic_op_and_alpha_to_coverage_come_from_target_zero() {
    let mut d = D3D12_BLEND_DESC::default();
    d.RenderTarget[0] = rt(true, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC1_COLOR, 0xf);
    d.AlphaToCoverageEnable = BOOL(1);
    let b = blend(&d);
    assert!(b.dual_source && b.alpha_to_coverage);
    assert!(b.logic_op.is_none());
    d.RenderTarget[0] = rt(false, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 0xf);
    d.RenderTarget[0].LogicOpEnable = BOOL(1);
    d.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
    let b = blend(&d);
    assert!(!b.dual_source);
    assert!(b.logic_op == Some(vk::LogicOp::XOR));
    // The write mask's high bits are no channels.
    d.RenderTarget[0].RenderTargetWriteMask = 0xff;
    same!(
        blend(&d).attachments[0].write_mask,
        vk::ColorComponentFlags::RGBA
    );
}

#[test]
fn the_rasterizer_clamps_always_and_names_its_line_mode() {
    let d = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_FRONT,
        FrontCounterClockwise: BOOL(1),
        DepthBias: 0,
        DepthBiasClamp: 0.5,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: BOOL(0),
        MultisampleEnable: BOOL(0),
        AntialiasedLineEnable: BOOL(1),
        ForcedSampleCount: 0,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
    };
    let r = raster(&d);
    assert!(r.depth_clamp && !r.depth_clip && r.conservative);
    same!(r.front_face, vk::FrontFace::COUNTER_CLOCKWISE);
    same!(r.cull_mode, vk::CullModeFlags::FRONT);
    // A clamp without a bias is no bias.
    assert!(!r.depth_bias.enable);
    assert_eq!(r.line, LineMode::AlphaAntialiased);
    same!(
        r.line.vk(),
        vk::LineRasterizationModeKHR::RECTANGULAR_SMOOTH
    );
    let r = raster(&D3D12_RASTERIZER_DESC {
        DepthBias: -3,
        MultisampleEnable: BOOL(1),
        ..d
    });
    assert!(r.depth_bias.enable);
    assert_eq!(r.depth_bias.constant, F32(-3.0));
    assert_eq!(r.line, LineMode::Quadrilateral { wide: true });
    let r = raster(&D3D12_RASTERIZER_DESC {
        AntialiasedLineEnable: BOOL(0),
        SlopeScaledDepthBias: 1.0,
        ..d
    });
    assert_eq!(r.line, LineMode::Aliased);
    assert!(r.depth_bias.enable);
    let d2 = D3D12_RASTERIZER_DESC2 {
        LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
        DepthBias: 0.25,
        ..Default::default()
    };
    let r = raster2(&d2);
    assert_eq!(r.line, LineMode::Quadrilateral { wide: false });
    assert_eq!(r.depth_bias.constant, F32(0.25));
    let r1 = raster1(&D3D12_RASTERIZER_DESC1 {
        DepthBias: 2.5,
        ..Default::default()
    });
    assert_eq!(r1.depth_bias.constant, F32(2.5));
}

/// D3D12's bias (D3D11.3 functional specification 15.10) and Vulkan's
/// (with `depthBiasExact`) for one primitive, before slope and clamp.
fn d3d12_bias(dsv: i32, depth_bias: f32, max_z: f32) -> f64 {
    let r = match dsv {
        45 => 1.0 / f64::from((1u32 << 24) - 1),
        55 => 1.0 / f64::from((1u32 << 16) - 1),
        _ => 2f64.powi(exponent(max_z) - 23),
    };
    f64::from(depth_bias) * r
}

fn vulkan_bias(dsv: i32, constant: f32, max_z: f32) -> f64 {
    let r = match dsv {
        45 => 2f64.powi(-24),
        55 => 2f64.powi(-16),
        _ => 2f64.powi(exponent(max_z) - 23),
    };
    f64::from(constant) * r
}

fn exponent(z: f32) -> i32 {
    ((z.to_bits() >> 23) & 0xff) as i32 - 127
}

#[test]
fn the_depth_bias_constant_gives_d3d12_s_bias_in_every_depth_format() {
    for dsv in [45, 55, 40, 0] {
        for bias in [-100_000.0f32, -7.0, -1.0, 1.0, 3.0, 1000.0, 65_536.0] {
            for z in [0.001f32, 0.25, 0.5, 0.9999] {
                let theirs = d3d12_bias(dsv, bias, z);
                let ours = vulkan_bias(dsv, depth_bias_constant(bias, DXGI_FORMAT(dsv)), z);
                assert!(
                    ((ours - theirs) / theirs).abs() < 1e-7,
                    "format {dsv}, bias {bias}, z {z}: {ours} != {theirs}"
                );
            }
        }
    }
    // Float depth takes D3D12's integer as it is.
    assert_eq!(depth_bias_constant(17.0, DXGI_FORMAT(40)), 17.0);
}

#[test]
fn depth_and_stencil_off_set_what_vulkan_ignores_to_one_value() {
    let op = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_ZERO,
        StencilDepthFailOp: D3D12_STENCIL_OP_INCR,
        StencilPassOp: D3D12_STENCIL_OP_REPLACE,
        StencilFunc: D3D12_COMPARISON_FUNC_EQUAL,
    };
    let d = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: BOOL(0),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_LESS,
        StencilEnable: BOOL(0),
        StencilReadMask: 0xf0,
        StencilWriteMask: 0x0f,
        FrontFace: op,
        BackFace: op,
    };
    let s = depth_stencil(&d);
    assert!(!s.depth_test && !s.depth_write && !s.stencil_test);
    same!(s.depth_compare, vk::CompareOp::ALWAYS);
    assert_eq!(s.front, StencilFace::OFF);
    let s = depth_stencil(&D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: BOOL(1),
        StencilEnable: BOOL(1),
        ..d
    });
    assert!(s.depth_test && s.depth_write && s.stencil_test);
    same!(s.depth_compare, vk::CompareOp::LESS);
    same!(s.front.depth_fail_op, vk::StencilOp::INCREMENT_AND_WRAP);
    assert_eq!((s.front.compare_mask, s.front.write_mask), (0xf0, 0x0f));
    assert!(!s.depth_bounds_test);
    let d1 = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: BOOL(1),
        DepthBoundsTestEnable: BOOL(1),
        ..Default::default()
    };
    let s = depth_stencil1(&d1);
    assert!(s.depth_bounds_test && !s.depth_write);
    let op1 = |read, write| D3D12_DEPTH_STENCILOP_DESC1 {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_INVERT,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        StencilReadMask: read,
        StencilWriteMask: write,
    };
    let d2 = D3D12_DEPTH_STENCIL_DESC2 {
        StencilEnable: BOOL(1),
        FrontFace: op1(1, 2),
        BackFace: op1(3, 4),
        ..Default::default()
    };
    let s = depth_stencil2(&d2);
    assert_eq!((s.front.compare_mask, s.front.write_mask), (1, 2));
    assert_eq!((s.back.compare_mask, s.back.write_mask), (3, 4));
    same!(s.back.pass_op, vk::StencilOp::INVERT);
}

#[test]
fn topologies_fall_in_their_classes_and_patches_count_their_points() {
    let t = |v| topology(D3D_PRIMITIVE_TOPOLOGY(v)).unwrap();
    same!(t(5).vk, vk::PrimitiveTopology::TRIANGLE_STRIP);
    assert_eq!(t(5).class, TopologyClass::Triangle);
    assert_eq!(t(13).class, TopologyClass::Triangle);
    assert_eq!(t(11).class, TopologyClass::Line);
    assert_eq!(t(1).class, TopologyClass::Point);
    for n in 1..=32 {
        let p = t(32 + n);
        assert_eq!(
            (p.class, p.control_points),
            (TopologyClass::Patch, n as u32)
        );
    }
    assert!(topology(D3D_PRIMITIVE_TOPOLOGY(0)).is_none());
    assert!(topology(D3D_PRIMITIVE_TOPOLOGY(65)).is_none());
    assert!(topology(D3D_PRIMITIVE_TOPOLOGY(7)).is_none());
    for class in [
        TopologyClass::Point,
        TopologyClass::Line,
        TopologyClass::Triangle,
        TopologyClass::Patch,
    ] {
        let n = class as i32 + 1;
        assert_eq!(
            topology_class(D3D12_PRIMITIVE_TOPOLOGY_TYPE(n)),
            Some(class)
        );
    }
    assert_eq!(
        topology_class(D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED),
        None
    );
    let cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(1);
    assert!(primitive_restart(cut, &t(5)));
    assert!(!primitive_restart(cut, &t(4)));
    assert!(!primitive_restart(
        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
        &t(5)
    ));
}

fn element(name: &str, index: u32, format: u32, slot: u32, offset: u32) -> InputElement {
    InputElement {
        semantic: name.to_owned(),
        index,
        format,
        slot,
        offset,
        per_instance: false,
        step_rate: 0,
    }
}

#[test]
fn appended_elements_follow_the_previous_one_of_their_slot_and_unread_ones_are_dropped() {
    let elements = [
        element("POSITION", 0, 6, 0, APPEND_ALIGNED), // 0..12
        element("COLOR", 0, 28, 1, APPEND_ALIGNED),   // slot 1: 0..4
        element("BLENDINDICES", 0, 62, 0, APPEND_ALIGNED), // 12..13, unread
        element("TEXCOORD", 0, 34, 0, APPEND_ALIGNED), // aligned to 4: 16
        element("TEXCOORD", 1, 49, 0, APPEND_ALIGNED), // 20, 2 bytes
        element("NORMAL", 0, 61, 0, APPEND_ALIGNED),  // 22
        element("TANGENT", 0, 2, 0, 64),
    ];
    let inputs = vec![
        ("position".to_owned(), 0, 0),
        ("Color".to_owned(), 0, 1),
        ("TEXCOORD".to_owned(), 0, 2),
        ("texcoord".to_owned(), 1, 3),
        ("NORMAL".to_owned(), 0, 4),
        ("TANGENT".to_owned(), 0, 5),
    ];
    let v = vertex_input(&elements, &inputs).unwrap();
    let offsets: Vec<(u32, u32, u32)> = v
        .attributes
        .iter()
        .map(|a| (a.location, a.binding, a.offset))
        .collect();
    assert_eq!(
        offsets,
        [
            (0, 0, 0),
            (1, 1, 0),
            (2, 0, 16),
            (3, 0, 20),
            (4, 0, 22),
            (5, 0, 64)
        ]
    );
    same!(v.attributes[1].format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(
        v.bindings.iter().map(|b| b.binding).collect::<Vec<_>>(),
        [0, 1]
    );
    // A shader input the layout lacks.
    let mut more = inputs.clone();
    more.push(("BINORMAL".to_owned(), 0, 6));
    assert!(vertex_input(&elements, &more).is_err());
    // Only what the shader reads must have a Vulkan format.
    let odd = [
        element("POSITION", 0, 6, 0, 0),
        element("UNUSED", 0, 88, 0, 12),
    ];
    assert!(vertex_input(&odd, &inputs[..1]).is_ok());
    let odd = [element("POSITION", 0, 88, 0, 0)];
    assert!(vertex_input(&odd, &inputs[..1]).is_err());
}

#[test]
fn per_instance_slots_step_by_their_rate_and_do_not_mix_with_per_vertex_data() {
    let mut a = element("A", 0, 2, 2, 0);
    a.per_instance = true;
    a.step_rate = 3;
    let mut b = element("B", 0, 2, 2, 16);
    b.per_instance = true;
    b.step_rate = 3;
    let inputs = vec![("A".to_owned(), 0, 0), ("B".to_owned(), 0, 1)];
    let v = vertex_input(&[a.clone(), b.clone()], &inputs).unwrap();
    assert_eq!(v.bindings.len(), 1);
    same!(v.bindings[0].rate, vk::VertexInputRate::INSTANCE);
    assert_eq!(v.bindings[0].divisor, 3);
    b.step_rate = 0;
    assert!(vertex_input(&[a.clone(), b.clone()], &inputs).is_err());
    b.per_instance = false;
    assert!(vertex_input(&[a, b], &inputs).is_err());
    let bad = [element("A", 0, 2, 32, 0)];
    assert!(vertex_input(&bad, &inputs[..1]).is_err());
}

#[test]
fn input_element_names_are_read_from_their_strings() {
    let descs = [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: windows::core::s!("TEXCOORD"),
        SemanticIndex: 2,
        Format: DXGI_FORMAT(16),
        InputSlot: 1,
        AlignedByteOffset: APPEND_ALIGNED,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
        InstanceDataStepRate: 1,
    }];
    // SAFETY: a static NUL-terminated name.
    let e = unsafe { input_elements(&descs) };
    assert_eq!(e[0].semantic, "TEXCOORD");
    assert_eq!(
        (e[0].index, e[0].format, e[0].slot, e[0].per_instance),
        (2, 16, 1, true)
    );
}

fn desc(filter: D3D12_FILTER) -> SamplerDesc {
    SamplerDesc::from(&D3D12_STATIC_SAMPLER_DESC {
        Filter: filter,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: -0.5,
        MaxAnisotropy: 8,
        ComparisonFunc: D3D12_COMPARISON_FUNC_GREATER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    })
}

#[test]
fn filters_decode_into_their_parts() {
    const LINEAR: vk::Filter = vk::Filter::LINEAR;
    const NEAREST: vk::Filter = vk::Filter::NEAREST;
    let s = sampler(&desc(D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR));
    same!((s.min_filter, s.mag_filter), (LINEAR, NEAREST));
    same!(s.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
    assert!(s.anisotropy.is_none() && s.compare.is_none());
    let s = sampler(&desc(D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT));
    same!(s.compare, Some(vk::CompareOp::GREATER));
    same!(s.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    same!(s.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
    let s = sampler(&desc(D3D12_FILTER_ANISOTROPIC));
    assert_eq!(s.anisotropy, Some(8));
    same!((s.min_filter, s.mag_filter), (LINEAR, LINEAR));
    let s = sampler(&desc(D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT));
    assert_eq!(s.anisotropy, Some(8));
    same!(s.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    let s = sampler(&desc(D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_POINT));
    same!(s.reduction, vk::SamplerReductionMode::MAX);
    assert!(s.compare.is_none());
    same!(
        sampler(&desc(D3D12_FILTER_MINIMUM_ANISOTROPIC)).reduction,
        vk::SamplerReductionMode::MIN
    );
    let mut d = desc(D3D12_FILTER_ANISOTROPIC);
    d.max_anisotropy = 0;
    assert_eq!(sampler(&d).anisotropy, Some(1));
    d.max_anisotropy = 64;
    assert_eq!(sampler(&d).anisotropy, Some(16));
}

#[test]
fn addresses_lods_and_borders() {
    let s = sampler(&desc(D3D12_FILTER_MIN_MAG_MIP_POINT));
    same!(
        s.address,
        [
            vk::SamplerAddressMode::REPEAT,
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        ]
    );
    assert_eq!((s.mip_lod_bias, s.max_lod), (F32(-0.5), F32(f32::MAX)));
    // No address mode reads the border: it is not part of the key.
    same!(s.border_color, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    let mut d = desc(D3D12_FILTER_MIN_MAG_MIP_POINT);
    d.address[2] = 4;
    same!(
        sampler(&d).border_color,
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    );
    d.border = BorderDesc::Static(3);
    same!(sampler(&d).border_color, vk::BorderColor::INT_OPAQUE_BLACK);
    d.border = BorderDesc::Float([F32(0.0), F32(0.0), F32(0.0), F32(1.0)]);
    let s = sampler(&d);
    same!(s.border_color, vk::BorderColor::FLOAT_OPAQUE_BLACK);
    assert_eq!(s.custom_border, None);
    d.border = BorderDesc::Float([F32(0.5), F32(0.0), F32(0.0), F32(1.0)]);
    let s = sampler(&d);
    same!(s.border_color, vk::BorderColor::FLOAT_CUSTOM_EXT);
    assert_eq!(
        s.custom_border,
        Some([0.5f32.to_bits(), 0, 0, 1.0f32.to_bits()])
    );
    d.border = BorderDesc::Uint([7, 0, 0, 1]);
    let s = sampler(&d);
    same!(s.border_color, vk::BorderColor::INT_CUSTOM_EXT);
    assert_eq!(s.custom_border, Some([7, 0, 0, 1]));
    // LODs Vulkan would refuse.
    d.min_lod = F32(4.0);
    d.max_lod = F32(2.0);
    assert_eq!(sampler(&d).max_lod, F32(4.0));
    d.min_lod = F32(f32::NAN);
    d.max_lod = F32(f32::NAN);
    let s = sampler(&d);
    assert_eq!((s.min_lod, s.max_lod), (F32(0.0), F32(vk::LOD_CLAMP_NONE)));
    same!(address_mode(0), vk::SamplerAddressMode::CLAMP_TO_EDGE);
}

#[test]
fn heap_samplers_read_their_border_from_the_union_the_flag_names() {
    let mut d = D3D12_SAMPLER_DESC2 {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        Flags: D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
        ..Default::default()
    };
    d.Anonymous.UintBorderColor = [1, 1, 1, 1];
    same!(
        sampler(&SamplerDesc::from(&d)).border_color,
        vk::BorderColor::INT_OPAQUE_WHITE
    );
    d.Flags = D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
    d.Anonymous.FloatBorderColor = [1.0; 4];
    let s = sampler(&SamplerDesc::from(&d));
    same!(s.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
    assert!(s.unnormalized);
    // Linear mips: not a sampler Vulkan makes unnormalised.
    assert!(!s.unnormalized_valid());
    assert_eq!((s.min_lod, s.max_lod), (F32(0.0), F32(0.0)));
    d.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    let s = sampler(&SamplerDesc::from(&d));
    assert!(s.unnormalized_valid());
    let plain = D3D12_SAMPLER_DESC {
        BorderColor: [0.0, 0.0, 0.0, 1.0],
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        ..Default::default()
    };
    same!(
        sampler(&SamplerDesc::from(&plain)).border_color,
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    );
}

#[test]
fn viewports_flip_y_by_a_negative_height_and_scissors_clamp_to_the_origin() {
    let v = viewport(&D3D12_VIEWPORT {
        TopLeftX: 10.0,
        TopLeftY: 20.0,
        Width: 640.0,
        Height: 360.0,
        MinDepth: -1.0,
        MaxDepth: 2.0,
    })
    .unwrap();
    assert_eq!((v.x, v.y, v.width, v.height), (10.0, 380.0, 640.0, -360.0));
    assert_eq!((v.min_depth, v.max_depth), (0.0, 1.0));
    // The top edge maps where D3D12 maps it: y = -1 lands at the bottom.
    let ndc = |y: f32| v.y + v.height * (y + 1.0) / 2.0;
    assert_eq!((ndc(1.0), ndc(-1.0)), (20.0, 380.0));
    let reversed = viewport(&D3D12_VIEWPORT {
        Width: 1.0,
        Height: 1.0,
        MinDepth: 1.0,
        MaxDepth: 0.0,
        ..Default::default()
    })
    .unwrap();
    assert_eq!((reversed.min_depth, reversed.max_depth), (1.0, 0.0));
    assert!(
        viewport(&D3D12_VIEWPORT {
            Width: 0.0,
            Height: 1.0,
            ..Default::default()
        })
        .is_none()
    );
    assert!(
        viewport(&D3D12_VIEWPORT {
            Width: 1.0,
            Height: f32::NAN,
            ..Default::default()
        })
        .is_none()
    );
    let s = scissor(&RECT {
        left: -5,
        top: 3,
        right: 100,
        bottom: 50,
    });
    assert_eq!(
        (s.offset.x, s.offset.y, s.extent.width, s.extent.height),
        (0, 3, 100, 47)
    );
    let s = scissor(&RECT {
        left: 10,
        top: 10,
        right: 5,
        bottom: 5,
    });
    assert_eq!((s.extent.width, s.extent.height), (0, 0));
    let s = scissor(&RECT {
        left: i32::MIN,
        top: 0,
        right: i32::MAX,
        bottom: 1,
    });
    assert_eq!(s.extent.width, i32::MAX as u32);
}

#[test]
fn barrier_layouts_cover_the_queue_specific_ones() {
    use vk::ImageLayout as L;
    same!(layout(D3D12_BARRIER_LAYOUT_UNDEFINED), L::UNDEFINED);
    same!(layout(D3D12_BARRIER_LAYOUT_COMMON), L::GENERAL);
    same!(
        layout(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
        L::COLOR_ATTACHMENT_OPTIMAL
    );
    same!(
        layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ),
        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    );
    for (generic, queue) in [
        (
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
            ],
        ),
        (
            D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
            ],
        ),
        (
            D3D12_BARRIER_LAYOUT_COPY_DEST,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
            ],
        ),
        (
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
            ],
        ),
        (
            D3D12_BARRIER_LAYOUT_GENERIC_READ,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
            ],
        ),
        (
            D3D12_BARRIER_LAYOUT_COMMON,
            [
                D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            ],
        ),
    ] {
        for q in queue {
            same!(layout(q), layout(generic));
        }
    }
    same!(
        layout(D3D12_BARRIER_LAYOUT_RESOLVE_DEST),
        L::TRANSFER_DST_OPTIMAL
    );
    same!(layout(D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON), L::GENERAL);
    same!(layout(D3D12_BARRIER_LAYOUT(1000)), L::GENERAL);
}

#[test]
fn barrier_syncs_and_accesses_combine_bit_by_bit() {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    same!(sync(D3D12_BARRIER_SYNC_NONE), S::NONE);
    same!(sync(D3D12_BARRIER_SYNC_ALL), S::ALL_COMMANDS);
    same!(
        sync(D3D12_BARRIER_SYNC_PIXEL_SHADING | D3D12_BARRIER_SYNC_COPY),
        S::FRAGMENT_SHADER | S::COPY
    );
    same!(
        sync(D3D12_BARRIER_SYNC_DEPTH_STENCIL),
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS
    );
    same!(sync(D3D12_BARRIER_SYNC_RAYTRACING), S::COMPUTE_SHADER);
    same!(sync(D3D12_BARRIER_SYNC_SPLIT), S::NONE);
    same!(sync(D3D12_BARRIER_SYNC_VIDEO_DECODE), S::ALL_COMMANDS);
    assert!(sync(D3D12_BARRIER_SYNC_VERTEX_SHADING).contains(S::VERTEX_ATTRIBUTE_INPUT));
    same!(access(D3D12_BARRIER_ACCESS_NO_ACCESS), A::NONE);
    same!(
        access(D3D12_BARRIER_ACCESS_COMMON),
        A::MEMORY_READ | A::MEMORY_WRITE
    );
    same!(
        access(D3D12_BARRIER_ACCESS_RENDER_TARGET | D3D12_BARRIER_ACCESS_COPY_SOURCE),
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_READ
    );
    same!(
        access(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
        A::INDIRECT_COMMAND_READ
    );
    assert!(access(D3D12_BARRIER_ACCESS_CONSTANT_BUFFER).contains(A::UNIFORM_READ));
}

#[test]
fn legacy_states_take_the_one_layout_that_serves_all_their_parts() {
    use vk::ImageLayout as L;
    let s = |bits: D3D12_RESOURCE_STATES| legacy(bits);
    same!(
        s(D3D12_RESOURCE_STATE_COMMON).stages,
        vk::PipelineStageFlags2::ALL_COMMANDS
    );
    same!(
        s(D3D12_RESOURCE_STATE_RENDER_TARGET).layout,
        L::COLOR_ATTACHMENT_OPTIMAL
    );
    same!(
        s(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE).layout,
        L::SHADER_READ_ONLY_OPTIMAL
    );
    same!(
        s(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE).layout,
        L::SHADER_READ_ONLY_OPTIMAL
    );
    same!(
        s(D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE).layout,
        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    );
    let g = s(D3D12_RESOURCE_STATE_GENERIC_READ);
    same!(g.layout, L::GENERAL);
    assert!(
        g.access
            .contains(vk::AccessFlags2::INDEX_READ | vk::AccessFlags2::TRANSFER_READ)
    );
    assert!(
        !g.access
            .intersects(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
    );
    same!(
        s(D3D12_RESOURCE_STATE_COPY_DEST).layout,
        L::TRANSFER_DST_OPTIMAL
    );
    same!(s(D3D12_RESOURCE_STATE_UNORDERED_ACCESS).layout, L::GENERAL);
    same!(
        s(D3D12_RESOURCE_STATE_STREAM_OUT).stages,
        vk::PipelineStageFlags2::ALL_COMMANDS
    );
    // Buffer-only states have no layout of their own.
    same!(s(D3D12_RESOURCE_STATE_INDEX_BUFFER).layout, L::GENERAL);
    let (stages, access) = uav_barrier();
    assert!(stages.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(access.contains(vk::AccessFlags2::SHADER_STORAGE_WRITE));
    same!(aliasing_barrier().0, vk::PipelineStageFlags2::ALL_COMMANDS);
}
