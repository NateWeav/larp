use super::*;

/// Sampler `register` in `space`, seen by `visibility`.
pub(crate) fn sampler(
    register: u32,
    space: u32,
    visibility: Visibility,
    filter: u32,
) -> StaticSampler {
    StaticSampler {
        desc: SamplerDesc {
            filter,
            address: [3, 3, 3],
            mip_lod_bias: F32(0.0),
            max_anisotropy: 1,
            comparison: 1,
            border: BorderDesc::Static(0),
            min_lod: F32(0.0),
            max_lod: F32(f32::MAX),
            flags: 0,
        },
        register,
        space,
        visibility,
    }
}

fn constants(register: u32, space: u32, dwords: u32, visibility: Visibility) -> Parameter {
    Parameter {
        visibility,
        kind: Kind::Constants {
            register,
            space,
            dwords,
        },
    }
}

fn descriptor(register: u32, space: u32, flags: u32) -> Descriptor {
    Descriptor {
        register,
        space,
        flags,
    }
}

fn range(kind: RangeKind, count: u32, base: u32, space: u32, flags: u32, offset: u32) -> Range {
    Range {
        kind,
        count,
        base_register: base,
        space,
        flags,
        offset,
    }
}

/// A pipeline's root signature as `larp-gpu`'s `pipeline/host.rs` builds
/// one: per stage its user data constants (`b0`, space 0), its root
/// descriptors (`b`/`t<slot>`, space 1, data volatile), its root UAVs as
/// one-view tables (space 1, volatile), and its immediate samplers
/// (`s0..`, space 0); version 1.1, the heaps directly indexed.
pub(crate) fn host_graphics() -> RootSignature {
    use Visibility::{Pixel, Vertex};
    let volatile = 0x3;
    let mut parameters = Vec::new();
    for (stage, dwords) in [(Vertex, 12), (Pixel, 20)] {
        parameters.push(constants(0, 0, dwords, stage));
        parameters.push(Parameter {
            visibility: stage,
            kind: Kind::Cbv(descriptor(5, 1, 0x2)),
        });
        parameters.push(Parameter {
            visibility: stage,
            kind: Kind::Srv(descriptor(9, 1, 0x2)),
        });
        parameters.push(Parameter {
            visibility: stage,
            kind: Kind::Table(vec![range(RangeKind::Uav, 1, 3, 1, volatile, 0)]),
        });
    }
    RootSignature {
        version: Version::V1_1,
        flags: FLAG_INPUT_ASSEMBLER
            | FLAG_HEAP_DIRECTLY_INDEXED
            | FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        parameters,
        static_samplers: vec![
            sampler(0, 0, Vertex, 0x15),
            sampler(0, 0, Pixel, 0x55),
            sampler(1, 0, Pixel, 0x94),
        ],
    }
}

/// A compute pipeline's from `pipeline/host.rs`: everything seen by all.
pub(crate) fn host_compute() -> RootSignature {
    RootSignature {
        version: Version::V1_1,
        flags: FLAG_HEAP_DIRECTLY_INDEXED | FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        parameters: vec![
            constants(0, 0, 64, Visibility::All),
            Parameter {
                visibility: Visibility::All,
                kind: Kind::Srv(descriptor(2, 1, 0x2)),
            },
            Parameter {
                visibility: Visibility::All,
                kind: Kind::Uav(descriptor(7, 1, 0x2)),
            },
            Parameter {
                visibility: Visibility::All,
                kind: Kind::Table(vec![range(RangeKind::Srv, 1, 4, 1, 0x3, 0)]),
            },
        ],
        static_samplers: vec![sampler(0, 0, Visibility::All, 0x15)],
    }
}

/// `mvfg.rs`'s: 16 constants and a table of 6 views read and 10 written,
/// one sampler; version 1.0.
pub(crate) fn mvfg() -> RootSignature {
    RootSignature {
        version: Version::V1_0,
        flags: 0,
        parameters: vec![
            constants(0, 0, 16, Visibility::All),
            Parameter {
                visibility: Visibility::All,
                kind: Kind::Table(vec![
                    range(RangeKind::Srv, 6, 0, 0, 0x3, 0),
                    range(RangeKind::Uav, 10, 0, 0, 0x3, 6),
                ]),
            },
        ],
        static_samplers: vec![sampler(0, 0, Visibility::All, 0x15)],
    }
}

/// `planes.rs`'s: a one-view table and 3 constants for the pixel stage.
pub(crate) fn planes() -> RootSignature {
    RootSignature {
        version: Version::V1_0,
        flags: 0,
        parameters: vec![
            Parameter {
                visibility: Visibility::Pixel,
                kind: Kind::Table(vec![range(RangeKind::Srv, 1, 0, 0, 0x3, APPEND)]),
            },
            constants(0, 0, 3, Visibility::Pixel),
        ],
        static_samplers: vec![sampler(0, 0, Visibility::Pixel, 0x15)],
    }
}

/// `rt.rs`'s and `indirect.rs`'s: constants and root views, no samplers.
pub(crate) fn root_views() -> RootSignature {
    let all = Visibility::All;
    RootSignature {
        version: Version::V1_0,
        flags: 0,
        parameters: vec![
            constants(0, 0, 16, all),
            Parameter {
                visibility: all,
                kind: Kind::Srv(descriptor(0, 0, 0x2)),
            },
            Parameter {
                visibility: all,
                kind: Kind::Srv(descriptor(1, 0, 0x2)),
            },
            Parameter {
                visibility: all,
                kind: Kind::Uav(descriptor(0, 0, 0x2)),
            },
        ],
        static_samplers: vec![],
    }
}

/// Every kind of parameter and range, every visibility.
pub(crate) fn everything(version: Version) -> RootSignature {
    use Visibility::*;
    let flags = |f: u32| if version == Version::V1_0 { 0x3 } else { f };
    let mut s = RootSignature {
        version,
        flags: FLAG_INPUT_ASSEMBLER | 0x8,
        parameters: vec![
            constants(3, 0, 4, All),
            Parameter {
                visibility: Vertex,
                kind: Kind::Cbv(descriptor(
                    1,
                    2,
                    if version == Version::V1_0 { 0x2 } else { 0x8 },
                )),
            },
            Parameter {
                visibility: Pixel,
                kind: Kind::Srv(descriptor(
                    3,
                    1,
                    if version == Version::V1_0 { 0x2 } else { 0 },
                )),
            },
            Parameter {
                visibility: Mesh,
                kind: Kind::Uav(descriptor(2, 0, 0x2)),
            },
            Parameter {
                visibility: Hull,
                kind: Kind::Table(vec![
                    range(RangeKind::Cbv, 2, 4, 3, flags(0x4), 10),
                    range(RangeKind::Uav, 3, 7, 4, flags(0x1), APPEND),
                    range(RangeKind::Srv, u32::MAX, 0, 5, flags(0x1), APPEND),
                ]),
            },
            Parameter {
                visibility: Pixel,
                kind: Kind::Table(vec![range(
                    RangeKind::Sampler,
                    4,
                    0,
                    1,
                    if version == Version::V1_0 { 0x1 } else { 0 },
                    0,
                )]),
            },
            constants(0, 7, 1, Geometry),
            constants(0, 7, 2, Amplification),
        ],
        static_samplers: vec![sampler(0, 0, All, 0x15), sampler(1, 0, Pixel, 0x55)],
    };
    s.static_samplers[1].desc.border = BorderDesc::Static(2);
    s.static_samplers[1].desc.max_anisotropy = 16;
    s.static_samplers[1].desc.mip_lod_bias = F32(-1.5);
    if version == Version::V1_2 {
        // Unnormalised coordinates: D3D12 wants one filter for both, point
        // mips, and LOD clamps and bias of 0.
        s.static_samplers[0].desc.flags = 0x2;
        s.static_samplers[0].desc.filter = 0x14;
        s.static_samplers[0].desc.max_lod = F32(0.0);
    }
    s
}

fn put(out: &mut Vec<u8>, words: &[u32]) {
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// `rs` as an `RTS0` part, laid out as the parser reads it: the header,
/// the parameters, their payloads, then the samplers.
pub(crate) fn encode_part(rs: &RootSignature) -> Vec<u8> {
    let with_flags = rs.version >= Version::V1_1;
    let version = match rs.version {
        Version::V1_0 => 1,
        Version::V1_1 => 2,
        Version::V1_2 => 3,
    };
    let mut payloads: Vec<u8> = Vec::new();
    let payload_base = 24 + 12 * rs.parameters.len();
    let mut params = Vec::new();
    for p in &rs.parameters {
        let at = (payload_base + payloads.len()) as u32;
        let descriptor = |d: &Descriptor| {
            if with_flags {
                vec![d.register, d.space, d.flags]
            } else {
                vec![d.register, d.space]
            }
        };
        let (kind, words) = match &p.kind {
            Kind::Table(ranges) => {
                let ranges_at = at + 8;
                let mut words = vec![ranges.len() as u32, ranges_at];
                for r in ranges {
                    words.extend([r.kind as u32, r.count, r.base_register, r.space]);
                    if with_flags {
                        words.push(r.flags);
                    }
                    words.push(r.offset);
                }
                (0, words)
            }
            Kind::Constants {
                register,
                space,
                dwords,
            } => (1, vec![*register, *space, *dwords]),
            Kind::Cbv(d) => (2, descriptor(d)),
            Kind::Srv(d) => (3, descriptor(d)),
            Kind::Uav(d) => (4, descriptor(d)),
        };
        params.extend([kind, p.visibility as u32, at]);
        put(&mut payloads, &words);
    }
    let samplers_at = (payload_base + payloads.len()) as u32;
    let mut out = Vec::new();
    put(
        &mut out,
        &[
            version,
            rs.parameters.len() as u32,
            24,
            rs.static_samplers.len() as u32,
            samplers_at,
            rs.flags,
        ],
    );
    put(&mut out, &params);
    out.extend(payloads);
    for s in &rs.static_samplers {
        let d = &s.desc;
        let BorderDesc::Static(border) = d.border else {
            panic!("a static sampler has a static border");
        };
        put(
            &mut out,
            &[
                d.filter,
                d.address[0],
                d.address[1],
                d.address[2],
                d.mip_lod_bias.0.to_bits(),
                d.max_anisotropy,
                d.comparison,
                border,
                d.min_lod.0.to_bits(),
                d.max_lod.0.to_bits(),
                s.register,
                s.space,
                s.visibility as u32,
            ],
        );
        if rs.version >= Version::V1_2 {
            put(&mut out, &[d.flags]);
        }
    }
    out
}

/// `rs` in a DXBC container, after another part so the search is tested.
pub(crate) fn encode(rs: &RootSignature) -> Vec<u8> {
    let part = encode_part(rs);
    let other = b"padding!";
    let first = 32 + 8;
    let second = first + 8 + other.len();
    let total = second + 8 + part.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0u8; 16]);
    put(&mut out, &[1, total as u32, 2, first as u32, second as u32]);
    out.extend(b"STAT");
    put(&mut out, &[other.len() as u32]);
    out.extend(other);
    out.extend(b"RTS0");
    put(&mut out, &[part.len() as u32]);
    out.extend(part);
    assert_eq!(out.len(), total);
    out
}

fn all_signatures() -> Vec<RootSignature> {
    vec![
        host_graphics(),
        host_compute(),
        mvfg(),
        planes(),
        root_views(),
        everything(Version::V1_0),
        everything(Version::V1_1),
        everything(Version::V1_2),
    ]
}

#[test]
fn every_signature_reads_back_as_it_was_written() {
    for rs in all_signatures() {
        assert_eq!(parse(&encode(&rs)).unwrap(), rs);
    }
}

#[test]
fn flags_name_what_the_layout_needs() {
    let g = host_graphics();
    assert!(g.input_assembler() && g.heap_directly_indexed() && g.sampler_heap_directly_indexed());
    let c = host_compute();
    assert!(!c.input_assembler());
    assert!(!mvfg().heap_directly_indexed());
}

#[test]
fn a_truncated_blob_is_an_error_at_every_length() {
    for rs in all_signatures() {
        let blob = encode(&rs);
        for len in 0..blob.len() {
            assert!(parse(&blob[..len]).is_err(), "{len} of {}", blob.len());
        }
        // The part cut short inside a container that says so.
        let part = encode_part(&rs);
        for len in 0..part.len() {
            let _ = parse_part(&part[..len]);
        }
    }
}

#[test]
fn corrupted_blobs_are_errors_or_signatures_never_panics() {
    // A fixed sequence, so a failure reproduces.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut parsed = 0;
    for rs in all_signatures() {
        let blob = encode(&rs);
        for _ in 0..4000 {
            let mut b = blob.clone();
            for _ in 0..1 + next() % 4 {
                let at = (next() % b.len() as u64) as usize;
                b[at] = match next() % 4 {
                    0 => 0xff,
                    1 => 0,
                    2 => b[at] ^ (1 << (next() % 8)),
                    _ => next() as u8,
                };
            }
            parsed += usize::from(parse(&b).is_ok());
        }
        // Every word set to the values that stress offsets and counts.
        for at in (0..blob.len()).step_by(4) {
            for v in [0u32, 1, 0x7fff_ffff, 0xffff_fff0, u32::MAX] {
                let mut b = blob.clone();
                b[at..at + 4].copy_from_slice(&v.to_le_bytes());
                parsed += usize::from(parse(&b).is_ok());
            }
        }
    }
    // Some corruptions only change a value (a register, a filter).
    assert!(parsed > 0);
}

#[test]
fn malformed_containers_and_parts_name_what_is_wrong() {
    assert!(parse(b"").is_err());
    assert!(parse(&[0u8; 64]).is_err());
    let mut blob = encode(&mvfg());
    // A version past 1.2.
    let at = blob.len() - encode_part(&mvfg()).len();
    blob[at] = 4;
    assert!(parse(&blob).unwrap_err().to_string().contains("version 4"));
    // No RTS0 part.
    let mut blob = encode(&mvfg());
    let at = blob.iter().position(|_| true).unwrap() + 32 + 8 + 8 + 8;
    blob[at..at + 4].copy_from_slice(b"XXXX");
    assert!(parse(&blob).unwrap_err().to_string().contains("no RTS0"));
    // A count of parameters past the part.
    let mut part = encode_part(&mvfg());
    part[4..8].copy_from_slice(&1000u32.to_le_bytes());
    assert!(parse_part(&part).is_err());
    // An unknown parameter type and visibility.
    let mut part = encode_part(&mvfg());
    part[24..28].copy_from_slice(&5u32.to_le_bytes());
    assert!(parse_part(&part).is_err());
    let mut part = encode_part(&mvfg());
    part[28..32].copy_from_slice(&8u32.to_le_bytes());
    assert!(parse_part(&part).is_err());
}

/// Round trips through the system's serializer.
#[cfg(windows)]
mod runtime {
    use super::*;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;

    fn static_desc(s: &StaticSampler) -> D3D12_STATIC_SAMPLER_DESC1 {
        let BorderDesc::Static(border) = s.desc.border else {
            panic!("a static sampler has a static border");
        };
        D3D12_STATIC_SAMPLER_DESC1 {
            Filter: D3D12_FILTER(s.desc.filter as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.desc.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.desc.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.desc.address[2] as i32),
            MipLODBias: s.desc.mip_lod_bias.0,
            MaxAnisotropy: s.desc.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.desc.comparison as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(border as i32),
            MinLOD: s.desc.min_lod.0,
            MaxLOD: s.desc.max_lod.0,
            ShaderRegister: s.register,
            RegisterSpace: s.space,
            ShaderVisibility: D3D12_SHADER_VISIBILITY(s.visibility as i32),
            Flags: D3D12_SAMPLER_FLAGS(s.desc.flags as i32),
        }
    }

    fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
        // SAFETY: the blob's own pointer and size.
        unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec()
        }
    }

    /// `rs` serialized by the system in its version, the error text where
    /// the serializer refuses it.
    fn serialize(rs: &RootSignature) -> Result<Vec<u8>, String> {
        let samplers1: Vec<D3D12_STATIC_SAMPLER_DESC1> =
            rs.static_samplers.iter().map(static_desc).collect();
        let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = samplers1
            .iter()
            .map(|s| D3D12_STATIC_SAMPLER_DESC {
                Filter: s.Filter,
                AddressU: s.AddressU,
                AddressV: s.AddressV,
                AddressW: s.AddressW,
                MipLODBias: s.MipLODBias,
                MaxAnisotropy: s.MaxAnisotropy,
                ComparisonFunc: s.ComparisonFunc,
                BorderColor: s.BorderColor,
                MinLOD: s.MinLOD,
                MaxLOD: s.MaxLOD,
                ShaderRegister: s.ShaderRegister,
                RegisterSpace: s.RegisterSpace,
                ShaderVisibility: s.ShaderVisibility,
            })
            .collect();
        // Every parameter's ranges, in both forms, alive through the call.
        let ranges0: Vec<Vec<D3D12_DESCRIPTOR_RANGE>> = rs
            .parameters
            .iter()
            .map(|p| match &p.kind {
                Kind::Table(r) => r
                    .iter()
                    .map(|r| D3D12_DESCRIPTOR_RANGE {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(r.kind as i32),
                        NumDescriptors: r.count,
                        BaseShaderRegister: r.base_register,
                        RegisterSpace: r.space,
                        OffsetInDescriptorsFromTableStart: r.offset,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        let ranges1: Vec<Vec<D3D12_DESCRIPTOR_RANGE1>> = rs
            .parameters
            .iter()
            .map(|p| match &p.kind {
                Kind::Table(r) => r
                    .iter()
                    .map(|r| D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(r.kind as i32),
                        NumDescriptors: r.count,
                        BaseShaderRegister: r.base_register,
                        RegisterSpace: r.space,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAGS(r.flags as i32),
                        OffsetInDescriptorsFromTableStart: r.offset,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        let kind = |k: &Kind| {
            D3D12_ROOT_PARAMETER_TYPE(match k {
                Kind::Table(_) => 0,
                Kind::Constants { .. } => 1,
                Kind::Cbv(_) => 2,
                Kind::Srv(_) => 3,
                Kind::Uav(_) => 4,
            })
        };
        let params0: Vec<D3D12_ROOT_PARAMETER> = rs
            .parameters
            .iter()
            .zip(&ranges0)
            .map(|(p, r)| D3D12_ROOT_PARAMETER {
                ParameterType: kind(&p.kind),
                Anonymous: match &p.kind {
                    Kind::Table(_) => D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: r.len() as u32,
                            pDescriptorRanges: r.as_ptr(),
                        },
                    },
                    Kind::Constants {
                        register,
                        space,
                        dwords,
                    } => D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: *register,
                            RegisterSpace: *space,
                            Num32BitValues: *dwords,
                        },
                    },
                    Kind::Cbv(d) | Kind::Srv(d) | Kind::Uav(d) => D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: d.register,
                            RegisterSpace: d.space,
                        },
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY(p.visibility as i32),
            })
            .collect();
        let params1: Vec<D3D12_ROOT_PARAMETER1> = rs
            .parameters
            .iter()
            .zip(&ranges1)
            .map(|(p, r)| D3D12_ROOT_PARAMETER1 {
                ParameterType: kind(&p.kind),
                Anonymous: match &p.kind {
                    Kind::Table(_) => D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: r.len() as u32,
                            pDescriptorRanges: r.as_ptr(),
                        },
                    },
                    Kind::Constants {
                        register,
                        space,
                        dwords,
                    } => D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: *register,
                            RegisterSpace: *space,
                            Num32BitValues: *dwords,
                        },
                    },
                    Kind::Cbv(d) | Kind::Srv(d) | Kind::Uav(d) => D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: d.register,
                            RegisterSpace: d.space,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAGS(d.flags as i32),
                        },
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY(p.visibility as i32),
            })
            .collect();
        let flags = D3D12_ROOT_SIGNATURE_FLAGS(rs.flags as i32);
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: match rs.version {
                Version::V1_0 => D3D_ROOT_SIGNATURE_VERSION_1_0,
                Version::V1_1 => D3D_ROOT_SIGNATURE_VERSION_1_1,
                Version::V1_2 => D3D_ROOT_SIGNATURE_VERSION_1_2,
            },
            Anonymous: match rs.version {
                Version::V1_0 => D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                        NumParameters: params0.len() as u32,
                        pParameters: params0.as_ptr(),
                        NumStaticSamplers: samplers.len() as u32,
                        pStaticSamplers: samplers.as_ptr(),
                        Flags: flags,
                    },
                },
                Version::V1_1 => D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params1.len() as u32,
                        pParameters: params1.as_ptr(),
                        NumStaticSamplers: samplers.len() as u32,
                        pStaticSamplers: samplers.as_ptr(),
                        Flags: flags,
                    },
                },
                Version::V1_2 => D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_2: D3D12_ROOT_SIGNATURE_DESC2 {
                        NumParameters: params1.len() as u32,
                        pParameters: params1.as_ptr(),
                        NumStaticSamplers: samplers1.len() as u32,
                        pStaticSamplers: samplers1.as_ptr(),
                        Flags: flags,
                    },
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        // SAFETY: the description points at the arrays above, alive
        // through the call.
        let made =
            unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) };
        match (made, blob) {
            (Ok(()), Some(blob)) => Ok(blob_bytes(&blob)),
            (made, _) => Err(error
                .map(|e| String::from_utf8_lossy(&blob_bytes(&e)).into_owned())
                .unwrap_or_else(|| format!("{made:?}"))),
        }
    }

    /// The 1.0 serializer of `D3D12SerializeRootSignature`, which the
    /// layer's own passes call.
    fn serialize_unversioned(rs: &RootSignature) -> Vec<u8> {
        assert_eq!(rs.version, Version::V1_0);
        let ranges: Vec<Vec<D3D12_DESCRIPTOR_RANGE>> = rs
            .parameters
            .iter()
            .map(|p| match &p.kind {
                Kind::Table(r) => r
                    .iter()
                    .map(|r| D3D12_DESCRIPTOR_RANGE {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(r.kind as i32),
                        NumDescriptors: r.count,
                        BaseShaderRegister: r.base_register,
                        RegisterSpace: r.space,
                        OffsetInDescriptorsFromTableStart: r.offset,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        let params: Vec<D3D12_ROOT_PARAMETER> = rs
            .parameters
            .iter()
            .zip(&ranges)
            .map(|(p, r)| {
                let (kind, anonymous) = match &p.kind {
                    Kind::Table(_) => (
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        D3D12_ROOT_PARAMETER_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                                NumDescriptorRanges: r.len() as u32,
                                pDescriptorRanges: r.as_ptr(),
                            },
                        },
                    ),
                    Kind::Constants {
                        register,
                        space,
                        dwords,
                    } => (
                        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        D3D12_ROOT_PARAMETER_0 {
                            Constants: D3D12_ROOT_CONSTANTS {
                                ShaderRegister: *register,
                                RegisterSpace: *space,
                                Num32BitValues: *dwords,
                            },
                        },
                    ),
                    Kind::Cbv(d) | Kind::Srv(d) | Kind::Uav(d) => (
                        match &p.kind {
                            Kind::Cbv(_) => D3D12_ROOT_PARAMETER_TYPE_CBV,
                            Kind::Srv(_) => D3D12_ROOT_PARAMETER_TYPE_SRV,
                            _ => D3D12_ROOT_PARAMETER_TYPE_UAV,
                        },
                        D3D12_ROOT_PARAMETER_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR {
                                ShaderRegister: d.register,
                                RegisterSpace: d.space,
                            },
                        },
                    ),
                };
                D3D12_ROOT_PARAMETER {
                    ParameterType: kind,
                    Anonymous: anonymous,
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(p.visibility as i32),
                }
            })
            .collect();
        let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = rs
            .static_samplers
            .iter()
            .map(|s| {
                let d = static_desc(s);
                D3D12_STATIC_SAMPLER_DESC {
                    Filter: d.Filter,
                    AddressU: d.AddressU,
                    AddressV: d.AddressV,
                    AddressW: d.AddressW,
                    MipLODBias: d.MipLODBias,
                    MaxAnisotropy: d.MaxAnisotropy,
                    ComparisonFunc: d.ComparisonFunc,
                    BorderColor: d.BorderColor,
                    MinLOD: d.MinLOD,
                    MaxLOD: d.MaxLOD,
                    ShaderRegister: d.ShaderRegister,
                    RegisterSpace: d.RegisterSpace,
                    ShaderVisibility: d.ShaderVisibility,
                }
            })
            .collect();
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAGS(rs.flags as i32),
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: as above.
        unsafe {
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
        }
        .expect("the 1.0 serializer takes the layer's signatures");
        blob_bytes(&blob.expect("a blob"))
    }

    /// `rs` in another version: 1.0 drops the flags (and reads them as
    /// D3D12 defines them for 1.0), before 1.2 the samplers' flags.
    fn as_version(rs: &RootSignature, version: Version) -> RootSignature {
        let mut out = rs.clone();
        out.version = version;
        for p in &mut out.parameters {
            match &mut p.kind {
                Kind::Cbv(d) | Kind::Srv(d) | Kind::Uav(d) if version == Version::V1_0 => {
                    d.flags = 0x2
                }
                Kind::Table(ranges) if version == Version::V1_0 => {
                    for r in ranges {
                        r.flags = if r.kind == RangeKind::Sampler {
                            0x1
                        } else {
                            0x3
                        };
                    }
                }
                _ => {}
            }
        }
        if version < Version::V1_2 {
            for s in &mut out.static_samplers {
                s.desc.flags = 0;
            }
        }
        out
    }

    #[test]
    fn the_system_serializer_s_blobs_parse_to_what_was_serialized_in_every_version() {
        let mut compared = 0;
        let mut refused = Vec::new();
        let sigs = [
            host_graphics(),
            host_compute(),
            mvfg(),
            planes(),
            root_views(),
            everything(Version::V1_2),
        ];
        for rs in &sigs {
            for version in [Version::V1_0, Version::V1_1, Version::V1_2] {
                let want = as_version(rs, version);
                match serialize(&want) {
                    Ok(blob) => {
                        assert_eq!(parse(&blob).unwrap(), want, "{version:?}");
                        compared += 1;
                    }
                    Err(e) => refused.push(format!("{version:?}: {}", e.trim())),
                }
            }
        }
        for rs in [mvfg(), planes(), root_views()] {
            assert_eq!(parse(&serialize_unversioned(&rs)).unwrap(), rs);
            compared += 1;
        }
        eprintln!("root signatures: {compared} serialized and read back; refused: {refused:?}");
        // Every signature in every version the system has: 1.0 and 1.1
        // always, 1.2 on a runtime that has it (none refused, or all).
        let without_1_2 =
            refused.len() == sigs.len() && refused.iter().all(|r| r.starts_with("V1_2"));
        assert!(refused.is_empty() || without_1_2, "{refused:?}");
        assert_eq!(compared + refused.len(), 3 * sigs.len() + 3);
    }
}
