//! The `dx.op` calls, by opcode, as SPIR-V.
//!
//! Each keeps D3D's meaning, which the lowering was written against:
//!
//! * float minimum and maximum return the number of a number and a NaN
//!   (`NMin`, `NMax`), saturation takes NaN to 0 (`NClamp`);
//! * `firstbit_hi` and `firstbit_shi` count from the top bit, as DXIL's do;
//! * a half widens bit for bit, denormals, infinities and NaN payloads
//!   kept, in integer arithmetic: no host conversion is free to flush;
//! * `discard` makes the lane a helper (`OpDemoteToHelperInvocation`), which
//!   goes on for its quad's derivatives and wave operations; never `OpKill`;
//! * a texture's size at a level past its last reads 0, as D3D's does
//!   (Vulkan leaves it undefined);
//! * a comparison sample's result is in every channel.
//!
//! Anything the lowering does not emit, or that has no exact form here, is
//! refused.

use spirv::{
    BuiltIn, Capability, Decoration, GlslStd450Op, GroupOperation, ImageOperands, MemorySemantics,
    Op as SpvOp, Scope, StorageClass,
};

use super::super::{Const, Ty, TypeDef, V};
use super::builder::{Id, Image, Type};
use super::function::{ALLOCATE_RAY_QUERY, Writer};
use super::interface::List;
use super::refuse;
use crate::ShaderError;

type R<T> = Result<T, ShaderError>;

/// Writes the `dx.op` call `i` (result `id` of module type `ty`, operands
/// `args` from the opcode on).
pub(super) fn call(w: &mut Writer, i: u32, id: Option<Id>, ty: Ty, args: &[V]) -> R<()> {
    let code = w.opcode(i).ok_or(refuse("a call of no intrinsic"))?;
    let a = &args[1..];
    let t = w.ty(ty)?;
    let x = match intrinsic(w, code, a, ty, t)? {
        Some(x) => x,
        None => return Ok(()),
    };
    if let Some(id) = id {
        w.emit_to(SpvOp::CopyObject, t, id, &[x]);
    }
    Ok(())
}

/// Whether `v` is an undefined constant.
fn undef(w: &Writer, v: V) -> bool {
    matches!(v, V::Const(c) if matches!(w.m.consts[c as usize].1, Const::Undef))
}

/// The immediate `v` (an `i8` or `i32` constant).
fn imm(w: &Writer, v: V) -> R<i64> {
    w.m.int_value(v)
        .ok_or(refuse("an intrinsic operand that must be constant"))
}

/// The field types of struct type `ty`.
fn fields(w: &Writer, ty: Ty) -> R<Vec<Ty>> {
    match &w.m.types[ty.0 as usize] {
        TypeDef::Struct(_, f) => Ok(f.clone()),
        _ => Err(refuse("an intrinsic result that is no structure")),
    }
}

/// A structure of type `ty` (`t`) from `parts` of the given types, each
/// converted bit for bit to its field's type; missing fields are undefined.
fn construct(w: &mut Writer, ty: Ty, t: Id, parts: &[(Id, Id)]) -> R<Id> {
    let fs = fields(w, ty)?;
    let mut ids = Vec::with_capacity(fs.len());
    for (k, f) in fs.into_iter().enumerate() {
        let ft = w.ty(f)?;
        ids.push(match parts.get(k) {
            Some(&(x, xt)) if xt == ft => x,
            Some(&(_, xt)) if w.b.declared(xt) == Some(&Type::Bool) => {
                return Err(refuse("a boolean into an intrinsic's result"));
            }
            Some(&(x, _)) => w.emit(SpvOp::Bitcast, ft, &[x]),
            None => w.b.undef(ft),
        });
    }
    Ok(w.emit(SpvOp::CompositeConstruct, t, &ids))
}

/// The components of vector `v` (`n` of type `s`).
fn components(w: &mut Writer, v: Id, s: Id, n: u32) -> Vec<(Id, Id)> {
    (0..n)
        .map(|k| (w.emit(SpvOp::CompositeExtract, s, &[v, k]), s))
        .collect()
}

fn subgroup(w: &mut Writer, cap: Capability) -> Id {
    w.b.capability(Capability::GroupNonUniform);
    w.b.capability(cap);
    w.b.uint(Scope::Subgroup as u32)
}

/// The scalar type of an image's texels and its vector of four.
fn texel_types(w: &mut Writer, image: &Image) -> (Id, Id) {
    (image.sampled_type, w.b.vector(image.sampled_type, 4))
}

/// The number of coordinates of an image (spatial and the layer).
fn coords_of(image: &Image) -> (u32, u32) {
    use spirv::Dim;
    let spatial = match image.dim {
        Dim::Dim1D | Dim::DimBuffer => 1,
        Dim::Dim2D => 2,
        Dim::Dim3D | Dim::DimCube => 3,
        _ => 0,
    };
    (spatial, spatial + u32::from(image.arrayed))
}

/// A vector of `n` (1: a scalar) of `parts`, of scalar type `s`.
fn vector_of(w: &mut Writer, s: Id, parts: &[Id]) -> Id {
    if parts.len() == 1 {
        return parts[0];
    }
    let t = w.b.vector(s, parts.len() as u32);
    w.emit(SpvOp::CompositeConstruct, t, parts)
}

fn intrinsic(w: &mut Writer, code: i64, a: &[V], ty: Ty, t: Id) -> R<Option<Id>> {
    let u = w.b.u32();
    let f = w.b.f32();
    let bool_t = w.b.bool();
    let x = match code {
        // loadInput
        4 => {
            let id = imm(w, a[0])? as usize;
            if imm(w, a[1])? != 0 {
                return Err(refuse("an input row past an element's first"));
            }
            let col = imm(w, a[2])? as u32;
            let vertex = (!undef(w, a[3])).then_some(a[3]);
            w.load_input(id, col, vertex, t)?
        }
        // storeOutput, storeVertexOutput, storePrimitiveOutput
        5 | 171 | 172 => {
            let id = imm(w, a[0])? as usize;
            if imm(w, a[1])? != 0 {
                return Err(refuse("an output row past an element's first"));
            }
            let col = imm(w, a[2])? as u32;
            let vt = w.ty_of(a[3])?;
            let v = w.val(a[3])?;
            let (list, index) = match code {
                5 => (List::Out, None),
                171 => (List::Out, Some(w.val(a[4])?)),
                _ => (List::Prim, Some(w.val(a[4])?)),
            };
            w.store_output(list, id, col, v, vt, index)?;
            return Ok(None);
        }
        // attributeAtVertex
        137 => {
            let id = imm(w, a[0])? as usize;
            if imm(w, a[1])? != 0 {
                return Err(refuse("an input row past an element's first"));
            }
            let col = imm(w, a[2])? as u32;
            w.load_at_vertex(id, col, a[3], t)?
        }
        // unary float operations
        6..=29 => {
            let v = w.val(a[0])?;
            let op = match code {
                6 => GlslStd450Op::FAbs,
                7 => {
                    let ft = w.ty_of(a[0])?;
                    let (zero, one) = float_consts(w, a[0], ft, 0.0, 1.0)?;
                    return Ok(Some(w.ext(ft, GlslStd450Op::NClamp, &[v, zero, one])));
                }
                8 => return Ok(Some(w.emit(SpvOp::IsNan, bool_t, &[v]))),
                9 => return Ok(Some(w.emit(SpvOp::IsInf, bool_t, &[v]))),
                12 => GlslStd450Op::Cos,
                13 => GlslStd450Op::Sin,
                14 => GlslStd450Op::Tan,
                15 => GlslStd450Op::Acos,
                16 => GlslStd450Op::Asin,
                17 => GlslStd450Op::Atan,
                18 => GlslStd450Op::Cosh,
                19 => GlslStd450Op::Sinh,
                20 => GlslStd450Op::Tanh,
                21 => GlslStd450Op::Exp2,
                22 => GlslStd450Op::Fract,
                23 => GlslStd450Op::Log2,
                24 => GlslStd450Op::Sqrt,
                25 => GlslStd450Op::InverseSqrt,
                26 => GlslStd450Op::RoundEven,
                27 => GlslStd450Op::Floor,
                28 => GlslStd450Op::Ceil,
                29 => GlslStd450Op::Trunc,
                _ => return Err(refuse("a unary float operation of no Vulkan form")),
            };
            w.ext(t, op, &[v])
        }
        // bit reversal, count, first bit low
        30 => {
            let v = w.val(a[0])?;
            w.emit(SpvOp::BitReverse, t, &[v])
        }
        31 => {
            let v = w.val(a[0])?;
            w.emit(SpvOp::BitCount, t, &[v])
        }
        32 => {
            let v = w.val(a[0])?;
            w.ext(t, GlslStd450Op::FindILsb, &[v])
        }
        // first bit high, unsigned or signed: counted from the top bit,
        // -1 for none
        33 | 34 => {
            let v = w.val(a[0])?;
            let msb = w.ext(
                t,
                if code == 33 {
                    GlslStd450Op::FindUMsb
                } else {
                    GlslStd450Op::FindSMsb
                },
                &[v],
            );
            let (none, top) = (w.b.uint(u32::MAX), w.b.uint(31));
            let from_top = w.emit(SpvOp::ISub, t, &[top, msb]);
            let is_none = w.emit(SpvOp::IEqual, bool_t, &[msb, none]);
            w.emit(SpvOp::Select, t, &[is_none, none, from_top])
        }
        // binary operations
        35..=40 => {
            let (x, y) = (w.val(a[0])?, w.val(a[1])?);
            let op = match code {
                35 => GlslStd450Op::NMax,
                36 => GlslStd450Op::NMin,
                37 => GlslStd450Op::SMax,
                38 => GlslStd450Op::SMin,
                39 => GlslStd450Op::UMax,
                _ => GlslStd450Op::UMin,
            };
            w.ext(t, op, &[x, y])
        }
        // fmad, fma
        46 | 47 => {
            let (x, y, z) = (w.val(a[0])?, w.val(a[1])?, w.val(a[2])?);
            w.ext(t, GlslStd450Op::Fma, &[x, y, z])
        }
        // imad, umad
        48 | 49 => {
            let (x, y, z) = (w.val(a[0])?, w.val(a[1])?, w.val(a[2])?);
            let p = w.emit(SpvOp::IMul, t, &[x, y]);
            w.emit(SpvOp::IAdd, t, &[p, z])
        }
        // cbufferLoadLegacy
        59 => {
            let row = w.val(a[1])?;
            let words = w.cbuffer_row(a[0], row)?;
            let parts: Vec<(Id, Id)> = words.iter().map(|&x| (x, u)).collect();
            construct(w, ty, t, &parts)?
        }
        60..=65 | 73 | 81 => sample(w, code, a, ty, t)?,
        // textureLoad
        66 => {
            let (image, info, _) = w.image(a[0], false)?;
            let (_, n) = coords_of(&info);
            if info.dim == spirv::Dim::DimCube || n == 0 {
                return Err(refuse("a texel load of a cube"));
            }
            if a[5..8].iter().any(|&o| !undef(w, o)) {
                return Err(refuse("a texel load at an offset"));
            }
            let mut cs = Vec::new();
            for &c in &a[2..2 + n as usize] {
                cs.push(w.val(c)?);
            }
            let coord = vector_of(w, u, &cs);
            let (s, v4) = texel_types(w, &info);
            let r = if info.sampled {
                let mip = w.val(a[1])?;
                let operand = if info.ms {
                    ImageOperands::SAMPLE
                } else {
                    ImageOperands::LOD
                };
                w.emit(SpvOp::ImageFetch, v4, &[image, coord, operand.bits(), mip])
            } else {
                w.b.capability(Capability::StorageImageReadWithoutFormat);
                if info.ms {
                    let sample = w.val(a[1])?;
                    w.emit(
                        SpvOp::ImageRead,
                        v4,
                        &[image, coord, ImageOperands::SAMPLE.bits(), sample],
                    )
                } else {
                    w.emit(SpvOp::ImageRead, v4, &[image, coord])
                }
            };
            let parts = components(w, r, s, 4);
            construct(w, ty, t, &parts)?
        }
        // textureStore
        67 => {
            let (image, info, _) = w.image(a[0], false)?;
            if info.sampled {
                return Err(refuse("a store to a texture that is no UAV"));
            }
            let (_, n) = coords_of(&info);
            let mut cs = Vec::new();
            for &c in &a[1..1 + n as usize] {
                cs.push(w.val(c)?);
            }
            let coord = vector_of(w, u, &cs);
            let texel = texel(w, &info, &a[4..8])?;
            w.b.capability(Capability::StorageImageWriteWithoutFormat);
            w.emit_void(SpvOp::ImageWrite, &[image, coord, texel]);
            return Ok(None);
        }
        // bufferLoad (typed)
        68 => {
            let (image, info, _) = w.image(a[0], false)?;
            let index = w.val(a[1])?;
            let (s, v4) = texel_types(w, &info);
            let r = if info.sampled {
                w.emit(SpvOp::ImageFetch, v4, &[image, index])
            } else {
                w.b.capability(Capability::StorageImageReadWithoutFormat);
                w.emit(SpvOp::ImageRead, v4, &[image, index])
            };
            let parts = components(w, r, s, 4);
            construct(w, ty, t, &parts)?
        }
        // bufferStore (typed)
        69 => {
            let (image, info, _) = w.image(a[0], false)?;
            if info.sampled {
                return Err(refuse("a store to a buffer that is no UAV"));
            }
            let index = w.val(a[1])?;
            let texel = texel(w, &info, &a[3..7])?;
            w.b.capability(Capability::StorageImageWriteWithoutFormat);
            w.emit_void(SpvOp::ImageWrite, &[image, index, texel]);
            return Ok(None);
        }
        72 => dimensions(w, a, ty, t)?,
        78 | 79 => atomic(w, code, a, t)?,
        // barrier
        80 => {
            let mode = imm(w, a[0])? as u32;
            let mut sem = MemorySemantics::empty();
            if mode & 4 != 0 {
                sem |= MemorySemantics::WORKGROUP_MEMORY;
            }
            if mode & (2 | 8) != 0 {
                sem |= MemorySemantics::UNIFORM_MEMORY | MemorySemantics::IMAGE_MEMORY;
            }
            if !sem.is_empty() {
                sem |= MemorySemantics::ACQUIRE_RELEASE;
            }
            let scope = if mode & 2 != 0 {
                Scope::Device
            } else {
                Scope::Workgroup
            };
            let (scope, sem) = (w.b.uint(scope as u32), w.b.uint(sem.bits()));
            if mode & 1 != 0 {
                let exec = w.b.uint(Scope::Workgroup as u32);
                w.emit_void(SpvOp::ControlBarrier, &[exec, scope, sem]);
            } else {
                w.emit_void(SpvOp::MemoryBarrier, &[scope, sem]);
            }
            return Ok(None);
        }
        // discard: the lane goes on as a helper
        82 => {
            w.b.capability(Capability::DemoteToHelperInvocation);
            match w.m.int_value(a[0]) {
                Some(0) => {}
                Some(_) => w.emit_void(SpvOp::DemoteToHelperInvocation, &[]),
                None => {
                    let c = w.val(a[0])?;
                    let (_, rest) = w.branch_if(c);
                    w.emit_void(SpvOp::DemoteToHelperInvocation, &[]);
                    w.start_block(rest);
                }
            }
            return Ok(None);
        }
        // thread ids
        93..=95 => {
            let k = w.val(a[0])?;
            let b = match code {
                93 => BuiltIn::GlobalInvocationId,
                94 => BuiltIn::WorkgroupId,
                _ => BuiltIn::LocalInvocationId,
            };
            w.builtin_component(b, 3, k)
        }
        96 => {
            let v =
                w.b.builtin(StorageClass::Input, BuiltIn::LocalInvocationIndex, u);
            w.emit(SpvOp::Load, u, &[v])
        }
        // emitStream, cutStream
        97 | 98 => {
            if imm(w, a[0])? != 0 {
                return Err(refuse("a geometry stream other than the first"));
            }
            w.b.capability(Capability::Geometry);
            w.emit_void(
                if code == 97 {
                    SpvOp::EmitVertex
                } else {
                    SpvOp::EndPrimitive
                },
                &[],
            );
            return Ok(None);
        }
        // makeDouble, splitDouble
        101 => {
            let (lo, hi) = (w.val(a[0])?, w.val(a[1])?);
            let v2 = w.b.vector(u, 2);
            let pair = w.emit(SpvOp::CompositeConstruct, v2, &[lo, hi]);
            w.emit(SpvOp::Bitcast, t, &[pair])
        }
        102 => {
            let d = w.val(a[0])?;
            let v2 = w.b.vector(u, 2);
            let pair = w.emit(SpvOp::Bitcast, v2, &[d]);
            let parts = components(w, pair, u, 2);
            construct(w, ty, t, &parts)?
        }
        // primitiveID
        108 => {
            w.b.capability(Capability::Geometry);
            let v = w.b.builtin(StorageClass::Input, BuiltIn::PrimitiveId, u);
            w.emit(SpvOp::Load, u, &[v])
        }
        110..=123 => wave(w, code, a, ty, t)?,
        // legacyF16ToF32
        131 => {
            let v = w.val(a[0])?;
            half_to_float(w, v)
        }
        139 => raw_load(w, a, ty, t)?,
        140 => {
            raw_store(w, a)?;
            return Ok(None);
        }
        // setMeshOutputCounts
        168 => {
            let (v, p) = (w.val(a[0])?, w.val(a[1])?);
            w.emit_void(SpvOp::SetMeshOutputsEXT, &[v, p]);
            return Ok(None);
        }
        // emitIndices
        169 => {
            let prim = w.val(a[0])?;
            let corners = [w.val(a[1])?, w.val(a[2])?, w.val(a[3])?];
            w.emit_indices(prim, corners)?;
            return Ok(None);
        }
        179..=215 => match ray_query(w, code, a)? {
            Some(x) => x,
            None => return Ok(None),
        },
        // isHelperLane
        221 => {
            w.b.capability(Capability::DemoteToHelperInvocation);
            w.emit(SpvOp::IsHelperInvocationEXT, bool_t, &[])
        }
        _ => return Err(refuse("an intrinsic the SPIR-V writer has no form for")),
    };
    let _ = f;
    Ok(Some(x))
}

/// Two float constants of the type of `like` (`ft`).
fn float_consts(w: &mut Writer, like: V, ft: Id, a: f64, b: f64) -> R<(Id, Id)> {
    Ok(match w.def_of(like) {
        TypeDef::Double => (
            w.b.constant_u64(ft, a.to_bits()),
            w.b.constant_u64(ft, b.to_bits()),
        ),
        _ => (
            w.b.constant_u32(ft, (a as f32).to_bits()),
            w.b.constant_u32(ft, (b as f32).to_bits()),
        ),
    })
}

/// A texel of four values for a store to `image`.
fn texel(w: &mut Writer, image: &Image, values: &[V]) -> R<Id> {
    let (s, v4) = texel_types(w, image);
    let mut parts = Vec::with_capacity(4);
    for &v in values {
        let x = w.val(v)?;
        let xt = w.ty_of(v)?;
        parts.push(if xt == s {
            x
        } else {
            w.emit(SpvOp::Bitcast, s, &[x])
        });
    }
    Ok(w.emit(SpvOp::CompositeConstruct, v4, &parts))
}

/// A half (the low 16 bits of `v`) as a float, bit for bit: denormals
/// scaled exactly, infinities and NaNs with their payloads.
fn half_to_float(w: &mut Writer, v: Id) -> Id {
    let u = w.b.u32();
    let f = w.b.f32();
    let bool_t = w.b.bool();
    let k = |w: &mut Writer, x: u32| w.b.uint(x);
    let (k16, k10, k13, k23) = (k(w, 16), k(w, 10), k(w, 13), k(w, 23));
    let low = k(w, 0xFFFF);
    let h = w.emit(SpvOp::BitwiseAnd, u, &[v, low]);
    let sign_bit = k(w, 0x8000);
    let sign = w.emit(SpvOp::BitwiseAnd, u, &[h, sign_bit]);
    let sign = w.emit(SpvOp::ShiftLeftLogical, u, &[sign, k16]);
    let e = w.emit(SpvOp::ShiftRightLogical, u, &[h, k10]);
    let k1f = k(w, 0x1F);
    let e = w.emit(SpvOp::BitwiseAnd, u, &[e, k1f]);
    let k3ff = k(w, 0x3FF);
    let mant = w.emit(SpvOp::BitwiseAnd, u, &[h, k3ff]);
    let mant13 = w.emit(SpvOp::ShiftLeftLogical, u, &[mant, k13]);
    // normal: the exponent rebased (15 to 127)
    let k112 = k(w, 112);
    let ne = w.emit(SpvOp::IAdd, u, &[e, k112]);
    let ne = w.emit(SpvOp::ShiftLeftLogical, u, &[ne, k23]);
    let normal = w.emit(SpvOp::BitwiseOr, u, &[ne, mant13]);
    // infinity or NaN
    let inf = k(w, 0x7F80_0000);
    let special = w.emit(SpvOp::BitwiseOr, u, &[inf, mant13]);
    // denormal (or zero): the mantissa times 2^-24, exact
    let m = w.emit(SpvOp::ConvertUToF, f, &[mant]);
    let scale = w.b.float_bits(2f32.powi(-24).to_bits());
    let d = w.emit(SpvOp::FMul, f, &[m, scale]);
    w.b.decorate(d, Decoration::NoContraction, &[]);
    let denormal = w.emit(SpvOp::Bitcast, u, &[d]);
    let (zero, k31) = (k(w, 0), k(w, 31));
    let is_small = w.emit(SpvOp::IEqual, bool_t, &[e, zero]);
    let is_special = w.emit(SpvOp::IEqual, bool_t, &[e, k31]);
    let bits = w.emit(SpvOp::Select, u, &[is_special, special, normal]);
    let bits = w.emit(SpvOp::Select, u, &[is_small, denormal, bits]);
    let bits = w.emit(SpvOp::BitwiseOr, u, &[bits, sign]);
    w.emit(SpvOp::Bitcast, f, &[bits])
}

/// `rawBufferLoad`: the dwords the mask names at the byte offset.
fn raw_load(w: &mut Writer, a: &[V], ty: Ty, t: Id) -> R<Id> {
    let mask = imm(w, a[3])? as u32;
    if !undef(w, a[2]) {
        return Err(refuse("a raw load at an element offset"));
    }
    let u = w.b.u32();
    let words = w.words(a[0])?;
    let off = w.val(a[1])?;
    let two = w.b.uint(2);
    let first = w.emit(SpvOp::ShiftRightLogical, u, &[off, two]);
    let mut parts = Vec::new();
    for k in 0..4 {
        if mask >> k & 1 == 0 {
            let x = w.b.undef(u);
            parts.push((x, u));
            continue;
        }
        let kk = w.b.uint(k);
        let d = w.emit(SpvOp::IAdd, u, &[first, kk]);
        let p = w.word_ptr(words, d, false);
        parts.push((w.load_word(words, p, false), u));
    }
    construct(w, ty, t, &parts)
}

/// `rawBufferStore`: the dwords the mask names at the byte offset.
fn raw_store(w: &mut Writer, a: &[V]) -> R<()> {
    let mask = imm(w, a[7])? as u32;
    if !undef(w, a[2]) {
        return Err(refuse("a raw store at an element offset"));
    }
    let u = w.b.u32();
    let words = w.words(a[0])?;
    let off = w.val(a[1])?;
    let two = w.b.uint(2);
    let first = w.emit(SpvOp::ShiftRightLogical, u, &[off, two]);
    for k in 0..4u32 {
        if mask >> k & 1 == 0 {
            continue;
        }
        let v = a[3 + k as usize];
        let x = w.val(v)?;
        let xt = w.ty_of(v)?;
        let x = if xt == u {
            x
        } else {
            w.emit(SpvOp::Bitcast, u, &[x])
        };
        let kk = w.b.uint(k);
        let d = w.emit(SpvOp::IAdd, u, &[first, kk]);
        let p = w.word_ptr(words, d, false);
        w.store_word(words, p, x);
    }
    Ok(())
}

/// The sample family, gathers and level queries.
fn sample(w: &mut Writer, code: i64, a: &[V], ty: Ty, t: Id) -> R<Id> {
    let (image, info, image_nonuniform) = w.image(a[0], false)?;
    if !info.sampled || info.ms || info.dim == spirv::Dim::DimBuffer {
        return Err(refuse("sampling an image that cannot be sampled"));
    }
    let f = w.b.f32();
    if info.sampled_type != f {
        return Err(refuse("sampling an image of integers"));
    }
    let (sampler, sampler_nonuniform) = w.sampler(a[1])?;
    let image_t = w.b.ty(Type::Image(info));
    let si_t = w.b.ty(Type::SampledImage(image_t));
    let si = w.emit(SpvOp::SampledImage, si_t, &[image, sampler]);
    if image_nonuniform || sampler_nonuniform {
        w.nonuniform(si, Capability::SampledImageArrayNonUniformIndexing);
    }
    let (spatial, n) = coords_of(&info);
    let v4 = w.b.vector(f, 4);
    if code == 81 {
        // calculateLOD: the spatial coordinates.
        w.b.capability(Capability::ImageQuery);
        let mut cs = Vec::new();
        for &c in &a[2..2 + spatial as usize] {
            cs.push(w.val(c)?);
        }
        let coord = vector_of(w, f, &cs);
        let v2 = w.b.vector(f, 2);
        let lod = w.emit(SpvOp::ImageQueryLod, v2, &[si, coord]);
        let clamped = imm(w, a[5])? != 0;
        return Ok(w.emit(SpvOp::CompositeExtract, f, &[lod, u32::from(!clamped)]));
    }
    let mut cs = Vec::new();
    for &c in &a[2..2 + n as usize] {
        cs.push(w.val(c)?);
    }
    let coord = vector_of(w, f, &cs);
    // Offsets: constant, or (gathers alone) computed.
    let offset_count = if info.dim == spirv::Dim::DimCube {
        0
    } else {
        spatial as usize
    };
    let offset_args: &[V] = if code == 73 { &a[6..8] } else { &a[6..9] };
    let given: Vec<V> = offset_args[..offset_count.min(offset_args.len())].to_vec();
    let mut operands = ImageOperands::empty();
    let mut extra: Vec<(ImageOperands, Vec<Id>)> = Vec::new();
    if given.iter().any(|&o| !undef(w, o)) {
        let i32t = w.b.i32();
        let constant: Option<Vec<u32>> = given
            .iter()
            .map(|&o| w.m.int_value(o).map(|x| x as u32))
            .collect();
        match constant {
            Some(values) => {
                let parts: Vec<Id> = values.iter().map(|&x| w.b.constant_u32(i32t, x)).collect();
                let off = if parts.len() == 1 {
                    parts[0]
                } else {
                    let vt = w.b.vector(i32t, parts.len() as u32);
                    w.b.composite(vt, parts)
                };
                extra.push((ImageOperands::CONST_OFFSET, vec![off]));
            }
            None if code == 73 => {
                w.b.capability(Capability::ImageGatherExtended);
                let mut parts = Vec::new();
                for &o in &given {
                    let x = w.val(o)?;
                    parts.push(w.emit(SpvOp::Bitcast, i32t, &[x]));
                }
                let off = vector_of(w, i32t, &parts);
                extra.push((ImageOperands::OFFSET, vec![off]));
            }
            None => return Err(refuse("a sample at an offset the code computes")),
        }
    }
    let at = if code == 73 { 8 } else { 9 };
    let clamp = |w: &mut Writer, v: V, extra: &mut Vec<(ImageOperands, Vec<Id>)>| -> R<()> {
        if !undef(w, v) {
            w.b.capability(Capability::MinLod);
            let x = w.val(v)?;
            extra.push((ImageOperands::MIN_LOD, vec![x]));
        }
        Ok(())
    };
    let (op, dref) = match code {
        60 => {
            clamp(w, a[at], &mut extra)?;
            (SpvOp::ImageSampleImplicitLod, None)
        }
        61 => {
            let bias = w.val(a[at])?;
            extra.push((ImageOperands::BIAS, vec![bias]));
            clamp(w, a[at + 1], &mut extra)?;
            (SpvOp::ImageSampleImplicitLod, None)
        }
        62 => {
            let lod = w.val(a[at])?;
            extra.push((ImageOperands::LOD, vec![lod]));
            (SpvOp::ImageSampleExplicitLod, None)
        }
        63 => {
            let g = spatial as usize;
            let mut dx = Vec::new();
            let mut dy = Vec::new();
            for k in 0..g {
                dx.push(w.val(a[at + k])?);
                dy.push(w.val(a[at + 3 + k])?);
            }
            let (dx, dy) = (vector_of(w, f, &dx), vector_of(w, f, &dy));
            extra.push((ImageOperands::GRAD, vec![dx, dy]));
            clamp(w, a[at + 6], &mut extra)?;
            (SpvOp::ImageSampleExplicitLod, None)
        }
        64 => {
            let d = w.val(a[at])?;
            clamp(w, a[at + 1], &mut extra)?;
            (SpvOp::ImageSampleDrefImplicitLod, Some(d))
        }
        65 => {
            let d = w.val(a[at])?;
            let zero = w.b.float_bits(0);
            extra.push((ImageOperands::LOD, vec![zero]));
            (SpvOp::ImageSampleDrefExplicitLod, Some(d))
        }
        _ => {
            // gather
            let ch = imm(w, a[8])? as u32;
            let ch = w.b.uint(ch);
            (SpvOp::ImageGather, Some(ch))
        }
    };
    extra.sort_by_key(|e| e.0.bits());
    for e in &extra {
        operands |= e.0;
    }
    let mut ops = vec![si, coord];
    ops.extend(dref);
    if !operands.is_empty() {
        ops.push(operands.bits());
        for e in extra {
            ops.extend(e.1);
        }
    }
    let r = if matches!(
        op,
        SpvOp::ImageSampleDrefImplicitLod | SpvOp::ImageSampleDrefExplicitLod
    ) {
        let r = w.emit(op, f, &ops);
        let parts = vec![(r, f); 4];
        return construct(w, ty, t, &parts);
    } else {
        w.emit(op, v4, &ops)
    };
    let parts = components(w, r, f, 4);
    construct(w, ty, t, &parts)
}

/// `getDimensions`: width, height, depth or layers, levels (or samples).
fn dimensions(w: &mut Writer, a: &[V], ty: Ty, t: Id) -> R<Id> {
    let h = w.handle(a[0])?;
    let u = w.b.u32();
    let bool_t = w.b.bool();
    w.b.capability(Capability::ImageQuery);
    if matches!(h.shape(), 11 | 12) {
        // A raw buffer's bytes.
        let words = w.words(a[0])?;
        let super::resources::Words::Heap { index, nonuniform } = words else {
            return Err(refuse("the size of a root view"));
        };
        let st = w.words_struct();
        let var = w.heap_words_var(st);
        let pt = w.b.pointer(StorageClass::StorageBuffer, st);
        let p = w.emit(SpvOp::AccessChain, pt, &[var, index]);
        if nonuniform {
            w.nonuniform(p, Capability::StorageBufferArrayNonUniformIndexing);
        }
        let n = w.emit(SpvOp::ArrayLength, u, &[p, 0]);
        let four = w.b.uint(4);
        let bytes = w.emit(SpvOp::IMul, u, &[n, four]);
        return construct(w, ty, t, &[(bytes, u)]);
    }
    let (image, info, _) = w.image(a[0], false)?;
    let (_, n) = coords_of(&info);
    let n = if info.dim == spirv::Dim::DimCube {
        2 + u32::from(info.arrayed)
    } else {
        n
    };
    let size_t = if n == 1 { u } else { w.b.vector(u, n) };
    if info.dim == spirv::Dim::DimBuffer {
        let size = w.emit(SpvOp::ImageQuerySize, u, &[image]);
        return construct(w, ty, t, &[(size, u)]);
    }
    let mut parts: Vec<(Id, Id)>;
    if !info.sampled || info.ms {
        let size = w.emit(SpvOp::ImageQuerySize, size_t, &[image]);
        parts = if n == 1 {
            vec![(size, u)]
        } else {
            components(w, size, u, n)
        };
        while parts.len() < 3 {
            let x = w.b.undef(u);
            parts.push((x, u));
        }
        if info.ms {
            let samples = w.emit(SpvOp::ImageQuerySamples, u, &[image]);
            parts.push((samples, u));
        }
    } else {
        // A level past the last reads zeros, as D3D's does.
        let mip = w.val(a[1])?;
        let levels = w.emit(SpvOp::ImageQueryLevels, u, &[image]);
        let inside = w.emit(SpvOp::ULessThan, bool_t, &[mip, levels]);
        let zero = w.b.uint(0);
        let lod = w.emit(SpvOp::Select, u, &[inside, mip, zero]);
        let size = w.emit(SpvOp::ImageQuerySizeLod, size_t, &[image, lod]);
        let comps = if n == 1 {
            vec![(size, u)]
        } else {
            components(w, size, u, n)
        };
        parts = comps
            .into_iter()
            .map(|(x, xt)| (w.emit(SpvOp::Select, u, &[inside, x, zero]), xt))
            .collect();
        while parts.len() < 3 {
            let x = w.b.undef(u);
            parts.push((x, u));
        }
        parts.push((levels, u));
    }
    construct(w, ty, t, &parts)
}

/// `atomicBinOp` and `atomicCompareExchange`.
fn atomic(w: &mut Writer, code: i64, a: &[V], t: Id) -> R<Id> {
    let h = w.handle(a[0])?;
    let wide = matches!(w.b.declared(t), Some(Type::Int(64, _)));
    if wide {
        w.b.capability(Capability::Int64Atomics);
    }
    let (coords, values) = if code == 78 {
        (&a[2..5], &a[5..6])
    } else {
        (&a[1..4], &a[4..6])
    };
    let device = w.b.uint(Scope::Device as u32);
    let relaxed = w.b.uint(0);
    let u = w.b.u32();
    let (p, vt) = if matches!(h.shape(), 11 | 12) {
        let words = w.words(a[0])?;
        let off = w.val(coords[0])?;
        let shift = w.b.uint(if wide { 3 } else { 2 });
        let d = w.emit(SpvOp::ShiftRightLogical, u, &[off, shift]);
        (w.word_ptr(words, d, wide), t)
    } else {
        let (var_p, info, nonuniform) = w.image(a[0], true)?;
        if info.sampled {
            return Err(refuse("an atomic on a view that is no UAV"));
        }
        let (_, n) = coords_of(&info);
        let mut cs = Vec::new();
        for &c in &coords[..n as usize] {
            cs.push(w.val(c)?);
        }
        let coord = vector_of(w, u, &cs);
        let pt = w.b.pointer(StorageClass::Image, info.sampled_type);
        let zero = w.b.uint(0);
        let p = w.emit(SpvOp::ImageTexelPointer, pt, &[var_p, coord, zero]);
        if nonuniform {
            let cap = if info.dim == spirv::Dim::DimBuffer {
                Capability::StorageTexelBufferArrayNonUniformIndexing
            } else {
                Capability::StorageImageArrayNonUniformIndexing
            };
            w.nonuniform(p, cap);
        }
        (p, info.sampled_type)
    };
    let mut vs = Vec::new();
    for &v in values {
        let x = w.val(v)?;
        vs.push(if vt == t {
            x
        } else {
            w.emit(SpvOp::Bitcast, vt, &[x])
        });
    }
    let r = if code == 78 {
        let op = match imm(w, a[1])? {
            0 => SpvOp::AtomicIAdd,
            1 => SpvOp::AtomicAnd,
            2 => SpvOp::AtomicOr,
            3 => SpvOp::AtomicXor,
            4 => SpvOp::AtomicSMin,
            5 => SpvOp::AtomicSMax,
            6 => SpvOp::AtomicUMin,
            7 => SpvOp::AtomicUMax,
            8 => SpvOp::AtomicExchange,
            _ => return Err(refuse("an atomic operation of no Vulkan form")),
        };
        w.emit(op, vt, &[p, device, relaxed, vs[0]])
    } else {
        w.emit(
            SpvOp::AtomicCompareExchange,
            vt,
            &[p, device, relaxed, relaxed, vs[1], vs[0]],
        )
    };
    Ok(if vt == t {
        r
    } else {
        w.emit(SpvOp::Bitcast, t, &[r])
    })
}

/// The wave and quad operations.
fn wave(w: &mut Writer, code: i64, a: &[V], ty: Ty, t: Id) -> R<Id> {
    let u = w.b.u32();
    let bool_t = w.b.bool();
    Ok(match code {
        110 => {
            let s = subgroup(w, Capability::GroupNonUniform);
            w.emit(SpvOp::GroupNonUniformElect, bool_t, &[s])
        }
        111 | 112 => {
            w.b.capability(Capability::GroupNonUniform);
            let b = if code == 111 {
                BuiltIn::SubgroupLocalInvocationId
            } else {
                BuiltIn::SubgroupSize
            };
            let v = w.b.builtin(StorageClass::Input, b, u);
            if w.io.model == spirv::ExecutionModel::Fragment {
                w.b.decorate(v, Decoration::Flat, &[]);
            }
            w.emit(SpvOp::Load, u, &[v])
        }
        113..=115 => {
            let s = subgroup(w, Capability::GroupNonUniformVote);
            let v = w.val(a[0])?;
            let op = match code {
                113 => SpvOp::GroupNonUniformAny,
                114 => SpvOp::GroupNonUniformAll,
                _ => SpvOp::GroupNonUniformAllEqual,
            };
            w.emit(op, bool_t, &[s, v])
        }
        116 => {
            let s = subgroup(w, Capability::GroupNonUniformBallot);
            let v = w.val(a[0])?;
            let v4 = w.b.vector(u, 4);
            let r = w.emit(SpvOp::GroupNonUniformBallot, v4, &[s, v]);
            let parts = components(w, r, u, 4);
            construct(w, ty, t, &parts)?
        }
        117 => {
            let s = subgroup(w, Capability::GroupNonUniformShuffle);
            let (v, lane) = (w.val(a[0])?, w.val(a[1])?);
            w.emit(SpvOp::GroupNonUniformShuffle, t, &[s, v, lane])
        }
        118 => {
            let s = subgroup(w, Capability::GroupNonUniformBallot);
            let v = w.val(a[0])?;
            w.emit(SpvOp::GroupNonUniformBroadcastFirst, t, &[s, v])
        }
        119..=121 => {
            let s = subgroup(w, Capability::GroupNonUniformArithmetic);
            let v = w.val(a[0])?;
            let float = matches!(w.def_of(a[0]), TypeDef::Float | TypeDef::Double);
            let k = imm(w, a[1])?;
            let unsigned = code != 120 && imm(w, a[2])? != 0;
            let op = match (code, k) {
                (120, 0) => SpvOp::GroupNonUniformBitwiseAnd,
                (120, 1) => SpvOp::GroupNonUniformBitwiseOr,
                (120, 2) => SpvOp::GroupNonUniformBitwiseXor,
                (_, 0) if float => SpvOp::GroupNonUniformFAdd,
                (_, 0) => SpvOp::GroupNonUniformIAdd,
                (_, 1) if float => SpvOp::GroupNonUniformFMul,
                (_, 1) => SpvOp::GroupNonUniformIMul,
                (119, 2) if float => SpvOp::GroupNonUniformFMin,
                (119, 2) if unsigned => SpvOp::GroupNonUniformUMin,
                (119, 2) => SpvOp::GroupNonUniformSMin,
                (119, 3) if float => SpvOp::GroupNonUniformFMax,
                (119, 3) if unsigned => SpvOp::GroupNonUniformUMax,
                (119, 3) => SpvOp::GroupNonUniformSMax,
                _ => return Err(refuse("a wave operation of no Vulkan form")),
            };
            let group = if code == 121 {
                GroupOperation::ExclusiveScan
            } else {
                GroupOperation::Reduce
            };
            w.emit(op, t, &[s, group as u32, v])
        }
        122 => {
            let v = w.val(a[0])?;
            match w.m.int_value(a[1]) {
                Some(lane) => {
                    let s = subgroup(w, Capability::GroupNonUniformQuad);
                    let lane = w.b.uint(lane as u32);
                    w.emit(SpvOp::GroupNonUniformQuadBroadcast, t, &[s, v, lane])
                }
                None => {
                    // (a lane the code computes: the quad's lane by a shuffle)
                    let s = subgroup(w, Capability::GroupNonUniformShuffle);
                    w.b.capability(Capability::GroupNonUniform);
                    let lane = w.val(a[1])?;
                    let me =
                        w.b.builtin(StorageClass::Input, BuiltIn::SubgroupLocalInvocationId, u);
                    if w.io.model == spirv::ExecutionModel::Fragment {
                        w.b.decorate(me, Decoration::Flat, &[]);
                    }
                    let me = w.emit(SpvOp::Load, u, &[me]);
                    let (not3, three) = (w.b.uint(!3), w.b.uint(3));
                    let base = w.emit(SpvOp::BitwiseAnd, u, &[me, not3]);
                    let lane = w.emit(SpvOp::BitwiseAnd, u, &[lane, three]);
                    let src = w.emit(SpvOp::BitwiseOr, u, &[base, lane]);
                    w.emit(SpvOp::GroupNonUniformShuffle, t, &[s, v, src])
                }
            }
        }
        123 => {
            let s = subgroup(w, Capability::GroupNonUniformQuad);
            let v = w.val(a[0])?;
            let dir = imm(w, a[1])? as u32;
            if dir > 2 {
                return Err(refuse("a quad operation of no Vulkan form"));
            }
            let dir = w.b.uint(dir);
            w.emit(SpvOp::GroupNonUniformQuadSwap, t, &[s, v, dir])
        }
        _ => return Err(refuse("a wave operation of no Vulkan form")),
    })
}

/// The ray query of `v` (an `allocateRayQuery` result): a function
/// variable of its own.
fn query(w: &mut Writer, v: V) -> R<Id> {
    let V::Inst(i) = v else {
        return Err(refuse("a ray query that is no allocation"));
    };
    if w.opcode(i) != Some(ALLOCATE_RAY_QUERY) {
        return Err(refuse("a ray query that is no allocation"));
    }
    let key = (usize::MAX, v, 7);
    if let Some(&q) = w.memo.get(&key) {
        return Ok(q);
    }
    w.b.capability(Capability::RayQueryKHR);
    w.b.extension("SPV_KHR_ray_query");
    let rq = w.b.ty(Type::RayQuery);
    let q = w.local(rq);
    w.memo.insert(key, q);
    Ok(q)
}

/// The ray query operations.
fn ray_query(w: &mut Writer, code: i64, a: &[V]) -> R<Option<Id>> {
    let q = query(w, a[0])?;
    let u = w.b.u32();
    let f = w.b.f32();
    let bool_t = w.b.bool();
    let committed = |w: &mut Writer, yes: bool| w.b.uint(u32::from(yes));
    Ok(Some(match code {
        179 => {
            let s = w.structure(a[1])?;
            // (the host's structures hold triangles alone: skipping
            // procedural primitives or triangles is no part of the query)
            let flags = w.val(a[2])?;
            let keep = w.b.uint(!0x300);
            let flags = w.emit(SpvOp::BitwiseAnd, u, &[flags, keep]);
            let mask = w.val(a[3])?;
            let k = w.b.uint(0xFF);
            let mask = w.emit(SpvOp::BitwiseAnd, u, &[mask, k]);
            let mut o = Vec::new();
            for &c in &a[4..7] {
                o.push(w.val(c)?);
            }
            let tmin = w.val(a[7])?;
            let mut d = Vec::new();
            for &c in &a[8..11] {
                d.push(w.val(c)?);
            }
            let tmax = w.val(a[11])?;
            let v3 = w.b.vector(f, 3);
            let origin = w.emit(SpvOp::CompositeConstruct, v3, &o);
            let dir = w.emit(SpvOp::CompositeConstruct, v3, &d);
            w.emit_void(
                SpvOp::RayQueryInitializeKHR,
                &[q, s, flags, mask, origin, tmin, dir, tmax],
            );
            return Ok(None);
        }
        180 => w.emit(SpvOp::RayQueryProceedKHR, bool_t, &[q]),
        181 => {
            w.emit_void(SpvOp::RayQueryTerminateKHR, &[q]);
            return Ok(None);
        }
        182 => {
            w.emit_void(SpvOp::RayQueryConfirmIntersectionKHR, &[q]);
            return Ok(None);
        }
        183 => {
            let hit = w.val(a[1])?;
            w.emit_void(SpvOp::RayQueryGenerateIntersectionKHR, &[q, hit]);
            return Ok(None);
        }
        184 | 185 => {
            let c = committed(w, code == 184);
            w.emit(SpvOp::RayQueryGetIntersectionTypeKHR, u, &[q, c])
        }
        191 | 192 => {
            let c = committed(w, code == 192);
            w.emit(SpvOp::RayQueryGetIntersectionFrontFaceKHR, bool_t, &[q, c])
        }
        193 | 194 => {
            let c = committed(w, code == 194);
            let v2 = w.b.vector(f, 2);
            let b = w.emit(SpvOp::RayQueryGetIntersectionBarycentricsKHR, v2, &[q, c]);
            let k = imm(w, a[1])? as u32;
            w.emit(SpvOp::CompositeExtract, f, &[b, k])
        }
        195 => w.emit(SpvOp::RayQueryGetRayFlagsKHR, u, &[q]),
        196 | 197 => {
            let v3 = w.b.vector(f, 3);
            let op = if code == 196 {
                SpvOp::RayQueryGetWorldRayOriginKHR
            } else {
                SpvOp::RayQueryGetWorldRayDirectionKHR
            };
            let v = w.emit(op, v3, &[q]);
            let k = imm(w, a[1])? as u32;
            w.emit(SpvOp::CompositeExtract, f, &[v, k])
        }
        198 => w.emit(SpvOp::RayQueryGetRayTMinKHR, f, &[q]),
        199 | 200 => {
            let c = committed(w, code == 200);
            w.emit(SpvOp::RayQueryGetIntersectionTKHR, f, &[q, c])
        }
        201..=204 | 207..=210 | 214 | 215 => {
            let c = committed(w, matches!(code, 207..=210 | 215));
            let op = match code {
                201 | 207 => SpvOp::RayQueryGetIntersectionInstanceIdKHR,
                202 | 208 => SpvOp::RayQueryGetIntersectionInstanceCustomIndexKHR,
                203 | 209 => SpvOp::RayQueryGetIntersectionGeometryIndexKHR,
                204 | 210 => SpvOp::RayQueryGetIntersectionPrimitiveIndexKHR,
                _ => SpvOp::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
            };
            w.emit(op, u, &[q, c])
        }
        205 | 206 | 211 | 212 => {
            let c = committed(w, code >= 211);
            let v3 = w.b.vector(f, 3);
            let op = if matches!(code, 205 | 211) {
                SpvOp::RayQueryGetIntersectionObjectRayOriginKHR
            } else {
                SpvOp::RayQueryGetIntersectionObjectRayDirectionKHR
            };
            let v = w.emit(op, v3, &[q, c]);
            let k = imm(w, a[1])? as u32;
            w.emit(SpvOp::CompositeExtract, f, &[v, k])
        }
        _ => return Err(refuse("a ray query operation of no Vulkan form")),
    }))
}

impl Writer<'_> {
    /// The variable of the heap's storage buffers of words.
    pub(super) fn heap_words_var(&mut self, st: Id) -> Id {
        self.heap_var(
            larp_bind::HeapKind::StorageBuffer.set(),
            st,
            StorageClass::StorageBuffer,
        )
    }

    /// `attributeAtVertex`: column `col` of input `id` at vertex `vertex`.
    pub(super) fn load_at_vertex(&mut self, id: usize, col: u32, vertex: V, ty: Id) -> R<Id> {
        let e = self
            .s
            .inputs
            .get(id)
            .cloned()
            .ok_or(refuse("an input the signature lacks"))?;
        if e.kind != 0 || e.row.is_none() {
            return Err(refuse("a system value read at a vertex"));
        }
        // (the element is declared at its three vertices)
        self.load_input(id, col, Some(vertex), ty)
    }
}
