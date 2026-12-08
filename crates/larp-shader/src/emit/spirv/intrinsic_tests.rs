//! Tests of the intrinsics and the stage interface: each family written
//! and validated, the ones whose corner cases D3D defines run on the GPU
//! against what D3D gives.

use super::super::{Attr, Bin, Cast, Term, Ty, V, pred};
use super::SpirvOptions;
use super::tests::{compute, load, spirv, store, thread, validate, words_of};
use crate::emit::container::SigElement;
use crate::emit::shader::{Mesh, Shader};

/// A signature element.
fn element(
    name: &str,
    kind: u8,
    comp: u8,
    row: Option<u32>,
    col: u8,
    cols: u8,
    interp: u8,
) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp,
        row,
        col,
        cols,
        usage: 0,
        half: false,
    }
}

/// `dx.op.<name>` returning `ret`.
fn op(s: &mut Shader, b: usize, name: &str, ret: Ty, code: u32, args: &[V]) -> V {
    s.op(b, name, Attr::ReadNone, ret, code, args)
}

fn as_f32(s: &mut Shader, b: usize, x: V) -> V {
    s.m.cast(b, Cast::Bitcast, x, s.t.f32)
}

fn as_i32(s: &mut Shader, b: usize, x: V) -> V {
    s.m.cast(b, Cast::Bitcast, x, s.t.i32)
}

#[test]
fn float_and_bit_operations_are_valid() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    let f = as_f32(&mut s, b, x);
    let (f32t, i32t) = (s.t.f32, s.t.i32);
    let mut acc = x;
    for code in [
        6, 7, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    ] {
        let r = op(&mut s, b, "unary.f32", f32t, code, &[f]);
        let r = as_i32(&mut s, b, r);
        acc = s.m.bin(b, Bin::Xor, acc, r);
    }
    for code in [8, 9] {
        let i1 = s.t.i1;
        let r = op(&mut s, b, "isSpecialFloat.f32", i1, code, &[f]);
        let r = s.m.cast(b, Cast::ZExt, r, i32t);
        acc = s.m.bin(b, Bin::Xor, acc, r);
    }
    for code in [30, 31, 32, 33, 34] {
        let r = op(&mut s, b, "unaryBits.i32", i32t, code, &[x]);
        acc = s.m.bin(b, Bin::Xor, acc, r);
    }
    for code in [35, 36] {
        let r = op(&mut s, b, "binary.f32", f32t, code, &[f, f]);
        let r = as_i32(&mut s, b, r);
        acc = s.m.bin(b, Bin::Xor, acc, r);
    }
    for code in [37, 38, 39, 40] {
        let r = op(&mut s, b, "binary.i32", i32t, code, &[x, t]);
        acc = s.m.bin(b, Bin::Xor, acc, r);
    }
    let r = op(&mut s, b, "tertiary.f32", f32t, 46, &[f, f, f]);
    let r = as_i32(&mut s, b, r);
    acc = s.m.bin(b, Bin::Xor, acc, r);
    let r = op(&mut s, b, "legacyF16ToF32", f32t, 131, &[x]);
    let r = as_i32(&mut s, b, r);
    acc = s.m.bin(b, Bin::Xor, acc, r);
    let f64t = s.m.double();
    let d = op(&mut s, b, "makeDouble.f64", f64t, 101, &[x, t]);
    let split = s.m.named_struct("dx.types.splitdouble", vec![i32t, i32t]);
    let parts = op(&mut s, b, "splitDouble.f64", split, 102, &[d]);
    let hi = s.m.extract(b, parts, 1);
    acc = s.m.bin(b, Bin::Xor, acc, hi);
    store(&mut s, b, t, acc);
    s.m.terminate(b, Term::Ret);
    spirv(s);
}

#[test]
fn wave_and_quad_operations_are_valid() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    let f = as_f32(&mut s, b, x);
    let (i1, i32t, f32t) = (s.t.i1, s.t.i32, s.t.f32);
    let zero = s.m.i32(0);
    let c = s.m.cmp(b, pred::NE, x, zero);
    let mut acc = op(&mut s, b, "waveGetLaneIndex", i32t, 111, &[]);
    let any = op(&mut s, b, "waveAnyTrue", i1, 113, &[c]);
    let all = op(&mut s, b, "waveAllTrue", i1, 114, &[c]);
    for v in [any, all] {
        let w = s.m.cast(b, Cast::ZExt, v, i32t);
        acc = s.m.bin(b, Bin::Add, acc, w);
    }
    let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
    let ballot = op(&mut s, b, "waveActiveBallot", four, 116, &[c]);
    let lo = s.m.extract(b, ballot, 0);
    acc = s.m.bin(b, Bin::Add, acc, lo);
    let at = op(&mut s, b, "waveReadLaneAt.i32", i32t, 117, &[x, t]);
    let first = op(&mut s, b, "waveReadLaneFirst.i32", i32t, 118, &[x]);
    acc = s.m.bin(b, Bin::Add, acc, at);
    acc = s.m.bin(b, Bin::Add, acc, first);
    for (code, k) in [(0u8, 1u8), (2, 1), (2, 0), (3, 1), (3, 0)] {
        let (k0, k1) = (s.m.i8(code), s.m.i8(k));
        let r = op(&mut s, b, "waveActiveOp.i32", i32t, 119, &[x, k0, k1]);
        acc = s.m.bin(b, Bin::Add, acc, r);
    }
    for code in [0u8, 2, 3] {
        let (k0, k1) = (s.m.i8(code), s.m.i8(0));
        let r = op(&mut s, b, "waveActiveOp.f32", f32t, 119, &[f, k0, k1]);
        let r = as_i32(&mut s, b, r);
        acc = s.m.bin(b, Bin::Add, acc, r);
    }
    for code in [0u8, 1, 2] {
        let k = s.m.i8(code);
        let r = op(&mut s, b, "waveActiveBit.i32", i32t, 120, &[x, k]);
        acc = s.m.bin(b, Bin::Add, acc, r);
    }
    let (k0, k1) = (s.m.i8(0), s.m.i8(1));
    let r = op(&mut s, b, "wavePrefixOp.i32", i32t, 121, &[x, k0, k1]);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let lane = s.m.i32(2);
    let r = op(&mut s, b, "quadReadLaneAt.i32", i32t, 122, &[x, lane]);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let r = op(&mut s, b, "quadReadLaneAt.i32", i32t, 122, &[x, t]);
    acc = s.m.bin(b, Bin::Add, acc, r);
    for code in [0u8, 1, 2] {
        let k = s.m.i8(code);
        let r = op(&mut s, b, "quadOp.i32", i32t, 123, &[x, k]);
        acc = s.m.bin(b, Bin::Add, acc, r);
    }
    store(&mut s, b, t, acc);
    s.m.terminate(b, Term::Ret);
    spirv(s);
}

#[test]
fn views_of_every_kind_from_the_heap_and_group_memory_are_valid() {
    let mut s = compute();
    s.lds_dwords = 64;
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let iu = s.m.undef(i32t);
    let four = s.m.i32(4);
    let mask1 = s.m.i8(1);
    let mut acc = x;
    // A raw view, picked per lane.
    let raw = s.heap_handle(b, x, false, true, (11 | 0x1000, 0));
    let byte = s.m.bin(b, Bin::Mul, t, four);
    let r = s.op(
        b,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[raw, byte, iu, mask1, four],
    );
    let r = s.m.extract(b, r, 0);
    let r = as_i32(&mut s, b, r);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let add = s.m.i32(0);
    let old = s.op(
        b,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[raw, add, byte, iu, iu, x],
    );
    acc = s.m.bin(b, Bin::Add, acc, old);
    let old = s.op(
        b,
        "atomicCompareExchange.i32",
        Attr::NoUnwind,
        i32t,
        79,
        &[raw, byte, iu, iu, x, acc],
    );
    acc = s.m.bin(b, Bin::Add, acc, old);
    // Typed buffers.
    let zero = s.m.i32(0);
    let typed = s.heap_handle(b, zero, false, false, (10, 0x409));
    let r = s.op(
        b,
        "bufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        68,
        &[typed, t, iu],
    );
    let r = s.m.extract(b, r, 1);
    let r = as_i32(&mut s, b, r);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let one = s.m.i32(1);
    let typed_uav = s.heap_handle(b, one, false, false, (10 | 0x1000, 0x105));
    let ret_i = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let r = s.op(
        b,
        "bufferLoad.i32",
        Attr::ReadOnly,
        ret_i,
        68,
        &[typed_uav, t, iu],
    );
    let r = s.m.extract(b, r, 0);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let mask4 = s.m.i8(15);
    s.op(
        b,
        "bufferStore.i32",
        Attr::NoUnwind,
        void,
        69,
        &[typed_uav, t, iu, acc, acc, acc, acc, mask4],
    );
    let old = s.op(
        b,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[typed_uav, add, t, iu, iu, x],
    );
    acc = s.m.bin(b, Bin::Add, acc, old);
    // Textures: a 2D texture read, a 2D array written.
    let two = s.m.i32(2);
    let tex = s.heap_handle(b, two, false, false, (2, 0x409));
    let r = s.op(
        b,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[tex, zero, t, t, iu, iu, iu, iu],
    );
    let r = s.m.extract(b, r, 2);
    let r = as_i32(&mut s, b, r);
    acc = s.m.bin(b, Bin::Add, acc, r);
    let dims = s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
    let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[tex, x]);
    let w = s.m.extract(b, d, 3);
    acc = s.m.bin(b, Bin::Add, acc, w);
    let three = s.m.i32(3);
    let rw = s.heap_handle(b, three, false, false, (7 | 0x1000, 0x409));
    let fa = as_f32(&mut s, b, acc);
    s.op(
        b,
        "textureStore.f32",
        Attr::NoUnwind,
        void,
        67,
        &[rw, t, t, zero, fa, fa, fa, fa, mask4],
    );
    let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[rw, iu]);
    let w = s.m.extract(b, d, 2);
    acc = s.m.bin(b, Bin::Add, acc, w);
    let atom = s.heap_handle(b, four, false, false, (2 | 0x1000, 0x105));
    let old = s.op(
        b,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[atom, add, t, t, iu, x],
    );
    acc = s.m.bin(b, Bin::Add, acc, old);
    let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[typed, iu]);
    let w = s.m.extract(b, d, 0);
    acc = s.m.bin(b, Bin::Add, acc, w);
    let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[raw, iu]);
    let w = s.m.extract(b, d, 0);
    acc = s.m.bin(b, Bin::Add, acc, w);
    // A constant buffer from the heap.
    let five = s.m.i32(5);
    let cb = s.heap_handle(b, five, false, false, (13, 0x1_0000));
    let row = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[cb, t],
    );
    let r = s.m.extract(b, row, 3);
    acc = s.m.bin(b, Bin::Add, acc, r);
    // Group memory and a group barrier.
    let lds = s.lds();
    let ptr = s.m.element(b, lds, t);
    s.m.store(b, ptr, acc);
    let mode = s.m.i32(1 | 4);
    s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    let k = s.m.i32(63);
    let other = s.m.bin(b, Bin::Xor, t, k);
    let ptr = s.m.element(b, lds, other);
    let r = s.m.load(b, ptr);
    let old = s.m.atomic(b, super::super::Rmw::Add, ptr, r);
    let old = s.m.cmpxchg(b, ptr, old, r);
    acc = s.m.bin(b, Bin::Add, acc, old);
    let mode = s.m.i32(2 | 8);
    s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    let _ = f32t;
    store(&mut s, b, t, acc);
    s.m.terminate(b, Term::Ret);
    spirv(s);
}

/// A pixel shader reading `TEXCOORD` (two floats, register 0) and its
/// position, writing a color to target 0.
fn pixel() -> Shader {
    let mut s = Shader::new(true);
    s.inputs = vec![
        element("SV_Position", 3, 9, Some(0), 0, 4, 4),
        element("TEXCOORD", 0, 9, Some(1), 0, 2, 2),
        element("SV_IsFrontFace", 13, 1, None, 0, 1, 1),
    ];
    s.outputs = vec![element("SV_Target", 16, 9, Some(0), 0, 4, 0)];
    s
}

fn input(s: &mut Shader, b: usize, id: u32, col: u8) -> V {
    let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
    let ty = if s.inputs[id as usize].comp == 1 {
        s.t.i1
    } else {
        s.t.f32
    };
    s.op(b, "loadInput.f32", Attr::ReadNone, ty, 4, &args)
}

fn output(s: &mut Shader, b: usize, id: u32, col: u8, v: V) {
    let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), v];
    let void = s.t.void;
    s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
}

#[test]
fn sampling_and_discards_in_a_pixel_shader_are_valid() {
    let mut s = pixel();
    s.samplers = 1;
    let b = s.entry;
    let (u, v) = (input(&mut s, b, 1, 0), input(&mut s, b, 1, 1));
    let w = input(&mut s, b, 0, 3);
    let _front = input(&mut s, b, 2, 0);
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let fu = s.m.undef(f32t);
    let iu = s.m.undef(i32t);
    let zero = s.m.i32(0);
    let tex = s.heap_handle(b, zero, false, false, (2, 0x409));
    let one = s.m.i32(1);
    let heap_sampler = s.heap_handle(b, one, true, false, (14, 0));
    let static_sampler = s.sampler_handle(b, 0);
    let cmp_sampler = s.heap_handle(b, one, true, false, (14 | 0x8000, 0));
    let (o0, o1) = (s.m.i32(1), s.m.i32(0xFFFF_FFFF));
    let lod = s.m.f32(1.5f32.to_bits());
    let mut acc = s.m.f32(0);
    let calls: Vec<(&str, u32, V, Vec<V>)> = vec![
        (
            "sample.f32",
            60,
            heap_sampler,
            vec![u, v, fu, fu, o0, o1, iu, fu],
        ),
        (
            "sampleBias.f32",
            61,
            static_sampler,
            vec![u, v, fu, fu, iu, iu, iu, lod, lod],
        ),
        (
            "sampleLevel.f32",
            62,
            heap_sampler,
            vec![u, v, fu, fu, iu, iu, iu, lod],
        ),
        (
            "sampleGrad.f32",
            63,
            heap_sampler,
            vec![u, v, fu, fu, iu, iu, iu, u, v, fu, v, u, fu, fu],
        ),
        (
            "sampleCmp.f32",
            64,
            cmp_sampler,
            vec![u, v, fu, fu, iu, iu, iu, w, fu],
        ),
        (
            "sampleCmpLevelZero.f32",
            65,
            cmp_sampler,
            vec![u, v, fu, fu, iu, iu, iu, w],
        ),
    ];
    for (name, code, sampler, rest) in calls {
        let mut args = vec![tex, sampler];
        args.extend(rest);
        let r = s.op(b, name, Attr::ReadOnly, s.t.res_ret, code, &args);
        let x = s.m.extract(b, r, 0);
        acc = s.m.bin(b, Bin::Add, acc, x);
    }
    let ch = s.m.i32(1);
    let r = s.op(
        b,
        "textureGather.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        73,
        &[tex, heap_sampler, u, v, fu, fu, o0, zero, ch],
    );
    let x = s.m.extract(b, r, 3);
    acc = s.m.bin(b, Bin::Add, acc, x);
    let clamped = s.m.bool(true);
    let l = s.op(
        b,
        "calculateLOD.f32",
        Attr::ReadOnly,
        f32t,
        81,
        &[tex, heap_sampler, u, v, fu, clamped],
    );
    acc = s.m.bin(b, Bin::Add, acc, l);
    // A discard on a value, in a block of its own after a branch.
    let (then, join) = (s.m.new_block(), s.m.new_block());
    let half = s.m.f32(0.5f32.to_bits());
    let c = s.m.cmp(b, pred::OLT, u, half);
    s.m.terminate(b, Term::CondBr(c, then, join));
    let d = s.m.cmp(then, pred::OGT, v, half);
    let void = s.t.void;
    s.op(then, "discard", Attr::NoUnwind, void, 82, &[d]);
    let e = s.m.cmp(then, pred::OGT, u, v);
    s.op(then, "discard", Attr::NoUnwind, void, 82, &[e]);
    s.m.terminate(then, Term::Br(join));
    let helper = s.op(join, "isHelperLane.i1", Attr::ReadOnly, s.t.i1, 221, &[]);
    let h = s.m.cast(join, Cast::UiToFp, helper, f32t);
    let acc2 = s.m.bin(join, Bin::Add, acc, h);
    for col in 0..4 {
        output(&mut s, join, 0, col, acc2);
    }
    s.m.terminate(join, Term::Ret);
    let words = spirv(s);
    assert_eq!(
        larp_bind::Notes::read(&words).map(|n| n.static_samplers),
        Some(1)
    );
}

#[test]
fn a_vertex_stage_reads_its_inputs_and_ids_and_notes_its_inputs() {
    let mut s = Shader::new(false);
    s.inputs = vec![
        element("POSITION", 0, 9, Some(0), 0, 3, 0),
        element("COLOR", 0, 5, Some(1), 0, 4, 0),
        element("SV_VertexID", 1, 5, Some(2), 0, 1, 0),
        element("SV_InstanceID", 2, 5, Some(3), 0, 1, 0),
    ];
    s.outputs = vec![
        element("SV_Position", 3, 9, Some(0), 0, 4, 4),
        element("TEXCOORD", 0, 9, Some(1), 2, 2, 2),
        element("SV_ClipDistance", 6, 9, Some(2), 0, 2, 2),
    ];
    s.user_data = 40;
    let b = s.entry;
    let mut acc = s.m.f32(0);
    for (id, cols) in [(0u32, 3u8), (1, 4), (2, 1), (3, 1)] {
        for col in 0..cols {
            let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let x = if id == 0 {
                s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args)
            } else {
                let i = s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args);
                s.m.cast(b, Cast::UiToFp, i, s.t.f32)
            };
            acc = s.m.bin(b, Bin::Add, acc, x);
        }
    }
    // A user-data dword past the stage's 32: the block lies in memory.
    let h = s.user_data_handle();
    let row = s.m.i32(9);
    let r = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[h, row],
    );
    let k = s.m.extract(b, r, 3);
    let k = s.m.cast(b, Cast::UiToFp, k, s.t.f32);
    acc = s.m.bin(b, Bin::Add, acc, k);
    for col in 0..4 {
        output(&mut s, b, 0, col, acc);
    }
    for col in 0..2 {
        output(&mut s, b, 1, col, acc);
        output(&mut s, b, 2, col, acc);
    }
    s.m.terminate(b, Term::Ret);
    let words = spirv(s);
    let notes = larp_bind::Notes::read(&words).expect("notes");
    assert_eq!(notes.block, Some((160, true)));
    assert_eq!(
        notes.inputs,
        [("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)]
    );
}

#[test]
fn a_mesh_stage_writes_its_vertices_primitives_and_indices() {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    s.mesh = Some(Mesh {
        max_vertices: 64,
        max_primitives: 32,
        topology: 2,
    });
    s.outputs = vec![
        element("SV_Position", 3, 9, Some(0), 0, 4, 4),
        element("TEXCOORD", 0, 9, Some(1), 0, 4, 2),
        element("SV_CullDistance", 7, 9, Some(2), 0, 1, 2),
    ];
    s.prims = vec![element("PRIMID", 0, 5, Some(3), 0, 1, 1)];
    let b = s.entry;
    let t = thread(&mut s);
    let void = s.t.void;
    let (nv, np) = (s.m.i32(64), s.m.i32(32));
    s.op(
        b,
        "setMeshOutputCounts",
        Attr::NoUnwind,
        void,
        168,
        &[nv, np],
    );
    let f = s.m.cast(b, Cast::UiToFp, t, s.t.f32);
    for (id, cols) in [(0u32, 4u8), (1, 4), (2, 1)] {
        for col in 0..cols {
            let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), f, t];
            s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
        }
    }
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), t, t];
    s.op(
        b,
        "storePrimitiveOutput.i32",
        Attr::NoUnwind,
        void,
        172,
        &args,
    );
    let one = s.m.i32(1);
    let t1 = s.m.bin(b, Bin::Add, t, one);
    s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[t, t, t1, t1]);
    s.m.terminate(b, Term::Ret);
    spirv(s);
}

#[test]
fn ray_queries_through_a_root_structure_are_valid() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let h = s.rtas_handle(crate::emit::sites::SLOT_RTAS);
    let (i1, i32t, f32t, void) = (s.t.i1, s.t.i32, s.t.f32, s.t.void);
    let flags = s.m.i32(1 | 0x200);
    let rq = s.op(b, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
    let mask = s.m.i32(0xFF);
    let (zero, one) = (s.m.f32(0), s.m.f32(1.0f32.to_bits()));
    s.op(
        b,
        "rayQuery_TraceRayInline",
        Attr::NoUnwind,
        void,
        179,
        &[
            rq, h, flags, mask, zero, zero, zero, zero, zero, zero, one, one,
        ],
    );
    let (walk, done) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(b, Term::Br(walk));
    let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
    let front = s.op(
        walk,
        "rayQuery_StateScalar.i1",
        Attr::ReadOnly,
        i1,
        191,
        &[rq],
    );
    let (commit, next) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(walk, Term::CondBr(front, commit, next));
    s.op(
        commit,
        "rayQuery_CommitNonOpaqueTriangleHit",
        Attr::NoUnwind,
        void,
        182,
        &[rq],
    );
    s.m.terminate(commit, Term::Br(next));
    s.m.terminate(next, Term::CondBr(more, walk, done));
    let mut acc = s.op(
        done,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32t,
        184,
        &[rq],
    );
    let tt = s.op(
        done,
        "rayQuery_StateScalar.f32",
        Attr::ReadOnly,
        f32t,
        200,
        &[rq],
    );
    let tt = as_i32(&mut s, done, tt);
    acc = s.m.bin(done, Bin::Add, acc, tt);
    for code in [207, 208, 209, 210, 215] {
        let r = s.op(
            done,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            code,
            &[rq],
        );
        acc = s.m.bin(done, Bin::Add, acc, r);
    }
    let k = s.m.i8(1);
    let bj = s.op(
        done,
        "rayQuery_StateVector.f32",
        Attr::ReadOnly,
        f32t,
        194,
        &[rq, k],
    );
    let bj = as_i32(&mut s, done, bj);
    acc = s.m.bin(done, Bin::Add, acc, bj);
    store(&mut s, done, t, acc);
    s.m.terminate(done, Term::Ret);
    spirv(s);
}

#[test]
fn the_rectangle_and_quad_mask_stages_are_valid_spirv() {
    use crate::emit::container;
    let vs_out = vec![
        element("SV_Position", 3, 9, Some(0), 0, 4, 0),
        element("TEXCOORD", 0, 9, Some(1), 0, 2, 0),
        element("FLAGS", 0, 5, Some(1), 2, 1, 0),
    ];
    let ps_in = vec![element("SV_PrimitiveID", 10, 5, Some(2), 0, 1, 1)];
    let osg = container::signature(&vs_out, false);
    let isg = container::signature(&ps_in, true);
    let vs = container::build(&[(b"OSG1", &osg)]);
    let ps = container::build(&[(b"ISG1", &isg)]);
    let target = crate::emit::Target::Spirv(SpirvOptions::default());
    let gs = crate::emit::rect_list_gs_for(&vs, Some(&ps), &target).expect("the rectangle stage");
    validate(&words_of(&gs)).unwrap_or_else(|e| panic!("{e}"));
    let quad = crate::emit::quad_mask_ps_for(&vs, &target).expect("the quad mask stage");
    let words = quad.spirv().expect("SPIR-V");
    validate(&words).unwrap_or_else(|e| panic!("{e}"));
    // The quad mask is user data dword 0: a block of 16 bytes.
    assert_eq!(quad.notes().and_then(|n| n.block), Some((16, false)));
    assert_eq!(quad.root_args(|_| false), [larp_bind::Arg::Constants(4)]);
}

/// Runs `f` of each pair of input dwords on the GPU, one thread each; the
/// results, or `None` without a Vulkan device.
fn on_gpu(inputs: &[u32], f: impl Fn(&mut Shader, usize, V, V) -> V) -> Option<Vec<u32>> {
    use super::vulkan::{Bindings, Gpu, Value, push_constants};
    let gpu = Gpu::get()?;
    let gpu = gpu.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let zero = s.m.i32(0);
    let i32t = s.t.i32;
    let group = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
    let k64 = s.m.i32(64);
    let base = s.m.bin(b, Bin::Mul, group, k64);
    let at = s.m.bin(b, Bin::Add, base, t);
    let two = s.m.i32(2);
    let first = s.m.bin(b, Bin::Mul, at, two);
    let one = s.m.i32(1);
    let second = s.m.bin(b, Bin::Add, first, one);
    let x = load(&mut s, b, first);
    let y = load(&mut s, b, second);
    let r = f(&mut s, b, x, y);
    store(&mut s, b, at, r);
    s.m.terminate(b, Term::Ret);
    let words = spirv(s);
    let n = inputs.len().div_ceil(2).next_multiple_of(64);
    let mut padded = inputs.to_vec();
    padded.resize(2 * n, 0);
    let input = gpu.buffer(&padded);
    let output = gpu.buffer(&vec![0; n]);
    let args = super::root_args(0, &[], &[0], &[1], |_| false);
    let push = push_constants(
        larp_bind::Stage::Compute,
        &args,
        &[Value::Address(input.address), Value::Index(0)],
    );
    let bind = Bindings {
        push,
        storage: vec![&output],
    };
    gpu.run(&words, 64, None, [(n / 64) as u32, 1, 1], &bind)
        .expect("the run");
    let out = gpu.read(&output);
    gpu.free(input);
    gpu.free(output);
    Some(out[..inputs.len().div_ceil(2)].to_vec())
}

/// Each of `values` paired with each.
fn pairs(values: &[u32]) -> Vec<u32> {
    values
        .iter()
        .flat_map(|&a| values.iter().flat_map(move |&b| [a, b]))
        .collect()
}

/// A half as a float, bit for bit (the reference: by its fields), as the
/// D3D12 device widens it: a NaN keeps its payload and comes out quiet
/// (`every_half_widens_alike_on_both_hosts` compares the hosts).
fn half(h: u32) -> u32 {
    let (sign, e, m) = ((h & 0x8000) << 16, h >> 10 & 0x1F, h & 0x3FF);
    sign | match (e, m) {
        (0, 0) => 0,
        (0, m) => (m as f32 * (2f32).powi(-24)).to_bits(),
        (31, 0) => 0x7F80_0000,
        (31, m) => 0x7FC0_0000 | m << 13,
        (e, m) => (e + 112) << 23 | m << 13,
    }
}

#[test]
fn every_half_widens_bit_for_bit_on_the_gpu() {
    let inputs: Vec<u32> = (0..0x1_0000u32)
        .flat_map(|h| [h | 0xABCD_0000, 0])
        .collect();
    let Some(got) = on_gpu(&inputs, |s, b, x, _| {
        let f32t = s.t.f32;
        let r = s.op(b, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
        as_i32(s, b, r)
    }) else {
        return;
    };
    for h in 0..0x1_0000u32 {
        assert_eq!(got[h as usize], half(h), "half {h:#06x}");
    }
}

/// Floats whose conversions and comparisons D3D defines at their edges.
const EDGES: [f32; 22] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    1.0,
    -1.0,
    123.7,
    -123.7,
    2147483520.0,
    2147483648.0,
    -2147483648.0,
    -2147483904.0,
    4294967040.0,
    4294967296.0,
    1e10,
    -1e10,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    -f32::NAN,
    f32::MIN_POSITIVE,
    1e-40,
];

#[test]
fn float_to_integer_conversions_saturate_and_take_nan_to_zero_as_d3d() {
    let inputs: Vec<u32> = EDGES.iter().flat_map(|f| [f.to_bits(), 0]).collect();
    let Some(unsigned) = on_gpu(&inputs, |s, b, x, _| {
        let f = as_f32(s, b, x);
        s.m.cast(b, Cast::FpToUi, f, s.t.i32)
    }) else {
        return;
    };
    let signed = on_gpu(&inputs, |s, b, x, _| {
        let f = as_f32(s, b, x);
        s.m.cast(b, Cast::FpToSi, f, s.t.i32)
    })
    .expect("the device");
    for (k, &f) in EDGES.iter().enumerate() {
        // Rust's `as` saturates and takes NaN to 0, as D3D's `ftou`, `ftoi`.
        assert_eq!(unsigned[k], f as u32, "ftou {f}");
        assert_eq!(signed[k], f as i32 as u32, "ftoi {f}");
    }
}

#[test]
fn first_bits_count_from_the_top_as_dxil_does() {
    let values = [
        0u32,
        1,
        2,
        3,
        0x8000_0000,
        0xFFFF_FFFF,
        0x7FFF_FFFF,
        0x0001_0000,
        0xFFFE_0000,
        0x1234_5678,
    ];
    let inputs: Vec<u32> = values.iter().flat_map(|&v| [v, 0]).collect();
    let lo = |v: u32| if v == 0 { u32::MAX } else { v.trailing_zeros() };
    let hi = |v: u32| if v == 0 { u32::MAX } else { v.leading_zeros() };
    let shi = |v: u32| match v as i32 {
        0 | -1 => u32::MAX,
        s if s < 0 => (!v).leading_zeros(),
        _ => v.leading_zeros(),
    };
    let references: [(u32, &dyn Fn(u32) -> u32); 3] = [(32, &lo), (33, &hi), (34, &shi)];
    for (code, reference) in references {
        let Some(got) = on_gpu(&inputs, |s, b, x, _| {
            let i32t = s.t.i32;
            s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, code, &[x])
        }) else {
            return;
        };
        for (k, &v) in values.iter().enumerate() {
            assert_eq!(got[k], reference(v), "op {code} of {v:#010x}");
        }
    }
}

#[test]
fn minimum_maximum_saturation_and_unordered_comparisons_keep_the_nan_rules_of_d3d() {
    let bits: Vec<u32> = EDGES.iter().map(|f| f.to_bits()).collect();
    let inputs = pairs(&bits);
    let n = bits.len();
    let at = |k: usize| (f32::from_bits(bits[k / n]), f32::from_bits(bits[k % n]));
    for (code, max) in [(35u32, true), (36, false)] {
        let Some(got) = on_gpu(&inputs, |s, b, x, y| {
            let f32t = s.t.f32;
            let (fx, fy) = (as_f32(s, b, x), as_f32(s, b, y));
            let r = s.op(b, "binary.f32", Attr::ReadNone, f32t, code, &[fx, fy]);
            as_i32(s, b, r)
        }) else {
            return;
        };
        for k in 0..inputs.len() / 2 {
            let (a, c) = at(k);
            let r = f32::from_bits(got[k]);
            // D3D: the number of a number and a NaN, NaN of two NaNs, either
            // zero of two zeros.
            let want = if a.is_nan() {
                c
            } else if c.is_nan() {
                a
            } else if max {
                a.max(c)
            } else {
                a.min(c)
            };
            // (a denormal may read as zero: D3D lets 32-bit float
            // arithmetic flush them, and so does Vulkan)
            let flushed = |x: f32| if x.is_subnormal() { 0.0 } else { x };
            let same = r.to_bits() == want.to_bits()
                || (r.is_nan() && want.is_nan())
                || (flushed(r) == 0.0 && flushed(want) == 0.0);
            assert!(same, "op {code} of {a} and {c}: {r}");
        }
    }
    let Some(got) = on_gpu(&inputs, |s, b, x, _| {
        let f32t = s.t.f32;
        let fx = as_f32(s, b, x);
        let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[fx]);
        as_i32(s, b, r)
    }) else {
        return;
    };
    for k in 0..inputs.len() / 2 {
        let (a, _) = at(k);
        let want = if a.is_nan() { 0.0 } else { a.clamp(0.0, 1.0) };
        let r = f32::from_bits(got[k]);
        let zero = |x: f32| x == 0.0 || x.is_subnormal();
        assert!(
            r.to_bits() == want.to_bits() || (zero(r) && zero(want)),
            "saturate {a}: {r}"
        );
    }
    let rules: [(u8, &dyn Fn(f32, f32) -> bool); 6] = [
        (pred::UNE, &|a, c| a.is_nan() || c.is_nan() || a != c),
        (pred::UEQ, &|a, c| a.is_nan() || c.is_nan() || a == c),
        (pred::ULT, &|a, c| a.is_nan() || c.is_nan() || a < c),
        (pred::OGE, &|a, c| a >= c),
        (pred::ORD, &|a, c| !a.is_nan() && !c.is_nan()),
        (pred::UNO, &|a, c| a.is_nan() || c.is_nan()),
    ];
    for (p, rule) in rules {
        let Some(got) = on_gpu(&inputs, |s, b, x, y| {
            let (fx, fy) = (as_f32(s, b, x), as_f32(s, b, y));
            let c = s.m.cmp(b, p, fx, fy);
            s.m.cast(b, Cast::ZExt, c, s.t.i32)
        }) else {
            return;
        };
        for k in 0..inputs.len() / 2 {
            let (a, c) = at(k);
            // (a denormal may compare as zero, as above)
            let flushed = |x: f32| if x.is_subnormal() { 0.0 } else { x };
            let (fa, fc) = (flushed(a), flushed(c));
            assert!(
                got[k] == u32::from(rule(a, c)) || got[k] == u32::from(rule(fa, fc)),
                "predicate {p} of {a} and {c}: {}",
                got[k]
            );
        }
    }
}

#[test]
fn integer_operations_keep_their_llvm_results_and_shift_by_the_low_bits() {
    let values = [
        0u32,
        1,
        2,
        7,
        31,
        32,
        33,
        63,
        0x8000_0000,
        0xFFFF_FFFF,
        0x1234_5678,
        0x7FFF_FFFF,
    ];
    let inputs = pairs(&values);
    let n = values.len();
    for op in [
        Bin::Shl,
        Bin::LShr,
        Bin::AShr,
        Bin::UDiv,
        Bin::URem,
        Bin::SDiv,
        Bin::Mul,
        Bin::Sub,
    ] {
        let Some(got) = on_gpu(&inputs, |s, b, x, y| s.m.bin(b, op, x, y)) else {
            return;
        };
        for k in 0..inputs.len() / 2 {
            let (a, c) = (values[k / n], values[k % n]);
            let want = match op {
                Bin::Shl => a.wrapping_shl(c),
                Bin::LShr => a.wrapping_shr(c),
                Bin::AShr => (a as i32).wrapping_shr(c) as u32,
                // (division by zero and the signed overflow LLVM leaves
                // undefined: not compared)
                Bin::UDiv | Bin::URem | Bin::SDiv if c == 0 => continue,
                Bin::SDiv if a == 0x8000_0000 && c == u32::MAX => continue,
                Bin::UDiv => a / c,
                Bin::URem => a % c,
                Bin::SDiv => ((a as i32) / (c as i32)) as u32,
                Bin::Mul => a.wrapping_mul(c),
                _ => a.wrapping_sub(c),
            };
            assert_eq!(got[k], want, "{op:?} of {a:#x} and {c:#x}");
        }
    }
}

/// A raw view read through a shader resource view of the heap is read
/// through a `NonWritable` variable of the heap's storage buffers (DXIL's
/// read-only views, which the driver may read through the scalar cache); a
/// raw view the program writes goes through the plain variable, the two at
/// the same binding.
#[test]
fn heap_raw_views_read_only_through_a_non_writable_variable() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    let (i32t, void) = (s.t.i32, s.t.void);
    let iu = s.m.undef(i32t);
    let four = s.m.i32(4);
    let mask1 = s.m.i8(1);
    let byte = s.m.bin(b, Bin::Mul, t, four);
    let zero = s.m.i32(0);
    // ByteAddressBuffer (shape 11), read only.
    let srv = s.heap_handle(b, zero, false, false, (11, 0));
    let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, byte, iu, mask1, four]);
    let r = s.m.extract(b, r, 0);
    let r = as_i32(&mut s, b, r);
    let sum = s.m.bin(b, Bin::Add, x, r);
    // RWByteAddressBuffer, written.
    let one = s.m.i32(1);
    let uav = s.heap_handle(b, one, false, false, (11 | 0x1000, 0));
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, byte, iu, sum, iu, iu, iu, mask1, four]);
    store(&mut s, b, t, sum);
    s.m.terminate(b, Term::Ret);
    let text = super::tests::disassemble(&spirv(s));
    let set = larp_bind::HeapKind::StorageBuffer.set();
    let vars: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("OpDecorate") && l.contains(&format!("DescriptorSet {set}")))
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect();
    assert_eq!(vars.len(), 2, "two variables of the storage buffer set:\n{text}");
    let non_writable: Vec<&&str> =
        vars.iter().filter(|v| text.contains(&format!("OpDecorate {v} NonWritable"))).collect();
    assert_eq!(non_writable.len(), 1, "one of them NonWritable:\n{text}");
    let ro = non_writable[0];
    // The load goes through the read-only one, the store through the other.
    let chains: Vec<&str> = text.lines().filter(|l| l.contains("OpAccessChain") && l.contains(&format!(" {ro} "))).collect();
    assert_eq!(chains.len(), 1, "one access through the read-only variable:\n{text}");
}
