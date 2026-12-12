//! Tests of the SPIR-V writer: hand-built modules, written and validated by
//! SPIRV-Tools' validator for Vulkan 1.3.

use spirv_tools::val::Validator;

use super::super::{Attr, Bin, Cast, Term, V, pred};
use super::{SpirvOptions, with_spirv};
use crate::emit::shader::Shader;

/// The module's text, for a failure's message.
pub(crate) fn disassemble(words: &[u32]) -> String {
    use spirv_tools::assembler::Assembler;
    let a = spirv_tools::assembler::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
    match a.disassemble(words, spirv_tools::assembler::DisassembleOptions::default()) {
        Ok(Some(text)) => text,
        Ok(None) => String::new(),
        Err(e) => format!("(no disassembly: {e})"),
    }
}

/// Validates `words` for Vulkan 1.3; the error and the module's text where
/// it is not valid.
pub(crate) fn validate(words: &[u32]) -> Result<(), String> {
    let v = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
    v.validate(words, None)
        .map_err(|e| format!("{e}\n{}", disassemble(words)))
}

/// The words of `bytes` (a module, little-endian).
pub(crate) fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `s` finished as SPIR-V, validated.
pub(crate) fn spirv(s: Shader) -> Vec<u32> {
    let bytes = with_spirv(SpirvOptions::default(), || s.finish_target()).expect("written");
    let words = words_of(&bytes);
    if let Err(e) = validate(&words) {
        panic!("invalid SPIR-V: {e}");
    }
    words
}

/// A compute shader of 64 threads.
pub(crate) fn compute() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s
}

/// Stores `v` (an i32) at dword `at` of root UAV 1.
pub(crate) fn store(s: &mut Shader, b: usize, at: V, v: V) {
    let h = s.root_uav_handle(1);
    let four = s.m.i32(4);
    let byte = s.m.bin(b, Bin::Mul, at, four);
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let void = s.t.void;
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[h, byte, undef, v, undef, undef, undef, mask, four],
    );
}

/// Loads dword `at` of root SRV 0 (an i32).
pub(crate) fn load(s: &mut Shader, b: usize, at: V) -> V {
    let h = s.root_srv_handle(0);
    let four = s.m.i32(4);
    let byte = s.m.bin(b, Bin::Mul, at, four);
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let r = s.op(
        b,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[h, byte, undef, mask, four],
    );
    let f = s.m.extract(b, r, 0);
    s.m.cast(b, Cast::Bitcast, f, s.t.i32)
}

/// The thread's index in its group.
pub(crate) fn thread(s: &mut Shader) -> V {
    let e = s.entry;
    s.op(
        e,
        "flattenedThreadIdInGroup.i32",
        Attr::ReadNone,
        s.t.i32,
        96,
        &[],
    )
}

#[test]
fn a_compute_program_that_copies_through_root_views_is_valid() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    store(&mut s, b, t, x);
    s.m.terminate(b, Term::Ret);
    let words = spirv(s);
    let notes = larp_bind::Notes::read(&words).expect("notes");
    // Two root views, both by address.
    assert_eq!(notes.block, Some((16, false)));
}

#[test]
fn integer_float_and_conversion_operations_are_valid() {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let x = load(&mut s, b, t);
    let mut outs = Vec::new();
    for op in [
        Bin::Add,
        Bin::Sub,
        Bin::Mul,
        Bin::UDiv,
        Bin::SDiv,
        Bin::URem,
        Bin::Shl,
        Bin::LShr,
        Bin::AShr,
        Bin::And,
        Bin::Or,
        Bin::Xor,
    ] {
        outs.push(s.m.bin(b, op, x, t));
    }
    let f = s.m.cast(b, Cast::Bitcast, x, s.t.f32);
    for op in [Bin::Add, Bin::Sub, Bin::Mul, Bin::SDiv] {
        let r = s.m.bin(b, op, f, f);
        outs.push(s.m.cast(b, Cast::Bitcast, r, s.t.i32));
    }
    for c in [Cast::FpToUi, Cast::FpToSi] {
        outs.push(s.m.cast(b, c, f, s.t.i32));
    }
    for c in [Cast::UiToFp, Cast::SiToFp] {
        let r = s.m.cast(b, c, x, s.t.f32);
        outs.push(s.m.cast(b, Cast::Bitcast, r, s.t.i32));
    }
    let i64t = s.m.int(64);
    let wide = s.m.cast(b, Cast::ZExt, x, i64t);
    let wide2 = s.m.cast(b, Cast::SExt, t, i64t);
    let sum = s.m.bin(b, Bin::Add, wide, wide2);
    outs.push(s.m.cast(b, Cast::Trunc, sum, s.t.i32));
    for p in [
        pred::OEQ,
        pred::OGT,
        pred::OGE,
        pred::OLT,
        pred::OLE,
        pred::ORD,
        pred::UNO,
        pred::UEQ,
        pred::UGT,
        pred::UGE,
        pred::ULT,
        pred::ULE,
        pred::UNE,
    ] {
        let c = s.m.cmp(b, p, f, f);
        outs.push(s.m.cast(b, Cast::ZExt, c, s.t.i32));
    }
    for p in [
        pred::EQ,
        pred::NE,
        pred::IUGT,
        pred::IUGE,
        pred::IULT,
        pred::IULE,
        pred::SGT,
        pred::SGE,
        pred::SLT,
        pred::SLE,
    ] {
        let c = s.m.cmp(b, p, x, t);
        let w = s.m.cast(b, Cast::SExt, c, s.t.i32);
        let bit = s.m.cast(b, Cast::Trunc, w, s.t.i1);
        outs.push(s.m.select(b, bit, x, t));
    }
    let mut acc = s.m.i32(0);
    for o in outs {
        acc = s.m.bin(b, Bin::Xor, acc, o);
    }
    store(&mut s, b, t, acc);
    s.m.terminate(b, Term::Ret);
    spirv(s);
}

#[test]
fn random_structured_programs_are_written_as_valid_structured_control_flow() {
    use super::programs::{Rng, build, random};
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for k in 0..3000 {
        let p = random(&mut rng, 1 + k % 5, 0);
        let s = build(&p);
        let bytes = with_spirv(SpirvOptions::default(), || s.finish_target())
            .unwrap_or_else(|e| panic!("program {k} {p:?}: {e}"));
        let words = words_of(&bytes);
        if let Err(e) = validate(&words) {
            panic!("program {k} {p:?}: {e}");
        }
    }
}

#[test]
fn the_dxil_of_hand_built_modules_is_unchanged() {
    use super::programs::{Rng, build, random};
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut h = blake3::Hasher::new();
    for _ in 0..60 {
        let p = random(&mut rng, 3, 0);
        h.update(&build(&p).finish());
    }
    // Upstream 3c5225dc's DXIL writer with and without the fork's empty-edge pass.
    let expected = if crate::emit::join_edges() { "1360a683c9f6822a" } else { "1b7a16d38eb693cf" };
    assert_eq!(&h.finalize().to_hex()[..16], expected);
}

/// Runs the random programs that end on the host's Vulkan driver and
/// compares what each thread stores with the CPU's run of the program:
/// the structurisation keeps what the program does, not only its form.
#[test]
fn random_structured_programs_compute_on_the_gpu_what_the_cpu_does() {
    use super::programs::{Rng, build, evaluate, random};
    use super::vulkan::{Bindings, Gpu, Value, push_constants};
    let Some(gpu) = Gpu::get() else { return };
    let gpu = gpu.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let inputs: Vec<u32> = (0..64u32)
        .map(|t| t.wrapping_mul(0x9e37_79b9) >> 7)
        .collect();
    let mut ran = 0;
    for k in 0..400 {
        let p = random(&mut rng, 1 + k % 4, 0);
        let expected: Option<Vec<u32>> = inputs.iter().map(|&v| evaluate(&p, v, 64)).collect();
        let Some(expected) = expected else { continue };
        let s = build(&p);
        let bytes = with_spirv(SpirvOptions::default(), || s.finish_target())
            .unwrap_or_else(|e| panic!("program {k} {p:?}: {e}"));
        let words = words_of(&bytes);
        let input = gpu.buffer(&inputs);
        let output = gpu.buffer(&[0; 64]);
        // (root SRV 0 by address, root UAV 1 a table of one view)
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
        gpu.run(&words, 64, None, [1, 1, 1], &bind)
            .unwrap_or_else(|e| panic!("program {k}: {e}"));
        let got = gpu.read(&output);
        gpu.free(input);
        gpu.free(output);
        assert_eq!(got, expected, "program {k} {p:?}");
        ran += 1;
    }
    eprintln!("{ran} random programs ran on {}", gpu.name);
    assert!(ran > 100);
}

/// The execution model and local size of a module's entry point, and its
/// notes.
fn entry_of(words: &[u32]) -> Option<(u32, u32, larp_bind::Notes)> {
    let (mut model, mut local) = (None, 1);
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if count == 0 {
            return None;
        }
        match op {
            // OpEntryPoint
            15 => model = Some(words[at + 1]),
            // OpExecutionMode LocalSize
            16 if words[at + 2] == 17 => local = words[at + 3],
            54 => break,
            _ => {}
        }
        at += count;
    }
    Some((model?, local, larp_bind::Notes::read(words)?))
}

/// The driver takes the compute and mesh modules of a corpus: every `.spv`
/// in the folder `LARP_SPIRV_CORPUS` (`larp translate --spirv --validate`
/// with `LARP_SPIRV_KEEP=Cs,Ms` keeps those it validated in the temporary
/// directory's `larp-spirv`) is made into a pipeline with the bindings of
/// `larp_bind`. The modules are no part of the repository.
#[test]
#[ignore = "reads a corpus of SPIR-V modules from LARP_SPIRV_CORPUS"]
fn corpus_compute_and_mesh_modules_make_pipelines_on_the_driver() {
    use super::vulkan::Gpu;
    let Some(dir) = std::env::var_os("LARP_SPIRV_CORPUS") else {
        eprintln!("no LARP_SPIRV_CORPUS: skipped");
        return;
    };
    let Some(gpu) = Gpu::get() else { return };
    let gpu = gpu.lock().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    let mut failed: std::collections::BTreeMap<String, usize> = Default::default();
    for entry in std::fs::read_dir(dir)
        .expect("the corpus folder")
        .filter_map(Result::ok)
    {
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        let words = words_of(&bytes);
        let Some((model, local, notes)) = entry_of(&words) else {
            continue;
        };
        let made_one = if model == spirv::ExecutionModel::GLCompute as u32 {
            gpu.compute_pipeline(&words, local, notes.wave)
        } else if model == spirv::ExecutionModel::MeshEXT as u32 && gpu.meshes {
            gpu.mesh_pipeline(&words)
        } else {
            continue;
        };
        match made_one {
            Ok(()) => made += 1,
            Err(e) => *failed.entry(e).or_default() += 1,
        }
    }
    eprintln!(
        "{made} compute and mesh pipelines made on {}; refused: {failed:?}",
        gpu.name
    );
    assert!(failed.is_empty(), "{failed:?}");
}
