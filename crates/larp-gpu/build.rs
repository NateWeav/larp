//! Builds what larp-gpu carries besides its Rust:
//!
//! * D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for `src/texheap.rs`. Only a
//!   Windows target has D3D12.
//! * The SPIR-V of the layer's own passes for the Vulkan host (`src/shaders.rs` says what they are and how one source
//!   serves both hosts). Each pass's HLSL (`src/hlsl/`, `src/mvfg.hlsl`, `src/nis/`) is compiled by DXC, checked by
//!   `spirv-val` where there is one, its block of root arguments checked against larp-bind's layout, given the
//!   `larp_bind::Notes` the host checks it by, and embedded (`OUT_DIR/own_spirv.rs`). DXC is the one in the SDK
//!   `VULKAN_SDK` names, else `dxc` on the path. Where there is none, or it fails (a DXC without the SPIR-V back end,
//!   or one too old for `vk::BufferPointer`), the build goes on without SPIR-V and says why at run time
//!   (`crate::shaders::spirv`): the D3D12 host compiles its passes at run time and needs none of this.
//!
//! The SPIR-V is made again when a pass's source changes and when the compiler may have: `VULKAN_SDK` or `PATH`
//! changed, or the compiler's files did (`dxc` and the `dxcompiler` library beside it).

use std::path::{Path, PathBuf};
use std::process::Command;

use larp_bind::{Arg, HeapKind, Notes, Stage};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=d3d12ma");
    spirv();
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");
}

// ---------------------------------------------------------------------------------------------------------------------
// The passes.

/// A pass's source: lines of `#define`s, then files (from `src/`) one after the other, as the pass's module puts
/// them together for D3DCompile.
struct Pass {
    /// The key `crate::shaders::spirv` finds it by.
    name: &'static str,
    defines: &'static [(&'static str, &'static str)],
    files: &'static [&'static str],
    entry: &'static str,
    stage: Stage,
    /// The root arguments the stage sees, in the root signature's order, each with the member of the module's block
    /// it starts at (the first of root constants).
    args: &'static [(Arg, &'static str)],
    /// The immediate samplers the stage declares.
    samplers: u32,
}

const HEADER: &str = "hlsl/larp.hlsli";

const fn compute(
    name: &'static str,
    files: &'static [&'static str],
    args: &'static [(Arg, &'static str)],
) -> Pass {
    Pass {
        name,
        defines: &[],
        files,
        entry: "main",
        stage: Stage::Compute,
        args,
        samplers: 0,
    }
}

/// A pass of the frame generator (`crate::mvfg` puts `#define PASS n` first).
const fn mvfg(name: &'static str, defines: &'static [(&'static str, &'static str)]) -> Pass {
    Pass {
        name,
        defines,
        files: &[HEADER, "mvfg.hlsl"],
        entry: "main",
        stage: Stage::Compute,
        args: &[(Arg::Constants(16), "rsz"), (Arg::Table, "views")],
        samplers: 1,
    }
}

/// NVIDIA Image Scaling's sharpening (`crate::sharpen::source` writes the options, then the files).
const fn nis(name: &'static str, defines: &'static [(&'static str, &'static str)]) -> Pass {
    Pass {
        name,
        defines,
        files: &[HEADER, "hlsl/nis_root.hlsli", "nis/NIS_Main.hlsl"],
        entry: "main",
        stage: Stage::Compute,
        args: &[(Arg::Constants(28), "kDetectRatio"), (Arg::Table, "views")],
        samplers: 1,
    }
}

const fn graphics(
    name: &'static str,
    defines: &'static [(&'static str, &'static str)],
    files: &'static [&'static str],
    entry: &'static str,
    stage: Stage,
    args: &'static [(Arg, &'static str)],
    samplers: u32,
) -> Pass {
    Pass {
        name,
        defines,
        files,
        entry,
        stage,
        args,
        samplers,
    }
}

const OVERLAY_ARGS: &[(Arg, &str)] = &[(Arg::Constants(8), "left"), (Arg::Address, "picture")];

/// Every pass of ours, with what its root signature shows its stage (`crate::shaders` lists where each is made).
const PASSES: &[Pass] = &[
    compute(
        "card_compare",
        &[HEADER, "hlsl/card_compare.hlsl"],
        &[
            (Arg::Constants(6), "first"),
            (Arg::Address, "now"),
            (Arg::Address, "hashes"),
            (Arg::Address, "differs"),
        ],
    ),
    compute(
        "card_fetch",
        &[HEADER, "hlsl/card_fetch.hlsl"],
        &[
            (Arg::Constants(8), "first"),
            (Arg::Address, "now"),
            (Arg::Address, "differs"),
            (Arg::Address, "table"),
            (Arg::Address, "fetched"),
        ],
    ),
    compute(
        "clamp",
        &[HEADER, "hlsl/clamp.hlsl"],
        &[
            (Arg::Constants(6), "kind"),
            (Arg::Address, "src_args"),
            (Arg::Address, "count_buf"),
            (Arg::Address, "dst_args"),
            (Arg::Address, "budget"),
        ],
    ),
    compute(
        "rt_decode",
        &[HEADER, "hlsl/rt_decode.hlsl"],
        &[
            (Arg::Constants(5), "triangles"),
            (Arg::Address, "ib"),
            (Arg::Address, "outb"),
        ],
    ),
    compute(
        "rt_positions",
        &[HEADER, "hlsl/rt_positions.hlsl"],
        &[
            (Arg::Constants(4), "vertices"),
            (Arg::Address, "vb"),
            (Arg::Address, "outb"),
        ],
    ),
    compute(
        "rt_instances",
        &[HEADER, "hlsl/rt_instances.hlsl"],
        &[
            (Arg::Constants(4), "count"),
            (Arg::Address, "src"),
            (Arg::Address, "table"),
            (Arg::Address, "copies"),
            (Arg::Address, "outb"),
            (Arg::Address, "misses"),
            (Arg::Address, "arrayb"),
        ],
    ),
    compute(
        "rt_triangles",
        &[HEADER, "hlsl/rt_triangles.hlsl"],
        &[
            (Arg::Constants(16), "triangles"),
            (Arg::Address, "vb"),
            (Arg::Address, "ib"),
            (Arg::Address, "tf"),
            (Arg::Address, "outb"),
        ],
    ),
    compute(
        "rt_copy",
        &[HEADER, "hlsl/rt_copy.hlsl"],
        &[(Arg::Constants(4), "source"), (Arg::Address, "pool")],
    ),
    mvfg("mvfg_pass0", &[("PASS", "0")]),
    mvfg("mvfg_pass1", &[("PASS", "1")]),
    mvfg("mvfg_pass2", &[("PASS", "2")]),
    mvfg("mvfg_pass3", &[("PASS", "3")]),
    mvfg("mvfg_pass4", &[("PASS", "4")]),
    mvfg("mvfg_pass5", &[("PASS", "5")]),
    mvfg("mvfg_pass6", &[("PASS", "6")]),
    mvfg("mvfg_pass7", &[("PASS", "7")]),
    nis(
        "nis_sdr",
        &[
            ("NIS_SCALER", "0"),
            ("NIS_HDR_MODE", "0"),
            ("NIS_CLAMP_OUTPUT", "1"),
            ("NIS_BLOCK_WIDTH", "32"),
            ("NIS_BLOCK_HEIGHT", "32"),
            ("NIS_THREAD_GROUP_SIZE", "128"),
        ],
    ),
    nis(
        "nis_hdr",
        &[
            ("NIS_SCALER", "0"),
            ("NIS_HDR_MODE", "1"),
            ("NIS_CLAMP_OUTPUT", "0"),
            ("NIS_BLOCK_WIDTH", "32"),
            ("NIS_BLOCK_HEIGHT", "32"),
            ("NIS_THREAD_GROUP_SIZE", "128"),
        ],
    ),
    // The depth plane pass: its table is the pixel stage's alone.
    graphics(
        "depth_plane_vs",
        &[],
        &[HEADER, "hlsl/depth_plane.hlsl"],
        "corner",
        Stage::Vertex,
        &[],
        0,
    ),
    graphics(
        "depth_plane_steps_ps",
        &[("STEPS", "1")],
        &[HEADER, "hlsl/depth_plane.hlsl"],
        "plane",
        Stage::Pixel,
        &[(Arg::Table, "views")],
        0,
    ),
    graphics(
        "depth_plane_floats_ps",
        &[("STEPS", "0")],
        &[HEADER, "hlsl/depth_plane.hlsl"],
        "plane",
        Stage::Pixel,
        &[(Arg::Table, "views")],
        0,
    ),
    // The present planes: every parameter is the pixel stage's.
    graphics(
        "planes_vs",
        &[],
        &[HEADER, "hlsl/planes.hlsl"],
        "corner",
        Stage::Vertex,
        &[],
        0,
    ),
    graphics(
        "planes_ps",
        &[],
        &[HEADER, "hlsl/planes.hlsl"],
        "texel",
        Stage::Pixel,
        &[(Arg::Table, "views"), (Arg::Constants(4), "exposure_mul")],
        1,
    ),
    // The overlay's blend: both stages see both parameters (its root signature's visibility is all); the vertex stage
    // reads neither.
    graphics(
        "overlay_vs",
        &[],
        &[HEADER, "hlsl/overlay.hlsl"],
        "corner",
        Stage::Vertex,
        OVERLAY_ARGS,
        0,
    ),
    graphics(
        "overlay_ps",
        &[],
        &[HEADER, "hlsl/overlay.hlsl"],
        "shade",
        Stage::Pixel,
        OVERLAY_ARGS,
        0,
    ),
];

// ---------------------------------------------------------------------------------------------------------------------
// Compiling.

/// What the build has of the SPIR-V passes, for `OUT_DIR/own_spirv.rs`.
enum Outcome {
    /// Every pass, by the compiler named.
    Built {
        compiler: String,
        modules: Vec<(&'static str, PathBuf)>,
    },
    /// No compiler, and where it was looked for.
    NoCompiler(String),
    /// A compiler that failed, and how.
    Failed(String),
}

fn spirv() {
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let src = manifest.join("src");
    for path in ["src/hlsl", "src/nis", "src/mvfg.hlsl"] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");
    let outcome = match find("dxc") {
        None => Outcome::NoCompiler(
            "no DXC: none in the Bin folder of the SDK VULKAN_SDK names (unset, or without one) and none on the PATH"
                .to_owned(),
        ),
        Some(dxc) => {
            println!("cargo:rerun-if-changed={}", dxc.display());
            for lib in ["dxcompiler.dll", "libdxcompiler.so", "libdxcompiler.dylib"] {
                let beside = dxc.with_file_name(lib);
                if beside.exists() {
                    println!("cargo:rerun-if-changed={}", beside.display());
                }
            }
            let validator = find("spirv-val");
            match compile_all(&dxc, validator.as_deref(), &src, &out) {
                Ok(modules) => Outcome::Built {
                    compiler: format!(
                        "{} ({}){}",
                        version(&dxc),
                        dxc.display(),
                        if validator.is_some() { ", validated by spirv-val" } else { ", not validated: no spirv-val" }
                    ),
                    modules,
                },
                Err(e) => {
                    println!("cargo:warning=larp-gpu: no SPIR-V passes for the Vulkan host: {e}");
                    Outcome::Failed(format!("{} failed: {e}", dxc.display()))
                }
            }
        }
    };
    std::fs::write(out.join("own_spirv.rs"), generated(&outcome)).expect("OUT_DIR is writable");
}

/// The tool `name` (`dxc`, `spirv-val`): in the SDK `VULKAN_SDK` names, else on the path.
fn find(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let sdk = std::env::var_os("VULKAN_SDK").map(PathBuf::from);
    let in_sdk = sdk
        .iter()
        .flat_map(|sdk| [sdk.join("Bin").join(&file), sdk.join("bin").join(&file)]);
    let on_path = std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p)
                .map(|dir| dir.join(&file))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    in_sdk.chain(on_path).find(|p| p.is_file())
}

/// The compiler's version line.
fn version(dxc: &Path) -> String {
    Command::new(dxc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "DXC of unknown version".to_owned())
}

fn compile_all(
    dxc: &Path,
    validator: Option<&Path>,
    src: &Path,
    out: &Path,
) -> Result<Vec<(&'static str, PathBuf)>, String> {
    let dir = out.join("spirv");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // A process a pass, all at once.
    std::thread::scope(|scope| {
        let handles: Vec<_> = PASSES
            .iter()
            .map(|pass| scope.spawn(|| compile(pass, dxc, validator, src, &dir)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("a compiling thread panicked".to_owned()))
            })
            .collect()
    })
}

/// The `-D` definitions of the layout, from larp-bind, which the header reads (`src/hlsl/larp.hlsli`).
fn layout_defines(stage: Stage) -> Vec<String> {
    let mut d = vec![
        "LARP_VULKAN=1".to_owned(),
        format!("LARP_PUSH_OFFSET={}", stage.push().0),
        format!("LARP_SAMPLER_SET={}", stage.static_sampler_set()),
        format!("LARP_HEAP_BINDING={}", larp_bind::HEAP_BINDING),
    ];
    for (kind, name) in [
        (HeapKind::SampledImage, "SAMPLED_IMAGE"),
        (HeapKind::StorageImage, "STORAGE_IMAGE"),
        (HeapKind::UniformTexelBuffer, "UNIFORM_TEXEL_BUFFER"),
        (HeapKind::StorageTexelBuffer, "STORAGE_TEXEL_BUFFER"),
        (HeapKind::UniformBuffer, "UNIFORM_BUFFER"),
        (HeapKind::StorageBuffer, "STORAGE_BUFFER"),
        (HeapKind::AccelerationStructure, "ACCELERATION_STRUCTURE"),
    ] {
        d.push(format!("LARP_SET_{name}={}", kind.set()));
    }
    d
}

/// One pass: its source put together, DXC, `spirv-val`, the check of its block, its notes. The module's path.
fn compile(
    pass: &Pass,
    dxc: &Path,
    validator: Option<&Path>,
    src: &Path,
    dir: &Path,
) -> Result<(&'static str, PathBuf), String> {
    let name = pass.name;
    let mut text = String::new();
    for (key, value) in pass.defines {
        text.push_str(&format!("#define {key} {value}\n"));
    }
    for file in pass.files {
        let path = src.join(file);
        let body = std::fs::read_to_string(&path)
            .map_err(|e| format!("{name}: {}: {e}", path.display()))?;
        // NIS's main file includes its scaler: put in its place, as `crate::sharpen` does for D3DCompile.
        let body = if file.ends_with("NIS_Main.hlsl") {
            let scaler = src.join("nis/NIS_Scaler.h");
            let scaler = std::fs::read_to_string(&scaler)
                .map_err(|e| format!("{name}: {}: {e}", scaler.display()))?;
            body.replacen("#include \"NIS_Scaler.h\"", &scaler, 1)
        } else {
            body
        };
        text.push_str(&body);
        text.push('\n');
    }
    let source = dir.join(format!("{name}.hlsl"));
    let compiled = dir.join(format!("{name}.dxc.spv"));
    std::fs::write(&source, &text).map_err(|e| format!("{name}: {}: {e}", source.display()))?;
    let profile = match pass.stage {
        Stage::Compute => "cs_6_6",
        Stage::Vertex => "vs_6_6",
        Stage::Pixel => "ps_6_6",
        Stage::Mesh | Stage::Geometry => {
            return Err(format!(
                "{name}: no pass of ours is a {:?} shader",
                pass.stage
            ));
        }
    };
    let mut cmd = Command::new(dxc);
    cmd.args(["-spirv", "-T", profile, "-E", pass.entry])
        // The host makes pipelines of modules whose one entry point is named `main` (larp-vk's `pso::entry_stage`).
        .arg("-fspv-entrypoint-name=main")
        // The host runs on Vulkan 1.3 (larp-vk's `caps`).
        .arg("-fspv-target-env=vulkan1.3")
        // HLSL 2021: templates (vk::BufferPointer, vk::RawBufferLoad) and the header's member functions.
        .args(["-HV", "2021"])
        // Views of any format are written and read through one heap array a type: a storage image or texel buffer
        // without a `vk::image_format` is `Unknown`, which the host's shaderStorageImageRead/WriteWithoutFormat take.
        .arg("-fspv-use-unknown-image-format");
    if pass.stage == Stage::Pixel {
        // SV_Position.w as D3D12 gives it (w, where Vulkan's FragCoord.w is 1/w).
        cmd.arg("-fvk-use-dx-position-w");
    }
    for define in layout_defines(pass.stage) {
        cmd.arg("-D").arg(define);
    }
    cmd.arg(&source).arg("-Fo").arg(&compiled);
    let output = cmd
        .output()
        .map_err(|e| format!("{name}: {} did not run: {e}", dxc.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{name}: {} {}",
            String::from_utf8_lossy(&output.stderr).trim(),
            String::from_utf8_lossy(&output.stdout).trim()
        ));
    }
    if let Some(val) = validator {
        let output = Command::new(val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&compiled)
            .output()
            .map_err(|e| format!("{name}: {} did not run: {e}", val.display()))?;
        if !output.status.success() {
            return Err(format!(
                "{name}: spirv-val: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
    }
    let bytes =
        std::fs::read(&compiled).map_err(|e| format!("{name}: {}: {e}", compiled.display()))?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let args: Vec<Arg> = pass.args.iter().map(|(a, _)| *a).collect();
    let block = larp_bind::block(pass.stage, &args);
    if block.indirect {
        // The header reads its block from the push constants only.
        return Err(format!(
            "{name}: a block of {} bytes, past the stage's share of the push constants",
            block.size
        ));
    }
    check_block(&words, pass, &block).map_err(|e| format!("{name}: {e}"))?;
    let notes = Notes {
        block: Some((block.size, block.indirect)),
        static_samplers: pass.samplers,
        ..Notes::default()
    };
    let words = with_notes(&words, &notes.strings());
    let module = dir.join(format!("{name}.spv"));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&module, bytes).map_err(|e| format!("{name}: {}: {e}", module.display()))?;
    Ok((name, module))
}

// ---------------------------------------------------------------------------------------------------------------------
// The module, read.

/// The instructions of a module after its header, as word slices.
fn instructions(words: &[u32]) -> Result<Vec<&[u32]>, String> {
    if words.len() < 5 || words[0] != larp_bind::SPIRV_MAGIC {
        return Err("not a SPIR-V module".to_owned());
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err("an instruction runs past the module's end".to_owned());
        }
        out.push(&words[at..at + n]);
        at += n;
    }
    Ok(out)
}

/// A literal string's text, from the words that hold it.
fn string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The `notes` put into a module as `OpModuleProcessed`, where the logical layout has them: after the debug names,
/// before the first annotation (the SPIR-V specification, 2.4 "Logical Layout of a Module", item 7).
fn with_notes(words: &[u32], notes: &[String]) -> Vec<u32> {
    let mut at = 5;
    while at < words.len() {
        let op = words[at] & 0xffff;
        // Capabilities, extensions, imports, the memory model, entry points, execution modes, debug strings and
        // names, and notes already there.
        if !matches!(op, 2..=7 | 10 | 11 | 14..=17 | 330 | 331) {
            break;
        }
        at += (words[at] >> 16) as usize;
    }
    let mut out = words[..at].to_vec();
    for note in notes {
        out.extend(larp_bind::processed_instruction(note));
    }
    out.extend_from_slice(&words[at..]);
    out
}

/// A type as the module declares it, as far as the check of a block needs.
enum Type {
    /// Its bytes.
    Scalar(u32),
    /// Its component's type and their number.
    Vector(u32, u32),
    /// Its members' types.
    Struct(Vec<u32>),
}

/// That the module reads its block where larp-bind lays it out: the push constant block at the stage's offset, each
/// root argument's first member at the argument's offset, an address as one 64-bit member, a table's index as 32 bits,
/// and each member of root constants where D3D12 packs it in the constant buffer the D3D12 host reads them as. A
/// module that reads no root argument (a vertex stage of ours) has no block, which is right whatever its stage sees.
fn check_block(words: &[u32], pass: &Pass, block: &larp_bind::Block) -> Result<(), String> {
    use std::collections::HashMap;
    let mut types: HashMap<u32, Type> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut names: HashMap<(u32, u32), String> = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut push = Vec::new();
    for i in instructions(words)? {
        match i[0] & 0xffff {
            // OpMemberName %type member "name"
            6 => {
                names.insert((i[1], i[2]), string(&i[3..]));
            }
            // OpTypeInt / OpTypeFloat %id width
            21 | 22 => {
                types.insert(i[1], Type::Scalar(i[2] / 8));
            }
            // OpTypeVector %id %component count
            23 => {
                types.insert(i[1], Type::Vector(i[2], i[3]));
            }
            // OpTypeStruct %id members...
            30 => {
                types.insert(i[1], Type::Struct(i[2..].to_vec()));
            }
            // OpTypePointer %id class %type
            32 => {
                pointers.insert(i[1], i[3]);
            }
            // OpMemberDecorate %type member Offset n
            72 if i[3] == 35 => {
                offsets.insert((i[1], i[2]), i[4]);
            }
            // OpVariable %pointer %id PushConstant
            59 if i[3] == 9 => push.push(i[1]),
            _ => {}
        }
    }
    let Some(&pointer) = push.first() else {
        return Ok(());
    };
    if push.len() > 1 {
        return Err("more than one block of push constants".to_owned());
    }
    let size_of = |t: u32| -> Option<u32> {
        match types.get(&t)? {
            Type::Scalar(s) => Some(*s),
            Type::Vector(c, n) => match types.get(c)? {
                Type::Scalar(s) => Some(s * n),
                _ => None,
            },
            Type::Struct(_) => None,
        }
    };
    let root = *pointers
        .get(&pointer)
        .ok_or("the push constant block's type is not declared")?;
    let Some(Type::Struct(root_members)) = types.get(&root) else {
        return Err("the push constant block is not a structure".to_owned());
    };
    let args_type = *root_members
        .first()
        .ok_or("the push constant block is empty")?;
    let at = offsets.get(&(root, 0)).copied().unwrap_or(0);
    if at != block.push_offset {
        return Err(format!(
            "the block lies at {at} in the push constants; larp-bind puts this stage's at {}",
            block.push_offset
        ));
    }
    let Some(Type::Struct(members)) = types.get(&args_type) else {
        return Err("the block's arguments are not a structure".to_owned());
    };
    let member = |index: usize| -> (String, u32, u32) {
        let i = index as u32;
        let name = names.get(&(args_type, i)).cloned().unwrap_or_default();
        (
            name,
            offsets.get(&(args_type, i)).copied().unwrap_or(u32::MAX),
            members[index],
        )
    };
    let mut index = 0;
    for (n, ((arg, first), &offset)) in pass.args.iter().zip(&block.offsets).enumerate() {
        if index >= members.len() {
            return Err(format!(
                "no member of the block for root argument {n} ({first})"
            ));
        }
        let (name, at, ty) = member(index);
        if name != *first || at != offset {
            return Err(format!(
                "root argument {n} ({first}) lies at {offset}: the block has `{name}` at {at} there"
            ));
        }
        match arg {
            Arg::Address => {
                let one_address = matches!(types.get(&ty), Some(Type::Struct(m)) if m.len() == 1 && size_of(m[0]) == Some(8));
                if !one_address {
                    return Err(format!("root argument {n} ({first}) is no 64-bit address"));
                }
                index += 1;
            }
            Arg::Table => {
                if size_of(ty) != Some(4) {
                    return Err(format!("root argument {n} ({first}) is no 32-bit index"));
                }
                index += 1;
            }
            Arg::Constants(dwords) => {
                // D3D12's packing of a constant buffer: members in order, one that would cross a 16-byte row starts
                // the next.
                let next = pass.args.get(n + 1).map(|(_, f)| *f);
                let mut d3d = 0u32;
                loop {
                    let (name, at, ty) = member(index);
                    let size = size_of(ty).ok_or_else(|| {
                        format!("the root constant `{name}` is no scalar or vector")
                    })?;
                    if d3d % 16 + size > 16 {
                        d3d = d3d.next_multiple_of(16);
                    }
                    if at != offset + d3d {
                        return Err(format!(
                            "the root constant `{name}` lies at {at}; D3D12 reads it at {}",
                            offset + d3d
                        ));
                    }
                    d3d += size;
                    index += 1;
                    if index == members.len() || next.is_some_and(|f| member(index).0 == f) {
                        break;
                    }
                }
                if d3d > dwords * 4 {
                    return Err(format!(
                        "root argument {n} ({first}): {d3d} bytes of members in {dwords} dwords"
                    ));
                }
            }
        }
    }
    if index != members.len() {
        return Err(format!(
            "the block has {} members past its root arguments",
            members.len() - index
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// The Rust that embeds them.

fn generated(outcome: &Outcome) -> String {
    let mut out = String::from(
        "// Generated by larp-gpu's build.rs: the SPIR-V of the layer's own passes (crate::shaders).\n",
    );
    match outcome {
        Outcome::Built { compiler, modules } => {
            out.push_str(&format!(
                "pub(crate) const BUILT: Built = Built::Yes({compiler:?});\n"
            ));
            out.push_str("pub(crate) static MODULES: &[(&str, &[u8])] = &[\n");
            for (name, path) in modules {
                out.push_str(&format!(
                    "    ({name:?}, include_bytes!({:?})),\n",
                    path.display().to_string()
                ));
            }
            out.push_str("];\n");
        }
        Outcome::NoCompiler(why) => {
            out.push_str(&format!(
                "pub(crate) const BUILT: Built = Built::NoCompiler({why:?});\n"
            ));
            out.push_str("pub(crate) static MODULES: &[(&str, &[u8])] = &[];\n");
        }
        Outcome::Failed(why) => {
            out.push_str(&format!(
                "pub(crate) const BUILT: Built = Built::Failed({why:?});\n"
            ));
            out.push_str("pub(crate) static MODULES: &[(&str, &[u8])] = &[];\n");
        }
    }
    out
}
