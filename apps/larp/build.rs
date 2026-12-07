//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads;
//! `-Qstrip_debug` defensively ensures no debug container section is emitted
//! (without `-Zi`/`-Zs`, current SDK 10.0.26100 emits none, keeping `.dxil`
//! outputs byte-for-byte identical).
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.
//!
//! The same sources are compiled for the Vulkan host too, into
//! `<16 hex>.<stage>.spv` beside each `.dxil` (and in `heap-2097152/`), by
//! [`spirv_replacements`]: SPIR-V laid out as `larp-bind` says, with
//! `LARP_VULKAN` defined (`shaders/replace/larp_bindings.hlsli`). That
//! needs DXC's SPIR-V back end, which the Windows Kits' dxc has not: the
//! Vulkan SDK's (`VULKAN_SDK`), else a `dxc` on the path that has it. A build
//! without one writes no SPIR-V and does everything else as before; a
//! replacement it fails to compile or to check fails the build.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

/// A replacement's SPIR-V read and laid out: shared with the loader, which
/// checks it at run time (`crates/larp-gpu/src/shader_replace.rs`).
#[path = "../../crates/larp-gpu/src/shader_replace/spirv.rs"]
mod spirv;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    replacements();
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    heap_size: Option<u32>,
    opt_flag: &str,
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut command = Command::new(dxc);
    command.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt_flag, "-Qstrip_reflect", "-Qstrip_debug"]);
    if let Some(size) = heap_size {
        // No -validator-version pin: dxc 1.8 (the current Windows SDK) rejects
        // 1.9, and the DXIL it emits is what every existing replacement uses.
        command.arg(format!("-DLARP_VIEW_HEAP_SIZE={size}u"));
    }
    let run = command
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn parallel_jobs() -> usize {
    if let Ok(val) = std::env::var("LARP_DXC_JOBS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism().map_or(2, |n| n.get().min(4))
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=LARP_DXC_JOBS");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<(&Path, PathBuf, &'static str, Option<u32>, &'static str)> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let uses_layout = source.lines().any(|line| line.trim() == "#include \"view_heap_layout.hlsli\"");
        let needs_nvidia_od = name == "191ecaed66eea3b1.compute";
        let variants: Vec<(PathBuf, Option<u32>, &str)> = [
            (out.clone(), uses_layout.then_some(1_000_000), "-O3"),
        ]
        .into_iter()
        .chain(uses_layout.then(|| (out.join("heap-2097152"), Some(2_097_152), "-O3")))
        .chain(needs_nvidia_od.then(|| (out.join("nvidia-od"), uses_layout.then_some(1_000_000), "-Od")))
        .chain((needs_nvidia_od && uses_layout).then(|| {
            (out.join("nvidia-od").join("heap-2097152"), Some(2_097_152), "-Od")
        }))
        .collect();
        for (dir, heap_size, opt_flag) in variants {
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let to = dir.join(format!("{name}.dxil"));
            if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                continue;
            }
            jobs.push((path.as_path(), to, profile, heap_size, opt_flag));
        }
    }
    if !jobs.is_empty() {
        let compiler = dxc();
        // Keep large compute shaders (e.g. >150 KiB such as 191ecaed66eea3b1)
        // serialized so peak compiler RAM never stacks across parallel workers (#249).
        const HEAVY_SHADER_BYTES: u64 = 150 * 1024;
        let (serial_jobs, parallel_jobs_list): (Vec<_>, Vec<_>) = jobs
            .into_iter()
            .partition(|(from, _, _, _, _)| std::fs::metadata(from).is_ok_and(|m| m.len() > HEAVY_SHADER_BYTES));
        for (from, to, profile, heap_size, opt_flag) in serial_jobs {
            if let Err(e) = compile(&compiler, from, &to, profile, heap_size, opt_flag) {
                failed.push(e);
            }
        }
        if !parallel_jobs_list.is_empty() {
            let workers = parallel_jobs().min(parallel_jobs_list.len());
            let next = AtomicUsize::new(0);
            let compile_failed = Mutex::new(Vec::new());
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(from, ref to, profile, heap_size, opt_flag)) = parallel_jobs_list.get(index) else {
                                break;
                            };
                            if let Err(e) = compile(&compiler, from, to, profile, heap_size, opt_flag) {
                                compile_failed.lock().unwrap().push((index, e));
                            }
                        }
                    });
                }
            });
            let mut compile_failed = compile_failed.into_inner().unwrap();
            compile_failed.sort_by_key(|(index, _)| *index);
            failed.extend(compile_failed.into_iter().map(|(_, e)| e));
        }
    }
    failed.extend(spirv_replacements(&files, &sources, &out, include));
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}

// ---------------------------------------------------------------------------------------------------------------------
// The replacements for the Vulkan host.

/// The descriptor set DXC is told to put the view heap's arrays at
/// (`-fvk-bind-resource-heap`): one past larp-bind's last, so that no
/// variable of the module is there by any other way. [`spirv::place_heaps`]
/// moves each array to its kind's set.
const HEAP_MARKER: u32 = larp_bind::SET_COUNT;

/// The tool `name` (`dxc`, `spirv-val`): in the SDK `VULKAN_SDK` names, else
/// on the path (as larp-gpu's build finds them for the layer's own passes).
fn vulkan_tool(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let sdk = std::env::var_os("VULKAN_SDK").map(PathBuf::from);
    let in_sdk = sdk.iter().flat_map(|sdk| [sdk.join("Bin").join(&file), sdk.join("bin").join(&file)]);
    let on_path = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).map(|dir| dir.join(&file)).collect::<Vec<_>>())
        .unwrap_or_default();
    in_sdk.chain(on_path).find(|p| p.is_file())
}

/// The stage of larp-bind a target profile is for.
fn bind_stage(profile: &str) -> larp_bind::Stage {
    match &profile[..2] {
        "ps" => larp_bind::Stage::Pixel,
        "vs" => larp_bind::Stage::Vertex,
        "ms" => larp_bind::Stage::Mesh,
        _ => larp_bind::Stage::Compute,
    }
}

/// dxc's options for a replacement's SPIR-V, each for a reason:
/// - `-spirv -fspv-target-env=vulkan1.3`: the host runs on Vulkan 1.3
///   (larp-vk's `caps`), and takes SPIR-V 1.6;
/// - `-HV 2021 -O3`: as the DXIL (templates in the header; dxc's default
///   level, stated);
/// - `-fspv-use-unknown-image-format`: views of any format are read and
///   written through one heap array a type, so a storage image or texel
///   buffer has no format (the host's `shaderStorageImageRead/WriteWithoutFormat`);
///   the atomics' R32ui arrays say theirs (`LARP_HEAP_R32UI`);
/// - `-fvk-bind-resource-heap` at [`HEAP_MARKER`] (moved to the kinds' sets
///   after), `-fvk-bind-sampler-heap` at larp-bind's sampler heap;
/// - `-fvk-use-dx-position-w` for a pixel stage: `SV_Position.w` as D3D12
///   gives it (Vulkan's `FragCoord.w` is its reciprocal);
/// - the layout's numbers from larp-bind as definitions the header reads.
fn spirv_args(profile: &str, heap_size: Option<u32>) -> Vec<String> {
    let stage = bind_stage(profile);
    let mut a: Vec<String> = ["-nologo", "-spirv", "-T", profile, "-E", "main", "-HV", "2021", "-O3"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    a.push("-fspv-target-env=vulkan1.3".to_owned());
    a.push("-fspv-use-unknown-image-format".to_owned());
    a.extend(["-fvk-bind-resource-heap".to_owned(), "0".to_owned(), HEAP_MARKER.to_string()]);
    a.extend([
        "-fvk-bind-sampler-heap".to_owned(),
        larp_bind::HEAP_BINDING.to_string(),
        larp_bind::SAMPLER_SET.to_string(),
    ]);
    if stage == larp_bind::Stage::Pixel {
        a.push("-fvk-use-dx-position-w".to_owned());
    }
    a.push("-DLARP_VULKAN=1".to_owned());
    a.push(format!("-DLARP_SAMPLER_SET={}", stage.static_sampler_set()));
    a.push(format!("-DLARP_HEAP_BINDING={}", larp_bind::HEAP_BINDING));
    a.push(format!("-DLARP_SET_STORAGE_IMAGE={}", larp_bind::HeapKind::StorageImage.set()));
    if let Some(size) = heap_size {
        a.push(format!("-DLARP_VIEW_HEAP_SIZE={size}u"));
    }
    a
}

/// The wave size a source asks for (`[WaveSize(n)]` outside its comments):
/// the code depends on the lane layout, so the host must run it in waves of
/// that many lanes (`larp_bind::Notes::wave`). DXC's SPIR-V back end drops
/// the attribute ("Wave size is not supported by Vulkan SPIR-V").
fn wave_size(source: &str) -> Option<u32> {
    let mut text = String::with_capacity(source.len());
    let mut rest = source;
    while !rest.is_empty() {
        let line = rest.find("//");
        let block = rest.find("/*");
        match (line, block) {
            (Some(l), b) if b.is_none_or(|b| l < b) => {
                text.push_str(&rest[..l]);
                rest = rest[l..].find('\n').map_or("", |e| &rest[l + e..]);
            }
            (_, Some(b)) => {
                text.push_str(&rest[..b]);
                rest = rest[b + 2..].find("*/").map_or("", |e| &rest[b + 2 + e + 2..]);
            }
            _ => {
                text.push_str(rest);
                rest = "";
            }
        }
    }
    let at = text.find("[WaveSize(")?;
    let digits: String = text[at + 10..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether `dxc` compiles what the replacements need for the Vulkan host
/// (its SPIR-V back end, `vk::BufferPointer` and inline SPIR-V: DXC 1.8.2505
/// or later); why not where it does not.
fn probe(dxc: &Path, sources: &Path) -> Result<(), String> {
    let dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR")).join("spirv-probe");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let source = dir.join("probe.compute.hlsl");
    let text = "#include \"larp_bindings.hlsli\"\n\
        #define BINDINGS(X) X(SRV, ByteAddressBuffer, b, 253) X(UAV, RWByteAddressBuffer, c, 252) \
        X(STRUCTURE, RaytracingAccelerationStructure, s, 248) X(USER, UserData, uint4, ud, 1)\n\
        LARP_BINDINGS(BINDINGS)\n\
        [numthreads(1, 1, 1)] void main() { RayQuery<RAY_FLAG_NONE> q; RayDesc r; r.Origin = 0; \
        r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 1; q.TraceRayInline(s, 0, 0xff, r); q.Proceed(); \
        c.InterlockedAdd(0, b.Load(ud[0].x) + q.CommittedStatus()); }\n";
    std::fs::write(&source, text).map_err(|e| format!("{}: {e}", source.display()))?;
    let run = Command::new(dxc)
        .args(spirv_args("cs_6_6", None))
        .arg("-I")
        .arg(sources)
        .arg(&source)
        .arg("-Fo")
        .arg(dir.join("probe.spv"))
        .output()
        .map_err(|e| format!("{} did not start: {e}", dxc.display()))?;
    if !run.status.success() {
        let why = String::from_utf8_lossy(&run.stderr);
        return Err(why.lines().find(|l| l.contains("error")).unwrap_or(why.trim()).to_owned());
    }
    Ok(())
}

/// One replacement compiled for the Vulkan host: DXC, the heap's arrays
/// moved to their kinds' sets, the block's members checked to be root
/// arguments by name, the notes the host reads (`larp_bind::Notes`: the
/// wave size, the immediate samplers; the block's size is the loader's,
/// which lays the block out), `spirv-val` where there is one; written
/// beside `to` and renamed, as the DXIL.
fn compile_spirv(
    dxc: &Path,
    validator: Option<&Path>,
    from: &Path,
    to: &Path,
    profile: &str,
    heap_size: Option<u32>,
) -> Result<(), String> {
    let name = from.display();
    let compiled = to.with_extension("dxc.part");
    let run = Command::new(dxc)
        .args(spirv_args(profile, heap_size))
        .arg(from)
        .arg("-Fo")
        .arg(&compiled)
        .output()
        .map_err(|e| format!("{} did not start: {e}", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{name} (SPIR-V):\n{}", String::from_utf8_lossy(&run.stderr)));
    }
    let bytes = std::fs::read(&compiled).map_err(|e| format!("{}: {e}", compiled.display()))?;
    let _ = std::fs::remove_file(&compiled);
    let words = spirv::words(&bytes).ok_or_else(|| format!("{name}: dxc wrote no SPIR-V module"))?;
    let words = spirv::place_heaps(&words, HEAP_MARKER).map_err(|e| format!("{name} (SPIR-V): {e}"))?;
    let module = spirv::read(&words).map_err(|e| format!("{name} (SPIR-V): {e}"))?;
    let stage = bind_stage(profile);
    if let Some(m) = module.members.iter().find(|m| spirv::member_register(&m.name).is_none()) {
        return Err(format!(
            "{name} (SPIR-V): its push constant block has `{}`, which names no root argument (larp_bindings.hlsli)",
            m.name
        ));
    }
    let static_set = stage.static_sampler_set();
    let samplers = module
        .descriptors
        .iter()
        .filter(|d| d.set == static_set)
        .map(|d| d.binding + 1)
        .max()
        .unwrap_or(0);
    let source = std::fs::read_to_string(from).map_err(|e| format!("{name}: {e}"))?;
    let notes = larp_bind::Notes { wave: wave_size(&source), static_samplers: samplers, ..larp_bind::Notes::default() };
    let words = spirv::with_notes(&words, &notes).map_err(|e| format!("{name} (SPIR-V): {e}"))?;
    let part = to.with_extension("spv.part");
    std::fs::write(&part, spirv::bytes(&words)).map_err(|e| format!("{}: {e}", part.display()))?;
    if let Some(val) = validator {
        let run = Command::new(val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&part)
            .output()
            .map_err(|e| format!("{} did not start: {e}", val.display()))?;
        if !run.status.success() {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{name} (SPIR-V): spirv-val: {}", String::from_utf8_lossy(&run.stderr).trim()));
        }
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// Every replacement compiled for the Vulkan host where it is missing or
/// older than its source or an include, as the DXIL: `<name>.spv` beside
/// `<name>.dxil`, in the folder and in `heap-2097152/` (not `nvidia-od/`, a
/// D3D12 driver's workaround). Without a DXC that can, nothing is compiled,
/// and a `.spv` older than its source is removed rather than left to be
/// taken for the source's. The failures.
fn spirv_replacements(files: &[PathBuf], sources: &Path, out: &Path, include: Option<SystemTime>) -> Vec<String> {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");
    let mut jobs: Vec<(&Path, PathBuf, &'static str, Option<u32>)> = Vec::new();
    for path in files {
        let (Some(name), Some("hlsl")) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        let Some(profile) = profile(name) else { continue };
        let source = std::fs::read_to_string(path).unwrap_or_default();
        let uses_layout = source.lines().any(|line| line.trim() == "#include \"view_heap_layout.hlsli\"");
        let from = modified(path);
        for (dir, heap_size) in std::iter::once((out.to_owned(), uses_layout.then_some(1_000_000)))
            .chain(uses_layout.then(|| (out.join("heap-2097152"), Some(2_097_152))))
        {
            let to = dir.join(format!("{name}.spv"));
            if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                continue;
            }
            jobs.push((path.as_path(), to, profile, heap_size));
        }
    }
    if jobs.is_empty() {
        return Vec::new();
    }
    let dxc = vulkan_tool("dxc");
    let usable = dxc.as_deref().map(|dxc| probe(dxc, sources));
    let dxc = match (dxc, usable) {
        (Some(dxc), Some(Ok(()))) => dxc,
        (found, why) => {
            if let (Some(dxc), Some(Err(why))) = (&found, why) {
                println!(
                    "cargo:warning=no replacement shaders for the Vulkan host: {} cannot compile them ({why}); \
                     the Vulkan SDK's dxc can (VULKAN_SDK)",
                    dxc.display()
                );
            }
            for (_, to, _, _) in &jobs {
                if to.exists() {
                    let _ = std::fs::remove_file(to);
                }
            }
            return Vec::new();
        }
    };
    let validator = vulkan_tool("spirv-val");
    let workers = parallel_jobs().min(jobs.len());
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some((from, to, profile, heap_size)) = jobs.get(index) else {
                        break;
                    };
                    if let Some(dir) = to.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    if let Err(e) = compile_spirv(&dxc, validator.as_deref(), from, to, profile, *heap_size) {
                        failed.lock().unwrap().push((index, e));
                    }
                }
            });
        }
    });
    let mut failed = failed.into_inner().unwrap();
    failed.sort_by_key(|(index, _)| *index);
    failed.into_iter().map(|(_, e)| e).collect()
}
