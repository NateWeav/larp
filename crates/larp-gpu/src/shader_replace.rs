//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `LARP_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace` in the executable's
//! folder (a distribution's layout), then the build tree's
//! `target\shader-replace`, where the build compiles the replacements
//! ([`candidates`] lists them). The folder taken is logged, with any other set
//! that exists beside it, so a package's older shaders shadowing a local build
//! are visible instead of inferred (#2918).
//! `larp run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place, as does one whose program uses
//! native 16-bit types (`float16_t`, `SFI0`) on a host device without native
//! 16-bit shader operations ([`device_refusal`]).
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]): the
//! interface is made from the console's layout and that file
//! ([`without_translation`]).
//!
//! # On the Vulkan host
//!
//! The folder is read for the code the host takes ([`Code`]): DXIL
//! containers (`.dxil`) on D3D12, SPIR-V modules (`<hash>.<stage>.spv`, the
//! build's beside the containers, from the same sources) on the Vulkan host
//! ([`crate::host::on_vulkan`]); the files of the other are not looked at,
//! and the `.views` and `.interface` files mean the same for both. A SPIR-V
//! replacement binds as `larp-bind` lays the translation's root signature
//! out, and a module has no registers for a root signature to bind late:
//! its block of root arguments is the push constant block whose members
//! are named for the registers they read (`larp_user`, `larp_t<n>`, ...;
//! `shaders/replace/larp_bindings.hlsli`). At the program's first use the
//! loader lays the block out from the interface as the D3D12 host binds
//! registers ([`lay_out`]): each member at its argument's offset in
//! `larp_bind::block` of the translation's root arguments, checked to be
//! one the host declares, of the argument's form (an address, a heap
//! index, the user data within its dwords), a structure exactly where one
//! binds; every descriptor in a set and binding larp-bind lays out for the
//! stage (the heaps by kind, the stage's immediate samplers the
//! translation has); the stage's inputs and outputs among the
//! translation's; and its notes (`larp_bind::Notes`) given the block's
//! size, which the host checks the pipeline layout by. What does not fit
//! is refused by name and the translation runs, as for a container.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, USER_DATA_SPACE,
    USER_GROUP_BASE, UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

mod spirv;

/// The code a folder's replacements are read as: the host's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    /// DXIL containers, `<hash>.<stage>.dxil`, for host D3D12.
    Dxil,
    /// SPIR-V modules laid out by `larp-bind`, `<hash>.<stage>.spv`, for the
    /// Vulkan host.
    Spirv,
}

impl Code {
    /// The host this process runs on ([`crate::host::on_vulkan`]).
    pub fn of_host() -> Self {
        if crate::host::on_vulkan() { Code::Spirv } else { Code::Dxil }
    }

    /// The extension of its files.
    fn extension(self) -> &'static str {
        match self {
            Code::Dxil => "dxil",
            Code::Spirv => "spv",
        }
    }
}

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A compact key for the replacement filename's 16 hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

/// A usable file's code.
enum FileCode {
    Dxil {
        /// The container, its digest set if the file's did not match.
        bytes: Vec<u8>,
        /// Whether the file's digest was wrong (zero: compiled without
        /// validation) and was set.
        digest_set: bool,
        bindings: Vec<Binding>,
        native_16bit: bool,
    },
    Spirv {
        /// The module as the build wrote it (its block laid out when a
        /// program uses it: [`lay_out`]).
        words: Vec<u32>,
        module: spirv::Module,
    },
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    code: FileCode,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
    /// Same program and interface compiled for the 2M-slot descriptor heap.
    wide: Option<Box<File>>,
    /// Sidecar `-Od` build for drivers whose compiler OOMs on the `-O3` binary.
    od: Option<Box<File>>,
    /// Same program compiled with its diagnostic counters (`LARP_RT_COUNTS`,
    /// `rt-counts/`): read, and used in its place, by a diagnostics build only.
    counted: Option<Box<File>>,
}

/// The usable files of the folder, read as `Code`, or why the folder was not read.
type Files = HashMap<(ReplacementHash, &'static str), File>;
static FOLDER: OnceLock<(Code, Result<Files, String>)> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// What the folder [`open`] read holds, taken just before [`read`]: its path
/// and every file of it and of its variant folders, by name and bytes
/// ([`folder_identity`]).
static READ_IDENTITY: OnceLock<[u8; 32]> = OnceLock::new();

/// What identifies the replacements this run uses, for the pipelines' warm
/// manifest (`pipeline::manifest`): whether they are switched off, whether
/// and why the folder was not read, and what it holds ([`READ_IDENTITY`]).
pub(crate) fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&[u8::from(switched_off())]);
    // The hashes `read` leaves to the translated game shaders.
    let native = std::env::var("LARP_NATIVE_SHADERS").unwrap_or_default();
    let mut native: Vec<&str> = native.split_ascii_whitespace().collect();
    native.sort_unstable();
    native.dedup();
    for hash_name in native {
        hash.update(hash_name.as_bytes());
        hash.update(&[0]);
    }
    match FOLDER.get() {
        None => {
            hash.update(b"unopened");
        }
        Some((_, Err(why))) => {
            hash.update(b"unread");
            hash.update(why.as_bytes());
        }
        Some((code, Ok(_))) => {
            // Read as SPIR-V: other files of the folder (DXIL's identity as it was).
            if *code == Code::Spirv {
                hash.update(b"spirv");
            }
            hash.update(b"read");
            hash.update(READ_IDENTITY.get().map_or(&[0u8; 32][..], |id| &id[..]));
        }
    }
    *hash.finalize().as_bytes()
}

/// The folder's path and its files and those of its variant folders
/// ([`attach_variants`]), each by its path in the folder and its bytes, in
/// sorted order; a file that does not read counts by its error's kind.
fn folder_identity(dir: &Path) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    part(dir.as_os_str().as_encoded_bytes());
    for sub in [
        "",
        "heap-2097152",
        "nvidia-od",
        "nvidia-od/heap-2097152",
        "rt-counts",
        "rt-counts/heap-2097152",
    ] {
        let at = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        let Ok(entries) = std::fs::read_dir(&at) else {
            part(format!("{sub}: none").as_bytes());
            continue;
        };
        let mut names: Vec<_> =
            entries.flatten().filter(|e| e.path().is_file()).map(|e| e.file_name()).collect();
        names.sort();
        part(format!("{sub}: {}", names.len()).as_bytes());
        for name in names {
            part(name.as_encoded_bytes());
            match std::fs::read(at.join(&name)) {
                Ok(bytes) => part(&bytes),
                Err(e) => part(format!("unreadable: {:?}", e.kind()).as_bytes()),
            }
        }
    }
    *hash.finalize().as_bytes()
}

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: std::sync::Mutex<Vec<ReplacementHash>> = std::sync::Mutex::new(Vec::new());

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// These portable lighting replacements embed the 1M-slot heap's null
/// and shared-CBV slots. Use the translation on a wider heap unless a
/// replacement compiled for that layout is available.
fn needs_wide_lighting_variant(hash: &str) -> bool {
    matches!(
        hash,
        "0873f80dd84a3c5c"
            | "32ed072b9f845048"
            | "3592426e3e9142d8"
            | "36f04a4ed0ad1d9b"
            | "b58eb3ca6ee46427"
            | "f22a76fcb967ee59"
            | "f607780aa8e502d0"
    )
}

fn entry(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let hash = ReplacementHash::parse(hash)?;
    files().get(&(hash, stage))
}

/// The build of a replacement for the host's view heap. Every 1M-slot build
/// has the portable heap's null, title-end and heap-view slots built in, so on
/// the wide heap (`LARP_VIEW_HEAP=uncapped`) only a `heap-2097152` build is
/// usable: without one the program is the translation's, as on `main`.
fn pick_heap_variant<'a>(hash: &str, stage: &str, file: &'a File) -> Option<&'a File> {
    if larp_shader::emit::view_heap_limit() == (1 << 21) - 1 {
        if file.wide.is_none() {
            let lighting = needs_wide_lighting_variant(hash);
            tracing::debug!(hash, stage, lighting, "shader replacement: no wide-heap build, the translation is used");
        }
        return file.wide.as_deref();
    }
    Some(file)
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    entry(hash, stage).and_then(|f| pick_heap_variant(hash, stage, f))
}

/// Reads the folder, once, for the code of the host this process runs on
/// ([`Code::of_host`]). Called at the start of `larp run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for.
pub fn open() -> Result<(), String> {
    open_for(Code::of_host())
}

/// [`open`] for the code `code`: `larp translate --spirv` reads the SPIR-V
/// replacements whatever the host. An error if the folder was read for the
/// other already.
pub fn open_for(code: Code) -> Result<(), String> {
    let (read_as, files) = FOLDER.get_or_init(|| {
        if switched_off() {
            tracing::info!("shader replacements: off (LARP_SHADER_REPLACE=0), every shader is the translation's");
            return (code, Ok(HashMap::new()));
        }
        (
            code,
            folder().and_then(|dir| {
                // Before the files load: an edit while reading changes this, so it fails closed.
                let _ = READ_IDENTITY.set(folder_identity(&dir));
                read(&dir, code).map(compact)
            }),
        )
    });
    if *read_as != code {
        return Err(format!("the replacement shaders were read as {read_as:?} already, not as {code:?}"));
    }
    files.as_ref().map(|_| ()).map_err(Clone::clone)
}

/// `LARP_SHADER_REPLACE=0` (or `off`): no replacement is read and every
/// shader is the translation's, to tell a fault that goes with a
/// replacement from one that does not without moving the folder.
fn switched_off() -> bool {
    std::env::var("LARP_SHADER_REPLACE").is_ok_and(|v| off_value(&v))
}

/// Whether a `LARP_SHADER_REPLACE` value is an off value: `0`, `off` or
/// `none`, in any case, the spaces and quotes around it left out. (`OFF`
/// was taken for a folder of that name, and `larp run` stopped at the start.)
fn off_value(value: &str) -> bool {
    let value = value.trim().trim_matches('"').trim();
    ["0", "off", "none"].iter().any(|off| value.eq_ignore_ascii_case(off))
}

/// The folder a `LARP_SHADER_REPLACE` value names, the spaces and quotes
/// around it left out as for the other folder variables
/// ([`larp_core::config::env_path_value`]): a cmd line's `set X=<folder> &&
/// ...` keeps the space before `&&`, `set X="<folder>"` keeps the quotes, and
/// the folder with either could not be read, which stopped `larp run` at the
/// start. Nothing left names none (the default folders are looked for, as
/// when it is unset).
fn named_folder(value: &std::ffi::OsStr) -> Option<PathBuf> {
    larp_core::config::env_path_value(value)
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static Files {
    FOLDER.get().and_then(|f| f.1.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

pub(super) fn missing_wide_variants() -> usize {
    FOLDER
        .get()
        .and_then(|(_, folder)| folder.as_ref().ok())
        .map_or(0, |files| files.values().filter(|file| file.wide.is_none()).count())
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set (and not
/// [`switched_off`]), else the
/// first that exists of [`candidates`].
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE").as_deref().and_then(named_folder) {
        return Ok(dir);
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    let taken = first_folder(&looked).ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })?;
    // #2918: a set that lost, or that the search path never reached, was invisible.
    tracing::info!(folder = %taken.display(), "shader replacements: the folder taken");
    let cwd = std::env::current_dir().ok();
    let others = other_sets(&taken, &looked, cwd.as_deref());
    if !others.is_empty() {
        let others: Vec<String> = others.iter().map(|d| d.display().to_string()).collect();
        tracing::info!(
            folders = %others.join(", "),
            "shader replacements: these other sets exist and are not the one taken"
        );
    }
    Ok(taken)
}

/// Whether this run's replacements serve the Vulkan host, asked before the
/// host is chosen ([`crate::host`]'s default by the card): yes with the
/// replacements switched off, or with a folder that holds SPIR-V ones. A
/// folder of DXIL alone (a package made for D3D12) says so by name: on the
/// Vulkan host none of its replacements would apply.
pub(crate) fn serves_vulkan() -> Result<(), String> {
    if switched_off() {
        return Ok(());
    }
    has_spirv(&folder()?)
}

/// [`serves_vulkan`] of the folder `dir`: `Ok` when a file of it is a
/// SPIR-V replacement (`<hash>.<stage>.spv`).
fn has_spirv(dir: &Path) -> Result<(), String> {
    let ext = Code::Spirv.extension();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    if entries.flatten().any(|e| e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case(ext))) {
        Ok(())
    } else {
        Err(format!("{} holds no SPIR-V replacement shaders (.{ext})", dir.display()))
    }
}

/// Where the replacements' folder is looked for, in order, from the
/// executable's folder `at`: beside the executable (a distribution's
/// layout), then the build tree's `target\shader-replace`, which `build.rs`
/// writes: one level up from `target\<profile>\` (a plain `cargo build`,
/// as the README builds) and two levels up from `target\<target>\<profile>\`
/// (a build with `--target`). `build.rs` writes only `target\shader-replace`,
/// so the folder one level up is tried only when it is `target`: under
/// `--target` it is `target\<target>`, and a stale `shader-replace` left
/// there must not win over the real one.
fn candidates(at: &Path) -> Vec<PathBuf> {
    let up = at.parent().filter(|d| d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("target")));
    [Some(at), up, at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace"))
        .collect()
}

/// The first of `looked` that is a folder.
fn first_folder(looked: &[PathBuf]) -> Option<PathBuf> {
    looked.iter().find(|d| d.is_dir()).cloned()
}

/// The sets that exist and are not `taken`: the candidates after it, and the
/// checkout's own build output when the working directory `cwd` is a
/// repository root -- a set a package's layout never searches, which is the
/// one #2918's report was shadowed by. Named in the log only: the folder
/// taken stays [`first_folder`]'s, so a distribution's install is never
/// overridden by whichever checkout the shell happens to be in.
fn other_sets(taken: &Path, looked: &[PathBuf], cwd: Option<&Path>) -> Vec<PathBuf> {
    let mut others: Vec<PathBuf> =
        looked.iter().filter(|dir| dir.as_path() != taken && dir.is_dir()).cloned().collect();
    let built = cwd
        .and_then(checkout_build_output)
        .filter(|built| built != taken && !others.contains(built));
    if let Some(built) = built {
        others.push(built);
    }
    others
}

/// A checkout's own `target\shader-replace`, when `cwd` is the repository root
/// (`Cargo.toml` beside it). `build.rs` writes that folder.
fn checkout_build_output(cwd: &Path) -> Option<PathBuf> {
    let built = cwd.join("target").join("shader-replace");
    (cwd.join("Cargo.toml").is_file() && built.is_dir()).then_some(built)
}

fn read(dir: &Path, code: Code) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    // Profiles can keep the translated game shaders for replacements that
    // are incompatible with their host descriptor layout.
    let native = std::env::var("LARP_NATIVE_SHADERS").unwrap_or_default();
    let native: std::collections::HashSet<_> = native.split_ascii_whitespace().collect();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.retain(|path| {
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        !name.split_once('.').is_some_and(|(hash, _)| native.contains(hash))
    });
    paths.sort();
    // The names as this pass saw them, for the warning below (no second listing).
    let names = file_names(&paths);
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    // The other host's code is not this host's to read or refuse.
    let other = match code {
        Code::Dxil => Code::Spirv,
        Code::Spirv => Code::Dxil,
    };
    let paths = paths.into_iter().filter(|p| !p.extension().is_some_and(|e| e == other.extension()));
    let ext = code.extension();
    for path in paths {
        match load(&path, code) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.{ext} beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.{ext} beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    attach_variants(dir, code, &mut files, &mut refused);
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        // Diagnostics builds only: plain builds never read `rt-counts/`.
        with_counters = files.values().filter(|f| f.counted.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    if let Some(why) = nothing_usable(files.len(), &names, code) {
        tracing::warn!(folder = %dir.display(), "shader replacements: {why}");
    }
    Ok(files)
}

fn load_variant(path: &Path, code: Code, base: &File, label: &str, refused: &mut u64) -> Option<File> {
    if !path.is_file() {
        return None;
    }
    match load(path, code) {
        Ok((_, mut variant)) => {
            variant.views.clone_from(&base.views);
            variant.interface.clone_from(&base.interface);
            variant.heap = base.heap;
            Some(variant)
        }
        Err(why) => {
            *refused += 1;
            tracing::warn!(file = %path.display(), "{label} shader replacement refused: {why}");
            None
        }
    }
}

fn compact(
    files: HashMap<(String, &'static str), File>,
) -> HashMap<(ReplacementHash, &'static str), File> {
    files
        .into_iter()
        .map(|((hash, stage), file)| {
            let hash =
                ReplacementHash::parse(&hash).expect("key() validated the replacement hash");
            ((hash, stage), file)
        })
        .collect()
}

/// A variant inherits the portable file's interface and structure views.
/// Only installed replacements qualify, so removing one also removes its variant.
/// The `-Od` variants are a D3D12 driver's workaround: DXIL only.
fn attach_variants(dir: &Path, code: Code, files: &mut HashMap<(String, &'static str), File>, refused: &mut u64) {
    for file in files.values_mut() {
        let fname = file
            .path
            .file_name()
            .expect("loaded from the folder")
            .to_owned();
        file.wide = load_variant(&dir.join("heap-2097152").join(&fname), code, file, "wide", refused).map(Box::new);
        if code == Code::Dxil
            && let Some(mut od) = load_variant(&dir.join("nvidia-od").join(&fname), code, file, "-Od", refused)
        {
            od.wide = load_variant(
                &dir.join("nvidia-od").join("heap-2097152").join(&fname),
                code,
                file,
                "-Od wide",
                refused,
            )
            .map(Box::new);
            file.od = Some(Box::new(od));
        }
        // The counters only a diagnostics build reads (`crate::rt`, positions):
        // a plain build leaves the folder alone.
        if cfg!(feature = "diagnostics")
            && let Some(mut counted) =
                load_variant(&dir.join("rt-counts").join(&fname), code, file, "counters", refused)
        {
            counted.wide =
                load_variant(&dir.join("rt-counts").join("heap-2097152").join(&fname), code, file, "counters wide", refused)
                    .map(Box::new);
            file.counted = Some(Box::new(counted));
        }
    }
}

/// The file names of `paths` (those that are not valid Unicode left out).
fn file_names(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().filter_map(|p| p.file_name()?.to_str().map(str::to_owned)).collect()
}

/// Whether `name` is an HLSL source, by its extension in any case.
fn is_hlsl(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
}

/// Why a folder that gave no usable replacement deserves a warning: every
/// program then runs as translated, and the ray tracing programs among them
/// (the distant shadow traces, the shadow rays, the VBuffer trace) walk the
/// console's own structures, which nothing builds under host ray tracing, so
/// their effects silently miss (`rt::walks_unbuilt`). The usual cause is
/// naming the HLSL sources (`shaders\replace`) in place of the compiled
/// folder the build writes (`target\shader-replace`). `None` when something
/// is usable.
fn nothing_usable(usable: usize, names: &[String], code: Code) -> Option<String> {
    if usable > 0 {
        return None;
    }
    let sources = names.iter().filter(|n| is_hlsl(n)).count();
    let ext = code.extension();
    Some(if sources > 0 {
        format!(
            "no usable replacement: the folder holds {sources} HLSL sources (.hlsl), not compiled .{ext} files; \
             name the compiled folder the build writes (target\\shader-replace, or bin\\shader-replace in the \
             package). Without them ray traced shadows and reflections are missing"
        )
    } else {
        "no usable replacement in the folder: every program runs as translated, and ray traced shadows and \
         reflections are missing (LARP_SHADER_REPLACE=0 is the way to run without them on purpose)"
            .to_owned()
    })
}

#[cfg(test)]
#[test]
fn a_folder_of_sources_or_of_nothing_is_warned_about_and_a_usable_one_is_not() {
    let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    let sources = names(&["002e93a6cc2aa355.compute.hlsl", "002e93a6cc2aa355.compute.views"]);
    assert!(nothing_usable(0, &sources, Code::Dxil).is_some_and(|w| w.contains("1 HLSL sources") && w.contains("target\\shader-replace")));
    assert!(nothing_usable(0, &names(&[]), Code::Dxil).is_some_and(|w| w.contains("no usable replacement in the folder")));
    assert_eq!(nothing_usable(85, &sources, Code::Dxil), None);
    // Any case of the extension.
    assert!(nothing_usable(0, &names(&["002E93A6CC2AA355.COMPUTE.HLSL"]), Code::Dxil).is_some_and(|w| w.contains("1 HLSL sources")));
    assert!(nothing_usable(0, &sources, Code::Spirv).is_some_and(|w| w.contains("compiled .spv files")));
}

#[cfg(test)]
#[test]
fn a_folder_of_hlsl_sources_reads_as_nothing_usable_and_its_names_give_the_hint() {
    let dir = std::env::temp_dir().join(format!("larp-shader-replace-sources-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["002e93a6cc2aa355.compute.hlsl", "02737aba304c298a.compute.HLSL", "002e93a6cc2aa355.compute.views"] {
        std::fs::write(dir.join(name), b"// source, not a container").unwrap();
    }
    let files = read(&dir, Code::Dxil).expect("a readable folder");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    let warning = nothing_usable(files.len(), &file_names(&paths), Code::Dxil);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(files.is_empty());
    assert!(warning.is_some_and(|w| w.contains("2 HLSL sources") && w.contains("target\\shader-replace")));
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| ReplacementHash::parse(hash).is_some())
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path, code: Code) -> Result<((String, &'static str), File), String> {
    match code {
        Code::Dxil => load_dxil(path),
        Code::Spirv => load_spirv(path),
    }
}

/// A SPIR-V module of the folder ([`load`]): one entry point, `main`, of the stage its name says, at most one
/// block of push constants whose members all name a root argument (`spirv::member_register`).
fn load_spirv(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".spv") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.spv (or .views, a declaration)".to_owned()
        );
    };
    let bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let words = spirv::words(&bytes).ok_or("not a SPIR-V module")?;
    let module = spirv::read(&words).map_err(|e| format!("its module does not parse ({e})"))?;
    if module.entries != ["main"] {
        return Err(format!("entry points {:?}; a replacement has one, `main`", module.entries));
    }
    if module.stage != Some(bind_stage_of_kind(kind)) {
        return Err(format!("a {:?} module, named {stage}", module.stage));
    }
    if module.blocks > 1 {
        return Err(format!("{} blocks of push constants; a stage has one", module.blocks));
    }
    if let Some(m) = module.members.iter().find(|m| spirv::member_register(&m.name).is_none()) {
        return Err(format!(
            "its push constant block has `{}`, which names no root argument (shaders/replace/larp_bindings.hlsli)",
            m.name
        ));
    }
    let file = File {
        path: path.to_owned(),
        code: FileCode::Spirv { words, module },
        views: Vec::new(),
        heap: false,
        interface: None,
        wide: None,
        od: None,
        counted: None,
    };
    Ok(((hash, stage), file))
}

/// larp-bind's stage of a replacement's stage.
fn bind_stage_of_kind(kind: ShaderKind) -> larp_bind::Stage {
    match kind {
        ShaderKind::Vertex => larp_bind::Stage::Vertex,
        ShaderKind::Pixel => larp_bind::Stage::Pixel,
        ShaderKind::Mesh => larp_bind::Stage::Mesh,
        _ => larp_bind::Stage::Compute,
    }
}

/// larp-bind's stage of a translated program's.
fn bind_stage(stage: HwStage) -> Option<larp_bind::Stage> {
    match stage {
        HwStage::Vs => Some(larp_bind::Stage::Vertex),
        HwStage::Ps => Some(larp_bind::Stage::Pixel),
        HwStage::Cs => Some(larp_bind::Stage::Compute),
        HwStage::Ms => Some(larp_bind::Stage::Mesh),
        _ => None,
    }
}

/// A DXIL container of the folder ([`load`]).
fn load_dxil(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let native_16bit = uses_native_16bit(&c);
    let digest = larp_shader::emit::container_digest(&bytes);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        code: FileCode::Dxil { bytes, digest_set, bindings, native_16bit },
        views: Vec::new(),
        heap: false,
        interface: None,
        wide: None,
        od: None,
        counted: None,
    };
    Ok(((hash, stage), file))
}

/// `SFI0`'s feature bit for native 16-bit (low precision) types, which dxc
/// sets for a program compiled with `-enable-16bit-types` that uses them
/// (`float16_t`, `uint16_t`).
const SFI0_NATIVE_LOW_PRECISION: u64 = 1 << 18;

/// Whether the container's program uses native 16-bit types (its `SFI0`
/// feature bits), which only a device with native 16-bit shader operations
/// runs.
fn uses_native_16bit(c: &Container) -> bool {
    c.part(FourCC::SFI0)
        .and_then(|p| p.data.get(..8))
        .is_some_and(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) & SFI0_NATIVE_LOW_PRECISION != 0)
}

/// Why a replacement cannot run on the host device, if it cannot: its
/// program uses native 16-bit types (`uses`) and the device reports no
/// native 16-bit shader operations (`device`, `crate::host::native_16bit_ops`).
/// An unknown answer (no host device yet, as offline, or a failed query)
/// refuses nothing: the pipeline's creation is then the test.
fn device_refusal(uses: bool, device: Option<bool>) -> Option<&'static str> {
    (uses && device == Some(false)).then_some(
        "it uses native 16-bit types (float16_t) and the host device has no native 16-bit shader operations",
    )
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a replacement binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    match &file.code {
        FileCode::Dxil { bindings, .. } => bindings.iter().any(|b| {
            b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(crate::rt::SLOT_POOL))
        }),
        FileCode::Spirv { module, .. } => {
            module.members.iter().any(|m| spirv::member_register(&m.name) == Some(Some(('u', crate::rt::SLOT_POOL))))
        }
    }
}

fn reads_shifts(file: &File) -> bool {
    match &file.code {
        FileCode::Dxil { bindings, .. } => bindings.iter().any(|b| {
            b.kind == 4 && !b.structure && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(SLOT_SHIFTS))
        }),
        FileCode::Spirv { module, .. } => {
            module.members.iter().any(|m| spirv::member_register(&m.name) == Some(Some(('t', SLOT_SHIFTS))))
        }
    }
}

/// Replacement `words` (its module `m`) laid out for a program whose interface is `with` (the translation's, with
/// the declared structure views): its block's members placed where `larp_bind::block` puts the root arguments they
/// name, after checking each is one `with` declares and of its argument's form; its descriptors checked to lie
/// where larp-bind lays them out for the stage; its inputs and outputs checked to be the translation's
/// (`translation`, the translation's own module, where there is one); its notes given the block. Why not, where it
/// does not fit.
fn lay_out(
    words: &[u32],
    m: &spirv::Module,
    with: &HostShader,
    translation: Option<&[u32]>,
) -> Result<Vec<u32>, String> {
    let stage = bind_stage(with.stage).ok_or_else(|| format!("a {:?} program has no replacement", with.stage))?;
    if m.stage != Some(stage) {
        return Err(format!("a {:?} module for a {stage:?} program", m.stage));
    }
    let args = with.root_args(crate::rt::is_positions_slot);
    let block = larp_bind::block(stage, &args);
    let user = usize::from(with.user_data_dwords() > 0);
    let cbvs = with.root_cbvs.len();
    let srvs = with.root_srvs.len();
    let position = |list: &[u8], n: u8| list.iter().position(|&s| s == n);
    let mut places = Vec::new();
    for member in &m.members {
        let register = spirv::member_register(&member.name).ok_or_else(|| format!("its block has `{}`", member.name))?;
        let (named, at) = match register {
            None => ("the user data b0 space0".to_owned(), (user == 1).then_some(0)),
            Some(('b', n)) => (format!("the root CBV b{n} space1"), position(&with.root_cbvs, n).map(|p| user + p)),
            Some(('t', n)) => (format!("the root SRV t{n} space1"), position(&with.root_srvs, n).map(|p| user + cbvs + p)),
            Some((_, n)) => (
                format!("the root UAV u{n} space1"),
                position(&with.root_uavs, n).map(|p| user + cbvs + srvs + p),
            ),
        };
        let Some(at) = at else {
            return Err(format!(
                "it reads {named} (`{}`), which the host does not declare for this program (it declares: {})",
                member.name,
                interface(with)
            ));
        };
        let fits = match args[at] {
            larp_bind::Arg::Address => member.int_bits == Some(64),
            larp_bind::Arg::Table => member.int_bits == Some(32),
            larp_bind::Arg::Constants(dwords) => member.bytes.is_some_and(|b| b <= dwords * 4),
        };
        if !fits {
            let wanted = match args[at] {
                larp_bind::Arg::Address => "the buffer's 64-bit device address".to_owned(),
                larp_bind::Arg::Table => "a 32-bit heap index (a table of one view)".to_owned(),
                larp_bind::Arg::Constants(dwords) => format!("at most {dwords} dwords of root constants"),
            };
            return Err(format!(
                "it reads {named} as `{}` of {} bytes{}; the host binds it as {wanted}",
                member.name,
                member.bytes.map_or_else(|| "unknown".to_owned(), |b| b.to_string()),
                member.int_bits.map_or_else(String::new, |b| format!(" ({b}-bit)")),
            ));
        }
        let structure_slot = matches!(register, Some(('t', n)) if is_rtas_slot(n));
        if member.structure && !structure_slot {
            return Err(format!("it takes {named} as a ray-tracing structure, which binds only at t{SLOT_RTAS}..t{}", SLOT_RTAS + RTAS_VIEWS - 1));
        }
        if structure_slot && member.loaded && !member.structure {
            return Err(format!("it reads {named}, a ray-tracing structure, as something else"));
        }
        places.push((member.index, block.push_offset + block.offsets[at]));
    }
    if !places.is_empty() && block.indirect {
        return Err(format!(
            "its root arguments take {} bytes, past the {stage:?} stage's share of the push constants: the host reads \
             them through an address, which a replacement does not",
            block.size
        ));
    }
    let set = |kind: larp_bind::HeapKind| kind.set();
    for d in &m.descriptors {
        let laid_out = match &d.kind {
            spirv::Kind::Heap(kind) => d.set == set(*kind) && d.binding == larp_bind::HEAP_BINDING && d.array,
            spirv::Kind::Sampler if d.set == larp_bind::SAMPLER_SET => d.binding == larp_bind::HEAP_BINDING && d.array,
            spirv::Kind::Sampler => {
                d.set == stage.static_sampler_set() && !d.array && (d.binding as usize) < with.static_samplers.len()
            }
            spirv::Kind::Other(_) => false,
        };
        if !laid_out {
            let what = match &d.kind {
                spirv::Kind::Heap(kind) => format!("{kind:?} heap{}", if d.array { "" } else { " view, not an array" }),
                spirv::Kind::Sampler => format!("sampler{}", if d.array { "s" } else { "" }),
                spirv::Kind::Other(what) => what.clone(),
            };
            return Err(format!(
                "it binds `{}` ({what}) at set {} binding {}, which the host does not lay out for this program (the \
                 view heap in sets 0..{} by kind, the samplers' in set {}, s0..s{} in set {})",
                d.name,
                d.set,
                d.binding,
                larp_bind::HeapKind::ALL.len() - 1,
                larp_bind::SAMPLER_SET,
                with.static_samplers.len() as i64 - 1,
                stage.static_sampler_set()
            ));
        }
    }
    if m.notes.static_samplers as usize > with.static_samplers.len() {
        return Err(format!(
            "it declares {} immediate samplers, the translation {}",
            m.notes.static_samplers,
            with.static_samplers.len()
        ));
    }
    let translated = translation.map(spirv::read).transpose().map_err(|e| format!("the translation's module: {e}"))?;
    if let Some(t) = &translated
        && let Some(io) = m.io.iter().find(|io| !t.io.contains(io))
    {
        return Err(format!(
            "its {} at location {} component {} is not the translation's (it has {:?})",
            if io.output { "output" } else { "input" },
            io.location,
            io.component,
            t.io
        ));
    }
    let words = match m.block {
        Some(b) if !places.is_empty() => spirv::set_offsets(words, b, &places)?,
        _ => words.to_vec(),
    };
    let notes = larp_bind::Notes {
        block: (!places.is_empty()).then_some((block.size, block.indirect)),
        // A vertex stage's inputs are the translation's, whose notes say where.
        inputs: translated.map(|t| t.notes.inputs).unwrap_or_default(),
        ..m.notes.clone()
    };
    spirv::with_notes(&words, &notes)
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvidiaShadowPolicy {
    UseO3,
    UseOd,
    SkipByOverride,
    SkipMissingOd,
}

/// DXIL byte-size ceiling below which the refactored structured `-O3`
/// replacement for `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) avoids
/// NVIDIA Blackwell 616-620 `ptxas` OOM (#249/#230/#520/#750). The legacy flat
/// `-O3` DXIL is ~173 KB (~5,182 PHIs) and triggers `ptxas` OOM, whereas the
/// structured `-O3` DXIL is ~41 KB (~269 PHIs) and compiles cleanly in ~244 ms /
/// ~96 MB RAM. Any replacement larger than this ceiling keeps the `-Od` / skip
/// safety fallback.
const STRUCTURED_O3_MAX_BYTES: usize = 80_000;

/// Selects how `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) is loaded:
/// - Only NVIDIA Blackwell (`RTX 50xx`) on `616.00..621.00` triggers `ptxas` OOM
///   (#249/#230/#520/#750) on large flat `-O3` packs (`o3_bytes > STRUCTURED_O3_MAX_BYTES`);
///   those automatically select the `-Od` sidecar (falling back to `SkipMissingOd`
///   if `nvidia-od/` is absent).
/// - Compact structured `-O3` replacements (`o3_bytes <= STRUCTURED_O3_MAX_BYTES`)
///   compile cleanly on Blackwell 616-620 without OOM and are used directly (`UseO3`).
/// - Ada/Ampere/Turing (`#1201`) keep the `-O3` replacement so blocky shadows do not regress.
/// - `LARP_NVIDIA_SHADOW_REPLACE` overrides: `1`/`o3`/`on`, `od`, or `0`/`off`/`skip`.
fn nvidia_shadow_policy(
    hash: &str,
    stage: &str,
    env_override: Option<&str>,
    driver_version: Option<u32>,
    is_blackwell: bool,
    has_od: bool,
    o3_bytes: usize,
) -> NvidiaShadowPolicy {
    if stage != "compute" || hash != "191ecaed66eea3b1" {
        return NvidiaShadowPolicy::UseO3;
    }
    match env_override.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "o3" | "on") => return NvidiaShadowPolicy::UseO3,
        Some("od") => {
            return if has_od {
                NvidiaShadowPolicy::UseOd
            } else {
                NvidiaShadowPolicy::UseO3
            };
        }
        Some("0" | "off" | "skip") => return NvidiaShadowPolicy::SkipByOverride,
        _ => {}
    }
    if is_blackwell && driver_version.is_some_and(|v| (61600..62100).contains(&v)) {
        if o3_bytes <= STRUCTURED_O3_MAX_BYTES {
            return NvidiaShadowPolicy::UseO3;
        }
        return if has_od {
            NvidiaShadowPolicy::UseOd
        } else {
            NvidiaShadowPolicy::SkipMissingOd
        };
    }
    NvidiaShadowPolicy::UseO3
}

/// The interface and code a replacement `file` gives a program translated as
/// `host`: the interface with the structure views it declares, and its code
/// for it (a container as it is, once it binds only what the host declares;
/// a module laid out for the interface, [`lay_out`]). Why not where it does
/// not fit.
fn replaced(file: &File, host: &HostShader) -> Result<(HostShader, Vec<u8>), String> {
    let mut with = with_views(host, &file.views)?;
    if !with.root_srvs.contains(&SLOT_SHIFTS) && reads_shifts(file) {
        with.root_srvs.push(SLOT_SHIFTS);
    }
    // A program without a translation (an interface from the layout) has no code to say which host it is for.
    let translation = host.spirv();
    let uses_16bit = match &file.code {
        FileCode::Dxil { native_16bit, .. } => *native_16bit,
        FileCode::Spirv { module, .. } => module.float16,
    };
    if let Some(why) = device_refusal(uses_16bit, crate::host::native_16bit_ops()) {
        return Err(why.to_owned());
    }
    match &file.code {
        FileCode::Dxil { bytes, bindings, .. } => {
            if translation.is_some() {
                return Err("a DXIL container for a program translated to SPIR-V".to_owned());
            }
            let undeclared = bindings.iter().find(|b| {
                let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
                unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))
            });
            if let Some(b) = undeclared {
                return Err(format!(
                    "it binds {b}, which the host does not declare for this program (it declares: {})",
                    interface(&with)
                ));
            }
            Ok((with, bytes.clone()))
        }
        FileCode::Spirv { words, module } => {
            if translation.is_none() && !host.dxil.is_empty() {
                return Err("a SPIR-V module for a program translated to DXIL".to_owned());
            }
            let laid = lay_out(words, module, &with, translation.as_deref())?;
            Ok((with, spirv::bytes(&laid)))
        }
    }
}

/// Reads NVIDIA driver/Blackwell metadata only if the host D3D12 device is
/// already initialized. Offline `larp translate` runs without a host device and
/// must not lazily initialize D3D12 here, because host creation mutates the
/// process-wide `HOST_MAX_WAVE` mid-run (#3238).
fn initialized_nvidia_shadow_info<T>(
    cell: &std::sync::OnceLock<Option<T>>,
    inspect: impl FnOnce(&T) -> (Option<u32>, bool),
) -> (Option<u32>, bool) {
    match crate::host::initialized(cell) {
        Some(host) => inspect(host),
        None => (None, false),
    }
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    let base = entry(hash, stage)?;
    // A diagnostics build's counters variant, when it has one for the heap in use.
    let pick = |file| pick_heap_variant(hash, stage, file);
    let o3_variant = base.counted.as_deref().and_then(pick).or_else(|| pick(base));
    let od_variant = base.od.as_deref().and_then(pick);
    let env = std::env::var("LARP_NVIDIA_SHADOW_REPLACE").ok();
    let file = if matches!(base.code, FileCode::Dxil { .. }) && stage == "compute" && hash == "191ecaed66eea3b1" {
        let (ver, blackwell) = initialized_nvidia_shadow_info(crate::host::host_cell(), |h| {
            (h.nvidia_driver_version(), h.is_nvidia_blackwell())
        });
        let o3_bytes = o3_variant.map_or(usize::MAX, |f| match &f.code {
            FileCode::Dxil { bytes, .. } => bytes.len(),
            FileCode::Spirv { .. } => usize::MAX,
        });
        match nvidia_shadow_policy(
            hash,
            stage,
            env.as_deref(),
            ver,
            blackwell,
            od_variant.is_some(),
            o3_bytes,
        ) {
            NvidiaShadowPolicy::SkipByOverride => {
                tracing::warn!(hash, "shader replacement skipped by LARP_NVIDIA_SHADOW_REPLACE override");
                return None;
            }
            NvidiaShadowPolicy::SkipMissingOd => {
                if let Some(version) = ver {
                    tracing::warn!(
                        hash,
                        driver = format_args!("{}.{:02}", version / 100, version % 100),
                        "shader replacement skipped on NVIDIA Blackwell 616-620 driver (nvidia-od sidecar missing; set LARP_NVIDIA_SHADOW_REPLACE=1 to force)"
                    );
                } else {
                    tracing::warn!(hash, "shader replacement skipped (nvidia-od sidecar missing)");
                }
                return None;
            }
            NvidiaShadowPolicy::UseOd => {
                let driver = ver.map_or_else(|| "override".to_owned(), |v| format!("{}.{:02}", v / 100, v % 100));
                tracing::info!(
                    hash,
                    driver = %driver,
                    "shader replacement using -Od variant for 191ecaed66eea3b1 on NVIDIA Blackwell 616-620 driver to avoid compiler OOM (#249) while keeping shadow fixes (#1201/#1215)"
                );
                od_variant?
            }
            NvidiaShadowPolicy::UseO3 => {
                if env
                    .as_deref()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("od"))
                    && od_variant.is_none()
                {
                    tracing::warn!(
                        hash,
                        stage,
                        "LARP_NVIDIA_SHADOW_REPLACE=od requested, but nvidia-od variant is missing; falling back to default replacement"
                    );
                } else if blackwell
                    && ver.is_some_and(|v| (61600..62100).contains(&v))
                    && o3_bytes <= STRUCTURED_O3_MAX_BYTES
                {
                    let driver = ver.map_or_else(
                        || "unknown".to_owned(),
                        |v| format!("{}.{:02}", v / 100, v % 100),
                    );
                    tracing::info!(
                        hash,
                        driver = %driver,
                        o3_bytes,
                        max_bytes = STRUCTURED_O3_MAX_BYTES,
                        "shader replacement using compact structured -O3 variant directly on NVIDIA Blackwell 616-620 driver"
                    );
                }
                o3_variant?
            }
        }
    } else {
        o3_variant?
    };
    let (with, code) = match replaced(file, host) {
        Ok(done) => done,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    *host = with;
    host.dxil = code;
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (`crate::halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // And it takes every entry of its tables as a view's slot alone: none
    // is named by its bytes' place for it
    // (`larp_shader::emit::BYTES_IN_HEAP`).
    host.slot_views = host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        let hash = ReplacementHash::parse(hash).expect("entry validated the replacement hash");
        if !heap.contains(&hash) {
            heap.push(hash);
        }
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = host.dxil.len(),
        blake3 = %&blake3::hash(&host.dxil).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&host.dxil)),
        digest = match &file.code {
            FileCode::Dxil { digest_set: true, .. } => "set (the file's did not match)",
            FileCode::Dxil { .. } => "kept",
            FileCode::Spirv { .. } => "none (SPIR-V)",
        },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// For program `hash` of `stage` (its console container `container`), whose
/// translation to SPIR-V fails, the interface its SPIR-V replacement is laid
/// out by, where the folder was read as SPIR-V and has one without an
/// `.interface`: the program's translation to DXIL's, whose binding
/// interface is the SPIR-V one's (the two targets share every step before
/// the writer, `larp_shader::emit::translate_for`), its code left out. So a
/// program the SPIR-V writer refuses still runs its replacement, as on
/// D3D12. `None` otherwise (a program whose DXIL translation fails too has
/// its `.interface` or nothing: [`without_translation`]).
pub fn spirv_without_its_translation(hash: &str, stage: &str, container: &[u8]) -> Option<HostShader> {
    if FOLDER.get().map(|f| f.0) != Some(Code::Spirv) {
        return None;
    }
    let file = file(hash, stage)?;
    if file.interface.is_some() {
        return None;
    }
    match larp_shader::emit::translate(container) {
        Ok(mut host) => {
            host.dxil.clear();
            WITHOUT.fetch_add(1, Relaxed);
            tracing::debug!(
                hash,
                stage,
                file = %file.path.display(),
                interface = %interface(&host),
                "shader replacement: the program does not translate to SPIR-V, the replacement's interface is its DXIL                  translation's"
            );
            Some(host)
        }
        Err(e) => {
            tracing::debug!(hash, stage, error = %e, "shader replacement: the program translates to neither");
            None
        }
    }
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    ReplacementHash::parse(hash).is_some_and(|hash| {
        HEAP.lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&hash)
    })
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
mod tests {
    use super::{NvidiaShadowPolicy, nvidia_shadow_policy};

    #[test]
    fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
        use std::path::Path;
        let repo = Path::new("repo");
        let target = repo.join("target");
        // `cargo build --release -p larp`: target\release\larp.exe, and build.rs
        // writes target\shader-replace, one level up.
        let plain = target.join("release");
        assert_eq!(
            super::candidates(&plain),
            vec![
                plain.join("shader-replace"),
                target.join("shader-replace"),
                repo.join("shader-replace"),
            ]
        );
        // `--target x86_64-pc-windows-msvc`: target\<target>\release\larp.exe,
        // two levels up, as before, and not target\<target>\shader-replace,
        // which the build never writes.
        let explicit = target.join("x86_64-pc-windows-msvc").join("release");
        assert_eq!(super::candidates(&explicit), vec![explicit.join("shader-replace"), target.join("shader-replace")]);
    }

    #[test]
    fn a_stale_target_triple_shader_replace_does_not_win_over_the_build_output() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let repo = std::env::temp_dir().join(format!("larp-shader-replace-order-{}-{unique}", std::process::id()));
        let triple = repo.join("target").join("x86_64-pc-windows-msvc");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(triple.join("shader-replace")).unwrap();
        std::fs::create_dir_all(triple.join("release")).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        let found = super::first_folder(&super::candidates(&triple.join("release")));
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(found, Some(built));
    }

    #[test]
    fn the_sets_that_lose_or_are_never_searched_are_named_and_the_taken_one_is_not() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-shader-replace-others-{}-{unique}", std::process::id()));
        let repo = root.join("repo");
        let package_bin = root.join("Larp").join("bin");
        let packaged = package_bin.join("shader-replace");
        let sibling = root.join("Larp").join("shader-replace");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(&packaged).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        std::fs::write(repo.join("Cargo.toml"), "[workspace]\n").unwrap();
        let looked = vec![packaged.clone(), sibling.clone()];
        // Started from the checkout: its build output is named although the
        // search path never reached it, and the candidates after `taken` too.
        let from_checkout = super::other_sets(&packaged, &looked, Some(&repo));
        // Started from a package: nothing of the checkout is named.
        let from_package = super::other_sets(&packaged, &looked, Some(&package_bin));
        // A build output that is already a candidate is not named twice.
        let candidate_copy = super::other_sets(&packaged, &looked, Some(&repo));
        let deduplicated = super::other_sets(&built, &[packaged.clone(), built.clone()], Some(&repo));
        // Every set is the taken one: nothing to say.
        let alone = super::other_sets(&packaged, std::slice::from_ref(&packaged), None);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(from_checkout, vec![sibling.clone(), built.clone()]);
        assert_eq!(from_package, vec![sibling.clone()]);
        assert_eq!(candidate_copy, from_checkout);
        assert_eq!(deduplicated, vec![packaged]);
        assert!(alone.is_empty());
    }

    #[test]
    fn no_set_that_exists_is_reported_as_none() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-shader-replace-none-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let looked = vec![root.join("bin").join("shader-replace"), root.join("target").join("shader-replace")];
        let taken = super::first_folder(&looked);
        let others = super::other_sets(&root, &looked, Some(&root));
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(taken, None);
        assert!(others.is_empty());
    }

    #[test]
    fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
        assert_eq!(
            std::mem::size_of::<super::ReplacementHash>(),
            std::mem::size_of::<u64>()
        );
        let hash = super::ReplacementHash::parse("191ecaed66eea3b1").unwrap();
        assert_eq!(hash.0, 0x191ecaed66eea3b1);

        assert!(super::ReplacementHash::parse("191ECAED66EEA3B1").is_none());
        assert!(super::ReplacementHash::parse("191ecaed66eea3").is_none());
        assert!(super::ReplacementHash::parse("191ecaed66eea3bZ").is_none());
        let (parsed, stage, _) = super::key("191ecaed66eea3b1.compute.dxil", ".dxil").unwrap();
        assert_eq!(super::ReplacementHash::parse(&parsed), Some(hash));
        assert_eq!(stage, "compute");
        assert!(super::key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
    }

    #[test]
    fn nvidia_shadow_policy_scopes_oom_workaround_to_blackwell_and_selects_od() {
        const H: &str = "191ecaed66eea3b1";
        const LEGACY_O3: usize = 173_496;
        const COMPACT_O3: usize = 40_712;
        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61742), false, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61692), false, false, LEGACY_O3), NvidiaShadowPolicy::UseO3);

        // Legacy large flat -O3 keeps the Blackwell 616-620 -Od / skip safety fallback.
        for drv in [61656, 61664, 61692, 61714] {
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, LEGACY_O3), NvidiaShadowPolicy::UseOd);
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, LEGACY_O3),
                NvidiaShadowPolicy::SkipMissingOd
            );
            // Compact structured -O3 avoids ptxas OOM and runs directly on Blackwell 616-620.
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, COMPACT_O3), NvidiaShadowPolicy::UseO3);
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, COMPACT_O3), NvidiaShadowPolicy::UseO3);
        }

        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(62147), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", None, None, true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);

        assert_eq!(nvidia_shadow_policy(H, "compute", Some("1"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("o3"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, true, COMPACT_O3), NvidiaShadowPolicy::UseOd);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, false, COMPACT_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(61742), false, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("off"), Some(62147), true, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(62147), true, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy("07c93bfb77fecebb", "compute", Some("0"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
    }

    #[test]
    fn nvidia_shadow_info_skips_uninitialized_host_without_creating_device() {
        use std::sync::OnceLock;
        const H: &str = "191ecaed66eea3b1";

        let uninitialized: OnceLock<Option<(Option<u32>, bool)>> = OnceLock::new();
        let mut called = false;
        let (ver, blackwell) = super::initialized_nvidia_shadow_info(&uninitialized, |&(v, b)| {
            called = true;
            (v, b)
        });
        assert!(!called);
        assert!(uninitialized.get().is_none());
        assert_eq!((ver, blackwell), (None, false));
        const LEGACY_O3: usize = 173_496;
        const COMPACT_O3: usize = 40_712;
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, LEGACY_O3),
            NvidiaShadowPolicy::UseO3
        );
        assert_eq!(
            nvidia_shadow_policy(H, "compute", Some("od"), ver, blackwell, true, COMPACT_O3),
            NvidiaShadowPolicy::UseOd
        );

        let initialized: OnceLock<Option<(Option<u32>, bool)>> = OnceLock::new();
        let _ = initialized.set(Some((Some(61714), true)));
        let (ver, blackwell) = super::initialized_nvidia_shadow_info(&initialized, |&(v, b)| (v, b));
        assert_eq!((ver, blackwell), (Some(61714), true));
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, LEGACY_O3),
            NvidiaShadowPolicy::UseOd
        );
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, COMPACT_O3),
            NvidiaShadowPolicy::UseO3
        );
    }

    #[test]
    fn compact_structured_o3_bypasses_blackwell_od_fallback_at_ceiling() {
        const H: &str = "191ecaed66eea3b1";
        let at_ceiling = super::STRUCTURED_O3_MAX_BYTES;
        let above_ceiling = at_ceiling + 1;

        for drv in [61600, 61664, 61714, 62099] {
            // Compact structured -O3 (<= STRUCTURED_O3_MAX_BYTES) runs directly on Blackwell 616-620,
            // even when no -Od sidecar is present.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::UseO3
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, at_ceiling),
                NvidiaShadowPolicy::UseO3
            );
            // Any pack above the ceiling keeps the -Od / skip safety guard against ptxas OOM.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, above_ceiling),
                NvidiaShadowPolicy::UseOd
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, above_ceiling),
                NvidiaShadowPolicy::SkipMissingOd
            );
            // Explicit user overrides remain honored for compact packs too.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", Some("od"), Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::UseOd
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", Some("0"), Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::SkipByOverride
            );
        }
    }
}

#[cfg(test)]
mod native_16bit_tests {
    use super::{Container, device_refusal, uses_native_16bit};

    /// A container of one `SFI0` part holding `flags`.
    fn with_features(flags: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"DXBC");
        bytes.extend_from_slice(&[0; 16]);
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&52u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&36u32.to_le_bytes());
        bytes.extend_from_slice(b"SFI0");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&flags.to_le_bytes());
        bytes
    }

    #[test]
    fn the_native_low_precision_feature_bit_is_read_from_sfi0() {
        // What dxc 1.10 writes for a cs_6_6 program using float16_t with
        // -enable-16bit-types (0x40000), alone and with other feature bits beside it.
        for flags in [0x4_0000, 0x4_0000 | 0x4000 | 0x2] {
            let bytes = with_features(flags);
            assert!(uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        for flags in [0, 0x4000 | 0x2, 0x10] {
            let bytes = with_features(flags);
            assert!(!uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        // No SFI0 part: nothing is required.
        let mut none = with_features(0);
        none.truncate(32);
        none[24..28].copy_from_slice(&32u32.to_le_bytes());
        none[28..32].copy_from_slice(&0u32.to_le_bytes());
        assert!(!uses_native_16bit(&Container::parse(&none).unwrap()));
    }

    #[test]
    fn only_a_device_known_to_lack_native_16bit_ops_refuses_a_16bit_replacement() {
        assert!(device_refusal(true, Some(false)).is_some_and(|why| why.contains("16-bit")));
        assert_eq!(device_refusal(true, Some(true)), None);
        // Unknown (no host device yet, offline translate, failed query): not refused here.
        assert_eq!(device_refusal(true, None), None);
        for device in [Some(false), Some(true), None] {
            assert_eq!(device_refusal(false, device), None);
        }
    }
}

#[cfg(test)]
mod env_tests {
    use super::{named_folder, off_value};
    use std::ffi::OsStr;
    use std::path::PathBuf;

    #[test]
    fn the_off_values_are_read_whatever_their_case_and_spaces() {
        for v in ["0", "off", "none", "OFF", "Off", " None ", "0 ", "\"off\""] {
            assert!(off_value(v), "{v:?} turns the replacements off");
        }
        for v in ["1", r"D:\shaders", "offline"] {
            assert!(!off_value(v), "{v:?} is not an off value");
        }
    }

    #[test]
    fn a_named_folder_is_taken_without_the_spaces_around_it() {
        // `set LARP_SHADER_REPLACE=D:\x && larp ...` in cmd keeps the space
        // before `&&`; Windows names never end in a space.
        assert_eq!(named_folder(OsStr::new(r"D:\larp\shader-replace ")), Some(PathBuf::from(r"D:\larp\shader-replace")));
        assert_eq!(named_folder(OsStr::new(r"D:\larp\shader-replace")), Some(PathBuf::from(r"D:\larp\shader-replace")));
        // cmd keeps the quotes of `set X="D:\My Games\shader-replace"`.
        assert_eq!(
            named_folder(OsStr::new(r#""D:\My Games\shader-replace" "#)),
            Some(PathBuf::from(r"D:\My Games\shader-replace"))
        );
        // Only spaces or quotes: as if unset, the default folders are looked for.
        assert_eq!(named_folder(OsStr::new("  ")), None);
        assert_eq!(named_folder(OsStr::new(r#""""#)), None);
    }
}

#[cfg(test)]
mod hosts;

#[cfg(test)]
mod spirv_tests {
    use super::spirv::tests::module;
    use super::*;

    /// A compute translation's interface: `dwords` of user data, root SRVs `srvs`, root UAVs `uavs`, `samplers`
    /// immediate samplers.
    fn host(dwords: u32, srvs: &[u8], uavs: &[u8], samplers: usize) -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: (0..dwords).map(|i| UserData { index: i, slot: 0, root: RootType::Constants, dword: i }).collect(),
            samplers: vec![[0; 4]; samplers],
            static_samplers: vec![StaticSampler::from_words([0; 4]); samplers],
            root_cbvs: Vec::new(),
            root_srvs: srvs.to_vec(),
            root_uavs: uavs.to_vec(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    /// A SPIR-V replacement of `words` as the folder would hold it.
    fn file(words: Vec<u32>) -> File {
        let module = spirv::read(&words).unwrap();
        File {
            path: PathBuf::from("0123456789abcdef.compute.spv"),
            code: FileCode::Spirv { words, module },
            views: Vec::new(),
            heap: false,
            interface: None,
            wide: None,
            od: None,
            counted: None,
        }
    }

    fn heap() -> u32 {
        larp_bind::HeapKind::StorageBuffer.set()
    }

    #[test]
    fn a_spirv_replacement_s_members_lie_where_larp_bind_puts_their_arguments_and_its_notes_give_the_block() {
        // The user data (8 dwords), the tables' lists (a table of one view) and the shifts (an address): at 0, 32, 40.
        let with = host(8, &[SLOT_TABLES, SLOT_SHIFTS], &[], 1);
        let f = file(module(&[("larp_t253", 64), ("larp_t252", 32)], heap()));
        let (_, code) = replaced(&f, &with).unwrap();
        let words = spirv::words(&code).unwrap();
        let laid = spirv::read(&words).unwrap();
        let offsets: Vec<(&str, u32)> = laid.members.iter().map(|m| (m.name.as_str(), m.offset)).collect();
        assert_eq!(offsets, [("larp_t253", 40), ("larp_t252", 32)]);
        assert_eq!(laid.notes.block, Some((48, false)));
    }

    #[test]
    fn a_module_that_reads_no_root_argument_has_no_block_note() {
        let with = host(8, &[SLOT_TABLES], &[], 1);
        let (_, code) = replaced(&file(module(&[], heap())), &with).unwrap();
        assert_eq!(spirv::read(&spirv::words(&code).unwrap()).unwrap().notes.block, None);
    }

    #[test]
    fn spirv_replacements_that_do_not_fit_the_interface_are_refused_by_name() {
        let with = host(8, &[SLOT_TABLES, SLOT_SHIFTS], &[], 1);
        let refused = |members: &[(&str, u32)], heap_set: u32, with: &HostShader| {
            replaced(&file(module(members, heap_set)), with).err().unwrap_or_default()
        };
        // A root view the translation does not have.
        assert!(refused(&[("larp_t255", 64)], heap(), &with).contains("the root SRV t255 space1 (`larp_t255`), which the host does not declare"));
        // An address read as an index, and an index as an address.
        assert!(refused(&[("larp_t253", 32)], heap(), &with).contains("the buffer's 64-bit device address"));
        assert!(refused(&[("larp_t252", 64)], heap(), &with).contains("a 32-bit heap index"));
        // The user data past its dwords: a 64-bit member where there are none.
        assert!(refused(&[("larp_user", 64)], heap(), &host(0, &[SLOT_TABLES], &[], 1)).contains("the user data"));
        // The heap's storage buffers in another kind's set.
        assert!(refused(&[], larp_bind::HeapKind::SampledImage.set(), &with).contains("`heap` (StorageBuffer heap) at set 0"));
        // An immediate sampler the translation does not have.
        assert!(refused(&[], heap(), &host(8, &[], &[], 0)).contains("`samp` (sampler) at set 8 binding 0"));
        // A SPIR-V module for a DXIL translation.
        let mut dxil = with.clone();
        dxil.dxil = b"DXBC".to_vec();
        assert!(refused(&[], heap(), &dxil).contains("translated to DXIL"));
    }

    #[test]
    fn a_folder_serves_the_vulkan_host_only_with_spirv_replacements() {
        let dir = std::env::temp_dir().join(format!("larp-shader-replace-serves-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A package made for D3D12: DXIL and its side files alone.
        std::fs::write(dir.join("0123456789abcdef.compute.dxil"), b"x").unwrap();
        std::fs::write(dir.join("0123456789abcdef.compute.views"), "0 1 8\n").unwrap();
        let dxil_only = has_spirv(&dir);
        std::fs::write(dir.join("0123456789abcdef.compute.SPV"), b"x").unwrap();
        let with_spirv = has_spirv(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(dxil_only.unwrap_err().contains("holds no SPIR-V replacement shaders"));
        assert_eq!(with_spirv, Ok(()));
        assert!(has_spirv(&dir).unwrap_err().contains("cannot be read"), "a folder that is not there");
    }

    #[test]
    fn spirv_float16_capability_requires_native_operations() {
        let mut words = module(&[], heap());
        assert!(!spirv::read(&words).unwrap().float16);
        words.splice(5..5, [2 << 16 | 17, 9]);
        let uses = spirv::read(&words).unwrap().float16;
        assert!(device_refusal(uses, Some(false)).is_some());
        assert_eq!(device_refusal(uses, Some(true)), None);
        assert_eq!(device_refusal(uses, None), None);
    }

    #[test]
    fn the_folder_is_read_for_one_host_s_code_and_the_other_s_files_are_passed_over() {
        let dir = std::env::temp_dir().join(format!("larp-shader-replace-code-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let words = module(&[("larp_t253", 64)], heap());
        std::fs::write(dir.join("0123456789abcdef.compute.spv"), spirv::bytes(&words)).unwrap();
        let counted = dir.join("rt-counts");
        let wide = counted.join("heap-2097152");
        std::fs::create_dir_all(&wide).unwrap();
        for variant in [counted, wide] {
            std::fs::write(variant.join("0123456789abcdef.compute.spv"), spirv::bytes(&words)).unwrap();
        }
        std::fs::write(dir.join("0123456789abcdef.compute.views"), "0 1 8\n").unwrap();
        // Not a container: refused when read as DXIL, not looked at when read as SPIR-V.
        std::fs::write(dir.join("0123456789abcdef.compute.dxil"), b"not a container").unwrap();
        let spirv = read(&dir, Code::Spirv).unwrap();
        let dxil = read(&dir, Code::Dxil).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let f = &spirv[&("0123456789abcdef".to_owned(), "compute")];
        assert!(matches!(f.code, FileCode::Spirv { .. }));
        assert_eq!(f.counted.is_some(), cfg!(feature = "diagnostics"));
        if let Some(counted) = &f.counted {
            assert_eq!(counted.views, f.views);
            assert_eq!(counted.wide.as_ref().unwrap().views, f.views);
        }
        assert_eq!(f.views, [View { k: 0, slot: 1, dword: 8, positions: false }]);
        assert!(dxil.is_empty());
    }
}
