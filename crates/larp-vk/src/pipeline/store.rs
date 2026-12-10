//! Compiled libraries and pipelines kept on disk, one file each.
//!
//! The same rules as the D3D12 host's (`larp-gpu` `pipeline/blobs.rs`),
//! for the same reasons: one monolithic cache rewritten at every save grew
//! to gigabytes and took over a minute to write, and a run that ended
//! before a save lost all it had compiled. Here each library, optimised
//! pipeline and whole pipeline is made with a `VkPipelineCache` of its
//! own, and that cache's data is the file.
//!
//! - Everything lives under `<pipelines dir>/<scope>/`, the scope being
//!   [`crate::Identity::scope`]: one folder per card, driver and capture
//!   mode. Nothing outside it is read, and no folder beside it (an older
//!   layout, another host's) is read, changed or deleted.
//! - Without a scope (a software device, an identity with a zero or a
//!   blank UUID) nothing is read from or written to disk: what is compiled
//!   is kept in this process's memory only.
//! - A file's name is its key's first 32 hex digits, split into the first
//!   two and the rest. It holds a header of ours ([`TAG`], the data's
//!   length, the first 16 bytes of its BLAKE3), then the driver's cache
//!   data. A file that is short, of another tag, or whose hash does not
//!   match is damaged and taken as absent, and so is one whose
//!   `VkPipelineCacheHeaderVersionOne` names another vendor, device or
//!   `pipelineCacheUUID` ([`driver_header_matches`]): such data is never
//!   handed to the driver, and the entry is written again.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when whole: a file
//!   under an entry's name is always whole. What is queued is served from
//!   memory until it is written.
//! - Whether an entry is kept ([`Store::has`]) is answered from the names
//!   the folder held when first asked, listed once, and those written
//!   since: the warm-up asks it of every pipeline the title ever created
//!   (some 86,000, two parts each), and a look at the disk for each was
//!   most of its time.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::instance::Identity;

/// An entry's tag.
pub const TAG: &[u8; 8] = b"LARPVKP1";
/// An entry's header: [`TAG`], the data's length (u64, little-endian), the
/// first 16 bytes of the data's BLAKE3.
pub const HEADER: usize = 8 + 8 + 16;

/// `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` and its size.
const CACHE_HEADER_VERSION_ONE: u32 = 1;
const CACHE_HEADER_ONE_SIZE: usize = 32;

/// What a driver's cache data must say of itself to be handed to this
/// driver: `VkPipelineCacheHeaderVersionOne`'s vendor, device and UUID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

impl From<&Identity> for CacheIdentity {
    fn from(i: &Identity) -> Self {
        Self {
            vendor_id: i.vendor_id,
            device_id: i.device_id,
            pipeline_cache_uuid: i.pipeline_cache_uuid,
        }
    }
}

/// Whether `data` begins with a `VkPipelineCacheHeaderVersionOne` of
/// `identity`'s driver.
pub fn driver_header_matches(data: &[u8], identity: &CacheIdentity) -> bool {
    if data.len() < CACHE_HEADER_ONE_SIZE {
        return false;
    }
    let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let size = word(0) as usize;
    size >= CACHE_HEADER_ONE_SIZE
        && size <= data.len()
        && word(4) == CACHE_HEADER_VERSION_ONE
        && word(8) == identity.vendor_id
        && word(12) == identity.device_id
        && data[16..32] == identity.pipeline_cache_uuid
}

/// What the store has for a name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// The driver's cache data, checked.
    Data(Arc<[u8]>),
    Absent,
    /// A file that is short, of another tag, whose hash does not match, or
    /// that could not be read.
    Damaged,
    /// Whole, but of another driver or device.
    Foreign,
}

/// What the store did since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreCounts {
    pub found: u64,
    pub absent: u64,
    pub damaged: u64,
    pub foreign: u64,
    pub written: u64,
    pub written_bytes: u64,
    pub write_failed: u64,
}

#[derive(Default)]
struct Counters {
    found: AtomicU64,
    absent: AtomicU64,
    damaged: AtomicU64,
    foreign: AtomicU64,
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
}

/// Entries kept in memory: all of them without a scope, those still
/// queued for the writer with one.
#[derive(Default)]
struct Memory {
    entries: Mutex<HashMap<String, Arc<[u8]>>>,
    /// Entries queued and not written yet, for [`Store::flush`].
    queued: Mutex<u64>,
    written: Condvar,
    /// The names of the entries the writer wrote ([`Store::has`]).
    on_disk: Mutex<HashSet<String>>,
}

struct Job {
    name: String,
    data: Arc<[u8]>,
    replace: bool,
}

/// The store of one engine.
pub struct Store {
    /// `<pipelines dir>/<scope>`, `None` without a scope or a folder.
    dir: Option<PathBuf>,
    identity: CacheIdentity,
    memory: Arc<Memory>,
    counts: Arc<Counters>,
    writer: Option<(Sender<Job>, JoinHandle<()>)>,
    /// The names of the entries in the folder when [`Store::has`] was
    /// first asked.
    listed: std::sync::OnceLock<HashSet<String>>,
}

impl Store {
    /// A store under `root` for `scope` ([`Identity::scope`]); in memory
    /// only where either is `None`.
    pub fn new(root: Option<&Path>, scope: Option<&str>, identity: CacheIdentity) -> Self {
        let dir = match (root, scope) {
            (Some(root), Some(scope)) => Some(root.join(scope)),
            _ => None,
        };
        let memory = Arc::new(Memory::default());
        let counts = Arc::new(Counters::default());
        let writer = dir.as_ref().and_then(|dir| {
            let (sender, jobs) = channel::<Job>();
            let (dir, memory, counts) = (dir.clone(), memory.clone(), counts.clone());
            let spawned = std::thread::Builder::new()
                .name("larp-vk-pipeline-store".into())
                .spawn(move || {
                    below_normal_priority();
                    for job in jobs {
                        if write(&dir, &job.name, &job.data, job.replace, &counts) {
                            memory
                                .on_disk
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(job.name.clone());
                        }
                        let mut entries = memory.entries.lock().unwrap_or_else(|e| e.into_inner());
                        if entries.get(&job.name).is_some_and(|d| Arc::ptr_eq(d, &job.data)) {
                            entries.remove(&job.name);
                        }
                        drop(entries);
                        let mut queued = memory.queued.lock().unwrap_or_else(|e| e.into_inner());
                        *queued -= 1;
                        memory.written.notify_all();
                    }
                });
            match spawned {
                Ok(thread) => Some((sender, thread)),
                Err(e) => {
                    tracing::warn!(error = %e, "vulkan pipelines: no thread to write them, nothing is kept on disk");
                    None
                }
            }
        });
        match &dir {
            Some(dir) => tracing::debug!(folder = %dir.display(), "vulkan pipelines: scoped store"),
            None => tracing::info!(
                "vulkan pipelines: no folder or no complete adapter identity, compiled pipelines are kept in this process only"
            ),
        }
        Self {
            dir: if writer.is_some() { dir } else { None },
            identity,
            memory,
            counts,
            writer,
            listed: std::sync::OnceLock::new(),
        }
    }

    /// The scope's folder, if anything is kept on disk.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The entry named `name`: in memory, or on disk.
    pub fn get(&self, name: &str) -> Found {
        let kept = self
            .memory
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned();
        let found = match (kept, &self.dir) {
            (Some(data), _) => Found::Data(data),
            (None, None) => Found::Absent,
            (None, Some(dir)) => read(dir, name, &self.identity),
        };
        let counter = match found {
            Found::Data(_) => &self.counts.found,
            Found::Absent => &self.counts.absent,
            Found::Damaged => &self.counts.damaged,
            Found::Foreign => &self.counts.foreign,
        };
        counter.fetch_add(1, Relaxed);
        found
    }

    /// Whether an entry named `name` is kept: in memory (queued for the
    /// writer, or without a scope), or a file of that name on disk: in the
    /// folder when this was first asked (listed then, once), or written
    /// since. Not read: one that turns out damaged, foreign or gone when
    /// [`Store::get`] reads it is compiled again then.
    pub fn has(&self, name: &str) -> bool {
        if self
            .memory
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(name)
        {
            return true;
        }
        let Some(dir) = self.dir.as_deref() else {
            return false;
        };
        self.listed.get_or_init(|| listed(dir)).contains(name)
            || self
                .memory
                .on_disk
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(name)
    }

    /// Keeps `data` under `name`: in memory, and on disk where there is a
    /// scope, over an entry already there only with `replace` (the one
    /// there was damaged, foreign or refused by the driver).
    pub fn put(&self, name: &str, data: Arc<[u8]>, replace: bool) {
        self.memory
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_owned(), data.clone());
        let Some((sender, _)) = &self.writer else {
            return;
        };
        *self.memory.queued.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        let job = Job {
            name: name.to_owned(),
            data,
            replace,
        };
        if sender.send(job).is_err() {
            *self.memory.queued.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        }
    }

    /// Waits until everything queued is written.
    pub fn flush(&self) {
        let mut queued = self.memory.queued.lock().unwrap_or_else(|e| e.into_inner());
        while *queued > 0 {
            queued = self
                .memory
                .written
                .wait(queued)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn counts(&self) -> StoreCounts {
        let c = &self.counts;
        StoreCounts {
            found: c.found.load(Relaxed),
            absent: c.absent.load(Relaxed),
            damaged: c.damaged.load(Relaxed),
            foreign: c.foreign.load(Relaxed),
            written: c.written.load(Relaxed),
            written_bytes: c.written_bytes.load(Relaxed),
            write_failed: c.write_failed.load(Relaxed),
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // What is queued is written before the store goes.
        if let Some((sender, thread)) = self.writer.take() {
            drop(sender);
            let _ = thread.join();
        }
    }
}

/// The names of the entries in `dir`: of every file in its folders of
/// two-digit names but those the writer has not renamed yet.
fn listed(dir: &Path) -> HashSet<String> {
    let mut names = HashSet::new();
    let Ok(folders) = std::fs::read_dir(dir) else {
        return names;
    };
    for folder in folders.flatten() {
        let first = folder.file_name();
        let Some(first) = first.to_str().filter(|f| f.len() == 2) else {
            continue;
        };
        let Ok(files) = std::fs::read_dir(folder.path()) else {
            continue;
        };
        for file in files.flatten() {
            let rest = file.file_name();
            // A temporary name has an extension (`write`).
            if let Some(rest) = rest.to_str().filter(|r| !r.contains('.'))
                && file.file_type().is_ok_and(|t| t.is_file())
            {
                names.insert(format!("{first}{rest}"));
            }
        }
    }
    names
}

/// The file of the entry named `name`.
pub fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header for `data`.
pub fn header(data: &[u8]) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(TAG);
    h[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
    h[16..].copy_from_slice(&blake3::hash(data).as_bytes()[..16]);
    h
}

fn read(dir: &Path, name: &str, identity: &CacheIdentity) -> Found {
    match std::fs::read(path_of(dir, name)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() > HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default())
                    == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if !whole {
                Found::Damaged
            } else if !driver_header_matches(&bytes[HEADER..], identity) {
                Found::Foreign
            } else {
                Found::Data(Arc::from(&bytes[HEADER..]))
            }
        }
    }
}

/// Writes the entry named `name`: to a temporary name beside it, renamed
/// over it when whole. Whether a file of that name is there after.
fn write(dir: &Path, name: &str, data: &[u8], replace: bool, counts: &Counters) -> bool {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let path = path_of(dir, name);
    if !replace && path.is_file() {
        return true;
    }
    let tmp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&header(data))?;
            file.write_all(data)
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    match written {
        Ok(()) => {
            counts.written.fetch_add(1, Relaxed);
            counts
                .written_bytes
                .fetch_add((HEADER + data.len()) as u64, Relaxed);
            true
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if counts.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "vulkan pipelines: an entry was not written");
            }
            path.is_file()
        }
    }
}

/// Lowers the calling thread below the title's and the threads it waits
/// for.
pub(crate) fn below_normal_priority() {
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: a plain call on the calling thread's own pseudo handle.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
}

/// Lowers the calling thread to the lowest priority: optimised links run
/// there, behind everything else.
pub(crate) fn lowest_priority() {
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        // SAFETY: as above.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::AtomicU64;

    use super::*;

    const NAME: &str = "0123456789abcdef0123456789abcdef";

    fn identity(vendor_id: u32, uuid: u8) -> CacheIdentity {
        CacheIdentity {
            vendor_id,
            device_id: 0x7550,
            pipeline_cache_uuid: [uuid; 16],
        }
    }

    /// Driver cache data as `id`'s driver writes it: its header, then
    /// `body`.
    fn data(id: &CacheIdentity, body: &[u8]) -> Arc<[u8]> {
        let mut d = Vec::new();
        d.extend(32u32.to_le_bytes());
        d.extend(1u32.to_le_bytes());
        d.extend(id.vendor_id.to_le_bytes());
        d.extend(id.device_id.to_le_bytes());
        d.extend(id.pipeline_cache_uuid);
        d.extend(body);
        d.into()
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static MADE: AtomicU64 = AtomicU64::new(0);
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target")
                .join(format!(
                    "larp-vk-store-test-{}-{}",
                    std::process::id(),
                    MADE.fetch_add(1, Relaxed)
                ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A store's answer, and `compile`'s if it had none: what an engine
    /// does with an entry.
    fn request(store: &Store, own: &Arc<[u8]>) -> bool {
        match store.get(NAME) {
            Found::Data(d) if d == *own => true,
            Found::Data(_) => {
                // The driver refused it: compiled, and the entry replaced.
                store.put(NAME, own.clone(), true);
                false
            }
            Found::Absent => {
                store.put(NAME, own.clone(), false);
                false
            }
            Found::Damaged | Found::Foreign => {
                store.put(NAME, own.clone(), true);
                false
            }
        }
    }

    fn a_b_a(a: (CacheIdentity, &str), b: (CacheIdentity, &str)) {
        let scratch = Scratch::new();
        let root = Some(scratch.0.as_path());
        let data_a = data(&a.0, b"compiled by A");
        let data_b = data(&b.0, b"compiled by B");

        let store = Store::new(root, Some(a.1), a.0);
        assert!(!request(&store, &data_a), "A's first run compiles");
        drop(store);

        let store = Store::new(root, Some(b.1), b.0);
        assert_eq!(store.get(NAME), Found::Absent, "A's entry is not B's");
        assert!(!request(&store, &data_b));
        drop(store);

        // New stores, nothing in memory: both entries are on disk.
        for (id, scope, own) in [(a.0, a.1, &data_a), (b.0, b.1, &data_b)] {
            let store = Store::new(root, Some(scope), id);
            assert!(request(&store, own), "{scope} finds its own entry");
            assert_eq!(store.counts().written, 0);
        }
    }

    /// An entry is kept from its `put`: in memory while queued, then on
    /// disk, where a new store of the scope finds it without reading it;
    /// another scope's store does not.
    #[test]
    fn an_entry_is_had_from_its_put_and_on_disk_in_its_scope_alone() {
        let scratch = Scratch::new();
        let root = Some(scratch.0.as_path());
        let id = identity(0x1002, 0xab);
        let scope = "vulkan-v1-0011223344556677-0000000000000001-plain";
        let store = Store::new(root, Some(scope), id);
        assert!(!store.has(NAME));
        store.put(NAME, data(&id, b"compiled"), false);
        assert!(store.has(NAME), "queued or written");
        store.flush();
        assert!(store.has(NAME), "written");
        drop(store);
        assert!(Store::new(root, Some(scope), id).has(NAME));
        let other = "vulkan-v1-0011223344556677-0000000000000002-plain";
        assert!(!Store::new(root, Some(other), id).has(NAME));
        let unscoped = Store::new(root, None, id);
        assert!(!unscoped.has(NAME));
        unscoped.put(NAME, data(&id, b"compiled"), false);
        assert!(unscoped.has(NAME), "kept in memory without a scope");
    }

    /// A store answers from the folder's names listed at its first
    /// question and those it wrote since: an entry written after the
    /// listing is had once written, one left only half written (a
    /// temporary name) never is, and a file put there behind its back
    /// after the listing is not looked for.
    #[test]
    fn an_entry_is_had_from_the_listing_or_from_being_written_since() {
        let scratch = Scratch::new();
        let root = Some(scratch.0.as_path());
        let id = identity(0x1002, 0xab);
        let scope = "vulkan-v1-0011223344556677-0000000000000001-plain";
        const LATER: &str = "00112233445566778899aabbccddeeff";
        const BEHIND: &str = "ffeeddccbbaa99887766554433221100";
        const TORN: &str = "a0a1a2a3a4a5a6a7a8a9aaabacadaeaf";
        let first = Store::new(root, Some(scope), id);
        first.put(NAME, data(&id, b"compiled"), false);
        drop(first);
        let dir = scratch.0.join(scope);
        let torn = path_of(&dir, TORN).with_extension("1-1.tmp");
        std::fs::create_dir_all(torn.parent().unwrap()).unwrap();
        std::fs::write(&torn, b"half").unwrap();
        let store = Store::new(root, Some(scope), id);
        assert!(store.has(NAME), "listed");
        assert!(!store.has(TORN), "a temporary name is no entry");
        assert!(!store.has(LATER));
        store.put(LATER, data(&id, b"later"), false);
        store.flush();
        assert!(store.has(LATER), "written since the listing");
        let behind = path_of(&dir, BEHIND);
        std::fs::create_dir_all(behind.parent().unwrap()).unwrap();
        std::fs::write(&behind, b"not ours").unwrap();
        assert!(!store.has(BEHIND), "not looked for after the listing");
        assert!(
            Store::new(root, Some(scope), id).has(LATER),
            "a new store lists it"
        );
    }

    #[test]
    fn a_driver_change_keeps_both_sets_of_entries() {
        let id = identity(0x1002, 0xab);
        a_b_a(
            (id, "vulkan-v1-0011223344556677-0000000000000001-plain"),
            (id, "vulkan-v1-0011223344556677-0000000000000002-plain"),
        );
    }

    #[test]
    fn an_adapter_change_keeps_both_sets_of_entries() {
        a_b_a(
            (
                identity(0x1002, 0xab),
                "vulkan-v1-0011223344556677-0000000000000001-plain",
            ),
            (
                identity(0x10de, 0xcd),
                "vulkan-v1-8899aabbccddeeff-0000000000000001-plain",
            ),
        );
    }

    #[test]
    fn a_capture_mode_change_keeps_both_sets_of_entries() {
        let id = identity(0x1002, 0xab);
        a_b_a(
            (id, "vulkan-v1-0011223344556677-0000000000000001-plain"),
            (id, "vulkan-v1-0011223344556677-0000000000000001-capture"),
        );
    }

    #[test]
    fn unscoped_folders_are_never_read_and_an_incomplete_identity_reuses_only_memory() {
        let scratch = Scratch::new();
        let root = Some(scratch.0.as_path());
        let id = identity(0x1002, 0xab);
        let own = data(&id, b"compiled here");
        // Folders a store must never read, change or delete: the D3D12
        // host's, and entries lying in the pipelines folder itself.
        let legacy: Vec<(PathBuf, Vec<u8>)> = ["blobs", "blobs-pix", "", "vulkan"]
            .iter()
            .map(|folder| {
                let path = path_of(&scratch.0.join(folder), NAME);
                let bytes = [header(&own).as_slice(), &own].concat();
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(&path, &bytes).unwrap();
                (path, bytes)
            })
            .collect();
        let listing = || {
            let mut l: Vec<_> = walk(&scratch.0);
            l.sort();
            l
        };
        let before = listing();

        // No scope: nothing read from disk although entries of that name
        // lie there; reuse within the store only.
        let memory = Store::new(root, None, id);
        assert!(memory.dir().is_none());
        assert!(!request(&memory, &own));
        assert!(request(&memory, &own));
        memory.flush();
        drop(memory);
        let next = Store::new(root, None, id);
        assert_eq!(next.get(NAME), Found::Absent);
        drop(next);
        assert_eq!(listing(), before, "nothing on disk changed");

        // A scope reads only its own folder.
        let scoped = Store::new(root, Some("vulkan-v1-x-0000000000000001-plain"), id);
        assert_eq!(scoped.get(NAME), Found::Absent);
        assert!(!request(&scoped, &own));
        scoped.flush();
        drop(scoped);
        for (path, bytes) in &legacy {
            assert_eq!(&fs::read(path).unwrap(), bytes, "{}", path.display());
        }
        let after = listing();
        let added: Vec<_> = after.iter().filter(|p| !before.contains(p)).collect();
        assert_eq!(added.len(), 1, "{added:?}");
        assert!(added[0].starts_with(scratch.0.join("vulkan-v1-x-0000000000000001-plain")));
    }

    fn walk(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk(&p));
            } else {
                out.push(p);
            }
        }
        out
    }

    #[test]
    fn a_short_damaged_or_foreign_entry_is_absent_and_replaced_once() {
        let scratch = Scratch::new();
        let root = Some(scratch.0.as_path());
        let scope = Some("vulkan-v1-x-0000000000000001-plain");
        let id = identity(0x1002, 0xab);
        let own = data(&id, b"compiled here");
        let store = Store::new(root, scope, id);
        assert!(!request(&store, &own));
        store.flush();
        let path = path_of(store.dir().unwrap(), NAME);
        drop(store);

        let good = fs::read(&path).unwrap();
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        let foreign = {
            let other = data(&identity(0x1002, 0xcd), b"compiled here");
            [header(&other).as_slice(), &other].concat()
        };
        let cases = [
            (good[..HEADER - 3].to_vec(), Found::Damaged),
            (good[..good.len() - 1].to_vec(), Found::Damaged),
            (flipped, Found::Damaged),
            (
                [b"OTHERTAG".as_slice(), &good[8..]].concat(),
                Found::Damaged,
            ),
            (foreign, Found::Foreign),
        ];
        for (bytes, expected) in cases {
            fs::write(&path, &bytes).unwrap();
            let store = Store::new(root, scope, id);
            assert_eq!(store.get(NAME), expected);
            assert!(!request(&store, &own));
            store.flush();
            assert_eq!(store.counts().written, 1);
            drop(store);
            assert_eq!(fs::read(&path).unwrap(), good, "replaced by a whole entry");
            let store = Store::new(root, scope, id);
            assert!(request(&store, &own));
        }
        // No temporary file is left beside the entry.
        let left: Vec<_> = walk(&scratch.0)
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "tmp"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    #[test]
    fn driver_data_is_checked_against_the_driver_s_header() {
        let id = identity(0x1002, 0xab);
        assert!(driver_header_matches(&data(&id, b""), &id));
        assert!(!driver_header_matches(&data(&id, b"")[..31], &id));
        for other in [
            identity(0x10de, 0xab),
            identity(0x1002, 0xac),
            CacheIdentity { device_id: 1, ..id },
        ] {
            assert!(!driver_header_matches(&data(&other, b"x"), &id));
        }
        let mut v2 = data(&id, b"x").to_vec();
        v2[4] = 2;
        assert!(!driver_header_matches(&v2, &id));
    }
}
