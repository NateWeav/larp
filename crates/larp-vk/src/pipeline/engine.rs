//! The engine: libraries compiled once and kept while a pipeline linked
//! from them is, pipelines linked from them.
//!
//! [`Engine::graphics`] splits a description into its parts
//! ([`super::split`]), takes each part's library where a held pipeline
//! has it, else loads or compiles it, and links. Two callers asking for one
//! missing library at once wait for one compile ([`share`]); a library goes
//! with the last pipeline linked from it, and comes back from the store
//! ([`super::store`]) if asked for again; different libraries compile
//! at once on the threads that ask (`larp-gpu` creates pipelines from a
//! pool of workers).
//!
//! Two descriptions whose parts have the same keys differ only in state
//! set at record time: they get one linked pipeline, shared by their
//! [`Pipeline`]s, each of which keeps its own description for the dynamic
//! states ([`Engine::record_dynamic`]).
//!
//! How a pipeline is made follows [`LinkMode`]:
//!
//! * `FastLink`: the libraries are linked without link-time optimisation
//!   on the calling thread, which returns at once with a pipeline that
//!   draws; a link with optimisation is made by low-priority workers once
//!   something asks to draw with it ([`Engine::wanted`]: a title's
//!   warm-up makes pipelines it may never draw with, and their optimised
//!   links were most of its CPU time) and replaces it when made
//!   ([`Pipeline::handle`] gives the best one at the moment it is asked).
//!   At most [`QUEUED`] links wait; past that the oldest request is let
//!   go, to be made when its pipeline is asked for again. The fast-linked pipeline is kept until
//!   the last [`Pipeline`] sharing it is dropped: a command buffer
//!   recorded before the swap may still use it, and a D3D12 pipeline
//!   state is only released by its owner once nothing in flight uses it,
//!   so tying the two lifetimes is enough and needs no fence.
//! * `Libraries`: the driver does not say its links are fast, so the link
//!   is the optimised one, on the calling thread. The libraries are still
//!   compiled once each.
//! * `Whole`: every pipeline is compiled whole.
//!
//! Each library, optimised link, whole pipeline and compute pipeline is
//! made with a `VkPipelineCache` of its own, filled from [`super::store`],
//! and its cache data is kept when the driver had to compile ([`Origin`]).
//!
//! Where the store has an entry and the device has
//! `VK_EXT_shader_module_identifier`, a compute or whole pipeline is first
//! made from its shaders' identifiers alone, with
//! `FAIL_ON_PIPELINE_COMPILE_REQUIRED`: the driver finds it in the cache
//! without the SPIR-V. A driver keeps something of every module it is
//! handed for the rest of the run (the AMD one this was written on about
//! the module's size again, destroyed or not), and the store's loads are
//! nearly every pipeline of a run. Where the driver would have to compile,
//! it is made again from the modules. Libraries are made from modules: a
//! library made by identifier links only with
//! `FAIL_ON_PIPELINE_COMPILE_REQUIRED` (VUID-VkPipelineLibraryCreateInfoKHR-
//! pLibraries-06855), so its optimised link could never be compiled.

use std::collections::{HashMap, VecDeque};
use std::ffi::CStr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ash::vk;
use ash::vk::Handle;
use larp_bind::Stage;

use super::desc::{ComputeDesc, Geometry, GraphicsDesc, LineMode, Shader, StaticSampler};
use super::dynamic::{DrawValues, Functions, States, record, states_of};
use super::layout::{DescriptorMode, HeapCapacity, Heaps, PipelineLayout, StaticSet};
use super::split::{Dynamics, Flavour, Hasher, Key, Part, Parts, dynamic_states, split};
use super::store::{CacheIdentity, Found, Store, StoreCounts};
use crate::caps::LinkMode;
use crate::device::Device;

const MAIN: &CStr = c"main";

/// The most optimised links waiting to be made ([`Engine::wanted`]).
pub const QUEUED: usize = 1024;

/// One load from the store in this many has its pipeline cache read back
/// to check the driver took the entry ([`Shared::cached`]).
const CHECK_LOADS: u64 = 16;

/// The times an optimised link is tried before its fast link is kept for
/// good.
const OPTIMISE_ATTEMPTS: u8 = 3;

/// How an engine is made. The defaults follow the device.
#[derive(Clone, Debug, Default)]
pub struct EngineOptions {
    /// Forces a link mode (tests); `None`: the device's
    /// ([`crate::Caps::link_mode`]). `FastLink` and `Libraries` need the
    /// library extension.
    pub link_mode: Option<LinkMode>,
    /// Forces a descriptor mode; `None`: [`DescriptorMode::of`].
    pub descriptors: Option<DescriptorMode>,
    /// Forces fewer dynamic states than the device offers (tests);
    /// `None`: [`Dynamics::of`]. Must not ask for more than the device has.
    pub dynamics: Option<Dynamics>,
    /// The pipelines folder: compiled work is kept in its scope folder
    /// ([`crate::Identity::scope`]). `None`: in this process only.
    pub pipelines_dir: Option<PathBuf>,
    /// A run under a capture tool: a scope of its own.
    pub capture: bool,
    /// Threads making optimised links; 0: a quarter of the cores, at
    /// least one; [`NO_OPTIMISERS`]: none, every pipeline stays
    /// fast-linked.
    pub optimisers: usize,
    pub heap_capacity: HeapCapacity,
    /// Every request makes a pipeline of its own, as a host that compiles
    /// whole pipelines from static state does (measurements); off, those
    /// whose parts are the same share one.
    pub no_link_sharing: bool,
}

/// [`EngineOptions::optimisers`] for no optimised links at all.
pub const NO_OPTIMISERS: usize = usize::MAX;

/// Things made once while something holds them, by key: one making for
/// callers asking at once, a [`Weak`] kept so a thing goes with its last
/// holder.
type Sharing<V> = Mutex<HashMap<Key, Arc<OnceLock<Result<Weak<V>, Arc<str>>>>>>;

/// The thing of `key` in `map` while one is held, else made by `make`;
/// whether it was there. Callers asking for one at once wait for one
/// making; a failure is handed to them and forgotten.
fn share<V>(
    map: &Sharing<V>,
    key: Key,
    make: impl FnOnce() -> Result<V>,
) -> Result<(Arc<V>, bool)> {
    let mut make = Some(make);
    loop {
        let slot = map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_default()
            .clone();
        let mut strong = None;
        let result = slot.get_or_init(|| {
            let make = make.take().expect("made once");
            match make() {
                Ok(v) => {
                    let v = Arc::new(v);
                    let weak = Arc::downgrade(&v);
                    strong = Some(v);
                    Ok(weak)
                }
                Err(e) => Err(format!("{e:#}").into()),
            }
        });
        if let Some(v) = strong {
            return Ok((v, false));
        }
        let found = match result {
            Ok(weak) => weak.upgrade(),
            Err(_) => None,
        };
        if let Some(v) = found {
            return Ok((v, true));
        }
        // Failed, or every holder let it go: forget the slot.
        let mut held = map.lock().unwrap_or_else(|e| e.into_inner());
        if held.get(&key).is_some_and(|s| Arc::ptr_eq(s, &slot)) {
            held.remove(&key);
        }
        drop(held);
        if let Err(e) = result {
            return Err(anyhow!("{e}"));
        }
        if make.is_none() {
            bail!("a pipeline made here was let go at once");
        }
    }
}

/// Each made thing at most once, however many ask at once.
struct Slots<V> {
    map: Mutex<HashMap<Key, Arc<OnceLock<Result<Arc<V>, Arc<str>>>>>>,
}

impl<V> Default for Slots<V> {
    fn default() -> Self {
        Self {
            map: Mutex::default(),
        }
    }
}

impl<V> Slots<V> {
    /// The thing of `key`, made by `make` if no caller made it or is
    /// making it; whether this call made it. A caller that finds it being
    /// made waits for it. A failure is handed to every caller waiting for
    /// it and forgotten, so a later call tries again.
    fn get(&self, key: Key, make: impl FnOnce() -> Result<V>) -> (Result<Arc<V>>, bool) {
        let slot = self
            .map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_default()
            .clone();
        let mut made = false;
        let result = slot.get_or_init(|| {
            made = true;
            make().map(Arc::new).map_err(|e| format!("{e:#}").into())
        });
        match result {
            Ok(v) => (Ok(v.clone()), made),
            Err(e) => {
                let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
                if map.get(&key).is_some_and(|s| Arc::ptr_eq(s, &slot)) {
                    map.remove(&key);
                }
                (Err(anyhow!("{e}")), made)
            }
        }
    }
}

/// A compiled pipeline library.
struct Library {
    raw: vk::Pipeline,
    device: Arc<Device>,
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the engine's cache and the pipelines linked from it hold
        // a library; once none does, nothing links with it.
        unsafe { self.device.raw().destroy_pipeline(self.raw, None) };
    }
}

/// How many and how long.
#[derive(Default)]
struct Timed {
    n: AtomicU64,
    ns: AtomicU64,
}

impl Timed {
    fn add(&self, since: Instant) {
        self.n.fetch_add(1, Relaxed);
        self.ns
            .fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    fn get(&self) -> Count {
        Count {
            n: self.n.load(Relaxed),
            ms: self.ns.load(Relaxed) as f64 / 1e6,
        }
    }
}

/// A count and the milliseconds spent on it, summed over threads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Count {
    pub n: u64,
    pub ms: f64,
}

/// Where something made with a pipeline cache of its own came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The driver compiled it; its cache data is kept.
    Compiled,
    /// From a stored entry the driver took: the cache it was made with
    /// came back as it went in (or the driver said it hit). A driver need
    /// not say so in `VkPipelineCreationFeedback`; the AMD driver this was
    /// written on never sets `APPLICATION_PIPELINE_CACHE_HIT`.
    Loaded,
    /// The driver kept nothing of it in the pipeline cache (its data is an
    /// empty cache's): nothing to keep and nothing to load. On the AMD
    /// driver this was written on, vertex input and fragment output
    /// libraries and every linked pipeline are so, and so is a library the
    /// driver found in its own shader cache (it adds to an application's
    /// cache only what it compiles).
    Uncached,
}

/// What became of the things of one kind.
#[derive(Default)]
struct Outcomes {
    compiled: Timed,
    loaded: Timed,
    uncached: Timed,
}

impl Outcomes {
    fn add(&self, origin: Origin, since: Instant) {
        match origin {
            Origin::Compiled => &self.compiled,
            Origin::Loaded => &self.loaded,
            Origin::Uncached => &self.uncached,
        }
        .add(since)
    }

    fn get(&self) -> Made {
        Made {
            compiled: self.compiled.get(),
            loaded: self.loaded.get(),
            uncached: self.uncached.get(),
        }
    }
}

/// The things of one kind made, by [`Origin`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Made {
    pub compiled: Count,
    pub loaded: Count,
    pub uncached: Count,
}

impl Made {
    pub fn n(&self) -> u64 {
        self.compiled.n + self.loaded.n + self.uncached.n
    }

    pub fn ms(&self) -> f64 {
        self.compiled.ms + self.loaded.ms + self.uncached.ms
    }
}

#[derive(Default)]
struct Counters {
    libraries: [Outcomes; 4],
    reused: [AtomicU64; 4],
    pipelines: AtomicU64,
    shared_links: AtomicU64,
    fast_links: Timed,
    optimised: Outcomes,
    /// From a fast-linked pipeline's first draw to its optimised link
    /// taking its place, and the longest such (µs).
    on_fast_link: Timed,
    on_fast_link_max_us: AtomicU64,
    inline_links: Outcomes,
    whole: Outcomes,
    compute: Outcomes,
    shared_computes: AtomicU64,
    optimise_dropped: AtomicU64,
    optimise_failed: AtomicU64,
    /// Made from their shaders' identifiers ([`Shared::cached`]).
    by_identifier: AtomicU64,
    refused: AtomicU64,
    /// Draws recorded through fast links, and through final pipelines.
    draws: [AtomicU64; 2],
}

/// What an engine did since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    /// Libraries made, by [`Part::index`].
    pub libraries: [Made; 4],
    /// Library requests served by a library made (or being made) by
    /// another request.
    pub libraries_reused: [u64; 4],
    /// Graphics pipelines handed out.
    pub pipelines: u64,
    /// Of them, those whose parts another one had: they share its linked
    /// (or whole) pipeline.
    pub shared_links: u64,
    /// Links without optimisation (`FastLink`).
    pub fast_links: Count,
    /// Optimised links made behind the fast ones (`FastLink`), of the
    /// pipelines something asked to draw with ([`Engine::wanted`]).
    pub optimised: Made,
    /// Requests for an optimised link let go with [`QUEUED`] waiting
    /// (the least drawn of them).
    pub optimise_dropped: u64,
    /// Optimised links that failed (each tried up to three times).
    pub optimise_failed: u64,
    /// Compute and whole pipelines made from the store by their shaders'
    /// identifiers, no SPIR-V handed to the driver.
    pub by_identifier: u64,
    /// Optimised links on the calling thread (`Libraries`).
    pub inline_links: Made,
    /// Whole graphics pipelines (`Whole`).
    pub whole: Made,
    pub compute: Made,
    /// Compute pipelines handed out that share another's `VkPipeline`
    /// (the same shader and samplers).
    pub shared_computes: u64,
    /// Stored entries the driver did not take whole.
    pub refused: u64,
    /// Graphics draws recorded through a fast link (`FastLink`, its
    /// optimised one not yet made), by lists let go of since.
    pub draws_fast: u64,
    /// Graphics draws recorded through a final pipeline (optimised,
    /// whole, linked with optimisation).
    pub draws_final: u64,
    /// Fast-linked pipelines whose optimised link took their place, and
    /// the milliseconds from each one's first draw to then, summed.
    pub on_fast_link: Count,
    /// The longest of those.
    pub on_fast_link_max_ms: f64,
    pub store: StoreCounts,
}

impl Counts {
    /// Libraries made, of every part.
    pub fn libraries_made(&self) -> u64 {
        self.libraries.iter().map(Made::n).sum()
    }

    /// What the driver compiled that the store did not have: the work a
    /// second run on the same scope does not do again.
    pub fn compiled(&self) -> u64 {
        self.libraries.iter().map(|m| m.compiled.n).sum::<u64>()
            + self.optimised.compiled.n
            + self.inline_links.compiled.n
            + self.whole.compiled.n
            + self.compute.compiled.n
    }

    /// What was made from the store.
    pub fn loaded(&self) -> u64 {
        self.libraries.iter().map(|m| m.loaded.n).sum::<u64>()
            + self.optimised.loaded.n
            + self.inline_links.loaded.n
            + self.whole.loaded.n
            + self.compute.loaded.n
    }
}

/// The optimised links waiting and running.
#[derive(Default)]
struct Queue {
    jobs: VecDeque<Weak<Linked>>,
    running: usize,
    stop: bool,
}

struct Shared {
    device: Arc<Device>,
    mode: LinkMode,
    share_links: bool,
    descriptors: DescriptorMode,
    dynamics: Dynamics,
    flavour: Flavour,
    heaps: Arc<Heaps>,
    dbuf: Option<ash::ext::descriptor_buffer::Device>,
    eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    vertex_input: Option<ash::ext::vertex_input_dynamic_state::Device>,
    /// `VK_EXT_shader_module_identifier`'s functions where the device has
    /// it: loads from the store by identifier ([`Shared::cached`]).
    identifiers: Option<ash::ext::shader_module_identifier::Device>,
    /// `minSubgroupSize`, `maxSubgroupSize`, `requiredSubgroupSizeStages`.
    subgroups: (u32, u32, vk::ShaderStageFlags),
    static_sets: Slots<StaticSet>,
    layouts: Slots<PipelineLayout>,
    /// Libraries by key while a linked pipeline holds them: a library
    /// goes with the last link made from it (the store keeps its compiled
    /// data, so one asked for again is loaded, not compiled).
    libraries: Sharing<Library>,
    /// Linked (or whole) pipelines by the key of their parts, while a
    /// [`Pipeline`] holds them.
    links: Sharing<Linked>,
    /// Compute pipelines by the key of their shader and samplers, while a
    /// [`Pipeline`] holds them.
    computes: Sharing<Owned>,
    store: Store,
    /// The data of an empty pipeline cache: what the driver gives for a
    /// cache it kept nothing in.
    empty_cache: Vec<u8>,
    counts: Counters,
    queue: Mutex<Queue>,
    /// Signalled when a job is queued or the workers are to stop.
    work: Condvar,
    /// Signalled when a job ends.
    done: Condvar,
    /// The fragment shader of a library without a pixel shader
    /// (VUID-VkGraphicsPipelineCreateInfo-flags-06644: a fragment shader
    /// library has a stage).
    empty_fs: Arc<Shader>,
}

/// Makes pipelines on one device.
pub struct Engine {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Engine {
    pub fn new(device: Arc<Device>, options: EngineOptions) -> Result<Self> {
        let caps = *device.caps();
        let mode = options.link_mode.unwrap_or_else(|| caps.link_mode());
        ensure!(
            mode == LinkMode::Whole || caps.graphics_pipeline_library,
            "link mode {mode:?} needs VK_EXT_graphics_pipeline_library"
        );
        let descriptors = options
            .descriptors
            .unwrap_or_else(|| DescriptorMode::of(&caps));
        ensure!(
            descriptors == DescriptorMode::Classic
                || (caps.descriptor_buffer && caps.mutable_descriptor_type),
            "descriptor buffers need VK_EXT_descriptor_buffer and VK_EXT_mutable_descriptor_type"
        );
        let offered = Dynamics::of(&caps);
        let dynamics = options
            .dynamics
            .unwrap_or_else(|| chosen(offered, device.adapter.identity.driver_id));
        ensure!(
            subset(&dynamics, &offered),
            "dynamic states asked for that the device lacks: {dynamics:?} of {offered:?}"
        );
        let instance = device.instance().raw();
        let raw = device.raw();
        let dbuf = (descriptors == DescriptorMode::Buffer)
            .then(|| ash::ext::descriptor_buffer::Device::new(instance, raw));
        let eds3 = (caps.dynamic_state3 != Default::default())
            .then(|| ash::ext::extended_dynamic_state3::Device::new(instance, raw));
        let vertex_input = caps
            .vertex_input_dynamic_state
            .then(|| ash::ext::vertex_input_dynamic_state::Device::new(instance, raw));
        let identifiers = caps
            .shader_module_identifier
            .then(|| ash::ext::shader_module_identifier::Device::new(instance, raw));
        let subgroups = {
            let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v13);
            // SAFETY: the device's physical device, a live chain.
            unsafe { instance.get_physical_device_properties2(device.adapter.physical, &mut p2) };
            (
                v13.min_subgroup_size,
                v13.max_subgroup_size,
                v13.required_subgroup_size_stages,
            )
        };
        let heaps = Arc::new(Heaps::new(
            device.clone(),
            descriptors,
            options.heap_capacity,
            dbuf.as_ref(),
        )?);
        let flavour = Flavour {
            descriptor_buffer: descriptors == DescriptorMode::Buffer,
            retain: mode != LinkMode::Whole,
            independent_sets: caps.graphics_pipeline_library,
            mesh: caps.mesh_shader,
        };
        let identity = &device.adapter.identity;
        // Pipelines compiled for a device with robust access lie apart
        // from those without: the scope is the identity's, and stricter.
        let scope = identity.scope(options.capture).map(|s| {
            if caps.robust_buffer_access2 || caps.robust_image_access2 {
                format!("{s}-robust")
            } else {
                s
            }
        });
        let store = Store::new(
            options.pipelines_dir.as_deref(),
            scope.as_deref(),
            CacheIdentity::from(identity),
        );
        let empty_cache = {
            let raw = device.raw();
            // SAFETY: a plain creation, read and destroyed here.
            unsafe {
                let cache = raw
                    .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                    .context("vkCreatePipelineCache failed")?;
                let data = raw.get_pipeline_cache_data(cache).unwrap_or_default();
                raw.destroy_pipeline_cache(cache, None);
                data
            }
        };
        let empty_fs = Arc::new(Shader::new(
            Stage::Pixel,
            empty_fragment_shader(),
            larp_bind::block(Stage::Pixel, &[]),
        ));
        let shared = Arc::new(Shared {
            device,
            mode,
            share_links: !options.no_link_sharing,
            descriptors,
            dynamics,
            flavour,
            heaps,
            dbuf,
            eds3,
            vertex_input,
            identifiers,
            subgroups,
            static_sets: Slots::default(),
            layouts: Slots::default(),
            libraries: Mutex::default(),
            links: Mutex::default(),
            computes: Mutex::default(),
            store,
            empty_cache,
            counts: Counters::default(),
            queue: Mutex::default(),
            work: Condvar::new(),
            done: Condvar::new(),
            empty_fs,
        });
        let mut workers = Vec::new();
        if mode == LinkMode::FastLink {
            let n = match options.optimisers {
                0 => (std::thread::available_parallelism().map_or(4, |n| n.get()) / 4).max(1),
                NO_OPTIMISERS => 0,
                n => n,
            };
            for i in 0..n {
                let shared = shared.clone();
                let worker = std::thread::Builder::new()
                    .name(format!("larp-vk-optimise-{i}"))
                    .spawn(move || optimiser(shared))
                    .context("no thread for optimised links")?;
                workers.push(worker);
            }
        }
        tracing::info!(
            link = ?mode,
            descriptors = ?descriptors,
            dynamics = ?dynamics,
            optimisers = workers.len(),
            store = ?shared.store.dir(),
            "vulkan pipelines: engine made"
        );
        Ok(Self { shared, workers })
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.shared.device
    }

    pub fn link_mode(&self) -> LinkMode {
        self.shared.mode
    }

    pub fn descriptor_mode(&self) -> DescriptorMode {
        self.shared.descriptors
    }

    pub fn dynamics(&self) -> Dynamics {
        self.shared.dynamics
    }

    /// The flags every library is made with, as the keys see them.
    pub fn flavour(&self) -> Flavour {
        self.shared.flavour
    }

    /// The heaps' set layouts and descriptor sizes.
    pub fn heaps(&self) -> &Heaps {
        &self.shared.heaps
    }

    /// `VK_EXT_descriptor_buffer`'s functions in buffer mode.
    pub fn descriptor_buffer(&self) -> Option<&ash::ext::descriptor_buffer::Device> {
        self.shared.dbuf.as_ref()
    }

    /// The keys of `desc`'s libraries on this engine.
    pub fn parts(&self, desc: &GraphicsDesc) -> Parts {
        split(desc, &self.shared.dynamics, self.shared.flavour)
    }

    /// The layout of a graphics pipeline whose first stage has `first`'s
    /// immediate samplers and pixel stage `pixel`'s.
    pub fn graphics_layout(
        &self,
        first: &[StaticSampler],
        pixel: &[StaticSampler],
    ) -> Result<Arc<PipelineLayout>> {
        self.shared.graphics_layout(first, pixel)
    }

    /// The layout of a compute pipeline with the stage's immediate
    /// samplers.
    pub fn compute_layout(&self, samplers: &[StaticSampler]) -> Result<Arc<PipelineLayout>> {
        self.shared.compute_layout(samplers)
    }

    /// A graphics pipeline (`CreateGraphicsPipelineState`,
    /// `CreatePipelineState`), made as the engine's [`LinkMode`] says.
    pub fn graphics(&self, desc: &GraphicsDesc) -> Result<Pipeline> {
        let s = &self.shared;
        s.check(desc)?;
        let first = desc.geometry.shader();
        let pixel_samplers = desc
            .pixel
            .as_ref()
            .map_or(&[][..], |p| &p.static_samplers[..]);
        let layout = s.graphics_layout(&first.static_samplers, pixel_samplers)?;
        let parts = self.parts(desc);
        let states: Vec<vk::DynamicState> = Part::ALL
            .iter()
            .flat_map(|&p| dynamic_states(p, desc, &s.dynamics))
            .collect();
        let what = match s.mode {
            LinkMode::FastLink => "fast",
            LinkMode::Libraries => "optimised",
            LinkMode::Whole => "whole",
        };
        let (linked, shared) = if s.share_links {
            s.linked(parts.pipeline(what), || {
                s.make_linked(desc, parts, layout.clone())
            })?
        } else {
            (Arc::new(s.make_linked(desc, parts, layout.clone())?), false)
        };
        s.counts.pipelines.fetch_add(1, Relaxed);
        if shared {
            s.counts.shared_links.fetch_add(1, Relaxed);
        }
        Ok(Pipeline {
            inner: Arc::new(Inner {
                layout,
                kind: Kind::Graphics {
                    linked,
                    // Its libraries are made: the modules are not needed
                    // again (a pipeline made later brings its own).
                    desc: Box::new(desc.without_code()),
                    mask: states_of(&states),
                    states,
                },
            }),
        })
    }

    /// Whether making `desc` would compile nothing: every part the driver
    /// compiles is kept (in the store, on disk or queued for it): the
    /// shader libraries (`FastLink`), with their optimised link
    /// (`Libraries`), or the whole pipeline (`Whole`). The interface
    /// libraries keep nothing (their driver data is empty) and are made in
    /// microseconds; they count as kept.
    pub fn stored(&self, desc: &GraphicsDesc) -> bool {
        self.kept(&self.kept_names(desc))
    }

    /// The store's names of what [`Engine::stored`] asks for of `desc`:
    /// its pre-rasterization and fragment libraries and its optimised
    /// link (`Libraries`), the libraries (`FastLink`) or the whole
    /// pipeline (`Whole`), joined by `+`. What a warm start asks
    /// [`Engine::kept`] for without describing the pipeline again
    /// (`larp-gpu`'s warm manifest).
    pub fn kept_names(&self, desc: &GraphicsDesc) -> String {
        let parts = self.parts(desc);
        let names: Vec<String> = match self.shared.mode {
            LinkMode::Whole => vec![parts.pipeline("whole").name()],
            mode => [Part::PreRaster, Part::Fragment]
                .iter()
                .filter_map(|&p| parts.get(p))
                .chain((mode == LinkMode::Libraries).then(|| parts.pipeline("optimised")))
                .map(|k| k.name())
                .collect(),
        };
        names.join("+")
    }

    /// Whether every entry of `names` ([`Engine::kept_names`]) is kept in
    /// the store; `false` for none, or a name that is not one.
    pub fn kept(&self, names: &str) -> bool {
        let mut any = false;
        for name in names.split('+') {
            if name.len() != 32 || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
                return false;
            }
            if !self.shared.store.has(name) {
                return false;
            }
            any = true;
        }
        any
    }

    /// What the names of [`Engine::kept_names`] follow from beyond a
    /// pipeline's description and the store's scope: the link mode, the
    /// descriptor mode, the dynamic states and the libraries' flavour.
    pub fn naming(&self) -> String {
        let s = &self.shared;
        format!(
            "{:?} {:?} {:?} {:?}",
            s.mode, s.descriptors, s.dynamics, s.flavour
        )
    }

    /// A compute pipeline (`CreateComputePipelineState`). Identical
    /// descriptions (shader and immediate samplers) share one `VkPipeline`
    /// while one of them is held, as graphics pipelines share a link; its
    /// compiled data is kept in the store and taken from it by the next
    /// engine on the scope. Pipelines of different descriptions are made at
    /// once on the threads that ask, under no shared lock.
    pub fn compute(&self, desc: &ComputeDesc) -> Result<Pipeline> {
        let s = &self.shared;
        let shader = &desc.shader;
        ensure!(
            shader.stage == Stage::Compute,
            "a compute pipeline of a {:?} shader",
            shader.stage
        );
        let layout = s.compute_layout(&shader.static_samplers)?;
        let mut h = Hasher::new("compute", s.flavour);
        h.shader(shader);
        h.samplers(&shader.static_samplers);
        let key = h.finish();
        let make = || {
            let began = Instant::now();
            let (raw, origin) = s.cached(key, true, |cache, by_id| {
                s.create_compute(shader, &layout, cache, by_id)
            })?;
            s.counts.compute.add(origin, began);
            Ok(Owned {
                raw,
                device: s.device.clone(),
            })
        };
        let (owned, shared) = if s.share_links {
            share(&s.computes, key, make)?
        } else {
            (Arc::new(make()?), false)
        };
        if shared {
            s.counts.shared_computes.fetch_add(1, Relaxed);
        }
        Ok(Pipeline {
            inner: Arc::new(Inner {
                layout,
                kind: Kind::Compute(owned),
            }),
        })
    }

    /// Binds `pipeline` on `cmd` and sets every dynamic state it declares
    /// ([`record`]).
    ///
    /// # Safety
    /// `cmd` is recording on the engine's device, inside a rendering
    /// scope for a graphics pipeline.
    pub unsafe fn bind(&self, cmd: vk::CommandBuffer, pipeline: &Pipeline, draw: &DrawValues<'_>) {
        // SAFETY: the caller's word.
        unsafe {
            self.shared.device.raw().cmd_bind_pipeline(
                cmd,
                pipeline.bind_point(),
                pipeline.handle(),
            );
            self.record_dynamic(cmd, pipeline, draw);
        }
    }

    /// Sets every dynamic state `pipeline` declares, from its description
    /// and `draw`. Nothing for a compute pipeline.
    ///
    /// # Safety
    /// `cmd` is recording on the engine's device.
    pub unsafe fn record_dynamic(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: &Pipeline,
        draw: &DrawValues<'_>,
    ) {
        let Kind::Graphics { desc, states, .. } = &pipeline.inner.kind else {
            return;
        };
        // SAFETY: the caller's word.
        unsafe { self.record_states(cmd, desc, states, None, draw) };
    }

    /// Sets those of the dynamic states `pipeline` declares that are in
    /// `only`, as [`Engine::record_dynamic`] sets all of them, and binds
    /// `draw`'s vertex buffers where it gives any: what a draw changed since
    /// all of them were set. Nothing for a compute pipeline.
    ///
    /// # Safety
    /// As [`Engine::record_dynamic`].
    pub unsafe fn record_dynamic_only(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: &Pipeline,
        only: &[vk::DynamicState],
        draw: &DrawValues<'_>,
    ) {
        // SAFETY: the caller's word.
        unsafe { self.record_dynamic_mask(cmd, pipeline, states_of(only), draw) };
    }

    /// [`Engine::record_dynamic_only`] of the states whose bits are in
    /// `only` ([`super::dynamic::state_bit`]).
    ///
    /// # Safety
    /// As [`Engine::record_dynamic`].
    pub unsafe fn record_dynamic_mask(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: &Pipeline,
        only: States,
        draw: &DrawValues<'_>,
    ) {
        let Kind::Graphics { desc, states, .. } = &pipeline.inner.kind else {
            return;
        };
        // SAFETY: the caller's word.
        unsafe { self.record_states(cmd, desc, states, Some(only), draw) };
    }

    /// # Safety
    /// As [`Engine::record_dynamic`]; `states` are of a pipeline of `desc`.
    unsafe fn record_states(
        &self,
        cmd: vk::CommandBuffer,
        desc: &GraphicsDesc,
        states: &[vk::DynamicState],
        only: Option<States>,
        draw: &DrawValues<'_>,
    ) {
        let s = &self.shared;
        let caps = s.device.caps();
        let f = Functions {
            device: s.device.raw(),
            eds3: s.eds3.as_ref(),
            vertex_input: s.vertex_input.as_ref(),
            depth_bounds: caps.depth_bounds,
            wide_lines: caps.wide_lines,
            viewports: if caps.multi_viewport {
                caps.max_viewports.max(1)
            } else {
                1
            },
            null_descriptor: caps.null_descriptor,
        };
        // SAFETY: the caller's word; the engine has every function a state
        // it declares needs.
        unsafe { record(&f, cmd, desc, states, only, draw) };
    }

    /// Buffer mode: points sets 0..=7 of `layout` at the heaps: every view
    /// set at `views` (an index into the buffers bound with
    /// `vkCmdBindDescriptorBuffersEXT`, and an offset), the sampler set at
    /// `samplers`, and an acceleration structure set of its own at
    /// `acceleration` where [`Heaps::acceleration`] is
    /// [`super::layout::AccelerationHeap::Own`] (else it goes with the
    /// views).
    ///
    /// # Safety
    /// `cmd` is recording on the engine's device with those buffers bound;
    /// offsets are multiples of [`Heaps::offset_alignment`].
    pub unsafe fn set_heap_offsets(
        &self,
        cmd: vk::CommandBuffer,
        layout: &PipelineLayout,
        views: (u32, u64),
        samplers: (u32, u64),
        acceleration: Option<(u32, u64)>,
    ) -> Result<()> {
        let dbuf = self
            .shared
            .dbuf
            .as_ref()
            .context("heap offsets in classic descriptor mode")?;
        let mut indices = [views.0; 8];
        let mut offsets = [views.1; 8];
        indices[larp_bind::SAMPLER_SET as usize] = samplers.0;
        offsets[larp_bind::SAMPLER_SET as usize] = samplers.1;
        if let (super::layout::AccelerationHeap::Own { .. }, Some(a)) =
            (self.shared.heaps.acceleration, acceleration)
        {
            let at = larp_bind::HeapKind::AccelerationStructure.set() as usize;
            indices[at] = a.0;
            offsets[at] = a.1;
        }
        // SAFETY: the caller's word.
        unsafe {
            dbuf.cmd_set_descriptor_buffer_offsets(
                cmd,
                layout.bind_point,
                layout.raw,
                0,
                &indices,
                &offsets,
            )
        };
        Ok(())
    }

    /// Something draws with `pipeline`: its optimised link is made behind
    /// (`FastLink`), once. Nothing for another mode, a compute pipeline,
    /// or one asked for already (a relaxed load then). With [`QUEUED`]
    /// waiting, the least drawn of them is let go (asked for again at its
    /// next draw); the workers take the most drawn first.
    pub fn wanted(&self, pipeline: &Pipeline) {
        let s = &self.shared;
        let Kind::Graphics { linked, .. } = &pipeline.inner.kind else {
            return;
        };
        if s.mode != LinkMode::FastLink
            || self.workers.is_empty()
            || linked.queued.load(Relaxed)
            || linked.queued.swap(true, Relaxed)
        {
            return;
        }
        linked.asked.get_or_init(Instant::now);
        let mut queue = s.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.jobs.len() >= QUEUED
            && let Some(least) = take_job(&mut queue.jobs, false)
        {
            // Asked for again at its next draw.
            if let Some(l) = least.upgrade() {
                l.queued.store(false, Relaxed);
            }
            s.counts.optimise_dropped.fetch_add(1, Relaxed);
        }
        queue.jobs.push_back(Arc::downgrade(linked));
        s.work.notify_one();
    }

    /// A list let go of recorded `fast` draws with `pipeline`'s fast link
    /// and `other` with its final pipeline.
    pub fn drawn(&self, pipeline: &Pipeline, fast: u32, other: u32) {
        let c = &self.shared.counts;
        c.draws[0].fetch_add(u64::from(fast), Relaxed);
        c.draws[1].fetch_add(u64::from(other), Relaxed);
        if let Kind::Graphics { linked, .. } = &pipeline.inner.kind {
            linked.drawn.fetch_add(u64::from(fast + other), Relaxed);
        }
    }

    /// Waits until every optimised link queued so far is made.
    pub fn wait_optimised(&self) {
        let s = &self.shared;
        let mut queue = s.queue.lock().unwrap_or_else(|e| e.into_inner());
        while !queue.jobs.is_empty() || queue.running > 0 {
            if self.workers.is_empty() {
                return;
            }
            queue = s.done.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until everything kept is on disk.
    pub fn flush(&self) {
        self.shared.store.flush();
    }

    /// The scope's folder compiled work is kept in, if any.
    pub fn store_dir(&self) -> Option<&std::path::Path> {
        self.shared.store.dir()
    }

    /// What the engine did since it was made.
    pub fn counts(&self) -> Counts {
        let c = &self.shared.counts;
        Counts {
            libraries: std::array::from_fn(|i| c.libraries[i].get()),
            libraries_reused: std::array::from_fn(|i| c.reused[i].load(Relaxed)),
            pipelines: c.pipelines.load(Relaxed),
            shared_links: c.shared_links.load(Relaxed),
            fast_links: c.fast_links.get(),
            optimised: c.optimised.get(),
            inline_links: c.inline_links.get(),
            whole: c.whole.get(),
            compute: c.compute.get(),
            shared_computes: c.shared_computes.load(Relaxed),
            optimise_dropped: c.optimise_dropped.load(Relaxed),
            optimise_failed: c.optimise_failed.load(Relaxed),
            by_identifier: c.by_identifier.load(Relaxed),
            refused: c.refused.load(Relaxed),
            draws_fast: c.draws[0].load(Relaxed),
            draws_final: c.draws[1].load(Relaxed),
            on_fast_link: c.on_fast_link.get(),
            on_fast_link_max_ms: c.on_fast_link_max_us.load(Relaxed) as f64 / 1e3,
            store: self.shared.store.counts(),
        }
    }

    /// The libraries alive: those a pipeline linked from them holds.
    pub fn library_count(&self) -> usize {
        self.shared
            .libraries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|slot| {
                slot.get()
                    .and_then(|r| r.as_ref().ok())
                    .is_some_and(|w| w.strong_count() > 0)
            })
            .count()
    }

    /// Linked (or whole) graphics pipelines and compute pipelines held.
    pub fn held_counts(&self) -> (usize, usize) {
        fn alive<V>(map: &Sharing<V>) -> usize {
            map.lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .filter(|slot| {
                    slot.get()
                        .and_then(|r| r.as_ref().ok())
                        .is_some_and(|w| w.strong_count() > 0)
                })
                .count()
        }
        (alive(&self.shared.links), alive(&self.shared.computes))
    }

    /// Says the counts in the log, and what memory is held by what.
    pub fn log_counts(&self) {
        let (links_held, computes_held) = self.held_counts();
        let (spirv_bytes, shaders) = super::desc::spirv_held();
        tracing::info!(
            memory = %crate::d3d12::memory::live::summary(),
            libraries_held = self.library_count(),
            links_held,
            computes_held,
            shaders,
            spirv_mib = spirv_bytes >> 20,
            "vulkan memory held"
        );
        let c = self.counts();
        tracing::info!(
            pipelines = c.pipelines,
            shared_links = c.shared_links,
            libraries_compiled = ?c.libraries.map(|m| m.compiled.n),
            libraries_loaded = ?c.libraries.map(|m| m.loaded.n),
            libraries_uncached = ?c.libraries.map(|m| m.uncached.n),
            libraries_reused = ?c.libraries_reused,
            library_ms = format_args!("{:.0}", c.libraries.iter().map(Made::ms).sum::<f64>()),
            library_compiled_ms = format_args!("{:.0}", c.libraries.iter().map(|m| m.compiled.ms).sum::<f64>()),
            fast_links = c.fast_links.n,
            fast_link_ms = format_args!("{:.0}", c.fast_links.ms),
            optimised = c.optimised.n(),
            optimised_ms = format_args!("{:.0}", c.optimised.ms()),
            optimised_compiled = c.optimised.compiled.n,
            optimised_compiled_ms = format_args!("{:.0}", c.optimised.compiled.ms),
            inline_links = c.inline_links.n(),
            whole = c.whole.n(),
            compute = c.compute.n(),
            compute_ms = format_args!("{:.0}", c.compute.ms()),
            shared_computes = c.shared_computes,
            by_identifier = c.by_identifier,
            refused = c.refused,
            optimise_dropped = c.optimise_dropped,
            optimise_failed = c.optimise_failed,
            draws_fast = c.draws_fast,
            draws_final = c.draws_final,
            on_fast_link_mean_ms = format_args!("{:.0}", c.on_fast_link.ms / c.on_fast_link.n.max(1) as f64),
            on_fast_link_max_ms = format_args!("{:.0}", c.on_fast_link_max_ms),
            written = c.store.written,
            "vulkan pipelines since the engine was made"
        );
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.stop = true;
            queue.jobs.clear();
        }
        self.shared.work.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// The states an engine makes dynamic by default of those the device
/// offers: all of them, but the vertex input on AMD's own driver. That
/// driver keeps nothing in the pipeline cache it is given for an optimised
/// link of a vertex pipeline whose vertex input is set at the draw (and
/// keeps those of mesh pipelines, and of vertex pipelines whose input is
/// in their vertex input library): every such link was compiled again at
/// every start, some 460 of them in a session at about 220 ms of the
/// driver's each, where one from the store takes a millisecond
/// (`tests/pipeline_timing.rs`,
/// `optimised_links_of_vertex_pipelines_with_and_without_dynamic_vertex_input`).
/// The input in the library makes a vertex input library per input layout
/// rather than per primitive class (made in microseconds, nothing to
/// keep), and only the strides are set at the draw.
fn chosen(offered: Dynamics, driver: i32) -> Dynamics {
    Dynamics {
        vertex_input: offered.vertex_input && driver != vk::DriverId::AMD_PROPRIETARY.as_raw(),
        ..offered
    }
}

fn subset(a: &Dynamics, b: &Dynamics) -> bool {
    let pairs = [
        (a.vertex_input, b.vertex_input),
        (a.clip_control, b.clip_control),
        (a.depth_clamp, b.depth_clamp),
        (a.depth_clip, b.depth_clip),
        (a.conservative, b.conservative),
        (a.samples, b.samples),
        (a.sample_mask, b.sample_mask),
        (a.alpha_to_coverage, b.alpha_to_coverage),
        (a.blend_enable, b.blend_enable),
        (a.blend_equation, b.blend_equation),
        (a.write_mask, b.write_mask),
    ];
    pairs.iter().all(|&(x, y)| !x || y)
}

/// The job of the most drawn link waiting (`most`), or of the least,
/// taken from `jobs`; a link let go of meanwhile counts as never drawn,
/// and the oldest of equals is taken. A scan of at most [`QUEUED`]
/// entries, once a link (each takes milliseconds to make).
fn take_job(jobs: &mut VecDeque<Weak<Linked>>, most: bool) -> Option<Weak<Linked>> {
    take_by(
        jobs,
        |j| j.upgrade().map_or(0, |l| l.drawn.load(Relaxed)),
        most,
    )
}

/// [`take_job`] of any jobs, `drawn` saying each one's draws.
fn take_by<T>(jobs: &mut VecDeque<T>, drawn: impl Fn(&T) -> u64, most: bool) -> Option<T> {
    let mut best: Option<(usize, u64)> = None;
    for (i, j) in jobs.iter().enumerate() {
        let d = drawn(j);
        let better = match best {
            None => true,
            Some((_, b)) => (most && d > b) || (!most && d < b),
        };
        if better {
            best = Some((i, d));
        }
    }
    jobs.remove(best?.0)
}

/// A low-priority worker's loop: optimised links, the most drawn first.
fn optimiser(shared: Arc<Shared>) {
    super::store::lowest_priority();
    loop {
        let job = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if queue.stop {
                    return;
                }
                if let Some(job) = take_job(&mut queue.jobs, true) {
                    queue.running += 1;
                    break job;
                }
                queue = shared.work.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(linked) = job.upgrade()
            && let Err(e) = shared.optimise(&linked)
        {
            shared.counts.optimise_failed.fetch_add(1, Relaxed);
            let tried = linked.attempts.fetch_add(1, Relaxed) + 1;
            if tried < OPTIMISE_ATTEMPTS {
                // Asked for again at its next draw.
                linked.queued.store(false, Relaxed);
                tracing::debug!(error = %e, tried, "vulkan pipelines: an optimised link failed, to be tried again");
            } else {
                tracing::warn!(error = %e, tried, "vulkan pipelines: an optimised link failed, the fast-linked pipeline stays");
            }
        }
        let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue.running -= 1;
        shared.done.notify_all();
    }
}

impl Shared {
    fn check(&self, desc: &GraphicsDesc) -> Result<()> {
        check(desc, self.device.caps())
    }

    fn static_set(
        &self,
        samplers: &[StaticSampler],
        stages: vk::ShaderStageFlags,
    ) -> Result<Option<Arc<StaticSet>>> {
        if samplers.is_empty() {
            return Ok(None);
        }
        let mut h = Hasher::new("static-samplers", self.flavour);
        h.u32(stages.as_raw());
        h.samplers(samplers);
        let (set, _) = self.static_sets.get(h.finish(), || {
            StaticSet::new(self.device.clone(), &self.heaps, samplers, stages)
        });
        set.map(Some)
    }

    fn graphics_layout(
        &self,
        first: &[StaticSampler],
        pixel: &[StaticSampler],
    ) -> Result<Arc<PipelineLayout>> {
        let mut h = Hasher::new("graphics-layout", self.flavour);
        h.samplers(first);
        h.samplers(pixel);
        self.layouts
            .get(h.finish(), || {
                PipelineLayout::graphics(
                    self.device.clone(),
                    self.heaps.clone(),
                    self.static_set(first, super::layout::pre_raster_stages(self.flavour.mesh))?,
                    self.static_set(pixel, vk::ShaderStageFlags::FRAGMENT)?,
                    self.flavour.independent_sets,
                )
            })
            .0
    }

    fn compute_layout(&self, samplers: &[StaticSampler]) -> Result<Arc<PipelineLayout>> {
        let mut h = Hasher::new("compute-layout", self.flavour);
        h.samplers(samplers);
        self.layouts
            .get(h.finish(), || {
                PipelineLayout::compute(
                    self.device.clone(),
                    self.heaps.clone(),
                    self.static_set(samplers, vk::ShaderStageFlags::COMPUTE)?,
                )
            })
            .0
    }

    /// The library of `part` keyed `key`: from the cache, or made.
    fn library(
        &self,
        part: Part,
        key: Key,
        desc: &GraphicsDesc,
        layout: &PipelineLayout,
    ) -> Result<Arc<Library>> {
        let i = part.index();
        let began = Instant::now();
        let mut origin = Origin::Compiled;
        let (library, reused) = share(&self.libraries, key, || {
            let (raw, o) = self.cached(key, false, |cache, by_id| {
                self.create_graphics(desc, layout, Some(part), cache, by_id)
            })?;
            origin = o;
            Ok(Library {
                raw,
                device: self.device.clone(),
            })
        })?;
        if reused {
            self.counts.reused[i].fetch_add(1, Relaxed);
        } else {
            self.counts.libraries[i].add(origin, began);
        }
        Ok(library)
    }

    /// The linked pipeline of `key` while one is held, else made by
    /// `make`; whether it was there ([`share`]).
    fn linked(
        &self,
        key: Key,
        make: impl FnOnce() -> Result<Linked>,
    ) -> Result<(Arc<Linked>, bool)> {
        share(&self.links, key, make)
    }

    /// Makes the linked (or whole) pipeline of `desc`'s parts.
    fn make_linked(
        &self,
        desc: &GraphicsDesc,
        parts: Parts,
        layout: Arc<PipelineLayout>,
    ) -> Result<Linked> {
        let began = Instant::now();
        let mut libraries = Vec::new();
        let raw = if self.mode == LinkMode::Whole {
            let (raw, origin) = self.cached(parts.pipeline("whole"), true, |cache, by_id| {
                self.create_graphics(desc, &layout, None, cache, by_id)
            })?;
            self.counts.whole.add(origin, began);
            raw
        } else {
            for part in Part::ALL {
                let Some(key) = parts.get(part) else { continue };
                libraries.push(self.library(part, key, desc, &layout)?);
            }
            let handles: Vec<vk::Pipeline> = libraries.iter().map(|l| l.raw).collect();
            let began = Instant::now();
            if self.mode == LinkMode::FastLink {
                let raw = self
                    .link(&handles, &layout, false, vk::PipelineCache::null())?
                    .0;
                self.counts.fast_links.add(began);
                raw
            } else {
                let (raw, origin) =
                    self.cached(parts.pipeline("optimised"), false, |cache, _| {
                        self.link(&handles, &layout, true, cache)
                    })?;
                self.counts.inline_links.add(origin, began);
                raw
            }
        };
        Ok(Linked {
            current: AtomicU64::new(raw.as_raw()),
            first: raw,
            optimised: Mutex::new(vk::Pipeline::null()),
            queued: AtomicBool::new(false),
            asked: std::sync::OnceLock::new(),
            drawn: AtomicU64::new(0),
            attempts: std::sync::atomic::AtomicU8::new(0),
            parts,
            libraries,
            layout,
            mode: self.mode,
            device: self.device.clone(),
        })
    }

    /// Makes something with a pipeline cache of its own, filled from the
    /// store entry of `key`: `create` makes it with that cache and says
    /// whether the driver said it hit. Returns the pipeline and where it
    /// came from; what the driver compiled is kept.
    ///
    /// Of something with `shaders`, an entry is first made from by the
    /// shaders' identifiers (`create`'s second argument), which fails where
    /// the driver would have to compile; then, or where the device has no
    /// identifiers, from the modules.
    fn cached(
        &self,
        key: Key,
        shaders: bool,
        mut create: impl FnMut(vk::PipelineCache, bool) -> Result<(vk::Pipeline, bool)>,
    ) -> Result<(vk::Pipeline, Origin)> {
        let raw = self.device.raw();
        let name = key.name();
        let found = self.store.get(&name);
        let data = match &found {
            Found::Data(d) => Some(d.clone()),
            _ => None,
        };
        let make_cache = |initial: &[u8]| {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(initial);
            // SAFETY: `info` lives across the call; initial data is only
            // ever data whose driver header was checked
            // (`store::driver_header_matches`).
            unsafe { raw.create_pipeline_cache(&info, None) }
        };
        let cache = match data.as_deref().map(make_cache) {
            Some(Ok(c)) => (c, true),
            _ => (
                make_cache(&[]).context("vkCreatePipelineCache failed")?,
                false,
            ),
        };
        let (cache, filled) = cache;
        if shaders
            && filled
            && self.identifiers.is_some()
            && let Ok((pipeline, _)) = create(cache, true)
        {
            // Made without compiling: from the entry.
            self.counts.by_identifier.fetch_add(1, Relaxed);
            // SAFETY: the creation has returned; nothing else uses the cache.
            unsafe { raw.destroy_pipeline_cache(cache, None) };
            return Ok((pipeline, Origin::Loaded));
        }
        let made = create(cache, false).map(|(pipeline, hit)| {
            // The driver says it took what the store gave: nothing new to
            // keep, and the cache's data (as large as the entry) is not
            // read back to find that out. A driver that never says so (the
            // AMD one this was written on) is taken at its word all the
            // same for an entry of this scope (its driver and cache UUID,
            // `crate::Identity::scope`) but one load in `CHECK_LOADS`,
            // whose cache is read back to see the entry was taken: what
            // `refused` counts.
            static LOADS: AtomicU64 = AtomicU64::new(0);
            if data.is_some() && (hit || !LOADS.fetch_add(1, Relaxed).is_multiple_of(CHECK_LOADS)) {
                return (pipeline, Origin::Loaded);
            }
            // SAFETY: a cache of this device no other thread uses.
            let out = unsafe { raw.get_pipeline_cache_data(cache) }.unwrap_or_default();
            let origin = match &data {
                Some(d) if hit || out[..] == d[..] => Origin::Loaded,
                _ if out.is_empty() || out == self.empty_cache => Origin::Uncached,
                _ => Origin::Compiled,
            };
            if data.is_some() && origin != Origin::Loaded {
                self.counts.refused.fetch_add(1, Relaxed);
            }
            if origin == Origin::Compiled {
                self.store
                    .put(&name, out.into(), !matches!(found, Found::Absent));
            }
            (pipeline, origin)
        });
        // SAFETY: the creation has returned; nothing else uses the cache.
        unsafe { raw.destroy_pipeline_cache(cache, None) };
        made
    }

    fn stage_info<'a, 'b: 'a>(
        &self,
        shader: &Shader,
        module: StageModule<'a, 'b>,
        subgroup: &'a mut vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>,
    ) -> Result<vk::PipelineShaderStageCreateInfo<'a>> {
        let stage = stage_flag(shader.stage);
        let mut info = vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .name(MAIN);
        info = match module {
            StageModule::Module(m) => info.module(m),
            StageModule::Identifier(id) => info.push_next(id),
        };
        if let Some(size) = shader.subgroup_size {
            let (min, max, stages) = self.subgroups;
            // VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-
            // requiredSubgroupSize-02760..02762, and
            // VUID-VkPipelineShaderStageCreateInfo-pNext-02755 for the stage.
            ensure!(
                size.is_power_of_two() && size >= min && size <= max,
                "a subgroup size of {size} asked for, the device offers {min}..={max}"
            );
            ensure!(
                stages.contains(stage),
                "a subgroup size asked for stage {:#x}, which the device does not fix ({:#x})",
                stage.as_raw(),
                stages.as_raw()
            );
            *subgroup = subgroup.required_subgroup_size(size);
            info = info.push_next(subgroup);
        }
        Ok(info)
    }

    /// Makes a graphics library of `part`, or with `None` the whole
    /// pipeline.
    fn create_graphics(
        &self,
        desc: &GraphicsDesc,
        layout: &PipelineLayout,
        part: Option<Part>,
        cache: vk::PipelineCache,
        by_id: bool,
    ) -> Result<(vk::Pipeline, bool)> {
        let raw = self.device.raw();
        let d = &self.dynamics;
        let mesh = desc.is_mesh();
        let has = |p: Part| part.is_none_or(|q| q == p) && !(p == Part::VertexInput && mesh);
        let library = part.is_some();

        // Shaders, and the modules made for them.
        let mut shaders: Vec<&Shader> = Vec::new();
        if has(Part::PreRaster) {
            shaders.push(desc.geometry.shader());
            if let Geometry::Vertex {
                geometry: Some(gs), ..
            } = &desc.geometry
            {
                shaders.push(gs);
            }
        }
        if has(Part::Fragment) {
            match (&desc.pixel, library) {
                (Some(ps), _) => shaders.push(ps),
                (None, true) => shaders.push(&self.empty_fs),
                (None, false) => {}
            }
        }
        let sources = Sources::new(self, &shaders, by_id)?;
        let mut ids = sources.identifier_infos();
        let mut subgroups =
            vec![vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default(); shaders.len()];
        let mut stages = Vec::with_capacity(shaders.len());
        for ((shader, module), sg) in shaders
            .iter()
            .zip(sources.stage_modules(&mut ids))
            .zip(subgroups.iter_mut())
        {
            stages.push(self.stage_info(shader, module, sg)?);
        }

        // Vertex input: the input layout where it is not dynamic.
        let (bindings, attributes) = match &desc.geometry {
            Geometry::Vertex { input, .. } if !d.vertex_input => (
                input
                    .bindings
                    .iter()
                    .map(|b| vk::VertexInputBindingDescription {
                        binding: b.binding,
                        // Dynamic (`VERTEX_INPUT_BINDING_STRIDE`).
                        stride: 0,
                        input_rate: b.rate,
                    })
                    .collect(),
                input
                    .attributes
                    .iter()
                    .map(|a| vk::VertexInputAttributeDescription {
                        location: a.location,
                        binding: a.binding,
                        format: a.format,
                        offset: a.offset,
                    })
                    .collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let topology = match &desc.geometry {
            Geometry::Vertex { primitive, .. } => primitive.topology(),
            Geometry::Mesh { .. } => vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        // Step rates other than 1 (checked against the device in `check`).
        let divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = match &desc.geometry {
            Geometry::Vertex { input, .. } if !d.vertex_input => input
                .bindings
                .iter()
                .filter(|b| b.divisor != 1)
                .map(|b| vk::VertexInputBindingDivisorDescriptionKHR {
                    binding: b.binding,
                    divisor: b.divisor,
                })
                .collect(),
            _ => Vec::new(),
        };
        let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&divisors);
        let vertex_input = if divisors.is_empty() {
            vertex_input
        } else {
            vertex_input.push_next(&mut divisor_state)
        };

        // Pre-rasterisation: counts of zero with dynamic counts
        // (VUID-VkPipelineViewportStateCreateInfo-viewportCount-04135,
        // -scissorCount-04136).
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        let caps = self.device.caps();
        // A line mode the device has; the driver's default otherwise
        // (`Raster::line`).
        let line = desc
            .raster
            .line
            .filter(|l| line_mode_allowed(*l, desc))
            .filter(|l| match l {
                LineMode::Aliased => caps.bresenham_lines,
                LineMode::AlphaAntialiased => caps.smooth_lines,
                LineMode::Quadrilateral { .. } => caps.rectangular_lines,
            });
        let mut line_state = vk::PipelineRasterizationLineStateCreateInfoKHR::default()
            .line_rasterization_mode(
                line.map_or(vk::LineRasterizationModeKHR::DEFAULT, LineMode::vk),
            );
        // D3D12 clamps depth to the viewport's range whether it clips or
        // not; with clipping set apart (`Dynamics::clip_control`) clamping
        // is always on and clipping follows `DepthClipEnable`, else Vulkan
        // clips exactly where it does not clamp.
        let mut clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(desc.raster.depth_clip);
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(d.clip_control || (!d.depth_clamp && !desc.raster.depth_clip))
            .polygon_mode(desc.raster.polygon_mode)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        // With the mode dynamic the structure still goes in, for the
        // overestimation size that is not
        // (VUID-VkGraphicsPipelineCreateInfo-pDynamicState-09639).
        if d.conservative || desc.raster.conservative {
            raster = raster.push_next(&mut conservative);
        }
        if line.is_some() {
            raster = raster.push_next(&mut line_state);
        }
        if d.clip_control {
            raster = raster.push_next(&mut clip_state);
        }

        // Fragment: all of it dynamic, but the structure is read where the
        // formats are not known yet (dynamic rendering).
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);

        // Multisampling: the pipeline's own in the output part (and the
        // fragment part with sample shading, identically:
        // VUID-VkGraphicsPipelineCreateInfo-pLibraries-06636); one sample
        // in a pre-rasterisation library, which only needs one to be there
        // (-pRasterizationState-09039) and does not depend on it.
        let ms = desc.multisample;
        let static_ms = ms.sample_shading;
        let sample_mask = [ms.sample_mask];
        let real_ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(if d.samples && !static_ms {
                vk::SampleCountFlags::TYPE_1
            } else {
                ms.samples
            })
            .sample_mask(&sample_mask)
            .alpha_to_coverage_enable(
                (static_ms || !d.alpha_to_coverage) && desc.blend.alpha_to_coverage,
            )
            .sample_shading_enable(ms.sample_shading)
            .min_sample_shading(if ms.sample_shading { 1.0 } else { 0.0 });
        let real_ms = if d.sample_mask && !static_ms {
            // Ignored where dynamic; left out so the library does not
            // differ by it.
            vk::PipelineMultisampleStateCreateInfo {
                p_sample_mask: std::ptr::null(),
                ..real_ms
            }
        } else {
            real_ms
        };
        let one_sample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let multisample = if has(Part::Output) || (has(Part::Fragment) && ms.sample_shading) {
            Some(&real_ms)
        } else if has(Part::PreRaster) {
            Some(&one_sample)
        } else {
            None
        };

        // Output: blending where it is not dynamic.
        let attachments: Vec<vk::PipelineColorBlendAttachmentState> =
            (0..desc.targets.colors.len())
                .map(|i| {
                    let a = desc.blend.attachment(i);
                    let mut s = vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA)
                        .src_color_blend_factor(vk::BlendFactor::ONE)
                        .dst_color_blend_factor(vk::BlendFactor::ZERO)
                        .src_alpha_blend_factor(vk::BlendFactor::ONE)
                        .dst_alpha_blend_factor(vk::BlendFactor::ZERO);
                    if !d.blend_enable {
                        s = s.blend_enable(a.enable);
                    }
                    if !d.blend_equation {
                        s = s
                            .src_color_blend_factor(a.src_color)
                            .dst_color_blend_factor(a.dst_color)
                            .color_blend_op(a.color_op)
                            .src_alpha_blend_factor(a.src_alpha)
                            .dst_alpha_blend_factor(a.dst_alpha)
                            .alpha_blend_op(a.alpha_op);
                    }
                    if !d.write_mask {
                        s = s.color_write_mask(a.write_mask);
                    }
                    s
                })
                .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&attachments)
            .logic_op_enable(desc.blend.logic_op.is_some())
            .logic_op(desc.blend.logic_op.unwrap_or(vk::LogicOp::COPY));

        // `viewMask` 0 in every part that reads it (VUID-...-flags-06626,
        // -pLibraries-06627); the formats in the output part.
        let mut rendering = vk::PipelineRenderingCreateInfo::default().view_mask(0);
        if has(Part::Output) {
            rendering = rendering
                .color_attachment_formats(&desc.targets.colors)
                .depth_attachment_format(desc.targets.depth)
                .stencil_attachment_format(desc.targets.stencil);
        }

        let states: Vec<vk::DynamicState> = Part::ALL
            .iter()
            .filter(|&&p| has(p))
            .flat_map(|&p| dynamic_states(p, desc, d))
            .collect();
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);

        let mut flags = vk::PipelineCreateFlags::empty();
        if by_id {
            // VUID-VkPipelineShaderStageCreateInfo-stage-06844.
            flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED_EXT;
        }
        if library {
            flags |= vk::PipelineCreateFlags::LIBRARY_KHR;
            if self.flavour.retain {
                flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
            }
        }
        if self.flavour.descriptor_buffer {
            flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }
        let pipeline_layout = match part {
            None => layout.raw,
            Some(Part::PreRaster) if self.flavour.independent_sets => layout.pre_raster,
            Some(Part::Fragment) if self.flavour.independent_sets => layout.fragment,
            Some(Part::PreRaster | Part::Fragment) => layout.raw,
            // VUID-VkGraphicsPipelineCreateInfo-layout-06602 asks for a
            // layout only of the shader parts.
            Some(_) => vk::PipelineLayout::null(),
        };

        let mut library_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(part.map_or(vk::GraphicsPipelineLibraryFlagsEXT::empty(), Part::flag));
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stages)
            .layout(pipeline_layout)
            .dynamic_state(&dynamic)
            .push_next(&mut rendering)
            .push_next(&mut feedback_info);
        if library {
            info = info.push_next(&mut library_info);
        }
        if has(Part::VertexInput) {
            info = info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }
        if has(Part::PreRaster) {
            info = info.viewport_state(&viewport).rasterization_state(&raster);
        }
        if has(Part::Fragment) {
            info = info.depth_stencil_state(&depth_stencil);
        }
        if let Some(ms) = multisample {
            info = info.multisample_state(ms);
        }
        if has(Part::Output) {
            info = info.color_blend_state(&blend);
        }
        // SAFETY: `info` and all it points to live across the call; the
        // layout, modules and cache are live.
        let made = unsafe { raw.create_graphics_pipelines(cache, &[info], None) };
        drop(stages);
        drop(sources);
        let pipeline = made
            .map_err(|(made, e)| self.failed(made, e))
            .with_context(|| format!("vkCreateGraphicsPipelines failed ({part:?})"))?[0];
        Ok((pipeline, hit(&feedback)))
    }

    /// Links `libraries`, with or without link-time optimisation.
    fn link(
        &self,
        libraries: &[vk::Pipeline],
        layout: &PipelineLayout,
        optimise: bool,
        cache: vk::PipelineCache,
    ) -> Result<(vk::Pipeline, bool)> {
        let mut flags = vk::PipelineCreateFlags::empty();
        if optimise {
            // VUID-VkGraphicsPipelineCreateInfo-flags-06609: every library
            // was made with RETAIN_LINK_TIME_OPTIMIZATION_INFO.
            flags |= vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT;
        }
        if self.flavour.descriptor_buffer {
            // VUID-VkGraphicsPipelineCreateInfo-flags-12355/12356.
            flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }
        let mut library_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback);
        // The full layout: the union of the libraries' layouts, with
        // independent sets as they were made (VUID-...-flags-06730; with
        // optimisation -flags-06729 would take it without).
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .layout(layout.raw)
            .push_next(&mut library_info)
            .push_next(&mut feedback_info);
        // SAFETY: as for a creation; the libraries are live (held by the
        // pipeline being made).
        let made = unsafe {
            self.device
                .raw()
                .create_graphics_pipelines(cache, &[info], None)
        };
        let pipeline = made.map_err(|(_, e)| e).with_context(|| {
            format!("vkCreateGraphicsPipelines failed (link, optimised {optimise})")
        })?[0];
        Ok((pipeline, hit(&feedback)))
    }

    fn create_compute(
        &self,
        shader: &Shader,
        layout: &PipelineLayout,
        cache: vk::PipelineCache,
        by_id: bool,
    ) -> Result<(vk::Pipeline, bool)> {
        let sources = Sources::new(self, &[shader], by_id)?;
        let mut ids = sources.identifier_infos();
        let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let module = sources
            .stage_modules(&mut ids)
            .into_iter()
            .next()
            .context("a compute shader's module")?;
        let stage = self.stage_info(shader, module, &mut subgroup)?;
        let mut flags = vk::PipelineCreateFlags::empty();
        if by_id {
            flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED_EXT;
        }
        if self.flavour.descriptor_buffer {
            flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback);
        let info = vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(layout.raw)
            .push_next(&mut feedback_info);
        // SAFETY: as for a graphics creation.
        let made = unsafe {
            self.device
                .raw()
                .create_compute_pipelines(cache, &[info], None)
        };
        drop(sources);
        let pipeline = made
            .map_err(|(made, e)| self.failed(made, e))
            .context("vkCreateComputePipelines failed")?[0];
        Ok((pipeline, hit(&feedback)))
    }

    /// A creation's result: whatever it made despite it destroyed
    /// (nothing, from a single creation that failed).
    fn failed(&self, made: Vec<vk::Pipeline>, e: vk::Result) -> vk::Result {
        for p in made.into_iter().filter(|p| *p != vk::Pipeline::null()) {
            // SAFETY: made just now and handed to no one.
            unsafe { self.device.raw().destroy_pipeline(p, None) };
        }
        e
    }

    /// Makes the optimised link of `linked` and swaps it in.
    fn optimise(&self, linked: &Linked) -> Result<()> {
        let handles: Vec<vk::Pipeline> = linked.libraries.iter().map(|l| l.raw).collect();
        let began = Instant::now();
        let (raw, origin) =
            self.cached(linked.parts.pipeline("optimised"), false, |cache, _| {
                self.link(&handles, &linked.layout, true, cache)
            })?;
        self.counts.optimised.add(origin, began);
        let mut optimised = linked.optimised.lock().unwrap_or_else(|e| e.into_inner());
        *optimised = raw;
        linked.current.store(raw.as_raw(), Relaxed);
        if let Some(asked) = linked.asked.get() {
            self.counts.on_fast_link.add(*asked);
            let us = asked.elapsed().as_micros() as u64;
            self.counts.on_fast_link_max_us.fetch_max(us, Relaxed);
        }
        Ok(())
    }
}

/// Whether the driver says it found the pipeline in the cache it was
/// given. `false` where it says nothing.
fn hit(feedback: &vk::PipelineCreationFeedback) -> bool {
    feedback
        .flags
        .contains(vk::PipelineCreationFeedbackFlags::VALID)
        && feedback
            .flags
            .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT)
}

pub(crate) fn stage_flag(stage: Stage) -> vk::ShaderStageFlags {
    match stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
        Stage::Pixel => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::Geometry => vk::ShaderStageFlags::GEOMETRY,
    }
}

/// What a stage of a creation names its shader by.
enum StageModule<'a, 'b> {
    Module(vk::ShaderModule),
    Identifier(&'a mut vk::PipelineShaderStageModuleIdentifierCreateInfoEXT<'b>),
}

/// The shaders of one creation: modules made for it (and destroyed
/// after), or their identifiers.
enum Sources<'a> {
    Modules(Modules<'a>),
    Identifiers(Vec<vk::ShaderModuleIdentifierEXT<'static>>),
}

impl<'a> Sources<'a> {
    fn new(shared: &'a Shared, shaders: &[&Shader], by_id: bool) -> Result<Self> {
        let Some(ids) = shared.identifiers.as_ref().filter(|_| by_id) else {
            return Ok(Self::Modules(Modules::new(&shared.device, shaders)?));
        };
        Ok(Self::Identifiers(
            shaders
                .iter()
                .map(|s| {
                    let mut id = vk::ShaderModuleIdentifierEXT::default();
                    let info = vk::ShaderModuleCreateInfo::default().code(&s.code);
                    // SAFETY: a live device with the extension; `info` and
                    // `id` live across the call.
                    unsafe {
                        (ids.fp().get_shader_module_create_info_identifier_ext)(
                            ids.device(),
                            &info,
                            &mut id,
                        )
                    };
                    id
                })
                .collect(),
        ))
    }

    /// The structures naming each shader by its identifier (none for
    /// modules).
    fn identifier_infos(&self) -> Vec<vk::PipelineShaderStageModuleIdentifierCreateInfoEXT<'_>> {
        match self {
            Self::Modules(_) => Vec::new(),
            Self::Identifiers(ids) => ids
                .iter()
                .map(|id| {
                    let n = (id.identifier_size as usize).min(id.identifier.len());
                    vk::PipelineShaderStageModuleIdentifierCreateInfoEXT::default()
                        .identifier(&id.identifier[..n])
                })
                .collect(),
        }
    }

    /// Each shader's module or identifier, in order.
    fn stage_modules<'b, 'c>(
        &self,
        ids: &'b mut [vk::PipelineShaderStageModuleIdentifierCreateInfoEXT<'c>],
    ) -> Vec<StageModule<'b, 'c>> {
        match self {
            Self::Modules(m) => m.0.iter().map(|&m| StageModule::Module(m)).collect(),
            Self::Identifiers(_) => ids.iter_mut().map(StageModule::Identifier).collect(),
        }
    }
}

/// Shader modules made for one creation and destroyed after it.
struct Modules<'a>(Vec<vk::ShaderModule>, &'a Device);

impl<'a> Modules<'a> {
    fn new(device: &'a Device, shaders: &[&Shader]) -> Result<Self> {
        let mut modules = Modules(Vec::with_capacity(shaders.len()), device);
        for s in shaders {
            let info = vk::ShaderModuleCreateInfo::default().code(&s.code);
            // SAFETY: `info` lives across the call; the code is the
            // emitter's SPIR-V.
            let m = unsafe { device.raw().create_shader_module(&info, None) }
                .context("vkCreateShaderModule failed")?;
            modules.0.push(m);
        }
        Ok(modules)
    }
}

impl Drop for Modules<'_> {
    fn drop(&mut self) {
        for &m in &self.0 {
            // SAFETY: the creation that used them has returned.
            unsafe { self.1.raw().destroy_shader_module(m, None) };
        }
    }
}

/// A pipeline the engine owns alone (compute).
struct Owned {
    raw: vk::Pipeline,
    device: Arc<Device>,
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: dropped with the last clone of its [`Pipeline`], once
        // nothing in flight uses it.
        unsafe { self.device.raw().destroy_pipeline(self.raw, None) };
    }
}

/// A linked (or whole) graphics pipeline, shared by the [`Pipeline`]s of
/// its parts.
struct Linked {
    /// The pipeline [`Pipeline::handle`] gives.
    current: AtomicU64,
    /// What was made first: the fast link, or the only pipeline.
    first: vk::Pipeline,
    /// The optimised link once made (`FastLink`).
    optimised: Mutex<vk::Pipeline>,
    /// Its optimised link was asked for ([`Engine::wanted`]).
    queued: AtomicBool,
    /// When its optimised link was first asked for: its first draw.
    asked: std::sync::OnceLock<Instant>,
    /// The draws recorded with it, by lists let go of
    /// ([`Engine::drawn`]): what orders the optimisation queue.
    drawn: AtomicU64,
    /// Its optimised link's failed attempts ([`OPTIMISE_ATTEMPTS`]).
    attempts: std::sync::atomic::AtomicU8,
    parts: Parts,
    libraries: Vec<Arc<Library>>,
    layout: Arc<PipelineLayout>,
    mode: LinkMode,
    device: Arc<Device>,
}

impl Drop for Linked {
    fn drop(&mut self) {
        let raw = self.device.raw();
        let optimised = *self.optimised.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: dropped with the last [`Pipeline`] sharing it, once
        // nothing in flight uses it, the fast link included (see the
        // module's docs).
        unsafe {
            raw.destroy_pipeline(self.first, None);
            if optimised != vk::Pipeline::null() {
                raw.destroy_pipeline(optimised, None);
            }
        }
    }
}

enum Kind {
    Graphics {
        linked: Arc<Linked>,
        desc: Box<GraphicsDesc>,
        states: Vec<vk::DynamicState>,
        /// `states` as bits.
        mask: States,
    },
    Compute(Arc<Owned>),
}

struct Inner {
    layout: Arc<PipelineLayout>,
    kind: Kind,
}

/// A pipeline. Cheap to clone; the Vulkan pipelines go with the last
/// clone (and the last pipeline sharing them), which must be dropped only
/// once no command buffer in flight uses any of them.
#[derive(Clone)]
pub struct Pipeline {
    inner: Arc<Inner>,
}

impl Pipeline {
    /// The best pipeline made so far: the optimised link once it is made,
    /// the fast link before.
    pub fn handle(&self) -> vk::Pipeline {
        match &self.inner.kind {
            Kind::Graphics { linked, .. } => vk::Pipeline::from_raw(linked.current.load(Relaxed)),
            Kind::Compute(owned) => owned.raw,
        }
    }

    /// Whether [`Pipeline::handle`] is the final pipeline: optimised,
    /// whole, linked with optimisation, or compute.
    pub fn is_final(&self) -> bool {
        match &self.inner.kind {
            Kind::Graphics { linked, .. } => {
                linked.mode != LinkMode::FastLink || self.handle() != linked.first
            }
            Kind::Compute(_) => true,
        }
    }

    /// Whether `bound`, a handle this pipeline gave, is its fast link
    /// (`FastLink`, before the optimised one replaced it).
    pub fn is_fast_link(&self, bound: vk::Pipeline) -> bool {
        match &self.inner.kind {
            Kind::Graphics { linked, .. } => {
                linked.mode == LinkMode::FastLink && bound == linked.first
            }
            Kind::Compute(_) => false,
        }
    }

    /// The fast-linked pipeline (`FastLink`), or the only one.
    pub fn first_handle(&self) -> vk::Pipeline {
        match &self.inner.kind {
            Kind::Graphics { linked, .. } => linked.first,
            Kind::Compute(owned) => owned.raw,
        }
    }

    /// Whether `self` and `other` draw with one Vulkan pipeline: their
    /// parts are the same.
    pub fn shares_link_with(&self, other: &Pipeline) -> bool {
        match (&self.inner.kind, &other.inner.kind) {
            (Kind::Graphics { linked: a, .. }, Kind::Graphics { linked: b, .. }) => {
                Arc::ptr_eq(a, b)
            }
            _ => false,
        }
    }

    pub fn layout(&self) -> &Arc<PipelineLayout> {
        &self.inner.layout
    }

    pub fn bind_point(&self) -> vk::PipelineBindPoint {
        self.inner.layout.bind_point
    }

    /// The dynamic states the pipeline declares: each must be set before
    /// a draw ([`Engine::record_dynamic`]).
    pub fn dynamic_states(&self) -> &[vk::DynamicState] {
        match &self.inner.kind {
            Kind::Graphics { states, .. } => states,
            Kind::Compute(_) => &[],
        }
    }

    /// [`Pipeline::dynamic_states`] as bits ([`super::dynamic::state_bit`]).
    pub fn dynamic_mask(&self) -> States {
        match &self.inner.kind {
            Kind::Graphics { mask, .. } => *mask,
            Kind::Compute(_) => 0,
        }
    }

    /// The description of a graphics pipeline.
    pub fn graphics_desc(&self) -> Option<&GraphicsDesc> {
        match &self.inner.kind {
            Kind::Graphics { desc, .. } => Some(desc),
            Kind::Compute(_) => None,
        }
    }

    /// The keys of a graphics pipeline's parts.
    pub fn parts(&self) -> Option<&Parts> {
        match &self.inner.kind {
            Kind::Graphics { linked, .. } => Some(&linked.parts),
            Kind::Compute(_) => None,
        }
    }
}

/// Whether line mode `l` may be drawn with the rest of `desc`: Bresenham
/// and smooth lines not with alpha to coverage or sample shading
/// (VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766), where
/// D3D12 allows them; those draw the driver's default lines instead.
pub(crate) fn line_mode_allowed(l: LineMode, desc: &GraphicsDesc) -> bool {
    !matches!(l, LineMode::Aliased | LineMode::AlphaAntialiased)
        || !(desc.blend.alpha_to_coverage || desc.multisample.sample_shading)
}

/// Why a device with `caps` cannot make a pipeline of `desc`, if it
/// cannot: a stage of the wrong kind, or a state the device lacks the
/// feature for (each refusal names it).
pub fn check(desc: &GraphicsDesc, caps: &crate::Caps) -> Result<()> {
    let first = desc.geometry.shader();
    match &desc.geometry {
        Geometry::Vertex { geometry, .. } => {
            ensure!(
                first.stage == Stage::Vertex,
                "a vertex slot holding a {:?} shader",
                first.stage
            );
            if let Some(gs) = geometry {
                ensure!(
                    caps.geometry_shader,
                    "a geometry stage on a device without geometryShader"
                );
                ensure!(
                    gs.stage == Stage::Geometry,
                    "a geometry slot holding a {:?} shader",
                    gs.stage
                );
            }
        }
        Geometry::Mesh { .. } => {
            ensure!(
                caps.mesh_shader,
                "a mesh pipeline on a device without VK_EXT_mesh_shader"
            );
            ensure!(
                first.stage == Stage::Mesh,
                "a mesh slot holding a {:?} shader",
                first.stage
            );
        }
    }
    if let Some(ps) = &desc.pixel {
        ensure!(
            ps.stage == Stage::Pixel,
            "a pixel slot holding a {:?} shader",
            ps.stage
        );
    }
    ensure!(
        !desc.raster.conservative || caps.conservative_rasterization,
        "conservative rasterisation on a device without VK_EXT_conservative_rasterization"
    );
    // VUID-VkPipelineRasterizationStateCreateInfo-polygonMode-01507.
    ensure!(
        desc.raster.polygon_mode == vk::PolygonMode::FILL || caps.fill_mode_non_solid,
        "wireframe on a device without fillModeNonSolid"
    );
    // VUID-VkPipelineColorBlendStateCreateInfo-logicOpEnable-00606.
    ensure!(
        desc.blend.logic_op.is_none() || caps.logic_op,
        "a logic op on a device without logicOp"
    );
    if let Geometry::Vertex { input, .. } = &desc.geometry {
        for b in input.bindings.iter().filter(|b| b.divisor != 1) {
            // VUID-VkVertexInputBindingDivisorDescription-inputRate-01871,
            // -vertexAttributeInstanceRateDivisor-02229,
            // -vertexAttributeInstanceRateZeroDivisor-02228, -divisor-01870.
            ensure!(
                b.rate == vk::VertexInputRate::INSTANCE,
                "a step rate of {} on per-vertex data",
                b.divisor
            );
            ensure!(
                caps.vertex_attribute_divisor.is_some(),
                "an instance step rate of {} on a device without VK_KHR_vertex_attribute_divisor",
                b.divisor
            );
            ensure!(
                b.divisor != 0 || caps.vertex_attribute_zero_divisor,
                "an instance step rate of 0 on a device without vertexAttributeInstanceRateZeroDivisor"
            );
            ensure!(
                b.divisor <= caps.max_vertex_attrib_divisor,
                "an instance step rate of {} past the device's {}",
                b.divisor,
                caps.max_vertex_attrib_divisor
            );
        }
    }
    ensure!(
        desc.multisample.samples.as_raw().is_power_of_two(),
        "a sample count of {}",
        desc.multisample.samples.as_raw()
    );
    Ok(())
}

/// A fragment shader that does nothing: `void main() {}`, SPIR-V 1.0.
fn empty_fragment_shader() -> Vec<u32> {
    vec![
        larp_bind::SPIRV_MAGIC,
        0x0001_0000,
        0,
        5, // bound
        0,
        // OpCapability Shader
        (2 << 16) | 17,
        1,
        // OpMemoryModel Logical GLSL450
        (3 << 16) | 14,
        0,
        1,
        // OpEntryPoint Fragment %1 "main"
        (5 << 16) | 15,
        4,
        1,
        0x6e69_616d,
        0,
        // OpExecutionMode %1 OriginUpperLeft
        (3 << 16) | 16,
        1,
        7,
        // %2 = OpTypeVoid
        (2 << 16) | 19,
        2,
        // %3 = OpTypeFunction %2
        (3 << 16) | 33,
        3,
        2,
        // %1 = OpFunction %2 None %3
        (5 << 16) | 54,
        2,
        1,
        0,
        3,
        // %4 = OpLabel
        (2 << 16) | 248,
        4,
        // OpReturn
        (1 << 16) | 253,
        // OpFunctionEnd
        (1 << 16) | 56,
    ]
}

#[cfg(test)]
mod tests {
    /// AMD's own driver gets the vertex input in the vertex input library
    /// (its optimised links of vertex pipelines are then kept in the
    /// store); every other driver keeps it dynamic where offered, and no
    /// other state changes.
    #[test]
    fn the_vertex_input_is_static_by_default_on_amd_s_own_driver_alone() {
        use ash::vk::DriverId;
        let offered = super::Dynamics {
            vertex_input: true,
            clip_control: true,
            blend_enable: true,
            ..super::Dynamics::default()
        };
        let amd = super::chosen(offered, DriverId::AMD_PROPRIETARY.as_raw());
        assert!(!amd.vertex_input);
        assert_eq!(
            super::Dynamics {
                vertex_input: true,
                ..amd
            },
            offered
        );
        for other in [
            DriverId::NVIDIA_PROPRIETARY,
            DriverId::MESA_RADV,
            DriverId::AMD_OPEN_SOURCE,
        ] {
            assert_eq!(
                super::chosen(offered, other.as_raw()),
                offered,
                "{}",
                other.as_raw()
            );
        }
        let without = super::Dynamics {
            vertex_input: false,
            ..offered
        };
        assert_eq!(
            super::chosen(without, DriverId::MESA_RADV.as_raw()),
            without
        );
    }

    /// The optimisation queue takes the most drawn link first (the
    /// oldest of equals) and lets go of the least drawn when full.
    #[test]
    fn the_optimisation_queue_takes_the_most_drawn_first_and_drops_the_least() {
        use std::collections::VecDeque;
        let mut jobs: VecDeque<(char, u64)> =
            [('a', 3), ('b', 9), ('c', 0), ('d', 9), ('e', 1)].into();
        let drawn = |j: &(char, u64)| j.1;
        assert_eq!(super::take_by(&mut jobs, drawn, true), Some(('b', 9)));
        assert_eq!(super::take_by(&mut jobs, drawn, true), Some(('d', 9)));
        assert_eq!(super::take_by(&mut jobs, drawn, false), Some(('c', 0)));
        assert_eq!(super::take_by(&mut jobs, drawn, true), Some(('a', 3)));
        assert_eq!(super::take_by(&mut jobs, drawn, true), Some(('e', 1)));
        assert_eq!(super::take_by(&mut jobs, drawn, true), None);
    }

    use super::*;
    use crate::caps::Source;
    use crate::pipeline::desc::{VertexAttribute, VertexBinding, VertexInput};

    /// A pipeline drawing triangles from one per-instance buffer of step
    /// rate `divisor`, on a device with nothing optional.
    fn desc(divisor: u32) -> GraphicsDesc {
        let shader = |stage| {
            Arc::new(Shader::new(
                stage,
                vec![0u32; 5],
                larp_bind::block(stage, &[]),
            ))
        };
        GraphicsDesc::new(
            Geometry::Vertex {
                shader: shader(Stage::Vertex),
                input: VertexInput {
                    bindings: vec![VertexBinding {
                        binding: 0,
                        rate: vk::VertexInputRate::INSTANCE,
                        divisor,
                    }],
                    attributes: vec![VertexAttribute {
                        location: 0,
                        binding: 0,
                        format: vk::Format::R32_SFLOAT,
                        offset: 0,
                    }],
                },
                primitive: super::super::desc::PrimitiveClass::Triangle,
                geometry: None,
            },
            Some(shader(Stage::Pixel)),
        )
    }

    #[test]
    fn wireframe_and_logic_ops_are_refused_without_their_features_and_made_with_them() {
        let none = crate::Caps::default();
        let mut wire = desc(1);
        wire.raster.polygon_mode = vk::PolygonMode::LINE;
        let e = check(&wire, &none).unwrap_err().to_string();
        assert!(e.contains("fillModeNonSolid"), "{e}");
        let with = crate::Caps {
            fill_mode_non_solid: true,
            logic_op: true,
            ..none
        };
        check(&wire, &with).unwrap();
        let mut logic = desc(1);
        logic.blend.logic_op = Some(vk::LogicOp::XOR);
        let e = check(&logic, &none).unwrap_err().to_string();
        assert!(e.contains("logicOp"), "{e}");
        check(&logic, &with).unwrap();
        // A line mode is never refused: one the device lacks is drawn as
        // the driver's default.
        let mut lines = desc(1);
        lines.raster.line = Some(LineMode::AlphaAntialiased);
        check(&lines, &none).unwrap();
    }

    #[test]
    fn instance_step_rates_need_the_divisor_extension_its_zero_divisor_and_its_limit() {
        let none = crate::Caps::default();
        check(&desc(1), &none).unwrap();
        let e = check(&desc(3), &none).unwrap_err().to_string();
        assert!(e.contains("vertex_attribute_divisor"), "{e}");
        let divisor = crate::Caps {
            vertex_attribute_divisor: Source::Khr,
            max_vertex_attrib_divisor: 4,
            ..none
        };
        check(&desc(3), &divisor).unwrap();
        let e = check(&desc(5), &divisor).unwrap_err().to_string();
        assert!(e.contains("past the device's 4"), "{e}");
        let e = check(&desc(0), &divisor).unwrap_err().to_string();
        assert!(e.contains("ZeroDivisor"), "{e}");
        let zero = crate::Caps {
            vertex_attribute_zero_divisor: true,
            ..divisor
        };
        check(&desc(0), &zero).unwrap();
        // A step rate on per-vertex data is refused anywhere.
        let mut per_vertex = desc(2);
        if let Geometry::Vertex { input, .. } = &mut per_vertex.geometry {
            input.bindings[0].rate = vk::VertexInputRate::VERTEX;
        }
        assert!(check(&per_vertex, &zero).is_err());
    }

    #[test]
    fn the_empty_fragment_shader_is_a_whole_module() {
        let words = empty_fragment_shader();
        assert_eq!(words[0], larp_bind::SPIRV_MAGIC);
        let mut at = 5;
        let mut ops = Vec::new();
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            assert!(n > 0 && at + n <= words.len());
            ops.push(words[at] & 0xffff);
            at += n;
        }
        assert_eq!(at, words.len());
        assert_eq!(ops, [17, 14, 15, 16, 19, 33, 54, 248, 253, 56]);
    }

    #[test]
    fn a_failure_is_handed_to_every_waiter_and_tried_again_later() {
        let slots: Slots<u32> = Slots::default();
        let key = Key([1; 32]);
        let (r, made) = slots.get(key, || bail!("no"));
        assert!(r.is_err() && made);
        let (r, made) = slots.get(key, || Ok(7));
        assert_eq!((*r.unwrap(), made), (7, true));
        let (r, made) = slots.get(key, || Ok(8));
        assert_eq!((*r.unwrap(), made), (7, false));
    }

    #[test]
    fn callers_asking_at_once_wait_for_one_making() {
        let slots: Slots<u32> = Slots::default();
        let made = AtomicU64::new(0);
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    start.wait();
                    let (v, _) = slots.get(Key([2; 32]), || {
                        made.fetch_add(1, Relaxed);
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        Ok(3)
                    });
                    assert_eq!(*v.unwrap(), 3);
                });
            }
        });
        assert_eq!(made.load(Relaxed), 1);
    }
}
