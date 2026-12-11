//! What the objects of one device share: the Vulkan device, its queues and
//! their submissions, memory, and when a Vulkan object may be destroyed.
//!
//! **Submissions.** Each Vulkan queue has a timeline semaphore of its own
//! that every submission to the queue signals, one value higher each time
//! ([`Core::submit`]): what a queue has run is that semaphore's value.
//!
//! **Deferred destruction.** D3D12 lets the title let go of an object as
//! soon as the work that uses it is submitted; Vulkan wants the object
//! alive until that work is done (`vkDestroyBuffer`: "All submitted
//! commands that refer to buffer ... must have completed execution"). The
//! rule here: *what an object owns of Vulkan is destroyed once every queue
//! has run everything submitted to it before the object's last reference
//! went* ([`Core::retire`]). Nothing tracks which work uses which object,
//! so an object may wait for work that never touched it, never for less.
//! Where every queue has already run all of it, the object goes at once,
//! inside the final `Release`, as on D3D12; otherwise the watcher thread
//! destroys it when the queues get there. The object's private data is
//! released with it, after its memory is given back.
//!
//! **The watcher** is one thread per device that waits on the queues'
//! timelines and the fences that have an event to set
//! (`ID3D12Fence::SetEventOnCompletion`), and runs what has become due. It
//! is woken by a timeline of its own, which whoever adds work signals.
//!
//! **Zeroed memory.** D3D12 gives new heaps and committed resources zeroed
//! unless asked not to (`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`); Vulkan says
//! nothing of new memory's contents. Memory the CPU maps is zeroed by the
//! CPU when made; other memory is filled with zeros on the first queue, in
//! a submission made before the next submission to any queue, and every
//! queue waits for it ([`Core::zero`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use ash::vk;
use windows_core::HRESULT;

use crate::d3d12::memory::Types;
use crate::d3d12::object::hresult;

/// Sparse buffer bindings accumulated by consecutive `UpdateTileMappings`
/// calls with no submission between them, flushed together as one
/// `vkQueueBindSparse` before the slot's next submission, quiet check, or
/// retire.
#[derive(Default)]
struct PendingSparse {
    entries: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    /// Objects kept alive until the batched bind has finished on the GPU
    /// (buffers, newly bound heaps, and heaps unmapped by the batch).
    keep: Vec<Box<dyn Send>>,
}

/// Whether any byte range in `a` overlaps any byte range in `b`.
fn sparse_ranges_overlap(a: &[vk::SparseMemoryBind], b: &[vk::SparseMemoryBind]) -> bool {
    a.iter().any(|x| {
        let x_end = x.resource_offset.saturating_add(x.size);
        b.iter().any(|y| {
            let y_end = y.resource_offset.saturating_add(y.size);
            x.resource_offset < y_end && y.resource_offset < x_end
        })
    })
}

/// One Vulkan queue and what has been submitted to it.
pub struct Slot {
    /// The queue's place in [`crate::Device::queues`].
    pub queue: usize,
    pub family: u32,
    pub flags: vk::QueueFlags,
    /// The timeline every submission to the queue signals.
    pub timeline: vk::Semaphore,
    /// The value of the last submission. Written with the queue held, so
    /// values go to the queue in order.
    submitted: AtomicU64,
    /// The value of a sparse binding not yet waited for: the queue's next
    /// submission waits for it (sparse binding is not ordered with the
    /// queue's other work by submission order, unlike D3D12's
    /// `UpdateTileMappings`). Written with the queue held.
    bound: AtomicU64,
    /// The zeroing value this queue's submissions already wait for.
    zero_waited: AtomicU64,
    /// The fence values submissions to the queue wait for, with the value
    /// of the submission that waits: what [`Core::quiet`] reads, kept
    /// until the submission has run.
    waits: Mutex<Vec<(vk::Semaphore, u64, u64)>>,
    /// Held across a submission from what it reads and changes of shared
    /// state in submission order (the textures' layouts a list's
    /// preamble moves from, a fence's issued value) to the submission
    /// itself: two threads submitting to one queue submit in the order
    /// they made their submissions. Taken before the queue's own lock.
    pub order: Mutex<()>,
    /// Consecutive sparse buffer binds waiting to be flushed together.
    pending_sparse: Mutex<PendingSparse>,
    /// Fast-path flag indicating `pending_sparse` is non-empty.
    has_pending_sparse: AtomicBool,
}

/// What is to happen once the queues have run what was submitted before:
/// one value per slot, and the destruction.
struct Doomed {
    after: Vec<u64>,
    run: Box<dyn FnOnce(&ash::Device) + Send>,
}

/// A fence's timeline semaphore. Destroyed with its last reference, which
/// the fence ([`crate::d3d12::fence`]) hands to [`Core::retire`] and the
/// watcher holds while it waits on it.
pub struct Timeline {
    pub raw: vk::Semaphore,
    /// The highest value a signal was issued for, from a queue or the CPU:
    /// D3D12's fence value only rises here, and a signal at or below a
    /// value already issued adds nothing ([`crate::d3d12::fence`]).
    pub issued: AtomicU64,
    /// Held from a signal's issue (`issued`) to its submission, from a
    /// queue or the CPU: signals reach the semaphore in the order of
    /// their values, never a lower one after a higher.
    pub order: Mutex<()>,
    vk: Arc<crate::Device>,
}

impl Timeline {
    pub fn new(vk: Arc<crate::Device>, initial: u64) -> windows_core::Result<Self> {
        let raw = timeline(&vk, initial).map_err(crate::d3d12::object::vk_error)?;
        Ok(Self {
            raw,
            issued: AtomicU64::new(initial),
            order: Mutex::new(()),
            vk,
        })
    }

    /// The value the GPU and CPU have reached.
    pub fn value(&self) -> std::result::Result<u64, vk::Result> {
        // SAFETY: a live semaphore of this device.
        unsafe { self.vk.raw().get_semaphore_counter_value(self.raw) }
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        // SAFETY: the last reference: no queue operation is pending on it
        // (the fence retired it) and the watcher waits on it no more.
        unsafe { self.vk.raw().destroy_semaphore(self.raw, None) };
    }
}

/// What the watcher thread waits for.
#[derive(Default)]
struct Items {
    /// Fences with a Win32 event to set at a value: the event as a number
    /// (a `HANDLE` is not `Send`).
    events: Vec<(Arc<Timeline>, u64, isize)>,
    doomed: Vec<Doomed>,
}

/// The watcher's state, shared with its thread.
struct Watch {
    vk: Arc<crate::Device>,
    /// The slots' timelines, as [`Slot::timeline`].
    slots: Vec<vk::Semaphore>,
    /// What the queues have run, as last read.
    completed: Vec<AtomicU64>,
    /// The watcher's passes so far ([`Watch::run`]): each looks at what
    /// is due and waits again.
    passes: AtomicU64,
    /// The watcher's own timeline, signalled one higher to wake it.
    wake: vk::Semaphore,
    woken: Mutex<u64>,
    items: Mutex<Items>,
    stop: AtomicBool,
    /// The device was lost: every wait ends and everything is due.
    lost: AtomicBool,
    /// The breadcrumbs, read when the device is lost ([`Watch::lose`]).
    crumbs: std::sync::OnceLock<Arc<crate::d3d12::crumbs::Crumbs>>,
    /// What ray-tracing structure the buffer at an address holds, for the
    /// breadcrumbs' report ([`crate::d3d12::raytracing::holding`]).
    structures: std::sync::OnceLock<Structures>,
}

/// [`Watch::structures`].
type Structures = Box<dyn Fn(u64) -> Option<crate::d3d12::crumbs::Structure> + Send + Sync>;

/// `LARP_VK_ISOLATE`: draws and dispatches whose pipeline state's name
/// holds one of these shader hashes (16 hex digits each) get a full
/// barrier just before and just after them, to see whether separating
/// one from its neighbours changes a fault. Read once per device; a test
/// sets it ([`crate::d3d12::crumbs::set_isolate`]).
#[derive(Default)]
pub struct Isolate {
    on: AtomicBool,
    hashes: Mutex<Vec<String>>,
    /// Draws and dispatches recorded with the barriers.
    counted: AtomicU64,
}

impl Isolate {
    /// The variable's hashes, lower case; anything not 16 hex digits is
    /// said and left out.
    pub fn parse(text: &str) -> Vec<String> {
        text.split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .filter(|h| {
                let ok = h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit());
                if !ok {
                    tracing::warn!(value = %h, "LARP_VK_ISOLATE: not a 16-hex-digit shader hash: left out");
                }
                ok
            })
            .collect()
    }

    fn from_env() -> Self {
        let i = Self::default();
        if let Ok(text) = std::env::var("LARP_VK_ISOLATE") {
            i.set(Self::parse(&text));
            if i.on() {
                tracing::warn!(
                    hashes = %text,
                    "d3d12 on vulkan: LARP_VK_ISOLATE: a full barrier before and after each draw \
                     and dispatch of these shaders"
                );
            }
        }
        i
    }

    pub fn set(&self, hashes: Vec<String>) {
        let on = !hashes.is_empty();
        *self.hashes.lock().unwrap_or_else(|e| e.into_inner()) = hashes;
        self.on.store(on, Ordering::Release);
    }

    /// Whether any hash is set.
    #[inline]
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// Whether a pipeline state's name holds one of the hashes.
    pub fn matches(&self, name: &str) -> bool {
        let name = name.to_ascii_lowercase();
        self.hashes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|h| name.contains(h.as_str()))
    }

    pub fn count(&self) {
        self.counted.fetch_add(1, Ordering::Relaxed);
    }

    /// Draws and dispatches recorded with the barriers so far.
    pub fn counted(&self) -> u64 {
        self.counted.load(Ordering::Relaxed)
    }
}

/// One pending zero fill on a buffer range.
struct ZeroFill {
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    destroy_buffer: bool,
}

/// Memory waiting to be filled with zeros ([`Core::zero`]).
struct Zeroing {
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    /// The value of the last fill submitted.
    flushed: u64,
    /// The memory ranges to fill, through a buffer bound over them.
    pending: Vec<ZeroFill>,
    /// New textures to bring out of `UNDEFINED` ([`Core::init_image`]),
    /// and whether to clear each to zeros.
    images: Vec<(Arc<crate::d3d12::texture::Image>, bool)>,
    /// New textures on memory another resource used, to bring out of
    /// `UNDEFINED` after all the work submitted before
    /// ([`Core::init_aliased_image`]).
    aliased: Vec<Arc<crate::d3d12::texture::Image>>,
    /// Fills submitted: their value, command buffer and buffers, reused
    /// and destroyed once the timeline has passed the value.
    in_flight: Vec<(u64, vk::CommandBuffer, Vec<vk::Buffer>)>,
    free: Vec<vk::CommandBuffer>,
}

/// The device's shared state ([`crate::d3d12::device::Device`] holds it,
/// and every object holds the device).
pub struct Core {
    pub vk: Arc<crate::Device>,
    /// Pipelines, their layouts and the layouts of the descriptor heaps:
    /// one engine for the device, so every pipeline state object shares
    /// the libraries already compiled.
    pub engine: crate::pipeline::Engine,
    pub slots: Vec<Slot>,
    /// The slots of the graphics family, in order, and the slot of a
    /// family that only copies, if there is one.
    pub graphics: Vec<usize>,
    pub copies: Option<usize>,
    pub memory: Types,
    /// The families of the slots, each once: buffers are shared by all of
    /// them (`VK_SHARING_MODE_CONCURRENT`), as D3D12 has no ownership of a
    /// resource by a queue.
    pub families: Vec<u32>,
    /// The memory types a buffer of [`Core::buffer_info`] may be bound to.
    pub buffer_bits: u32,
    /// For reserved buffers: the memory types a sparse buffer takes, where
    /// the device binds buffers sparsely in pages of D3D12's 64 KiB tile
    /// (or a size it divides).
    pub sparse: Option<u32>,
    watch: Arc<Watch>,
    /// The watcher thread. It may itself let the core go (what it
    /// destroys held the last reference to the device): it is not joined
    /// then, and ends on its own at the stop flag.
    thread: Mutex<Option<JoinHandle<()>>>,
    zeroing: Mutex<Zeroing>,
    /// [`Zeroing::timeline`], read without its lock (which is taken
    /// before a queue's, never after).
    zero_timeline: vk::Semaphore,
    /// The zeroing timeline's value of the last fill submitted (as
    /// `Zeroing::flushed`, stored under its lock): what [`Core::retire`]
    /// waits for beside the slots'.
    zero_flushed: AtomicU64,
    /// The rendering scopes of every list closed so far
    /// ([`crate::d3d12::draw::scope_counts`]).
    pub scopes: Mutex<crate::d3d12::draw::ScopeCounts>,
    /// Textures on used memory ([`Core::init_aliased_image`]), counted for
    /// the log: [`ALIASED_FLUSHES`] and the rest by those indices.
    pub aliased: [AtomicU64; 4],
    /// Where the lists were when the device is lost
    /// ([`crate::d3d12::crumbs`]); `None` where they are off or the device
    /// has no `VK_AMD_buffer_marker`.
    pub crumbs: Option<Arc<crate::d3d12::crumbs::Crumbs>>,
    /// `LARP_VK_ISOLATE`'s shaders ([`Isolate`]).
    pub isolate: Isolate,
    /// The scratch buffers of copies through one, kept for reuse
    /// ([`crate::d3d12::convert24::ScratchPool`]).
    pub(crate) scratch: Arc<crate::d3d12::convert24::ScratchPool>,
    /// Shared-block suballocator for small and medium committed resources.
    pub(crate) suballoc: Arc<crate::d3d12::memory::Suballocator>,
    /// Lists executed again while an earlier run of theirs was still
    /// pending, and the microseconds their submissions waited for it
    /// ([`Core::wait_runs`]), counted for the log.
    pub reruns: [AtomicU64; 2],
    /// The work of the queues' callers, counted for the log
    /// ([`QueueCounts`]).
    pub queue_counts: QueueCounts,
}

/// What callers of the queues spent, in microseconds, and how many queue
/// submissions they made: the cost a title's submitting thread pays here
/// that a D3D12 driver mostly defers.
#[derive(Default)]
pub struct QueueCounts {
    /// `vkQueueSubmit2` calls of [`Core::submit`].
    pub submissions: AtomicU64,
    /// Time inside those calls.
    pub submit_us: AtomicU64,
    /// Time in `ExecuteCommandLists`, `Signal` and `Wait` of queues.
    pub calls_us: AtomicU64,
    /// Time in swap chains' `Present`.
    pub present_us: AtomicU64,
}

impl QueueCounts {
    /// Adds the time since `began` to `counter`.
    pub fn add(counter: &AtomicU64, began: std::time::Instant) {
        counter.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// A new timeline semaphore at `initial`.
fn timeline(vk: &crate::Device, initial: u64) -> std::result::Result<vk::Semaphore, vk::Result> {
    let mut kind = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(initial);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
    // SAFETY: a live device and a plain creation.
    unsafe { vk.raw().create_semaphore(&info, None) }
}

/// How long [`Core::wait_runs`] waits for a list's earlier run.
pub const RERUN_PATIENCE: std::time::Duration = std::time::Duration::from_secs(2);

/// [`Core::aliased`]: zeroing flushes submitted waiting for the work in
/// flight on some queue (every later submission waits for the flush).
pub const ALIASED_FLUSHES: usize = 0;
/// Textures on used memory started by a flush.
pub const ALIASED_STARTED: usize = 1;
/// Textures on used memory a list had moved out of `UNDEFINED` first.
pub const ALIASED_MOVED: usize = 2;
/// Flushes that left their textures on used memory for later: a
/// submission still to run waited for a fence not reached.
pub const ALIASED_LEFT: usize = 3;

impl Core {
    pub fn new(
        vk: Arc<crate::Device>,
        options: &super::Options,
        engine: &crate::pipeline::EngineOptions,
    ) -> Result<Arc<Self>> {
        let engine = crate::pipeline::Engine::new(
            vk.clone(),
            crate::pipeline::EngineOptions {
                pipelines_dir: options.pipelines_dir.clone(),
                capture: options.capture,
                ..engine.clone()
            },
        )
        .context("the pipeline engine")?;
        let lost = engine.descriptor_mode().losses(vk.caps());
        if !lost.is_empty() {
            tracing::warn!(
                lost = ?lost,
                "d3d12 on vulkan: descriptor sets in place of descriptor buffers; not done"
            );
        }
        let mut slots = Vec::new();
        let mut graphics = Vec::new();
        let mut copies = None;
        for (i, q) in vk.queues().iter().enumerate() {
            if q.flags.contains(vk::QueueFlags::GRAPHICS) {
                graphics.push(i);
            } else if copies.is_none() {
                copies = Some(i);
            }
            slots.push(Slot {
                queue: i,
                family: q.family,
                flags: q.flags,
                timeline: timeline(&vk, 0).context("a queue's timeline")?,
                submitted: AtomicU64::new(0),
                bound: AtomicU64::new(0),
                zero_waited: AtomicU64::new(0),
                waits: Mutex::new(Vec::new()),
                order: Mutex::new(()),
                pending_sparse: Mutex::default(),
                has_pending_sparse: AtomicBool::new(false),
            });
        }
        let mut families: Vec<u32> = slots.iter().map(|s| s.family).collect();
        families.sort_unstable();
        families.dedup();
        let memory = Types::read(&vk);
        let zero_timeline = timeline(&vk, 0).context("the zeroing timeline")?;
        // The watcher waits on the zeroing timeline as on one more slot's:
        // retired memory waits for the fills submitted before it went.
        let watch = Arc::new(Watch {
            slots: slots
                .iter()
                .map(|s| s.timeline)
                .chain([zero_timeline])
                .collect(),
            completed: (0..=slots.len()).map(|_| AtomicU64::new(0)).collect(),
            passes: AtomicU64::new(0),
            wake: timeline(&vk, 0).context("the watcher's timeline")?,
            woken: Mutex::new(0),
            items: Mutex::default(),
            stop: AtomicBool::new(false),
            lost: AtomicBool::new(false),
            crumbs: std::sync::OnceLock::new(),
            structures: std::sync::OnceLock::new(),
            vk: vk.clone(),
        });
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(slots[0].family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a live device and a plain creation.
        let pool = unsafe { vk.raw().create_command_pool(&pool_info, None) }?;
        let zeroing = Zeroing {
            pool,
            timeline: zero_timeline,
            flushed: 0,
            pending: Vec::new(),
            images: Vec::new(),
            aliased: Vec::new(),
            in_flight: Vec::new(),
            free: Vec::new(),
        };
        let mut core = Self {
            vk,
            engine,
            slots,
            graphics,
            copies,
            memory,
            families,
            buffer_bits: 0,
            sparse: None,
            watch: watch.clone(),
            thread: Mutex::new(None),
            zeroing: Mutex::new(zeroing),
            zero_timeline,
            zero_flushed: AtomicU64::new(0),
            scopes: Mutex::default(),
            aliased: Default::default(),
            crumbs: None,
            isolate: Isolate::from_env(),
            scratch: Arc::default(),
            suballoc: Arc::default(),
            reruns: Default::default(),
            queue_counts: QueueCounts::default(),
        };
        let mut families = Vec::new();
        let info = core.buffer_info(1 << 16, false, &mut families);
        let ask = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
        let mut needs = vk::MemoryRequirements2::default();
        // SAFETY: a live device; `ask` describes a valid buffer (1.3 core).
        unsafe {
            core.vk
                .raw()
                .get_device_buffer_memory_requirements(&ask, &mut needs)
        };
        core.buffer_bits = needs.memory_requirements.memory_type_bits;
        let caps = *core.vk.caps();
        if caps.sparse_binding && caps.sparse_residency_buffer {
            let info = core.buffer_info(1 << 16, true, &mut families);
            let ask = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
            let mut needs = vk::MemoryRequirements2::default();
            // SAFETY: as above, for a sparse buffer the device offers.
            unsafe {
                core.vk
                    .raw()
                    .get_device_buffer_memory_requirements(&ask, &mut needs)
            };
            let page = needs.memory_requirements.alignment;
            if page != 0 && (1 << 16) % page == 0 {
                core.sparse = Some(needs.memory_requirements.memory_type_bits);
            }
        }
        core.crumbs = crate::d3d12::crumbs::Crumbs::new(&core, options.breadcrumbs).map(Arc::new);
        match &core.crumbs {
            Some(c) => {
                let _ = watch.crumbs.set(c.clone());
                tracing::info!(level = ?c.level, "d3d12 on vulkan: breadcrumbs on (VK_AMD_buffer_marker)");
            }
            None if options.breadcrumbs != crate::d3d12::crumbs::Level::Off => {
                tracing::info!(
                    "d3d12 on vulkan: no breadcrumbs: the device has no VK_AMD_buffer_marker"
                );
            }
            None => {}
        }
        let thread = std::thread::Builder::new()
            .name("vulkan d3d12 watcher".into())
            .spawn(move || watch.run())
            .context("the watcher thread")?;
        *core.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
        Ok(Arc::new(core))
    }

    /// The description of a buffer of `size` bytes: every use a D3D12
    /// buffer can be put to, since D3D12 names none when one is made, and
    /// shared by every queue family. `sparse` for a reserved buffer.
    /// `families` keeps the family list the description points to.
    pub fn buffer_info<'a>(
        &self,
        size: u64,
        sparse: bool,
        families: &'a mut Vec<u32>,
    ) -> vk::BufferCreateInfo<'a> {
        let caps = self.vk.caps();
        let mut usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if caps.acceleration_structure {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        }
        let mut flags = vk::BufferCreateFlags::empty();
        if sparse {
            flags |= vk::BufferCreateFlags::SPARSE_BINDING;
            if caps.sparse_residency_buffer {
                flags |= vk::BufferCreateFlags::SPARSE_RESIDENCY;
            }
            if caps.sparse_residency_aliased {
                flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
            }
        }
        families.clone_from(&self.families);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .flags(flags);
        if families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families)
        } else {
            info.sharing_mode(vk::SharingMode::EXCLUSIVE)
        }
    }

    /// Whether the device was lost.
    pub fn lost(&self) -> bool {
        self.watch.lost.load(Ordering::Acquire)
    }

    /// Notes a Vulkan error: a lost device is lost for good.
    pub fn failed(&self, r: vk::Result) -> HRESULT {
        if r == vk::Result::ERROR_DEVICE_LOST {
            self.watch.lose();
            self.watch.wake();
        }
        hresult(r)
    }

    /// Notes a timeline that reads `u64::MAX` with no such value issued:
    /// what a driver may leave of a device that faulted, with no
    /// `VK_ERROR_DEVICE_LOST` from any call.
    pub fn counter_lost(&self) {
        self.watch.lose();
        self.watch.wake();
    }

    /// Submits to slot `slot`: waits, command buffers, signals, and the
    /// slot's own timeline signalled one higher, whose value it returns.
    /// Waits and signals are for every stage: a D3D12 fence wait holds all
    /// the queue's later work, a signal follows all its earlier work
    /// (`vkQueueSubmit2`: the first synchronization scope of a signal
    /// "includes every command in the same batch ... and all commands that
    /// occur earlier in submission order"; the second scope of a wait,
    /// those in the batch "and all commands that occur later").
    pub fn submit(
        &self,
        slot: usize,
        waits: &[(vk::Semaphore, u64)],
        commands: &[vk::CommandBuffer],
        signals: &[(vk::Semaphore, u64)],
    ) -> std::result::Result<u64, HRESULT> {
        self.flush_sparse(slot)?;
        let zeroed = self.flush_zeroing()?;
        let s = &self.slots[slot];
        let device = self.vk.raw();
        let info = |(semaphore, value): (vk::Semaphore, u64)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        };
        self.vk.queues()[s.queue].with(|queue| {
            let value = s.submitted.load(Ordering::Relaxed) + 1;
            let mut wait: Vec<_> = waits.iter().copied().map(info).collect();
            let bound = s.bound.load(Ordering::Relaxed);
            if bound != 0 {
                wait.push(info((s.timeline, bound)));
            }
            let zero_waited = s.zero_waited.load(Ordering::Relaxed);
            if zeroed > zero_waited {
                wait.push(info((self.zeroing_timeline(), zeroed)));
            }
            let mut signal: Vec<_> = signals.iter().copied().map(info).collect();
            signal.push(info((s.timeline, value)));
            let buffers: Vec<_> = commands
                .iter()
                .map(|&c| vk::CommandBufferSubmitInfo::default().command_buffer(c))
                .collect();
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&buffers)
                .signal_semaphore_infos(&signal);
            let began = std::time::Instant::now();
            // SAFETY: the queue is held; every handle is live, and the
            // command buffers are executable (closed lists).
            let submitted = unsafe { device.queue_submit2(queue, &[submit], vk::Fence::null()) };
            let counts = &self.queue_counts;
            counts.submissions.fetch_add(1, Ordering::Relaxed);
            QueueCounts::add(&counts.submit_us, began);
            submitted.map_err(|r| {
                tracing::error!(result = ?r, slot, buffers = commands.len(), "d3d12 on vulkan: vkQueueSubmit2 failed");
                self.failed(r)
            })?;
            // Only timeline waits are kept: a binary semaphore (a present's
            // acquire, waited at value 0) has no counter to read, and the
            // presentation engine signals it without anything more
            // submitted; a timeline wait at 0 is met already.
            if waits.iter().any(|&(_, v)| v != 0) {
                let mut kept = s.waits.lock().unwrap_or_else(|e| e.into_inner());
                kept.extend(
                    waits
                        .iter()
                        .filter(|&&(_, v)| v != 0)
                        .map(|&(semaphore, v)| (semaphore, v, value)),
                );
            }
            s.submitted.store(value, Ordering::Release);
            s.bound.store(0, Ordering::Relaxed);
            s.zero_waited
                .store(zero_waited.max(zeroed), Ordering::Relaxed);
            Ok(value)
        })
    }

    /// Enqueues sparse buffer memory binds on slot `slot` to be submitted
    /// together as one `vkQueueBindSparse` before the slot's next submission.
    /// If the new binds overlap an already-queued range on the same buffer,
    /// the earlier batch is flushed first so Vulkan executes them in order.
    pub fn queue_sparse(
        &self,
        slot: usize,
        buffer: vk::Buffer,
        binds: Vec<vk::SparseMemoryBind>,
        keep: impl Send + 'static,
    ) -> std::result::Result<(), HRESULT> {
        let s = &self.slots[slot];
        let overlap = {
            let pending = s.pending_sparse.lock().unwrap_or_else(|e| e.into_inner());
            pending
                .entries
                .iter()
                .any(|(b, existing)| *b == buffer && sparse_ranges_overlap(existing, &binds))
        };
        if overlap {
            self.flush_sparse(slot)?;
        }
        let mut pending = s.pending_sparse.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, existing)) = pending.entries.iter_mut().find(|(b, _)| *b == buffer) {
            existing.extend(binds);
        } else {
            pending.entries.push((buffer, binds));
        }
        pending.keep.push(Box::new(keep));
        s.has_pending_sparse.store(true, Ordering::Release);
        Ok(())
    }

    /// Flushes any batched sparse binds accumulated on slot `slot` in a single
    /// `vkQueueBindSparse` call on the dedicated sparse queue (or the slot's
    /// queue if no dedicated sparse queue exists).
    pub fn flush_sparse(&self, slot: usize) -> std::result::Result<(), HRESULT> {
        let s = &self.slots[slot];
        if !s.has_pending_sparse.load(Ordering::Acquire) {
            return Ok(());
        }
        let pending = {
            let mut guard = s.pending_sparse.lock().unwrap_or_else(|e| e.into_inner());
            s.has_pending_sparse.store(false, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        if pending.entries.is_empty() {
            return Ok(());
        }
        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo> = pending
            .entries
            .iter()
            .map(|(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buffer)
                    .binds(binds)
            })
            .collect();
        let res = self.bind_sparse_now(slot, &buffer_binds);
        let keep = pending.keep;
        self.retire(move |_| drop(keep));
        res
    }

    /// Binds memory to sparse buffers on slot `slot`, after everything
    /// submitted to it before and before everything submitted after
    /// ([`Slot::bound`]), as `UpdateTileMappings` is on D3D12.
    pub fn bind_sparse(
        &self,
        slot: usize,
        binds: &[vk::SparseBufferMemoryBindInfo],
    ) -> std::result::Result<(), HRESULT> {
        self.flush_sparse(slot)?;
        self.bind_sparse_now(slot, binds)
    }

    fn bind_sparse_now(
        &self,
        slot: usize,
        binds: &[vk::SparseBufferMemoryBindInfo],
    ) -> std::result::Result<(), HRESULT> {
        let zeroed = self.flush_zeroing()?;
        let s = &self.slots[slot];
        let device = self.vk.raw();
        let sparse_q = self.vk.sparse_queue();
        // Serialize `s.submitted` / `s.bound` updates under the slot's queue
        // lock, while submitting `vkQueueBindSparse` to the dedicated sparse
        // `VkQueue` when available so AMD's driver does not drain the
        // rendering queue.
        self.vk.queues()[s.queue].with(|slot_queue| {
            let before = s.submitted.load(Ordering::Relaxed);
            let value = before + 1;
            let mut waits = Vec::with_capacity(2);
            let mut wait_values = Vec::with_capacity(2);
            if before > 0 {
                waits.push(s.timeline);
                wait_values.push(before);
            }
            if zeroed > s.zero_waited.load(Ordering::Relaxed) {
                waits.push(self.zeroing_timeline());
                wait_values.push(zeroed);
            }
            let signals = [s.timeline];
            let signal_values = [value];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            let info = vk::BindSparseInfo::default()
                .wait_semaphores(&waits)
                .buffer_binds(binds)
                .signal_semaphores(&signals)
                .push_next(&mut values);
            let submitted = match sparse_q {
                Some(sq) => sq.with(|q| {
                    // SAFETY: dedicated sparse queue held; timeline semaphores
                    // keep strict slot ordering; every handle is live.
                    unsafe { device.queue_bind_sparse(q, &[info], vk::Fence::null()) }
                }),
                None => {
                    // SAFETY: the slot's queue is held and supports sparse
                    // binding (the caller checks); every handle is live.
                    unsafe { device.queue_bind_sparse(slot_queue, &[info], vk::Fence::null()) }
                }
            };
            submitted.map_err(|r| self.failed(r))?;
            s.submitted.store(value, Ordering::Release);
            s.bound.store(value, Ordering::Relaxed);
            s.zero_waited.fetch_max(zeroed, Ordering::Relaxed);
            Ok(())
        })
    }

    /// The value of the last submission to slot `slot`.
    pub fn submitted(&self, slot: usize) -> u64 {
        self.slots[slot].submitted.load(Ordering::Acquire)
    }

    /// Whether slot `slot` has run its submission of `value` (or the
    /// device is lost).
    pub fn ran(&self, slot: usize, value: u64) -> bool {
        let mut after = vec![0; self.slots.len() + 1];
        after[slot] = value;
        self.watch.reached(&after)
    }

    /// Waits until every `(timeline, value)` of `runs` is reached: a list's
    /// earlier submissions, before its command buffer is submitted again
    /// ([`crate::d3d12::list::List::runs_pending`]). Gives up after
    /// [`RERUN_PATIENCE`], said at error level (that run may wait for a
    /// signal only the caller would give later), and on a lost device.
    pub fn wait_runs(&self, runs: &[(vk::Semaphore, u64)]) {
        if runs.is_empty() {
            return;
        }
        let began = std::time::Instant::now();
        let (semaphores, values): (Vec<_>, Vec<_>) = runs.iter().copied().unzip();
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        loop {
            // SAFETY: the slots' timelines live as long as the core.
            match unsafe { self.vk.raw().wait_semaphores(&info, 100_000_000) } {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) if !self.lost() && began.elapsed() < RERUN_PATIENCE => {}
                Err(vk::Result::TIMEOUT) => {
                    if !self.lost() {
                        tracing::error!(
                            waited_ms = began.elapsed().as_millis() as u64,
                            "d3d12 on vulkan: a list executed again while an earlier run of it still \
                             waits; submitted again regardless"
                        );
                    }
                    break;
                }
                Err(r) => {
                    let _ = self.failed(r);
                    break;
                }
            }
        }
        self.reruns[0].fetch_add(1, Ordering::Relaxed);
        self.reruns[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Runs `run` once every queue has run all that was submitted to it so
    /// far: now, where that is so already, else on the watcher thread when
    /// it is. The deferred-destruction rule of this module.
    ///
    /// The fills of zeros submitted so far count as submitted work (they
    /// run on the first slot's queue but signal a timeline of their own):
    /// memory let go while its fill runs is freed after it, not under it.
    /// [`Core::forget_zero`] before a retire makes that so for a fill of
    /// that memory taken by a flush on another thread meanwhile: the flush
    /// stores its value before it lets the zeroing lock go.
    pub fn retire(&self, run: impl FnOnce(&ash::Device) + Send + 'static) {
        let after: Vec<u64> = self
            .slots
            .iter()
            .map(|s| s.submitted.load(Ordering::Acquire))
            .chain([self.zero_flushed.load(Ordering::Acquire)])
            .collect();
        if self.watch.reached(&after) {
            run(self.vk.raw());
            return;
        }
        self.watch.add(|items| {
            items.doomed.push(Doomed {
                after,
                run: Box::new(run),
            })
        });
    }

    /// Sets `event` once `timeline` reaches `value`.
    pub fn set_event_at(&self, timeline: Arc<Timeline>, value: u64, event: isize) {
        self.watch
            .add(|items| items.events.push((timeline, value, event)));
    }

    /// Fills `size` bytes of `memory` (of a type the CPU does not map)
    /// with zeros before any queue runs what is submitted next. `false`
    /// where no buffer can be made over the memory (its type takes none):
    /// it is left as the driver gave it.
    pub fn zero(&self, memory: vk::DeviceMemory, size: u64, type_index: u32) -> bool {
        if self.buffer_bits & (1 << type_index) == 0 {
            return false;
        }
        let device = self.vk.raw();
        let mut families = Vec::new();
        let info = self.buffer_info(size, false, &mut families);
        // SAFETY: a live device; the buffer is bound to the memory, whose
        // type it takes, at 0, and destroyed after the fill.
        let buffer = unsafe {
            let Ok(buffer) = device.create_buffer(&info, None) else {
                return false;
            };
            if device.bind_buffer_memory(buffer, memory, 0).is_err() {
                device.destroy_buffer(buffer, None);
                return false;
            }
            buffer
        };
        self.zeroing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .push(ZeroFill {
                memory,
                buffer,
                offset: 0,
                size,
                destroy_buffer: true,
            });
        true
    }

    /// Fills `[offset, offset + size)` of `buffer` (a block's persistent
    /// `TRANSFER_DST` buffer on `memory`) with zeros before any queue runs
    /// what is submitted next.
    pub fn zero_range(&self, memory: vk::DeviceMemory, buffer: vk::Buffer, offset: u64, size: u64) {
        self.zeroing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .push(ZeroFill {
                memory,
                buffer,
                offset,
                size,
                destroy_buffer: false,
            });
    }

    /// Forgets the fill of `memory` that is not submitted yet: the memory
    /// is being given back.
    pub fn forget_zero(&self, memory: vk::DeviceMemory) {
        let mut zeroing = self.zeroing.lock().unwrap_or_else(|e| e.into_inner());
        zeroing.pending.retain(|f| {
            if f.memory == memory && f.destroy_buffer {
                // SAFETY: the buffer was never submitted.
                unsafe { self.vk.raw().destroy_buffer(f.buffer, None) };
            }
            f.memory != memory
        });
    }

    /// Forgets an unsubmitted range fill on a suballocated slice that is
    /// being given back.
    pub fn forget_zero_range(&self, memory: vk::DeviceMemory, offset: u64, size: u64) {
        let mut zeroing = self.zeroing.lock().unwrap_or_else(|e| e.into_inner());
        zeroing.pending.retain(|f| {
            !(f.memory == memory && !f.destroy_buffer && f.offset == offset && f.size == size)
        });
    }

    /// Lets the report of a lost device say what ray-tracing structure the
    /// buffer at an address holds (the device's ray tracing, once).
    pub(crate) fn watch_structures(&self, f: Structures) {
        let _ = self.watch.structures.set(f);
    }

    /// Brings the new texture `image` out of `UNDEFINED` before any queue
    /// runs what is submitted next: every tracked subresource to its home
    /// layout (the one a shader reads `COMMON` in), cleared to zeros first
    /// where `clear`. A texture a title reads before it writes it then
    /// reads zeros, as a new D3D12 texture does, and no command or view
    /// ever meets it in `UNDEFINED`. The layouts the submissions leave it
    /// in start at home ([`crate::d3d12::layout`], rule 4).
    ///
    /// Only for memory nothing else has used: the work runs ahead of the
    /// next submission, unordered with work already submitted.
    pub fn init_image(&self, image: Arc<crate::d3d12::texture::Image>, clear: bool) {
        {
            let mut global = image.global.lock().unwrap_or_else(|e| e.into_inner());
            for (unit, g) in global.iter_mut().enumerate() {
                let (_, _, plane) = image.unit_split(unit as u32);
                *g = image.home(plane);
            }
        }
        self.zeroing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .images
            .push((image, clear));
    }

    /// Forgets the start of `image` that is not submitted yet: the
    /// texture is being destroyed.
    pub fn forget_image(&self, image: vk::Image) {
        let mut z = self.zeroing.lock().unwrap_or_else(|e| e.into_inner());
        z.images.retain(|(i, _)| i.raw != image);
        z.aliased.retain(|i| i.raw != image);
    }

    /// [`Core::init_image`] for a new texture placed on heap memory another
    /// resource used, which work already submitted may still be using:
    /// moved to its home layout (not cleared: D3D12 leaves its contents
    /// undefined) by the next flush that can order it after all the work
    /// submitted before ([`Core::quiet`]), where no list has moved it by
    /// then. Until then it is in `UNDEFINED`, and the first list that
    /// touches it moves it, as before.
    pub fn init_aliased_image(&self, image: Arc<crate::d3d12::texture::Image>) {
        self.zeroing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .aliased
            .push(image);
    }

    /// The value each slot has been submitted up to (0 where all of it has
    /// run), where all of that work runs without anything more being
    /// submitted or signalled: no submission still to run waits for a
    /// fence value not reached yet. `None` where one does: work ordered
    /// after it could wait for a signal only later work gives.
    fn quiet(&self) -> Option<Vec<u64>> {
        if self
            .slots
            .iter()
            .any(|s| s.has_pending_sparse.load(Ordering::Acquire))
        {
            return None;
        }
        let device = self.vk.raw();
        let mut out = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            let submitted = s.submitted.load(Ordering::Acquire);
            // SAFETY: the slot's live timeline.
            let done = unsafe { device.get_semaphore_counter_value(s.timeline) }.ok()?;
            let mut waits = s.waits.lock().unwrap_or_else(|e| e.into_inner());
            waits.retain(|&(_, _, at)| at > done);
            for &(semaphore, value, _) in waits.iter() {
                // SAFETY: the fence's timeline, alive while a submission
                // that waits for it has not run (a fence let go is
                // destroyed once all work submitted before has run).
                match unsafe { device.get_semaphore_counter_value(semaphore) } {
                    Ok(reached) if reached >= value => {}
                    _ => return None,
                }
            }
            out.push(if done >= submitted { 0 } else { submitted });
        }
        Some(out)
    }

    fn zeroing_timeline(&self) -> vk::Semaphore {
        self.zero_timeline
    }

    /// Submits the fills waiting ([`Core::zero`]) on the first slot: the
    /// zeroing timeline's value every submission is to wait for.
    fn flush_zeroing(&self) -> std::result::Result<u64, HRESULT> {
        let mut z = self.zeroing.lock().unwrap_or_else(|e| e.into_inner());
        if z.pending.is_empty()
            && z.images.is_empty()
            && z.in_flight.is_empty()
            && z.aliased.is_empty()
        {
            return Ok(z.flushed);
        }
        let device = self.vk.raw();
        // SAFETY: a live semaphore.
        let done = unsafe { device.get_semaphore_counter_value(z.timeline) }
            .map_err(|r| self.failed(r))?;
        // The buffers of fills that have run go now, whether or not
        // there is more to fill (they hold no memory, but are objects).
        let (finished, running): (Vec<_>, Vec<_>) =
            z.in_flight.drain(..).partition(|(v, _, _)| *v <= done);
        z.in_flight = running;
        for (_, command, buffers) in finished {
            for b in buffers {
                // SAFETY: the fill that used it has run.
                unsafe { device.destroy_buffer(b, None) };
            }
            z.free.push(command);
        }
        // Textures on memory used before: started after all the work
        // submitted so far, where that can be waited for, those no list
        // has moved out of `UNDEFINED` yet.
        let mut after: Vec<(vk::Semaphore, u64)> = Vec::new();
        if !z.aliased.is_empty() {
            match self.quiet() {
                None => {
                    self.aliased[ALIASED_LEFT].fetch_add(1, Ordering::Relaxed);
                }
                Some(values) => {
                    let mut started = 0;
                    for image in std::mem::take(&mut z.aliased) {
                        let mut global = image.global.lock().unwrap_or_else(|e| e.into_inner());
                        if global.iter().all(|&g| g == vk::ImageLayout::UNDEFINED) {
                            for (unit, g) in global.iter_mut().enumerate() {
                                let (_, _, plane) = image.unit_split(unit as u32);
                                *g = image.home(plane);
                            }
                            drop(global);
                            z.images.push((image, false));
                            started += 1;
                        } else {
                            self.aliased[ALIASED_MOVED].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    self.aliased[ALIASED_STARTED].fetch_add(started, Ordering::Relaxed);
                    // Only a texture started here needs the work before:
                    // fills of new memory and starts of new textures do
                    // not, and a flush with none of these waits for
                    // nothing.
                    if started > 0 {
                        after = self
                            .slots
                            .iter()
                            .zip(values)
                            .filter(|&(_, v)| v != 0)
                            .map(|(s, v)| (s.timeline, v))
                            .collect();
                    }
                }
            }
        }
        if z.pending.is_empty() && z.images.is_empty() {
            return Ok(z.flushed);
        }
        let command = match z.free.pop() {
            Some(c) => c,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(z.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is ours and held under the lock.
                unsafe { device.allocate_command_buffers(&info) }.map_err(|r| self.failed(r))?[0]
            }
        };
        let pending = std::mem::take(&mut z.pending);
        let images = std::mem::take(&mut z.images);
        // SAFETY: the pool is held under the lock; the command buffer is
        // not pending (new, or its fill has run).
        unsafe {
            device
                .begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|r| self.failed(r))?;
            for f in &pending {
                device.cmd_fill_buffer(command, f.buffer, f.offset, f.size & !3, 0);
            }
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().memory_barriers(&barrier),
            );
            record_image_starts(device, command, &images);
            device
                .end_command_buffer(command)
                .map_err(|r| self.failed(r))?;
        }
        let value = z.flushed + 1;
        let s = &self.slots[0];
        let timeline = z.timeline;
        self.vk.queues()[s.queue].with(|queue| {
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            if !after.is_empty() {
                self.aliased[ALIASED_FLUSHES].fetch_add(1, Ordering::Relaxed);
            }
            let wait: Vec<_> = after
                .iter()
                .map(|&(semaphore, value)| {
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(semaphore)
                        .value(value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                })
                .collect();
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&commands)
                .signal_semaphore_infos(&signal);
            // SAFETY: the queue is held; the command buffer is executable.
            unsafe { device.queue_submit2(queue, &[submit], vk::Fence::null()) }.map_err(|r| {
                tracing::error!(result = ?r, "d3d12 on vulkan: vkQueueSubmit2 of the zero fills failed");
                self.failed(r)
            })
        })?;
        z.flushed = value;
        self.zero_flushed.store(value, Ordering::Release);
        z.in_flight.push((
            value,
            command,
            pending
                .into_iter()
                .filter(|f| f.destroy_buffer)
                .map(|f| f.buffer)
                .collect(),
        ));
        Ok(value)
    }
}

/// Records the starts of new textures ([`Core::init_image`]): out of
/// `UNDEFINED` to `TRANSFER_DST_OPTIMAL` and cleared to zeros where asked,
/// then to each subresource's home layout.
///
/// # Safety
/// `command` is recording on `device`; the images are live and not used
/// by any work submitted before it.
unsafe fn record_image_starts(
    device: &ash::Device,
    command: vk::CommandBuffer,
    images: &[(Arc<crate::d3d12::texture::Image>, bool)],
) {
    use crate::d3d12::layout::{self, Move, Scope};
    if images.is_empty() {
        return;
    }
    let moves = |image: &crate::d3d12::texture::Image, from: Option<vk::ImageLayout>| {
        (0..image.units())
            .map(|unit| {
                let (_, _, plane) = image.unit_split(unit);
                let home = image.home(plane);
                match from {
                    None => Move {
                        unit,
                        old: vk::ImageLayout::UNDEFINED,
                        new: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    },
                    Some(l) => Move {
                        unit,
                        old: l,
                        new: home,
                    },
                }
            })
            .collect::<Vec<_>>()
    };
    let mut first = Vec::new();
    for (image, clear) in images {
        let m = if *clear {
            moves(image, None)
        } else {
            moves(image, Some(vk::ImageLayout::UNDEFINED))
        };
        first.extend(layout::barriers(
            image,
            &m,
            Scope::ALL_BEFORE,
            Scope::ALL_AFTER,
        ));
    }
    // SAFETY: the caller's word.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&first),
        )
    };
    let mut second = Vec::new();
    for (image, _) in images.iter().filter(|(_, clear)| *clear) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        };
        // SAFETY: as above; the image is in `TRANSFER_DST_OPTIMAL`, of a
        // colour format that is not compressed (the caller's choice of
        // `clear`) and made for transfers.
        unsafe {
            device.cmd_clear_color_image(
                command,
                image.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue::default(),
                &[range],
            )
        };
        let m = moves(image, Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL));
        second.extend(layout::barriers(
            image,
            &m,
            Scope::ALL_BEFORE,
            Scope::ALL_AFTER,
        ));
    }
    if !second.is_empty() {
        // SAFETY: as above.
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&second),
            )
        };
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        self.watch.stop.store(true, Ordering::Release);
        self.watch.wake();
        if let Some(thread) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take()
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
        let _ = self.vk.wait_idle();
        for s in &self.slots {
            s.has_pending_sparse.store(false, Ordering::Relaxed);
            *s.pending_sparse.lock().unwrap_or_else(|e| e.into_inner()) = PendingSparse::default();
        }
        let device = self.vk.raw();
        // What is due runs now, the queues being idle; running it may add
        // more (a heap's last placed buffer lets the heap go).
        loop {
            let items = std::mem::take(&mut *self.watch.items());
            if items.events.is_empty() && items.doomed.is_empty() {
                break;
            }
            for d in items.doomed {
                (d.run)(device);
            }
        }
        // SAFETY: the device is idle, and every scratch buffer given back
        // is in the pool now.
        unsafe { self.scratch.clear(device) };
        // SAFETY: the device is idle and all retired resources have returned
        // their slices to the suballocator above.
        unsafe { self.suballoc.clear(device) };
        if let Some(c) = self.crumbs.take() {
            // SAFETY: the device is idle: no marker is still to be written.
            unsafe { c.destroy(device) };
        }
        let z = self.zeroing.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the device is idle and nothing else holds these.
        unsafe {
            for f in &z.pending {
                if f.destroy_buffer {
                    device.destroy_buffer(f.buffer, None);
                }
            }
            for (_, _, buffers) in &z.in_flight {
                for &b in buffers {
                    device.destroy_buffer(b, None);
                }
            }
            device.destroy_command_pool(z.pool, None);
            device.destroy_semaphore(z.timeline, None);
            for s in &self.slots {
                device.destroy_semaphore(s.timeline, None);
            }
            device.destroy_semaphore(self.watch.wake, None);
        }
    }
}

impl Watch {
    fn items(&self) -> std::sync::MutexGuard<'_, Items> {
        self.items.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wakes the watcher: its timeline one higher. Under a lock, as a
    /// timeline's host signals must rise.
    fn wake(&self) {
        let mut woken = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        *woken += 1;
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.wake)
            .value(*woken);
        // SAFETY: a live semaphore; the value rises.
        let _ = unsafe { self.vk.raw().signal_semaphore(&info) };
    }

    /// The device was lost: every wait ends and everything is due. The
    /// first to see it says what the driver knows of why
    /// (`VK_EXT_device_fault`, [`crate::Device::fault_report`]), once: the
    /// driver keeps the report only until the device is destroyed.
    fn lose(&self) {
        if !self.lost.swap(true, Ordering::AcqRel) {
            tracing::error!(
                report = %self.vk.fault_report(),
                breadcrumbs = %self.crumbs.get().map_or_else(
                    || "off".to_owned(),
                    |c| c.report(
                        &|a| crate::d3d12::crumbs::where_is(&self.vk, a),
                        &|a| self.structures.get().and_then(|f| f(a)),
                    )
                ),
                "d3d12 on vulkan: the device was lost"
            );
        }
    }

    fn add(&self, f: impl FnOnce(&mut Items)) {
        f(&mut self.items());
        self.wake();
    }

    /// Whether every slot has run up to `after`, reading the counters it
    /// does not know to be there yet.
    fn reached(&self, after: &[u64]) -> bool {
        if self.lost.load(Ordering::Acquire) {
            return true;
        }
        after.iter().enumerate().all(|(i, &v)| {
            if self.completed[i].load(Ordering::Acquire) >= v {
                return true;
            }
            // SAFETY: a live semaphore.
            match unsafe { self.vk.raw().get_semaphore_counter_value(self.slots[i]) } {
                // The host's own counters rise by one a submission: one
                // at `u64::MAX` is a device that faulted, which a driver
                // may say this way alone, with no error from any call.
                Ok(u64::MAX) => {
                    self.lose();
                    true
                }
                Ok(now) => {
                    self.completed[i].fetch_max(now, Ordering::AcqRel);
                    now >= v
                }
                Err(_) => {
                    self.lose();
                    true
                }
            }
        })
    }

    /// Reads every slot's counter into [`Watch::completed`], once: what a
    /// pass of the watcher decides by, and waits on, is then all as of
    /// now. ([`Watch::reached`] reads a slot only while the slots before
    /// it are there, so a pass that decided by it alone kept the last
    /// read of a later slot, which may be behind: the watcher then waited
    /// for a value that slot had passed, the wait ended at once, and the
    /// watcher went round without sleeping until the slot before it was
    /// there too, about 40,000 times a second in play.)
    fn refresh(&self) {
        if self.lost.load(Ordering::Acquire) {
            return;
        }
        for (i, &slot) in self.slots.iter().enumerate() {
            // SAFETY: a live semaphore.
            match unsafe { self.vk.raw().get_semaphore_counter_value(slot) } {
                // As in `reached`: a counter at `u64::MAX` is a fault.
                Ok(u64::MAX) | Err(_) => {
                    self.lose();
                    return;
                }
                Ok(now) => {
                    self.completed[i].fetch_max(now, Ordering::AcqRel);
                }
            }
        }
    }

    /// Whether every slot had run up to `after` at the last read.
    fn read_reached(&self, after: &[u64]) -> bool {
        self.lost.load(Ordering::Acquire)
            || after
                .iter()
                .zip(&self.completed)
                .all(|(&v, done)| done.load(Ordering::Acquire) >= v)
    }

    /// Sets the events that are due and takes the destruction that is.
    fn due(&self) -> Vec<Doomed> {
        self.refresh();
        let lost = self.lost.load(Ordering::Acquire);
        let mut items = self.items();
        items.events.retain(|(timeline, value, event)| {
            let reached = lost || timeline.value().map_or(true, |v| v >= *value);
            if reached {
                // SAFETY: the title's event handle, as it passed it.
                let _ = unsafe {
                    windows::Win32::System::Threading::SetEvent(windows::Win32::Foundation::HANDLE(
                        *event as *mut core::ffi::c_void,
                    ))
                };
            }
            !reached
        });
        let doomed = std::mem::take(&mut items.doomed);
        drop(items);
        let (due, wait): (Vec<_>, Vec<_>) = doomed
            .into_iter()
            .partition(|d| self.read_reached(&d.after));
        self.items().doomed.extend(wait);
        due
    }

    fn run(&self) {
        loop {
            if self.stop.load(Ordering::Acquire) {
                return;
            }
            self.passes.fetch_add(1, Ordering::Relaxed);
            let woken = *self.woken.lock().unwrap_or_else(|e| e.into_inner());
            let due = self.due();
            if !due.is_empty() {
                for d in due {
                    (d.run)(self.vk.raw());
                }
                continue;
            }
            if self.lost.load(Ordering::Acquire) {
                // No wait ends on a lost device; what is added is due at
                // once, and is looked at this often.
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            // The semaphores to wait on, any of them: the watcher's own,
            // each event's fence, each slot at the least value something
            // waits for. The fences are held across the wait.
            let mut held = Vec::new();
            let mut semaphores = vec![self.wake];
            let mut values = vec![woken + 1];
            {
                let items = self.items();
                for (timeline, value, _) in &items.events {
                    semaphores.push(timeline.raw);
                    values.push(*value);
                    held.push(timeline.clone());
                }
                for (i, &slot) in self.slots.iter().enumerate() {
                    let done = self.completed[i].load(Ordering::Acquire);
                    if let Some(least) = items
                        .doomed
                        .iter()
                        .map(|d| d.after[i])
                        .filter(|&v| v > done)
                        .min()
                    {
                        semaphores.push(slot);
                        values.push(least);
                    }
                }
            }
            let info = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::ANY)
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: every semaphore is live: the slots' and the
            // watcher's live as long as the thread, the fences are held.
            if let Err(e) = unsafe { self.vk.raw().wait_semaphores(&info, u64::MAX) } {
                tracing::error!(error = ?e, "vulkan d3d12: the watcher's wait failed; the device is lost");
                self.lose();
            }
            drop(held);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use windows_core::Interface;

    /// Sets a flag when dropped: what `Core::free` lets go after the
    /// memory.
    struct Flag(Arc<AtomicBool>);

    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// A submission waiting on a binary semaphore (a present waits on its
    /// acquire's) leaves nothing for [`Core::quiet`] to read the counter
    /// of: the validation layer reported every such read
    /// (VUID-vkGetSemaphoreCounterValue-semaphore-03255) while a present
    /// was in flight, and a driver may answer it with an error, which
    /// held off the starts of textures on used memory.
    #[test]
    fn a_wait_on_a_binary_semaphore_is_not_read_as_a_fence_wait() {
        let validation = crate::Instance::new(true).is_ok();
        let options = crate::d3d12::Options {
            validation,
            ..Default::default()
        };
        let device = match crate::d3d12::create_device(&options) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        let raw = core.vk.raw();
        // SAFETY: a live device; a plain binary semaphore.
        let binary = unsafe { raw.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
            .expect("a semaphore");
        let slot = &core.slots[0];
        core.vk.queues()[slot.queue].with(|queue| {
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(binary)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = vk::SubmitInfo2::default().signal_semaphore_infos(&signal);
            // SAFETY: the queue is held; the semaphore is live and unsignalled.
            unsafe { raw.queue_submit2(queue, &[submit], vk::Fence::null()) }.expect("submitted")
        });
        let before = crate::instance::validation_errors();
        let value = core.submit(0, &[(binary, 0)], &[], &[]).expect("submitted");
        assert!(
            slot.waits.lock().unwrap().iter().all(|w| w.0 != binary),
            "the binary wait was kept"
        );
        core.wait_runs(&[(slot.timeline, value)]);
        assert!(core.quiet().is_some(), "nothing waits for a fence");
        assert_eq!(
            crate::instance::validation_errors(),
            before,
            "{}",
            crate::instance::validation_messages().join("\n")
        );
        // SAFETY: the submission that waited on it has run.
        unsafe { raw.destroy_semaphore(binary, None) };
    }

    /// Something retired behind two slots, the first held at a gate and
    /// the second's work run (its counter not read since): the watcher
    /// waits until the gate opens. It used to keep the second slot's last
    /// read, wait for the value that slot had passed, and go round without
    /// sleeping (a core's worth of passes) until the first slot got there.
    #[test]
    fn the_watcher_sleeps_while_a_retired_object_waits_for_a_held_slot() {
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        if core.slots.len() < 2 {
            eprintln!("skipped: one queue slot");
            return;
        }
        let raw = core.vk.raw();
        let gate = timeline(&core.vk, 0).expect("a gate");
        core.submit(0, &[(gate, 1)], &[], &[])
            .expect("the held submission");
        let ran = core
            .submit(1, &[], &[], &[])
            .expect("the second slot's submission");
        core.wait_runs(&[(core.slots[1].timeline, ran)]);
        let freed = Arc::new(AtomicBool::new(false));
        let flag = Flag(freed.clone());
        core.retire(move |_| drop(flag));
        // The watcher's first passes for the retirement, then a stretch in
        // which nothing it waits for changes.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let before = core.watch.passes.load(Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(200));
        let passes = core.watch.passes.load(Ordering::Relaxed) - before;
        let early = freed.load(Ordering::Acquire);
        // The gate opens before anything is asserted: a device let go
        // with its queue held would wait for ever.
        let open = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        // SAFETY: a live semaphore; the value rises.
        unsafe { raw.signal_semaphore(&open) }.expect("the gate opens");
        assert!(!early, "freed while the first slot was held");
        assert!(
            passes < 20,
            "the watcher went round {passes} times in 200 ms with nothing changing"
        );
        let began = std::time::Instant::now();
        while !freed.load(Ordering::Acquire) {
            assert!(
                began.elapsed().as_secs() < 10,
                "never freed after the gate opened"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        core.vk.wait_idle().expect("idle");
        // SAFETY: nothing waits on the gate any more.
        unsafe { raw.destroy_semaphore(gate, None) };
    }

    /// Memory let go while its fill of zeros is submitted and not yet run
    /// is freed after the fill, not under it. The first slot's queue is
    /// held by a batch waiting on a gate (submitted outside the slot's
    /// count, so nothing else waits for it): the fill queued behind it
    /// cannot run until the gate opens, and the memory must still be
    /// there.
    #[test]
    fn memory_let_go_while_its_fill_of_zeros_runs_is_freed_after_the_fill() {
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        let raw = core.vk.raw();
        let gate = timeline(&core.vk, 0).expect("a gate");
        let slot0 = &core.slots[0];
        core.vk.queues()[slot0.queue].with(|queue| {
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(gate)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait);
            // SAFETY: the queue is held; the gate is live.
            unsafe { raw.queue_submit2(queue, &[submit], vk::Fence::null()) }.expect("submitted")
        });
        let m = core
            .allocate(1 << 20, crate::d3d12::memory::Kind::Card, u32::MAX, true)
            .expect("card memory");
        let value = core.flush_zeroing().expect("the fill submitted");
        assert!(value > 0, "a fill was submitted");
        let freed = Arc::new(AtomicBool::new(false));
        core.free(m, Flag(freed.clone()));
        // SAFETY: a live semaphore.
        let ran = unsafe { raw.get_semaphore_counter_value(core.zero_timeline) }.expect("read");
        let early = freed.load(Ordering::Acquire);
        // The gate opens before anything is asserted: a device let go
        // with its queue held would wait for ever.
        let open = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        // SAFETY: a live semaphore; the value rises.
        unsafe { raw.signal_semaphore(&open) }.expect("the gate opens");
        if ran >= value {
            eprintln!("skipped: the fill ran before the gate opened");
        } else {
            assert!(
                !early,
                "the memory was freed while its fill was still to run"
            );
        }
        let began = std::time::Instant::now();
        while !freed.load(Ordering::Acquire) {
            assert!(
                began.elapsed().as_secs() < 10,
                "the memory was never freed after its fill ran"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        core.vk.wait_idle().expect("idle");
        // SAFETY: nothing waits on the gate any more.
        unsafe { raw.destroy_semaphore(gate, None) };
    }

    /// A counter of the host's own at `u64::MAX`, which no submission
    /// gives it, is a lost device: what a driver may leave of a fault
    /// with no error from any call. A fence reads as D3D12's do after
    /// removal, and its signals are refused.
    #[test]
    fn a_queue_counter_at_the_largest_value_is_a_lost_device() {
        use windows::Win32::Graphics::Direct3D12::*;
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        // SAFETY: plain creation of a fence.
        let fence: ID3D12Fence =
            unsafe { device.CreateFence(3, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
        // SAFETY: a live fence.
        assert_eq!(unsafe { fence.GetCompletedValue() }, 3);
        let mut after = vec![0u64; core.slots.len() + 1];
        after[0] = 1;
        assert!(!core.watch.reached(&after), "nothing was submitted");
        assert!(!core.lost());
        let fault = vk::SemaphoreSignalInfo::default()
            .semaphore(core.slots[0].timeline)
            .value(u64::MAX);
        // SAFETY: a live semaphore with no signal pending; the value rises.
        if let Err(e) = unsafe { core.vk.raw().signal_semaphore(&fault) } {
            eprintln!("skipped: the counter cannot be set from here: {e:?}");
            return;
        }
        assert!(core.watch.reached(&after), "everything is due on a lost device");
        assert!(core.lost(), "the counter at u64::MAX was not taken as a loss");
        // SAFETY: a live fence.
        assert_eq!(unsafe { fence.GetCompletedValue() }, u64::MAX);
        // SAFETY: a live fence.
        assert!(unsafe { fence.Signal(9) }.is_err(), "a signal on a lost device");
    }

    /// A texture placed on memory another texture used is started (moved
    /// to its home layout) by the next flush that can order it after all
    /// the work submitted before: not while a submission waits for a fence
    /// value no one has signalled (work after it could wait for ever), and,
    /// once none does, after the work still in flight on another queue.
    #[test]
    fn a_texture_on_memory_used_before_is_started_after_the_work_before_it() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        let raw = core.vk.raw();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let place = |heap: &ID3D12Heap| {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain object creation.
            unsafe {
                device.CreatePlacedResource(
                    heap,
                    0,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
            }
            .expect("a placed texture");
            made.expect("a placed texture")
        };
        let layouts = |r: &ID3D12Resource| {
            let r = r
                .cast_object_ref::<crate::d3d12::resource::Resource>()
                .expect("ours");
            let image = r.image.as_ref().expect("a texture");
            let home = image.home(0);
            let global: Vec<i32> = image
                .global
                .lock()
                .unwrap()
                .iter()
                .map(|l| l.as_raw())
                .collect();
            (global, home.as_raw())
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 1 << 20,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                    ..Default::default()
                },
                &mut heap,
            )
        }
        .expect("a heap");
        let heap = heap.expect("a heap");
        let first = place(&heap);
        core.flush_zeroing().expect("the first started");
        // A submission waiting for a fence value no one has signalled.
        let fence = timeline(&core.vk, 0).expect("a fence's timeline");
        core.submit(0, &[(fence, 1)], &[], &[]).expect("submitted");
        let second = place(&heap);
        core.flush_zeroing().expect("flushed");
        let (global, home) = layouts(&second);
        assert!(
            global
                .iter()
                .all(|&g| g == vk::ImageLayout::UNDEFINED.as_raw()),
            "started while a submission before it waits for a fence: {global:?}"
        );
        let signal = vk::SemaphoreSignalInfo::default().semaphore(fence).value(1);
        // SAFETY: a live semaphore; the value rises.
        unsafe { raw.signal_semaphore(&signal) }.expect("the fence signalled");
        // Work in flight on a queue other than the first slot's (where the
        // starts run), held there by a gate outside the slot's count.
        let other = core
            .slots
            .iter()
            .position(|s| s.queue != core.slots[0].queue);
        let gate = timeline(&core.vk, 0).expect("a gate");
        let mut held = None;
        if let Some(k) = other {
            let slot = &core.slots[k];
            core.vk.queues()[slot.queue].with(|queue| {
                let wait = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(gate)
                    .value(1)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait);
                // SAFETY: the queue is held; the gate is live.
                unsafe { raw.queue_submit2(queue, &[submit], vk::Fence::null()) }
                    .expect("submitted")
            });
            held = Some(core.submit(k, &[], &[], &[]).expect("submitted"));
        }
        let value = core.flush_zeroing().expect("flushed");
        let (global, home2) = layouts(&second);
        assert_eq!(home, home2);
        assert!(
            global.iter().all(|&g| g == home),
            "not started once nothing before waits for a fence: {global:?}"
        );
        if held.is_some() {
            // SAFETY: a live semaphore.
            let ran = unsafe { raw.get_semaphore_counter_value(core.zero_timeline) }.expect("read");
            assert!(
                ran < value,
                "the start ran before the work in flight before it"
            );
        } else {
            eprintln!("one queue only: the start's order after other queues not seen");
        }
        let open = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        // SAFETY: a live semaphore; the value rises.
        unsafe { raw.signal_semaphore(&open) }.expect("the gate opens");
        core.vk.wait_idle().expect("idle");
        drop((first, second, heap));
        // SAFETY: nothing waits on them any more.
        unsafe {
            raw.destroy_semaphore(gate, None);
            raw.destroy_semaphore(fence, None);
        }
    }
    /// A flush that starts no texture on used memory (a list moved each
    /// one first) waits for no work in flight: its fill of new memory runs
    /// while another queue's work is still held.
    #[test]
    fn a_flush_that_starts_no_texture_on_used_memory_waits_for_no_work_in_flight() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let device = match crate::d3d12::create_device(&crate::d3d12::Options::default()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e:#}");
                return;
            }
        };
        let ours = device
            .cast_object_ref::<crate::d3d12::device::Device>()
            .expect("ours");
        let core = &ours.core;
        let raw = core.vk.raw();
        let Some(k) = core
            .slots
            .iter()
            .position(|s| s.queue != core.slots[0].queue)
        else {
            return eprintln!("skipped: one queue only");
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 1 << 20,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                    ..Default::default()
                },
                &mut heap,
            )
        }
        .expect("a heap");
        let heap = heap.expect("a heap");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let place = || {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain object creation.
            unsafe {
                device.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
            }
            .expect("a placed texture");
            made.expect("a placed texture")
        };
        let first = place();
        core.flush_zeroing().expect("the first started");
        // Work in flight on another queue, held by a gate outside its
        // slot's count, and counted work behind it.
        let gate = timeline(&core.vk, 0).expect("a gate");
        let slot = &core.slots[k];
        core.vk.queues()[slot.queue].with(|queue| {
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(gate)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait);
            // SAFETY: the queue is held; the gate is live.
            unsafe { raw.queue_submit2(queue, &[submit], vk::Fence::null()) }.expect("submitted")
        });
        core.submit(k, &[], &[], &[]).expect("submitted");
        // A texture on used memory that a list has moved already, and new
        // memory to fill.
        let second = place();
        {
            let r = second
                .cast_object_ref::<crate::d3d12::resource::Resource>()
                .expect("ours");
            let image = r.image.as_ref().expect("a texture");
            let home = image.home(0);
            image.global.lock().unwrap().iter_mut().for_each(|g| *g = home);
        }
        let m = core
            .allocate(1 << 16, crate::d3d12::memory::Kind::Card, u32::MAX, true)
            .expect("card memory");
        let value = core.flush_zeroing().expect("flushed");
        let began = std::time::Instant::now();
        let ran = loop {
            // SAFETY: a live semaphore.
            let ran = unsafe { raw.get_semaphore_counter_value(core.zero_timeline) }.expect("read");
            if ran >= value || began.elapsed().as_secs() >= 2 {
                break ran;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let open = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        // SAFETY: a live semaphore; the value rises.
        unsafe { raw.signal_semaphore(&open) }.expect("the gate opens");
        assert!(ran >= value, "the fill waited for the other queue's work");
        assert_eq!(core.aliased[ALIASED_FLUSHES].load(Ordering::Relaxed), 0);
        core.vk.wait_idle().expect("idle");
        core.free(m, ());
        drop((first, second, heap));
        // SAFETY: nothing waits on it any more.
        unsafe { raw.destroy_semaphore(gate, None) };
    }
}
