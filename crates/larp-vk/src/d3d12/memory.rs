//! Memory: D3D12's heap kinds on Vulkan's memory types, and `ID3D12Heap`.
//!
//! A D3D12 heap kind says where memory lies and how the CPU sees it; a
//! Vulkan memory type says the same with property flags. Each kind is a
//! [`Kind`], and each [`Kind`] the flags it needs, prefers and avoids
//! ([`Kind::wants`]):
//!
//! | D3D12 | [`Kind`] | needs | prefers | avoids |
//! |---|---|---|---|---|
//! | `DEFAULT`; `CUSTOM` `NOT_AVAILABLE` `L1` (`L0` on one memory) | `Card` | `DEVICE_LOCAL` | | `HOST_VISIBLE` |
//! | `GPU_UPLOAD` | `CardMapped` | `DEVICE_LOCAL HOST_VISIBLE HOST_COHERENT`, in a heap larger than a 256 MiB window | | `HOST_CACHED` |
//! | `UPLOAD`; `CUSTOM` `WRITE_COMBINE` `L0`; `CUSTOM` `NOT_AVAILABLE` `L0` (two memories) | `Upload` | `HOST_VISIBLE HOST_COHERENT` | | `DEVICE_LOCAL`, `HOST_CACHED` |
//! | `READBACK`; `CUSTOM` `WRITE_BACK` `L0` | `Readback` | `HOST_VISIBLE HOST_COHERENT` | `HOST_CACHED` | `DEVICE_LOCAL` |
//!
//! `DEFAULT` avoids memory the CPU sees so the window of the card's memory
//! the CPU maps is left to what needs it. `CUSTOM` `WRITE_BACK` `L0` is the
//! layer's memory both the CPU and the card read and write, cached on the
//! CPU: Vulkan's cached host memory, which the card reads over the bus.
//! The CPU's memory is always coherent here, so no write needs a flush.
//! Types with flags beyond these four (AMD's device-coherent memory,
//! protected or lazily allocated memory) are never chosen: they need
//! features the device is not made with.
//!
//! Memory the CPU sees is mapped whole once when it is made and stays
//! mapped until it is freed: `Map` hands out pointers into it.

use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, HRESULT, implement};

use crate::d3d12::core::Core;
use crate::d3d12::device::Device;
use crate::d3d12::object::{Base, device_child, stub};

/// Where a D3D12 heap's memory is, as this host makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The card's own memory; the CPU does not map it.
    Card,
    /// The card's own memory, mapped by the CPU (a large BAR).
    CardMapped,
    /// System memory the CPU writes, uncached.
    Upload,
    /// System memory the CPU reads, cached.
    Readback,
}

/// Flags a memory type may have; one with others is never chosen.
const KNOWN: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw()
        | vk::MemoryPropertyFlags::HOST_CACHED.as_raw(),
);

/// The heap of the card's memory larger than this is the whole of it
/// mapped (a large BAR), not the classic 256 MiB window.
const WINDOW: u64 = 256 << 20;

impl Kind {
    /// The flags a memory type for this kind needs, prefers, and avoids.
    pub fn wants(
        self,
    ) -> (
        vk::MemoryPropertyFlags,
        vk::MemoryPropertyFlags,
        vk::MemoryPropertyFlags,
    ) {
        use vk::MemoryPropertyFlags as F;
        let none = F::empty();
        match self {
            Kind::Card => (F::DEVICE_LOCAL, none, F::HOST_VISIBLE),
            Kind::CardMapped => (
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                none,
                F::HOST_CACHED,
            ),
            Kind::Upload => (
                F::HOST_VISIBLE | F::HOST_COHERENT,
                none,
                F::DEVICE_LOCAL | F::HOST_CACHED,
            ),
            Kind::Readback => (
                F::HOST_VISIBLE | F::HOST_COHERENT,
                F::HOST_CACHED,
                F::DEVICE_LOCAL,
            ),
        }
    }

    /// Whether the CPU maps memory of this kind (`ID3D12Resource::Map`).
    pub fn mapped(self) -> bool {
        self != Kind::Card
    }
}

/// The kind of memory D3D12 heap properties ask for, on a device with
/// one memory for the CPU and the card (`uma`) or two. `E_INVALIDARG`
/// where D3D12 refuses them: a CPU page property or memory pool given for
/// a heap type other than `CUSTOM`, or not given for `CUSTOM`, or the
/// CPU mapping the card's own memory (`L1`) through `CUSTOM`.
pub fn kind(props: &D3D12_HEAP_PROPERTIES, uma: bool) -> Result<Kind, HRESULT> {
    let page = props.CPUPageProperty;
    let pool = props.MemoryPoolPreference;
    let plain = page == D3D12_CPU_PAGE_PROPERTY_UNKNOWN && pool == D3D12_MEMORY_POOL_UNKNOWN;
    match props.Type {
        D3D12_HEAP_TYPE_DEFAULT if plain => Ok(Kind::Card),
        D3D12_HEAP_TYPE_UPLOAD if plain => Ok(Kind::Upload),
        D3D12_HEAP_TYPE_READBACK if plain => Ok(Kind::Readback),
        D3D12_HEAP_TYPE_GPU_UPLOAD if plain => Ok(Kind::CardMapped),
        D3D12_HEAP_TYPE_CUSTOM => match (page, pool) {
            (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_MEMORY_POOL_L1) if !uma => Ok(Kind::Card),
            (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_MEMORY_POOL_L0) if uma => Ok(Kind::Card),
            (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_MEMORY_POOL_L0) => Ok(Kind::Upload),
            (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0) => Ok(Kind::Upload),
            (D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0) => Ok(Kind::Readback),
            _ => Err(E_INVALIDARG),
        },
        _ => Err(E_INVALIDARG),
    }
}

/// `ID3D12Device::GetCustomHeapProperties`: a heap type as the `CUSTOM`
/// properties that mean the same.
pub fn custom_properties(kind: D3D12_HEAP_TYPE, uma: bool) -> D3D12_HEAP_PROPERTIES {
    let (page, pool) = match kind {
        D3D12_HEAP_TYPE_DEFAULT if uma => {
            (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_MEMORY_POOL_L0)
        }
        D3D12_HEAP_TYPE_DEFAULT => (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_MEMORY_POOL_L1),
        D3D12_HEAP_TYPE_UPLOAD => (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0),
        D3D12_HEAP_TYPE_READBACK => (D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0),
        D3D12_HEAP_TYPE_GPU_UPLOAD if uma => {
            (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0)
        }
        D3D12_HEAP_TYPE_GPU_UPLOAD => (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L1),
        _ => return D3D12_HEAP_PROPERTIES::default(),
    };
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: page,
        MemoryPoolPreference: pool,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

/// Heap properties as D3D12 gives them back: node masks of 0 are node 1.
pub fn normal_properties(props: &D3D12_HEAP_PROPERTIES) -> D3D12_HEAP_PROPERTIES {
    let one = |mask: u32| if mask == 0 { 1 } else { mask };
    D3D12_HEAP_PROPERTIES {
        CreationNodeMask: one(props.CreationNodeMask),
        VisibleNodeMask: one(props.VisibleNodeMask),
        ..*props
    }
}

/// The device's memory types and heaps, as read once.
pub struct Types {
    pub types: Vec<(vk::MemoryPropertyFlags, u32)>,
    pub heaps: Vec<(u64, vk::MemoryHeapFlags)>,
    /// One memory for the CPU and the card (an integrated adapter).
    pub uma: bool,
}

impl Types {
    pub fn read(vk: &crate::Device) -> Self {
        // SAFETY: the physical device came from this instance.
        let p = unsafe {
            vk.instance()
                .raw()
                .get_physical_device_memory_properties(vk.adapter.physical)
        };
        Self {
            types: p.memory_types[..p.memory_type_count as usize]
                .iter()
                .map(|t| (t.property_flags, t.heap_index))
                .collect(),
            heaps: p.memory_heaps[..p.memory_heap_count as usize]
                .iter()
                .map(|h| (h.size, h.flags))
                .collect(),
            uma: vk.adapter.kind == crate::instance::Kind::Integrated,
        }
    }

    /// The memory type for `kind` among the types in `bits`, `None` where
    /// none has what it needs.
    pub fn choose(&self, kind: Kind, bits: u32) -> Option<u32> {
        let (need, prefer, avoid) = kind.wants();
        self.types
            .iter()
            .enumerate()
            .filter(|&(i, &(flags, heap))| {
                bits & (1 << i) != 0
                    && flags.contains(need)
                    && KNOWN.contains(flags)
                    && (kind != Kind::CardMapped || self.heaps[heap as usize].0 > WINDOW)
            })
            .min_by_key(|&(i, &(flags, _))| {
                (
                    (flags & avoid).as_raw().count_ones(),
                    std::cmp::Reverse((flags & prefer).as_raw().count_ones()),
                    i,
                )
            })
            .map(|(i, _)| i as u32)
    }

    /// Whether `GPU_UPLOAD` heaps can be made for buffers
    /// (`D3D12_OPTIONS16.GPUUploadHeapSupported`).
    pub fn gpu_upload(&self, bits: u32) -> bool {
        self.choose(Kind::CardMapped, bits).is_some()
    }
}

/// A Vulkan allocation, mapped where its kind is.
pub struct Memory {
    pub raw: vk::DeviceMemory,
    pub size: u64,
    pub type_index: u32,
    /// Where the CPU sees it, null where it does not.
    pub ptr: *mut u8,
    /// Its bytes in [`live`]'s counts while it is held.
    live: live::Held,
}

impl Memory {
    /// The memory, counted as holding `what` ([`live`]).
    pub fn tagged(mut self, what: live::What) -> Self {
        self.live.retag(what);
        self
    }
}

/// The bytes of device memory held, by what holds them: what the
/// engine's periodic log line says ([`crate::pipeline::Engine::log_counts`]),
/// so a run can tell where its memory goes. Counted from allocation to
/// the moment the memory is given back (its free may wait for the GPU
/// after); for every device of the process. Swapchain images are the
/// driver's and not counted.
pub mod live {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// What a piece of memory is for.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum What {
        /// `ID3D12Heap`s: placed resources and reserved tiles lie there.
        Heaps,
        /// Committed buffers.
        Buffers,
        /// Committed textures (with the swap chain's own copies).
        Images,
        /// Shader-visible descriptor heaps' buffers.
        Descriptors,
        /// The lists' transient chunks (root argument blocks, uploads).
        Transient,
        /// Ray-tracing structures' filler and probes.
        Structures,
        /// The 24-bit depth conversion's scratch.
        Scratch,
        /// Anything else (breadcrumbs).
        Other,
    }

    const N: usize = 8;
    const NAMES: [&str; N] = [
        "heaps",
        "buffers",
        "images",
        "descriptors",
        "transient",
        "structures",
        "scratch",
        "other",
    ];

    static BYTES: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    /// Where the memory lies ([`super::Kind`]): the card's own memory
    /// counts against the card, the other three against the PC's memory
    /// (upload and readback) or its window into the card's.
    const PLACES: [(super::Kind, &str); 4] = [
        (super::Kind::Card, "card"),
        (super::Kind::CardMapped, "card mapped"),
        (super::Kind::Upload, "upload"),
        (super::Kind::Readback, "readback"),
    ];
    static PLACE_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static PLACE_COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn place(kind: super::Kind) -> usize {
        PLACES.iter().position(|&(k, _)| k == kind).unwrap_or(0)
    }

    /// One allocation's place in the counts; given back when dropped.
    pub(super) struct Held {
        what: What,
        place: usize,
        bytes: u64,
    }

    impl Held {
        pub(super) fn new(bytes: u64, kind: super::Kind) -> Self {
            add(What::Other, bytes);
            let place = place(kind);
            PLACE_BYTES[place].fetch_add(bytes, Relaxed);
            PLACE_COUNT[place].fetch_add(1, Relaxed);
            Self {
                what: What::Other,
                place,
                bytes,
            }
        }

        pub(super) fn retag(&mut self, what: What) {
            sub(self.what, self.bytes);
            add(what, self.bytes);
            self.what = what;
        }
    }

    impl Drop for Held {
        fn drop(&mut self) {
            sub(self.what, self.bytes);
            PLACE_BYTES[self.place].fetch_sub(self.bytes, Relaxed);
            PLACE_COUNT[self.place].fetch_sub(1, Relaxed);
        }
    }

    fn add(what: What, bytes: u64) {
        BYTES[what as usize].fetch_add(bytes, Relaxed);
        COUNT[what as usize].fetch_add(1, Relaxed);
    }

    fn sub(what: What, bytes: u64) {
        BYTES[what as usize].fetch_sub(bytes, Relaxed);
        COUNT[what as usize].fetch_sub(1, Relaxed);
    }

    /// The bytes and allocations held for `what`.
    pub fn of(what: What) -> (u64, u64) {
        (
            BYTES[what as usize].load(Relaxed),
            COUNT[what as usize].load(Relaxed),
        )
    }

    /// The bytes and allocations held in memory of `kind`.
    pub fn of_place(kind: super::Kind) -> (u64, u64) {
        let i = place(kind);
        (PLACE_BYTES[i].load(Relaxed), PLACE_COUNT[i].load(Relaxed))
    }

    /// Every kind's held bytes in MiB and allocations, then the same by
    /// where the memory lies, as a log field (`heaps 1234 MiB in 56,
    /// buffers ...; by place: card ..., upload ...`).
    pub fn summary() -> String {
        let line = |names: &[&str], bytes: &[AtomicU64], count: &[AtomicU64]| {
            names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let b = bytes[i].load(Relaxed);
                    let n = count[i].load(Relaxed);
                    format!("{name} {} MiB in {n}", b >> 20)
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let places = PLACES.map(|(_, name)| name);
        format!(
            "{}; by place: {}",
            line(&NAMES, &BYTES, &COUNT),
            line(&places, &PLACE_BYTES, &PLACE_COUNT)
        )
    }
}

// SAFETY: the pointer is into memory mapped for the allocation's life;
// what is written through it is the title's to order, as on D3D12.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

impl Core {
    /// `size` bytes of `kind` in a type of `bits`, usable by buffers by
    /// address, mapped where the kind is, zeroed unless `zeroed` is false.
    pub fn allocate(
        &self,
        size: u64,
        kind: Kind,
        bits: u32,
        zeroed: bool,
    ) -> Result<Memory, HRESULT> {
        let type_index = self.memory.choose(kind, bits).ok_or(E_INVALIDARG)?;
        let device = self.vk.raw();
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(type_index)
            .push_next(&mut flags);
        // SAFETY: a live device; the type exists.
        let raw = unsafe { device.allocate_memory(&info, None) }.map_err(|r| self.failed(r))?;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        if kind.mapped() {
            // SAFETY: memory of a host-visible type, mapped once, whole.
            match unsafe { device.map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            {
                Ok(p) => ptr = p.cast(),
                Err(r) => {
                    // SAFETY: just made, not in use.
                    unsafe { device.free_memory(raw, None) };
                    return Err(self.failed(r));
                }
            }
        }
        if zeroed {
            if ptr.is_null() {
                self.zero(raw, size, type_index);
            } else {
                // SAFETY: `size` bytes mapped just now.
                unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
            }
        }
        Ok(Memory {
            raw,
            size,
            type_index,
            ptr,
            live: live::Held::new(size, kind),
        })
    }

    /// Destroys `buffer` and frees `memory`, the buffer's, in that order,
    /// once nothing submitted may use either: one retire, so the memory is
    /// never freed under a buffer still to be destroyed.
    pub fn free_buffer(&self, buffer: vk::Buffer, memory: Memory) {
        self.forget_zero(memory.raw);
        let raw = memory.raw;
        self.retire(move |device| {
            // SAFETY: nothing submitted uses either any more; the buffer
            // goes before the memory it is bound to; freeing unmaps.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(raw, None);
            }
        });
    }

    /// Frees `memory` once nothing submitted may use it, then lets `after`
    /// go (the private data of the object it was).
    pub fn free(&self, memory: Memory, after: impl Send + 'static) {
        self.forget_zero(memory.raw);
        let raw = memory.raw;
        self.retire(move |device| {
            // SAFETY: nothing submitted uses it any more; freeing unmaps.
            unsafe { device.free_memory(raw, None) };
            drop(after);
        });
    }
}

/// `ID3D12Heap`: one allocation, in which placed resources lie.
#[implement(ID3D12Heap1, Agile = false)]
pub struct Heap {
    pub base: Base,
    pub device: ComObject<Device>,
    /// As made, with what D3D12 fills in (an alignment, node masks).
    pub desc: D3D12_HEAP_DESC,
    pub kind: Kind,
    /// Taken by `Drop`.
    pub memory: std::sync::Mutex<Option<Memory>>,
    /// The allocation's handle and pointer, as `memory` has them.
    pub raw: vk::DeviceMemory,
    pub ptr: *mut u8,
    /// The ranges resources were ever placed at (start, end), joined
    /// where they touch: a texture placed where no resource was is on
    /// memory nothing else uses ([`Heap::first_use`]).
    used: std::sync::Mutex<Vec<(u64, u64)>>,
}

crate::d3d12::abi::object!(Heap, Heap_Impl, interface1_id3d12heap1: ID3D12Heap1_Vtbl {
    heap.base__,
});

// SAFETY: see `Memory`.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

impl Heap {
    /// A heap of `desc` on `device`. `E_INVALIDARG` as D3D12 refuses the
    /// description: no size, an alignment other than 64 KiB or 4 MiB, a
    /// kind [`kind`] refuses or the device has no memory for.
    pub fn new(device: &ComObject<Device>, desc: &D3D12_HEAP_DESC) -> Result<Self, HRESULT> {
        let core = &device.core;
        let alignment = match desc.Alignment {
            0 => D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            a if a == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64
                || a == D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT as u64 =>
            {
                a
            }
            _ => return Err(E_INVALIDARG),
        };
        if desc.SizeInBytes == 0 {
            return Err(E_INVALIDARG);
        }
        let kind = kind(&desc.Properties, core.memory.uma)?;
        // A heap takes the memory types every resource it may hold is
        // bound to: buffers' where it takes buffers, and textures' of the
        // kinds it takes ([`crate::d3d12::texture::heap_bits`]); where no
        // type serves both, buffers'.
        let textures = crate::d3d12::texture::heap_bits(&device.textures, desc.Flags);
        let bits = if (desc.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS).0 == 0 {
            match core.buffer_bits & textures {
                0 => core.buffer_bits,
                both => both,
            }
        } else {
            textures
        };
        let zeroed = (desc.Flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).0 == 0;
        let memory = core
            .allocate(desc.SizeInBytes, kind, bits, zeroed)?
            .tagged(live::What::Heaps);
        Ok(Self {
            base: Base::default(),
            device: device.clone(),
            desc: D3D12_HEAP_DESC {
                Alignment: alignment,
                Properties: normal_properties(&desc.Properties),
                ..*desc
            },
            kind,
            raw: memory.raw,
            ptr: memory.ptr,
            memory: std::sync::Mutex::new(Some(memory)),
            used: std::sync::Mutex::default(),
        })
    }

    fn get_desc(&self) -> D3D12_HEAP_DESC {
        self.desc
    }

    /// Notes a resource placed at `offset`, `size` bytes; whether no
    /// resource was placed on any of those bytes before.
    pub fn first_use(&self, offset: u64, size: u64) -> bool {
        note_range(
            &mut self.used.lock().unwrap_or_else(|e| e.into_inner()),
            offset,
            size,
        )
    }
}

/// Adds `size` bytes at `offset` to `used` (ranges in order, joined
/// where they overlap or touch); whether none of those bytes was in it.
fn note_range(used: &mut Vec<(u64, u64)>, offset: u64, size: u64) -> bool {
    let end = offset.saturating_add(size);
    let fresh = !used.iter().any(|&(a, b)| a < end && offset < b);
    let (mut a, mut b) = (offset, end);
    used.retain(|&(x, y)| {
        let joins = x <= b && a <= y;
        if joins {
            a = a.min(x);
            b = b.max(y);
        }
        !joins
    });
    let at = used.partition_point(|&(x, _)| x < a);
    used.insert(at, (a, b));
    fresh
}

impl Drop for Heap {
    fn drop(&mut self) {
        let private = self.base.take();
        if let Some(memory) = self
            .memory
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            self.device.core.free(memory, private);
        }
    }
}

device_child!(Heap_Impl);

impl ID3D12Pageable_Impl for Heap_Impl {}

impl ID3D12Heap_Impl for Heap_Impl {
    fn GetDesc(&self) -> D3D12_HEAP_DESC {
        self.get_desc()
    }
}

impl ID3D12Heap1_Impl for Heap_Impl {
    fn GetProtectedResourceSession(
        &self,
        _riid: *const windows_core::GUID,
        ppprotectedsession: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        crate::d3d12::object::clear(ppprotectedsession);
        stub!("ID3D12Heap1::GetProtectedResourceSession")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    /// The memory of a discrete card with a large BAR, as an RDNA card's
    /// driver lists it: device memory, host memory, device memory mapped,
    /// cached host memory, and a device-coherent type that is never used.
    fn discrete() -> Types {
        Types {
            types: vec![
                (F::DEVICE_LOCAL, 1),
                (F::HOST_VISIBLE | F::HOST_COHERENT, 0),
                (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 1),
                (F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, 0),
                (
                    F::DEVICE_LOCAL | F::DEVICE_COHERENT_AMD | F::DEVICE_UNCACHED_AMD,
                    1,
                ),
            ],
            heaps: vec![
                (16 << 30, vk::MemoryHeapFlags::empty()),
                (16 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
            ],
            uma: false,
        }
    }

    fn props(
        kind: D3D12_HEAP_TYPE,
        page: D3D12_CPU_PAGE_PROPERTY,
        pool: D3D12_MEMORY_POOL,
    ) -> D3D12_HEAP_PROPERTIES {
        D3D12_HEAP_PROPERTIES {
            Type: kind,
            CPUPageProperty: page,
            MemoryPoolPreference: pool,
            ..Default::default()
        }
    }

    #[test]
    fn each_heap_kind_gets_the_memory_type_whose_flags_say_the_same() {
        let t = discrete();
        assert_eq!(t.choose(Kind::Card, !0), Some(0));
        assert_eq!(t.choose(Kind::Upload, !0), Some(1));
        assert_eq!(t.choose(Kind::CardMapped, !0), Some(2));
        assert_eq!(t.choose(Kind::Readback, !0), Some(3));
        // Only the types a buffer takes are looked at.
        assert_eq!(t.choose(Kind::Readback, 0b0010), Some(1));
        assert_eq!(t.choose(Kind::Card, 0b10000), None);
    }

    #[test]
    fn card_memory_the_cpu_maps_is_offered_only_with_a_large_bar() {
        let mut t = discrete();
        assert!(t.gpu_upload(!0));
        t.types[2].1 = 2;
        t.heaps.push((256 << 20, vk::MemoryHeapFlags::DEVICE_LOCAL));
        assert!(!t.gpu_upload(!0));
    }

    #[test]
    fn custom_heaps_are_read_as_the_kind_they_name() {
        use D3D12_CPU_PAGE_PROPERTY_UNKNOWN as UNKNOWN;
        let c = D3D12_HEAP_TYPE_CUSTOM;
        assert_eq!(
            kind(
                &props(c, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0),
                false
            ),
            Ok(Kind::Readback)
        );
        assert_eq!(
            kind(
                &props(
                    c,
                    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
                    D3D12_MEMORY_POOL_L0
                ),
                false
            ),
            Ok(Kind::Upload)
        );
        assert_eq!(
            kind(
                &props(
                    c,
                    D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
                    D3D12_MEMORY_POOL_L1
                ),
                false
            ),
            Ok(Kind::Card)
        );
        assert_eq!(
            kind(
                &props(c, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L1),
                false
            ),
            Err(E_INVALIDARG)
        );
        assert_eq!(
            kind(&props(c, UNKNOWN, D3D12_MEMORY_POOL_L0), false),
            Err(E_INVALIDARG)
        );
        assert_eq!(
            kind(
                &props(
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    D3D12_MEMORY_POOL_UNKNOWN
                ),
                false
            ),
            Err(E_INVALIDARG)
        );
        assert_eq!(
            kind(
                &props(
                    D3D12_HEAP_TYPE_GPU_UPLOAD,
                    UNKNOWN,
                    D3D12_MEMORY_POOL_UNKNOWN
                ),
                false
            ),
            Ok(Kind::CardMapped)
        );
    }

    #[test]
    fn a_heap_type_round_trips_through_its_custom_properties() {
        for uma in [false, true] {
            for t in [
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_HEAP_TYPE_READBACK,
            ] {
                let plain = kind(
                    &props(
                        t,
                        D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                        D3D12_MEMORY_POOL_UNKNOWN,
                    ),
                    uma,
                );
                assert_eq!(
                    kind(&custom_properties(t, uma), uma),
                    plain,
                    "{t:?} uma {uma}"
                );
            }
        }
    }
}

#[cfg(test)]
mod range_tests {
    use super::note_range;

    #[test]
    fn a_range_is_fresh_until_a_resource_was_placed_on_any_of_its_bytes() {
        let mut used = Vec::new();
        assert!(note_range(&mut used, 0, 64));
        assert!(note_range(&mut used, 128, 64));
        // Touching is not overlapping.
        assert!(note_range(&mut used, 64, 64));
        assert_eq!(used, [(0, 192)]);
        assert!(!note_range(&mut used, 100, 8));
        assert!(!note_range(&mut used, 150, 100));
        assert_eq!(used, [(0, 250)]);
        assert!(note_range(&mut used, 1000, 10));
        assert!(note_range(&mut used, 500, 10));
        assert_eq!(used, [(0, 250), (500, 510), (1000, 1010)]);
        assert!(!note_range(&mut used, 0, 2000));
        assert_eq!(used, [(0, 2000)]);
    }
}
