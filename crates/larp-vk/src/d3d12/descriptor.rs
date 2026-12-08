//! `ID3D12DescriptorHeap`: views, samplers, render target and
//! depth-stencil views in slots, and the handles that name them.
//!
//! **Handles.** A heap has a number of its own (1 and up, given back when
//! it goes); its first handle, CPU or GPU, is that number shifted 32 bits
//! up, and slot `i` is `i` times the type's increment above it
//! ([`Shared::increment`]), as D3D12 counts them. A handle is found again
//! by its upper half ([`Registry`]); nothing reads through it as a
//! pointer.
//!
//! **Shader-visible heaps** are what shaders read, laid out as the
//! pipeline engine's heap sets say ([`crate::pipeline::Heaps`]). With
//! descriptor buffers: one buffer of the heap set's size, in memory the
//! CPU writes (the card's where it maps it), slot `i` at the binding's
//! offset plus `i` times the stride; a slot holds the descriptor
//! `vkGetDescriptorEXT` writes for the kind its view is ([`Desc::kind`]),
//! read through that kind's set. Acceleration structures in a set of
//! their own (`AccelerationHeap::Own`) lie in a second buffer, slot for
//! slot. The pipeline part binds them with [`DescriptorHeap::binding`].
//! A shader-visible view heap holds at most the engine's capacity
//! (shaders index no further); a larger one is refused, as a host that
//! cannot make one refuses it, and `larp-gpu` then asks for less.
//! Without descriptor buffers (classic mode): a descriptor set per heap
//! set from a pool of the heap's own, each slot written in the set of its
//! view's kind; a constant buffer view finds its buffer by address
//! (`query::addresses`). What classic mode does not do: views of
//! acceleration structures (they need a structure object: not written,
//! said once), and texel buffers and structures are updated after bind
//! only where the device allows it, so writing one of those slots while a
//! list that bound the heap is pending may be invalid there. Classic mode
//! is not exercised by the tests (the device here has descriptor buffers).
//!
//! **CPU-only heaps** (and every render target and depth-stencil heap)
//! keep what each slot holds ([`Desc`]), and in buffer mode the descriptor
//! bytes too, so a copy into a shader-visible heap is a copy of bytes.

use std::sync::{Arc, Mutex, RwLock, Weak};

use ash::vk;
use larp_bind::HeapKind;
use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{ComObject, HRESULT, implement};

use crate::d3d12::core::Core;
use crate::d3d12::device::Device;
use crate::d3d12::memory::{Kind, Memory};
use crate::d3d12::object::{Base, device_child};
use crate::d3d12::texture::Shared;
use crate::d3d12::view::Desc;
use crate::pipeline::{AccelerationHeap, DescriptorMode};

/// The heaps alive, by number (slot 0 unused: no handle is 0).
#[derive(Default)]
pub struct Registry {
    heaps: RwLock<Vec<Weak<Slots>>>,
    free: Mutex<Vec<u32>>,
}

impl Registry {
    fn add(&self, make: impl FnOnce(u32) -> Arc<Slots>) -> Arc<Slots> {
        let mut heaps = self.heaps.write().unwrap_or_else(|e| e.into_inner());
        if heaps.is_empty() {
            heaps.push(Weak::new());
        }
        let id = match self.free.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            Some(id) => id,
            None => {
                heaps.push(Weak::new());
                (heaps.len() - 1) as u32
            }
        };
        let slots = make(id);
        heaps[id as usize] = Arc::downgrade(&slots);
        slots
    }

    fn remove(&self, id: u32) {
        let mut heaps = self.heaps.write().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = heaps.get_mut(id as usize) {
            *w = Weak::new();
            self.free.lock().unwrap_or_else(|e| e.into_inner()).push(id);
        }
    }

    /// The heap and slot a handle names, `None` for one of no heap alive
    /// or past its slots.
    pub fn find(&self, handle: u64) -> Option<(Arc<Slots>, u32)> {
        let id = (handle >> 32) as usize;
        let slots = self
            .heaps
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)?
            .upgrade()?;
        let offset = handle & 0xffff_ffff;
        if !offset.is_multiple_of(u64::from(slots.increment)) {
            return None;
        }
        let slot = (offset / u64::from(slots.increment)) as u32;
        (slot < slots.count).then_some((slots, slot))
    }
}

/// Bytes of the CPU's own, written slot by slot from any thread (each
/// slot by one at a time, as D3D12 asks of a slot).
struct Bytes {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain memory; writes to one slot are the caller's to order, as
// D3D12 makes them the title's.
unsafe impl Send for Bytes {}
// SAFETY: as above.
unsafe impl Sync for Bytes {}

impl Bytes {
    fn new(len: usize) -> Self {
        let mut v = vec![0u8; len.max(1)].into_boxed_slice();
        let ptr = v.as_mut_ptr();
        std::mem::forget(v);
        Self {
            ptr,
            len: len.max(1),
        }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        // SAFETY: made by `new` from a boxed slice of `len` bytes.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len)) });
    }
}

/// A shader-visible heap's buffer (buffer mode).
pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    memory: Option<Memory>,
    ptr: *mut u8,
    pub address: u64,
    pub usage: vk::BufferUsageFlags,
    /// Where slot 0 lies in the buffer (the heap binding's offset).
    pub base: u64,
    /// The bytes between slots.
    pub stride: u64,
}

/// A shader-visible heap's descriptor sets (classic mode), by set.
pub struct Classic {
    pool: vk::DescriptorPool,
    pub sets: [vk::DescriptorSet; 8],
}

/// A heap's slots: what [`DescriptorHeap`] holds and the registry finds.
pub struct Slots {
    pub id: u32,
    pub ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    pub count: u32,
    pub increment: u32,
    pub visible: bool,
    /// What each slot holds (CPU-only heaps).
    meta: Vec<Mutex<Option<Desc>>>,
    /// The descriptor bytes of each slot (CPU-only heaps in buffer mode),
    /// and of each slot's acceleration structure where those lie apart.
    bytes: Option<Bytes>,
    accel: Option<Bytes>,
    stride: u64,
    accel_size: u64,
    /// Shader-visible heaps: the buffer, the acceleration structures'
    /// buffer, or the sets.
    pub gpu: Option<GpuBuffer>,
    pub gpu_accel: Option<GpuBuffer>,
    pub classic: Option<Classic>,
    core: Arc<Core>,
}

// SAFETY: the pointers are into memory mapped for the heap's life; slots
// are written as D3D12 has the title write them.
unsafe impl Send for Slots {}
// SAFETY: as above.
unsafe impl Sync for Slots {}

impl Shared {
    /// `GetDescriptorHandleIncrementSize`: the stride of the heap sets in
    /// buffer mode for views and samplers, 32 otherwise.
    pub fn increment(&self, ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        let heaps = self.core.engine.heaps();
        let stride = match ty {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => heaps.view_stride,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => heaps.sampler_stride,
            _ => 0,
        };
        if stride == 0 { 32 } else { stride as u32 }
    }

    /// The descriptor bytes of `desc` (buffer mode) into `out` (a slot's
    /// stride) and, where structures lie in a set of their own, `accel`
    /// (the slot's place there).
    ///
    /// **Every byte of both is written, once.** The heap is one array of
    /// mutable descriptors read through every kind's set; a descriptor
    /// smaller than the stride (a buffer's 16 bytes in a slot of 32), or
    /// one in the other array, would leave what the slot held before for
    /// a read through another kind to find: a texture's descriptor read
    /// as a buffer reads the texture's memory as one, and one of a
    /// texture since freed faults. So the descriptor is made in zeroed
    /// bytes of the slot's size, the place it does not go to is zeros,
    /// and each is stored whole ([`store`]), never through the live
    /// (write-combined, card-mapped) memory bit by bit as the driver
    /// writes it.
    ///
    /// A null of a kind is what `vkGetDescriptorEXT` gives for it,
    /// zeros past it. Where every kind's null is all zeros (said once
    /// otherwise), a null slot is a null of every kind, whatever kind it
    /// was written as and is read as.
    fn descriptor(&self, desc: &Desc, out: &mut [u8], accel: Option<&mut [u8]>) {
        let Some(dbuf) = self.core.engine.descriptor_buffer() else {
            return;
        };
        let mut main = [0u8; MAX_DESCRIPTOR];
        let mut structure = [0u8; MAX_DESCRIPTOR];
        let (main_len, structure_len) = (
            out.len().min(MAX_DESCRIPTOR),
            accel.as_ref().map_or(0, |a| a.len().min(MAX_DESCRIPTOR)),
        );
        self.descriptor_into(
            dbuf,
            desc,
            &mut main[..main_len],
            accel.is_some().then_some(&mut structure[..structure_len]),
        );
        if matches!(desc, Desc::Target(_)) {
            return;
        }
        store(out, &main[..main_len]);
        if let Some(a) = accel {
            store(a, &structure[..structure_len]);
        }
    }

    /// [`Shared::descriptor`]'s bytes, made in zeroed scratch.
    fn descriptor_into(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        desc: &Desc,
        out: &mut [u8],
        accel: Option<&mut [u8]>,
    ) {
        let heaps = self.core.engine.heaps();
        let size_of = |kind: HeapKind| heaps.kind_sizes[kind as usize] as usize;
        let mut image = vk::DescriptorImageInfo::default();
        let mut address = vk::DescriptorAddressInfoEXT::default();
        let mut sampler = vk::Sampler::null();
        let (ty, data, size, to_accel) = match desc {
            Desc::Null(kind) => {
                if !self.null_descriptor {
                    // Zeros, as made.
                    return;
                }
                let data = match kind {
                    HeapKind::AccelerationStructure => vk::DescriptorDataEXT {
                        acceleration_structure: 0,
                    },
                    // A null pointer of any member: the union is one
                    // pointer wide.
                    _ => vk::DescriptorDataEXT {
                        p_sampled_image: std::ptr::null(),
                    },
                };
                (
                    crate::pipeline::layout::descriptor_type(*kind),
                    data,
                    size_of(*kind),
                    *kind == HeapKind::AccelerationStructure,
                )
            }
            Desc::Image {
                kind, view, layout, ..
            } => {
                image = image.image_view(*view).image_layout(*layout);
                (
                    crate::pipeline::layout::descriptor_type(*kind),
                    vk::DescriptorDataEXT {
                        p_sampled_image: &image,
                    },
                    size_of(*kind),
                    false,
                )
            }
            Desc::Buffer {
                kind,
                address: a,
                range,
                format,
                ..
            } => {
                address = address.address(*a).range(*range).format(*format);
                (
                    crate::pipeline::layout::descriptor_type(*kind),
                    vk::DescriptorDataEXT {
                        p_uniform_buffer: &address,
                    },
                    size_of(*kind),
                    false,
                )
            }
            Desc::Acceleration { address: a } => (
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                vk::DescriptorDataEXT {
                    acceleration_structure: *a,
                },
                size_of(HeapKind::AccelerationStructure),
                true,
            ),
            Desc::Sampler(s) => {
                sampler = *s;
                (
                    vk::DescriptorType::SAMPLER,
                    vk::DescriptorDataEXT {
                        p_sampler: &sampler,
                    },
                    self.limits.sampler_descriptor_size,
                    false,
                )
            }
            Desc::Target(_) => return,
        };
        let info = vk::DescriptorGetInfoEXT {
            ty,
            data,
            ..Default::default()
        };
        let own = matches!(heaps.acceleration, AccelerationHeap::Own { .. });
        let dest: &mut [u8] = match (to_accel && own, accel) {
            (true, Some(a)) => a,
            (true, None) => return,
            (false, _) => out,
        };
        let size = size.min(dest.len());
        // SAFETY: a live device; `data` points at live values of the
        // member `ty` names; `dest` holds the descriptor's size.
        unsafe { dbuf.get_descriptor(&info, &mut dest[..size]) };
        let _ = (&image, &address, &sampler);
        if let Desc::Null(kind) = desc
            && dest.iter().any(|&b| b != 0)
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?kind,
                    "d3d12 on vulkan: a null descriptor that is not all zeros on this device: a                      null slot read as another kind than it was written as is not a null there                      (said once)"
                )
            });
        }
    }
}

/// The most bytes of a descriptor slot (`Heaps::view_stride`,
/// `Heaps::sampler_stride`, a structure's descriptor): larger than any
/// driver's.
const MAX_DESCRIPTOR: usize = 256;

/// Stores `src` over `dest`, which a shader may be reading (a slot of a
/// shader-visible heap, in write-combined memory): in aligned 16-byte
/// stores where both allow, in order, each written once; never a byte at
/// a time, never zeros first and the descriptor after. Vulkan promises
/// nothing of a descriptor read while it is written (D3D12 asks the title
/// not to); this keeps the window to the one line the stores fill.
fn store(dest: &mut [u8], src: &[u8]) {
    let n = dest.len().min(src.len());
    let (dest, src) = (&mut dest[..n], &src[..n]);
    if n.is_multiple_of(16) && (dest.as_ptr() as usize).is_multiple_of(16) {
        for (d, s) in dest.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
            let v = u128::from_ne_bytes(s.try_into().expect("16 bytes"));
            // SAFETY: 16 bytes of `dest`, aligned to 16 (checked above).
            unsafe { std::ptr::write_volatile(d.as_mut_ptr().cast::<u128>(), v) };
        }
    } else {
        dest.copy_from_slice(src);
    }
}

impl Slots {
    fn new(shared: &Shared, id: u32, desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Result<Self, HRESULT> {
        let core = &shared.core;
        let heaps = core.engine.heaps();
        let visible = desc.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
        let buffer_mode = heaps.mode == DescriptorMode::Buffer;
        let count = desc.NumDescriptors;
        let (stride, accel_size) = match desc.Type {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV if buffer_mode => (
                heaps.view_stride,
                match heaps.acceleration {
                    AccelerationHeap::Own { descriptor_size } => descriptor_size,
                    _ => 0,
                },
            ),
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER if buffer_mode => (heaps.sampler_stride, 0),
            _ => (0, 0),
        };
        let mut slots = Slots {
            id,
            ty: desc.Type,
            count,
            increment: shared.increment(desc.Type),
            visible,
            meta: Vec::new(),
            bytes: None,
            accel: None,
            stride,
            accel_size,
            gpu: None,
            gpu_accel: None,
            classic: None,
            core: core.clone(),
        };
        if !visible {
            slots.meta = (0..count).map(|_| Mutex::new(None)).collect();
            if stride > 0 {
                slots.bytes = Some(Bytes::new(stride as usize * count as usize));
            }
            if accel_size > 0 {
                slots.accel = Some(Bytes::new(accel_size as usize * count as usize));
            }
            return Ok(slots);
        }
        let sampler = desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        let capacity = if sampler {
            heaps.capacity.samplers
        } else {
            heaps.capacity.views
        };
        if count > capacity {
            tracing::debug!(
                count,
                capacity,
                "d3d12 on vulkan: a shader-visible heap larger than the heap sets hold"
            );
            return Err(E_OUTOFMEMORY);
        }
        match heaps.mode {
            DescriptorMode::Buffer => {
                let set = if sampler {
                    larp_bind::SAMPLER_SET
                } else {
                    HeapKind::SampledImage.set()
                } as usize;
                let (set_size, usage) = if sampler {
                    (
                        heaps.sampler_set_size,
                        vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                    )
                } else {
                    (
                        heaps.view_set_size,
                        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                    )
                };
                let dbuf = core.engine.descriptor_buffer().ok_or(E_INVALIDARG)?;
                // SAFETY: a layout of descriptor buffers of this device.
                let base = unsafe {
                    dbuf.get_descriptor_set_layout_binding_offset(
                        heaps.set_layouts[set],
                        larp_bind::HEAP_BINDING,
                    )
                };
                // Acceleration structures in a set of their own lie in
                // the same buffer after the views' set, at an offset the
                // binding allows ([`crate::d3d12::bind::HeapPlace`]).
                let accel = if !sampler && accel_size > 0 {
                    let layout = heaps.set_layouts[HeapKind::AccelerationStructure.set() as usize];
                    // SAFETY: as above.
                    let (size, base) = unsafe {
                        (
                            dbuf.get_descriptor_set_layout_size(layout),
                            dbuf.get_descriptor_set_layout_binding_offset(
                                layout,
                                larp_bind::HEAP_BINDING,
                            ),
                        )
                    };
                    Some((
                        set_size.next_multiple_of(heaps.offset_alignment.max(1)),
                        size,
                        base,
                    ))
                } else {
                    None
                };
                let total = accel.map_or(set_size, |(at, size, _)| at + size);
                let g = gpu_buffer(core, total, usage, base, stride)?;
                if let Some((at, _, base)) = accel {
                    slots.gpu_accel = Some(GpuBuffer {
                        buffer: vk::Buffer::null(),
                        memory: None,
                        // SAFETY: inside the mapped buffer (`total` bytes).
                        ptr: unsafe { g.ptr.add(at as usize) },
                        address: g.address + at,
                        usage: g.usage,
                        base,
                        stride: accel_size,
                    });
                }
                slots.gpu = Some(g);
            }
            DescriptorMode::Classic => {
                slots.classic = Some(classic_sets(core, sampler, capacity)?);
            }
        }
        Ok(slots)
    }

    /// The slot's descriptor bytes in a CPU heap (buffer mode).
    // A slot's bytes are written through a shared heap, one writer a
    // slot at a time, as D3D12 has the title write them.
    #[allow(clippy::mut_from_ref)]
    fn bytes_at(&self, slot: u32) -> Option<&mut [u8]> {
        let b = self.bytes.as_ref()?;
        let at = slot as usize * self.stride as usize;
        // SAFETY: inside the allocation (`slot < count`); one slot is
        // written by one thread at a time (D3D12's rule for the title).
        Some(unsafe { std::slice::from_raw_parts_mut(b.ptr.add(at), self.stride as usize) })
    }

    // A slot's bytes are written through a shared heap, one writer a
    // slot at a time, as D3D12 has the title write them.
    #[allow(clippy::mut_from_ref)]
    fn accel_at(&self, slot: u32) -> Option<&mut [u8]> {
        let b = self.accel.as_ref()?;
        let at = slot as usize * self.accel_size as usize;
        // SAFETY: as above.
        Some(unsafe { std::slice::from_raw_parts_mut(b.ptr.add(at), self.accel_size as usize) })
    }

    /// The slot's descriptor bytes in a shader-visible heap (buffer mode).
    // A slot's bytes are written through a shared heap, one writer a
    // slot at a time, as D3D12 has the title write them.
    #[allow(clippy::mut_from_ref)]
    fn gpu_at(g: &GpuBuffer, slot: u32) -> &mut [u8] {
        let at = g.base + u64::from(slot) * g.stride;
        // SAFETY: inside the mapped buffer (a heap set's size holds every
        // slot up to the capacity, `count` at most).
        unsafe { std::slice::from_raw_parts_mut(g.ptr.add(at as usize), g.stride as usize) }
    }

    /// What slot `slot` of a CPU-only heap holds.
    pub fn get(&self, slot: u32) -> Option<Desc> {
        self.meta
            .get(slot as usize)?
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Writes `desc` into slot `slot`.
    pub fn write(&self, shared: &Shared, slot: u32, desc: Desc) {
        if slot >= self.count {
            return;
        }
        if let Some(g) = &self.gpu {
            let accel = self.gpu_accel.as_ref().map(|a| Self::gpu_at(a, slot));
            shared.descriptor(&desc, Self::gpu_at(g, slot), accel);
            return;
        }
        if let Some(c) = &self.classic {
            self.write_classic(shared, c, slot, &desc);
            return;
        }
        let Some(m) = self.meta.get(slot as usize) else {
            return;
        };
        let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(out) = self.bytes_at(slot) {
            shared.descriptor(&desc, out, self.accel_at(slot));
        }
        *m = Some(desc);
    }

    fn write_classic(&self, shared: &Shared, c: &Classic, slot: u32, desc: &Desc) {
        let mut image = [vk::DescriptorImageInfo::default()];
        let mut buffer = [vk::DescriptorBufferInfo::default()];
        let mut texel = [vk::BufferView::null()];
        let (set, ty) = match desc {
            Desc::Sampler(s) => {
                image[0] = image[0].sampler(*s);
                (larp_bind::SAMPLER_SET, vk::DescriptorType::SAMPLER)
            }
            Desc::Image {
                kind, view, layout, ..
            } => {
                image[0] = image[0].image_view(*view).image_layout(*layout);
                (kind.set(), crate::pipeline::layout::descriptor_type(*kind))
            }
            Desc::Buffer {
                kind,
                range,
                buffer: b,
                offset,
                texel_view,
                ..
            } => {
                if matches!(
                    kind,
                    HeapKind::UniformTexelBuffer | HeapKind::StorageTexelBuffer
                ) {
                    texel[0] = *texel_view;
                } else if *b == vk::Buffer::null() {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            "d3d12 on vulkan: a constant buffer view of no buffer of this device in classic                              descriptor mode: written null (said once)"
                        )
                    });
                    buffer[0] = buffer[0].range(vk::WHOLE_SIZE);
                } else {
                    buffer[0] = buffer[0].buffer(*b).offset(*offset).range(*range);
                }
                (kind.set(), crate::pipeline::layout::descriptor_type(*kind))
            }
            Desc::Null(kind) => {
                if *kind == HeapKind::AccelerationStructure {
                    return;
                }
                buffer[0] = buffer[0].range(vk::WHOLE_SIZE);
                (kind.set(), crate::pipeline::layout::descriptor_type(*kind))
            }
            Desc::Acceleration { .. } => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        "d3d12 on vulkan: an acceleration structure view in classic descriptor mode: not written (said once)"
                    )
                });
                return;
            }
            Desc::Target(_) => return,
        };
        if matches!(desc, Desc::Null(_)) && !shared.null_descriptor {
            return;
        }
        let mut write = vk::WriteDescriptorSet::default()
            .dst_set(c.sets[set as usize])
            .dst_binding(larp_bind::HEAP_BINDING)
            .dst_array_element(slot)
            .descriptor_type(ty);
        write = match ty {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                write.texel_buffer_view(&texel)
            }
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => {
                write.buffer_info(&buffer)
            }
            _ => write.image_info(&image),
        };
        // SAFETY: a live set of this heap's pool, written at a slot inside
        // its binding.
        unsafe { self.core.vk.raw().update_descriptor_sets(&[write], &[]) };
    }

    /// Copies `n` slots from `src`'s slot `s` to this heap's slot `d`.
    pub fn copy_from(&self, shared: &Shared, d: u32, src: &Slots, s: u32, n: u32) {
        if n == 0 {
            return;
        }
        if d.checked_add(n).is_none_or(|e| e > self.count)
            || s.checked_add(n).is_none_or(|e| e > src.count)
            || self.ty != src.ty
        {
            tracing::error!(
                d,
                s,
                n,
                "d3d12 on vulkan: a descriptor copy past a heap's slots or between heap types: dropped"
            );
            return;
        }
        // Buffer mode, into a shader-visible heap: the bytes, a slot at a
        // time, each read under its slot's lock (a write to the source
        // slot from another thread is whole before or after it, never
        // half) and stored whole ([`store`]).
        if self.gpu.is_some() && src.bytes.is_some() {
            let g = self.gpu.as_ref().expect("checked");
            let mut main = [0u8; MAX_DESCRIPTOR];
            let mut structure = [0u8; MAX_DESCRIPTOR];
            for i in 0..n {
                let (from, to) = (s + i, d + i);
                {
                    let _slot = src.meta[from as usize]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(b) = src.bytes_at(from) {
                        main[..b.len()].copy_from_slice(b);
                    }
                    if let Some(a) = src.accel_at(from) {
                        structure[..a.len()].copy_from_slice(a);
                    }
                }
                let dest = Self::gpu_at(g, to);
                let len = dest.len();
                store(dest, &main[..len]);
                if let (Some(ga), true) = (&self.gpu_accel, src.accel.is_some()) {
                    let dest = Self::gpu_at(ga, to);
                    let len = dest.len();
                    store(dest, &structure[..len]);
                }
            }
            return;
        }
        // Otherwise slot by slot, from what the source holds.
        let forward = !(std::ptr::eq(self, src) && d > s);
        for i in 0..n {
            let i = if forward { i } else { n - 1 - i };
            match src.get(s + i) {
                Some(desc) => {
                    if self.gpu.is_none() && self.classic.is_none() {
                        // CPU to CPU: the bytes and what they are.
                        if let (Some(to), Some(from)) = (self.bytes_at(d + i), src.bytes_at(s + i))
                        {
                            to.copy_from_slice(from);
                        }
                        if let (Some(to), Some(from)) = (self.accel_at(d + i), src.accel_at(s + i))
                        {
                            to.copy_from_slice(from);
                        }
                        if let Some(m) = self.meta.get((d + i) as usize) {
                            *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(desc);
                        }
                    } else {
                        self.write(shared, d + i, desc);
                    }
                }
                None => {
                    if let Some(m) = self.meta.get((d + i) as usize) {
                        *m.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    }
                }
            }
        }
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        let gpu: Vec<(vk::Buffer, Option<Memory>)> = [self.gpu.take(), self.gpu_accel.take()]
            .into_iter()
            .flatten()
            .filter(|g| g.buffer != vk::Buffer::null())
            .map(|mut g| (g.buffer, g.memory.take()))
            .collect();
        let pool = self.classic.take().map(|c| c.pool);
        let meta = std::mem::take(&mut self.meta);
        self.core.retire(move |device| {
            for (buffer, memory) in gpu {
                // SAFETY: nothing submitted uses them any more.
                unsafe { device.destroy_buffer(buffer, None) };
                if let Some(m) = memory {
                    // SAFETY: as above; freeing unmaps.
                    unsafe { device.free_memory(m.raw, None) };
                }
            }
            if let Some(pool) = pool {
                // SAFETY: as above.
                unsafe { device.destroy_descriptor_pool(pool, None) };
            }
            drop(meta);
        });
    }
}

/// A buffer of `size` bytes for descriptors, in memory the CPU writes.
fn gpu_buffer(
    core: &Core,
    size: u64,
    usage: vk::BufferUsageFlags,
    base: u64,
    stride: u64,
) -> Result<GpuBuffer, HRESULT> {
    let device = core.vk.raw();
    let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let info = vk::BufferCreateInfo::default()
        .size(size.max(1))
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a live device and a plain description.
    let buffer = unsafe { device.create_buffer(&info, None) }.map_err(|r| core.failed(r))?;
    // SAFETY: the buffer was just made.
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let kind = if core
        .memory
        .choose(Kind::CardMapped, needs.memory_type_bits)
        .is_some()
    {
        Kind::CardMapped
    } else {
        Kind::Upload
    };
    let made = core
        .allocate(needs.size, kind, needs.memory_type_bits, true)
        .map(|m| m.tagged(crate::d3d12::memory::live::What::Descriptors))
        .and_then(|m| {
            // SAFETY: memory of a type the buffer takes, at 0.
            unsafe { device.bind_buffer_memory(buffer, m.raw, 0) }
                .map(|()| m)
                .map_err(|r| core.failed(r))
        });
    let memory = match made {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: just made, never used.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(e);
        }
    };
    // SAFETY: a buffer made for device addresses, bound to memory.
    let address = unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    Ok(GpuBuffer {
        buffer,
        ptr: memory.ptr,
        memory: Some(memory),
        address,
        usage,
        base,
        stride,
    })
}

/// Classic mode: a pool and a set of each heap set's layout.
fn classic_sets(core: &Core, sampler: bool, capacity: u32) -> Result<Classic, HRESULT> {
    let heaps = core.engine.heaps();
    let device = core.vk.raw();
    let caps = *core.vk.caps();
    let ray = caps.acceleration_structure && caps.ray_query;
    let kinds: Vec<HeapKind> = if sampler {
        Vec::new()
    } else {
        HeapKind::ALL
            .into_iter()
            .filter(|&k| k != HeapKind::AccelerationStructure || ray)
            .collect()
    };
    let mut sizes: Vec<vk::DescriptorPoolSize> = kinds
        .iter()
        .map(|&k| vk::DescriptorPoolSize {
            ty: crate::pipeline::layout::descriptor_type(k),
            descriptor_count: capacity,
        })
        .collect();
    if sampler {
        sizes.push(vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: capacity,
        });
    }
    let info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(8)
        .pool_sizes(&sizes);
    // SAFETY: a live device and a plain description.
    let pool = unsafe { device.create_descriptor_pool(&info, None) }.map_err(|r| core.failed(r))?;
    let mut sets = [vk::DescriptorSet::null(); 8];
    let wanted: Vec<u32> = if sampler {
        vec![larp_bind::SAMPLER_SET]
    } else {
        kinds.iter().map(|k| k.set()).collect()
    };
    for set in wanted {
        let layouts = [heaps.set_layouts[set as usize]];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: a pool sized for one set of each layout.
        match unsafe { device.allocate_descriptor_sets(&alloc) } {
            Ok(s) => sets[set as usize] = s[0],
            Err(r) => {
                // SAFETY: made above, used by nothing.
                unsafe { device.destroy_descriptor_pool(pool, None) };
                return Err(core.failed(r));
            }
        }
    }
    if !sampler && !ray {
        sets[HeapKind::AccelerationStructure.set() as usize] =
            sets[HeapKind::SampledImage.set() as usize];
    }
    Ok(Classic { pool, sets })
}

/// `ID3D12DescriptorHeap`.
#[implement(ID3D12DescriptorHeap, Agile = false)]
pub struct DescriptorHeap {
    pub base: Base,
    pub device: ComObject<Device>,
    pub desc: D3D12_DESCRIPTOR_HEAP_DESC,
    pub slots: Arc<Slots>,
}

crate::d3d12::abi::object!(
    DescriptorHeap,
    DescriptorHeap_Impl,
    interface1_id3d12descriptorheap: ID3D12DescriptorHeap_Vtbl { descriptor_heap }
);

impl DescriptorHeap {
    pub fn new(
        device: &ComObject<Device>,
        desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    ) -> windows_core::Result<Self> {
        let visible = desc.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
        let typed = matches!(
            desc.Type,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
                | D3D12_DESCRIPTOR_HEAP_TYPE_RTV
                | D3D12_DESCRIPTOR_HEAP_TYPE_DSV
        );
        let visible_ok = !visible
            || matches!(
                desc.Type,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            );
        if !typed || !visible_ok || desc.NumDescriptors == 0 {
            return Err(E_INVALIDARG.into());
        }
        let shared = &device.textures;
        let mut failed = None;
        let slots = shared.heaps.add(|id| match Slots::new(shared, id, desc) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                failed = Some(e);
                Arc::new(Slots {
                    id,
                    ty: desc.Type,
                    count: 0,
                    increment: 1,
                    visible: false,
                    meta: Vec::new(),
                    bytes: None,
                    accel: None,
                    stride: 0,
                    accel_size: 0,
                    gpu: None,
                    gpu_accel: None,
                    classic: None,
                    core: shared.core.clone(),
                })
            }
        });
        if let Some(e) = failed {
            shared.heaps.remove(slots.id);
            return Err(e.into());
        }
        let base = Base::default();
        if let Some(g) = &slots.gpu {
            base.show_as(
                &device.core.vk,
                vk::ObjectType::BUFFER,
                vk::Handle::as_raw(g.buffer),
            );
        }
        Ok(Self {
            base,
            device: device.clone(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                NodeMask: if desc.NodeMask == 0 { 1 } else { desc.NodeMask },
                ..*desc
            },
            slots,
        })
    }

    fn start(&self) -> u64 {
        u64::from(self.slots.id) << 32
    }

    /// Buffer mode: the descriptor bytes slot `slot` holds now (and the
    /// acceleration structure's, where those lie apart). For checks and
    /// tools; `None` in classic mode and past the slots.
    pub fn slot_bytes(&self, slot: u32) -> Option<(Vec<u8>, Vec<u8>)> {
        let s = &self.slots;
        if slot >= s.count {
            return None;
        }
        if let Some(g) = &s.gpu {
            let accel = s
                .gpu_accel
                .as_ref()
                .map(|a| Slots::gpu_at(a, slot).to_vec())
                .unwrap_or_default();
            return Some((Slots::gpu_at(g, slot).to_vec(), accel));
        }
        let main = s.bytes_at(slot)?.to_vec();
        Some((
            main,
            s.accel_at(slot).map(|a| a.to_vec()).unwrap_or_default(),
        ))
    }

    /// A CPU-only heap: the kind of the view slot `slot` holds, `None` for
    /// a slot never written, a sampler or a target (for checks and tools).
    pub fn slot_kind(&self, slot: u32) -> Option<HeapKind> {
        self.slots.get(slot)?.kind()
    }

    /// A CPU-only heap: whether slot `slot` holds a null view.
    pub fn slot_is_null(&self, slot: u32) -> bool {
        matches!(self.slots.get(slot), Some(Desc::Null(_)))
    }

    /// Classic mode: the heap's sets, by set number.
    pub fn sets(&self) -> Option<[vk::DescriptorSet; 8]> {
        self.slots.classic.as_ref().map(|c| c.sets)
    }

    /// The slot of this heap a GPU handle names.
    pub fn index_of(&self, handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<u32> {
        let offset = handle.ptr.checked_sub(self.start())?;
        let inc = u64::from(self.slots.increment);
        (offset.is_multiple_of(inc) && offset / inc < u64::from(self.slots.count))
            .then_some((offset / inc) as u32)
    }
}

impl crate::d3d12::bind::ShaderVisibleHeap for DescriptorHeap {
    /// The heap as a list binds it: its descriptor buffer (with the
    /// acceleration structures' array in it, where they lie apart), or its
    /// descriptor sets in classic mode.
    fn binding(&self) -> crate::d3d12::bind::HeapBinding {
        use crate::d3d12::bind::{HeapBinding, HeapPlace};
        let s = &self.slots;
        let samplers = s.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        let place = match (&s.gpu, &s.classic) {
            (Some(g), _) => HeapPlace::Buffer {
                address: g.address,
                usage: g.usage,
                offset: 0,
                acceleration: s.gpu_accel.as_ref().map(|a| a.address - g.address),
            },
            (None, Some(c)) if samplers => {
                HeapPlace::Sets(vec![c.sets[larp_bind::SAMPLER_SET as usize]])
            }
            (None, Some(c)) => HeapPlace::Sets(c.sets[..7].to_vec()),
            (None, None) => HeapPlace::Sets(Vec::new()),
        };
        HeapBinding {
            samplers,
            gpu_start: if s.visible { self.start() } else { 0 },
            increment: u64::from(s.increment),
            count: s.count,
            place,
        }
    }
}

impl Drop for DescriptorHeap {
    fn drop(&mut self) {
        self.device.textures.heaps.remove(self.slots.id);
        let private = self.base.take();
        self.device.core.retire(move |_| drop(private));
    }
}

device_child!(DescriptorHeap_Impl);

impl ID3D12Pageable_Impl for DescriptorHeap_Impl {}

impl ID3D12DescriptorHeap_Impl for DescriptorHeap_Impl {
    fn GetDesc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.desc
    }
    fn GetCPUDescriptorHandleForHeapStart(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start() as usize,
        }
    }
    fn GetGPUDescriptorHandleForHeapStart(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: if self.slots.visible { self.start() } else { 0 },
        }
    }
}

impl Shared {
    /// The heap and slot of a CPU handle.
    pub fn slot(&self, handle: &D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<(Arc<Slots>, u32)> {
        self.heaps.find(handle.ptr as u64)
    }

    /// The heap and slot of a GPU handle of a shader-visible heap: what
    /// the pipeline part reads a root table's handle as.
    pub fn gpu_slot(&self, handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<(Arc<Slots>, u32)> {
        self.heaps.find(handle.ptr).filter(|(s, _)| s.visible)
    }

    /// Writes `desc` at `handle`, said at error level and dropped where the
    /// handle is of no heap of `ty`.
    pub fn put(
        &self,
        handle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
        desc: Desc,
    ) {
        match self.slot(handle) {
            Some((slots, slot)) if slots.ty == ty => slots.write(self, slot, desc),
            _ => tracing::error!(
                handle = handle.ptr,
                ty = ty.0,
                "d3d12 on vulkan: a view written at a handle of no heap of its type: dropped"
            ),
        }
    }
}
