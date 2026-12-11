//! `ID3D12Resource`: buffers committed (memory of its own), placed (in a
//! heap at an offset, aliasing whatever else lies there) and reserved
//! (tiles bound to heaps by `UpdateTileMappings`); textures committed and
//! placed.
//!
//! A buffer is a `VkBuffer` made for every use a D3D12 buffer has
//! ([`Core::buffer_info`]); its GPU address is its device address. A
//! texture is a `VkImage` ([`crate::d3d12::texture`]), its image views
//! made as views of it are asked for and destroyed with it. Reserved
//! textures are not made (`E_NOTIMPL`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows_core::{ComObject, HRESULT, Interface, implement};

use crate::d3d12::core::Core;
use crate::d3d12::device::Device;
use crate::d3d12::memory::{self, Backing, Heap};
use crate::d3d12::object::{Base, device_child, stub};
use crate::d3d12::texture::{self, Image};

/// D3D12's tile: 64 KiB (`D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES`).
pub const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// The least alignment of a committed buffer's address (in a piece of a
/// shared block, [`memory::Suballocator`]).
pub const COMMITTED_BUFFER_ALIGNMENT: u64 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

/// What a buffer's bytes are.
enum Place {
    Committed {
        props: D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        memory: Option<Backing>,
    },
    Placed {
        heap: ComObject<Heap>,
    },
    /// Tiles bound to heaps, which it holds while it may be bound to them.
    /// `structures`: a buffer that holds ray-tracing structures, whose
    /// tiles not mapped are bound to the device's filler tile
    /// ([`crate::d3d12::raytracing`]).
    Reserved {
        heaps: Mutex<Mapped<ComObject<Heap>>>,
        structures: bool,
    },
}

/// The heaps a reserved buffer's tiles are mapped to: each tile's heap,
/// and each heap with the number of tiles in it. A heap no tile is mapped
/// to any more is let go ([`Mapped::remap`]), so a long-lived buffer does
/// not hold every heap it was ever mapped to.
pub struct Mapped<H> {
    /// Each tile's heap, by its place in `heaps`; [`Mapped::NONE`] for
    /// none.
    tiles: Vec<u32>,
    /// The heaps, each with its key and its tiles mapped; `None` where a
    /// heap was let go (its place reused).
    heaps: Vec<Option<(H, u64, u64)>>,
}

impl<H> Default for Mapped<H> {
    fn default() -> Self {
        Self {
            tiles: Vec::new(),
            heaps: Vec::new(),
        }
    }
}

impl<H: Clone> Mapped<H> {
    const NONE: u32 = u32::MAX;

    /// Tiles mapped as `binds` say (each run of tiles to a heap, named by
    /// `heap` and its key, or to NULL), the buffer of `total` tiles: the
    /// heaps no tile is mapped to any more, to let go once the binding
    /// that unmapped them has run.
    pub fn remap(
        &mut self,
        total: u64,
        binds: &[(u64, u64, To)],
        heap: Option<(&H, u64)>,
    ) -> Vec<H> {
        if self.tiles.len() < total as usize {
            self.tiles.resize(total as usize, Self::NONE);
        }
        let place = heap.map(|(h, key)| {
            if let Some(i) = self
                .heaps
                .iter()
                .position(|e| e.as_ref().is_some_and(|e| e.1 == key))
            {
                return i as u32;
            }
            let entry = Some((h.clone(), key, 0));
            match self.heaps.iter().position(Option::is_none) {
                Some(i) => {
                    self.heaps[i] = entry;
                    i as u32
                }
                None => {
                    self.heaps.push(entry);
                    (self.heaps.len() - 1) as u32
                }
            }
        });
        let mut touched = Vec::new();
        for &(tile, count, to) in binds {
            let new = match to {
                To::Heap(_) => place.unwrap_or(Self::NONE),
                To::Null => Self::NONE,
            };
            for t in tile..(tile + count).min(self.tiles.len() as u64) {
                let old = std::mem::replace(&mut self.tiles[t as usize], new);
                if old == new {
                    continue;
                }
                if old != Self::NONE
                    && let Some(Some(e)) = self.heaps.get_mut(old as usize)
                {
                    e.2 -= 1;
                    touched.push(old);
                }
                if new != Self::NONE
                    && let Some(Some(e)) = self.heaps.get_mut(new as usize)
                {
                    e.2 += 1;
                }
            }
        }
        if let Some(p) = place {
            touched.push(p);
        }
        touched.sort_unstable();
        touched.dedup();
        touched
            .into_iter()
            .filter_map(|i| {
                let e = &mut self.heaps[i as usize];
                if e.as_ref().is_some_and(|e| e.2 == 0) {
                    e.take().map(|(h, _, _)| h)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Every heap held, for the buffer's end.
    pub fn take_all(&mut self) -> Vec<H> {
        self.tiles.clear();
        self.heaps.drain(..).flatten().map(|(h, _, _)| h).collect()
    }
}

/// `ID3D12Resource`.
#[implement(ID3D12Resource2, Agile = false)]
pub struct Resource {
    pub base: Base,
    pub device: ComObject<Device>,
    pub desc: D3D12_RESOURCE_DESC1,
    pub buffer: vk::Buffer,
    pub address: u64,
    /// Where the CPU sees the buffer's first byte, null where it does not.
    ptr: *mut u8,
    place: Place,
    /// `Map`s not yet `Unmap`ped. The memory stays mapped regardless
    /// ([`crate::d3d12::memory`]); the count is kept as D3D12 keeps it.
    maps: AtomicU32,
    /// A texture's image; `None` for a buffer.
    pub image: Option<Arc<Image>>,
    /// Classic descriptor mode: buffer views of typed views of a buffer,
    /// by format, offset and range; destroyed with it.
    texel_views: Mutex<Vec<((i32, u64, u64), vk::BufferView)>>,
}

crate::d3d12::abi::object!(Resource, Resource_Impl, interface1_id3d12resource2: ID3D12Resource2_Vtbl {
    resource.base__.base__,
    resource2,
});

// SAFETY: `ptr` points into memory mapped for the buffer's life; writes
// through it are the title's to order, as on D3D12.
unsafe impl Send for Resource {}
// SAFETY: as above.
unsafe impl Sync for Resource {}

/// A buffer's description as D3D12 checks it: `E_INVALIDARG` for a
/// buffer described wrong; `Ok(false)` for a texture.
fn is_buffer(desc: &D3D12_RESOURCE_DESC1) -> Result<bool, HRESULT> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return Ok(false);
    }
    let alignment_ok =
        desc.Alignment == 0 || desc.Alignment == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let ok = desc.Width > 0
        && desc.Height == 1
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.Format == DXGI_FORMAT_UNKNOWN
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR
        && alignment_ok;
    if ok { Ok(true) } else { Err(E_INVALIDARG) }
}

/// A buffer's description as D3D12 gives it back: the alignment filled in.
fn normal(desc: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
        ..*desc
    }
}

/// A `D3D12_RESOURCE_DESC` as the `DESC1` the creation calls share.
pub fn desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

/// `ID3D12Device::GetResourceAllocationInfo` of one description: a buffer
/// takes its size in 64 KiB, aligned to 64 KiB, as on D3D12; anything else
/// is the textures part's and answers as D3D12 does a description it
/// refuses (`SizeInBytes` `u64::MAX`).
pub fn allocation_info(desc: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_ALLOCATION_INFO {
    match is_buffer(desc) {
        Ok(true) => D3D12_RESOURCE_ALLOCATION_INFO {
            SizeInBytes: desc.Width.next_multiple_of(TILE),
            Alignment: TILE,
        },
        _ => D3D12_RESOURCE_ALLOCATION_INFO {
            SizeInBytes: u64::MAX,
            Alignment: TILE,
        },
    }
}

impl Core {
    /// A buffer of `size` bytes and what its memory must be.
    pub(crate) fn make_buffer(
        &self,
        size: u64,
        sparse: bool,
    ) -> Result<(vk::Buffer, vk::MemoryRequirements), HRESULT> {
        let device = self.vk.raw();
        let mut families = Vec::new();
        let info = self.buffer_info(size, sparse, &mut families);
        // SAFETY: a live device and a valid description.
        let buffer = unsafe { device.create_buffer(&info, None) }.map_err(|r| self.failed(r))?;
        // SAFETY: the buffer was just made.
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        Ok((buffer, needs))
    }

    fn address(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: a buffer made for device addresses, bound to memory (or
        // sparse).
        unsafe { self.vk.raw().get_buffer_device_address(&info) }
    }
}

impl Resource {
    fn new(
        device: &ComObject<Device>,
        desc: &D3D12_RESOURCE_DESC1,
        buffer: vk::Buffer,
        ptr: *mut u8,
        place: Place,
    ) -> Self {
        let address = device.core.address(buffer);
        crate::d3d12::query::addresses::note(&device.core.vk, address, desc.Width, buffer);
        let base = Base::default();
        base.show_as(
            &device.core.vk,
            vk::ObjectType::BUFFER,
            vk::Handle::as_raw(buffer),
        );
        Self {
            base,
            device: device.clone(),
            desc: normal(desc),
            address,
            buffer,
            ptr,
            place,
            maps: AtomicU32::new(0),
            image: None,
            texel_views: Mutex::default(),
        }
    }

    /// A texture over `image`, of `plan`.
    fn texture(
        device: &ComObject<Device>,
        plan: &texture::Plan,
        image: vk::Image,
        place: Place,
    ) -> Self {
        let separate = device.textures.separate_planes;
        let base = Base::default();
        base.show_as(
            &device.core.vk,
            vk::ObjectType::IMAGE,
            vk::Handle::as_raw(image),
        );
        let image = Arc::new(Image::new(image, plan, separate));
        base.show_views_of(&device.core.vk, &image);
        Self {
            base,
            device: device.clone(),
            desc: plan.desc,
            buffer: vk::Buffer::null(),
            address: 0,
            ptr: std::ptr::null_mut(),
            place,
            maps: AtomicU32::new(0),
            image: Some(image),
            texel_views: Mutex::default(),
        }
    }

    /// Makes `plan`'s image, `E_INVALIDARG` where the driver will not.
    fn make_image(core: &Core, plan: &texture::Plan) -> Result<vk::Image, HRESULT> {
        let mut families = Vec::new();
        let mut formats = vk::ImageFormatListCreateInfo::default();
        let info = texture::create_info(core, plan, &mut families, &mut formats);
        // SAFETY: a live device; `plan` checked the description with the
        // driver.
        unsafe { core.vk.raw().create_image(&info, None) }.map_err(|r| core.failed(r))
    }

    /// A committed texture: memory of its own of the kind `props` names
    /// (D3D12 refuses textures in upload and readback heaps), zeroed
    /// unless `flags` says not to.
    pub fn committed_texture(
        device: &ComObject<Device>,
        props: &D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: &D3D12_RESOURCE_DESC1,
        castable: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    ) -> windows_core::Result<Self> {
        if matches!(
            props.Type,
            D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK
        ) {
            return Err(E_INVALIDARG.into());
        }
        let core = &device.core;
        let kind = memory::kind(props, core.memory.uma)?;
        let plan = texture::plan(&device.textures, desc, castable)?;
        let image = Self::make_image(core, &plan)?;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let req_info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        // SAFETY: the image was just made; Vulkan 1.1 core.
        unsafe {
            core.vk
                .raw()
                .get_image_memory_requirements2(&req_info, &mut req2)
        };
        let needs = req2.memory_requirements;
        let zeroed = (flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).0 == 0;
        let made = core
            .suballoc
            .alloc(
                core,
                needs.size,
                needs.alignment,
                kind,
                needs.memory_type_bits,
                false,
                zeroed,
                dedicated.requires_dedicated_allocation == vk::TRUE,
            )
            .and_then(|backing| {
                // SAFETY: memory of a type the image takes, at its aligned offset.
                match unsafe {
                    core.vk
                        .raw()
                        .bind_image_memory(image, backing.raw(), backing.offset())
                } {
                    Ok(()) => Ok(backing),
                    Err(r) => {
                        match backing {
                            Backing::Dedicated(m) => {
                                core.forget_zero(m.raw);
                                // SAFETY: never bound or used.
                                unsafe { core.vk.raw().free_memory(m.raw, None) };
                            }
                            Backing::Suballocated(s) => {
                                core.forget_zero_range(s.raw, s.offset, s.size);
                                // SAFETY: never bound or used.
                                unsafe { core.suballoc.free(s, core.vk.raw()) };
                            }
                        }
                        Err(core.failed(r))
                    }
                }
            });
        let memory = match made {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: just made, never used.
                unsafe { core.vk.raw().destroy_image(image, None) };
                return Err(e.into());
            }
        };
        let targets = plan.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        // The heap D3D12 says a committed texture is in takes textures of
        // its kind alone.
        let only = if targets {
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES
        } else {
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES
        };
        let made = Self::texture(
            device,
            &plan,
            image,
            Place::Committed {
                props: memory::normal_properties(props),
                flags: flags | only,
                memory: Some(memory),
            },
        );
        made.start(zeroed && !targets);
        Ok(made)
    }

    /// Brings a new texture out of `UNDEFINED` before anything runs on it
    /// ([`Core::init_image`]): cleared to zeros where `zeros` (a texture
    /// of zeroed memory that is no render or depth target: D3D12 gives a
    /// title that reads it before writing zeros) and its format can be
    /// cleared (a compressed format is moved alone). Targets, which D3D12
    /// asks a title to clear or discard first, are moved alone. For memory
    /// of the texture's own, or of a heap no resource used before.
    fn start(&self, zeros: bool) {
        let Some(image) = &self.image else {
            return;
        };
        let clear = zeros
            && image.aspects() == vk::ImageAspectFlags::COLOR
            && !crate::convert::format::info(image.dxgi).compressed()
            && image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST);
        self.device.core.init_image(image.clone(), clear);
    }

    /// A texture placed at `offset` in `heap`: D3D12's rules (a heap that
    /// takes textures of its kind, the offset a multiple of the texture's
    /// alignment) and the driver's (a memory type the image takes, the
    /// image inside the heap).
    pub fn placed_texture(
        device: &ComObject<Device>,
        heap: &ID3D12Heap,
        offset: u64,
        desc: &D3D12_RESOURCE_DESC1,
        castable: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    ) -> windows_core::Result<Self> {
        let heap = heap.cast_object::<Heap>().map_err(|_| E_INVALIDARG)?;
        let core = &device.core;
        let plan = texture::plan(&device.textures, desc, castable)?;
        let targets = plan.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let denied = if targets {
            D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES
        } else {
            D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES
        };
        if (heap.desc.Flags & denied).0 != 0 || !offset.is_multiple_of(plan.alignment) {
            return Err(E_INVALIDARG.into());
        }
        let image = Self::make_image(core, &plan)?;
        // SAFETY: the image was just made.
        let needs = unsafe { core.vk.raw().get_image_memory_requirements(image) };
        let fits = needs.memory_type_bits & (1 << heap.memory_type()) != 0
            && offset.is_multiple_of(needs.alignment)
            && offset.saturating_add(needs.size) <= heap.desc.SizeInBytes;
        // SAFETY: the heap's memory, of a type the image takes, with room.
        let bound =
            fits && unsafe { core.vk.raw().bind_image_memory(image, heap.raw, offset) }.is_ok();
        if !bound {
            tracing::warn!(
                offset,
                size = needs.size,
                alignment = needs.alignment,
                heap = heap.desc.SizeInBytes,
                "d3d12 on vulkan: a placed texture does not fit its heap as Vulkan has it"
            );
            // SAFETY: just made, never used.
            unsafe { core.vk.raw().destroy_image(image, None) };
            return Err(E_INVALIDARG.into());
        }
        let fresh = heap.first_use(offset, needs.size);
        let zeroed = (heap.desc.Flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).0 == 0;
        let made = Self::texture(device, &plan, image, Place::Placed { heap });
        // Memory another resource used may be in use still: started after
        // all the work submitted before, its contents left as they are, as
        // D3D12 leaves an aliased texture's contents to the title.
        if fresh {
            made.start(zeroed && !targets);
        } else if let Some(image) = &made.image {
            device.core.init_aliased_image(image.clone());
        }
        Ok(made)
    }

    /// Classic descriptor mode: the buffer view of a typed view of this
    /// buffer, made once.
    pub fn texel_view(
        &self,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> Result<vk::BufferView, String> {
        let key = (format.as_raw(), offset, range);
        let mut views = self.texel_views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = views.iter().find(|(k, _)| *k == key) {
            return Ok(*v);
        }
        let info = vk::BufferViewCreateInfo::default()
            .buffer(self.buffer)
            .format(format)
            .offset(offset)
            .range(range);
        // SAFETY: a live buffer; the range inside it (the caller's check).
        let view = unsafe { self.device.core.vk.raw().create_buffer_view(&info, None) }
            .map_err(|e| format!("vkCreateBufferView: {e:?}"))?;
        views.push((key, view));
        Ok(view)
    }

    /// A committed buffer: memory of its own of the kind `props` names,
    /// zeroed unless `flags` says not to, as D3D12 makes them.
    pub fn committed(
        device: &ComObject<Device>,
        props: &D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: &D3D12_RESOURCE_DESC1,
    ) -> windows_core::Result<Self> {
        if !is_buffer(desc)? {
            return Self::committed_texture(device, props, flags, desc, &[]);
        }
        let core = &device.core;
        let kind = memory::kind(props, core.memory.uma)?;
        let (buffer, _) = core.make_buffer(desc.Width, false)?;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let req_info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        // SAFETY: the buffer was just made; Vulkan 1.1 core.
        unsafe {
            core.vk
                .raw()
                .get_buffer_memory_requirements2(&req_info, &mut req2)
        };
        let needs = req2.memory_requirements;
        let zeroed = (flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).0 == 0;
        // A committed buffer's address is one a constant buffer view and an
        // acceleration structure may start at (256 bytes, D3D12's
        // `CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT` and
        // `RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`), as on D3D12,
        // whatever less the driver asks of a piece of a shared block.
        let made = core
            .suballoc
            .alloc(
                core,
                needs.size,
                needs.alignment.max(COMMITTED_BUFFER_ALIGNMENT),
                kind,
                needs.memory_type_bits,
                true,
                zeroed,
                dedicated.requires_dedicated_allocation == vk::TRUE,
            )
            .and_then(|backing| {
                // SAFETY: memory of a type the buffer takes, at its aligned offset.
                match unsafe {
                    core.vk
                        .raw()
                        .bind_buffer_memory(buffer, backing.raw(), backing.offset())
                } {
                    Ok(()) => Ok(backing),
                    Err(r) => {
                        match backing {
                            Backing::Dedicated(m) => {
                                core.forget_zero(m.raw);
                                // SAFETY: never bound or used.
                                unsafe { core.vk.raw().free_memory(m.raw, None) };
                            }
                            Backing::Suballocated(s) => {
                                core.forget_zero_range(s.raw, s.offset, s.size);
                                // SAFETY: never bound or used.
                                unsafe { core.suballoc.free(s, core.vk.raw()) };
                            }
                        }
                        Err(core.failed(r))
                    }
                }
            });
        let memory = match made {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: just made, never used.
                unsafe { core.vk.raw().destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        let ptr = memory.ptr();
        Ok(Self::new(
            device,
            desc,
            buffer,
            ptr,
            // A committed buffer's heap takes buffers alone, as D3D12 says
            // of it (`GetHeapProperties`).
            Place::Committed {
                props: memory::normal_properties(props),
                flags: flags | D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                memory: Some(memory),
            },
        ))
    }

    /// A buffer placed at `offset` in `heap`: it has the heap's bytes from
    /// there, shared with every other resource placed over them. D3D12's
    /// rules: the offset a multiple of 64 KiB, the buffer inside the heap,
    /// a heap that takes buffers.
    pub fn placed(
        device: &ComObject<Device>,
        heap: &ID3D12Heap,
        offset: u64,
        desc: &D3D12_RESOURCE_DESC1,
    ) -> windows_core::Result<Self> {
        if !is_buffer(desc)? {
            return Self::placed_texture(device, heap, offset, desc, &[]);
        }
        let heap = heap.cast_object::<Heap>().map_err(|_| E_INVALIDARG)?;
        if !offset.is_multiple_of(TILE)
            || (heap.desc.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS).0 != 0
            || offset.saturating_add(desc.Width) > heap.desc.SizeInBytes
        {
            return Err(E_INVALIDARG.into());
        }
        let core = &device.core;
        let (buffer, needs) = core.make_buffer(desc.Width, false)?;
        let fits = needs.memory_type_bits & (1 << heap.memory_type()) != 0
            && offset.is_multiple_of(needs.alignment)
            && offset + needs.size <= heap.desc.SizeInBytes;
        // SAFETY: the heap's memory, of a type the buffer takes, with room.
        let bound =
            fits && unsafe { core.vk.raw().bind_buffer_memory(buffer, heap.raw, offset) }.is_ok();
        if bound {
            heap.first_use(offset, needs.size);
        }
        if !bound {
            tracing::warn!(
                offset,
                size = needs.size,
                alignment = needs.alignment,
                heap = heap.desc.SizeInBytes,
                "d3d12 on vulkan: a placed buffer does not fit its heap as Vulkan has it"
            );
            // SAFETY: just made, never used.
            unsafe { core.vk.raw().destroy_buffer(buffer, None) };
            return Err(E_INVALIDARG.into());
        }
        let ptr = if heap.ptr.is_null() {
            std::ptr::null_mut()
        } else {
            // SAFETY: inside the heap's mapping (checked above).
            unsafe { heap.ptr.add(offset as usize) }
        };
        Ok(Self::new(device, desc, buffer, ptr, Place::Placed { heap }))
    }

    /// A reserved buffer: an address range with no memory until tiles of
    /// heaps are bound to it (`UpdateTileMappings`). Needs sparse binding
    /// with 64 KiB pages ([`Core::sparse`]). `structures`: one that is to
    /// hold ray-tracing structures, which Vulkan does not allow on a buffer
    /// with sparse residency: made as [`crate::d3d12::raytracing`] says.
    pub fn reserved(
        device: &ComObject<Device>,
        desc: &D3D12_RESOURCE_DESC1,
        structures: bool,
    ) -> windows_core::Result<Self> {
        if !is_buffer(desc)? {
            return stub!("ID3D12Device::CreateReservedResource of a texture");
        }
        let core = &device.core;
        if core.sparse.is_none() {
            return Err(E_INVALIDARG.into());
        }
        let width = desc.Width.next_multiple_of(TILE);
        let structures = structures && device.raytracing.is_some();
        let buffer = match &device.raytracing {
            Some(rt) if structures => rt.reserved_buffer(width)?,
            _ => core.make_buffer(width, true)?.0,
        };
        Ok(Self::new(
            device,
            desc,
            buffer,
            std::ptr::null_mut(),
            Place::Reserved {
                heaps: Mutex::default(),
                structures,
            },
        ))
    }

    /// Where a tile mapped to NULL is bound: the filler tile for a reserved
    /// buffer of structures ([`crate::d3d12::raytracing`]), nothing for the
    /// others.
    pub fn null_tile(&self) -> Option<vk::DeviceMemory> {
        match &self.place {
            Place::Reserved {
                structures: true, ..
            } => self.device.raytracing.as_ref()?.filler(),
            _ => None,
        }
    }

    /// Whether this is a reserved buffer.
    pub fn is_reserved(&self) -> bool {
        matches!(self.place, Place::Reserved { .. })
    }

    /// Notes the tiles `binds` mapped (to `heap`, or to NULL): the buffer
    /// holds a heap while it has tiles in it, and gives back the heaps it
    /// has none in any more (to let go once the binding has run).
    pub fn remap(
        &self,
        binds: &[(u64, u64, To)],
        heap: Option<&ComObject<Heap>>,
    ) -> Vec<ComObject<Heap>> {
        let Place::Reserved { heaps, .. } = &self.place else {
            return Vec::new();
        };
        let total = self.desc.Width.div_ceil(TILE);
        let mut heaps = heaps.lock().unwrap_or_else(|e| e.into_inner());
        heaps.remap(total, binds, heap.map(|h| (h, vk::Handle::as_raw(h.raw))))
    }

    fn map(
        &self,
        subresource: u32,
        _read: *const D3D12_RANGE,
        data: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        if subresource != 0 || self.ptr.is_null() {
            return Err(E_INVALIDARG.into());
        }
        self.maps.fetch_add(1, Ordering::AcqRel);
        if !data.is_null() {
            // SAFETY: the caller passes a place for the pointer.
            unsafe { *data = self.ptr.cast() };
        }
        Ok(())
    }

    fn unmap(&self, subresource: u32, _written: *const D3D12_RANGE) {
        if subresource != 0 || self.ptr.is_null() {
            return;
        }
        let was = self
            .maps
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if was.is_err() {
            tracing::debug!("d3d12 on vulkan: a buffer unmapped more often than mapped");
        }
    }

    /// `Map`s not yet `Unmap`ped.
    pub fn map_count(&self) -> u32 {
        self.maps.load(Ordering::Acquire)
    }

    fn get_desc(&self) -> D3D12_RESOURCE_DESC {
        let d = &self.desc;
        D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Alignment: d.Alignment,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: d.DepthOrArraySize,
            MipLevels: d.MipLevels,
            Format: d.Format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: d.SampleDesc.Count,
                Quality: d.SampleDesc.Quality,
            },
            Layout: d.Layout,
            Flags: d.Flags,
        }
    }

    fn get_desc1(&self) -> D3D12_RESOURCE_DESC1 {
        self.desc
    }

    fn get_gpu_virtual_address(&self) -> u64 {
        self.address
    }

    fn get_heap_properties(
        &self,
        props: *mut D3D12_HEAP_PROPERTIES,
        flags: *mut D3D12_HEAP_FLAGS,
    ) -> windows_core::Result<()> {
        let (p, f) = match &self.place {
            Place::Committed { props, flags, .. } => (*props, *flags),
            Place::Placed { heap } => (heap.desc.Properties, heap.desc.Flags),
            Place::Reserved { .. } => return Err(E_INVALIDARG.into()),
        };
        // SAFETY: each is null or a place for the answer.
        unsafe {
            if let Some(props) = props.as_mut() {
                *props = p;
            }
            if let Some(flags) = flags.as_mut() {
                *flags = f;
            }
        }
        Ok(())
    }
}

impl Heap {
    /// The memory type of the heap's allocation.
    pub fn memory_type(&self) -> u32 {
        self.memory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(u32::MAX, |m| m.type_index)
    }
}

/// The name a texture of ours gives its image views (`SetName`'s), and
/// how many it has made; `None` for a buffer or a resource not of this
/// crate.
pub fn view_names(resource: &ID3D12Resource) -> Option<(String, usize)> {
    let r = resource.cast_object_ref::<Resource>().ok()?;
    let image = r.image.as_ref()?;
    let n = image.views.lock().unwrap_or_else(|e| e.into_inner()).len();
    let name = image.name.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Some((name, n))
}

impl Drop for Resource {
    fn drop(&mut self) {
        let core = self.device.core.clone();
        let private = self.base.take();
        let buffer = self.buffer;
        let texel_views: Vec<vk::BufferView> = std::mem::take(
            self.texel_views
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        )
        .into_iter()
        .map(|(_, v)| v)
        .collect();
        let (image, views) = match &self.image {
            Some(i) => (
                i.raw,
                std::mem::take(&mut *i.views.lock().unwrap_or_else(|e| e.into_inner()))
                    .into_values()
                    .collect::<Vec<_>>(),
            ),
            None => (vk::Image::null(), Vec::new()),
        };
        crate::d3d12::query::addresses::forget(&core.vk, self.address, buffer);
        // Structures on the buffer go with it, before it.
        let structures = self
            .device
            .raytracing
            .as_ref()
            .and_then(|rt| rt.forget(buffer));
        let (memory, heaps) = match &mut self.place {
            Place::Committed { memory, .. } => (memory.take(), Vec::new()),
            Place::Placed { heap } => (None, vec![heap.clone()]),
            Place::Reserved { heaps, .. } => (
                None,
                heaps
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_all(),
            ),
        };
        let suballoc = core.suballoc.clone();
        let backing = match memory {
            Some(Backing::Dedicated(m)) => {
                core.forget_zero(m.raw);
                Some(Ok(m.raw))
            }
            Some(Backing::Suballocated(s)) => {
                core.forget_zero_range(s.raw, s.offset, s.size);
                Some(Err(s))
            }
            None => None,
        };
        if image != vk::Image::null() {
            core.forget_image(image);
        }
        // The buffer, then its memory, then its private data, then the
        // heaps it lies in: the order D3D12 releases them in.
        core.retire(move |device| {
            if let Some(s) = structures {
                s.destroy();
            }
            // SAFETY: nothing submitted uses them any more.
            unsafe {
                for v in texel_views {
                    device.destroy_buffer_view(v, None);
                }
                for v in views {
                    device.destroy_image_view(v, None);
                }
                if image != vk::Image::null() {
                    device.destroy_image(image, None);
                }
                if buffer != vk::Buffer::null() {
                    device.destroy_buffer(buffer, None);
                }
                match backing {
                    Some(Ok(raw)) => device.free_memory(raw, None),
                    Some(Err(sub)) => suballoc.free(sub, device),
                    None => {}
                }
            }
            drop(private);
            drop(heaps);
        });
    }
}

device_child!(Resource_Impl);

impl ID3D12Pageable_Impl for Resource_Impl {}

impl ID3D12Resource_Impl for Resource_Impl {
    fn Map(
        &self,
        subresource: u32,
        preadrange: *const D3D12_RANGE,
        ppdata: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.map(subresource, preadrange, ppdata)
    }
    fn Unmap(&self, subresource: u32, pwrittenrange: *const D3D12_RANGE) {
        self.unmap(subresource, pwrittenrange)
    }
    fn GetDesc(&self) -> D3D12_RESOURCE_DESC {
        self.get_desc()
    }
    fn GetGPUVirtualAddress(&self) -> u64 {
        self.get_gpu_virtual_address()
    }
    fn WriteToSubresource(
        &self,
        _dstsubresource: u32,
        _pdstbox: *const D3D12_BOX,
        _psrcdata: *const core::ffi::c_void,
        _srcrowpitch: u32,
        _srcdepthpitch: u32,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Resource::WriteToSubresource")
    }
    fn ReadFromSubresource(
        &self,
        _pdstdata: *mut core::ffi::c_void,
        _dstrowpitch: u32,
        _dstdepthpitch: u32,
        _srcsubresource: u32,
        _psrcbox: *const D3D12_BOX,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Resource::ReadFromSubresource")
    }
    fn GetHeapProperties(
        &self,
        pheapproperties: *mut D3D12_HEAP_PROPERTIES,
        pheapflags: *mut D3D12_HEAP_FLAGS,
    ) -> windows_core::Result<()> {
        self.get_heap_properties(pheapproperties, pheapflags)
    }
}

impl ID3D12Resource1_Impl for Resource_Impl {
    fn GetProtectedResourceSession(
        &self,
        _riid: *const windows_core::GUID,
        ppprotectedsession: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        crate::d3d12::object::clear(ppprotectedsession);
        stub!("ID3D12Resource1::GetProtectedResourceSession")
    }
}

impl ID3D12Resource2_Impl for Resource_Impl {
    fn GetDesc1(&self) -> D3D12_RESOURCE_DESC1 {
        self.get_desc1()
    }
}

/// How one tile of a reserved resource is to be mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum To {
    /// To tile `n` of the heap.
    Heap(u64),
    Null,
}

/// The binds one `UpdateTileMappings` makes, in the order D3D12 walks it:
/// the regions' tiles one after another (`regions`: first tile and count),
/// against the ranges' (`ranges`: flag, first heap tile, count), each run
/// as (first resource tile, count, where to). Runs of consecutive tiles to
/// consecutive heap tiles are joined; skipped tiles make none. `None`
/// where the two sides do not have the same number of tiles.
pub fn tile_binds(
    regions: &[(u64, u64)],
    ranges: &[(D3D12_TILE_RANGE_FLAGS, u64, u64)],
) -> Option<Vec<(u64, u64, To)>> {
    let tiles: u64 = regions.iter().map(|r| r.1).sum();
    if ranges.iter().map(|r| r.2).sum::<u64>() != tiles {
        return None;
    }
    let mut walk = regions.iter().flat_map(|&(start, n)| start..start + n);
    let mut out: Vec<(u64, u64, To)> = Vec::new();
    let mut push = |tile: u64, to: To| {
        if let Some(last) = out.last_mut() {
            let next = match last.2 {
                To::Heap(h) => To::Heap(h + last.1),
                To::Null => To::Null,
            };
            if last.0 + last.1 == tile && next == to {
                last.1 += 1;
                return;
            }
        }
        out.push((tile, 1, to));
    };
    for &(flag, offset, count) in ranges {
        for i in 0..count {
            let tile = walk.next()?;
            match flag {
                D3D12_TILE_RANGE_FLAG_SKIP => {}
                D3D12_TILE_RANGE_FLAG_NULL => push(tile, To::Null),
                D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE => push(tile, To::Heap(offset)),
                _ => push(tile, To::Heap(offset + i)),
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap a reserved buffer no longer has a tile in is given back; one
    /// it still has tiles in is kept; one mapped again is held again.
    #[test]
    fn a_reserved_buffer_lets_go_of_a_heap_once_no_tile_is_mapped_to_it() {
        let mut m: Mapped<&str> = Mapped::default();
        // Tiles 0..4 to heap a, 4..6 to heap b.
        assert!(
            m.remap(8, &[(0, 4, To::Heap(0))], Some((&"a", 1)))
                .is_empty()
        );
        assert!(
            m.remap(8, &[(4, 2, To::Heap(0))], Some((&"b", 2)))
                .is_empty()
        );
        // Half of a unmapped: a kept.
        assert!(m.remap(8, &[(0, 2, To::Null)], None).is_empty());
        // Tiles 2..4 moved from a to b: a given back.
        assert_eq!(
            m.remap(8, &[(2, 2, To::Heap(8))], Some((&"b", 2))),
            vec!["a"]
        );
        // b unmapped whole: given back.
        assert_eq!(m.remap(8, &[(0, 8, To::Null)], None), vec!["b"]);
        // a mapped again: held again, and given back at the end.
        assert!(
            m.remap(8, &[(7, 1, To::Heap(3))], Some((&"a", 1)))
                .is_empty()
        );
        assert_eq!(m.take_all(), vec!["a"]);
        // A heap mapped to no tile at all (every tile skipped) is not kept.
        let mut m: Mapped<&str> = Mapped::default();
        assert_eq!(m.remap(8, &[], Some((&"c", 3))), vec!["c"]);
    }

    fn buffer(width: u64) -> D3D12_RESOURCE_DESC1 {
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    #[test]
    fn a_buffer_takes_whole_tiles_and_a_wrong_description_is_refused() {
        let info = allocation_info(&buffer(65537));
        assert_eq!((info.SizeInBytes, info.Alignment), (2 * TILE, TILE));
        let tall = D3D12_RESOURCE_DESC1 {
            Height: 2,
            ..buffer(16)
        };
        assert_eq!(is_buffer(&tall), Err(E_INVALIDARG));
        assert_eq!(allocation_info(&tall).SizeInBytes, u64::MAX);
        let texture = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            ..buffer(16)
        };
        assert_eq!(is_buffer(&texture), Ok(false));
    }

    #[test]
    fn tile_mappings_are_walked_as_d3d12_walks_them() {
        use To::*;
        // Microsoft's example, on a buffer: 3 regions of 6, 9 and 7
        // tiles; 3 tiles from heap tile 9, 8 skipped, 2 to null, 5 to heap
        // tile 17, then 2, 9, 4 and 17.
        let regions = [(10, 6), (100, 9), (200, 7)];
        let ranges = [
            (D3D12_TILE_RANGE_FLAG_NONE, 9, 3),
            (D3D12_TILE_RANGE_FLAG_SKIP, 0, 8),
            (D3D12_TILE_RANGE_FLAG_NULL, 0, 2),
            (D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE, 17, 5),
            (D3D12_TILE_RANGE_FLAG_NONE, 2, 1),
            (D3D12_TILE_RANGE_FLAG_NONE, 9, 1),
            (D3D12_TILE_RANGE_FLAG_NONE, 4, 1),
            (D3D12_TILE_RANGE_FLAG_NONE, 17, 1),
        ];
        let binds = tile_binds(&regions, &ranges).unwrap();
        assert_eq!(
            binds,
            [
                (10, 3, Heap(9)),
                (105, 2, Null),
                (107, 1, Heap(17)),
                (108, 1, Heap(17)),
                (200, 1, Heap(17)),
                (201, 1, Heap(17)),
                (202, 1, Heap(17)),
                (203, 1, Heap(2)),
                (204, 1, Heap(9)),
                (205, 1, Heap(4)),
                (206, 1, Heap(17)),
            ]
        );
        assert_eq!(
            tile_binds(&[(0, 4)], &[(D3D12_TILE_RANGE_FLAG_NONE, 0, 3)]),
            None
        );
        assert_eq!(
            tile_binds(&[(0, 4)], &[(D3D12_TILE_RANGE_FLAG_NONE, 8, 4)]).unwrap(),
            [(0, 4, Heap(8))]
        );
    }
}
