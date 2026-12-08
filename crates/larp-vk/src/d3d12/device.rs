//! `ID3D12Device` up to `ID3D12Device14`, the newest the `windows` crate
//! has: one object answers `QueryInterface` for every version, and every
//! method not written yet is a [`stub`].
//!
//! `larp-gpu` asks for `ID3D12Device15` by its interface id; it is not
//! answered, and `D3D12_OPTIONS22` says the method it would call
//! (`TryCreateShaderResourceView`) is unsupported
//! ([`crate::d3d12::features::OPTIONS22`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use windows::Win32::Foundation;
use windows::Win32::Foundation::{E_INVALIDARG, LUID};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_HUNG;
use windows::Win32::Security;
use windows_core::{GUID, IUnknownImpl, Ref, implement};

use crate::d3d12::core::Core;
use crate::d3d12::descriptor::DescriptorHeap;
use crate::d3d12::features::{self, Facts};
use crate::d3d12::fence::Fence;
use crate::d3d12::list::{Allocator, List};
use crate::d3d12::memory::{self, Heap};
use crate::d3d12::object::{Base, arg, check_out, hand_out, out_nulled, stub};
use crate::d3d12::queue::Queue;
use crate::d3d12::resource::{self, Resource};
use crate::d3d12::texture;

/// `ID3D12Device`.
#[implement(ID3D12Device14, Agile = false)]
pub struct Device {
    pub base: Base,
    pub core: Arc<Core>,
    facts: Facts,
    /// Queues made on the graphics family, which take its slots in turn.
    graphics_queues: AtomicUsize,
    /// Textures, views, samplers and descriptor heaps.
    pub textures: texture::Shared,
    /// What draws need of the device ([`crate::d3d12::draw`]).
    pub draws: crate::d3d12::draw::Functions,
    /// Acceleration structures ([`crate::d3d12::raytracing`]), where the
    /// device offers ray tracing.
    pub raytracing: Option<crate::d3d12::raytracing::Raytracing>,
}

crate::d3d12::abi::object!(Device, Device_Impl, interface1_id3d12device14: ID3D12Device14_Vtbl {
    device.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__,
    device4.base__.base__.base__.base__.base__.base__.base__.base__.base__.base__,
    device8.base__.base__.base__.base__.base__.base__,
    device12.base__.base__,
});

impl Device {
    pub fn new(core: Arc<Core>) -> Self {
        let types = &core.memory;
        let cache_coherent_uma = types.uma
            && types.types.iter().any(|&(f, _)| {
                f.contains(
                    vk::MemoryPropertyFlags::DEVICE_LOCAL
                        | vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                )
            });
        let raytracing = crate::d3d12::raytracing::Raytracing::new(&core);
        let facts = Facts {
            raytracing: raytracing.is_some(),
            caps: *core.vk.caps(),
            uma: types.uma,
            cache_coherent_uma,
            gpu_upload: types.gpu_upload(core.buffer_bits),
            reserved: core.sparse.is_some(),
            heaps: core.engine.heaps().capacity,
        };
        Self {
            base: Base::default(),
            facts,
            graphics_queues: AtomicUsize::new(0),
            textures: texture::Shared::new(&core),
            draws: crate::d3d12::draw::Functions::new(&core),
            raytracing,
            core,
        }
    }

    /// The slot a new queue of type `kind` submits to
    /// ([`crate::d3d12::queue`]).
    pub fn slot_for(&self, kind: D3D12_COMMAND_LIST_TYPE) -> windows_core::Result<usize> {
        let core = &self.core;
        match kind {
            D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE => {
                let n = self.graphics_queues.fetch_add(1, Ordering::Relaxed);
                Ok(core.graphics[n % core.graphics.len()])
            }
            D3D12_COMMAND_LIST_TYPE_COPY => Ok(core.copies.unwrap_or(core.graphics[0])),
            _ => stub!("a command queue of a type other than DIRECT, COMPUTE or COPY"),
        }
    }

    /// The queue family lists of type `kind` record for.
    pub fn family_for(&self, kind: D3D12_COMMAND_LIST_TYPE) -> windows_core::Result<u32> {
        let core = &self.core;
        match kind {
            D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE => {
                Ok(core.slots[core.graphics[0]].family)
            }
            D3D12_COMMAND_LIST_TYPE_COPY => {
                Ok(core.slots[core.copies.unwrap_or(core.graphics[0])].family)
            }
            _ => stub!("a command list of a type other than DIRECT, COMPUTE or COPY"),
        }
    }

    /// What a format supports on this device ([`features::support`]): its
    /// Vulkan format's features (the stand-in's for `D24_UNORM_S8_UINT`
    /// where the driver lacks it).
    fn format_support(
        &self,
        f: DXGI_FORMAT,
    ) -> Option<(D3D12_FORMAT_SUPPORT1, D3D12_FORMAT_SUPPORT2)> {
        if f == DXGI_FORMAT_UNKNOWN {
            // What D3D12 answers for the format of buffers and raw views.
            return Some((D3D12_FORMAT_SUPPORT1_BUFFER, D3D12_FORMAT_SUPPORT2(0)));
        }
        let info = crate::convert::format::info(f);
        if !info.supported() {
            return None;
        }
        let v = self.textures.vk_format(info.vk);
        let mut three = vk::FormatProperties3::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: the physical device came from this instance (1.3 core).
        unsafe {
            self.core
                .vk
                .instance()
                .raw()
                .get_physical_device_format_properties2(
                    self.core.vk.adapter.physical,
                    v,
                    &mut props,
                )
        };
        Some(features::support(
            three.optimal_tiling_features,
            three.buffer_features,
            f,
        ))
    }

    fn get_device_removed_reason(&self) -> windows_core::Result<()> {
        if self.core.lost() {
            Err(DXGI_ERROR_DEVICE_HUNG.into())
        } else {
            Ok(())
        }
    }

    fn get_adapter_luid(&self) -> LUID {
        let b = self.core.vk.adapter.luid.unwrap_or_default();
        LUID {
            LowPart: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            HighPart: i32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }

    fn get_node_count(&self) -> u32 {
        1
    }

    fn get_descriptor_handle_increment_size(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        self.textures.increment(kind)
    }

    fn check_feature_support(
        &self,
        feature: D3D12_FEATURE,
        data: *mut core::ffi::c_void,
        size: u32,
    ) -> windows_core::Result<()> {
        features::answer(feature, data, size, &self.facts, &|f| {
            self.format_support(f)
        })
        .map_err(Into::into)
    }

    fn get_custom_heap_properties(
        &self,
        _node_mask: u32,
        kind: D3D12_HEAP_TYPE,
    ) -> D3D12_HEAP_PROPERTIES {
        memory::custom_properties(kind, self.core.memory.uma)
    }

    /// `GetResourceAllocationInfo` of several descriptions (each with its
    /// castable formats): one after another, each at its alignment, and
    /// the largest alignment. A texture's is the driver's
    /// ([`texture::allocation_info`]).
    fn allocation_info(
        &self,
        descs: impl Iterator<Item = (D3D12_RESOURCE_DESC1, Vec<DXGI_FORMAT>)>,
        mut each: impl FnMut(usize, D3D12_RESOURCE_ALLOCATION_INFO1),
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        let mut total = D3D12_RESOURCE_ALLOCATION_INFO {
            SizeInBytes: 0,
            Alignment: 0,
        };
        for (i, (d, castable)) in descs.enumerate() {
            let one = if texture::is_texture(&d) {
                texture::allocation_info(&self.textures, &d, &castable)
            } else {
                resource::allocation_info(&d)
            };
            if one.SizeInBytes == u64::MAX {
                total.SizeInBytes = u64::MAX;
            }
            let offset = total.SizeInBytes.next_multiple_of(one.Alignment.max(1));
            each(
                i,
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    Offset: offset,
                    Alignment: one.Alignment,
                    SizeInBytes: one.SizeInBytes,
                },
            );
            total.Alignment = total.Alignment.max(one.Alignment);
            if total.SizeInBytes != u64::MAX {
                total.SizeInBytes = offset.saturating_add(one.SizeInBytes);
            }
        }
        total
    }

    fn get_resource_allocation_info(
        &self,
        _mask: u32,
        n: u32,
        descs: *const D3D12_RESOURCE_DESC,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        // SAFETY: the caller passes `n` descriptions.
        let descs = unsafe { slice(descs, n) };
        self.allocation_info(
            descs.iter().map(|d| (resource::desc1(d), Vec::new())),
            |_, _| {},
        )
    }

    fn get_resource_allocation_info1(
        &self,
        _mask: u32,
        n: u32,
        descs: *const D3D12_RESOURCE_DESC,
        infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        // SAFETY: as above.
        let descs = unsafe { slice(descs, n) };
        self.allocation_info(
            descs.iter().map(|d| (resource::desc1(d), Vec::new())),
            |i, info| put(infos, i, info),
        )
    }

    fn get_resource_allocation_info2(
        &self,
        _mask: u32,
        n: u32,
        descs: *const D3D12_RESOURCE_DESC1,
        infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        // SAFETY: as above.
        let descs = unsafe { slice(descs, n) };
        self.allocation_info(descs.iter().map(|d| (*d, Vec::new())), |i, info| {
            put(infos, i, info)
        })
    }

    fn get_resource_allocation_info3(
        &self,
        _mask: u32,
        n: u32,
        descs: *const D3D12_RESOURCE_DESC1,
        castable_counts: *const u32,
        castable: *const *const DXGI_FORMAT,
        infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        // SAFETY: as above; the castable arrays are null or hold `n`
        // entries, each list as many formats as its count.
        let (descs, counts, lists) = unsafe {
            (
                slice(descs, n),
                slice(castable_counts, n),
                slice(castable, n),
            )
        };
        let formats = |i: usize| -> Vec<DXGI_FORMAT> {
            match (counts.get(i), lists.get(i)) {
                // SAFETY: as above.
                (Some(&c), Some(&p)) => unsafe { slice(p, c) }.to_vec(),
                _ => Vec::new(),
            }
        };
        self.allocation_info(
            descs.iter().enumerate().map(|(i, d)| (*d, formats(i))),
            |i, info| put(infos, i, info),
        )
    }

    /// `GetCopyableFootprints`: a buffer is one row of its width, at
    /// `base`; a texture's subresources as D3D12 lays them out
    /// ([`crate::convert::footprint::copyable_footprints`]). A description
    /// D3D12 refuses gives all ones, in each output.
    #[allow(clippy::too_many_arguments)]
    fn footprints(
        &self,
        desc: &D3D12_RESOURCE_DESC1,
        first: u32,
        n: u32,
        base: u64,
        layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: *mut u32,
        row_bytes: *mut u64,
        total: *mut u64,
    ) {
        if texture::is_texture(desc) {
            match crate::convert::footprint::copyable_footprints(
                &texture::desc0(desc),
                first,
                n,
                base,
            ) {
                Ok(f) => {
                    for (i, p) in f.placed.iter().enumerate() {
                        put(
                            layouts,
                            i,
                            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: p.offset,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT(p.format as i32),
                                    Width: p.width,
                                    Height: p.height,
                                    Depth: p.depth,
                                    RowPitch: p.row_pitch,
                                },
                            },
                        );
                        put(rows, i, p.rows);
                        put(row_bytes, i, p.row_bytes);
                    }
                    put(total, 0, f.total);
                }
                Err(_) => {
                    for i in 0..n as usize {
                        put(
                            layouts,
                            i,
                            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: u64::MAX,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT(-1),
                                    Width: u32::MAX,
                                    Height: u32::MAX,
                                    Depth: u32::MAX,
                                    RowPitch: u32::MAX,
                                },
                            },
                        );
                        put(rows, i, u32::MAX);
                        put(row_bytes, i, u64::MAX);
                    }
                    put(total, 0, u64::MAX);
                }
            }
            return;
        }
        let buffer = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && first == 0 && n == 1;
        if !buffer {
            put(total, 0, u64::MAX);
            return;
        }
        put(
            layouts,
            0,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: base,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_UNKNOWN,
                    Width: desc.Width as u32,
                    Height: 1,
                    Depth: 1,
                    RowPitch: (desc.Width as u32)
                        .next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                },
            },
        );
        put(rows, 0, 1);
        put(row_bytes, 0, desc.Width);
        put(total, 0, desc.Width);
    }

    #[allow(clippy::too_many_arguments)]
    fn get_copyable_footprints(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        first: u32,
        n: u32,
        base: u64,
        layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: *mut u32,
        row_bytes: *mut u64,
        total: *mut u64,
    ) {
        // SAFETY: the caller passes a description.
        if let Some(d) = unsafe { desc.as_ref() } {
            self.footprints(
                &resource::desc1(d),
                first,
                n,
                base,
                layouts,
                rows,
                row_bytes,
                total,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_copyable_footprints1(
        &self,
        desc: *const D3D12_RESOURCE_DESC1,
        first: u32,
        n: u32,
        base: u64,
        layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: *mut u32,
        row_bytes: *mut u64,
        total: *mut u64,
    ) {
        // SAFETY: as above.
        if let Some(d) = unsafe { desc.as_ref() } {
            self.footprints(d, first, n, base, layouts, rows, row_bytes, total);
        }
    }

    fn make_resident(
        &self,
        _n: u32,
        _objects: *const Option<ID3D12Pageable>,
    ) -> windows_core::Result<()> {
        // Vulkan has no residency: everything made is resident.
        Ok(())
    }

    fn evict(&self, _n: u32, _objects: *const Option<ID3D12Pageable>) -> windows_core::Result<()> {
        Ok(())
    }

    fn set_residency_priority(
        &self,
        _n: u32,
        _objects: *const Option<ID3D12Pageable>,
        _priorities: *const D3D12_RESIDENCY_PRIORITY,
    ) -> windows_core::Result<()> {
        Ok(())
    }
}

/// `n` items at `p`, empty for none.
///
/// # Safety
/// `p` is null or points to `n` items.
unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: as the caller promises.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

/// Writes `value` to item `i` of `out` where `out` is not null (D3D12's
/// optional outputs).
fn put<T>(out: *mut T, i: usize, value: T) {
    if !out.is_null() {
        // SAFETY: the caller of the D3D12 method passes room for `i + 1`.
        unsafe { out.add(i).write(value) };
    }
}

/// A protected session is not made here: one given is the stub's.
fn no_session(session: &Ref<ID3D12ProtectedResourceSession>) -> windows_core::Result<()> {
    if session.is_null() {
        Ok(())
    } else {
        stub!("a resource in a protected session")
    }
}

impl Device_Impl {
    fn create_command_queue(
        &self,
        desc: *const D3D12_COMMAND_QUEUE_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        check_out(riid, out)?;
        let queue: ID3D12CommandQueue = Queue::new(&self.to_object(), desc)?
            .into_com()
            .into_interface();
        hand_out(&queue, riid, out)
    }

    fn create_command_queue1(
        &self,
        desc: *const D3D12_COMMAND_QUEUE_DESC,
        _creator: *const GUID,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_queue(desc, riid, out)
    }

    fn create_command_allocator(
        &self,
        kind: D3D12_COMMAND_LIST_TYPE,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        check_out(riid, out)?;
        let allocator: ID3D12CommandAllocator = Allocator::new(&self.to_object(), kind)?
            .into_com()
            .into_interface();
        hand_out(&allocator, riid, out)
    }

    fn create_command_list(
        &self,
        _node_mask: u32,
        kind: D3D12_COMMAND_LIST_TYPE,
        allocator: Ref<ID3D12CommandAllocator>,
        state: Ref<ID3D12PipelineState>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        out_nulled(riid, out)?;
        let list: ID3D12GraphicsCommandList10 = List::new(&self.to_object(), kind)?
            .into_com()
            .into_interface();
        // SAFETY: a list of ours, closed, and the caller's allocator.
        unsafe { list.Reset(allocator.ok()?, state.as_ref()) }?;
        hand_out(&list, riid, out)
    }

    fn create_command_list1(
        &self,
        _node_mask: u32,
        kind: D3D12_COMMAND_LIST_TYPE,
        _flags: D3D12_COMMAND_LIST_FLAGS,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        check_out(riid, out)?;
        let list: ID3D12GraphicsCommandList10 = List::new(&self.to_object(), kind)?
            .into_com()
            .into_interface();
        hand_out(&list, riid, out)
    }

    fn create_fence(
        &self,
        initial: u64,
        flags: D3D12_FENCE_FLAGS,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        check_out(riid, out)?;
        // Flags D3D12 does not know it refuses.
        let known = D3D12_FENCE_FLAG_SHARED
            | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER
            | D3D12_FENCE_FLAG_NON_MONITORED;
        if flags.0 & !known.0 != 0 {
            return Err(E_INVALIDARG.into());
        }
        let fence: ID3D12Fence1 = Fence::new(&self.to_object(), initial, flags)?
            .into_com()
            .into_interface();
        hand_out(&fence, riid, out)
    }

    fn create_heap(
        &self,
        desc: *const D3D12_HEAP_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        out_nulled(riid, out)?;
        let heap: ID3D12Heap1 = Heap::new(&self.to_object(), desc)?
            .into_com()
            .into_interface();
        hand_out(&heap, riid, out)
    }

    fn create_heap1(
        &self,
        desc: *const D3D12_HEAP_DESC,
        session: Ref<ID3D12ProtectedResourceSession>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        self.create_heap(desc, riid, out)
    }

    /// Every `CreateCommittedResource*` comes here.
    fn committed(
        &self,
        props: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: &D3D12_RESOURCE_DESC1,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes heap properties or null.
        let props = unsafe { arg(props) }?;
        out_nulled(riid, out)?;
        let made: ID3D12Resource2 = Resource::committed(&self.to_object(), props, flags, desc)?
            .into_com()
            .into_interface();
        hand_out(&made, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_committed_resource(
        &self,
        props: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = resource::desc1(unsafe { arg(desc) }?);
        self.committed(props, flags, &desc, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_committed_resource1(
        &self,
        props: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        clear: *const D3D12_CLEAR_VALUE,
        session: Ref<ID3D12ProtectedResourceSession>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        self.create_committed_resource(props, flags, desc, state, clear, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_committed_resource2(
        &self,
        props: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC1,
        _state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        session: Ref<ID3D12ProtectedResourceSession>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        self.committed(props, flags, desc, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_committed_resource3(
        &self,
        props: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC1,
        _layout: D3D12_BARRIER_LAYOUT,
        _clear: *const D3D12_CLEAR_VALUE,
        session: Ref<ID3D12ProtectedResourceSession>,
        castable_count: u32,
        castable: *const DXGI_FORMAT,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        // SAFETY: as above.
        let desc = unsafe { arg(desc) }?;
        if !texture::is_texture(desc) {
            return self.committed(props, flags, desc, riid, out);
        }
        // SAFETY: the caller passes heap properties or null, and as many
        // castable formats as it says.
        let (props, castable) = unsafe { (arg(props)?, slice(castable, castable_count)) };
        out_nulled(riid, out)?;
        let made: ID3D12Resource2 =
            Resource::committed_texture(&self.to_object(), props, flags, desc, castable)?
                .into_com()
                .into_interface();
        hand_out(&made, riid, out)
    }

    /// Every `CreatePlacedResource*` comes here.
    fn placed(
        &self,
        heap: Ref<ID3D12Heap>,
        offset: u64,
        desc: &D3D12_RESOURCE_DESC1,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let heap = heap
            .ok()
            .map_err(|_| windows_core::Error::from(E_INVALIDARG))?;
        out_nulled(riid, out)?;
        let made: ID3D12Resource2 = Resource::placed(&self.to_object(), heap, offset, desc)?
            .into_com()
            .into_interface();
        hand_out(&made, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_placed_resource(
        &self,
        heap: Ref<ID3D12Heap>,
        offset: u64,
        desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = resource::desc1(unsafe { arg(desc) }?);
        self.placed(heap, offset, &desc, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_placed_resource1(
        &self,
        heap: Ref<ID3D12Heap>,
        offset: u64,
        desc: *const D3D12_RESOURCE_DESC1,
        _state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: as above.
        let desc = unsafe { arg(desc) }?;
        self.placed(heap, offset, desc, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_placed_resource2(
        &self,
        heap: Ref<ID3D12Heap>,
        offset: u64,
        desc: *const D3D12_RESOURCE_DESC1,
        _layout: D3D12_BARRIER_LAYOUT,
        _clear: *const D3D12_CLEAR_VALUE,
        castable_count: u32,
        castable: *const DXGI_FORMAT,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: as above.
        let desc = unsafe { arg(desc) }?;
        if !texture::is_texture(desc) {
            return self.placed(heap, offset, desc, riid, out);
        }
        let heap = heap
            .ok()
            .map_err(|_| windows_core::Error::from(E_INVALIDARG))?;
        // SAFETY: as many castable formats as the caller says.
        let castable = unsafe { slice(castable, castable_count) };
        out_nulled(riid, out)?;
        let made: ID3D12Resource2 =
            Resource::placed_texture(&self.to_object(), heap, offset, desc, castable)?
                .into_com()
                .into_interface();
        hand_out(&made, riid, out)
    }

    fn create_descriptor_heap(
        &self,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = unsafe { arg(desc) }?;
        out_nulled(riid, out)?;
        let heap: ID3D12DescriptorHeap = DescriptorHeap::new(&self.to_object(), desc)?
            .into_com()
            .into_interface();
        hand_out(&heap, riid, out)
    }

    /// Every `CreateReservedResource*` comes here. `structures`: a buffer
    /// made to hold ray-tracing structures (made in their state, or with
    /// their flag).
    fn reserved(
        &self,
        desc: &D3D12_RESOURCE_DESC1,
        structures: bool,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        out_nulled(riid, out)?;
        let structures = structures
            || (desc.Flags & D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE).0 != 0;
        let made: ID3D12Resource2 = Resource::reserved(&self.to_object(), desc, structures)?
            .into_com()
            .into_interface();
        hand_out(&made, riid, out)
    }

    fn create_reserved_resource(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller passes a description or null.
        let desc = resource::desc1(unsafe { arg(desc) }?);
        let structures = state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
        self.reserved(&desc, structures, riid, out)
    }

    fn create_reserved_resource1(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        clear: *const D3D12_CLEAR_VALUE,
        session: Ref<ID3D12ProtectedResourceSession>,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        self.create_reserved_resource(desc, state, clear, riid, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_reserved_resource2(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        _layout: D3D12_BARRIER_LAYOUT,
        _clear: *const D3D12_CLEAR_VALUE,
        session: Ref<ID3D12ProtectedResourceSession>,
        _castable_count: u32,
        _castable: *const DXGI_FORMAT,
        riid: *const GUID,
        out: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        no_session(&session)?;
        // SAFETY: as above.
        let desc = resource::desc1(unsafe { arg(desc) }?);
        self.reserved(&desc, false, riid, out)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // The private data first; the core (and the Vulkan device) when
        // the last object made from it lets it go.
        drop(self.base.take());
    }
}

impl ID3D12Object_Impl for Device_Impl {
    fn GetPrivateData(
        &self,
        guid: *const GUID,
        size: *mut u32,
        data: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.base.get_private_data(guid, size, data)
    }
    fn SetPrivateData(
        &self,
        guid: *const GUID,
        size: u32,
        data: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.base.set_private_data(guid, size, data)
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const GUID,
        data: Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        self.base.set_private_data_interface(guid, data)
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        self.base.set_name(name)
    }
}

impl ID3D12Device_Impl for Device_Impl {
    fn GetNodeCount(&self) -> u32 {
        self.get_node_count()
    }
    fn CreateCommandQueue(
        &self,
        pdesc: *const D3D12_COMMAND_QUEUE_DESC,
        riid: *const windows_core::GUID,
        ppcommandqueue: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_queue(pdesc, riid, ppcommandqueue)
    }
    fn CreateCommandAllocator(
        &self,
        kind: D3D12_COMMAND_LIST_TYPE,
        riid: *const windows_core::GUID,
        ppcommandallocator: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_allocator(kind, riid, ppcommandallocator)
    }
    fn CreateGraphicsPipelineState(
        &self,
        pdesc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_graphics_pipeline_state(pdesc, riid, pppipelinestate)
    }
    fn CreateComputePipelineState(
        &self,
        pdesc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_compute_pipeline_state(pdesc, riid, pppipelinestate)
    }
    fn CreateCommandList(
        &self,
        nodemask: u32,
        kind: D3D12_COMMAND_LIST_TYPE,
        pcommandallocator: windows_core::Ref<ID3D12CommandAllocator>,
        pinitialstate: windows_core::Ref<ID3D12PipelineState>,
        riid: *const windows_core::GUID,
        ppcommandlist: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_list(
            nodemask,
            kind,
            pcommandallocator,
            pinitialstate,
            riid,
            ppcommandlist,
        )
    }
    fn CheckFeatureSupport(
        &self,
        feature: D3D12_FEATURE,
        pfeaturesupportdata: *mut core::ffi::c_void,
        featuresupportdatasize: u32,
    ) -> windows_core::Result<()> {
        self.check_feature_support(feature, pfeaturesupportdata, featuresupportdatasize)
    }
    fn CreateDescriptorHeap(
        &self,
        pdescriptorheapdesc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_descriptor_heap(pdescriptorheapdesc, riid, ppvheap)
    }
    fn GetDescriptorHandleIncrementSize(
        &self,
        descriptorheaptype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> u32 {
        self.get_descriptor_handle_increment_size(descriptorheaptype)
    }
    fn CreateRootSignature(
        &self,
        _nodemask: u32,
        pblobwithrootsignature: *const core::ffi::c_void,
        bloblengthinbytes: usize,
        riid: *const windows_core::GUID,
        ppvrootsignature: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_root_signature(
            pblobwithrootsignature,
            bloblengthinbytes,
            riid,
            ppvrootsignature,
        )
    }
    fn CreateConstantBufferView(
        &self,
        pdesc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_constant_buffer_view(pdesc, destdescriptor)
    }
    fn CreateShaderResourceView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_shader_resource_view(presource, pdesc, destdescriptor)
    }
    fn CreateUnorderedAccessView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pcounterresource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_unordered_access_view(presource, pcounterresource, pdesc, destdescriptor)
    }
    fn CreateRenderTargetView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_RENDER_TARGET_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_render_target_view(presource, pdesc, destdescriptor)
    }
    fn CreateDepthStencilView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_depth_stencil_view(presource, pdesc, destdescriptor)
    }
    fn CreateSampler(
        &self,
        pdesc: *const D3D12_SAMPLER_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_sampler_raw(pdesc, destdescriptor)
    }
    fn CopyDescriptors(
        &self,
        numdestdescriptorranges: u32,
        pdestdescriptorrangestarts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        pdestdescriptorrangesizes: *const u32,
        numsrcdescriptorranges: u32,
        psrcdescriptorrangestarts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        psrcdescriptorrangesizes: *const u32,
        descriptorheapstype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        self.copy_descriptors(
            numdestdescriptorranges,
            pdestdescriptorrangestarts,
            pdestdescriptorrangesizes,
            numsrcdescriptorranges,
            psrcdescriptorrangestarts,
            psrcdescriptorrangesizes,
            descriptorheapstype,
        )
    }
    fn CopyDescriptorsSimple(
        &self,
        numdescriptors: u32,
        destdescriptorrangestart: &D3D12_CPU_DESCRIPTOR_HANDLE,
        srcdescriptorrangestart: &D3D12_CPU_DESCRIPTOR_HANDLE,
        descriptorheapstype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        self.copy_descriptors_simple(
            numdescriptors,
            destdescriptorrangestart,
            srcdescriptorrangestart,
            descriptorheapstype,
        )
    }
    fn GetResourceAllocationInfo(
        &self,
        visiblemask: u32,
        numresourcedescs: u32,
        presourcedescs: *const D3D12_RESOURCE_DESC,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        self.get_resource_allocation_info(visiblemask, numresourcedescs, presourcedescs)
    }
    fn GetCustomHeapProperties(
        &self,
        nodemask: u32,
        heaptype: D3D12_HEAP_TYPE,
    ) -> D3D12_HEAP_PROPERTIES {
        self.get_custom_heap_properties(nodemask, heaptype)
    }
    fn CreateCommittedResource(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialresourcestate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riidresource: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_committed_resource(
            pheapproperties,
            heapflags,
            pdesc,
            initialresourcestate,
            poptimizedclearvalue,
            riidresource,
            ppvresource,
        )
    }
    fn CreateHeap(
        &self,
        pdesc: *const D3D12_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_heap(pdesc, riid, ppvheap)
    }
    fn CreatePlacedResource(
        &self,
        pheap: windows_core::Ref<ID3D12Heap>,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_placed_resource(
            pheap,
            heapoffset,
            pdesc,
            initialstate,
            poptimizedclearvalue,
            riid,
            ppvresource,
        )
    }
    fn CreateReservedResource(
        &self,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_reserved_resource(pdesc, initialstate, poptimizedclearvalue, riid, ppvresource)
    }
    fn CreateSharedHandle(
        &self,
        _pobject: windows_core::Ref<ID3D12DeviceChild>,
        _pattributes: *const Security::SECURITY_ATTRIBUTES,
        _access: u32,
        _name: &windows_core::PCWSTR,
    ) -> windows_core::Result<Foundation::HANDLE> {
        stub!("ID3D12Device::CreateSharedHandle")
    }
    fn OpenSharedHandle(
        &self,
        _nthandle: Foundation::HANDLE,
        _riid: *const windows_core::GUID,
        _ppvobj: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device::OpenSharedHandle")
    }
    fn OpenSharedHandleByName(
        &self,
        _name: &windows_core::PCWSTR,
        _access: u32,
    ) -> windows_core::Result<Foundation::HANDLE> {
        stub!("ID3D12Device::OpenSharedHandleByName")
    }
    fn MakeResident(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
    ) -> windows_core::Result<()> {
        self.make_resident(numobjects, ppobjects)
    }
    fn Evict(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
    ) -> windows_core::Result<()> {
        self.evict(numobjects, ppobjects)
    }
    fn CreateFence(
        &self,
        initialvalue: u64,
        flags: D3D12_FENCE_FLAGS,
        riid: *const windows_core::GUID,
        ppfence: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_fence(initialvalue, flags, riid, ppfence)
    }
    fn GetDeviceRemovedReason(&self) -> windows_core::Result<()> {
        self.get_device_removed_reason()
    }
    fn GetCopyableFootprints(
        &self,
        presourcedesc: *const D3D12_RESOURCE_DESC,
        firstsubresource: u32,
        numsubresources: u32,
        baseoffset: u64,
        playouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        pnumrows: *mut u32,
        prowsizeinbytes: *mut u64,
        ptotalbytes: *mut u64,
    ) {
        self.get_copyable_footprints(
            presourcedesc,
            firstsubresource,
            numsubresources,
            baseoffset,
            playouts,
            pnumrows,
            prowsizeinbytes,
            ptotalbytes,
        )
    }
    fn CreateQueryHeap(
        &self,
        pdesc: *const D3D12_QUERY_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_query_heap(pdesc, riid, ppvheap)
    }
    fn SetStablePowerState(&self, _enable: windows_core::BOOL) -> windows_core::Result<()> {
        stub!("ID3D12Device::SetStablePowerState")
    }
    fn CreateCommandSignature(
        &self,
        pdesc: *const D3D12_COMMAND_SIGNATURE_DESC,
        prootsignature: windows_core::Ref<ID3D12RootSignature>,
        riid: *const windows_core::GUID,
        ppvcommandsignature: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_signature(pdesc, prootsignature, riid, ppvcommandsignature)
    }
    fn GetResourceTiling(
        &self,
        _ptiledresource: windows_core::Ref<ID3D12Resource>,
        _pnumtilesforentireresource: *mut u32,
        _ppackedmipdesc: *mut D3D12_PACKED_MIP_INFO,
        _pstandardtileshapefornonpackedmips: *mut D3D12_TILE_SHAPE,
        _pnumsubresourcetilings: *mut u32,
        _firstsubresourcetilingtoget: u32,
        _psubresourcetilingsfornonpackedmips: *mut D3D12_SUBRESOURCE_TILING,
    ) {
        stub!("ID3D12Device::GetResourceTiling")
    }
    fn GetAdapterLuid(&self) -> Foundation::LUID {
        self.get_adapter_luid()
    }
}

impl ID3D12Device1_Impl for Device_Impl {
    fn CreatePipelineLibrary(
        &self,
        _plibraryblob: *const core::ffi::c_void,
        _bloblength: usize,
        _riid: *const windows_core::GUID,
        _pppipelinelibrary: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device1::CreatePipelineLibrary")
    }
    fn SetEventOnMultipleFenceCompletion(
        &self,
        _ppfences: *const Option<ID3D12Fence>,
        _pfencevalues: *const u64,
        _numfences: u32,
        _flags: D3D12_MULTIPLE_FENCE_WAIT_FLAGS,
        _hevent: Foundation::HANDLE,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device1::SetEventOnMultipleFenceCompletion")
    }
    fn SetResidencyPriority(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
        ppriorities: *const D3D12_RESIDENCY_PRIORITY,
    ) -> windows_core::Result<()> {
        self.set_residency_priority(numobjects, ppobjects, ppriorities)
    }
}

impl ID3D12Device2_Impl for Device_Impl {
    fn CreatePipelineState(
        &self,
        pdesc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_pipeline_state(pdesc, riid, pppipelinestate)
    }
}

impl ID3D12Device3_Impl for Device_Impl {
    fn OpenExistingHeapFromAddress(
        &self,
        _paddress: *const core::ffi::c_void,
        _riid: *const windows_core::GUID,
        _ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device3::OpenExistingHeapFromAddress")
    }
    fn OpenExistingHeapFromFileMapping(
        &self,
        _hfilemapping: Foundation::HANDLE,
        _riid: *const windows_core::GUID,
        _ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device3::OpenExistingHeapFromFileMapping")
    }
    fn EnqueueMakeResident(
        &self,
        _flags: D3D12_RESIDENCY_FLAGS,
        _numobjects: u32,
        _ppobjects: *const Option<ID3D12Pageable>,
        _pfencetosignal: windows_core::Ref<ID3D12Fence>,
        _fencevaluetosignal: u64,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device3::EnqueueMakeResident")
    }
}

impl ID3D12Device4_Impl for Device_Impl {
    fn CreateCommandList1(
        &self,
        nodemask: u32,
        kind: D3D12_COMMAND_LIST_TYPE,
        flags: D3D12_COMMAND_LIST_FLAGS,
        riid: *const windows_core::GUID,
        ppcommandlist: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_list1(nodemask, kind, flags, riid, ppcommandlist)
    }
    fn CreateProtectedResourceSession(
        &self,
        _pdesc: *const D3D12_PROTECTED_RESOURCE_SESSION_DESC,
        _riid: *const windows_core::GUID,
        _ppsession: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device4::CreateProtectedResourceSession")
    }
    fn CreateCommittedResource1(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialresourcestate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        riidresource: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_committed_resource1(
            pheapproperties,
            heapflags,
            pdesc,
            initialresourcestate,
            poptimizedclearvalue,
            pprotectedsession,
            riidresource,
            ppvresource,
        )
    }
    fn CreateHeap1(
        &self,
        pdesc: *const D3D12_HEAP_DESC,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_heap1(pdesc, pprotectedsession, riid, ppvheap)
    }
    fn CreateReservedResource1(
        &self,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_reserved_resource1(
            pdesc,
            initialstate,
            poptimizedclearvalue,
            pprotectedsession,
            riid,
            ppvresource,
        )
    }
    fn GetResourceAllocationInfo1(
        &self,
        visiblemask: u32,
        numresourcedescs: u32,
        presourcedescs: *const D3D12_RESOURCE_DESC,
        presourceallocationinfo1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        self.get_resource_allocation_info1(
            visiblemask,
            numresourcedescs,
            presourcedescs,
            presourceallocationinfo1,
        )
    }
}

impl ID3D12Device5_Impl for Device_Impl {
    fn CreateLifetimeTracker(
        &self,
        _powner: windows_core::Ref<ID3D12LifetimeOwner>,
        _riid: *const windows_core::GUID,
        _ppvtracker: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device5::CreateLifetimeTracker")
    }
    fn RemoveDevice(&self) {
        stub!("ID3D12Device5::RemoveDevice")
    }
    fn EnumerateMetaCommands(
        &self,
        _pnummetacommands: *mut u32,
        _pdescs: *mut D3D12_META_COMMAND_DESC,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device5::EnumerateMetaCommands")
    }
    fn EnumerateMetaCommandParameters(
        &self,
        _commandid: *const windows_core::GUID,
        _stage: D3D12_META_COMMAND_PARAMETER_STAGE,
        _ptotalstructuresizeinbytes: *mut u32,
        _pparametercount: *mut u32,
        _pparameterdescs: *mut D3D12_META_COMMAND_PARAMETER_DESC,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device5::EnumerateMetaCommandParameters")
    }
    fn CreateMetaCommand(
        &self,
        _commandid: *const windows_core::GUID,
        _nodemask: u32,
        _pcreationparametersdata: *const core::ffi::c_void,
        _creationparametersdatasizeinbytes: usize,
        _riid: *const windows_core::GUID,
        _ppmetacommand: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device5::CreateMetaCommand")
    }
    fn CreateStateObject(
        &self,
        _pdesc: *const D3D12_STATE_OBJECT_DESC,
        _riid: *const windows_core::GUID,
        _ppstateobject: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device5::CreateStateObject")
    }
    fn GetRaytracingAccelerationStructurePrebuildInfo(
        &self,
        pdesc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
        pinfo: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    ) {
        crate::d3d12::raytracing::prebuild(self, pdesc, pinfo)
    }
    fn CheckDriverMatchingIdentifier(
        &self,
        _serializeddatatype: D3D12_SERIALIZED_DATA_TYPE,
        _pidentifiertocheck: *const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER,
    ) -> D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS {
        stub!("ID3D12Device5::CheckDriverMatchingIdentifier")
    }
}

impl ID3D12Device6_Impl for Device_Impl {
    fn SetBackgroundProcessingMode(
        &self,
        _mode: D3D12_BACKGROUND_PROCESSING_MODE,
        _measurementsaction: D3D12_MEASUREMENTS_ACTION,
        _heventtosignaluponcompletion: Foundation::HANDLE,
        _pbfurthermeasurementsdesired: *mut windows_core::BOOL,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device6::SetBackgroundProcessingMode")
    }
}

impl ID3D12Device7_Impl for Device_Impl {
    fn AddToStateObject(
        &self,
        _paddition: *const D3D12_STATE_OBJECT_DESC,
        _pstateobjecttogrowfrom: windows_core::Ref<ID3D12StateObject>,
        _riid: *const windows_core::GUID,
        _ppnewstateobject: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device7::AddToStateObject")
    }
    fn CreateProtectedResourceSession1(
        &self,
        _pdesc: *const D3D12_PROTECTED_RESOURCE_SESSION_DESC1,
        _riid: *const windows_core::GUID,
        _ppsession: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device7::CreateProtectedResourceSession1")
    }
}

impl ID3D12Device8_Impl for Device_Impl {
    fn GetResourceAllocationInfo2(
        &self,
        visiblemask: u32,
        numresourcedescs: u32,
        presourcedescs: *const D3D12_RESOURCE_DESC1,
        presourceallocationinfo1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        self.get_resource_allocation_info2(
            visiblemask,
            numresourcedescs,
            presourcedescs,
            presourceallocationinfo1,
        )
    }
    fn CreateCommittedResource2(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initialresourcestate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        riidresource: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_committed_resource2(
            pheapproperties,
            heapflags,
            pdesc,
            initialresourcestate,
            poptimizedclearvalue,
            pprotectedsession,
            riidresource,
            ppvresource,
        )
    }
    fn CreatePlacedResource1(
        &self,
        pheap: windows_core::Ref<ID3D12Heap>,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_placed_resource1(
            pheap,
            heapoffset,
            pdesc,
            initialstate,
            poptimizedclearvalue,
            riid,
            ppvresource,
        )
    }
    fn CreateSamplerFeedbackUnorderedAccessView(
        &self,
        _ptargetedresource: windows_core::Ref<ID3D12Resource>,
        _pfeedbackresource: windows_core::Ref<ID3D12Resource>,
        _destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        stub!("ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView")
    }
    fn GetCopyableFootprints1(
        &self,
        presourcedesc: *const D3D12_RESOURCE_DESC1,
        firstsubresource: u32,
        numsubresources: u32,
        baseoffset: u64,
        playouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        pnumrows: *mut u32,
        prowsizeinbytes: *mut u64,
        ptotalbytes: *mut u64,
    ) {
        self.get_copyable_footprints1(
            presourcedesc,
            firstsubresource,
            numsubresources,
            baseoffset,
            playouts,
            pnumrows,
            prowsizeinbytes,
            ptotalbytes,
        )
    }
}

impl ID3D12Device9_Impl for Device_Impl {
    fn CreateShaderCacheSession(
        &self,
        _pdesc: *const D3D12_SHADER_CACHE_SESSION_DESC,
        _riid: *const windows_core::GUID,
        _ppvsession: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device9::CreateShaderCacheSession")
    }
    fn ShaderCacheControl(
        &self,
        _kinds: D3D12_SHADER_CACHE_KIND_FLAGS,
        _control: D3D12_SHADER_CACHE_CONTROL_FLAGS,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device9::ShaderCacheControl")
    }
    fn CreateCommandQueue1(
        &self,
        pdesc: *const D3D12_COMMAND_QUEUE_DESC,
        creatorid: *const windows_core::GUID,
        riid: *const windows_core::GUID,
        ppcommandqueue: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_command_queue1(pdesc, creatorid, riid, ppcommandqueue)
    }
}

impl ID3D12Device10_Impl for Device_Impl {
    fn CreateCommittedResource3(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initiallayout: D3D12_BARRIER_LAYOUT,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        numcastableformats: u32,
        pcastableformats: *const Dxgi::Common::DXGI_FORMAT,
        riidresource: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_committed_resource3(
            pheapproperties,
            heapflags,
            pdesc,
            initiallayout,
            poptimizedclearvalue,
            pprotectedsession,
            numcastableformats,
            pcastableformats,
            riidresource,
            ppvresource,
        )
    }
    fn CreatePlacedResource2(
        &self,
        pheap: windows_core::Ref<ID3D12Heap>,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initiallayout: D3D12_BARRIER_LAYOUT,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        numcastableformats: u32,
        pcastableformats: *const Dxgi::Common::DXGI_FORMAT,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_placed_resource2(
            pheap,
            heapoffset,
            pdesc,
            initiallayout,
            poptimizedclearvalue,
            numcastableformats,
            pcastableformats,
            riid,
            ppvresource,
        )
    }
    fn CreateReservedResource2(
        &self,
        pdesc: *const D3D12_RESOURCE_DESC,
        initiallayout: D3D12_BARRIER_LAYOUT,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        pprotectedsession: windows_core::Ref<ID3D12ProtectedResourceSession>,
        numcastableformats: u32,
        pcastableformats: *const Dxgi::Common::DXGI_FORMAT,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        self.create_reserved_resource2(
            pdesc,
            initiallayout,
            poptimizedclearvalue,
            pprotectedsession,
            numcastableformats,
            pcastableformats,
            riid,
            ppvresource,
        )
    }
}

impl ID3D12Device11_Impl for Device_Impl {
    fn CreateSampler2(
        &self,
        pdesc: *const D3D12_SAMPLER_DESC2,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        self.create_sampler_raw(pdesc, destdescriptor)
    }
}

impl ID3D12Device12_Impl for Device_Impl {
    fn GetResourceAllocationInfo3(
        &self,
        visiblemask: u32,
        numresourcedescs: u32,
        presourcedescs: *const D3D12_RESOURCE_DESC1,
        pnumcastableformats: *const u32,
        ppcastableformats: *const *const Dxgi::Common::DXGI_FORMAT,
        presourceallocationinfo1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        self.get_resource_allocation_info3(
            visiblemask,
            numresourcedescs,
            presourcedescs,
            pnumcastableformats,
            ppcastableformats,
            presourceallocationinfo1,
        )
    }
}

impl ID3D12Device13_Impl for Device_Impl {
    fn OpenExistingHeapFromAddress1(
        &self,
        _paddress: *const core::ffi::c_void,
        _size: usize,
        _riid: *const windows_core::GUID,
        _ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device13::OpenExistingHeapFromAddress1")
    }
}

impl ID3D12Device14_Impl for Device_Impl {
    fn CreateRootSignatureFromSubobjectInLibrary(
        &self,
        _nodemask: u32,
        _plibraryblob: *const core::ffi::c_void,
        _bloblengthinbytes: usize,
        _subobjectname: &windows_core::PCWSTR,
        _riid: *const windows_core::GUID,
        _ppvrootsignature: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub!("ID3D12Device14::CreateRootSignatureFromSubobjectInLibrary")
    }
}
