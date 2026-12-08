//! Ray-tracing acceleration structures: D3D12's structures, which are bytes
//! at a GPU address, on Vulkan's structure objects.
//!
//! **Addresses.** D3D12 has no structure object: a build names the address
//! it writes, a top level's instances name their bottom levels by address
//! in memory the title writes (`D3D12_RAYTRACING_INSTANCE_DESC`), copies
//! and post-build information name addresses, and a shader is handed an
//! address (a root shader-resource view) or a view made from one. Vulkan
//! builds into a `VkAccelerationStructureKHR` made on a range of a buffer,
//! and instances, shaders (`OpConvertUToAccelerationStructureKHR`) and
//! descriptors name a structure by the address
//! `vkGetAccelerationStructureDeviceAddressKHR` gives, which the
//! specification does not promise to be the buffer's: it promises only that
//! structures of type `GENERIC` on one buffer lie as far apart as their
//! offsets do. So this host relies on the identity the drivers have, as
//! vkd3d-proton does (its `vkd3d_create_acceleration_structure_view` makes
//! every structure `GENERIC` and checks the same identity), and checks it
//! rather than assumes it: once when the device is made ([`Raytracing::new`]
//! makes two structures on a buffer and compares; where they differ, ray
//! tracing is not offered at all) and on every structure made since. Where
//! it holds, a D3D12 address *is* the Vulkan structure's address, so the
//! title's instance arrays, root views and heap views need no translation.
//! Where it did not, every top-level build would need its instances
//! rewritten on the card first (a pass that looks each bottom level's
//! address up in a table of the structures alive, one more dispatch, a
//! table upload and a barrier per build, with the table kept current at
//! every build and release), and every root view translated when it is
//! bound; that is not built, the tier is answered not supported instead.
//!
//! **Objects.** A structure object is a range of a buffer. Objects are made
//! where D3D12 names an address ([`Raytracing::place`]): a build makes one
//! of the size Vulkan says the build needs (`vkGetAccelerationStructureBuildSizesKHR`,
//! the size the prebuild answered), a clone one of its source's size, a
//! compaction one of its source's size where the buffer has room (the
//! compacted size is known only to the card), and a view one that reaches
//! the buffer's end where none lies at its address yet (a view may be made
//! before the build, and `vkGetDescriptorEXT` wants an object there,
//! VUID-VkDescriptorGetInfoEXT-type-08028). An object of the size wanted
//! is used again; each address has a *current* object, the last one a
//! build or copy wrote, which updates, copies and post-build information
//! read. Objects stay until their buffer goes: a list recorded and not yet
//! submitted may name an object that a later build at the same address
//! replaced, and nothing would keep it alive otherwise. They are destroyed
//! with the buffer (`Resource`'s drop, under the deferred-destruction rule
//! of [`crate::d3d12::core`]), before it. A buffer keeps an object for each
//! address and size it was used at, a few hundred bytes of the driver's
//! each.
//!
//! **Reserved buffers.** Vulkan forbids a structure on a buffer made with
//! `VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT` (VUID-VkAccelerationStructureCreateInfoKHR-buffer-03615),
//! which is what a reserved buffer is here (pages bound or not, as D3D12's
//! tiles). A buffer that is to hold structures says so when it is made: in
//! the `RAYTRACING_ACCELERATION_STRUCTURE` state (D3D12 makes such buffers
//! in that state and they never leave it), or with
//! `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`. Such a reserved
//! buffer is made with sparse binding and aliasing but not residency
//! ([`Raytracing::reserved_buffer`]), and Vulkan wants a buffer without
//! residency bound whole before it is used, so every page of it is bound
//! to one tile of memory of the device's, the *filler*, until a tile
//! mapping puts a heap's tile there; a mapping to NULL puts the filler back
//! (`crate::d3d12::queue`). D3D12 says reading or writing a NULL tile of a
//! structure buffer is undefined, so what the filler holds matters to no
//! correct title. The binding when the buffer is made is waited for on the
//! CPU: the buffer is whole before any queue uses it. A tile mapping does
//! not touch the structure objects on the buffer: an object is a range of
//! the buffer, not of its memory, and stays valid; what a remapped tile
//! held is lost as D3D12 says ("mapping a tile into or out of an
//! acceleration structure invalidates that tile's contents"), and the title
//! builds there again before it traces.
//!
//! **Post-build information** (`COMPACTED_SIZE`) is a query of the
//! structure (`vkCmdWriteAccelerationStructuresPropertiesKHR`) copied into
//! the buffer D3D12 names (`vkCmdCopyQueryPoolResults`), in query pools the
//! command allocator owns ([`Queries`]), used again after its reset. The
//! copy is a transfer, a stage D3D12's barriers on the build do not name:
//! it waits for all earlier work and all later work waits for it.
//! `CURRENT_SIZE` and `SERIALIZATION` need `VK_KHR_ray_tracing_maintenance1`
//! (the device is not made with it) and `TOOLS_VISUALIZATION` has no Vulkan
//! counterpart: refused by name. Copies other than `CLONE` and `COMPACT`
//! are refused by name; `larp-gpu` uses neither those nor state objects and
//! `DispatchRays` (inline ray queries only), which stay unimplemented.
//!
//! **Barriers.** A structure buffer never leaves its state; D3D12's barriers
//! on it are unordered-access barriers, which are barriers from all work to
//! all work here ([`crate::d3d12::list`]), and enhanced barriers name the
//! build stage ([`crate::d3d12::list::stages`]) with all memory accesses,
//! which cover a structure's reads and writes. Inputs (vertices, indices,
//! transforms, instances, AABBs) are read by address, as D3D12 reads them:
//! every buffer here may be a build input and scratch
//! ([`Core::buffer_info`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use ash::vk;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::HRESULT;

use crate::d3d12::core::Core;
use crate::d3d12::draw::End;
use crate::d3d12::list::{List, Pool};
use crate::d3d12::memory::{Kind, Memory};
use crate::d3d12::query::addresses;
use crate::d3d12::resource::TILE;

/// D3D12's alignment of a structure's address
/// (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`), which is
/// Vulkan's of a structure's offset too (VUID-VkAccelerationStructureCreateInfoKHR-offset-03734)
/// and of the scratch D3D12 asks for.
pub const ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

/// Queries in one pool of an allocator's [`Queries`].
const POOL_QUERIES: u32 = 256;

/// One structure object on a buffer.
#[derive(Clone, Copy, Debug)]
struct Placed {
    raw: vk::AccelerationStructureKHR,
    size: u64,
}

/// The objects of each buffer, by offset: shared with the core's watcher,
/// whose report of a lost device says what structure a root address's
/// buffer holds ([`holding`]).
type Sites = Mutex<HashMap<vk::Buffer, BTreeMap<u64, Site>>>;

/// The objects at one offset of a buffer, and which is current.
#[derive(Default)]
struct Site {
    placed: Vec<Placed>,
    current: Option<usize>,
    /// The level the last build or copy there wrote: top (`true`) or
    /// bottom; `None` before one (for a device-loss report).
    top: Option<bool>,
}

/// What [`Raytracing::place`] wants of the object at an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// This size exactly (a build's, a clone's).
    Exactly(u64),
    /// This size, or as much as the buffer holds past the address where
    /// that is less (a compaction's destination).
    UpTo(u64),
    /// The current object, else any, else one to the buffer's end (a view).
    Any,
}

/// A structure object found or made at an address.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub raw: vk::AccelerationStructureKHR,
    pub size: u64,
    /// The buffer and the offset in it.
    pub buffer: vk::Buffer,
    pub offset: u64,
}

/// The objects a buffer had, to destroy with it.
pub struct Retired {
    ext: ash::khr::acceleration_structure::Device,
    raws: Vec<vk::AccelerationStructureKHR>,
}

impl Retired {
    /// Destroys them: the caller runs it once nothing submitted uses them.
    pub fn destroy(self) {
        for raw in self.raws {
            // SAFETY: nothing submitted uses it (the caller's rule); made
            // by this loader's device.
            unsafe { self.ext.destroy_acceleration_structure(raw, None) };
        }
    }
}

/// The device's ray tracing: present where the device has acceleration
/// structures and ray queries, descriptor buffers (views of structures in
/// the heap), and the address identity the module's notes need.
pub struct Raytracing {
    core: Arc<Core>,
    ext: ash::khr::acceleration_structure::Device,
    /// `minAccelerationStructureScratchOffsetAlignment`.
    scratch_align: u64,
    /// The vertex formats the device builds from, as D3D12 names them.
    vertex: Vec<(DXGI_FORMAT, vk::Format)>,
    /// The objects of each buffer, by offset.
    sites: Arc<Sites>,
    /// The tile every unmapped page of a reserved structure buffer is
    /// bound to, made with the first such buffer.
    filler: Mutex<Option<Memory>>,
}

/// D3D12's vertex formats for triangle geometry (tier 1.0's and 1.1's) as
/// Vulkan's. D3D12's four-component formats have their fourth component
/// ignored, as Vulkan's do ("the W component is ignored"); DXGI's
/// `R10G10B10A2` has red in the low bits, Vulkan's `A2B10G10R10_PACK32`.
pub fn vertex_format(f: DXGI_FORMAT) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match f {
        DXGI_FORMAT_R32G32_FLOAT => F::R32G32_SFLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT => F::R32G32B32_SFLOAT,
        DXGI_FORMAT_R16G16_FLOAT => F::R16G16_SFLOAT,
        DXGI_FORMAT_R16G16B16A16_FLOAT => F::R16G16B16A16_SFLOAT,
        DXGI_FORMAT_R16G16_SNORM => F::R16G16_SNORM,
        DXGI_FORMAT_R16G16B16A16_SNORM => F::R16G16B16A16_SNORM,
        DXGI_FORMAT_R16G16B16A16_UNORM => F::R16G16B16A16_UNORM,
        DXGI_FORMAT_R16G16_UNORM => F::R16G16_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM => F::A2B10G10R10_UNORM_PACK32,
        DXGI_FORMAT_R8G8B8A8_UNORM => F::R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8_UNORM => F::R8G8_UNORM,
        DXGI_FORMAT_R8G8B8A8_SNORM => F::R8G8B8A8_SNORM,
        DXGI_FORMAT_R8G8_SNORM => F::R8G8_SNORM,
        _ => return None,
    })
}

/// D3D12's build flags as Vulkan's: the same bits (`ALLOW_UPDATE` 1,
/// `ALLOW_COMPACTION` 2, `PREFER_FAST_TRACE` 4, `PREFER_FAST_BUILD` 8,
/// `MINIMIZE_MEMORY` 16 as `LOW_MEMORY`), but `PERFORM_UPDATE`, which is
/// Vulkan's build mode, not a flag (an update's flags must be its source's,
/// VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03759).
pub fn build_flags(
    f: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
) -> vk::BuildAccelerationStructureFlagsKHR {
    use vk::BuildAccelerationStructureFlagsKHR as B;
    let mut out = B::empty();
    for (d, v) in [
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
            B::ALLOW_UPDATE,
        ),
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
            B::ALLOW_COMPACTION,
        ),
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            B::PREFER_FAST_TRACE,
        ),
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            B::PREFER_FAST_BUILD,
        ),
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
            B::LOW_MEMORY,
        ),
    ] {
        if f.0 & d.0 != 0 {
            out |= v;
        }
    }
    out
}

/// D3D12's geometry flags as Vulkan's: the same bits (`OPAQUE` 1,
/// `NO_DUPLICATE_ANYHIT_INVOCATION` 2). Instance flags need nothing: D3D12's
/// instance description is Vulkan's `VkAccelerationStructureInstanceKHR`
/// byte for byte, flags included (cull disable 1, front counter-clockwise 2
/// as Vulkan's flip facing, force opaque 4, force non-opaque 8; both call a
/// triangle front-facing whose vertices appear clockwise from the ray's
/// origin by default).
pub fn geometry_flags(f: D3D12_RAYTRACING_GEOMETRY_FLAGS) -> vk::GeometryFlagsKHR {
    vk::GeometryFlagsKHR::from_raw((f.0 & 3) as u32)
}

/// The sizes D3D12's prebuild answers from Vulkan's: a structure's size
/// on [`ALIGN`] (so that structures laid end to end stay aligned), scratch
/// sizes on it too plus what Vulkan's scratch alignment asks beyond
/// D3D12's, which a build takes off the front of the scratch it is given.
pub fn prebuild_sizes(
    sizes: &vk::AccelerationStructureBuildSizesInfoKHR<'_>,
    scratch_align: u64,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
    let pad = scratch_align.saturating_sub(ALIGN);
    let scratch = |s: u64| s.next_multiple_of(ALIGN) + pad;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        ResultDataMaxSizeInBytes: sizes.acceleration_structure_size.next_multiple_of(ALIGN),
        ScratchDataSizeInBytes: scratch(sizes.build_scratch_size),
        UpdateScratchDataSizeInBytes: scratch(sizes.update_scratch_size),
    }
}

/// D3D12's build inputs as Vulkan's.
pub struct Inputs {
    pub ty: vk::AccelerationStructureTypeKHR,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub update: bool,
    pub geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    pub ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
}

impl Inputs {
    /// The primitive counts, one a geometry.
    pub fn counts(&self) -> Vec<u32> {
        self.ranges.iter().map(|r| r.primitive_count).collect()
    }

    /// The build's description: geometries, flags and mode; the caller
    /// adds the structures and scratch.
    pub fn info(&self) -> vk::AccelerationStructureBuildGeometryInfoKHR<'_> {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(self.ty)
            .flags(self.flags)
            .mode(if self.update {
                vk::BuildAccelerationStructureModeKHR::UPDATE
            } else {
                vk::BuildAccelerationStructureModeKHR::BUILD
            })
            .geometries(&self.geometries)
    }
}

/// One D3D12 geometry description as Vulkan's, and its primitives.
fn geometry(
    g: &D3D12_RAYTRACING_GEOMETRY_DESC,
    vertex: &[(DXGI_FORMAT, vk::Format)],
) -> Result<(vk::AccelerationStructureGeometryKHR<'static>, u32), String> {
    let flags = geometry_flags(g.Flags);
    match g.Type {
        D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES => {
            // SAFETY: the member the type names.
            let t = unsafe { g.Anonymous.Triangles };
            let format = vertex
                .iter()
                .find(|(d, _)| *d == t.VertexFormat)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("vertex format {}", t.VertexFormat.0))?;
            let (index_type, primitives) = match t.IndexFormat {
                DXGI_FORMAT_UNKNOWN => (vk::IndexType::NONE_KHR, t.VertexCount / 3),
                DXGI_FORMAT_R16_UINT => (vk::IndexType::UINT16, t.IndexCount / 3),
                DXGI_FORMAT_R32_UINT => (vk::IndexType::UINT32, t.IndexCount / 3),
                f => return Err(format!("index format {}", f.0)),
            };
            // The prebuild reads only whether the transform is there
            // (vkGetAccelerationStructureBuildSizesKHR: "the hostAddress
            // member of ...::transformData will be examined to check if it
            // is NULL"); the union's two members are one 64-bit word.
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.VertexBuffer.StartAddress,
                })
                .vertex_stride(t.VertexBuffer.StrideInBytes)
                .max_vertex(t.VertexCount.saturating_sub(1))
                .index_type(index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.IndexBuffer,
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.Transform3x4,
                });
            Ok((
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                    .flags(flags),
                primitives,
            ))
        }
        D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS => {
            // SAFETY: the member the type names.
            let a = unsafe { g.Anonymous.AABBs };
            let count = u32::try_from(a.AABBCount).map_err(|_| "too many AABBs".to_owned())?;
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: a.AABBs.StartAddress,
                })
                .stride(a.AABBs.StrideInBytes);
            Ok((
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
                    .flags(flags),
                count,
            ))
        }
        t => Err(format!("geometry type {}", t.0)),
    }
}

/// D3D12's build inputs as Vulkan's; `Err` for what Vulkan does not build
/// (a vertex or index format, a geometry type).
pub fn inputs(
    i: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    vertex: &[(DXGI_FORMAT, vk::Format)],
) -> Result<Inputs, String> {
    let update =
        i.Flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 != 0;
    let flags = build_flags(i.Flags);
    let pointers = match i.DescsLayout {
        D3D12_ELEMENTS_LAYOUT_ARRAY => false,
        D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS => true,
        l => return Err(format!("descriptions' layout {}", l.0)),
    };
    let range = |count: u32| vk::AccelerationStructureBuildRangeInfoKHR {
        primitive_count: count,
        ..Default::default()
    };
    match i.Type {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL => {
            // SAFETY: the member the type names.
            let at = unsafe { i.Anonymous.InstanceDescs };
            // D3D12's instance array (or array of addresses of instances)
            // is Vulkan's: the same 64 bytes an instance, read by address.
            let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(pointers)
                .data(vk::DeviceOrHostAddressConstKHR { device_address: at });
            Ok(Inputs {
                ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                flags,
                update,
                geometries: vec![
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { instances }),
                ],
                ranges: vec![range(i.NumDescs)],
            })
        }
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL => {
            let n = i.NumDescs as usize;
            let mut geometries = Vec::with_capacity(n);
            let mut ranges = Vec::with_capacity(n);
            for k in 0..n {
                // SAFETY: the member the layout names, holding `NumDescs`
                // descriptions (or pointers to them), the caller's to give.
                let g = unsafe {
                    if pointers {
                        &**i.Anonymous.ppGeometryDescs.add(k)
                    } else {
                        &*i.Anonymous.pGeometryDescs.add(k)
                    }
                };
                let (geometry, count) = geometry(g, vertex)?;
                geometries.push(geometry);
                ranges.push(range(count));
            }
            Ok(Inputs {
                ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                flags,
                update,
                geometries,
                ranges,
            })
        }
        t => Err(format!("structure type {}", t.0)),
    }
}

impl Raytracing {
    /// The device's ray tracing, `None` where it is not offered (said why).
    pub fn new(core: &Arc<Core>) -> Option<Self> {
        let caps = core.vk.caps();
        if !(caps.acceleration_structure && caps.ray_query) {
            tracing::info!(
                "d3d12 on vulkan: no ray tracing (the device has no acceleration structures or ray queries)"
            );
            return None;
        }
        if core.engine.heaps().mode != crate::pipeline::DescriptorMode::Buffer {
            tracing::warn!(
                "d3d12 on vulkan: no ray tracing: views of structures are written only with descriptor buffers"
            );
            return None;
        }
        let instance = core.vk.instance().raw();
        let physical = core.vk.adapter.physical;
        let ext = ash::khr::acceleration_structure::Device::new(instance, core.vk.raw());
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        // SAFETY: the physical device came from this instance.
        unsafe { instance.get_physical_device_properties2(physical, &mut all) };
        let scratch_align = u64::from(props.min_acceleration_structure_scratch_offset_alignment)
            .max(1)
            .next_power_of_two();
        let vertex = [
            DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R32G32B32_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R16G16_SNORM,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            DXGI_FORMAT_R16G16_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_R8G8B8A8_SNORM,
            DXGI_FORMAT_R8G8_SNORM,
        ]
        .into_iter()
        .filter_map(|d| {
            let v = vertex_format(d)?;
            // SAFETY: as above.
            let p = unsafe { instance.get_physical_device_format_properties(physical, v) };
            p.buffer_features
                .contains(vk::FormatFeatureFlags::ACCELERATION_STRUCTURE_VERTEX_BUFFER_KHR)
                .then_some((d, v))
        })
        .collect::<Vec<_>>();
        let rt = Self {
            core: core.clone(),
            ext,
            scratch_align,
            vertex,
            sites: Arc::default(),
            filler: Mutex::default(),
        };
        {
            let (vk, sites) = (core.vk.clone(), rt.sites.clone());
            core.watch_structures(Box::new(move |a| holding(&vk, &sites, a)));
        }
        match rt.identity() {
            Ok(()) => {
                tracing::info!(
                    scratch_align,
                    vertex_formats = rt.vertex.len(),
                    "d3d12 on vulkan: ray tracing (a structure's address is its buffer's)"
                );
                Some(rt)
            }
            Err(why) => {
                tracing::warn!(
                    why,
                    "d3d12 on vulkan: no ray tracing: a structure's address is not its buffer's"
                );
                None
            }
        }
    }

    /// Whether `GENERIC` structures on a buffer have the buffer's address
    /// plus their offset (the module's notes): two of them, on a buffer of
    /// the device's own, compared.
    fn identity(&self) -> Result<(), String> {
        let core = &self.core;
        let device = core.vk.raw();
        let (buffer, needs) = core
            .make_buffer(TILE, false)
            .map_err(|e| format!("a buffer: {e}"))?;
        let memory = match core.allocate(needs.size, Kind::Card, needs.memory_type_bits, false) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: just made, never used.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(format!("memory: {e}"));
            }
        };
        // SAFETY: memory of a type the buffer takes, at 0; nothing here is
        // submitted, and all of it is destroyed before returning.
        unsafe {
            let result = (|| {
                device
                    .bind_buffer_memory(buffer, memory.raw, 0)
                    .map_err(|e| format!("binding: {e}"))?;
                let base = device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                );
                for (offset, size) in [(0, ALIGN), (16 * ALIGN, 4 * ALIGN)] {
                    let raw = self
                        .create(buffer, base, offset, size)
                        .map_err(|e| format!("at {offset}: {e}"))?;
                    self.ext.destroy_acceleration_structure(raw, None);
                }
                Ok(())
            })();
            device.destroy_buffer(buffer, None);
            device.free_memory(memory.raw, None);
            result
        }
    }

    /// A `GENERIC` structure object of `size` bytes at `offset` of
    /// `buffer` (whose address is `base`), `Err` where it is not at
    /// `base + offset` (the module's notes) or cannot be made.
    fn create(
        &self,
        buffer: vk::Buffer,
        base: u64,
        offset: u64,
        size: u64,
    ) -> Result<vk::AccelerationStructureKHR, String> {
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer)
            .offset(offset)
            .size(size)
            .ty(vk::AccelerationStructureTypeKHR::GENERIC);
        // SAFETY: a live buffer made with structure storage usage and
        // without sparse residency; the range lies in it, its offset on
        // 256 bytes (the callers' checks).
        let raw = unsafe { self.ext.create_acceleration_structure(&info, None) }
            .map_err(|e| format!("vkCreateAccelerationStructureKHR: {e}"))?;
        let info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw);
        // SAFETY: a live structure on a buffer made for device addresses.
        let address = unsafe { self.ext.get_acceleration_structure_device_address(&info) };
        if address != base + offset {
            // SAFETY: just made, never used.
            unsafe { self.ext.destroy_acceleration_structure(raw, None) };
            return Err(format!(
                "the structure at {:#x} has the address {address:#x}",
                base + offset
            ));
        }
        self.core.vk.set_name(
            vk::ObjectType::ACCELERATION_STRUCTURE_KHR,
            vk::Handle::as_raw(raw),
            &format!("structure at {:#x}", base + offset),
        );
        Ok(raw)
    }

    /// The vertex formats the device builds from, as D3D12 names them.
    pub fn vertex_formats(&self) -> impl Iterator<Item = DXGI_FORMAT> + '_ {
        self.vertex.iter().map(|(d, _)| *d)
    }

    /// Vulkan's sizes of a build of `inputs`.
    fn sizes(&self, inputs: &Inputs) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        let info = inputs.info();
        // SAFETY: a description of live geometries; the call reads no
        // address but whether a transform is given.
        unsafe {
            self.ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &inputs.counts(),
                &mut sizes,
            )
        };
        sizes
    }

    /// `GetRaytracingAccelerationStructurePrebuildInfo`: Vulkan's sizes of
    /// the same build, as [`prebuild_sizes`] says; zeros (said once) for
    /// inputs Vulkan does not build.
    pub fn prebuild(
        &self,
        i: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    ) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        match inputs(i, &self.vertex) {
            Ok(inputs) => prebuild_sizes(&self.sizes(&inputs), self.scratch_align),
            Err(why) => {
                said_once("a prebuild of inputs Vulkan does not build: zeros", &why);
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default()
            }
        }
    }

    /// The object at `address`, made where none of `want` lies there
    /// (the module's notes). `Err` for an address in no buffer, off 256
    /// bytes, or with too little room.
    pub fn place(&self, address: u64, want: Want) -> Result<Found, String> {
        if address == 0 || !address.is_multiple_of(ALIGN) {
            return Err(format!("a structure at {address:#x}, off {ALIGN} bytes"));
        }
        let holding = addresses::holding(&self.core.vk, address);
        let mut sites = self.sites.lock().unwrap_or_else(|e| e.into_inner());
        // Buffers at one address alias (placed at one offset of a heap):
        // the one that has objects there already, else the first that has
        // room.
        let room = |&(_, _, end): &(vk::Buffer, u64, u64)| match want {
            Want::Exactly(size) => size <= end - address,
            _ => true,
        };
        let (buffer, start, end) = holding
            .iter()
            .copied()
            .filter(room)
            .max_by_key(|&(b, start, _)| {
                sites
                    .get(&b)
                    .is_some_and(|s| s.contains_key(&(address - start)))
            })
            .ok_or_else(|| match holding.is_empty() {
                true => format!("no buffer holds {address:#x}"),
                false => format!("no buffer at {address:#x} has room for {want:?}"),
            })?;
        let offset = address - start;
        let rest = end - address;
        let site = sites.entry(buffer).or_default().entry(offset).or_default();
        let found = |p: &Placed| Found {
            raw: p.raw,
            size: p.size,
            buffer,
            offset,
        };
        let size = match want {
            Want::Exactly(size) => size,
            Want::UpTo(size) => size.min(rest),
            Want::Any => {
                if let Some(p) = site.current.and_then(|i| site.placed.get(i)) {
                    return Ok(found(p));
                }
                if let Some(p) = site.placed.last() {
                    return Ok(found(p));
                }
                rest
            }
        };
        if size == 0 {
            return Err(format!("a structure of no bytes at {address:#x}"));
        }
        if let Some(p) = site.placed.iter().find(|p| p.size == size) {
            return Ok(found(p));
        }
        let raw = self.create(buffer, start, offset, size)?;
        site.placed.push(Placed { raw, size });
        Ok(found(site.placed.last().expect("just pushed")))
    }

    /// The current object at `address`: what the last build or copy there
    /// wrote.
    pub fn current(&self, address: u64) -> Option<Found> {
        let holding = addresses::holding(&self.core.vk, address);
        let sites = self.sites.lock().unwrap_or_else(|e| e.into_inner());
        holding.iter().find_map(|&(buffer, start, _)| {
            let offset = address - start;
            let site = sites.get(&buffer)?.get(&offset)?;
            let p = site.placed.get(site.current?)?;
            Some(Found {
                raw: p.raw,
                size: p.size,
                buffer,
                offset,
            })
        })
    }

    /// The structure the buffer at `address` holds ([`holding`]).
    pub fn holding(&self, address: u64) -> Option<crate::d3d12::crumbs::Structure> {
        holding(&self.core.vk, &self.sites, address)
    }

    /// The level the structure at `found` was built as, where known.
    fn level(&self, found: &Found) -> Option<bool> {
        let sites = self.sites.lock().unwrap_or_else(|e| e.into_inner());
        sites.get(&found.buffer)?.get(&found.offset)?.top
    }

    /// `found` is now what its address holds, of level `top`.
    fn written_as(&self, found: &Found, top: Option<bool>) {
        self.written(found);
        let mut sites = self.sites.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(site) = sites
            .get_mut(&found.buffer)
            .and_then(|s| s.get_mut(&found.offset))
        {
            site.top = top;
        }
    }

    /// `found` is now what its address holds.
    fn written(&self, found: &Found) {
        let mut sites = self.sites.lock().unwrap_or_else(|e| e.into_inner());
        let Some(site) = sites
            .get_mut(&found.buffer)
            .and_then(|s| s.get_mut(&found.offset))
        else {
            return;
        };
        site.current = site.placed.iter().position(|p| p.raw == found.raw);
    }

    /// The objects on `buffer`, which is let go: the caller destroys them
    /// with it, before it.
    pub fn forget(&self, buffer: vk::Buffer) -> Option<Retired> {
        let site = self
            .sites
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&buffer)?;
        Some(Retired {
            ext: self.ext.clone(),
            raws: site
                .into_values()
                .flat_map(|s| s.placed.into_iter().map(|p| p.raw))
                .collect(),
        })
    }

    /// The filler's memory, where a reserved structure buffer made it.
    pub fn filler(&self) -> Option<vk::DeviceMemory> {
        self.filler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|m| m.raw)
    }

    /// A reserved buffer of `size` bytes (whole tiles) that structures may
    /// lie in: sparse binding and aliasing without residency, every page
    /// bound to the filler before it returns (the module's notes).
    /// `E_INVALIDARG` where the device cannot: no aliasing, no queue that
    /// binds sparsely, pages that are not D3D12's tiles.
    pub fn reserved_buffer(&self, size: u64) -> Result<vk::Buffer, HRESULT> {
        let core = &self.core;
        let device = core.vk.raw();
        let caps = core.vk.caps();
        let slot = core
            .slots
            .iter()
            .position(|s| s.flags.contains(vk::QueueFlags::SPARSE_BINDING));
        let (true, true, Some(slot)) = (caps.sparse_binding, caps.sparse_residency_aliased, slot)
        else {
            said_once(
                "a reserved structure buffer refused",
                "the device has no sparse aliasing or no queue that binds sparsely",
            );
            return Err(E_INVALIDARG);
        };
        let mut families = Vec::new();
        let mut info = core.buffer_info(size, true, &mut families);
        info.flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_ALIASED;
        // SAFETY: a live device; the description is `buffer_info`'s with
        // residency taken off.
        let buffer = unsafe { device.create_buffer(&info, None) }.map_err(|r| core.failed(r))?;
        let fail = |e: HRESULT| {
            // SAFETY: made above, bound to nothing submitted.
            unsafe { device.destroy_buffer(buffer, None) };
            e
        };
        // SAFETY: the buffer was just made.
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        if needs.alignment == 0 || !TILE.is_multiple_of(needs.alignment) {
            said_once(
                "a reserved structure buffer refused",
                "its pages are not D3D12's 64 KiB tiles",
            );
            return Err(fail(E_INVALIDARG));
        }
        let filler = {
            let mut filler = self.filler.lock().unwrap_or_else(|e| e.into_inner());
            if filler
                .as_ref()
                .is_some_and(|m| needs.memory_type_bits & (1 << m.type_index) == 0)
            {
                said_once(
                    "a reserved structure buffer refused",
                    "its memory types differ from the filler's",
                );
                return Err(fail(E_INVALIDARG));
            }
            if filler.is_none() {
                *filler = Some(
                    core.allocate(TILE, Kind::Card, needs.memory_type_bits, false)
                        .map_err(fail)?
                        .tagged(crate::d3d12::memory::live::What::Structures),
                );
            }
            filler.as_ref().expect("made above").raw
        };
        let binds: Vec<vk::SparseMemoryBind> = (0..size.div_ceil(TILE))
            .map(|tile| {
                vk::SparseMemoryBind::default()
                    .resource_offset(tile * TILE)
                    .size(TILE)
                    .memory(filler)
            })
            .collect();
        let infos = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(buffer)
            .binds(&binds)];
        core.bind_sparse(slot, &infos).map_err(fail)?;
        let value = core.submitted(slot);
        let semaphores = [core.slots[slot].timeline];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the slot's live timeline. The buffer is not destroyed on
        // a failed wait: the binding may still be pending; it is let go
        // with the device.
        unsafe { device.wait_semaphores(&wait, u64::MAX) }.map_err(|r| core.failed(r))?;
        Ok(buffer)
    }
}

/// The structure the buffer at `address` holds, for a device-loss
/// report: the current one `address` lies in, else the first current
/// one of the buffer.
fn holding(
    vk: &crate::Device,
    sites: &Sites,
    address: u64,
) -> Option<crate::d3d12::crumbs::Structure> {
    let holding = addresses::holding(vk, address);
    let sites = sites.lock().unwrap_or_else(|e| e.into_inner());
    let mut first = None;
    for &(buffer, start, _) in &holding {
        let Some(by_offset) = sites.get(&buffer) else {
            continue;
        };
        for (&offset, site) in by_offset {
            let Some(p) = site.current.and_then(|i| site.placed.get(i)) else {
                continue;
            };
            let at = start + offset;
            let s = crate::d3d12::crumbs::Structure {
                address: at,
                size: p.size,
                top: site.top,
                inside: (at..at + p.size).contains(&address),
            };
            if s.inside {
                return Some(s);
            }
            first.get_or_insert(s);
        }
    }
    first
}

impl Drop for Raytracing {
    fn drop(&mut self) {
        let sites = std::mem::take(&mut *self.sites.lock().unwrap_or_else(|e| e.into_inner()));
        let raws: Vec<_> = sites
            .into_values()
            .flat_map(|s| s.into_values())
            .flat_map(|s| s.placed.into_iter().map(|p| p.raw))
            .collect();
        let retired = Retired {
            ext: self.ext.clone(),
            raws,
        };
        self.core.retire(move |_| retired.destroy());
        if let Some(filler) = self
            .filler
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            self.core.free(filler, ());
        }
    }
}

/// `n` items at `p`, none where `p` is null.
///
/// # Safety
/// `p` is null or points at `n` items that live as long as the slice.
unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        return &[];
    }
    // SAFETY: the caller's promise.
    unsafe { std::slice::from_raw_parts(p, n as usize) }
}

/// Says `what` and `why` at warning level, once per `what`.
fn said_once(what: &'static str, why: &str) {
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&what) {
        said.push(what);
        tracing::warn!(what, why, "d3d12 on vulkan: ray tracing (said once)");
    }
}

/// An allocator's query pools for post-build information: taken in turn
/// while lists record on it, used again after its reset (the title's word
/// that nothing recorded on it runs any more), destroyed with it.
#[derive(Default)]
pub struct Queries {
    pools: Vec<(vk::QueryPool, u32)>,
    current: usize,
    used: u32,
}

impl Queries {
    /// `n` queries of compacted sizes in one pool: the pool and the first.
    fn take(&mut self, core: &Core, n: u32) -> Result<(vk::QueryPool, u32), HRESULT> {
        loop {
            if let Some(&(pool, capacity)) = self.pools.get(self.current) {
                if self.used + n <= capacity {
                    let first = self.used;
                    self.used += n;
                    return Ok((pool, first));
                }
                if self.current + 1 < self.pools.len() {
                    self.current += 1;
                    self.used = 0;
                    continue;
                }
            }
            let capacity = n.max(POOL_QUERIES);
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                .query_count(capacity);
            // SAFETY: a live device with acceleration structures.
            let pool = unsafe { core.vk.raw().create_query_pool(&info, None) }
                .map_err(|r| core.failed(r))?;
            self.pools.push((pool, capacity));
            self.current = self.pools.len() - 1;
            self.used = 0;
        }
    }

    /// Starts the pools over: what used them has run.
    pub fn reset(&mut self) {
        self.current = 0;
        self.used = 0;
    }

    /// Destroys the pools once nothing submitted uses them.
    pub fn release(&mut self, core: &Core) {
        let pools: Vec<vk::QueryPool> = self.pools.drain(..).map(|(p, _)| p).collect();
        if pools.is_empty() {
            return;
        }
        core.retire(move |device| {
            for p in pools {
                // SAFETY: no submitted work uses it any more.
                unsafe { device.destroy_query_pool(p, None) };
            }
        });
    }
}

/// The device's ray tracing, failing the list (said once) where there is
/// none or the list copies only (D3D12 builds and copies structures on
/// direct and compute lists).
fn of<'a>(list: &'a List, what: &'static str) -> Option<&'a Raytracing> {
    if list.kind == D3D12_COMMAND_LIST_TYPE_COPY {
        said_once(what, "on a copy list");
        list.fail(E_INVALIDARG);
        return None;
    }
    match list.device.raytracing.as_ref() {
        Some(rt) => Some(rt),
        None => {
            said_once(what, "the device has no ray tracing");
            list.fail(E_FAIL);
            None
        }
    }
}

/// A memory barrier in `command`.
fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    // SAFETY: a command buffer recording (the caller's).
    unsafe {
        device.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&b))
    };
}

/// A build a list was asked for and has not written into its command
/// buffer yet ([`Builds`]).
struct Pending {
    inputs: Inputs,
    src: vk::AccelerationStructureKHR,
    dst: vk::AccelerationStructureKHR,
    scratch: u64,
    /// The bytes it writes (destination, scratch) and reads (an update's
    /// source), by address and length, for [`Builds::meets`].
    writes: [(u64, u64); 2],
    reads: Option<(u64, u64)>,
    /// Where its compacted size goes: buffer and offset, one per
    /// post-build description.
    posts: Vec<(vk::Buffer, u64)>,
}

/// The builds a list was asked for since its last command of another
/// kind, written into its command buffer together, as one
/// `vkCmdBuildAccelerationStructuresKHR` call, when the next command of
/// any other kind comes or the list closes ([`List::with_open`]).
///
/// D3D12 runs builds with no barrier between them as it likes, in any
/// order and overlapping, and its drivers build them as one batch; one
/// Vulkan call a build has each call run on its own, the card mostly idle
/// through the small builds' phases. Builds that D3D12 lets overlap are
/// those Vulkan lets share a call, but for one rule: no build's writes may
/// meet another's reads or writes (VUID-vkCmdBuildAccelerationStructuresKHR-
/// dstAccelerationStructure-03702 and on). D3D12 makes such builds a race,
/// a title's error; a build that meets one waiting starts a new call, so
/// that each call stays valid. The compacted sizes asked for with the
/// builds are written after them all, with one barrier before and one copy
/// of the query results a size, between the two barriers the copies need.
/// The batching of builds as vkd3d-proton does it.
#[derive(Default)]
pub(crate) struct Builds {
    pending: Vec<Pending>,
}

/// Whether two byte ranges (address, length) share a byte.
fn meet(a: (u64, u64), b: (u64, u64)) -> bool {
    a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

impl Builds {
    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Forgets the builds (a list reset).
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }

    /// Whether `p`'s writes meet any waiting build's reads or writes, or
    /// its reads any waiting build's writes. A top level reads the bottom
    /// levels its instances name, which only the card sees, and none of
    /// them may be built in its call
    /// (VUID-vkCmdBuildAccelerationStructuresKHR-dstAccelerationStructure-03706):
    /// so a build of another level than one waiting meets it.
    fn meets(&self, p: &Pending) -> bool {
        self.pending.iter().any(|q| {
            p.inputs.ty != q.inputs.ty
                || p.writes.iter().any(|&w| q.writes.iter().any(|&v| meet(w, v)) || q.reads.is_some_and(|r| meet(w, r)))
                || p.reads.is_some_and(|r| q.writes.iter().any(|&v| meet(r, v)))
        })
    }

    /// Writes the waiting builds into `command`, then their compacted
    /// sizes; `Err` where the queries for the sizes could not be had (the
    /// builds are written).
    pub(crate) fn flush(
        &mut self,
        rt: &Raytracing,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pool: &Pool,
    ) -> Result<(), HRESULT> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = pending
            .iter()
            .map(|p| {
                p.inputs
                    .info()
                    .src_acceleration_structure(p.src)
                    .dst_acceleration_structure(p.dst)
                    .scratch_data(vk::DeviceOrHostAddressKHR {
                        device_address: p.scratch,
                    })
            })
            .collect();
        let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
            pending.iter().map(|p| p.inputs.ranges.as_slice()).collect();
        // SAFETY: recording outside a rendering scope (the caller's); the
        // structures live (kept until their buffers go), no build's writes
        // meet another's reads or writes ([`Builds::meets`]), the inputs
        // and scratch the title's, by address, live until the list has run
        // (its promise to D3D12).
        unsafe { rt.ext.cmd_build_acceleration_structures(command, &infos, &ranges) };
        let posts: Vec<(vk::AccelerationStructureKHR, vk::Buffer, u64)> = pending
            .iter()
            .flat_map(|p| p.posts.iter().map(move |&(b, o)| (p.dst, b, o)))
            .collect();
        if posts.is_empty() {
            return Ok(());
        }
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        // The builds' results before their sizes are read (D3D12 writes
        // post-build information as part of the build).
        barrier(
            device,
            command,
            (S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_WRITE_KHR),
            (S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_READ_KHR),
        );
        let raws: Vec<_> = posts.iter().map(|p| p.0).collect();
        let places: Vec<_> = posts.iter().map(|p| (p.1, p.2)).collect();
        write_sizes(rt, device, command, pool, &raws, &places)
    }
}

/// Writes the compacted sizes of `raws`, built, each into its place
/// (buffer and offset, on 8 bytes) in `command`: one query a structure,
/// copied as one run where the places follow each other in one buffer.
fn write_sizes(
    rt: &Raytracing,
    device: &ash::Device,
    command: vk::CommandBuffer,
    pool: &Pool,
    raws: &[vk::AccelerationStructureKHR],
    places: &[(vk::Buffer, u64)],
) -> Result<(), HRESULT> {
    let n = raws.len() as u32;
    let (queries, first) = pool.rt.lock().unwrap_or_else(|e| e.into_inner()).take(&rt.core, n)?;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    // SAFETY: recording on a graphics or compute family (`of`); the pool is
    // the allocator's, kept until its reset; the structures are built (the
    // caller's barrier, or the title's after its build); the places lie in
    // live buffers, on 8 bytes.
    unsafe {
        device.cmd_reset_query_pool(command, queries, first, n);
        rt.ext.cmd_write_acceleration_structures_properties(
            command,
            raws,
            vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            queries,
            first,
        );
        // The copy is a transfer, which the title's barriers around its
        // build do not name: it waits for all earlier work, all later work
        // waits for it.
        barrier(device, command, (S::ALL_COMMANDS, A::MEMORY_WRITE), (S::COPY, A::TRANSFER_WRITE));
        for (start, len) in runs(places) {
            let (buffer, offset) = places[start];
            device.cmd_copy_query_pool_results(
                command,
                queries,
                first + start as u32,
                len as u32,
                buffer,
                offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        barrier(
            device,
            command,
            (S::COPY, A::TRANSFER_WRITE),
            (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
        );
    }
    Ok(())
}

/// Where `desc` has the compacted sizes of `n` structures written: the
/// buffer and offset of its destination. `None` (said once) for
/// information other than `COMPACTED_SIZE`; `Err` (logged) for a
/// destination in no buffer or off 8 bytes.
fn size_place(
    rt: &Raytracing,
    desc: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    n: usize,
) -> Result<Option<(vk::Buffer, u64)>, HRESULT> {
    if desc.InfoType != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE {
        said_once(
            "post-build information other than COMPACTED_SIZE refused",
            "CURRENT_SIZE and SERIALIZATION need VK_KHR_ray_tracing_maintenance1; TOOLS_VISUALIZATION has no Vulkan counterpart",
        );
        return Ok(None);
    }
    addresses::find(&rt.core.vk, desc.DestBuffer, 8 * n as u64)
        .filter(|_| desc.DestBuffer.is_multiple_of(8))
        .map(Some)
        .ok_or_else(|| {
            tracing::error!(at = desc.DestBuffer, "d3d12 on vulkan: post-build information to no buffer: dropped");
            E_INVALIDARG
        })
}

/// The runs of `places` that follow each other 8 bytes apart in one buffer,
/// as (first index, length).
fn runs(places: &[(vk::Buffer, u64)]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (k, &(buffer, offset)) in places.iter().enumerate() {
        match runs.last_mut() {
            Some((start, len)) if places[*start].0 == buffer && places[*start].1 + 8 * *len as u64 == offset => *len += 1,
            _ => runs.push((k, 1)),
        }
    }
    runs
}

impl List {
    /// `BuildRaytracingAccelerationStructure`.
    pub(crate) fn build_structure(
        &self,
        desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        post_count: u32,
        posts: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    ) {
        // SAFETY: the caller passes as many descriptions as it says.
        let posts = unsafe { slice(posts, post_count) };
        const WHAT: &str = "BuildRaytracingAccelerationStructure";
        let Some(rt) = of(self, WHAT) else { return };
        // SAFETY: the caller passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return self.fail(E_INVALIDARG);
        };
        let made = (|| {
            let inputs = inputs(&desc.Inputs, &rt.vertex)?;
            let sizes = rt.sizes(&inputs);
            let dst_at = desc.DestAccelerationStructureData;
            let (src, dst) = if inputs.update {
                let src_at = match desc.SourceAccelerationStructureData {
                    0 => dst_at,
                    a => a,
                };
                let src = rt
                    .current(src_at)
                    .ok_or_else(|| format!("an update of no structure at {src_at:#x}"))?;
                let dst = if src_at == dst_at {
                    src
                } else {
                    rt.place(dst_at, Want::Exactly(src.size))?
                };
                (Some(src), dst)
            } else {
                (
                    None,
                    rt.place(dst_at, Want::Exactly(sizes.acceleration_structure_size))?,
                )
            };
            let scratch = desc.ScratchAccelerationStructureData;
            if scratch == 0 {
                return Err("no scratch".to_owned());
            }
            let scratch = scratch.next_multiple_of(rt.scratch_align);
            let scratch_size = if inputs.update {
                sizes.update_scratch_size
            } else {
                sizes.build_scratch_size
            };
            let src_at = desc.SourceAccelerationStructureData;
            let reads = src
                .filter(|_| src_at != 0 && src_at != dst_at)
                .map(|s| (src_at, s.size));
            Ok(Pending {
                src: src.map_or(vk::AccelerationStructureKHR::null(), |s| s.raw),
                dst: dst.raw,
                scratch,
                writes: [(dst_at, dst.size), (scratch, scratch_size)],
                reads,
                posts: Vec::new(),
                inputs,
            })
            .map(|p| (p, dst))
        })();
        let (mut pending, dst) = match made {
            Ok(m) => m,
            Err(why) => {
                tracing::error!(why, "d3d12 on vulkan: a structure build dropped");
                return self.fail(E_INVALIDARG);
            }
        };
        // Where its compacted sizes go; a description naming no buffer
        // fails the list, the build stays.
        for post in posts {
            match size_place(rt, post, 1) {
                Ok(Some(place)) => pending.posts.push(place),
                Ok(None) => {}
                Err(e) => self.fail(e),
            }
        }
        let mut recorded = false;
        let mut failed = None;
        let top = desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        let dst_at = desc.DestAccelerationStructureData;
        self.record_build(|o, builds| {
            if let Some(r) = o.crumbs.as_mut() {
                r.build(dst_at);
            }
            // A build that meets one waiting goes in a call of its own,
            // after (see `Builds`).
            if builds.meets(&pending) {
                if let Err(e) = builds.flush(rt, o.device, o.command, o.pool) {
                    failed = Some(e);
                }
            }
            builds.pending.push(pending);
            recorded = true;
        });
        if let Some(e) = failed {
            tracing::error!(error = %e, "d3d12 on vulkan: post-build information dropped");
            self.fail(e);
        }
        if recorded {
            rt.written_as(&dst, Some(top));
        }
    }

    /// `EmitRaytracingAccelerationStructurePostbuildInfo`.
    pub(crate) fn emit_post_build(
        &self,
        desc: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
        count: u32,
        sources: *const u64,
    ) {
        // SAFETY: the caller passes as many addresses as it says.
        let sources = unsafe { slice(sources, count) };
        const WHAT: &str = "EmitRaytracingAccelerationStructurePostbuildInfo";
        let Some(rt) = of(self, WHAT) else { return };
        // SAFETY: the caller passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return self.fail(E_INVALIDARG);
        };
        let found: Option<Vec<Found>> = sources.iter().map(|&a| rt.current(a)).collect();
        let Some(found) = found else {
            tracing::error!("d3d12 on vulkan: post-build information of no structure: dropped");
            return self.fail(E_INVALIDARG);
        };
        self.post_build(rt, desc, &found);
    }

    /// Writes `desc`'s information of `structures` where it names.
    fn post_build(
        &self,
        rt: &Raytracing,
        desc: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
        structures: &[Found],
    ) {
        if structures.is_empty() {
            return;
        }
        let first = match size_place(rt, desc, structures.len()) {
            Ok(Some(place)) => place,
            Ok(None) => return,
            Err(e) => return self.fail(e),
        };
        let raws: Vec<_> = structures.iter().map(|s| s.raw).collect();
        let places: Vec<_> = (0..raws.len() as u64).map(|k| (first.0, first.1 + 8 * k)).collect();
        let mut failed = None;
        self.record(End::RayTracing, |device, command, pool: &Pool| {
            failed = write_sizes(rt, device, command, pool, &raws, &places).err();
        });
        if let Some(e) = failed {
            tracing::error!(error = %e, "d3d12 on vulkan: post-build information dropped");
            self.fail(e);
        }
    }

    /// `CopyRaytracingAccelerationStructure`: clones and compactions.
    pub(crate) fn copy_structure(
        &self,
        dst_at: u64,
        src_at: u64,
        mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
    ) {
        const WHAT: &str = "CopyRaytracingAccelerationStructure";
        let Some(rt) = of(self, WHAT) else { return };
        let vk_mode = match mode {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE => {
                vk::CopyAccelerationStructureModeKHR::CLONE
            }
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT => {
                vk::CopyAccelerationStructureModeKHR::COMPACT
            }
            _ => {
                said_once(
                    "a structure copy other than CLONE or COMPACT refused",
                    "serialization and tools' decoding are not carried",
                );
                return;
            }
        };
        let made = (|| {
            let src = rt
                .current(src_at)
                .ok_or_else(|| format!("a copy of no structure at {src_at:#x}"))?;
            let want = if vk_mode == vk::CopyAccelerationStructureModeKHR::CLONE {
                Want::Exactly(src.size)
            } else {
                Want::UpTo(src.size)
            };
            Ok::<_, String>((src, rt.place(dst_at, want)?))
        })();
        let (src, dst) = match made {
            Ok(m) => m,
            Err(why) => {
                tracing::error!(why, "d3d12 on vulkan: a structure copy dropped");
                return self.fail(E_INVALIDARG);
            }
        };
        let mut recorded = false;
        self.record(End::RayTracing, |_, command, _| {
            let info = vk::CopyAccelerationStructureInfoKHR::default()
                .src(src.raw)
                .dst(dst.raw)
                .mode(vk_mode);
            // SAFETY: recording; both structures live (kept with their
            // buffers), the source built.
            unsafe { rt.ext.cmd_copy_acceleration_structure(command, &info) };
            recorded = true;
        });
        if recorded {
            rt.written_as(&dst, rt.level(&src));
        }
    }
}

/// `CreateShaderResourceView` of a structure at `location`: a view of the
/// object there, made where there is none yet; a null view for 0.
pub fn view(
    device: &crate::d3d12::device::Device,
    location: u64,
) -> Result<crate::d3d12::view::Desc, String> {
    use crate::d3d12::view::Desc;
    if location == 0 {
        return Ok(Desc::Null(larp_bind::HeapKind::AccelerationStructure));
    }
    let rt = device
        .raytracing
        .as_ref()
        .ok_or("a structure view on a device without ray tracing")?;
    rt.place(location, Want::Any)?;
    Ok(Desc::Acceleration { address: location })
}

/// `GetRaytracingAccelerationStructurePrebuildInfo`: zeros where the
/// device has no ray tracing (said once).
pub(crate) fn prebuild(
    device: &crate::d3d12::device::Device,
    desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    info: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) {
    // SAFETY: the caller passes a description and a place for the answer,
    // or nulls.
    let (Some(desc), Some(info)) = (unsafe { desc.as_ref() }, unsafe { info.as_mut() }) else {
        return;
    };
    *info = match device.raytracing.as_ref() {
        Some(rt) => rt.prebuild(desc),
        None => {
            said_once(
                "GetRaytracingAccelerationStructurePrebuildInfo",
                "the device has no ray tracing",
            );
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default()
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A waiting build writing `dst` and `scratch` (address, length) and
    /// reading `src`.
    fn pending(dst: (u64, u64), scratch: (u64, u64), src: Option<(u64, u64)>) -> Pending {
        Pending {
            inputs: Inputs {
                ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
                update: src.is_some(),
                geometries: Vec::new(),
                ranges: Vec::new(),
            },
            src: vk::AccelerationStructureKHR::null(),
            dst: vk::AccelerationStructureKHR::null(),
            scratch: scratch.0,
            writes: [dst, scratch],
            reads: src,
            posts: Vec::new(),
        }
    }

    #[test]
    fn builds_share_a_call_unless_one_writes_what_another_reads_or_writes() {
        let mut b = Builds::default();
        b.pending.push(pending((0x1000, 0x100), (0x10_0000, 0x200), None));
        // Disjoint: shares the call (ranges that only touch do not meet).
        assert!(!b.meets(&pending((0x1100, 0x100), (0x10_0200, 0x200), None)));
        // Its destination in the waiting one's.
        assert!(b.meets(&pending((0x1080, 0x100), (0x20_0000, 0x200), None)));
        // Its scratch on the waiting one's.
        assert!(b.meets(&pending((0x2000, 0x100), (0x10_01F0, 0x200), None)));
        // An update reading what the waiting one writes.
        assert!(b.meets(&pending((0x3000, 0x100), (0x30_0000, 0x200), Some((0x1000, 0x100)))));
        // A build writing what a waiting update reads.
        let mut u = Builds::default();
        u.pending.push(pending((0x5000, 0x100), (0x50_0000, 0x100), Some((0x6000, 0x100))));
        assert!(u.meets(&pending((0x6000, 0x80), (0x60_0000, 0x100), None)));
        // An update in place reads nothing apart from what it writes.
        assert!(!u.meets(&pending((0x7000, 0x100), (0x70_0000, 0x100), None)));
        // Nothing of no bytes meets.
        assert!(!meet((0x1000, 0), (0x1000, 0x100)));
        // A top level shares no call with a bottom level, either way
        // round, whatever their bytes: its instances may name it.
        let mut top = pending((0x8000, 0x100), (0x80_0000, 0x100), None);
        top.inputs.ty = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        assert!(b.meets(&top));
        let mut t = Builds::default();
        t.pending.push(top);
        assert!(t.meets(&pending((0x9000, 0x100), (0x90_0000, 0x100), None)));
        let mut other = pending((0xA000, 0x100), (0xA0_0000, 0x100), None);
        other.inputs.ty = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        assert!(!t.meets(&other));
    }

    #[test]
    fn compacted_sizes_one_after_another_are_copied_as_one_run() {
        let (a, b) = (<vk::Buffer as vk::Handle>::from_raw(1), <vk::Buffer as vk::Handle>::from_raw(2));
        let places = [(a, 0), (a, 8), (a, 16), (b, 24), (b, 32), (a, 24), (a, 40)];
        assert_eq!(runs(&places), [(0, 3), (3, 2), (5, 1), (6, 1)]);
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn build_flags_keep_their_bits_and_lose_perform_update() {
        let all = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(0x3f);
        let v = build_flags(all);
        assert_eq!(v.as_raw(), 0x1f);
        assert!(!v.contains(vk::BuildAccelerationStructureFlagsKHR::from_raw(0x20)));
        assert!(
            build_flags(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)
                == vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY
        );
    }

    #[test]
    fn instance_descriptions_are_vulkan_instances_byte_for_byte() {
        assert_eq!(
            size_of::<D3D12_RAYTRACING_INSTANCE_DESC>(),
            size_of::<vk::AccelerationStructureInstanceKHR>()
        );
        assert_eq!(
            std::mem::offset_of!(D3D12_RAYTRACING_INSTANCE_DESC, AccelerationStructure),
            std::mem::offset_of!(
                vk::AccelerationStructureInstanceKHR,
                acceleration_structure_reference
            )
        );
        use vk::GeometryInstanceFlagsKHR as G;
        assert_eq!(
            [
                D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE.0 as u32,
                D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE.0 as u32,
                D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE.0 as u32,
                D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE.0 as u32,
            ],
            [
                G::TRIANGLE_FACING_CULL_DISABLE.as_raw(),
                G::TRIANGLE_FLIP_FACING.as_raw(),
                G::FORCE_OPAQUE.as_raw(),
                G::FORCE_NO_OPAQUE.as_raw(),
            ]
        );
        assert!(
            geometry_flags(D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE) == vk::GeometryFlagsKHR::OPAQUE
        );
        assert!(
            geometry_flags(D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION)
                == vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
        );
    }

    #[test]
    fn prebuild_sizes_are_on_256_bytes_with_room_for_a_larger_scratch_alignment() {
        let sizes = vk::AccelerationStructureBuildSizesInfoKHR::default()
            .acceleration_structure_size(1000)
            .build_scratch_size(1)
            .update_scratch_size(0);
        let d = prebuild_sizes(&sizes, 256);
        assert_eq!(
            (
                d.ResultDataMaxSizeInBytes,
                d.ScratchDataSizeInBytes,
                d.UpdateScratchDataSizeInBytes
            ),
            (1024, 256, 0)
        );
        let d = prebuild_sizes(&sizes, 1024);
        assert_eq!(d.ScratchDataSizeInBytes, 256 + 768);
    }

    #[test]
    fn every_d3d12_vertex_format_has_a_vulkan_one() {
        for f in [
            DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R32G32B32_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R16G16_SNORM,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            DXGI_FORMAT_R16G16_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_R8G8B8A8_SNORM,
            DXGI_FORMAT_R8G8_SNORM,
        ] {
            assert!(vertex_format(f).is_some(), "{f:?}");
        }
        assert!(vertex_format(DXGI_FORMAT_R32_FLOAT).is_none());
    }

    #[test]
    fn bottom_levels_count_triangles_by_indices_or_vertices() {
        let all: Vec<_> = [DXGI_FORMAT_R32G32B32_FLOAT]
            .into_iter()
            .map(|d| (d, vertex_format(d).unwrap()))
            .collect();
        let tri =
            |index: DXGI_FORMAT, indices: u32, vertices: u32| D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        IndexFormat: index,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: indices,
                        VertexCount: vertices,
                        ..Default::default()
                    },
                },
            };
        let geometries = [
            tri(DXGI_FORMAT_R16_UINT, 12, 6),
            tri(DXGI_FORMAT_UNKNOWN, 0, 9),
        ];
        let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE,
            NumDescs: 2,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geometries.as_ptr(),
            },
        };
        let i = inputs(&d, &all).unwrap();
        assert!(i.update);
        assert_eq!(i.counts(), [4, 3]);
        let half = [tri(DXGI_FORMAT_R16_UINT, 3, 3)];
        let mut d16 = d;
        d16.NumDescs = 1;
        d16.Anonymous.pGeometryDescs = half.as_ptr();
        // A vertex format the device does not build from is refused.
        assert!(inputs(&d16, &[]).is_err());
    }
}
