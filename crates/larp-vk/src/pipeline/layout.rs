//! Descriptor set and pipeline layouts, as `larp-bind` lays them out.
//!
//! * Sets 0..=6 show the view heap once per [`HeapKind`], set 7 the
//!   sampler heap ([`Heaps`]). With `VK_EXT_descriptor_buffer` and
//!   `VK_EXT_mutable_descriptor_type` ([`DescriptorMode::Buffer`]) the view
//!   sets are one layout: a single binding of `VK_DESCRIPTOR_TYPE_MUTABLE_EXT`
//!   whose list holds every kind, so a slot has one stride whatever it holds
//!   and every view set is bound at the same offset of the same buffer
//!   (`vkGetDescriptorSetLayoutBindingOffsetEXT`: "any potential types ...
//!   share the same offset"). Without them ([`DescriptorMode::Classic`])
//!   each set has the binding of its own type, partially bound and updated
//!   after bind where the device is made with that.
//! * Sets 8 and 9 hold a stage's immediate samplers ([`StaticSet`]):
//!   embedded immutable samplers with descriptor buffers, a descriptor set
//!   of immutable samplers allocated once otherwise.
//! * Push constants: each stage's whole share ([`larp_bind::Stage::push`]),
//!   whatever its block. VUID-VkGraphicsPipelineCreateInfo-pLibraries-06621
//!   wants the push constants of the pre-rasterization and fragment
//!   libraries "identically defined"; a range drawn from each stage's
//!   block would tie a vertex library to the pixel shaders it is linked
//!   with.
//!
//! A graphics pipeline layout is made three times ([`PipelineLayout`]):
//! with `VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT`, the
//! pre-rasterization library's has no set 9 and the fragment library's
//! has `VK_NULL_HANDLE` at set 8 (allowed with the `graphicsPipelineLibrary`
//! feature, VUID-VkPipelineLayoutCreateInfo-graphicsPipelineLibrary-06753),
//! so neither library depends on the other stage's samplers; the full one
//! is their union, which a link and every bind use
//! (VUID-VkGraphicsPipelineCreateInfo-flags-06729/06730; sets that are not
//! null in both must be identically defined, -pLibraries-06617).

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use larp_bind::{HEAP_BINDING, HeapKind, PUSH_BYTES, SAMPLER_SET, SET_COUNT, Stage};

use super::desc::StaticSampler;
use crate::device::Device;

/// How descriptors reach shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorMode {
    /// `VK_EXT_descriptor_buffer` with mutable descriptors: the heaps are
    /// buffers the layer writes descriptors into.
    Buffer,
    /// Descriptor sets from pools, a binding per kind.
    Classic,
}

impl DescriptorMode {
    /// The mode a device offers: buffers where it has both extensions.
    pub fn of(caps: &crate::Caps) -> Self {
        if caps.descriptor_buffer && caps.mutable_descriptor_type {
            DescriptorMode::Buffer
        } else {
            DescriptorMode::Classic
        }
    }

    /// What a device of `caps` cannot do in this mode that it could with
    /// descriptor buffers, by name; nothing in buffer mode. The classic
    /// mode runs every differential suite of this crate but these
    /// (`LARP_VK_TEST_DESCRIPTORS=classic` runs them on it):
    /// * ray tracing: views of acceleration structures are written only
    ///   into descriptor buffers ([`crate::d3d12::raytracing`]), so
    ///   `OPTIONS5` says no ray tracing;
    /// * typed buffer views (texel buffers) written into a shader-visible
    ///   heap after a list bound it, where the device has no
    ///   `descriptorBinding*TexelBufferUpdateAfterBind`: the list's
    ///   command buffer is invalidated, where D3D12 lets a title write
    ///   descriptors until the list runs.
    pub fn losses(self, caps: &crate::Caps) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self == DescriptorMode::Buffer {
            return out;
        }
        if caps.acceleration_structure && caps.ray_query {
            out.push("ray tracing (acceleration structure views need descriptor buffers)");
        }
        if !caps.texel_buffer_update_after_bind {
            out.push(
                "typed buffer views written into a bound shader-visible heap before the list runs",
            );
        }
        out
    }
}

/// The slots of the heaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapCapacity {
    pub views: u32,
    pub samplers: u32,
}

impl Default for HeapCapacity {
    /// D3D12's resource binding tier 3: a million views, 2,048 samplers.
    fn default() -> Self {
        Self {
            views: 1_000_000,
            samplers: 2048,
        }
    }
}

/// Where acceleration structures lie in the view heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelerationHeap {
    /// The device has no acceleration structures (or ray queries): set 6
    /// is the view heap's layout like the others and nothing reads it as
    /// a structure.
    Unsupported,
    /// In the mutable list with the other kinds: set 6 is the same layout
    /// as sets 0..=5, bound at the same offset, with the same stride.
    Mutable,
    /// Set 6 has a binding of `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`
    /// of its own: a structure's descriptor (of `descriptor_size` bytes in
    /// buffer mode) lies in an array of its own, slot for slot with the
    /// view heap, bound at an offset of its own.
    Own { descriptor_size: u64 },
}

/// The layouts of the heaps' sets, and what the D3D12 layer needs to lay
/// its descriptor heaps on them.
pub struct Heaps {
    pub mode: DescriptorMode,
    pub capacity: HeapCapacity,
    /// The layout of each heap set: [`HeapKind::set`] for views,
    /// [`SAMPLER_SET`] for samplers.
    pub set_layouts: [vk::DescriptorSetLayout; 8],
    /// Buffer mode: the bytes between two slots of the view heap (the
    /// mutable descriptor's size), and of the sampler heap. 0 in classic
    /// mode.
    pub view_stride: u64,
    pub sampler_stride: u64,
    /// Buffer mode: the bytes `vkGetDescriptorEXT` writes for each kind
    /// (at most [`Heaps::view_stride`]), in [`HeapKind::ALL`]'s order.
    pub kind_sizes: [u64; 7],
    /// Buffer mode: what a descriptor buffer binding's offset must be a
    /// multiple of (`descriptorBufferOffsetAlignment`).
    pub offset_alignment: u64,
    /// Buffer mode: the bytes of one heap set and of the sampler set
    /// (`vkGetDescriptorSetLayoutSizeEXT`).
    pub view_set_size: u64,
    pub sampler_set_size: u64,
    pub acceleration: AccelerationHeap,
    /// A set layout without bindings, for a stage without immediate
    /// samplers.
    pub(crate) empty: vk::DescriptorSetLayout,
    /// The embedded immutable samplers a set and a layout may hold.
    pub(crate) max_embedded: (u32, u32),
    device: Arc<Device>,
}

/// The descriptor type each kind is read as.
pub fn descriptor_type(kind: HeapKind) -> vk::DescriptorType {
    match kind {
        HeapKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        HeapKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        HeapKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        HeapKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        HeapKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        HeapKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        HeapKind::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    }
}

/// The kinds that take updates after bind on the device `device.rs` makes
/// (`descriptorBinding*UpdateAfterBind` it enables): images and buffers
/// always (required), texel buffers and structures where the device has
/// their features. Without it, a heap slot of the kind written after a
/// list bound the heap invalidates the list's command buffer (D3D12 lets
/// a title write descriptors until the list runs): the classic path's
/// limit on such a device.
fn update_after_bind(kind: HeapKind, caps: &crate::Caps) -> bool {
    match kind {
        HeapKind::SampledImage
        | HeapKind::StorageImage
        | HeapKind::UniformBuffer
        | HeapKind::StorageBuffer => true,
        HeapKind::UniformTexelBuffer | HeapKind::StorageTexelBuffer => {
            caps.texel_buffer_update_after_bind
        }
        HeapKind::AccelerationStructure => caps.acceleration_structure_update_after_bind,
    }
}

impl Heaps {
    pub(crate) fn new(
        device: Arc<Device>,
        mode: DescriptorMode,
        capacity: HeapCapacity,
        dbuf: Option<&ash::ext::descriptor_buffer::Device>,
    ) -> Result<Self> {
        let caps = *device.caps();
        let raw = device.raw();
        let ray = caps.acceleration_structure && caps.ray_query;
        let mut made = Vec::new();
        // Destroys what was made if a later step fails.
        let fail = |made: &[vk::DescriptorSetLayout], e: anyhow::Error| {
            for &l in made {
                // SAFETY: layouts made here and used by nothing yet.
                unsafe { raw.destroy_descriptor_set_layout(l, None) };
            }
            Err(e)
        };
        let set_flags = match mode {
            DescriptorMode::Buffer => vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT,
            DescriptorMode::Classic => vk::DescriptorSetLayoutCreateFlags::empty(),
        };
        let empty = match make_layout(raw, set_flags, &[], &[], None) {
            Ok(l) => l,
            Err(e) => return fail(&made, e),
        };
        made.push(empty);

        let mut acceleration = if ray {
            AccelerationHeap::Own { descriptor_size: 0 }
        } else {
            AccelerationHeap::Unsupported
        };
        let mut set_layouts = [vk::DescriptorSetLayout::null(); 8];
        match mode {
            DescriptorMode::Buffer => {
                let base = [
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                ];
                let mut types = base.to_vec();
                // Acceleration structures in the mutable list where the
                // driver takes them: no VUID of
                // `VkMutableDescriptorTypeListEXT` forbids them
                // (-pDescriptorTypes-04600..04603 name mutable, dynamic and
                // inline uniform blocks), so whether it works is the
                // driver's answer to `vkGetDescriptorSetLayoutSupport`.
                if ray {
                    let mut with = base.to_vec();
                    with.push(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
                    if layout_supported(raw, set_flags, &with, capacity.views) {
                        types = with;
                        acceleration = AccelerationHeap::Mutable;
                    }
                }
                let views = match mutable_layout(raw, set_flags, &types, capacity.views) {
                    Ok(l) => l,
                    Err(e) => return fail(&made, e),
                };
                made.push(views);
                for kind in HeapKind::ALL {
                    set_layouts[kind.set() as usize] = views;
                }
                if let AccelerationHeap::Own { .. } = acceleration {
                    let binding = [heap_binding(
                        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                        capacity.views,
                    )];
                    let l = match make_layout(raw, set_flags, &binding, &[], None) {
                        Ok(l) => l,
                        Err(e) => return fail(&made, e),
                    };
                    made.push(l);
                    set_layouts[HeapKind::AccelerationStructure.set() as usize] = l;
                }
            }
            DescriptorMode::Classic => {
                for kind in HeapKind::ALL {
                    if kind == HeapKind::AccelerationStructure && !ray {
                        // Nothing reads it: the sampled image layout
                        // stands in.
                        set_layouts[kind.set() as usize] =
                            set_layouts[HeapKind::SampledImage.set() as usize];
                        continue;
                    }
                    let uab = update_after_bind(kind, device.caps());
                    let binding = [heap_binding(descriptor_type(kind), capacity.views)];
                    let mut flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND;
                    let mut layout_flags = set_flags;
                    if uab {
                        flags |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
                        // VUID-VkDescriptorSetLayoutCreateInfo-flags-03000.
                        layout_flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
                    }
                    let l = match make_layout(raw, layout_flags, &binding, &[flags], None) {
                        Ok(l) => l,
                        Err(e) => return fail(&made, e),
                    };
                    made.push(l);
                    set_layouts[kind.set() as usize] = l;
                }
            }
        }
        let sampler_binding = [heap_binding(vk::DescriptorType::SAMPLER, capacity.samplers)];
        let (sampler_flags, sampler_binding_flags) = match mode {
            DescriptorMode::Buffer => (set_flags, vec![]),
            DescriptorMode::Classic => (
                set_flags | vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
                vec![
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND
                        | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                        | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
                ],
            ),
        };
        let samplers = match make_layout(
            raw,
            sampler_flags,
            &sampler_binding,
            &sampler_binding_flags,
            None,
        ) {
            Ok(l) => l,
            Err(e) => return fail(&made, e),
        };
        made.push(samplers);
        set_layouts[SAMPLER_SET as usize] = samplers;

        let mut heaps = Heaps {
            mode,
            capacity,
            set_layouts,
            view_stride: 0,
            sampler_stride: 0,
            kind_sizes: [0; 7],
            offset_alignment: 1,
            view_set_size: 0,
            sampler_set_size: 0,
            acceleration,
            empty,
            max_embedded: (0, 0),
            device: device.clone(),
        };
        if mode == DescriptorMode::Buffer {
            let dbuf = dbuf.context("descriptor buffer mode without its functions")?;
            let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            // SAFETY: the device's physical device, a live chain.
            unsafe {
                device
                    .instance()
                    .raw()
                    .get_physical_device_properties2(device.adapter.physical, &mut p2)
            };
            heaps.kind_sizes = [
                props.sampled_image_descriptor_size as u64,
                props.storage_image_descriptor_size as u64,
                props.uniform_texel_buffer_descriptor_size as u64,
                props.storage_texel_buffer_descriptor_size as u64,
                props.uniform_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.acceleration_structure_descriptor_size as u64,
            ];
            heaps.offset_alignment = props.descriptor_buffer_offset_alignment;
            heaps.max_embedded = (
                props.max_embedded_immutable_sampler_bindings,
                props.max_embedded_immutable_samplers,
            );
            // The stride is what one more slot adds to a set.
            let types: Vec<vk::DescriptorType> = {
                let mut t = vec![
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                ];
                if acceleration == AccelerationHeap::Mutable {
                    t.push(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
                }
                t
            };
            heaps.view_stride = stride(raw, dbuf, set_flags, |n| {
                mutable_layout(raw, set_flags, &types, n)
            })?;
            heaps.sampler_stride = stride(raw, dbuf, set_flags, |n| {
                make_layout(
                    raw,
                    set_flags,
                    &[heap_binding(vk::DescriptorType::SAMPLER, n)],
                    &[],
                    None,
                )
            })?;
            if let AccelerationHeap::Own { descriptor_size } = &mut heaps.acceleration {
                *descriptor_size = heaps.kind_sizes[6];
            }
            // SAFETY: layouts of descriptor buffers made on this device.
            unsafe {
                heaps.view_set_size = dbuf.get_descriptor_set_layout_size(set_layouts[0]);
                heaps.sampler_set_size = dbuf.get_descriptor_set_layout_size(samplers);
            }
            tracing::debug!(
                view_stride = heaps.view_stride,
                sampler_stride = heaps.sampler_stride,
                sizes = ?heaps.kind_sizes,
                acceleration = ?heaps.acceleration,
                alignment = heaps.offset_alignment,
                "vulkan pipelines: descriptor heaps on descriptor buffers"
            );
        }
        Ok(heaps)
    }

    /// The bytes a buffer of the view heap and of the sampler heap needs
    /// in buffer mode.
    pub fn buffer_sizes(&self) -> (u64, u64) {
        (self.view_set_size, self.sampler_set_size)
    }
}

impl Drop for Heaps {
    fn drop(&mut self) {
        let mut layouts: Vec<vk::DescriptorSetLayout> = self.set_layouts.to_vec();
        layouts.push(self.empty);
        layouts.sort_by_key(|l| ash::vk::Handle::as_raw(*l));
        layouts.dedup();
        for l in layouts {
            // SAFETY: every pipeline layout made with these holds the heaps.
            unsafe { self.device.raw().destroy_descriptor_set_layout(l, None) };
        }
    }
}

fn heap_binding(ty: vk::DescriptorType, count: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(HEAP_BINDING)
        .descriptor_type(ty)
        .descriptor_count(count)
        .stage_flags(vk::ShaderStageFlags::ALL)
}

fn make_layout(
    raw: &ash::Device,
    flags: vk::DescriptorSetLayoutCreateFlags,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    binding_flags: &[vk::DescriptorBindingFlags],
    mutable: Option<&[vk::DescriptorType]>,
) -> Result<vk::DescriptorSetLayout> {
    let lists =
        mutable.map(|types| [vk::MutableDescriptorTypeListEXT::default().descriptor_types(types)]);
    let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default();
    if let Some(lists) = &lists {
        mutable_info = mutable_info.mutable_descriptor_type_lists(lists);
    }
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(binding_flags);
    let mut info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(flags)
        .bindings(bindings);
    if !binding_flags.is_empty() {
        info = info.push_next(&mut flags_info);
    }
    if lists.is_some() {
        // VUID-VkDescriptorSetLayoutCreateInfo-pBindings-07303.
        info = info.push_next(&mut mutable_info);
    }
    // SAFETY: `info` and its chain live across the call.
    unsafe { raw.create_descriptor_set_layout(&info, None) }
        .context("vkCreateDescriptorSetLayout failed")
}

fn mutable_layout(
    raw: &ash::Device,
    flags: vk::DescriptorSetLayoutCreateFlags,
    types: &[vk::DescriptorType],
    count: u32,
) -> Result<vk::DescriptorSetLayout> {
    make_layout(
        raw,
        flags,
        &[heap_binding(vk::DescriptorType::MUTABLE_EXT, count)],
        &[],
        Some(types),
    )
}

/// Whether the driver takes a heap set of mutable descriptors of `types`.
fn layout_supported(
    raw: &ash::Device,
    flags: vk::DescriptorSetLayoutCreateFlags,
    types: &[vk::DescriptorType],
    count: u32,
) -> bool {
    let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(types)];
    let mut mutable_info =
        vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
    let bindings = [heap_binding(vk::DescriptorType::MUTABLE_EXT, count)];
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(flags)
        .bindings(&bindings)
        .push_next(&mut mutable_info);
    let mut support = vk::DescriptorSetLayoutSupport::default();
    // SAFETY: as for a creation.
    unsafe { raw.get_descriptor_set_layout_support(&info, &mut support) };
    support.supported == vk::TRUE
}

/// The bytes one more slot adds to a set of layouts made by `make`.
fn stride(
    raw: &ash::Device,
    dbuf: &ash::ext::descriptor_buffer::Device,
    _flags: vk::DescriptorSetLayoutCreateFlags,
    make: impl Fn(u32) -> Result<vk::DescriptorSetLayout>,
) -> Result<u64> {
    let one = make(1)?;
    let two = match make(2) {
        Ok(l) => l,
        Err(e) => {
            // SAFETY: made above, used by nothing.
            unsafe { raw.destroy_descriptor_set_layout(one, None) };
            return Err(e);
        }
    };
    // SAFETY: layouts of descriptor buffers, destroyed right after.
    let sizes = unsafe {
        let s = (
            dbuf.get_descriptor_set_layout_size(one),
            dbuf.get_descriptor_set_layout_size(two),
        );
        raw.destroy_descriptor_set_layout(one, None);
        raw.destroy_descriptor_set_layout(two, None);
        s
    };
    Ok(sizes.1 - sizes.0)
}

/// A stage's immediate samplers: a set layout, the samplers it holds, and
/// in classic mode the descriptor set to bind.
pub struct StaticSet {
    pub layout: vk::DescriptorSetLayout,
    /// Classic mode: the set, ready (immutable samplers need no writes).
    pub set: vk::DescriptorSet,
    pub count: u32,
    samplers: Vec<vk::Sampler>,
    pool: vk::DescriptorPool,
    device: Arc<Device>,
}

impl StaticSet {
    /// The samplers of `list` for the shader stages `stages`: a stage's
    /// own only, never `ALL`. With independent sets, a set the other
    /// library leaves null must have no bindings for that library's
    /// stages (VUID-VkGraphicsPipelineCreateInfo-pLibraries-06681 and
    /// -flags-06679).
    pub(crate) fn new(
        device: Arc<Device>,
        heaps: &Heaps,
        list: &[StaticSampler],
        stages: vk::ShaderStageFlags,
    ) -> Result<Self> {
        let raw = device.raw();
        let count = list.len() as u32;
        if heaps.mode == DescriptorMode::Buffer {
            // VUID-VkDescriptorSetLayoutCreateInfo-flags-08001 and the
            // limits of embedded samplers.
            ensure!(
                count <= heaps.max_embedded.0 && count <= heaps.max_embedded.1,
                "{count} immediate samplers in one stage: the device embeds at most {} per set",
                heaps.max_embedded.0.min(heaps.max_embedded.1)
            );
        }
        let mut set = StaticSet {
            layout: vk::DescriptorSetLayout::null(),
            set: vk::DescriptorSet::null(),
            count,
            samplers: Vec::with_capacity(list.len()),
            pool: vk::DescriptorPool::null(),
            device: device.clone(),
        };
        for s in list {
            set.samplers.push(make_sampler(&device, s)?);
        }
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = set
            .samplers
            .iter()
            .enumerate()
            .map(|(i, s)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(stages)
                    .immutable_samplers(std::slice::from_ref(s))
            })
            .collect();
        let flags = match heaps.mode {
            DescriptorMode::Buffer => {
                vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
                    | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT
            }
            DescriptorMode::Classic => vk::DescriptorSetLayoutCreateFlags::empty(),
        };
        set.layout = make_layout(raw, flags, &bindings, &[], None)?;
        if heaps.mode == DescriptorMode::Classic {
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: count,
            }];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes);
            // SAFETY: a plain creation.
            set.pool = unsafe { raw.create_descriptor_pool(&info, None) }
                .context("vkCreateDescriptorPool failed")?;
            let layouts = [set.layout];
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(set.pool)
                .set_layouts(&layouts);
            // SAFETY: a pool sized for this one set.
            set.set = unsafe { raw.allocate_descriptor_sets(&alloc) }
                .context("vkAllocateDescriptorSets failed")?[0];
        }
        Ok(set)
    }
}

impl Drop for StaticSet {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: the layouts made with this set hold it; nothing else
        // uses what it made.
        unsafe {
            if self.pool != vk::DescriptorPool::null() {
                raw.destroy_descriptor_pool(self.pool, None);
            }
            if self.layout != vk::DescriptorSetLayout::null() {
                raw.destroy_descriptor_set_layout(self.layout, None);
            }
            for &s in &self.samplers {
                raw.destroy_sampler(s, None);
            }
        }
    }
}

fn make_sampler(device: &Device, s: &StaticSampler) -> Result<vk::Sampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(s.mag_filter)
        .min_filter(s.min_filter)
        .mipmap_mode(s.mipmap_mode)
        .address_mode_u(s.address[0])
        .address_mode_v(s.address[1])
        .address_mode_w(s.address[2])
        .mip_lod_bias(s.mip_lod_bias)
        .anisotropy_enable(s.max_anisotropy.is_some())
        .max_anisotropy(s.max_anisotropy.unwrap_or(1.0))
        .compare_enable(s.compare.is_some())
        .compare_op(s.compare.unwrap_or(vk::CompareOp::NEVER))
        .min_lod(s.min_lod)
        .max_lod(s.max_lod)
        .border_color(s.border)
        .unnormalized_coordinates(s.unnormalized_coordinates);
    // SAFETY: a plain creation; anisotropy is enabled on every device.
    unsafe { device.raw().create_sampler(&info, None) }.context("vkCreateSampler failed")
}

/// What a pipeline is laid out with.
pub struct PipelineLayout {
    /// The layout a pipeline is linked with and bound with.
    pub raw: vk::PipelineLayout,
    /// Graphics with independent sets: the layouts of the
    /// pre-rasterization and fragment libraries. Null otherwise.
    pub pre_raster: vk::PipelineLayout,
    pub fragment: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    /// The push constant ranges, each a stage place's whole share.
    pub push_ranges: Vec<vk::PushConstantRange>,
    /// The immediate sampler sets, by set number, where a stage has any.
    pub static_sets: Vec<(u32, Arc<StaticSet>)>,
    pub(crate) heaps: Arc<Heaps>,
    device: Arc<Device>,
}

/// The stages a graphics pipeline's first push constant range is for.
pub(crate) fn pre_raster_stages(mesh: bool) -> vk::ShaderStageFlags {
    let mut s = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY;
    if mesh {
        s |= vk::ShaderStageFlags::MESH_EXT;
    }
    s
}

impl PipelineLayout {
    /// A graphics layout with `first` (vertex or mesh) and `pixel`'s
    /// immediate sampler sets (`None` where the stage has none).
    pub(crate) fn graphics(
        device: Arc<Device>,
        heaps: Arc<Heaps>,
        first: Option<Arc<StaticSet>>,
        pixel: Option<Arc<StaticSet>>,
        independent: bool,
    ) -> Result<Self> {
        let mesh = device.caps().mesh_shader;
        let (v_at, v_len) = Stage::Vertex.push();
        let (p_at, p_len) = Stage::Pixel.push();
        let push_ranges = vec![
            vk::PushConstantRange {
                stage_flags: pre_raster_stages(mesh),
                offset: v_at,
                size: v_len,
            },
            vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: p_at,
                size: p_len,
            },
        ];
        let first_set = Stage::Vertex.static_sampler_set() as usize;
        let pixel_set = Stage::Pixel.static_sampler_set() as usize;
        let mut full = heaps.set_layouts.to_vec();
        full.push(first.as_ref().map_or(heaps.empty, |s| s.layout));
        full.push(pixel.as_ref().map_or(heaps.empty, |s| s.layout));
        debug_assert_eq!(full.len(), SET_COUNT as usize);
        let flags = if independent {
            vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT
        } else {
            vk::PipelineLayoutCreateFlags::empty()
        };
        let mut layout = PipelineLayout {
            raw: vk::PipelineLayout::null(),
            pre_raster: vk::PipelineLayout::null(),
            fragment: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            push_ranges,
            static_sets: Vec::new(),
            heaps: heaps.clone(),
            device: device.clone(),
        };
        layout.raw = make_pipeline_layout(&device, flags, &full, &layout.push_ranges)?;
        if independent {
            // The pre-rasterization library sees sets 0..=8.
            layout.pre_raster =
                make_pipeline_layout(&device, flags, &full[..=first_set], &layout.push_ranges)?;
            // The fragment library: no set 8 of the other stage.
            let mut fragment = full.clone();
            fragment[first_set] = vk::DescriptorSetLayout::null();
            layout.fragment = make_pipeline_layout(&device, flags, &fragment, &layout.push_ranges)?;
        }
        if let Some(s) = first {
            layout.static_sets.push((first_set as u32, s));
        }
        if let Some(s) = pixel {
            layout.static_sets.push((pixel_set as u32, s));
        }
        Ok(layout)
    }

    /// A compute layout with the stage's immediate sampler set.
    pub(crate) fn compute(
        device: Arc<Device>,
        heaps: Arc<Heaps>,
        samplers: Option<Arc<StaticSet>>,
    ) -> Result<Self> {
        let (at, len) = Stage::Compute.push();
        let push_ranges = vec![vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: at,
            size: len,
        }];
        let set = Stage::Compute.static_sampler_set() as usize;
        let mut sets = heaps.set_layouts.to_vec();
        sets.push(samplers.as_ref().map_or(heaps.empty, |s| s.layout));
        let raw = make_pipeline_layout(
            &device,
            vk::PipelineLayoutCreateFlags::empty(),
            &sets,
            &push_ranges,
        )?;
        Ok(PipelineLayout {
            raw,
            pre_raster: vk::PipelineLayout::null(),
            fragment: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::COMPUTE,
            push_ranges,
            static_sets: samplers.map(|s| (set as u32, s)).into_iter().collect(),
            heaps,
            device,
        })
    }

    /// Binds the immediate sampler sets on `cmd`: embedded samplers in
    /// buffer mode, the ready sets in classic mode. Once after the layout
    /// is first used in a command buffer, and again after any bind that
    /// disturbs those sets.
    ///
    /// # Safety
    /// `cmd` is recording, on this layout's device; in buffer mode
    /// `dbuf` is that device's descriptor buffer functions.
    pub unsafe fn bind_static_samplers(
        &self,
        cmd: vk::CommandBuffer,
        dbuf: Option<&ash::ext::descriptor_buffer::Device>,
    ) {
        for (set, s) in &self.static_sets {
            match (self.heaps.mode, dbuf) {
                (DescriptorMode::Buffer, Some(dbuf)) => {
                    // SAFETY: the caller's word; the set was made with
                    // embedded samplers (VUID-...-set-08070).
                    unsafe {
                        dbuf.cmd_bind_descriptor_buffer_embedded_samplers(
                            cmd,
                            self.bind_point,
                            self.raw,
                            *set,
                        )
                    }
                }
                _ => {
                    // SAFETY: the caller's word; the set is ready.
                    unsafe {
                        self.device.raw().cmd_bind_descriptor_sets(
                            cmd,
                            self.bind_point,
                            self.raw,
                            *set,
                            &[s.set],
                            &[],
                        )
                    }
                }
            }
        }
    }
}

impl Drop for PipelineLayout {
    fn drop(&mut self) {
        let raw = self.device.raw();
        for l in [self.raw, self.pre_raster, self.fragment] {
            if l != vk::PipelineLayout::null() {
                // SAFETY: pipelines made with this layout hold it.
                unsafe { raw.destroy_pipeline_layout(l, None) };
            }
        }
    }
}

fn make_pipeline_layout(
    device: &Device,
    flags: vk::PipelineLayoutCreateFlags,
    sets: &[vk::DescriptorSetLayout],
    push: &[vk::PushConstantRange],
) -> Result<vk::PipelineLayout> {
    let limit = device_push_limit(device);
    if limit < PUSH_BYTES {
        bail!("the device offers {limit} bytes of push constants, the host lays out {PUSH_BYTES}");
    }
    let info = vk::PipelineLayoutCreateInfo::default()
        .flags(flags)
        .set_layouts(sets)
        .push_constant_ranges(push);
    // SAFETY: `info` lives across the call; every set layout is live (or
    // null with independent sets).
    unsafe { device.raw().create_pipeline_layout(&info, None) }
        .context("vkCreatePipelineLayout failed")
}

fn device_push_limit(device: &Device) -> u32 {
    // SAFETY: the device's own physical device.
    unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_properties(device.adapter.physical)
    }
    .limits
    .max_push_constants_size
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classic_mode_names_what_a_device_without_descriptor_buffers_loses() {
        let caps = crate::Caps {
            acceleration_structure: true,
            ray_query: true,
            ..Default::default()
        };
        assert!(DescriptorMode::Buffer.losses(&caps).is_empty());
        let lost = DescriptorMode::Classic.losses(&caps);
        assert_eq!(lost.len(), 2, "{lost:?}");
        assert!(lost[0].starts_with("ray tracing"));
        let caps = crate::Caps {
            texel_buffer_update_after_bind: true,
            ..Default::default()
        };
        assert!(DescriptorMode::Classic.losses(&caps).is_empty());
    }
}
