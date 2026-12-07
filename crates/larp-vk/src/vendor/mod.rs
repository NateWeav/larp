//! What vendor SDKs add to the instance and the device before they exist,
//! and how they reach the Vulkan objects afterwards.
//!
//! A vendor SDK on Vulkan does not make the device: it is handed the
//! application's, and looks at what it was made with (AMD's FidelityFX
//! asks the driver what the card offers and uses what it finds). So what
//! it may use has to be asked for when the instance and the device are
//! made. [`Requirements`] is that list: instance extensions, device
//! extensions, feature structures and queues, each optional and each
//! applied only where the driver offers it. It goes into
//! [`crate::Instance::with_requirements`] and
//! [`crate::Device::with_requirements`] (or [`crate::d3d12::Options`]),
//! and what was applied is read afterwards from [`Granted`]
//! ([`crate::Device::granted`]). Nothing asked for here is required: a
//! device that offers none of it is made as without it.
//!
//! A feature structure is given by its type and the members wanted
//! ([`FeatureRequest`], [`feature_request!`]): the driver is asked for
//! the structure, and the device is made with each wanted member the
//! driver offers. Where the host chains the same structure itself, the
//! members are added to the host's. A structure whose members Vulkan 1.1
//! to 1.3 made core is refused (not granted): the host chains
//! `VkPhysicalDeviceVulkan11Features` to `13` and Vulkan forbids both
//! forms in one chain (VUID-VkDeviceCreateInfo-pNext-02829/02830/06532);
//! those features are the host's to enable, and it enables every one the
//! SDKs below read.
//!
//! **Afterwards** ([`interop`]): the `VkImage`, `VkBuffer`,
//! `VkCommandBuffer`, `VkQueue` and `VkSwapchainKHR` behind the D3D12
//! objects `larp-gpu` holds, the bracket a list's command buffer is lent
//! out in, and the layouts of D3D12's and FidelityFX's resource states.
//!
//! **AMD** ([`amd`]): FidelityFX (`amd::fidelityfx`, with
//! [`amd::ffx_device_context`] for `ffxCreateBackendVKDesc`) and Anti-Lag 2
//! ([`amd::AntiLag`]).
//!
//! **NVIDIA** (extension points of the same mechanism, not implemented:
//! no NVIDIA card to test on):
//! * DLSS through NGX: NGX names the instance and device extensions it
//!   needs (`NVSDK_NGX_VULKAN_RequiredExtensions`, before the instance);
//!   they go into [`Requirements::instance_extensions`] and
//!   [`Requirements::device_extensions`] as they are named, and NGX is
//!   then initialised with the raw instance, physical device and device
//!   (`crate::Instance::raw`, `crate::Device::raw`,
//!   `crate::Adapter::physical`).
//! * Streamline: its `slGetFeatureRequirements` gives instance and device
//!   extensions, feature structures (as `VkPhysicalDeviceVulkan12Features`
//!   members and others) and extra queues (a compute and an optical-flow
//!   queue for frame generation): the extensions and non-core structures
//!   map onto this, the queues onto [`QueueRequest`] (an optical-flow
//!   queue is `VK_QUEUE_OPTICAL_FLOW_BIT_NV`), and the core members it
//!   names are enabled by the host already or are to be added to
//!   [`crate::device`]'s own structures.
//! * Reflex: `VK_NV_low_latency2` as a device extension and its
//!   semaphore-based calls on the device, as [`amd::AntiLag`] is for AMD.
//! * Nsight Aftermath: `VK_NV_device_diagnostic_checkpoints` and
//!   `VK_NV_device_diagnostics_config` (whose structure is a device
//!   creation structure, not a feature one: it would need a fourth kind of
//!   request here), beside [`crate::Device::fault_report`].

pub mod amd;
pub mod interop;

use std::ffi::{CStr, CString};

use ash::vk;

/// A feature structure wanted: its type, the extension it belongs to,
/// and the members wanted, by byte offset. Made with
/// [`feature_request!`].
#[derive(Clone, Debug)]
pub struct FeatureRequest {
    /// A name for logs: the structure's.
    pub name: &'static str,
    /// The device extension it needs, `None` for a core structure.
    pub extension: Option<&'static CStr>,
    /// `VkStructureType` (raw: `ash` has no `Debug` here).
    pub s_type: i32,
    /// The structure's size.
    pub size: usize,
    /// The byte offsets of the `VkBool32` members wanted.
    pub members: Vec<usize>,
}

/// The bytes of `sType` and `pNext` at the start of every structure.
pub const HEADER: usize = size_of::<vk::BaseOutStructure<'static>>();

impl FeatureRequest {
    /// The members at `members` (byte offsets, from `offset_of!`) of the
    /// features structure `T`.
    ///
    /// # Panics
    /// Where an offset is not of a `VkBool32` member past the header.
    pub fn new<T>(name: &'static str, extension: Option<&'static CStr>, members: &[usize]) -> Self
    where
        T: vk::TaggedStructure + vk::ExtendsPhysicalDeviceFeatures2,
    {
        let size = size_of::<T>();
        for &m in members {
            assert!(
                m >= HEADER && m % 4 == 0 && m + 4 <= size,
                "{name}: {m} is not a member's offset"
            );
        }
        Self {
            name,
            extension,
            s_type: T::STRUCTURE_TYPE.as_raw(),
            size,
            members: members.to_vec(),
        }
    }

    /// A zeroed structure of this type, as 8-byte words: what the driver
    /// fills when asked, and what the device is made with.
    pub(crate) fn blank(&self) -> Vec<u64> {
        let mut words = vec![0u64; self.size.div_ceil(8)];
        words[0] = self.s_type as u32 as u64;
        words
    }
}

/// A [`FeatureRequest`] for members of a structure:
/// `feature_request!(vk::PhysicalDeviceCoherentMemoryFeaturesAMD, Some(NAME), device_coherent_memory)`.
#[macro_export]
macro_rules! feature_request {
    ($ty:ty, $extension:expr, $($member:ident),+ $(,)?) => {
        $crate::vendor::FeatureRequest::new::<$ty>(
            stringify!($ty),
            $extension,
            &[$(::core::mem::offset_of!($ty, $member)),+],
        )
    };
}
pub use feature_request;

/// A queue wanted beside the host's own: of a family with all of `flags`,
/// one the host does not use.
#[derive(Clone, Copy)]
pub struct QueueRequest {
    pub name: &'static str,
    pub flags: vk::QueueFlags,
    pub priority: f32,
}

impl std::fmt::Debug for QueueRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueueRequest")
            .field("name", &self.name)
            .field("flags", &self.flags.as_raw())
            .field("priority", &self.priority)
            .finish()
    }
}

/// What vendor SDKs want of the instance and the device. Each item is
/// optional: applied where offered, left out (and said at debug level)
/// where not.
#[derive(Clone, Debug, Default)]
pub struct Requirements {
    pub instance_extensions: Vec<&'static CStr>,
    pub device_extensions: Vec<&'static CStr>,
    pub features: Vec<FeatureRequest>,
    pub queues: Vec<QueueRequest>,
}

impl Requirements {
    /// Both lists, `other`'s after this one's.
    pub fn merge(mut self, other: Requirements) -> Self {
        self.instance_extensions.extend(other.instance_extensions);
        self.device_extensions.extend(other.device_extensions);
        self.features.extend(other.features);
        self.queues.extend(other.queues);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.instance_extensions.is_empty()
            && self.device_extensions.is_empty()
            && self.features.is_empty()
            && self.queues.is_empty()
    }
}

/// A feature structure as the device was made with it.
#[derive(Clone, Debug)]
pub struct GrantedFeatures {
    pub name: &'static str,
    pub s_type: i32,
    /// The structure's bytes, `pNext` null: each wanted member the driver
    /// offered is `VK_TRUE`, the rest 0.
    words: Vec<u64>,
}

impl GrantedFeatures {
    pub(crate) fn new(request: &FeatureRequest, words: Vec<u64>) -> Self {
        Self {
            name: request.name,
            s_type: request.s_type,
            words,
        }
    }

    /// The member at byte offset `offset` is on.
    pub fn member(&self, offset: usize) -> bool {
        let bytes = self.bytes();
        offset + 4 <= bytes.len()
            && u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4]))
                == vk::TRUE
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: plain words read as bytes, of their length.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.words.len() * 8) }
    }

    /// The structure as `T`, where it is one.
    pub fn get<T: vk::TaggedStructure + Copy>(&self) -> Option<T> {
        if T::STRUCTURE_TYPE.as_raw() != self.s_type || size_of::<T>() > self.words.len() * 8 {
            return None;
        }
        // SAFETY: the words are a structure of `T`'s type, every byte
        // initialised (zeroed, then written by the driver or here), `pNext`
        // null; `T` is plain data.
        Some(unsafe { self.words.as_ptr().cast::<T>().read_unaligned() })
    }
}

/// What of the [`Requirements`] the instance and device were made with.
#[derive(Clone, Debug, Default)]
pub struct Granted {
    pub instance_extensions: Vec<CString>,
    pub device_extensions: Vec<CString>,
    /// One entry per [`Requirements::features`], `None` where nothing of
    /// it was offered (or it was refused).
    pub features: Vec<Option<GrantedFeatures>>,
    /// One entry per [`Requirements::queues`]: the family and index of the
    /// queue made for it ([`crate::Device::vendor_queue`]).
    pub queues: Vec<Option<(u32, u32)>>,
}

impl Granted {
    pub fn has_instance_extension(&self, name: &CStr) -> bool {
        self.instance_extensions
            .iter()
            .any(|e| e.as_c_str() == name)
    }

    pub fn has_device_extension(&self, name: &CStr) -> bool {
        self.device_extensions.iter().any(|e| e.as_c_str() == name)
    }

    /// The granted structure of `T`'s type, where any of it was.
    pub fn feature<T: vk::TaggedStructure + Copy>(&self) -> Option<T> {
        self.features.iter().flatten().find_map(|g| g.get::<T>())
    }
}

/// The structures whose members Vulkan 1.1 to 1.3 made core: the host
/// chains `VkPhysicalDeviceVulkan11Features`, `12` and `13`, beside which
/// Vulkan forbids them (VUID-VkDeviceCreateInfo-pNext-02829, -02830,
/// -06532). Their features are the host's to enable.
pub fn promoted(s_type: i32) -> bool {
    use vk::StructureType as S;
    [
        // 1.1
        S::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        S::PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
        S::PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
        S::PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES,
        S::PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
        // 1.2
        S::PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        S::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
        S::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
        S::PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES,
        S::PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
        S::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES,
        S::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
        S::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        S::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        S::PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
        // 1.3
        S::PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES,
        S::PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
        S::PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
        S::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
        S::PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
        S::PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES,
        S::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        S::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES,
        S::PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES,
        S::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        S::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        S::PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
        // The core structures themselves.
        S::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        S::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        S::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        S::PHYSICAL_DEVICE_FEATURES_2,
    ]
    .iter()
    .any(|s| s.as_raw() == s_type)
}

/// Where each extra queue goes: a family with every flag asked and a
/// queue left beyond those `taken` already (the host's plan, as
/// (family, count)), the family with the fewest other flags first (a
/// dedicated compute family before the graphics one). `None` where no
/// family has one left.
pub fn place_queues(
    families: &[(vk::QueueFlags, u32)],
    taken: &[(u32, u32)],
    asked: &[vk::QueueFlags],
) -> Vec<Option<(u32, u32)>> {
    let mut used: Vec<u32> = vec![0; families.len()];
    for &(family, count) in taken {
        used[family as usize] += count;
    }
    asked
        .iter()
        .map(|&flags| {
            let family = families
                .iter()
                .enumerate()
                .filter(|&(i, &(f, count))| f.contains(flags) && used[i] < count)
                .min_by_key(|&(_, &(f, _))| (f.as_raw() & !flags.as_raw()).count_ones())
                .map(|(i, _)| i)?;
            let index = used[family];
            used[family] += 1;
            Some((family as u32, index))
        })
        .collect()
}

/// The Vulkan device under a D3D12 device made by [`crate::d3d12`]: what
/// a vendor SDK is handed. `None` for any other D3D12 device.
pub fn vulkan_device(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
) -> Option<std::sync::Arc<crate::Device>> {
    use windows_core::Interface;
    let ours = device
        .cast::<windows::Win32::Graphics::Direct3D12::ID3D12Device14>()
        .ok()?;
    let ours = ours
        .cast_object_ref::<crate::d3d12::device::Device>()
        .ok()?;
    Some(ours.core.vk.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_feature_request_names_its_members_by_offset() {
        let r = feature_request!(
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
            Some(ash::khr::cooperative_matrix::NAME),
            cooperative_matrix,
            cooperative_matrix_robust_buffer_access
        );
        assert_eq!(
            r.s_type,
            vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR.as_raw()
        );
        assert_eq!(r.members, [HEADER, HEADER + 4]);
        let blank = r.blank();
        assert_eq!(blank.len() * 8, r.size.next_multiple_of(8));
        assert_eq!(blank[0] as i32, r.s_type);
    }

    #[test]
    fn a_granted_structure_reads_back_as_its_type_only() {
        let r = feature_request!(
            vk::PhysicalDeviceCoherentMemoryFeaturesAMD<'static>,
            None,
            device_coherent_memory
        );
        let mut words = r.blank();
        words[2] = u64::from(vk::TRUE);
        let g = GrantedFeatures::new(&r, words);
        assert!(g.member(HEADER));
        let s = g
            .get::<vk::PhysicalDeviceCoherentMemoryFeaturesAMD<'static>>()
            .unwrap();
        assert_eq!(s.device_coherent_memory, vk::TRUE);
        assert!(s.p_next.is_null());
        assert!(
            g.get::<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>>()
                .is_none()
        );
    }

    #[test]
    fn structures_made_core_are_known_as_such() {
        assert!(promoted(
            vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES.as_raw()
        ));
        assert!(!promoted(
            vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR.as_raw()
        ));
    }

    #[test]
    fn extra_queues_take_a_dedicated_family_first_and_only_what_is_left() {
        let g = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let c = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let t = vk::QueueFlags::TRANSFER;
        let families = [(g, 2), (c, 2), (t, 1)];
        // The host took both graphics queues and the copy one.
        let taken = [(0, 2), (2, 1)];
        let placed = place_queues(
            &families,
            &taken,
            &[vk::QueueFlags::COMPUTE, vk::QueueFlags::COMPUTE, c, t],
        );
        assert_eq!(placed, [Some((1, 0)), Some((1, 1)), None, None]);
        // With graphics queues left, a graphics request takes one.
        let placed = place_queues(&families, &[(0, 1)], &[vk::QueueFlags::GRAPHICS]);
        assert_eq!(placed, [Some((0, 1))]);
    }
}
