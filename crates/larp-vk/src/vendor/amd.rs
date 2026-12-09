//! AMD: what FidelityFX and Anti-Lag 2 need of the device.
//!
//! **FidelityFX on Vulkan.** Its backend (FSR SDK 2.4.0, `ffx_vk.cpp`
//! `GetDeviceCapabilitiesVK`, and the extension names in its upscaler and
//! frame generation libraries) looks through the device extensions the
//! driver lists and asks the driver for their features: it then uses
//! what the *driver offers*, not what the device was made with. So every
//! one of them must be enabled where offered, or it uses what is off:
//!
//! | it reads | enabled by |
//! |---|---|
//! | `VK_EXT_subgroup_size_control` (wave 64) | the host (core 1.3, `subgroupSizeControl`) |
//! | `VK_KHR_shader_float16_int8` (`shaderFloat16`) | the host (core 1.2, [`crate::Caps::shader_float16`]) |
//! | `VK_KHR_synchronization2` | the host (core 1.3, required) |
//! | `VK_EXT_descriptor_indexing` (`shaderStorageBufferArrayNonUniformIndexing`) | the host (core 1.2, required) |
//! | `VK_KHR_dedicated_allocation` | core 1.1: nothing to enable |
//! | `VK_KHR_acceleration_structure` | the host ([`crate::Caps::acceleration_structure`]) |
//! | `VK_AMD_buffer_marker` | the host ([`crate::Caps::buffer_marker`]) |
//! | `vulkanMemoryModel`, `variablePointers`, `storageBuffer16BitAccess` (declared by its shaders) | the host (cores 1.2 and 1.1, [`crate::Caps::vulkan_memory_model`]) |
//! | `VK_AMD_device_coherent_memory` (`deviceCoherentMemory`) | [`fidelityfx`] |
//! | `VK_KHR_cooperative_matrix` (`cooperativeMatrix`) | [`fidelityfx`] |
//! | `VK_EXT_shader_float8` (`shaderFloat8`, `shaderFloat8CooperativeMatrix`) | [`fidelityfx`] |
//!
//! It is created on the device with [`ffx_device_context`] (what
//! `ffxCreateBackendVKDesc` takes); its dispatches are the D3D12 layer's.
//!
//! **Anti-Lag 2** (`VK_AMD_anti_lag`): the feature in [`anti_lag`], and
//! [`AntiLag`] to call it each frame.
//!
//! `VK_EXT_shader_float8` and `VK_AMD_anti_lag` are newer than `ash`
//! 0.38 (Vulkan 1.3.281): their structures, enums and function are
//! declared here by hand from `vulkan_core.h` of header version 1.4.363.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use ash::vk;

use super::{Requirements, feature_request};
use crate::Device;

/// `VK_EXT_shader_float8`.
pub const SHADER_FLOAT8_NAME: &CStr = c"VK_EXT_shader_float8";
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT`.
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_567_000);

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceShaderFloat8FeaturesEXT<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_float8: vk::Bool32,
    pub shader_float8_cooperative_matrix: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceShaderFloat8FeaturesEXT<'_> {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
            p_next: std::ptr::null_mut(),
            shader_float8: vk::FALSE,
            shader_float8_cooperative_matrix: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

// SAFETY: the structure type of this structure, as the header gives it.
unsafe impl vk::TaggedStructure for PhysicalDeviceShaderFloat8FeaturesEXT<'_> {
    const STRUCTURE_TYPE: vk::StructureType =
        STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
}
// SAFETY: the header's `structextends` for it.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceShaderFloat8FeaturesEXT<'_> {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceShaderFloat8FeaturesEXT<'_> {}

/// `VK_AMD_anti_lag`.
pub const ANTI_LAG_NAME: &CStr = c"VK_AMD_anti_lag";
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD` and the
/// two structures of `vkAntiLagUpdateAMD`.
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD: vk::StructureType =
    vk::StructureType::from_raw(1_000_476_000);
pub const STRUCTURE_TYPE_ANTI_LAG_DATA_AMD: vk::StructureType =
    vk::StructureType::from_raw(1_000_476_001);
pub const STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD: vk::StructureType =
    vk::StructureType::from_raw(1_000_476_002);

/// `VkPhysicalDeviceAntiLagFeaturesAMD`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceAntiLagFeaturesAMD<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub anti_lag: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceAntiLagFeaturesAMD<'_> {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD,
            p_next: std::ptr::null_mut(),
            anti_lag: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

// SAFETY: as for the float8 structure.
unsafe impl vk::TaggedStructure for PhysicalDeviceAntiLagFeaturesAMD<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD;
}
// SAFETY: as above.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceAntiLagFeaturesAMD<'_> {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceAntiLagFeaturesAMD<'_> {}

/// `VkAntiLagModeAMD`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiLagMode {
    /// `VK_ANTI_LAG_MODE_DRIVER_CONTROL_AMD`: as the driver's settings say.
    DriverControl = 0,
    /// `VK_ANTI_LAG_MODE_ON_AMD`.
    On = 1,
    /// `VK_ANTI_LAG_MODE_OFF_AMD`.
    Off = 2,
}

/// `VkAntiLagStageAMD`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiLagStage {
    /// `VK_ANTI_LAG_STAGE_INPUT_AMD`: before the frame's input is read.
    Input = 0,
    /// `VK_ANTI_LAG_STAGE_PRESENT_AMD`: before the frame is presented.
    Present = 1,
}

/// `VkAntiLagPresentationInfoAMD`.
#[repr(C)]
pub struct AntiLagPresentationInfoAMD {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub stage: AntiLagStage,
    pub frame_index: u64,
}

/// `VkAntiLagDataAMD`.
#[repr(C)]
pub struct AntiLagDataAMD {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub mode: AntiLagMode,
    pub max_fps: u32,
    pub p_presentation_info: *const AntiLagPresentationInfoAMD,
}

/// `PFN_vkAntiLagUpdateAMD`.
pub type PfnAntiLagUpdateAMD = unsafe extern "system" fn(vk::Device, *const AntiLagDataAMD);

/// What FidelityFX's Vulkan backend reads and the host does not enable
/// itself (the module's table).
pub fn fidelityfx() -> Requirements {
    Requirements {
        device_extensions: vec![
            ash::amd::device_coherent_memory::NAME,
            ash::khr::cooperative_matrix::NAME,
            SHADER_FLOAT8_NAME,
        ],
        features: vec![
            feature_request!(
                vk::PhysicalDeviceCoherentMemoryFeaturesAMD<'static>,
                Some(ash::amd::device_coherent_memory::NAME),
                device_coherent_memory
            ),
            feature_request!(
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
                Some(ash::khr::cooperative_matrix::NAME),
                cooperative_matrix
            ),
            feature_request!(
                PhysicalDeviceShaderFloat8FeaturesEXT<'static>,
                Some(SHADER_FLOAT8_NAME),
                shader_float8,
                shader_float8_cooperative_matrix
            ),
        ],
        ..Requirements::default()
    }
}

/// Anti-Lag 2's feature.
pub fn anti_lag() -> Requirements {
    Requirements {
        device_extensions: vec![ANTI_LAG_NAME],
        features: vec![feature_request!(
            PhysicalDeviceAntiLagFeaturesAMD<'static>,
            Some(ANTI_LAG_NAME),
            anti_lag
        )],
        ..Requirements::default()
    }
}

/// Everything AMD's SDKs here use.
pub fn all() -> Requirements {
    fidelityfx().merge(anti_lag())
}

/// FidelityFX's `VkDeviceContext` (`ffx_api_vk.h`): what
/// `ffxCreateBackendVKDesc` takes, as raw handles.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxDeviceContext {
    pub device: vk::Device,
    pub physical_device: vk::PhysicalDevice,
    pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

/// The device as FidelityFX is created on it. The handles are the
/// device's: valid while it lives, which the caller keeps it doing for as
/// long as the FidelityFX context.
pub fn ffx_device_context(device: &Device) -> FfxDeviceContext {
    FfxDeviceContext {
        device: device.raw().handle(),
        physical_device: device.adapter.physical,
        get_device_proc_addr: device.instance().raw().fp_v1_0().get_device_proc_addr,
    }
}

/// Whether the device has what FidelityFX frame generation requires of the
/// card: storage images of `R16G16B16A16_UNORM` it can load from
/// ("FSR requires a GPU with typed UAV load and `R16G16B16A16_UNORM`
/// support. On Vulkan the equivalent requirement is storage-image load
/// support for `VK_FORMAT_R16G16B16A16_UNORM`",
/// `frame-interpolation-swap-chain.md`, "Limitations", SDK 2.4.0): the
/// format's storage-image feature with optimal tiling, and a load of it
/// without a format in the shader (`VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`,
/// Vulkan 1.3).
pub fn frame_generation_format(device: &Device) -> bool {
    let mut three = vk::FormatProperties3::default();
    let mut props = vk::FormatProperties2::default().push_next(&mut three);
    // SAFETY: a live instance and its physical device; the chain is ours.
    unsafe {
        device.instance().raw().get_physical_device_format_properties2(
            device.adapter.physical,
            vk::Format::R16G16B16A16_UNORM,
            &mut props,
        )
    };
    let f = three.optimal_tiling_features;
    f.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE)
        && f.contains(vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT)
}

/// Anti-Lag 2 on a device made with its feature: [`AntiLag::input`] when
/// the frame's input is read, [`AntiLag::present`] before it is
/// presented, with the same frame number (AMD's guide to the extension:
/// the input call is where the driver waits to cut latency).
///
/// Its calls take no lock: `vkAntiLagUpdateAMD` has no parameter the API
/// asks to be externally synchronized (the registry marks none), so the
/// present stage of one frame may be given on one thread while the input
/// stage of the next waits in the driver on another, as a title's render
/// and update threads give them. The mode and the cap are read at each
/// call and may be set from any thread ([`AntiLag::set`]).
pub struct AntiLag {
    device: Arc<Device>,
    update: PfnAntiLagUpdateAMD,
    /// [`AntiLagMode`] as its value.
    mode: AtomicI32,
    /// A frame rate cap the driver keeps, 0 for none.
    max_fps: AtomicU32,
}

impl AntiLag {
    /// Anti-Lag on `device`, `None` where it was not made with the feature
    /// ([`anti_lag`]).
    pub fn new(device: &Arc<Device>, mode: AntiLagMode) -> Option<Self> {
        let granted = device.granted();
        let on = granted
            .feature::<PhysicalDeviceAntiLagFeaturesAMD<'static>>()
            .is_some_and(|f| f.anti_lag == vk::TRUE);
        if !on || !granted.has_device_extension(ANTI_LAG_NAME) {
            return None;
        }
        // SAFETY: a live device made with the extension; the name is the
        // extension's command.
        let f = unsafe {
            device
                .instance()
                .raw()
                .get_device_proc_addr(device.raw().handle(), c"vkAntiLagUpdateAMD".as_ptr())
        }?;
        Some(Self {
            device: device.clone(),
            // SAFETY: the driver's `vkAntiLagUpdateAMD`, of this signature
            // (`PFN_vkAntiLagUpdateAMD`).
            update: unsafe {
                std::mem::transmute::<unsafe extern "system" fn(), PfnAntiLagUpdateAMD>(f)
            },
            mode: AtomicI32::new(mode as i32),
            max_fps: AtomicU32::new(0),
        })
    }

    /// The mode and the frame rate cap (0 none) the calls from here on
    /// pass.
    pub fn set(&self, mode: AntiLagMode, max_fps: u32) {
        self.mode.store(mode as i32, Ordering::Relaxed);
        self.max_fps.store(max_fps, Ordering::Relaxed);
    }

    /// The mode the calls pass.
    pub fn mode(&self) -> AntiLagMode {
        match self.mode.load(Ordering::Relaxed) {
            0 => AntiLagMode::DriverControl,
            1 => AntiLagMode::On,
            _ => AntiLagMode::Off,
        }
    }

    /// The frame rate cap the calls pass, 0 for none.
    pub fn max_fps(&self) -> u32 {
        self.max_fps.load(Ordering::Relaxed)
    }

    /// Frame `frame`'s input is about to be read: the driver may wait here.
    pub fn input(&self, frame: u64) {
        self.call(AntiLagStage::Input, frame);
    }

    /// Frame `frame` is about to be presented.
    pub fn present(&self, frame: u64) {
        self.call(AntiLagStage::Present, frame);
    }

    fn call(&self, stage: AntiLagStage, frame: u64) {
        let info = AntiLagPresentationInfoAMD {
            s_type: STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD,
            p_next: std::ptr::null_mut(),
            stage,
            frame_index: frame,
        };
        let data = AntiLagDataAMD {
            s_type: STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
            p_next: std::ptr::null(),
            mode: self.mode(),
            max_fps: self.max_fps(),
            p_presentation_info: &info,
        };
        // SAFETY: a live device with the feature; both structures live
        // across the call.
        unsafe { (self.update)(self.device.raw().handle(), &data) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hand_declared_structures_have_the_headers_layout() {
        // `vulkan_core.h` 1.4.363: two `VkBool32` after the header; one.
        assert_eq!(
            size_of::<PhysicalDeviceShaderFloat8FeaturesEXT<'static>>(),
            super::super::HEADER + 8
        );
        assert_eq!(
            std::mem::offset_of!(PhysicalDeviceAntiLagFeaturesAMD<'static>, anti_lag),
            super::super::HEADER
        );
        // sType, pNext, stage, frameIndex (8-aligned).
        assert_eq!(
            std::mem::offset_of!(AntiLagPresentationInfoAMD, frame_index),
            super::super::HEADER + 8
        );
        // sType, pNext, mode, maxFPS, pPresentationInfo.
        assert_eq!(
            std::mem::offset_of!(AntiLagDataAMD, p_presentation_info),
            super::super::HEADER + 8
        );
    }

    #[test]
    fn fidelityfx_asks_for_each_structure_with_its_extension() {
        let r = fidelityfx();
        for f in &r.features {
            let ext = f.extension.expect("a structure of an extension");
            assert!(r.device_extensions.contains(&ext), "{}", f.name);
            assert!(!super::super::promoted(f.s_type), "{}", f.name);
        }
    }
}
