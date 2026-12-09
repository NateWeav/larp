//! Devices made with what vendor SDKs ask for, on every adapter of this
//! machine, with the validation layer where it is installed. Passes
//! without a Vulkan device (said on stderr).

use std::sync::Arc;

use larp_vk::ash::vk;
use larp_vk::vendor::{self, QueueRequest, Requirements, amd};
use larp_vk::{Adapter, Device, Instance};

/// An instance with `requirements` (with validation where installed),
/// and its adapters the host runs on; `None` (said) where there is none.
fn adapters(requirements: &Requirements) -> Option<(Arc<Instance>, Vec<Adapter>, bool)> {
    let (instance, validation) = match Instance::with_requirements(true, requirements) {
        Ok(i) => (i, true),
        Err(e) => {
            eprintln!("validation skipped: {e:#}");
            match Instance::with_requirements(false, requirements) {
                Ok(i) => (i, false),
                Err(e) => {
                    eprintln!("skipped: {e:#}");
                    return None;
                }
            }
        }
    };
    let instance = Arc::new(instance);
    let adapters: Vec<Adapter> = instance
        .adapters()
        .ok()?
        .into_iter()
        .filter(|a| a.caps.missing().is_empty())
        .collect();
    if adapters.is_empty() {
        eprintln!("skipped: no adapter the host runs on");
        return None;
    }
    Some((instance, adapters, validation))
}

fn no_new_validation_errors(before: u64) {
    assert_eq!(
        larp_vk::instance::validation_errors(),
        before,
        "the vulkan validation layer reported errors:\n{}",
        larp_vk::instance::validation_messages().join("\n")
    );
}

#[test]
fn every_adapter_reports_what_it_offers_and_makes_a_device_with_all_of_it() {
    let Some((instance, adapters, _)) = adapters(&Requirements::default()) else {
        return;
    };
    for a in adapters {
        eprintln!("{} ({}): {:#?}", a.name, a.driver_info, a.caps);
        let before = larp_vk::instance::validation_errors();
        let device = Device::new(instance.clone(), a).expect("a device");
        device.wait_idle().expect("idle");
        drop(device);
        no_new_validation_errors(before);
    }
}

#[test]
fn amds_requirements_are_granted_where_offered_and_nowhere_else() {
    let Some((instance, adapters, _)) = adapters(&amd::all()) else {
        return;
    };
    let requirements = amd::all();
    for a in adapters {
        let name = a.name.clone();
        let before = larp_vk::instance::validation_errors();
        let device = Device::with_requirements(instance.clone(), a, &requirements)
            .expect("a device with what AMD's SDKs ask for");
        let granted = device.granted();
        eprintln!(
            "{name}: extensions {:?}, features {:?}",
            granted.device_extensions,
            granted
                .features
                .iter()
                .map(|f| f.as_ref().map(|f| f.name))
                .collect::<Vec<_>>()
        );
        assert_eq!(granted.features.len(), requirements.features.len());
        // A structure is granted only with its extension.
        for (request, got) in requirements.features.iter().zip(&granted.features) {
            if got.is_some() {
                let ext = request.extension.expect("a structure of an extension");
                assert!(granted.has_device_extension(ext), "{}", request.name);
            }
        }
        // FidelityFX's context is the device's own handles.
        let ffx = amd::ffx_device_context(&device);
        assert_eq!(ffx.device, device.raw().handle());
        assert_eq!(ffx.physical_device, device.adapter.physical);
        // What frame generation needs of the card, said.
        let fg = amd::frame_generation_format(&device);
        eprintln!("{name}: loads R16G16B16A16_UNORM storage images: {fg}");
        // Anti-Lag where it was granted: a few frames of it.
        match amd::AntiLag::new(&device, amd::AntiLagMode::On) {
            Some(anti_lag) => {
                for frame in 1..=3 {
                    anti_lag.input(frame);
                    anti_lag.present(frame);
                }
                anti_lag.set(amd::AntiLagMode::Off, 0);
                assert_eq!(anti_lag.mode(), amd::AntiLagMode::Off);
                anti_lag.input(4);
                anti_lag.present(4);
                eprintln!("{name}: Anti-Lag 2 called");
            }
            None => {
                assert!(
                    granted
                        .feature::<amd::PhysicalDeviceAntiLagFeaturesAMD<'static>>()
                        .is_none()
                );
                eprintln!("skipped on {name}: no VK_AMD_anti_lag");
            }
        }
        device.wait_idle().expect("idle");
        drop(device);
        no_new_validation_errors(before);
    }
}

#[test]
fn a_vendor_queue_is_made_where_a_family_has_one_left() {
    let requirements = Requirements {
        queues: vec![QueueRequest {
            name: "a vendor's compute queue",
            flags: vk::QueueFlags::COMPUTE,
            priority: 0.5,
        }],
        ..Requirements::default()
    };
    let Some((instance, adapters, _)) = adapters(&requirements) else {
        return;
    };
    for a in adapters {
        let name = a.name.clone();
        let before = larp_vk::instance::validation_errors();
        let device = Device::with_requirements(instance.clone(), a, &requirements)
            .expect("a device with a vendor queue");
        match (device.granted().queues[0], device.vendor_queue(0)) {
            (Some((family, _)), Some(queue)) => {
                assert_eq!(queue.family, family);
                assert!(queue.flags.contains(vk::QueueFlags::COMPUTE));
                // The host's queues are not the vendor's.
                queue.with(|q| {
                    for host in device.queues() {
                        host.with(|h| assert_ne!(h, q));
                    }
                });
                eprintln!("{name}: a vendor queue of family {family}");
            }
            (None, None) => eprintln!("{name}: no compute queue left"),
            other => panic!("granted and made disagree: {:?}", other.0),
        }
        device.wait_idle().expect("idle");
        drop(device);
        no_new_validation_errors(before);
    }
}

#[test]
fn a_structure_made_core_is_refused_and_the_device_still_made() {
    let requirements = Requirements {
        features: vec![vendor::feature_request!(
            vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
            None,
            shader_float16
        )],
        ..Requirements::default()
    };
    let Some((instance, adapters, _)) = adapters(&requirements) else {
        return;
    };
    for a in adapters {
        let before = larp_vk::instance::validation_errors();
        let device = Device::with_requirements(instance.clone(), a, &requirements)
            .expect("a device without the refused structure");
        assert!(device.granted().features[0].is_none());
        drop(device);
        no_new_validation_errors(before);
    }
}
