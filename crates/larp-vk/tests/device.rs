//! The device on this machine's card. Passes without one: a machine with
//! no Vulkan loader, or no adapter the host runs on, has nothing to check.

use std::sync::Arc;

use larp_vk::{Device, Instance};

/// The instance, or `None` (said on stderr) where this machine has no
/// Vulkan to test on.
fn instance() -> Option<Arc<Instance>> {
    match Instance::new(false) {
        Ok(instance) => Some(Arc::new(instance)),
        Err(e) => {
            eprintln!("skipped: {e:#}");
            None
        }
    }
}

#[test]
fn every_adapter_is_read_and_the_default_one_makes_a_device() {
    let Some(instance) = instance() else { return };
    let adapters = instance.adapters().expect("the adapters are listed");
    for a in &adapters {
        eprintln!(
            "{}: {:?}, {} ({}), link {:?}, scope {:?}, missing {:?}",
            a.name,
            a.kind,
            a.driver_name,
            a.driver_info,
            a.caps.link_mode(),
            a.identity.scope(false),
            a.caps.missing()
        );
    }
    let adapter = match instance.default_adapter() {
        Ok(adapter) => adapter,
        Err(e) => {
            eprintln!("skipped: {e:#}");
            return;
        }
    };
    let device =
        Device::new(instance.clone(), adapter).expect("the default adapter makes a device");
    assert!(device.caps().missing().is_empty());
    device.wait_idle().expect("an idle device");
}

/// What decides the host before a device is made asks whether the host runs
/// on an adapter by its LUID: yes for the adapter a device is made on, and
/// an error that says why for a LUID no Vulkan adapter has.
#[test]
fn runs_on_answers_for_an_adapter_by_luid_without_a_device() {
    let instance = match Instance::new(false) {
        Ok(instance) => instance,
        Err(e) => {
            eprintln!("skipped: {e:#}");
            return;
        }
    };
    let adapter = match instance.default_adapter() {
        Ok(adapter) => adapter,
        Err(e) => {
            eprintln!("skipped: {e:#}");
            return;
        }
    };
    let Some(luid) = adapter.luid else {
        eprintln!("skipped: the default adapter has no LUID");
        return;
    };
    let requirements = larp_vk::vendor::Requirements::default();
    larp_vk::d3d12::runs_on(luid, &requirements).expect("the default adapter runs the host");
    let none = [0xa5; 8];
    assert_ne!(luid, none);
    let why = larp_vk::d3d12::runs_on(none, &requirements).expect_err("no adapter has this LUID");
    assert!(format!("{why:#}").contains("no Vulkan adapter has that LUID"), "{why:#}");
}
