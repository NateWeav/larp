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
