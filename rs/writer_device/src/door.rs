//! The door of the device arm: `aw_arm_device` of `aether_writer.h`, the arm a backend hands to `aw_render`.
use crate::Device;
use aether_writers::door::aw_arm;
use aether_writers::unit::arm::render_with;
use aether_writers::unit::arm::Arm;

/// The device arm, as the door reaches it.
static ARM: aw_arm = aw_arm {
    facts: Device::FACTS,
    render: render_with::<Device>,
};

/// The device arm.
#[no_mangle]
pub extern "C" fn aw_arm_device() -> *const aw_arm {
    &raw const ARM
}
