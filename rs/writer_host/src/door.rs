//! The door of the host arm: `aw_arm_host` of `aether_writer.h`, the arm a backend hands to `aw_render`.
use crate::Host;
use aether_writers::door::aw_arm;
use aether_writers::unit::arm::render_with;
use aether_writers::unit::arm::Arm;

/// The host arm, as the door reaches it.
static ARM: aw_arm = aw_arm {
    facts: Host::FACTS,
    render: render_with::<Host>,
};

/// The host arm.
#[no_mangle]
pub extern "C" fn aw_arm_host() -> *const aw_arm {
    &raw const ARM
}
