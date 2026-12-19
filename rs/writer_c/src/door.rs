//! The door of the c arm: `aw_arm_c` of `aether_writer.h`, the arm a backend hands to `aw_render`.
use crate::C;
use aether_writers::door::aw_arm;
use aether_writers::unit::arm::Arm;

/// The c arm, as the door reaches it.
static ARM: aw_arm = aw_arm {
    facts: C::FACTS,
    render: crate::render,
};

/// The c arm.
#[no_mangle]
pub extern "C" fn aw_arm_c() -> *const aw_arm {
    &raw const ARM
}
