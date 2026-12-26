//! The door of the device wing: `aw_wing_device` of `aether_writer.h`, the wing a backend hands to `aw_render`.
use crate::Device;
use aether_writers::door::aw_wing;
use aether_writers::unit::wing::render_with;
use aether_writers::unit::wing::Wing;

/// The device wing, as the door reaches it.
static WING: aw_wing = aw_wing {
    facts: Device::FACTS,
    render: render_with::<Device>,
};

/// The device wing.
#[no_mangle]
pub extern "C" fn aw_wing_device() -> *const aw_wing {
    &raw const WING
}
