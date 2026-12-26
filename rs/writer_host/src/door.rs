//! The door of the host wing: `aw_wing_host` of `aether_writer.h`, the wing a backend hands to `aw_render`.
use crate::Host;
use aether_writers::door::aw_wing;
use aether_writers::unit::wing::render_with;
use aether_writers::unit::wing::Wing;

/// The host wing, as the door reaches it.
static WING: aw_wing = aw_wing {
    facts: Host::FACTS,
    render: render_with::<Host>,
};

/// The host wing.
#[no_mangle]
pub extern "C" fn aw_wing_host() -> *const aw_wing {
    &raw const WING
}
