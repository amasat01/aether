//! The door of the c wing: `aw_wing_c` of `aether_writer.h`, the wing a backend hands to `aw_render`.
use crate::C;
use aether_writers::door::aw_wing;
use aether_writers::unit::wing::Wing;

/// The c wing, as the door reaches it.
static WING: aw_wing = aw_wing {
    facts: C::FACTS,
    render: crate::render,
};

/// The c wing.
#[no_mangle]
pub extern "C" fn aw_wing_c() -> *const aw_wing {
    &raw const WING
}
