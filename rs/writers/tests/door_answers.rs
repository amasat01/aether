//! The door's answers read back by the contract's readers: the record `aw_wing_facts` answers for each wing and the facts object
//! `aw_render` answers for a unit each wing writes are, read by `aether_contract`, the wing's own values.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::answer::read_render_facts;
use aether_contract::types::{Dtype, Role};
use aether_contract::wing::WingFacts;
use aether_writers::door::{
    aw_render, aw_text, aw_text_free, aw_wing, aw_wing_facts, aw_written, aw_written_free,
};
use common::{leaf, op, slot};
use stored::stored;

/// The wings of the door, each with its name.
fn wings() -> [(&'static str, *const aw_wing); 3] {
    [
        ("host", writer_host::door::aw_wing_host()),
        ("device", writer_device::door::aw_wing_device()),
        ("c", writer_c::door::aw_wing_c()),
    ]
}

/// The bytes of a text the door answered, as text.
///
/// # Safety
/// `text` is a text the door answered and not released since.
unsafe fn text_of(text: &aw_text) -> String {
    // SAFETY: the caller states the door answered `len` bytes at `bytes`.
    let bytes = unsafe { std::slice::from_raw_parts(text.bytes.cast::<u8>(), text.len) };
    String::from_utf8(bytes.to_vec()).expect("utf-8")
}

/// Oracle: each wing's own constant record: the text the door answers for it, read by `WingFacts::from_json`, is that record.
#[test]
fn the_facts_each_wing_answers_read_back_are_the_wing_s_own_record() {
    for (name, wing) in wings() {
        let mut out = aw_text {
            bytes: std::ptr::null_mut(),
            len: 0,
        };
        // SAFETY: `wing` is a static wing and `out` is valid for one write.
        assert_eq!(unsafe { aw_wing_facts(wing, &mut out) }, 0, "{name}");
        // SAFETY: the door answered the text and it is released once, after it is read.
        let read = WingFacts::from_json(&unsafe { text_of(&out) });
        // SAFETY: as above.
        unsafe { aw_text_free(&mut out) };
        // SAFETY: `wing` is one of the static wings.
        let own = unsafe { &*wing }.facts;
        assert_eq!(read.as_ref(), Ok(own), "{name}");
    }
}

/// Oracle: the wing's own render of the same unit in memory (`aw_wing.render`): the facts object each wing answers through
/// `aw_render`, read by `read_render_facts`, is that render's `Meta` and `Facts`.
#[test]
fn the_facts_of_a_unit_each_wing_renders_read_back_are_the_wing_s_own_render() {
    let f = stored(
        "Float64",
        vec![slot(Role::PlaneIn, "x", Dtype::F64, 1)],
        |c, real| {
            let x = leaf(c, "plane_in", "x", real, 1);
            op(c, "exp", real, &[x])
        },
    );
    // selects written as branches, which every wing writes: the facts do not depend on the setting
    let unit = f.device_json();
    for (name, wing) in wings() {
        // SAFETY: an all-null record is what the door fills.
        let mut out: aw_written = unsafe { std::mem::zeroed() };
        // SAFETY: the wing is static, the context is live, the unit text is valid for its length and `out` is valid.
        let status = unsafe {
            aw_render(
                wing,
                f.ctx.raw(),
                f.walk,
                unit.as_ptr().cast(),
                unit.len(),
                &mut out,
            )
        };
        // SAFETY: the door answered the facts text; the record is released once, after it is read.
        let facts = unsafe { text_of(&out.facts) };
        // SAFETY: as above.
        unsafe { aw_written_free(&mut out) };
        assert_eq!(status, 0, "{name}: {facts}");
        // SAFETY: `wing` is one of the static wings.
        let own = (unsafe { &*wing }.render)(f.ctx, f.walk, unit.as_bytes())
            .unwrap_or_else(|why| panic!("{name}: {}", why.reason));
        assert_eq!(
            read_render_facts(&facts),
            Ok((own.meta, own.facts)),
            "{name}"
        );
    }
}
