//! A thread box the unit's text cannot hold is dropped once, in the writer core, before any wing renders: a compensated sum and
//! a walk that reads a terminated flag are written as plain units, and the answer states no box.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Role, SinkPolicy, ThreadBox, Unit};
use aether_writers::unit::entry::lowered;
use aether_writers::unit::wing::render_with;
use common::{leaf, op, slot, Fixture};
use stored::stored;
use writer_host::Host;

/// `y = exp(x)` over a real plane `x`, with a walk that also holds a terminated flag when `terminated` is true.
fn fixture(terminated: bool) -> Fixture {
    let mut slots = vec![slot(Role::PlaneIn, "x", Dtype::F64, 1)];
    if terminated {
        slots.push(slot(Role::Terminated, "done", Dtype::F64, 2));
    }
    stored("Float64", slots, |c, real| {
        let x = leaf(c, "plane_in", "x", real, 1);
        op(c, "exp", real, &[x])
    })
}

/// The compensated sum policy over a correction plane.
fn compensated() -> SinkPolicy {
    SinkPolicy::Compensated {
        plane: "y_correction".into(),
        output_slot: None,
        output_names: vec![],
    }
}

/// The unit of the fixture with the box of two lanes per thread stated.
fn boxed(f: &Fixture) -> Unit {
    let mut unit = f.unit.clone();
    unit.thread_box = Some(ThreadBox {
        axis: Some(0),
        t: 2,
        stride: 1,
    });
    unit
}

/// Oracle: the unit's own words: the unit as the caller states it (a box, and a compensated sum or a terminated flag) is
/// read by the core's first step, and the unit the wings see has no box; a unit with neither keeps its box.
#[test]
fn a_box_the_text_cannot_hold_is_dropped_before_render() {
    let plain = fixture(false);
    let mut with_sum = boxed(&plain);
    with_sum.kind.sink = compensated();
    let flagged = fixture(true);
    let with_flag = boxed(&flagged);
    for (what, f, unit) in [
        ("a compensated sum", &plain, with_sum),
        ("a terminated flag", &flagged, with_flag),
    ] {
        let read = lowered(f.ctx, f.walk, &unit.to_json()).expect("a unit");
        assert_eq!(read.unit.thread_box, None, "{what}");
        let own = render_with::<Host>(f.ctx, f.walk, unit.to_json().as_bytes()).expect("a render");
        let mut unboxed = unit.clone();
        unboxed.thread_box = None;
        let reference = render_with::<Host>(f.ctx, f.walk, unboxed.to_json().as_bytes())
            .expect("a render without the box");
        assert_eq!(own.meta.thread_box, None, "{what}");
        assert_eq!(own.text, reference.text, "{what}");
    }
    let kept = boxed(&plain);
    let read = lowered(plain.ctx, plain.walk, &kept.to_json()).expect("a unit");
    assert_eq!(read.unit.thread_box, kept.thread_box);
}
