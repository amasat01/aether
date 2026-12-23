//! The forward derivative of a group kernel that reads its scratch at a shifted, clamped lane: the shifted lane is one integer
//! value both the value and the derivative read, so the writer declares it once, and the helper its text calls brings the
//! integer helpers' header into the unit.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;

use aether_contract::types::{Dtype, Role};
use aether_writers::unit::wing::render_with;
use common::{context, fixture, leaf, make, op, slot, Fixture};
use raptor_door::safe::RxCtxPtr;
use writer_device::Device;
use writer_host::Host;

/// The scratch `name` of 8 samples.
fn scratch(c: RxCtxPtr, name: &str) -> u32 {
    make(
        c,
        "Scratch",
        "f64",
        &[],
        &format!("(('kind', 'scratch'), ('role', 'scratch'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', (('rank', 8),)))"),
    )
}

/// `name[rank] = value`.
fn fill(c: RxCtxPtr, name: &str, value: u32, rank: u32) -> u32 {
    make(
        c,
        "Update",
        "f64",
        &[value, rank],
        &format!("(('kind', 'update'), ('role', 'scratch'), ('name', '{name}'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', (('rank', 8),)))"),
    )
}

/// `out = value` into the plane `name`.
fn store(c: RxCtxPtr, name: &str, value: u32) -> u32 {
    make(
        c,
        "Assign",
        "f64",
        &[value],
        &format!("(('kind', 'assign'), ('role', 'mutable'), ('name', '{name}'), ('axes', ()))"),
    )
}

/// In a count group of 8 lanes, `t[rank] = x * x`, `dt[rank] = 2 * x * dx`, then at the lane `j = rank - 3` clamped to the
/// group after a barrier: `y = x * t[j]` and its derivative `dy = dx * t[j] + x * dt[j]`.
fn shifted_clamp_jvp() -> Fixture {
    let c = context();
    let (x, dx) = (
        leaf(c, "plane_in", "x", "f64", 2),
        leaf(c, "plane_in", "dx", "f64", 3),
    );
    let (t, dt) = (scratch(c, "t"), scratch(c, "dt"));
    let rank = make(c, "GroupRank", "i32", &[], "()");
    let square = op(c, "mul", "f64", &[x, x]);
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let twice = op(c, "mul", "f64", &[two, x]);
    let slope = op(c, "mul", "f64", &[twice, dx]);
    let shift = make(c, "Const", "i32", &[], "(('literal', -3),)");
    let lane = op(c, "add", "i32", &[rank, shift]);
    let at = |s: u32| {
        make(
            c,
            "At",
            "f64",
            &[s, lane],
            "(('kind', 'at'), ('literal', None), ('edge', 'clamp'))",
        )
    };
    let (read_t, read_dt) = (at(t), at(dt));
    let value = op(c, "mul", "f64", &[x, read_t]);
    let carried = op(c, "mul", "f64", &[dx, read_t]);
    let moved = op(c, "mul", "f64", &[x, read_dt]);
    let tangent = op(c, "add", "f64", &[carried, moved]);
    let barrier = make(c, "Barrier", "bool", &[], "()");
    let body = [
        fill(c, "t", square, rank),
        fill(c, "dt", slope, rank),
        barrier,
        store(c, "y", value),
        store(c, "dy", tangent),
    ];
    let group = make(
        c,
        "Group",
        "bool",
        &[],
        &format!(
            "(('membership', 'count'), ('count', 8), ('grid', ()), ('axes', ()), ('max_size', None), ('scratch', (#{t}, #{dt})), ('body_sinks', ({})))",
            body.map(|n| format!("#{n},")).concat()
        ),
    );
    let slots = vec![
        slot(Role::Mutable, "y", Dtype::F64, 0),
        slot(Role::Mutable, "dy", Dtype::F64, 1),
        slot(Role::PlaneIn, "x", Dtype::F64, 2),
        slot(Role::PlaneIn, "dx", Dtype::F64, 3),
    ];
    fixture(c, vec![group], "Float64", slots)
}

/// Oracle: the text calls `aether::integer::add` for the shifted sample, and `aether/integer/integer.h` declares it; a text
/// that calls a helper must include its header.
#[test]
fn a_shifted_sample_both_derivative_reads_share_brings_the_integer_header() {
    let f = shifted_clamp_jvp();
    let (unit, device) = (f.unit.to_json(), f.device_json());
    for (wing, written) in [
        ("host", render_with::<Host>(f.ctx, f.walk, unit.as_bytes())),
        (
            "device",
            render_with::<Device>(f.ctx, f.walk, device.as_bytes()),
        ),
    ] {
        let text = written.unwrap_or_else(|why| panic!("{wing}: {why}")).text;
        assert!(
            text.contains("aether::integer::add<std::int32_t>"),
            "{wing}: {text}"
        );
        assert!(
            text.contains("#include \"aether/integer/integer.h\""),
            "{wing}: {text}"
        );
    }
}

/// Oracle: the core's own group record (`unit::group`) of the group among the unit's sinks, its node, work arrays and hoisted
/// planes, as the header's JSON members, asked before any unit record exists.
#[test]
fn the_group_planes_call_answers_the_core_s_group_record() {
    use aether_writers::unit::group;
    let f = shifted_clamp_jvp();
    let node = group::of(f.ctx, f.walk, &f.unit).unwrap().expect("a group");
    let planes: Vec<String> = group::hoisted_planes(f.ctx, &f.unit.sinks, node)
        .unwrap()
        .iter()
        .map(|h| {
            format!(
                r#"{{"role":"{}","name":"{}","rank":{},"written":{}}}"#,
                h.role, h.name, h.rank, h.written
            )
        })
        .collect();
    assert!(group::work_arrays(f.ctx, node).unwrap().is_empty());
    assert_eq!(planes.len(), 4);
    let want = format!(
        r#"{{"group":{node},"work_arrays":[],"hoisted_planes":[{}]}}"#,
        planes.join(",")
    );
    let sinks = format!(
        "[{}]",
        f.unit
            .sinks
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut out = aether_writers::door::aw_text {
        bytes: std::ptr::null_mut(),
        len: 0,
    };
    // SAFETY: the context is live, the sinks text is valid for its length and `out` is valid for one write.
    let status = unsafe {
        aether_writers::door::aw_group_planes(
            f.ctx.raw(),
            sinks.as_ptr().cast(),
            sinks.len(),
            node,
            &mut out,
        )
    };
    // SAFETY: the door answered `len` bytes at `bytes`.
    let got = unsafe { std::slice::from_raw_parts(out.bytes.cast::<u8>(), out.len) }.to_vec();
    // SAFETY: the text was answered by the door and is released once.
    unsafe { aether_writers::door::aw_text_free(&mut out) };
    assert_eq!((status, String::from_utf8(got).unwrap()), (0, want));
}
