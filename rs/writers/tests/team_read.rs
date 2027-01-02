//! A vector or matrix a team stage left in scratch is read where it lies by the stages after it: no text holds an item of its
//! size, so the local memory of a thread does not grow with the matrix. Each reader is written: a store, an arithmetic
//! operation over it and a store into the scratch of a later stage.
//!
//! The unit is `L = a`, `z = a * 2`, `x = v` over the scratch planes `tm0_a` (`N x N`) and `tm0_v` (`N`), and `a` into `tm1_a`.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;

use aether_contract::refuse::Refusal;
use aether_contract::types::{Dtype, Role, Slot};
use aether_writers::unit::wing::render_with;
use common::{context, fixture, leaf, make, shaped, slot, Fixture};
use raptor_door::decl::rx_ctx;
use raptor_door::safe::{self, RxCtxPtr};
use writer_device::Device;
use writer_host::Host;

extern "C" {
    fn rw_declare_kinds(ctx: *mut rx_ctx) -> i32;
}

/// The sample's own slice of the scratch plane `name`, a value of `shape`.
fn team_read(c: RxCtxPtr, name: &str, shape: &[i64]) -> u32 {
    let plane = leaf(c, "lookup", name, "f64", 0);
    let index = make(c, "SampleIndex", "i64", &[], "()");
    shaped(
        c,
        "TeamRead",
        "f64",
        shape,
        &[plane, index],
        "(('edge', 'unchecked'),)",
    )
}

/// The store of `value` into the sample's own slice of the scratch plane `name`.
fn team_store(c: RxCtxPtr, name: &str, value: u32) -> u32 {
    let index = make(c, "SampleIndex", "i64", &[], "()");
    let fields = format!("(('name', '{name}'),)");
    make(c, "TeamStore", "f64", &[value, index], &fields)
}

/// A slot of a value of `shape`.
fn wide(role: Role, name: &str, index: i64, shape: &[i64]) -> Slot {
    Slot {
        shape: shape.to_vec(),
        ..slot(role, name, Dtype::F64, index)
    }
}

/// The unit over matrices of `n x n`, whose matrix goes into the scratch plane `stored`.
fn unit(n: i64, stored: &str) -> Fixture {
    let c = context();
    // SAFETY: `c` is a live context.
    assert_eq!(
        unsafe { rw_declare_kinds(c.raw()) },
        0,
        "{}",
        safe::last_error(c)
    );
    let (square, line) = ([n, n], [n]);
    let a = team_read(c, "tm0_a", &square);
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let twice = shaped(
        c,
        "Op",
        "f64",
        &square,
        &[a, two],
        "(('kind', 'mul'), ('literal', None))",
    );
    let v = team_read(c, "tm0_v", &line);
    let sinks = vec![
        shaped(c, "Assign", "f64", &square, &[a], "(('name', 'L'),)"),
        shaped(c, "Assign", "f64", &square, &[twice], "(('name', 'z'),)"),
        shaped(c, "Assign", "f64", &line, &[v], "(('name', 'x'),)"),
        team_store(c, stored, a),
    ];
    let mut slots = vec![
        wide(Role::Mutable, "L", 0, &square),
        wide(Role::Mutable, "z", 1, &square),
        wide(Role::Mutable, "x", 2, &line),
        slot(Role::Lookup, "tm0_a", Dtype::F64, 3),
        slot(Role::Lookup, "tm0_v", Dtype::F64, 4),
    ];
    if stored != "tm0_a" {
        slots.push(slot(Role::Lookup, stored, Dtype::F64, 5));
    }
    fixture(c, sinks, "Float64", slots)
}

/// The host's and the device's text of the unit.
fn texts(f: &Fixture) -> [Result<String, Refusal>; 2] {
    [
        render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).map(|r| r.text),
        render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()).map(|r| r.text),
    ]
}

/// The items the text declares with storage of their own, as `<extents>`.
fn items_held(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            line.trim()
                .trim_start_matches("const ")
                .strip_prefix("aether::Item<Real, ")
        })
        .filter_map(|rest| rest.split_once('>'))
        .filter(|(_, after)| !after.starts_with('&'))
        .map(|(extents, _)| extents.to_string())
        .collect()
}

#[test]
fn a_matrix_a_team_stage_left_in_scratch_is_read_in_place_by_every_reader() {
    for n in [8, 128] {
        for text in texts(&unit(n, "tm1_a")) {
            let text = text.unwrap_or_else(|why| panic!("{}", why.reason));
            assert_eq!(items_held(&text), Vec::<String>::new(), "n {n}\n{text}");
            let item = format!("aether::Item<Real, {n}, {n}>");
            assert_eq!(
                text.matches(&format!("aether::itemAt<{item}>(")).count(),
                1,
                "n {n}\n{text}"
            );
        }
    }
}

#[test]
fn a_value_of_a_few_elements_is_still_held_in_registers() {
    for text in texts(&unit(2, "tm1_a")) {
        let text = text.unwrap_or_else(|why| panic!("{}", why.reason));
        assert_eq!(items_held(&text), ["2, 2", "2"], "{text}");
        assert!(!text.contains("aether::itemAt<"), "{text}");
    }
}

#[test]
fn a_read_in_place_of_a_plane_the_same_stage_stores_into_is_refused_by_name() {
    for text in texts(&unit(8, "tm0_a")) {
        let why = text.expect_err("a refusal").reason;
        assert!(
            why.contains(
                "a team read of the scratch plane 'tm0_a', which the same stage stores into"
            ),
            "{why}"
        );
    }
}
