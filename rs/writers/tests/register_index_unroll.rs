//! A loop with a constant trip count whose counter indexes a value held in registers is written with `#pragma unroll` on the
//! device and without it on the host; a loop whose counter indexes only a plane is written without it by both.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Role};
use aether_writers::unit::wing::render_with;
use common::{leaf, make, op, slot, Fixture};
use raptor_door::decl::rx_ctx;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, CString};
use stored::stored;
use writer_device::Device;
use writer_host::Host;

extern "C" {
    fn rx_make(
        ctx: *mut rx_ctx,
        cls: *const c_char,
        dtype: *const c_char,
        shape: *const i64,
        rank: usize,
        tag: *const c_char,
        ops: *const u32,
        nops: usize,
        fields_kt: *const c_char,
        n: usize,
        out: *mut u32,
    ) -> i32;
    fn rx_new_loop(
        ctx: *mut rx_ctx,
        index: u32,
        carries: *const u32,
        ncarries: usize,
        inits: *const u32,
        nexts: *const u32,
        start: i64,
        stop: i64,
        step: i64,
        body_sinks: *const u32,
        nsinks: usize,
        exit_cond: *const u32,
        exit_values: *const u32,
        nexit: usize,
        count: *const u32,
        count_tail: i32,
        dynamic: *const c_char,
        out: *mut u32,
    ) -> i32;
}

/// The trips of every loop here, and the width of the held value.
const TRIPS: i64 = 24;

/// A node of the class over the operands, of rank one and width `TRIPS` when `wide`.
fn node(c: RxCtxPtr, class: &str, dtype: &str, wide: bool, ops: &[u32], fields: &str) -> u32 {
    let (class, dtype) = (CString::new(class).unwrap(), CString::new(dtype).unwrap());
    let shape = [TRIPS];
    let mut out = u32::MAX;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.raw(),
            class.as_ptr(),
            dtype.as_ptr(),
            shape.as_ptr(),
            usize::from(wide),
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr().cast(),
            fields.len(),
            &mut out,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    out
}

/// The loop over `TRIPS` trips with one carry `carry` from `init` to `next`, indexed by `index`.
fn counted(c: RxCtxPtr, index: u32, carry: u32, init: u32, next: u32) -> u32 {
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [carry].as_ptr(),
            1,
            [init].as_ptr(),
            [next].as_ptr(),
            0,
            TRIPS,
            1,
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            &mut lp,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    lp
}

/// `y = sum(v)` after `for j in range(24): v = v.add_at(j, x)` from a zero row held in registers, over a real uniform `x`.
fn register_row() -> Fixture {
    let slots = vec![slot(Role::Uniform, "x", Dtype::F64, 1)];
    let mut f = stored("Float64", slots, |c, real| {
        let x = leaf(c, "uniform", "x", real, 1);
        let index = make(
            c,
            "LoopIndex",
            "i32",
            &[],
            "(('depth', 0), ('name', 'j'), ('bounds', None))",
        );
        let carry = node(
            c,
            "LoopCarry",
            real,
            true,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'v'))",
        );
        let nil = make(c, "Const", real, &[], "(('literal', 0.0),)");
        let zero = node(
            c,
            "Op",
            real,
            true,
            &[nil],
            "(('kind', 'splat'), ('literal', None))",
        );
        let next = node(
            c,
            "Op",
            real,
            true,
            &[carry, index, x],
            "(('kind', 'add_at'), ('literal', None))",
        );
        let lp = counted(c, index, carry, zero, next);
        let row = node(c, "LoopValue", real, true, &[lp], "(('literal', 0),)");
        op(c, "sum", real, &[row])
    });
    // a store at a run-time index is costed for either width of the scalar
    f.unit.machine.select_weight.float32 = Some(1.5);
    // a row of 24 is held in registers only in a build whose fold threshold reaches it; past the threshold the held plan
    // places it in a plane
    f.unit.build.form.rolled_fold_min = 32;
    f.unit.build.form.lean_width = Some(8);
    f
}

/// `y = s` after `for j in range(24): s = s + x[j]` from `s = 0`, over a real plane `x` of 24 elements.
fn plane_row() -> Fixture {
    let mut slots = vec![slot(Role::PlaneIn, "x", Dtype::F64, 1)];
    slots[0].shape = vec![TRIPS];
    stored("Float64", slots, |c, real| {
        let x = node(
            c,
            "Leaf",
            real,
            true,
            &[],
            "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 1), ('sorted', False))",
        );
        let index = make(
            c,
            "LoopIndex",
            "i32",
            &[],
            "(('depth', 0), ('name', 'j'), ('bounds', None))",
        );
        let carry = make(
            c,
            "LoopCarry",
            real,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 's'))",
        );
        let zero = make(c, "Const", real, &[], "(('literal', 0.0),)");
        let at = op(c, "component_at", real, &[x, index]);
        let next = op(c, "add", real, &[carry, at]);
        let lp = counted(c, index, carry, zero, next);
        make(c, "LoopValue", real, &[lp], "(('literal', 0),)")
    })
}

/// The line before the first header of a counted loop of the unit (its counter is named `hawk_k...`).
fn line_before_for(text: &str) -> &str {
    let lines: Vec<&str> = text.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.trim_start().starts_with("for (std::int32_t hawk_k"))
        .unwrap_or_else(|| panic!("no loop in\n{text}"));
    lines[at - 1].trim()
}

/// The text of the unit written by the wing `A`.
fn text_of<A: aether_writers::unit::wing::BodyWing>(f: &Fixture, unit: &str) -> String {
    render_with::<A>(f.ctx, f.walk, unit.as_bytes())
        .unwrap_or_else(|why| panic!("{why}"))
        .text
}

/// Oracle: the source's loop indexes a row held in registers; the device's line before the `for` is the pragma.
#[test]
fn a_device_loop_indexing_a_register_row_is_unrolled() {
    let f = register_row();
    let text = text_of::<Device>(&f, &f.device_json());
    assert_eq!(line_before_for(&text), "#pragma unroll", "{text}");
}

/// Oracle: the same kernel for the host has no unroll statement before its loop, nor anywhere in the text.
#[test]
fn a_host_loop_indexing_a_register_row_has_no_pragma() {
    let f = register_row();
    let text = text_of::<Host>(&f, &f.unit.to_json());
    assert_ne!(line_before_for(&text), "#pragma unroll", "{text}");
    assert!(!text.contains("#pragma unroll"), "{text}");
}

/// Oracle: a loop whose counter indexes only a plane is not unrolled by either wing.
#[test]
fn a_loop_indexing_only_a_plane_has_no_unroll_pragma() {
    let f = plane_row();
    for (wing, text) in [
        ("device", text_of::<Device>(&f, &f.device_json())),
        ("host", text_of::<Host>(&f, &f.unit.to_json())),
    ] {
        assert_ne!(line_before_for(&text), "#pragma unroll", "{wing}: {text}");
    }
}
