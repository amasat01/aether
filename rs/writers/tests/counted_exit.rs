//! A counted loop with an exit is written by every wing: a `for` whose trips the caller counts at run time and whose body
//! leaves early on a condition is written by the host, device and plain-C writers, each with the exit as a `break`.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/embedded_c.rs"]
mod embedded_c;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Role};
use aether_writers::unit::wing::render_with;
use common::{leaf, make, op, slot, Fixture};
use raptor_door::decl::rx_ctx;
use raptor_door::safe;
use stored::stored;
use writer_device::Device;
use writer_host::Host;

extern "C" {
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
        dynamic: *const std::ffi::c_char,
        out: *mut u32,
    ) -> i32;
}

/// `y = s` after `for j in range(n): s = s + x; if s > 10: break` from `s = 0`, over a real plane `x` and an `i32` uniform
/// `n` that counts the trips (at most 64).
fn counted_with_exit() -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "x", Dtype::F64, 1),
        slot(Role::Uniform, "n", Dtype::integer("i32"), 2),
    ];
    stored("Float64", slots, |c, real| {
        let x = leaf(c, "plane_in", "x", real, 1);
        let n = leaf(c, "uniform", "n", "i32", 2);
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
        let ten = make(c, "Const", real, &[], "(('literal', 10.0),)");
        let next = op(c, "add", real, &[carry, x]);
        let exit = op(c, "gt", "bool", &[carry, ten]);
        let mut lp = u32::MAX;
        // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
        let status = unsafe {
            rx_new_loop(
                c.raw(),
                index,
                [carry].as_ptr(),
                1,
                [zero].as_ptr(),
                [next].as_ptr(),
                0,
                64,
                1,
                std::ptr::null(),
                0,
                &exit,
                [carry].as_ptr(),
                1,
                &n,
                0,
                std::ptr::null(),
                &mut lp,
            )
        };
        assert_eq!(status, 0, "{}", safe::last_error(c));
        make(c, "LoopValue", real, &[lp], "(('literal', 0),)")
    })
}

/// Oracle: the source's loop is counted by the uniform `n` (its field `uni_n`) and its exit is a `break`, in every wing's text.
#[test]
fn a_counted_loop_with_an_exit_is_written_by_every_wing() {
    let f = counted_with_exit();
    let unit = f.unit.to_json();
    let texts = [
        ("host", render_with::<Host>(f.ctx, f.walk, unit.as_bytes())),
        (
            "device",
            render_with::<Device>(f.ctx, f.walk, unit.as_bytes()),
        ),
        ("c", writer_c::render(f.ctx, f.walk, unit.as_bytes())),
    ];
    for (wing, written) in texts {
        let text = written.unwrap_or_else(|why| panic!("{wing}: {why}")).text;
        assert!(text.contains("uni_n"), "{wing}: {text}");
        assert!(text.contains("break;"), "{wing}: {text}");
    }
}

/// Oracle: two units that differ only in where the caller read the cache sizes from: a path of the writing machine, and a
/// word. The text of every writer of a unit is the same bytes for both, and none holds the path (the author writer reads no
/// unit, so no fact of a machine reaches it; the host's tile rule, which reads the caches, has its own row in `split.rs`).
#[test]
fn the_written_texts_hold_no_fact_of_the_machine_that_wrote_them() {
    let f = counted_with_exit();
    let path = "/sys/devices/system/cpu/cpu0/cache";
    let texts = |source: &str| {
        let mut unit = f.unit.clone();
        if let Some(caches) = unit.machine.caches.as_mut() {
            caches.source = source.to_string();
        }
        let unit = unit.to_json();
        let host = render_with::<Host>(f.ctx, f.walk, unit.as_bytes()).unwrap();
        let device = render_with::<Device>(f.ctx, f.walk, unit.as_bytes()).unwrap();
        let c = writer_c::render(f.ctx, f.walk, unit.as_bytes()).unwrap();
        [host.text, device.text, c.text]
    };
    let (on_this, on_that) = (texts(path), texts("probe"));
    for (wing, (this, that)) in ["host", "device", "c"]
        .iter()
        .zip(on_this.iter().zip(&on_that))
    {
        assert_eq!(this, that, "{wing}");
        assert!(!this.contains(path), "{wing}: {this}");
    }
}

/// `y = tape(s)[k]` after `for j in range(24): s = s + x` from `s = 0`: the carried value at the top of the trip of the `i32`
/// uniform `k`, over a real plane `x`.
fn tape_at_an_integer() -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "x", Dtype::F64, 1),
        slot(Role::Uniform, "k", Dtype::integer("i32"), 2),
    ];
    stored("Float64", slots, |c, real| {
        let x = leaf(c, "plane_in", "x", real, 1);
        let k = leaf(c, "uniform", "k", "i32", 2);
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
        let next = op(c, "add", real, &[carry, x]);
        let mut lp = u32::MAX;
        // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
        let status = unsafe {
            rx_new_loop(
                c.raw(),
                index,
                [carry].as_ptr(),
                1,
                [zero].as_ptr(),
                [next].as_ptr(),
                0,
                24,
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
        make(
            c,
            "TapeRead",
            real,
            &[lp, k],
            "(('literal', 0), ('slot', 0))",
        )
    })
}

/// Oracle: the embedded backend's build card: the tape's subscript, worked out wide and clamped into the tape, is held at the
/// index type with no conversion warning.
#[test]
fn a_tape_read_at_an_integer_compiles_under_the_embedded_build_card() {
    let f = tape_at_an_integer();
    embedded_c::embedded_build("tape_read", f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("{why}"));
}
