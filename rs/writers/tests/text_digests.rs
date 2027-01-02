//! Every text the writers render for a fixed corpus of units has the SHA-256 recorded in `tests/data/text_digests.sha256`:
//! a change that only moves code between the writers' crates changes no byte a backend builds from.
//!
//! Each fixture is rendered by the host, device and plain-C writers; the digest covers what the caller of a writer reads:
//! the text, the body, the entry name, the facts JSON and the writer's facts, or the refusal. The digests are computed by the system's
//! `sha256sum` (or `shasum -a 256`), so the test needs no hashing code of its own.
//!
//! The units are written from built graphs.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Role, Slot};
use aether_writers::unit::entry::Written;
use aether_writers::unit::wing::render_with;
use common::{context, fixture, leaf, make, op, shaped, slot, Fixture};
use std::io::Write;
use stored::stored;
use writer_device::Device;
use writer_host::Host;

/// The recorded digests, one line `<sha256>  <fixture>/<writer>` each.
const RECORDED: &str = include_str!("data/text_digests.sha256");

/// `y = real((k * 3) // n)` over an `i32` plane `k` and an `i32` uniform `n`.
fn index_arithmetic(scalar: &str) -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "k", Dtype::integer("i32"), 1),
        slot(Role::Uniform, "n", Dtype::integer("i32"), 2),
    ];
    stored(scalar, slots, |c, real| {
        let k = leaf(c, "plane_in", "k", "i32", 1);
        let three = make(c, "Const", "i32", &[], "(('literal', 3),)");
        let n = leaf(c, "uniform", "n", "i32", 2);
        let product = op(c, "mul", "i32", &[k, three]);
        let quotient = op(c, "floordiv", "i32", &[product, n]);
        op(c, "cast", real, &[quotient])
    })
}

/// `y = real(m * u) + real(w)` over an `i64` plane `m`, an `int32` uniform `u` and a `uint32` plane `w`.
fn mixed_widths(scalar: &str) -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "m", Dtype::integer("i64"), 1),
        slot(Role::Uniform, "u", Dtype::integer("int32"), 2),
        slot(Role::PlaneIn, "w", Dtype::integer("uint32"), 3),
    ];
    stored(scalar, slots, |c, real| {
        let m = leaf(c, "plane_in", "m", "i64", 1);
        let u = leaf(c, "uniform", "u", "int32", 2);
        let w = leaf(c, "plane_in", "w", "uint32", 3);
        let wide = op(c, "cast", "i64", &[u]);
        let product = op(c, "mul", "i64", &[m, wide]);
        let whole = op(c, "cast", real, &[product]);
        let part = op(c, "cast", real, &[w]);
        op(c, "add", real, &[whole, part])
    })
}

/// `y = exp(x) * x + sqrt(abs(x)) - tanh(x * a)` over a real plane `x` and a real uniform `a`.
fn real_math(scalar: &str) -> Fixture {
    let dtype = if scalar == "Float32" {
        Dtype::F32
    } else {
        Dtype::F64
    };
    let slots = vec![
        slot(Role::PlaneIn, "x", dtype.clone(), 1),
        slot(Role::Uniform, "a", dtype, 2),
    ];
    stored(scalar, slots, |c, real| {
        let x = leaf(c, "plane_in", "x", real, 1);
        let a = leaf(c, "uniform", "a", real, 2);
        let grown = op(c, "exp", real, &[x]);
        let scaled = op(c, "mul", real, &[grown, x]);
        let size = op(c, "abs", real, &[x]);
        let root = op(c, "sqrt", real, &[size]);
        let sum = op(c, "add", real, &[scaled, root]);
        let product = op(c, "mul", real, &[x, a]);
        let bent = op(c, "tanh", real, &[product]);
        op(c, "sub", real, &[sum, bent])
    })
}

/// What the caller of a writer reads of one render, as the bytes the digest covers: the text, the body, the entry name,
/// the facts JSON and the writer's facts, each ended by a zero byte.
/// `y = (A B) (A B)` over 33 x 33 planes (with `elementwise`, `(2 A) (2 A)`), the first product held in `hd0` and the second
/// in `hd1`, as the held plan places them.
fn held_products(elementwise: bool) -> Fixture {
    let (c, sq) = (context(), [33, 33]);
    let plane = |name: &str, index: i64| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", &sq, &[], &fields)
    };
    let held = |value: u32, name: &str| {
        let fields = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', '{name}'))");
        let leaf = make(c, "Leaf", "f64", &[], &fields);
        let fields = format!("(('kind', 'resident'), ('literal', '{name}'))");
        let sample = make(c, "SampleIndex", "i32", &[], "()");
        shaped(c, "Op", "f64", &sq, &[value, leaf, sample], &fields)
    };
    let kind = |kind: &str, ops: &[u32]| {
        let fields = format!("(('kind', '{kind}'), ('literal', None))");
        shaped(c, "Op", "f64", &sq, ops, &fields)
    };
    let (a, b) = (plane("A", 1), plane("B", 2));
    let first = if elementwise {
        let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
        kind("mul", &[a, two])
    } else {
        kind("mm", &[a, b])
    };
    let first = held(first, "hd0");
    let second = held(kind("mm", &[first, first]), "hd1");
    let y = shaped(c, "Assign", "f64", &sq, &[second], "(('name', 'y'),)");
    let shape = |role: Role, name: &str, index: i64, shape: &[i64]| Slot {
        shape: shape.to_vec(),
        ..slot(role, name, Dtype::F64, index)
    };
    let slots = vec![
        shape(Role::Mutable, "y", 0, &sq),
        shape(Role::PlaneIn, "A", 1, &sq),
        shape(Role::PlaneIn, "B", 2, &sq),
        shape(Role::Lookup, "hd0", 3, &[33 * 33]),
        shape(Role::Lookup, "hd1", 4, &[33 * 33]),
    ];
    fixture(c, vec![y], "Float64", slots)
}

fn read_back(source: &Written) -> Vec<u8> {
    // the member a host text states is new; a text that states none reads as it did before the member existed
    let facts = format!("{:?}", source.facts).replace(", host_scratch_bytes: None", "");
    let meta = aether_contract::json::Json::Obj(source.meta.members()).to_text();
    let mut bytes = vec![];
    for part in [
        source.text.as_str(),
        &source.body,
        &source.entry,
        &meta,
        &facts,
    ] {
        bytes.extend_from_slice(part.as_bytes());
        bytes.push(0);
    }
    bytes
}

/// The SHA-256 of the bytes, in lowercase hex, from the system's `sha256sum`, else `shasum -a 256`.
fn sha256(bytes: &[u8]) -> String {
    for (tool, args) in [("sha256sum", &[][..]), ("shasum", &["-a", "256"][..])] {
        let Ok(mut child) = std::process::Command::new(tool)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
        else {
            continue;
        };
        child.stdin.take().unwrap().write_all(bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{tool} failed");
        let text = String::from_utf8(out.stdout).unwrap();
        return text.split_whitespace().next().unwrap().to_string();
    }
    panic!("neither sha256sum nor shasum is on the PATH: the digests cannot be computed");
}

/// Every fixture's renders, as the lines `<sha256>  <fixture>/<writer>` in the order of the recorded file.
fn digests() -> Vec<String> {
    let corpus = [
        ("index_arithmetic_f64", index_arithmetic("Float64")),
        ("index_arithmetic_f32", index_arithmetic("Float32")),
        ("mixed_widths_f64", mixed_widths("Float64")),
        ("real_math_f64", real_math("Float64")),
        ("real_math_f32", real_math("Float32")),
        ("held_products_f64", held_products(false)),
        ("held_elementwise_f64", held_products(true)),
    ];
    let mut lines = vec![];
    for (name, f) in &corpus {
        let renders = [
            (
                "host",
                render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()),
            ),
            (
                "device",
                render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()),
            ),
            (
                "c",
                writer_c::render(f.ctx, f.walk, f.unit.to_json().as_bytes()),
            ),
        ];
        for (writer, render) in renders {
            let bytes = match render {
                Ok(source) => read_back(&source),
                Err(why) => format!("refused: {why:?}").into_bytes(),
            };
            lines.push(format!("{}  {name}/{writer}", sha256(&bytes)));
        }
    }
    lines
}

/// Oracle: the digests recorded from the renders of the same corpus before the writers' crates were cut apart.
#[test]
fn every_text_of_the_corpus_has_its_recorded_digest() {
    let now = digests();
    let recorded: Vec<&str> = RECORDED.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        now.len(),
        recorded.len(),
        "the corpus renders {} texts and {} digests are recorded:\n{}",
        now.len(),
        recorded.len(),
        now.join("\n")
    );
    let differ: Vec<String> = now
        .iter()
        .zip(&recorded)
        .filter(|(n, r)| n.as_str() != **r)
        .map(|(n, r)| format!("now {n}\nwas {r}"))
        .collect();
    assert!(differ.is_empty(), "texts changed:\n{}", differ.join("\n"));
}
