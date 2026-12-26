//! A matrix past the fold threshold that is already in memory is read where it lies, and an elementwise value of that size is
//! written by one rolled loop, so no thread holds a copy of it on its stack: a plane read by a solve, a matrix of constants,
//! the sum of a matrix, an elementwise value stored whole and a select of a comparison. A matrix of at most
//! `rolled_fold_min` elements keeps the forms it had.
//!
//! The units are over the input planes `A` and `B` (`N x N`): `X = solve(lu(A), B)` with `S = A + B`; `X = T B` with `T` a
//! matrix of constants; and `s = sum(A)`, `E = A * 2`, `M = select(A < B, A, B)`.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

// this binary builds its plane leaves with their shapes, so the module's scalar leaf is unused here
#[allow(dead_code)]
mod common;

use aether_contract::refuse::Refusal;
use aether_contract::types::{Dtype, Role, Slot};
use aether_writers::unit::wing::render_with;
use common::{context, fixture, make, shaped, slot, Fixture};
use raptor_door::decl::{rx_ctx, rx_make_op};
use raptor_door::safe::{self, RxCtxPtr};
use writer_device::Device;
use writer_host::Host;

extern "C" {
    fn rw_declare_kinds(ctx: *mut rx_ctx) -> i32;
}

/// The order of the matrices past the threshold (the fixture's `rolled_fold_min` is 4, a 2 x 2 matrix is at it).
const WIDE: i64 = 33;

/// A context with the wing's kinds declared, to be handed to `fixture`, which frees it.
fn kinds() -> RxCtxPtr {
    let c = context();
    // SAFETY: `c` is a live context.
    assert_eq!(
        unsafe { rw_declare_kinds(c.raw()) },
        0,
        "{}",
        safe::last_error(c)
    );
    c
}

/// The operation `kind` over `ops`, its type inferred by the IR; `literal` its literal (empty for none).
fn typed(c: RxCtxPtr, kind: &str, ops: &[u32], literal: &str) -> u32 {
    let kind = std::ffi::CString::new(kind).unwrap();
    let mut out = u32::MAX;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make_op(
            c.raw(),
            kind.as_ptr(),
            ops.as_ptr(),
            ops.len(),
            literal.as_ptr().cast(),
            literal.len(),
            &mut out,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    out
}

/// The `n x n` input plane `name`, the slot `index` of the walk.
fn square(c: RxCtxPtr, name: &str, index: usize, n: i64) -> u32 {
    let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
    shaped(c, "Leaf", "f64", &[n, n], &[], &fields)
}

/// The store of `value` of `shape` into the plane `name`.
fn assign(c: RxCtxPtr, name: &str, value: u32, shape: &[i64]) -> u32 {
    let fields = format!("(('name', '{name}'),)");
    shaped(c, "Assign", "f64", shape, &[value], &fields)
}

/// A slot of a value of `shape`.
fn wide(role: Role, name: &str, index: i64, shape: &[i64]) -> Slot {
    Slot {
        shape: shape.to_vec(),
        ..slot(role, name, Dtype::F64, index)
    }
}

/// `X = solve(lu(A), B)` and `S = A + B`.
fn solve(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let factor = typed(c, "lu", &[a], "");
    let x = typed(c, "lu_solve", &[factor, b], "");
    let s = typed(c, "add", &[a, b], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        wide(Role::Mutable, "S", 3, &sq),
    ];
    let sinks = vec![assign(c, "X", x, &sq), assign(c, "S", s, &sq)];
    fixture(c, sinks, "Float64", slots)
}

/// `X = T B`, `T` the matrix of constants whose entry `k` (row-major) is `k % 3`.
fn table(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let b = square(c, "B", 0, n);
    let entries: Vec<u32> = (0..n * n)
        .map(|k| {
            let fields = format!("(('literal', {}.0),)", k % 3);
            make(c, "Const", "f64", &[], &fields)
        })
        .collect();
    let t = typed(c, "vec", &entries, &format!("({n}, {n})"));
    let x = typed(c, "mm", &[t, b], "");
    let slots = vec![
        wide(Role::PlaneIn, "B", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
    ];
    fixture(c, vec![assign(c, "X", x, &sq)], "Float64", slots)
}

/// `s = sum(A)`, `E = A * 2` and `M = select(A < B, A, B)`.
fn elementwise(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let s = typed(c, "sum", &[a], "");
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let e = typed(c, "mul", &[a, two], "");
    let below = typed(c, "lt", &[a, b], "");
    let m = shaped(c, "Select", "f64", &sq, &[below, a, b], "()");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        slot(Role::Mutable, "s", Dtype::F64, 2),
        wide(Role::Mutable, "E", 3, &sq),
        wide(Role::Mutable, "M", 4, &sq),
    ];
    let sinks = vec![
        make(c, "Assign", "f64", &[s], "(('name', 's'),)"),
        assign(c, "E", e, &sq),
        assign(c, "M", m, &sq),
    ];
    fixture(c, sinks, "Float64", slots)
}

/// The host's and the device's text of the unit.
fn texts(f: &Fixture) -> [Result<String, Refusal>; 2] {
    [
        render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).map(|r| r.text),
        render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()).map(|r| r.text),
    ]
}

/// Both texts of the unit, each a refusal failing the test.
fn written(f: &Fixture) -> Vec<String> {
    texts(f)
        .into_iter()
        .map(|text| text.unwrap_or_else(|why| panic!("{}", why.reason)))
        .collect()
}

/// The lines of `text` holding `needle`.
fn lines_with<'t>(text: &'t str, needle: &str) -> Vec<&'t str> {
    text.lines().filter(|line| line.contains(needle)).collect()
}

#[test]
fn a_33_by_33_plane_read_by_a_solve_is_read_where_it_lies_and_never_copied_whole() {
    for text in written(&solve(WIDE)) {
        assert_eq!(lines_with(&text, "].get()"), Vec::<&str>::new(), "{text}");
        assert_eq!(
            lines_with(&text, "aether::linalg::luSolve<33>(").len(),
            1,
            "{text}"
        );
    }
}

#[test]
fn a_33_by_33_matrix_of_constants_is_a_static_table_read_where_it_lies() {
    for text in written(&table(WIDE)) {
        assert_eq!(
            lines_with(&text, "static const Real hawk_tb").len(),
            1,
            "{text}"
        );
        assert_eq!(lines_with(&text, "[1089] = {").len(), 1, "{text}");
        assert_eq!(
            lines_with(
                &text,
                "= aether::itemAt<aether::Item<Real, 33, 33>>(hawk_tb"
            )
            .len(),
            1,
            "{text}"
        );
        // no entry is a statement of its own
        assert_eq!(lines_with(&text, "(0, 0) = ").len(), 0, "{text}");
    }
}

#[test]
fn the_sum_of_a_33_by_33_matrix_reads_it_where_it_lies() {
    for text in written(&elementwise(WIDE)) {
        assert_eq!(
            lines_with(&text, "mut_s[i] = aether::rt::sum(").len(),
            1,
            "{text}"
        );
        assert_eq!(lines_with(&text, "matDot(").len(), 0, "{text}");
    }
}

#[test]
fn an_elementwise_33_by_33_value_stored_whole_is_one_rolled_loop() {
    for text in written(&elementwise(WIDE)) {
        let loops = lines_with(&text, "mut_E[i].at(hawk_lk / 33, hawk_lk % 33) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_lk < 1089; ++hawk_lk)"), "{text}");
        assert_eq!(lines_with(&text, "mut_E[i] = ").len(), 0, "{text}");
    }
}

#[test]
fn a_select_of_a_33_by_33_comparison_is_one_loop_with_the_comparison_inside() {
    for text in written(&elementwise(WIDE)) {
        let loops = lines_with(&text, "mut_M[i].at(hawk_lk / 33, hawk_lk % 33) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(
            loops[0].contains(" < mtx_B_i.at(hawk_lk / 33, hawk_lk % 33)) ? "),
            "{text}"
        );
        assert_eq!(lines_with(&text, "aether::select(").len(), 0, "{text}");
        assert_eq!(lines_with(&text, "cwiseLt(").len(), 0, "{text}");
    }
}

#[test]
fn a_matrix_of_at_most_the_fold_threshold_keeps_its_forms() {
    for text in written(&solve(2)) {
        assert_eq!(
            lines_with(&text, "const auto mtx_A_i = mtx_A[i].get();").len(),
            1,
            "{text}"
        );
        assert_eq!(
            lines_with(&text, "mut_S[i] = (mtx_A_i + mtx_B_i);").len(),
            1,
            "{text}"
        );
    }
    for text in written(&table(2)) {
        assert_eq!(lines_with(&text, "hawk_tb").len(), 0, "{text}");
    }
    for text in written(&elementwise(2)) {
        assert_eq!(lines_with(&text, ".matDot(").len(), 1, "{text}");
        assert_eq!(lines_with(&text, "mut_E[i] = (").len(), 1, "{text}");
        assert_eq!(
            lines_with(&text, "aether::select(aether::cwiseLt(").len(),
            1,
            "{text}"
        );
        assert_eq!(lines_with(&text, "hawk_lk").len(), 0, "{text}");
    }
}

/// The driver of the host unit `k` over one sample: the planes of `inputs` hold the entries given (row-major), the matrix
/// outputs `outputs` and the scalar output `scalar` (when given) are printed one value per line, in that order.
fn driver(inputs: &[(&str, Vec<f64>)], scalar: Option<&str>, outputs: &[&str]) -> String {
    let mirror = |name: &str| {
        format!("    eagle::plugin::GRefMirror h{name};\n    h{name}.data_ = {name};\n    h{name}.samples_ = 1;\n    h{name}.compStride_ = 1;\n    h{name}.deviceType_ = 1;\n")
    };
    let mut text = String::from("\nint main() {\n");
    let mut params = vec![];
    for (name, values) in inputs {
        let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
        text += &format!(
            "    static double {name}[{}] = {{{}}};\n",
            values.len(),
            entries.join(", ")
        );
        text += &mirror(name);
        params.push(format!("&h{name}"));
    }
    if let Some(name) = scalar {
        text += &format!("    double {name}[1] = {{0}};\n    eagle::plugin::ScalarHandle h{name};\n    h{name}.data = {name};\n    h{name}.samples = 1;\n");
        params.push(format!("&h{name}"));
    }
    for name in outputs {
        text += &format!("    static double {name}[{}] = {{0}};\n", WIDE * WIDE);
        text += &mirror(name);
        params.push(format!("&h{name}"));
    }
    text += &format!("    std::int32_t n = 1;\n    void* params[{}] = {{{}, &n}};\n    k_host(params, 0, 1, 1);\n", params.len() + 1, params.join(", "));
    if let Some(name) = scalar {
        text += &format!("    std::printf(\"%.17g\\n\", {name}[0]);\n");
    }
    for name in outputs {
        text += &format!(
            "    for (int k = 0; k < {}; ++k) std::printf(\"%.17g\\n\", {name}[k]);\n",
            WIDE * WIDE
        );
    }
    text + "    return 0;\n}\n"
}

/// The printed values of the host unit of `f` run by `main`, built as a backend builds it.
fn run(test: &str, f: &Fixture, main: &str) -> Vec<f64> {
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the host unit is built with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dir = std::env::temp_dir().join(format!("aether_held_{test}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("k.cpp");
    std::fs::write(&source, format!("{}\n#include <cstdio>\n{main}", host.text)).unwrap();
    let exe = dir.join("run");
    let mut build = std::process::Command::new(cxx);
    build
        .args(["-std=c++20", "-O1", "-DAETHER_CPP_MODE"])
        .arg(format!("-I{aether}"))
        .arg(format!("-I{eagle}"));
    if let Ok(raptor) = std::env::var("RAPTOR_IR") {
        build.arg(format!("-I{raptor}/rs/core/include"));
    }
    let built = build.arg("-o").arg(&exe).arg(&source).output().unwrap();
    assert!(
        built.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&built.stderr),
        host.text
    );
    let ran = std::process::Command::new(&exe).output().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    String::from_utf8(ran.stdout)
        .unwrap()
        .lines()
        .map(|line| line.parse().unwrap())
        .collect()
}

/// Small integers, so that every sum and product below is exact in any order.
fn entries(seed: i64) -> Vec<f64> {
    (0..WIDE * WIDE)
        .map(|k| ((k * seed + 7) % 11 - 5) as f64)
        .collect()
}

/// Oracle: the sums, products and comparisons of small integers, computed here entry by entry; every one is exact, so the
/// order of a sum does not move a bit.
#[test]
fn the_host_unit_of_the_33_by_33_forms_gives_the_entrywise_values() {
    let (a, b) = (entries(3), entries(5));
    let main = driver(
        &[("A", a.clone()), ("B", b.clone())],
        Some("s"),
        &["E", "M"],
    );
    let got = run("elementwise", &elementwise(WIDE), &main);
    let mut want = vec![a.iter().sum::<f64>()];
    want.extend(a.iter().map(|x| x * 2.0));
    want.extend(a.iter().zip(&b).map(|(x, y)| if x < y { *x } else { *y }));
    assert_eq!(got, want);

    let main = driver(&[("B", b.clone())], None, &["X"]);
    let got = run("table", &table(WIDE), &main);
    let n = WIDE as usize;
    let want: Vec<f64> = (0..n * n)
        .map(|k| {
            (0..n)
                .map(|j| ((k / n * n + j) % 3) as f64 * b[j * n + k % n])
                .sum()
        })
        .collect();
    assert_eq!(got, want);
}
