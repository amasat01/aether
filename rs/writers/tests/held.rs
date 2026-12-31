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
use common::{context, fixture, make, shaped, slot, tagged, with_scratch, Fixture};
use raptor_door::decl::{
    rx_ctx, rx_make_op, RW_HELD_CLASS_AT_READER, RW_HELD_CLASS_HELD, RW_HELD_CLASS_STRAIGHT,
    RW_HELD_CLASS_VIEW,
};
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
    square_of(c, "plane_in", name, index, n)
}

/// The `n x n` plane `name` of the role `role`, the slot `index` of the walk.
fn square_of(c: RxCtxPtr, role: &str, name: &str, index: usize, n: i64) -> u32 {
    // a mutable plane is read at its value when the launch starts
    let kind = if role == "mutable" {
        "prior_read"
    } else {
        "vocab_read"
    };
    let fields = format!("(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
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

/// `X = T B`, `T` the matrix of constants whose entry `k` (row-major) is `k % 3`, the product held in `hd0`.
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
    // the product is read by the store alone, so the held plan holds it, then the store copies it
    let x = held(c, typed(c, "mm", &[t, b], ""), "hd0", &sq);
    let slots = vec![
        wide(Role::PlaneIn, "B", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
        held_slot("hd0", 2, n * n),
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

/// The texts of the wings that write a value the thread keeps flat past the rolling threshold (the wings whose fact
/// `flat_loop_elements` is above 0): the device's.
fn written_flat(f: &Fixture) -> Vec<String> {
    written(f).split_off(1)
}

/// Both texts of the unit, each with whether it is the device's (whose held planes are element-major).
fn written_by_writer(f: &Fixture) -> Vec<(bool, String)> {
    [false, true].into_iter().zip(written(f)).collect()
}

/// What a held value of the plane `plane` is written through by element at `hawk_lk`: on the host the item of the sample's
/// slice, `hawk_<plane>_<position>`; on the device the plane's own view at element and sample.
fn written_into(device: bool, plane: &str) -> String {
    if device {
        format!("lut_{plane}(hawk_lk, i.global()) = ")
    } else {
        format!("hawk_{plane}_")
    }
}

/// The lines of `text` that loop over the elements of a value and write `slot`: one loop over the flat index `hawk_lk`, or a loop
/// over the columns `hawk_lc` inside one over the rows `hawk_lr`, as the element texts ask.
fn element_loops<'t>(text: &'t str, slot: &str) -> Vec<&'t str> {
    text.lines()
        .filter(|line| {
            line.contains(slot) && (line.contains("hawk_lk < ") || line.contains("hawk_lc < "))
        })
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
        let loops = lines_with(&text, "mut_E[i].at(hawk_lr, hawk_lc) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_lc < 33"), "{text}");
        assert_eq!(lines_with(&text, "mut_E[i] = ").len(), 0, "{text}");
    }
}

#[test]
fn a_select_of_a_33_by_33_comparison_is_one_loop_with_the_comparison_inside() {
    for text in written(&elementwise(WIDE)) {
        let loops = lines_with(&text, "mut_M[i].at(hawk_lr, hawk_lc) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(
            loops[0].contains(" < mtx_B_i.at(hawk_lr, hawk_lc)) ? "),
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
        // the comparison is held in a local of its own, as every operand that is not a name, and the select reads it
        assert_eq!(
            lines_with(&text, "aether::cwiseLt(mtx_A_i, mtx_B_i))").len()
                + lines_with(&text, " = aether::cwiseLt(mtx_A_i, mtx_B_i);").len(),
            1,
            "{text}"
        );
        assert_eq!(
            lines_with(&text, "aether::select(hz1, mtx_A_i, mtx_B_i)").len(),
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
    build_and_run(test, &host.text, main, &[])
}

/// The printed values of the unit `text` run by `main`, built for this machine as a backend builds a host unit, with the
/// flags `extra` besides.
fn build_and_run(test: &str, text: &str, main: &str, extra: &[&str]) -> Vec<f64> {
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the host unit is built with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("aether_held_{test}"));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("k.cpp");
    std::fs::write(
        &source,
        format!("{text}\n#include <cstdio>\n{}", with_scratch(main)),
    )
    .unwrap();
    let exe = dir.join("run");
    let mut build = std::process::Command::new(cxx);
    build
        .args(["-std=c++20", "-O1", "-DAETHER_CPP_MODE"])
        .arg(format!("-I{aether}"))
        .arg(format!("-I{eagle}"))
        // a finishing kernel's text includes the facts of the machine
        .arg(format!("-I{aether}/tests/facts/cpu"))
        .args(extra);
    if let Ok(raptor) = std::env::var("RAPTOR_IR") {
        build.arg(format!("-I{raptor}/rs/core/include"));
    }
    let built = build.arg("-o").arg(&exe).arg(&source).output().unwrap();
    assert!(
        built.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&built.stderr),
        text
    );
    let ran = std::process::Command::new(&exe).output().unwrap();
    if ran.status.success() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(
        ran.status.success(),
        "{test}: {}\n{}",
        ran.status,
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

    let n = WIDE as usize;
    let planes = [
        ("B", false, b.clone()),
        ("X", false, vec![0.0; n * n]),
        ("hd0", true, vec![0.0; n * n]),
    ];
    let got = run("table", &table(WIDE), &plane_driver(&planes, 1))[n * n..2 * n * n].to_vec();
    let want: Vec<f64> = (0..n * n)
        .map(|k| {
            (0..n)
                .map(|j| ((k / n * n + j) % 3) as f64 * b[j * n + k % n])
                .sum()
        })
        .collect();
    assert_eq!(got, want);
}

/// The leaf of the held plane `name`, a lookup the held plan reads by `table_read`.
fn held_plane(c: RxCtxPtr, name: &str) -> u32 {
    let fields = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', '{name}'))");
    make(c, "Leaf", "f64", &[], &fields)
}

/// The slot of the held plane `name` at `index`: one slice of `size` elements per sample, as the lowering shapes it.
fn held_slot(name: &str, index: i64, size: i64) -> Slot {
    wide(Role::Lookup, name, index, &[size])
}

/// The held plane `name` of `size` elements of the dtype `dtype`.
fn held_slot_of(dtype: Dtype, name: &str, index: i64, size: i64) -> Slot {
    Slot {
        dtype,
        ..held_slot(name, index, size)
    }
}

/// `value` placed in the held plane `name`, as the held plan places it.
fn held(c: RxCtxPtr, value: u32, name: &str, shape: &[i64]) -> u32 {
    let plane = held_plane(c, name);
    let fields = format!("(('kind', 'resident'), ('literal', '{name}'))");
    shaped(c, "Op", "f64", shape, &[value, plane], &fields)
}

/// `X = (A B) (A B)` with `A B` held in `hd0` and the product read by the store held in `second`, as the held plan places
/// them; with `elementwise`, `A B` is `A * 2` instead.
fn held_products(n: i64, elementwise: bool, second: &str) -> Fixture {
    held_products_in(n, (elementwise, second), false)
}

/// `held_products`, with `once` the unit of a stage that runs once.
fn held_products_in(n: i64, (elementwise, second): (bool, &str), once: bool) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let first = if elementwise {
        let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
        typed(c, "mul", &[a, two], "")
    } else {
        typed(c, "mm", &[a, b], "")
    };
    let first = held(c, first, "hd0", &sq);
    let product = typed(c, "mm", &[first, first], "");
    let second = held(c, product, second, &sq);
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
        held_slot("hd1", 4, n * n),
    ];
    let mut f = fixture(c, vec![assign(c, "X", second, &sq)], "Float64", slots);
    if once {
        f.unit.form = aether_contract::types::Form::Once;
    }
    f
}

/// `A = transpose(A)` in place: the transpose reads the plane the store writes, so the held plan holds it in `hd0` and the
/// store copies it back.
fn transposed_in_place(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square_of(c, "mutable", "A", 0, n);
    let t = held(c, typed(c, "transpose", &[a], ""), "hd0", &sq);
    let slots = vec![wide(Role::Mutable, "A", 0, &sq), held_slot("hd0", 1, n * n)];
    fixture(c, vec![assign(c, "A", t, &sq)], "Float64", slots)
}

/// The items of the text that hold storage of their own past the fixture's threshold: a declaration of an
/// `aether::Item<Real, ...>` that is not a reference.
fn items_on_the_stack(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| {
            let line = line.trim().trim_start_matches("const ");
            line.strip_prefix("aether::Item<Real, ")
                .and_then(|rest| rest.split_once('>'))
                .is_some_and(|(_, after)| !after.starts_with('&'))
        })
        .collect()
}

#[test]
fn a_held_product_is_written_into_its_slice_and_read_where_it_lies() {
    for (device, text) in written_by_writer(&held_products(WIDE, false, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        for (plane, writes) in [
            ("hd0", "(hawk_hd0_2, mtx_A_i, mtx_B_i);"),
            ("hd1", "(hawk_hd1_5, hawk_hd0_2, hawk_hd0_2);"),
        ] {
            let slice = if device {
                format!("_v = aether::View<Real, aether::extents<33, 33, aether::dyn>, aether::layout_right>(lut_{plane}.data(), ")
            } else {
                format!("= aether::itemAt<aether::Item<Real, 33, 33>>(lut_{plane}.data() + ")
            };
            assert_eq!(lines_with(&text, &slice).len(), 1, "{text}");
            assert_eq!(
                lines_with(&text, &format!("aether::rt::matMat{writes}")).len(),
                1,
                "{text}"
            );
        }
    }
}

#[test]
fn a_held_elementwise_value_is_one_rolled_loop_into_its_slice() {
    for (device, text) in written_by_writer(&held_products(WIDE, true, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let slot = if device {
            written_into(device, "hd0")
        } else {
            "hawk_hd0_2.data()[hawk_lk] = ".to_string()
        };
        let loops = element_loops(&text, &slot);
        assert_eq!(loops.len(), 1, "{text}");
        // the plane A is read by row and column, so the loop runs over them
        assert!(loops[0].contains("hawk_lc < 33"), "{text}");
    }
}

#[test]
fn a_matrix_transposed_in_place_is_held_then_copied_and_its_plane_is_read_where_it_lies() {
    for text in written(&transposed_in_place(WIDE)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(lines_with(&text, "].get()"), Vec::<&str>::new(), "{text}");
        assert_eq!(
            lines_with(
                &text,
                "aether::rt::store(hawk_hd0_3, aether::rt::transposed(mut_A_i));"
            )
            .len(),
            1,
            "{text}"
        );
        assert_eq!(
            lines_with(&text, "aether::rt::store(mut_A[i], hawk_hd0_3);").len(),
            1,
            "{text}"
        );
    }
}

/// The driver of the host unit `k` over `samples` samples: each plane of `planes` (slot order) holds the entries given,
/// sample-major for a lookup plane and component-major for any other, and every plane is printed after the run, one value per
/// line, in slot order.
fn plane_driver(planes: &[(&str, bool, Vec<f64>)], samples: usize) -> String {
    host_driver(planes, samples, (0, samples))
}

/// The entries a run must leave alone, past the last slice of every lookup plane.
const CANARY: (usize, f64) = (64, 4096.5);

/// An entry of a plane of `std::int32_t` (`int`) or `double` as its C++ initialiser spells it.
fn entry(value: f64, int: bool) -> String {
    if int {
        format!("{}", value as i32)
    } else {
        format!("{value:?}")
    }
}

/// The declaration of the lookup plane `name` holding `values` and then the canary, of `std::int32_t` entries with `int` and
/// of `double` ones otherwise, and its handle over `values` alone.
fn lookup_plane(name: &str, values: &[f64], int: bool) -> String {
    let mut entries: Vec<String> = values.iter().map(|&v| entry(v, int)).collect();
    entries.extend(std::iter::repeat_n(entry(CANARY.1, int), CANARY.0));
    let ctype = if int { "std::int32_t" } else { "double" };
    format!(
        "    static {ctype} {name}[{}] = {{{}}};\n    eagle::plugin::ScalarHandle h{name}{{}};\n    h{name}.data = {name};\n    h{name}.samples = {};\n    h{name}.deviceType = 1;\n",
        entries.len(),
        entries.join(", "),
        values.len()
    )
}

/// The lines that end the run with status 3 when an entry of the canary past the lookup plane `name` of `count` entries was
/// written.
fn canary_kept(name: &str, count: usize, int: bool) -> String {
    format!(
        "    for (int hawk_e = {count}; hawk_e < {}; ++hawk_e) if ({name}[hawk_e] != {}) return 3;\n",
        count + CANARY.0,
        entry(CANARY.1, int)
    )
}

/// The driver of the host unit `k` over the samples `base .. base + count` of `samples`, as `plane_driver` states it, each
/// lookup plane followed by a canary the run leaves alone.
fn host_driver(planes: &[(&str, bool, Vec<f64>)], samples: usize, range: (usize, usize)) -> String {
    host_driver_with(planes, &[], samples, range)
}

/// `host_driver` with the lookup planes named in `ints` of `std::int32_t` entries.
fn host_driver_with(
    planes: &[(&str, bool, Vec<f64>)],
    ints: &[&str],
    samples: usize,
    (base, count): (usize, usize),
) -> String {
    let mut text = String::from("\nint main() {\n");
    let mut params = vec![];
    for (name, lookup, values) in planes {
        text += &if *lookup {
            lookup_plane(name, values, ints.contains(name))
        } else {
            let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
            format!("    static double {name}[{}] = {{{}}};\n    eagle::plugin::GRefMirror h{name};\n    h{name}.data_ = {name};\n    h{name}.samples_ = {samples};\n    h{name}.compStride_ = {samples};\n    h{name}.deviceType_ = 1;\n", values.len(), entries.join(", "))
        };
        params.push(format!("&h{name}"));
    }
    text += &format!(
        "    std::int32_t n = {samples};\n    void* params[{}] = {{{}, &n}};\n    k_host(params, {base}, {count}, {samples});\n",
        params.len() + 1,
        params.join(", ")
    );
    text + &printed(planes, ints)
}

/// The end of a driver: the check of each lookup plane's canary, then every plane printed, one value per line, in slot order.
fn printed(planes: &[(&str, bool, Vec<f64>)], ints: &[&str]) -> String {
    let mut text = String::new();
    for (name, _, values) in planes.iter().filter(|p| p.1) {
        text += &canary_kept(name, values.len(), ints.contains(name));
    }
    for (name, _, values) in planes {
        text += &format!(
            "    for (int hawk_e = 0; hawk_e < {}; ++hawk_e) std::printf(\"%.17g\\n\", static_cast<double>({name}[hawk_e]));\n",
            values.len()
        );
    }
    text + "    return 0;\n}\n"
}

/// Entry `(r, c)` of sample `s` of a component-major plane of `n x n` matrices over `samples` samples.
fn component(values: &[f64], (r, c, s): (usize, usize, usize), n: usize, samples: usize) -> f64 {
    values[(r * n + c) * samples + s]
}

/// Oracle: the products of small integers, computed here entry by entry, are exact, so any order of a sum gives these bits;
/// each sample reads and writes its own slice of each held plane.
#[test]
fn held_products_over_two_samples_give_the_products_of_each_sample() {
    assert_eq!(products_run("hd1"), products_wanted());
}

/// The values of `X = (A B) (A B)` over two samples, the product read by the store held in `second`.
fn products_run(second: &str) -> Vec<f64> {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let (a, b) = (small(size, 3), small(size, 5));
    let planes = [
        ("A", false, a),
        ("B", false, b),
        ("X", false, vec![0.0; size]),
        ("hd0", true, vec![0.0; size]),
        ("hd1", true, vec![0.0; size]),
    ];
    let got = run(
        "products",
        &held_products(WIDE, false, second),
        &plane_driver(&planes, samples),
    );
    got[2 * size..3 * size].to_vec()
}

/// `X = (A B) (A B)` per sample, entry by entry, in the plane's component-major order.
fn products_wanted() -> Vec<f64> {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let (a, b) = (small(size, 3), small(size, 5));
    let mut x = vec![0.0; size];
    for s in 0..samples {
        let ab = |r: usize, c: usize| {
            (0..n)
                .map(|k| {
                    component(&a, (r, k, s), n, samples) * component(&b, (k, c, s), n, samples)
                })
                .sum::<f64>()
        };
        let p: Vec<f64> = (0..n * n).map(|k| ab(k / n, k % n)).collect();
        for k in 0..n * n {
            let (r, c) = (k / n, k % n);
            x[k * samples + s] = (0..n).map(|j| p[r * n + j] * p[j * n + c]).sum();
        }
    }
    x
}

/// `count` small integers from `seed`.
fn small(count: usize, seed: usize) -> Vec<f64> {
    (0..count)
        .map(|k| ((k * seed + 7) % 7) as f64 - 3.0)
        .collect()
}

/// Oracle: the entries of the input moved by hand; a copy is exact.
#[test]
fn a_matrix_transposed_in_place_holds_its_transpose() {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let a = small(size, 3);
    let planes = [("A", false, a.clone()), ("hd0", true, vec![0.0; size])];
    let got = run(
        "transpose",
        &transposed_in_place(WIDE),
        &plane_driver(&planes, samples),
    );
    let mut want = vec![0.0; size];
    for s in 0..samples {
        for k in 0..n * n {
            want[k * samples + s] = component(&a, (k % n, k / n, s), n, samples);
        }
    }
    assert_eq!(&got[..size], &want[..]);
}

/// `Y = A + T`, `T` the matrix of constants whose entry `k` is `k % 3`; with `scaled`, `P = (2 T) A` instead, `2 T` held in
/// `hd0` and the product held in `hd1`.
fn with_table(n: i64, scaled: bool) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let entries: Vec<u32> = (0..n * n)
        .map(|k| {
            make(
                c,
                "Const",
                "f64",
                &[],
                &format!("(('literal', {}.0),)", k % 3),
            )
        })
        .collect();
    let t = typed(c, "vec", &entries, &format!("({n}, {n})"));
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "Y", 1, &sq),
    ];
    let value = if scaled {
        let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
        let twice = held(c, typed(c, "mul", &[two, t], ""), "hd0", &sq);
        slots.push(held_slot("hd0", 2, n * n));
        slots.push(held_slot("hd1", 3, n * n));
        held(c, typed(c, "mm", &[twice, a], ""), "hd1", &sq)
    } else {
        typed(c, "add", &[a, t], "")
    };
    fixture(c, vec![assign(c, "Y", value, &sq)], "Float64", slots)
}

#[test]
fn a_33_by_33_sum_of_a_plane_and_a_table_stored_whole_is_one_rolled_loop() {
    for text in written(&with_table(WIDE, false)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(&text, "mut_Y[i].at(hawk_lr, hawk_lc) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(
            loops[0].contains("mtx_A_i.at(hawk_lr, hawk_lc) + hawk_la0.data()[hawk_lk]"),
            "{text}"
        );
        assert_eq!(lines_with(&text, "mut_Y[i] = ").len(), 0, "{text}");
    }
}

#[test]
fn a_held_multiple_of_a_table_is_one_rolled_loop_reading_the_table_in_place() {
    for (device, text) in written_by_writer(&with_table(WIDE, true)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(
            lines_with(&text, "static const Real hawk_tb").len(),
            1,
            "{text}"
        );
        let loops = lines_with(
            &text,
            &format!("++hawk_lk) {}", written_into(device, "hd0")),
        );
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_la0.data()[hawk_lk]"), "{text}");
    }
}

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

/// The number of trips of the carried loop.
const TRIPS: i64 = 3;

/// `X = C` after `C = A; for j in range(3): C = C B`, the carry held in `hd0` and each trip's product held in `next`, as the
/// held plan gives a carried slot two planes.
fn carried(n: i64, next: &str) -> Fixture {
    let (c, lp, slots) = carried_loop(n, next);
    let sq = [n, n];
    let value = shaped(c, "LoopValue", "f64", &sq, &[lp], "(('literal', 0),)");
    fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots)
}

/// The context, the loop and the slots of `carried`, before anything reads the loop.
fn carried_loop(n: i64, next: &str) -> (RxCtxPtr, u32, Vec<Slot>) {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        &sq,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 's'))",
    );
    let init = held(c, a, "hd0", &sq);
    let product = held(c, typed(c, "mm", &[carry, b], ""), next, &sq);
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [carry].as_ptr(),
            1,
            [init].as_ptr(),
            [product].as_ptr(),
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
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
        held_slot("hd1", 4, n * n),
    ];
    (c, lp, slots)
}

#[test]
fn a_held_carry_lives_in_its_plane_across_trips_and_takes_each_next_value_from_the_other() {
    for (device, text) in written_by_writer(&carried(WIDE, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(lines_with(&text, "].get()"), Vec::<&str>::new(), "{text}");
        // the interchanged host form writes a trip in each of its segments, each copying by element
        let (from, into) = if device {
            (
                "= lut_hd1(hawk_lk, i.global());",
                "++hawk_lk) lut_hd0(hawk_lk, i.global()) = ",
            )
        } else {
            (
                ".data()[hawk_lk] = hawk_hd1_",
                "++hawk_lk) hawk_hd0_2.data()[hawk_lk] = ",
            )
        };
        let copies = lines_with(&text, from);
        assert!(!copies.is_empty(), "{text}");
        for copy in copies {
            assert!(
                copy.contains("hawk_lk < 1089;") && copy.contains(into),
                "{text}"
            );
        }
    }
}

/// `X = tape(C)[k]` after `C = A; for j in range(3): C = C B`, `k` a uniform: the carry at the top of trip `k`, read out of
/// the loop's tape and placed in `hd2`, as the held plan places a reverse loop's read of a forward loop's carried matrix.
fn tape_placed(n: i64) -> Fixture {
    let sq = [n, n];
    let (c, lp, mut slots) = carried_loop(n, "hd1");
    let k = make(
        c,
        "Leaf",
        "i32",
        &[],
        "(('kind', 'vocab_read'), ('role', 'uniform'), ('name', 'k'), ('quantity', None), ('wire_index', 6), ('sorted', False))",
    );
    let row = shaped(
        c,
        "TapeRead",
        "f64",
        &sq,
        &[lp, k],
        "(('literal', 0), ('slot', 0))",
    );
    slots.extend([
        held_slot("hd2", 5, n * n),
        slot(Role::Uniform, "k", Dtype::integer("i32"), 6),
    ]);
    let placed = held(c, row, "hd2", &sq);
    fixture(c, vec![assign(c, "X", placed, &sq)], "Float64", slots)
}

#[test]
fn a_tape_row_the_plan_places_in_a_plane_is_copied_into_its_slice_from_the_tape() {
    for text in written(&tape_placed(WIDE)) {
        let stores = lines_with(&text, "aether::rt::store(hawk_hd2_");
        assert_eq!(stores.len(), 1, "{text}");
        assert!(stores[0].ends_with(", hawk_tp5_0[uni_k]);"), "{text}");
    }
}

/// A writer that keeps held planes element-major reads a held value only by element, so the trip's tape row of a carry that
/// lies in a plane is filled by one rolled copy of its elements; the contiguous writer's slice is an item, assigned whole.
#[test]
fn a_tape_row_of_a_carry_held_in_a_plane_is_filled_by_element_where_planes_are_element_major() {
    for (device, text) in written_by_writer(&tape_placed(WIDE)) {
        let whole = lines_with(&text, "hawk_tp5_0[hawk_k5_j] = ");
        let by_element = lines_with(&text, "hawk_tp5_0[hawk_k5_j].data()[hawk_lk] = ");
        if device {
            assert_eq!(whole, Vec::<&str>::new(), "{text}");
            assert_eq!(by_element.len(), 1, "{text}");
            assert!(
                by_element[0].contains("hawk_lk < 1089;")
                    && by_element[0].ends_with("= lut_hd0(hawk_lk, i.global());"),
                "{text}"
            );
        } else {
            assert_eq!(
                whole.iter().map(|line| line.trim()).collect::<Vec<_>>(),
                ["hawk_tp5_0[hawk_k5_j] = hawk_hd0_2;"],
                "{text}"
            );
            assert_eq!(by_element, Vec::<&str>::new(), "{text}");
        }
    }
}

/// `X = A B^3` over two samples, the carried loop's planes as `next` names them.
fn carried_run(next: &str) -> Vec<f64> {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let (a, b) = (small(size, 3), small(size, 5));
    let planes = [
        ("A", false, a),
        ("B", false, b),
        ("X", false, vec![0.0; size]),
        ("hd0", true, vec![0.0; size]),
        ("hd1", true, vec![0.0; size]),
    ];
    let got = run(
        "carried",
        &carried(WIDE, next),
        &plane_driver(&planes, samples),
    );
    got[2 * size..3 * size].to_vec()
}

/// Oracle: `A B B B` per sample, entry by entry, over small integers, so every sum is exact in any order.
fn carried_wanted() -> Vec<f64> {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let (a, b) = (small(size, 3), small(size, 5));
    let mut x = vec![0.0; size];
    for s in 0..samples {
        let mut m: Vec<f64> = (0..n * n)
            .map(|k| component(&a, (k / n, k % n, s), n, samples))
            .collect();
        for _ in 0..TRIPS {
            m = (0..n * n)
                .map(|k| {
                    (0..n)
                        .map(|j| m[k / n * n + j] * component(&b, (j, k % n, s), n, samples))
                        .sum()
                })
                .collect();
        }
        for k in 0..n * n {
            x[k * samples + s] = m[k];
        }
    }
    x
}

#[test]
fn a_held_carry_over_three_trips_gives_the_product_of_each_sample() {
    assert_eq!(carried_run("hd1"), carried_wanted());
}

/// The loop of the stepping fixtures over a mutable `x` of `n`: `x = step(1 x, t)` and `t = t + 1` each step until `t >= 3`,
/// its trips counted at run time by `count` when given; returns the loop's value of `x`.
fn steps_until_three(
    c: RxCtxPtr,
    (n, count): (i64, Option<u32>),
    step: impl Fn(u32, u32) -> u32,
) -> u32 {
    steps_until_three_over(c, (&[n], count), step)
}

/// The loop of `steps_until_three` over a mutable `x` of any `shape`.
fn steps_until_three_over(
    c: RxCtxPtr,
    (line, count): (&[i64], Option<u32>),
    step: impl Fn(u32, u32) -> u32,
) -> u32 {
    steps_until_three_keeping(c, (line, count), None, step).0
}

/// A state matrix a loop keeps beside `x`: its name, its shape and the value each step makes of it.
type Kept<'a> = (&'a str, &'a [i64], u32);

/// `steps_until_three_over`, the loop also carrying the state matrix `kept` (a mutable of the unit, read first and replaced by
/// its value each step); returns the loop's value of `x` and of the state.
fn steps_until_three_keeping(
    c: RxCtxPtr,
    (line, count): (&[i64], Option<u32>),
    kept: Option<Kept>,
    step: impl Fn(u32, u32) -> u32,
) -> (u32, Option<u32>) {
    let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
    let x0 = shaped(c, "Leaf", "f64", line, &[], fields);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let x = shaped(
        c,
        "LoopCarry",
        "f64",
        line,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'x'))",
    );
    let t = make(
        c,
        "LoopCarry",
        "f64",
        &[],
        "(('depth', 0), ('slot', 1), ('name', 't'))",
    );
    let (zero, one, end) = (
        make(c, "Const", "f64", &[], "(('literal', 0.0),)"),
        make(c, "Const", "f64", &[], "(('literal', 1.0),)"),
        make(c, "Const", "f64", &[], "(('literal', 3.0),)"),
    );
    let next_x = step(typed(c, "mul", &[one, x], ""), t);
    let next_t = typed(c, "add", &[t, one], "");
    let ended = typed(c, "ge", &[next_t, end], "");
    let mut carries = vec![x, t];
    let mut starts = vec![x0, zero];
    let mut nexts = vec![next_x, next_t];
    if let Some((name, shape, next)) = kept {
        let start = format!("(('kind', 'prior_read'), ('role', 'mutable'), ('name', '{name}'), ('quantity', None), ('wire_index', 9), ('sorted', False))");
        starts.push(shaped(c, "Leaf", "f64", shape, &[], &start));
        let carry = format!("(('depth', 0), ('slot', 2), ('name', '{name}'))");
        carries.push(shaped(c, "LoopCarry", "f64", shape, &[], &carry));
        nexts.push(next);
    }
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            carries.as_ptr(),
            carries.len(),
            starts.as_ptr(),
            nexts.as_ptr(),
            0,
            64,
            1,
            std::ptr::null(),
            0,
            &ended,
            nexts.as_ptr(),
            carries.len(),
            count.as_ref().map_or(std::ptr::null(), |n| n as *const u32),
            0,
            std::ptr::null(),
            &mut lp,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    let value = shaped(c, "LoopValue", "f64", line, &[lp], "(('literal', 0),)");
    let state =
        kept.map(|(_, shape, _)| shaped(c, "LoopValue", "f64", shape, &[lp], "(('literal', 2),)"));
    (value, state)
}

/// `steps="auto"`: `b = A A` (with `held`, placed in `hd0`; else `b = solve(lu(A), A)`, an item a library call fills), then
/// `x = b (1 x)` and `t = t + 1` each step until `t >= 3`, over a mutable `x` of `n`.
fn stepping(n: i64, held_product: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let b = if held_product {
        held(c, typed(c, "mm", &[a, a], ""), "hd0", &sq)
    } else {
        let factor = typed(c, "lu", &[a], "");
        typed(c, "lu_solve", &[factor, a], "")
    };
    let value = steps_until_three(c, (n, None), |scaled, _| typed(c, "mv", &[b, scaled], ""));
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
    ];
    if held_product {
        slots.push(held_slot("hd0", 2, n * n));
    }
    fixture(c, vec![assign(c, "x", value, &line)], "Float64", slots)
}

/// The names the step of the sample split of `f` reads that the head declares and that neither ride with the sample nor are
/// bound again in the step.
fn unbound_in_the_step(f: &Fixture) -> Vec<String> {
    let wing = aether_writers::unit::wing::WingView::of::<Device>();
    let (split, _) = aether_writers::sample_split(f.ctx, f.walk, &f.unit, wing, "")
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .expect("the stepping kernel is split at its loop");
    let head = split.pre.declared_all();
    let bound = split.step.declared_all();
    split
        .step
        .reads_of(&head)
        .into_iter()
        .filter(|name| !bound.contains(name) && !split.live_ins.iter().any(|l| &l.0 == name))
        .collect()
}

#[test]
fn every_head_value_a_step_reads_rides_with_its_sample_or_is_bound_again_in_the_step() {
    // past the threshold the held plan places the product in a plane; at it, the solve's item is filled in the head
    for (n, held_product) in [(4, true), (WIDE, true), (2, false)] {
        let f = stepping(n, held_product);
        assert_eq!(
            unbound_in_the_step(&f),
            Vec::<String>::new(),
            "n {n}, held {held_product}"
        );
    }
}

#[test]
fn a_value_past_the_thread_s_limit_no_plan_covers_is_refused_naming_the_kernel_and_the_value() {
    // 81 elements is one past the matrix the thread keeps (64), 1089 one past the rolled form's largest order
    for n in [9, WIDE] {
        let f = unheld(&[n, n], "mm");
        for text in texts(&f) {
            let why = text.expect_err("a refusal").reason;
            let named = format!(
                "kernel 'k': a value of {} elements (mm) is read whole where no plane holds it",
                n * n
            );
            assert!(why.contains(&named), "{why}");
        }
    }
}

/// `X = op(A, B)` of the shape, stored whole, with no held plane: the plan leaves the value in the thread or misses it. A
/// value of rank three has its last element set to 7, and `y` is its first element plus its last: the thread keeps an item
/// of its own that the element reads read.
fn unheld(shape: &[i64], op: &str) -> Fixture {
    let c = kinds();
    let leaf = |name: &str, wire| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {wire}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (a, b) = (leaf("A", 0), leaf("B", 1));
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, shape),
        wide(Role::PlaneIn, "B", 1, shape),
        wide(Role::Mutable, "X", 2, shape),
    ];
    let value = typed(c, op, &[a, b], "");
    if shape.len() != 3 {
        return fixture(c, vec![assign(c, "X", value, shape)], "Float64", slots);
    }
    let index = |k: i64| make(c, "Const", "i32", &[], &format!("(('literal', {k}),)"));
    let last: Vec<u32> = shape.iter().map(|&e| index(e - 1)).collect();
    let mut ops = vec![value];
    ops.extend(&last);
    ops.push(make(c, "Const", "f64", &[], "(('literal', 7.0),)"));
    let set = shaped(
        c,
        "Op",
        "f64",
        shape,
        &ops,
        "(('kind', 'set_component_at'),)",
    );
    let at = |indices: Vec<u32>| {
        let mut ops = vec![set];
        ops.extend(indices);
        shaped(c, "Op", "f64", &[], &ops, "(('kind', 'component_at'),)")
    };
    let first = at(shape.iter().map(|_| index(0)).collect());
    let y = typed(c, "add", &[first, at(last)], "");
    slots.push(wide(Role::Mutable, "y", 3, &[]));
    let stores = vec![assign(c, "X", set, shape), assign(c, "y", y, &[])];
    fixture(c, stores, "Float64", slots)
}

/// Oracle: the products by hand over small integers, exact. A value of at most the thread's 64 elements is an item of the
/// thread: a 2 x 3 x 4 product by element and a 5 x 5 matrix product build and give the values of each sample on both writers.
#[test]
fn a_value_within_the_thread_s_limit_is_an_item_of_the_thread_and_gives_the_values_of_each_sample()
{
    let samples = 2;
    for (shape, op) in [(vec![2i64, 3, 4], "mul"), (vec![5, 5], "mm")] {
        let count: usize = shape.iter().product::<i64>() as usize;
        let (a, b) = (small(count * samples, 3), small(count * samples, 5));
        let mut planes = vec![
            ("A", false, a.clone()),
            ("B", false, b.clone()),
            ("X", false, vec![0.0; count * samples]),
        ];
        if shape.len() == 3 {
            planes.push(("y", false, vec![0.0; samples]));
        }
        let mut want = vec![0.0; count * samples];
        for s in 0..samples {
            for k in 0..count {
                want[k * samples + s] = if op == "mul" && k == count - 1 {
                    7.0
                } else if op == "mul" {
                    a[k * samples + s] * b[k * samples + s]
                } else {
                    product_entry(&a, &b, (k / 5, k % 5, s), 5, samples)
                };
            }
        }
        let test = format!("thread_item_{op}_{count}");
        if shape.len() == 3 {
            want.extend((0..samples).map(|s| a[s] * b[s] + 7.0));
        }
        for got in both_writers_with(&test, &unheld(&shape, op), &planes, &["y"]) {
            assert_eq!(got[2 * count * samples..].to_vec(), want, "{op} {count}");
        }
    }
}

#[test]
fn the_interchanged_host_form_carries_a_held_value_in_its_plane_never_per_sample_of_a_tile() {
    let f = carried(WIDE, "hd1");
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    // the form is the interchanged one: its trips run over the samples of a tile
    assert!(host.contains("hawk_tile"), "{host}");
    let rows: Vec<&str> = host
        .lines()
        .filter(|line| line.contains("<hawk_tile>(") && line.contains("hawk_hd"))
        .collect();
    assert_eq!(rows, Vec::<&str>::new(), "{host}");
}

/// Oracle: a held factorisation is its struct over its held planes, which the library fills in place: no item of the factor's
/// size is on the stack, and its eigenvalues are read where they lie, the item's element or the plane's element at the sample.
#[test]
fn a_held_factorisation_is_its_struct_over_its_planes_and_takes_no_item_of_its_size() {
    let (c, n) = (kinds(), 9);
    let a = square(c, "A", 0, n);
    let eigh = typed(c, "eigh", &[a], "");
    let factor = held_factor(c, eigh, &[("hd0", "f64"), ("hd1", "i32"), ("hd2", "f64")]);
    let values = typed(c, "eigh_w", &[factor], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &[n, n]),
        wide(Role::Mutable, "w", 1, &[n]),
        held_slot("hd0", 2, n),
        held_int_slot("hd1", 3, 1),
        held_slot("hd2", 4, n * n),
    ];
    let f = fixture(c, vec![assign(c, "w", values, &[n])], "Float64", slots);
    for (device, text) in written_by_writer(&f) {
        assert!(
            text.contains("aether::linalg::EighValues<Real, 9, "),
            "{text}"
        );
        assert!(
            !text.contains("aether::linalg::EighValues<Real, 9> "),
            "{text}"
        );
        assert!(!text.contains("aether::Item<Real, 9, 9> "), "{text}");
        assert!(
            text.contains("aether::linalg::eighValues<9>(hawk_lf0, "),
            "{text}"
        );
        let read = if device {
            "lut_hd0(hawk_lk, i.global())"
        } else {
            "hawk_lf0.w.data()[hawk_lk]"
        };
        assert!(text.contains(read), "{text}");
    }
}

/// `M = select(T, A, B)` with `T` the constant lower triangle of `n x n` booleans (the entries on and below the diagonal true).
fn lower_select(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let entries: Vec<u32> = (0..n * n)
        .map(|k| {
            let fields = format!(
                "(('literal', {}),)",
                if k % n <= k / n { "True" } else { "False" }
            );
            make(c, "Const", "bool", &[], &fields)
        })
        .collect();
    let lower = typed(c, "vec", &entries, &format!("({n}, {n})"));
    let m = shaped(c, "Select", "f64", &sq, &[lower, a, b], "()");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "M", 2, &sq),
    ];
    fixture(c, vec![assign(c, "M", m, &sq)], "Float64", slots)
}

#[test]
fn a_select_over_a_33_by_33_constant_truth_table_reads_its_static_table_in_one_rolled_loop() {
    for text in written(&lower_select(WIDE)) {
        assert_eq!(
            lines_with(&text, "static const bool hawk_tb").len(),
            1,
            "{text}"
        );
        let loops = lines_with(&text, "mut_M[i].at(hawk_lr, hawk_lc) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_lc < 33"), "{text}");
        assert!(loops[0].contains("[hawk_lk] ? "), "{text}");
        assert_eq!(lines_with(&text, "aether::Item<bool").len(), 0, "{text}");
    }
    // at the threshold the truths stay the select's own operand: no table, no loop
    for text in written(&lower_select(2)) {
        assert_eq!(lines_with(&text, "hawk_tb").len(), 0, "{text}");
        assert_eq!(lines_with(&text, "hawk_lk").len(), 0, "{text}");
    }
}

#[test]
fn a_select_over_a_33_by_33_constant_truth_table_gives_the_entrywise_values() {
    let (a, b) = (entries(3), entries(5));
    let got = run(
        "lower",
        &lower_select(WIDE),
        &driver(&[("A", a.clone()), ("B", b.clone())], None, &["M"]),
    );
    let n = WIDE as usize;
    let want: Vec<f64> = (0..n * n)
        .map(|k| if k % n <= k / n { a[k] } else { b[k] })
        .collect();
    assert_eq!(got, want);
}

/// `X = v * w` with `w = [T[k] for k in range(n)]`, a vector of `n` parts read from the lookup `T`: the held plan holds `w`
/// in `hd0` (its parts are distinct expressions), and the product is placed in the mutable plane `X`, as placement writes it.
fn placed_product_of_parts(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let v = shaped(c, "Leaf", "f64", &line, &[], fields);
    let table = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', 'T'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', (('i', {n}),)))");
    let t = make(c, "Leaf", "f64", &[], &table);
    let parts: Vec<u32> = (0..n)
        .map(|k| {
            let at = make(
                c,
                "Const",
                "i32",
                &[],
                &format!("(('literal', {}),)", (k * 7) % n),
            );
            make(
                c,
                "At",
                "f64",
                &[t, at],
                "(('kind', 'at'), ('literal', None), ('edge', 'unchecked'))",
            )
        })
        .collect();
    let w = held(c, typed(c, "vec", &parts, ""), "hd0", &line);
    let fields = "(('kind', 'vocab_read'), ('role', 'mutable'), ('name', 'X'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
    let x = shaped(c, "Leaf", "f64", &line, &[], fields);
    let product = typed(c, "mul", &[v, w], "");
    let placed = shaped(
        c,
        "Op",
        "f64",
        &line,
        &[product, x],
        "(('kind', 'resident'), ('literal', 'X'))",
    );
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::Mutable, "X", 1, &line),
        slot(Role::Lookup, "T", Dtype::F64, 2),
        held_slot("hd0", 3, n),
    ];
    fixture(c, vec![assign(c, "X", placed, &line)], "Float64", slots)
}

#[test]
fn a_held_vector_of_parts_read_by_a_placed_product_is_written_and_read_in_its_slice_by_element() {
    let f = placed_product_of_parts(64);
    let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
    // each part is written at its own element of the sample's column
    let written: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("lut_hd0(") && l.contains(", i.global()) = "))
        .collect();
    assert!(!written.is_empty(), "{text}");
    assert!(!text.contains("aether::rt::store(hawk_hd0_"), "{text}");
}

/// `r = v; for j in range(n): r[j] = 2 v[j]`, the carry `r` held in `hd0` and each next value, a write of one element, in
/// `hd1`, as the held plan places them.
fn doubled_by_element(n: i64) -> Fixture {
    doubled_by_element_held(n, true)
}

/// `doubled_by_element`, the carry and its next value held by the plan when `planned`, else the loop's own variable.
fn doubled_by_element_held(n: i64, planned: bool) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let v = shaped(c, "Leaf", "f64", &line, &[], fields);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        &line,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'r'))",
    );
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let entry = typed(
        c,
        "mul",
        &[typed(c, "component_at", &[v, index], ""), two],
        "",
    );
    let set = typed(c, "set_component_at", &[carry, index, entry], "");
    let (next, init) = if planned {
        (held(c, set, "hd1", &line), held(c, v, "hd0", &line))
    } else {
        (set, v)
    };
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
            n,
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
    let value = shaped(c, "LoopValue", "f64", &line, &[lp], "(('literal', 0),)");
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::Mutable, "X", 1, &line),
    ];
    let slots = if planned {
        [slots, vec![held_slot("hd0", 2, n), held_slot("hd1", 3, n)]].concat()
    } else {
        slots
    };
    let mut f = fixture(c, vec![assign(c, "X", value, &line)], "Float64", slots);
    // a store at a run-time index is costed for either width of the scalar
    f.unit.machine.select_weight.float32 = Some(1.5);
    f.unit.build.form.lean_width = Some(8);
    f
}

#[test]
fn a_held_carry_written_one_element_a_trip_is_stored_into_its_plane_and_takes_no_item() {
    for (device, text) in written_by_writer(&doubled_by_element(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        // one element store into the carry's slice a trip (in each form the text holds), and no copy of the carry anywhere:
        // the item's own subscript, or the element of the plane at the sample's index
        let slot = if device {
            "lut_hd0(hawk_k"
        } else {
            "hawk_hd0_2(hawk_k"
        };
        let stores: Vec<&str> = text
            .lines()
            .filter(|line| line.trim_start().starts_with(slot) && line.contains(") = "))
            .collect();
        assert!(!stores.is_empty(), "{text}");
        // the next value lies where the carry lies: the other plane the plan named is never written
        assert_eq!(lines_with(&text, "hawk_hd1_").len(), 0, "{text}");
        assert_eq!(
            lines_with(&text, ".data()[hawk_lk] = hawk_hd").len(),
            0,
            "{text}"
        );
    }
}

#[test]
fn a_held_carry_written_one_element_a_trip_gives_the_entrywise_values() {
    let (n, samples) = (64usize, 2);
    let v = small(n * samples, 3);
    let planes = [
        ("v", false, v.clone()),
        ("X", false, vec![0.0; n * samples]),
        ("hd0", true, vec![0.0; n * samples]),
        ("hd1", true, vec![0.0; n * samples]),
    ];
    let got = run(
        "doubled",
        &doubled_by_element(64),
        &plane_driver(&planes, samples),
    );
    let want: Vec<f64> = v.iter().map(|x| 2.0 * x).collect();
    assert_eq!(got[n * samples..2 * n * samples].to_vec(), want);
}

/// `bf = select(s > 0, v * w, bf)` with `w = [T[k] for k in range(n)]` held in `hd1` and the select held in `hd0`, the
/// mutable plane `bf` read at its value when the launch starts, as the held plan places them.
fn held_select_of_a_mutable(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let read = |role: &str, kind: &str, name: &str, index: i64, shape: &[i64]| {
        let fields = format!("(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let s = read("plane_in", "vocab_read", "s", 0, &[]);
    let v = read("plane_in", "vocab_read", "v", 1, &line);
    let bf = read("mutable", "prior_read", "bf", 2, &line);
    let table = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', 'T'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', (('i', {n}),)))");
    let t = make(c, "Leaf", "f64", &[], &table);
    let parts: Vec<u32> = (0..n)
        .map(|k| {
            let at = make(
                c,
                "Const",
                "i32",
                &[],
                &format!("(('literal', {}),)", (k * 7) % n),
            );
            make(
                c,
                "At",
                "f64",
                &[t, at],
                "(('kind', 'at'), ('literal', None), ('edge', 'unchecked'))",
            )
        })
        .collect();
    let w = held(c, typed(c, "vec", &parts, ""), "hd1", &line);
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let on = typed(c, "gt", &[s, zero], "");
    let chosen = shaped(
        c,
        "Select",
        "f64",
        &line,
        &[on, typed(c, "mul", &[v, w], ""), bf],
        "()",
    );
    let slots = vec![
        slot(Role::PlaneIn, "s", Dtype::F64, 0),
        wide(Role::PlaneIn, "v", 1, &line),
        wide(Role::Mutable, "bf", 2, &line),
        slot(Role::Lookup, "T", Dtype::F64, 3),
        held_slot("hd0", 4, n),
        held_slot("hd1", 5, n),
    ];
    fixture(
        c,
        vec![assign(c, "bf", held(c, chosen, "hd0", &line), &line)],
        "Float64",
        slots,
    )
}

#[test]
fn a_held_select_reading_a_mutable_plane_is_one_rolled_loop_into_its_slice() {
    for (device, text) in written_by_writer(&held_select_of_a_mutable(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(
            &text,
            &format!("hawk_lk < 64; ++hawk_lk) {}", written_into(device, "hd0")),
        );
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("mut_bf"), "{text}");
    }
}

#[test]
fn a_held_select_reading_a_mutable_plane_gives_the_entrywise_values() {
    let (n, samples) = (64usize, 2);
    let (v, b, t) = (small(n * samples, 3), small(n * samples, 5), small(n, 7));
    let planes = [
        ("s", false, vec![1.0, -1.0]),
        ("v", false, v.clone()),
        ("bf", false, b.clone()),
        ("T", true, t.clone()),
        ("hd0", true, vec![0.0; n * samples]),
        ("hd1", true, vec![0.0; n * samples]),
    ];
    let got = run(
        "held_select",
        &held_select_of_a_mutable(64),
        &plane_driver(&planes, samples),
    );
    let start = samples + n * samples;
    // sample 0 takes `v * w`, sample 1 keeps `bf`; the planes are component-major
    let want: Vec<f64> = (0..n * samples)
        .map(|at| {
            let (k, sample) = (at / samples, at % samples);
            if sample == 0 {
                v[at] * t[(k * 7) % n]
            } else {
                b[at]
            }
        })
        .collect();
    assert_eq!(got[start..start + n * samples].to_vec(), want);
}

/// `S = A; for t in range(3): S = S + B`, the carry held in `hd0` and each next value, an elementwise sum, in `hd1`, as the
/// held plan places them.
fn carried_sum(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        &sq,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 's'))",
    );
    let init = held(c, a, "hd0", &sq);
    let product = held(c, typed(c, "add", &[carry, b], ""), "hd1", &sq);
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [carry].as_ptr(),
            1,
            [init].as_ptr(),
            [product].as_ptr(),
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
    let value = shaped(c, "LoopValue", "f64", &sq, &[lp], "(('literal', 0),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
        held_slot("hd1", 4, n * n),
    ];
    fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots)
}

#[test]
fn a_held_elementwise_next_value_of_a_held_carry_reads_the_carry_in_its_slice_by_element() {
    let f = carried_sum(WIDE);
    let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
    let loops = element_loops(&text, "lut_hd1(hawk_lk, i.global()) = ");
    assert!(!loops.is_empty(), "{text}");
    assert!(
        loops
            .iter()
            .all(|line| line.contains("lut_hd0(hawk_lk, i.global())")),
        "{text}"
    );
}

/// `X = splat(c, n) * v`, the splat of the scalar plane `c` held in `hd0` as the held plan places it, the product stored
/// whole: a splat is one scalar at every index.
fn held_splat(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let read = |name: &str, index: i64, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (scalar, v) = (read("c", 0, &[]), read("v", 1, &line));
    let splat = shaped(
        c,
        "Op",
        "f64",
        &line,
        &[scalar],
        &format!("(('kind', 'splat'), ('literal', ({n},)))"),
    );
    let product = typed(c, "mul", &[held(c, splat, "hd0", &line), v], "");
    let slots = vec![
        slot(Role::PlaneIn, "c", Dtype::F64, 0),
        wide(Role::PlaneIn, "v", 1, &line),
        wide(Role::Mutable, "X", 2, &line),
        held_slot("hd0", 3, n),
    ];
    fixture(c, vec![assign(c, "X", product, &line)], "Float64", slots)
}

#[test]
fn a_held_splat_is_its_scalar_written_into_its_slice_by_element() {
    for (device, text) in written_by_writer(&held_splat(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(
            &text,
            &format!("hawk_lk < 64; ++hawk_lk) {}", written_into(device, "hd0")),
        );
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("psc_c"), "{text}");
    }
}

#[test]
fn a_held_splat_gives_the_entrywise_values() {
    let (n, samples) = (64usize, 2);
    let v = small(n * samples, 3);
    let planes = [
        ("c", false, vec![2.0, -3.0]),
        ("v", false, v.clone()),
        ("X", false, vec![0.0; n * samples]),
        ("hd0", true, vec![0.0; n * samples]),
    ];
    let got = run(
        "held_splat",
        &held_splat(64),
        &plane_driver(&planes, samples),
    );
    let start = samples + n * samples;
    let want: Vec<f64> = (0..n * samples)
        .map(|at| [2.0, -3.0][at % samples] * v[at])
        .collect();
    assert_eq!(got[start..start + n * samples].to_vec(), want);
}

/// `s = sum(a * b)` over the input planes `a` and `b` of `n`, with the wide values placed as placement places them: the
/// product in a window of its own.
fn windowed_sum(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let read = |name: &str, index: i64| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", &line, &[], &fields)
    };
    let (a, b) = (read("a", 0), read("b", 1));
    let product = typed(c, "mul", &[a, b], "");
    let total = typed(c, "sum", &[product], "");
    let sink = make(c, "Assign", "f64", &[total], "(('name', 's'),)");
    let (mut made, mut count, mut changed, rolled) = ([0u32; 1], 0usize, 0, 4i64);
    // SAFETY: `c` is a live context and every buffer is sized as the door states.
    let status = unsafe {
        raptor_door::decl::rw_wide_place(
            c.raw(),
            &sink,
            1,
            0,
            [2i64, 4, 0, 8, 4096].as_ptr(),
            5,
            8,
            &rolled,
            c"auto".as_ptr(),
            c"".as_ptr(),
            made.as_mut_ptr(),
            1,
            &mut count,
            &mut changed,
        )
    };
    assert_eq!((status, changed), (0, 1), "{}", safe::last_error(c));
    let slots = vec![
        wide(Role::PlaneIn, "a", 0, &line),
        wide(Role::PlaneIn, "b", 1, &line),
        slot(Role::Mutable, "s", Dtype::F64, 2),
    ];
    fixture(c, made.to_vec(), "Float64", slots)
}

/// `y = v + sqrt(q)` where `q` is a zero vector of `n` entries with one written at the run-time index `k`: placement puts `q`
/// in a window of its own, so the whole-value function reads the window through its proxy.
fn windowed_root(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let read = |name: &str, index: i64, dtype: &str, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", dtype, shape, &[], &fields)
    };
    let (a, k) = (read("a", 0, "f64", &[]), read("k", 1, "i32", &[]));
    let v = read("v", 3, "f64", &line);
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let zeros = shaped(
        c,
        "Op",
        "f64",
        &line,
        &[zero],
        &format!("(('kind', 'splat'), ('literal', ({n},)))"),
    );
    let written = shaped(
        c,
        "Op",
        "f64",
        &line,
        &[zeros, k, a],
        "(('kind', 'set_component_at'),)",
    );
    let root = typed(c, "sqrt", &[written], "");
    let sink = assign(c, "y", typed(c, "add", &[v, root], ""), &line);
    let (mut made, mut count, mut changed, rolled) = ([0u32; 1], 0usize, 0, 4i64);
    // SAFETY: `c` is a live context and every buffer is sized as the door states.
    let status = unsafe {
        raptor_door::decl::rw_wide_place(
            c.raw(),
            &sink,
            1,
            0,
            [0i64, 0, 0, 0, 0].as_ptr(),
            5,
            8,
            &rolled,
            c"auto".as_ptr(),
            c"".as_ptr(),
            made.as_mut_ptr(),
            1,
            &mut count,
            &mut changed,
        )
    };
    assert_eq!((status, changed), (0, 1), "{}", safe::last_error(c));
    let slots = vec![
        slot(Role::PlaneIn, "a", Dtype::F64, 0),
        slot(Role::PlaneIn, "k", Dtype::integer("i32"), 1),
        wide(Role::Mutable, "y", 2, &line),
        wide(Role::PlaneIn, "v", 3, &line),
    ];
    let mut f = fixture(c, made.to_vec(), "Float64", slots);
    // a store at a run-time index is costed for either width of the scalar
    f.unit.machine.select_weight.float32 = Some(1.5);
    f.unit.machine.select_weight.float64 = Some(1.5);
    f.unit.build.form.lean_width = Some(8);
    f.unit.build.form.rolled_fold_min = 1 << 20;
    f
}

#[test]
fn a_window_value_read_whole_by_the_host_per_sample_form_is_an_item_of_the_host_thread_and_placed_on_the_device(
) {
    let [host, device] =
        texts(&windowed_sum(64)).map(|text| text.unwrap_or_else(|why| panic!("{}", why.reason)));
    assert_eq!(
        lines_with(
            &host,
            "const aether::Item<Real, 64> hawk_it0 = vin_a_i.cwiseMul(vin_b_i);"
        )
        .len(),
        1,
        "{host}"
    );
    assert_eq!(
        lines_with(&host, "aether::rt::sum(hawk_it0)").len(),
        1,
        "{host}"
    );
    assert_eq!(items_on_the_stack(&device), Vec::<&str>::new(), "{device}");
    assert_eq!(
        lines_with(&device, "aether::rt::sum(win_hwd0_i)").len(),
        1,
        "{device}"
    );
}

/// The input plane `name` of `shape`, the slot `index` of the walk.
fn plane_of(c: RxCtxPtr, name: &str, index: usize, shape: &[i64]) -> u32 {
    let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
    shaped(c, "Leaf", "f64", shape, &[], &fields)
}

/// `y = mv(A, v + w)` with `A` of `8 x n`: a vector of `n` elements, the sum, read whole by a library product.
fn product_of_a_sum(n: i64) -> Fixture {
    let c = kinds();
    let a = plane_of(c, "A", 0, &[8, n]);
    let (v, w) = (plane_of(c, "v", 1, &[n]), plane_of(c, "w", 2, &[n]));
    let sum = typed(c, "add", &[v, w], "");
    let product = typed(c, "mv", &[a, sum], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &[8, n]),
        wide(Role::PlaneIn, "v", 1, &[n]),
        wide(Role::PlaneIn, "w", 2, &[n]),
        wide(Role::Mutable, "y", 3, &[8]),
    ];
    fixture(c, vec![assign(c, "y", product, &[8])], "Float64", slots)
}

/// `Y = mv(A, x)` with `A` of `n x 8`: a vector of `n` elements a library product makes.
fn long_product(n: i64) -> Fixture {
    let c = kinds();
    let a = plane_of(c, "A", 0, &[n, 8]);
    let x = plane_of(c, "x", 1, &[8]);
    let product = typed(c, "mv", &[a, x], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &[n, 8]),
        wide(Role::PlaneIn, "x", 1, &[8]),
        wide(Role::Mutable, "Y", 2, &[n]),
    ];
    fixture(c, vec![assign(c, "Y", product, &[n])], "Float64", slots)
}

#[test]
fn a_vector_past_the_threshold_read_whole_by_a_library_is_an_item_of_the_thread() {
    for text in written(&product_of_a_sum(65)) {
        assert!(text.contains("aether::Item<Real, 65>"), "{text}");
    }
}

#[test]
fn a_vector_past_the_threshold_a_library_makes_is_an_item_of_the_thread() {
    for text in written(&long_product(65)) {
        assert!(text.contains("aether::Item<Real, 65>"), "{text}");
    }
}

/// `X = outer(2 u, v)` over the input vectors `u` and `v` of `n`, the product held in `hd0` as the held plan places it and
/// stored whole; at `n` of at most `rolled_fold_min` the doubled vector is a value of the thread.
fn held_outer(n: i64) -> Fixture {
    let (c, line, sq) = (kinds(), [n], [n, n]);
    let (u, v) = (plane_of(c, "u", 0, &line), plane_of(c, "v", 1, &line));
    let doubled = typed(c, "add", &[u, u], "");
    let product = typed(c, "outer", &[doubled, v], "");
    let slots = vec![
        wide(Role::PlaneIn, "u", 0, &line),
        wide(Role::PlaneIn, "v", 1, &line),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
    ];
    fixture(
        c,
        vec![assign(c, "X", held(c, product, "hd0", &sq), &sq)],
        "Float64",
        slots,
    )
}

#[test]
fn a_held_outer_product_is_written_into_its_slice_by_element() {
    for (n, flat_items, rolled_items) in [(65, 0, 0), (8, 1, 0), (4, 1, 1)] {
        for (device, text) in written_by_writer(&held_outer(n)) {
            // a doubled vector of at most the wing's flat limit (`thread_elements_max` on the device, `rolled_fold_min` on the
            // others) is its own item, read by element
            let items = if device { flat_items } else { rolled_items };
            assert_eq!(items_on_the_stack(&text).len(), items, "{text}");
            let loops = element_loops(&text, &written_into(device, "hd0"));
            assert_eq!(loops.len(), 1, "{text}");
            // an outer product is read at the row and the column: no element is found by dividing
            assert!(loops[0].contains(&format!("hawk_lc < {n}")), "{text}");
            assert!(
                !loops[0].contains(" / ") && !loops[0].contains(" % "),
                "{text}"
            );
        }
    }
}

#[test]
fn a_held_outer_product_gives_the_products_of_the_entries() {
    for n in [8usize, 4] {
        outer_values(n);
    }
}

/// Checks the held outer product of `n` against the products of the entries, over two samples.
fn outer_values(n: usize) {
    let samples = 2;
    let (u, v) = (small(n * samples, 5), small(n * samples, 7));
    let planes = [
        ("u", false, u.clone()),
        ("v", false, v.clone()),
        ("X", false, vec![0.0; n * n * samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
    ];
    let got = run(
        &format!("held_outer_{n}"),
        &held_outer(n as i64),
        &plane_driver(&planes, samples),
    );
    let start = 2 * n * samples;
    // the planes are sample-fastest: entry k of sample s at k * samples + s
    let want: Vec<f64> = (0..n * n * samples)
        .map(|at| {
            let (k, s) = (at / samples, at % samples);
            2.0 * u[(k / n) * samples + s] * v[(k % n) * samples + s]
        })
        .collect();
    assert_eq!(got[start..start + n * n * samples].to_vec(), want);
}

/// `steps="auto"` over a factor made ahead of the loop: `x = solve(lu(M), 1 x)` each step until `t >= 3`, `M` the constant
/// matrix of `n` (entries `k % 3 + 3` on the diagonal, `k % 3` elsewhere) or, with `per_sample`, the input plane `A`.
fn solve_stepping(n: i64, per_sample: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let matrix = if per_sample {
        square(c, "A", 0, n)
    } else {
        let entries: Vec<u32> = (0..n * n)
            .map(|k| {
                let diagonal = if k % (n + 1) == 0 { 3 } else { 0 };
                let fields = format!("(('literal', {}.0),)", k % 3 + diagonal);
                make(c, "Const", "f64", &[], &fields)
            })
            .collect();
        typed(c, "vec", &entries, &format!("({n}, {n})"))
    };
    let factor = typed(c, "lu", &[matrix], "");
    let value = steps_until_three(c, (n, None), |scaled, _| {
        typed(c, "lu_solve", &[factor, scaled], "")
    });
    // the kernel finishes a sample whose scalar `e` passes one half, so the host writes it as a sample split
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ];
    let mut f = fixture(
        c,
        vec![assign(c, "x", value, &line), done],
        "Float64",
        slots,
    );
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}
/// A factorisation the thread keeps (of an input of at most 64 elements, or of a matrix the same in every sample, which the
/// held plan leaves to the thread) is made again in each step; one past that order the plan holds it, which the rows of
/// `factor_stepping` read in place.
#[test]
fn a_factorisation_the_thread_keeps_is_made_again_in_the_step_and_never_rides_with_its_sample() {
    for (n, per_sample) in [(8, true), (16, false)] {
        let [host, _] = texts(&solve_stepping(n, per_sample))
            .map(|text| text.unwrap_or_else(|why| panic!("{}", why.reason)));
        // no row stores the work struct as a matrix, and no step reads one back
        assert!(
            !host.contains(&format!("Item<Real, {n}, {n}>(hawk_lf")),
            "{host}"
        );
        assert!(
            !host.contains(&format!("<aether::Item<Real, {n}, {n}>, hawk_")),
            "{host}"
        );
        // the step fills its own work struct ahead of the solve that reads it
        let step = &host[host
            .find("hawk_abi::lane_get")
            .expect("a step reading its lanes")..];
        let fill = step
            .find(&format!("aether::linalg::lu<{n}>("))
            .expect("the factorisation made in the step");
        assert!(
            fill < step.find("aether::linalg::luSolve<1>(").expect("the solve"),
            "{host}"
        );
    }
}

#[test]
fn the_c_text_reads_a_constant_truth_table_as_its_zero_and_one_entries() {
    // below and above the fold threshold: the C target holds each truth entry as its integer 0 or 1, read by the choice
    for n in [2usize, WIDE as usize] {
        let f = lower_select(n as i64);
        let unit = writer_c::c::write(f.ctx, f.walk, &f.unit)
            .unwrap_or_else(|why| panic!("c, n {n}: {}", why.reason));
        for k in 0..n * n {
            let truth = usize::from(k % n <= k / n);
            let entry = format!("const int v2_{k} = {truth};");
            assert_eq!(
                lines_with(&unit.source, &entry).len(),
                1,
                "{entry}\n{}",
                unit.source
            );
            let choice = format!("(v2_{k} ? v3_{k} : v4_{k})");
            assert_eq!(
                lines_with(&unit.source, &choice).len(),
                1,
                "{choice}\n{}",
                unit.source
            );
        }
    }
}

#[test]
fn a_held_product_each_step_reads_is_read_in_its_slice_from_the_loop_body() {
    let (n, samples) = (WIDE as usize, 2);
    let (a, x0) = (small(n * n * samples, 3), small(n * samples, 5));
    let planes = [
        ("A", false, a.clone()),
        ("x", false, x0.clone()),
        ("hd0", true, vec![0.0; n * n * samples]),
    ];
    let got = run(
        "held_step",
        &stepping(WIDE, true),
        &plane_driver(&planes, samples),
    );
    // three steps of x = (A A) x, entry by entry in small integers, so every order of the sums gives these bits
    let mut want = x0.clone();
    for s in 0..samples {
        let entry = |r: usize, c: usize| component(&a, (r, c, s), n, samples);
        let square: Vec<f64> = (0..n * n)
            .map(|k| (0..n).map(|j| entry(k / n, j) * entry(j, k % n)).sum())
            .collect();
        let mut x: Vec<f64> = (0..n).map(|r| x0[r * samples + s]).collect();
        for _ in 0..3 {
            x = (0..n)
                .map(|r| (0..n).map(|c| square[r * n + c] * x[c]).sum())
                .collect();
        }
        for r in 0..n {
            want[r * samples + s] = x[r];
        }
    }
    let start = n * n * samples;
    assert_eq!(got[start..start + n * samples].to_vec(), want);
}

/// `y = dispatch(k, (A A) v, 2 v)` over the input plane `A` of `n x n` and the vector `v` of `n`: the product, held in `hd0`,
/// read only by the first arm.
fn held_in_an_arm(n: i64) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let v = plane_of(c, "v", 1, &line);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let key = shaped(c, "Leaf", "i32", &[], &[], fields);
    let product = held(c, typed(c, "mm", &[a, a], ""), "hd0", &sq);
    let first = typed(c, "mv", &[product, v], "");
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let second = typed(c, "mul", &[two, v], "");
    let chosen = shaped(c, "Dispatch", "f64", &line, &[key, first, second], "()");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "v", 1, &line),
        slot(Role::PlaneIn, "k", Dtype::integer("int32"), 2),
        wide(Role::Mutable, "y", 3, &line),
        held_slot("hd0", 4, n * n),
    ];
    fixture(c, vec![assign(c, "y", chosen, &line)], "Float64", slots)
}

#[test]
fn a_held_product_read_by_one_arm_of_a_dispatch_is_read_in_its_slice() {
    for text in written(&held_in_an_arm(WIDE)) {
        // the vectors of the arms are the thread's; no item holds the 33 x 33 product
        assert_eq!(
            lines_with(&text, "aether::Item<Real, 33, 33> "),
            Vec::<&str>::new(),
            "{text}"
        );
        assert!(lines_with(&text, "hawk_hd0_").len() >= 2, "{text}");
    }
}

/// `X = outer(v, w)` over the input vector `v` of `n` and the constant vector `w` (`w_j = j % 3 + 1`), the product held in
/// `hd0` and stored whole: the spread of a vector along the rows, as a diagonal is made.
fn spread(n: i64) -> Fixture {
    let (c, line, sq) = (kinds(), [n], [n, n]);
    let v = plane_of(c, "v", 0, &line);
    let entries: Vec<u32> = (0..n)
        .map(|j| {
            make(
                c,
                "Const",
                "f64",
                &[],
                &format!("(('literal', {}.0),)", j % 3 + 1),
            )
        })
        .collect();
    // a vector of entries takes no shape literal: its length is its count of entries
    let w = typed(c, "vec", &entries, "");
    let product = typed(c, "outer", &[v, w], "");
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::Mutable, "X", 1, &sq),
        held_slot("hd0", 2, n * n),
    ];
    fixture(
        c,
        vec![assign(c, "X", held(c, product, "hd0", &sq), &sq)],
        "Float64",
        slots,
    )
}

#[test]
fn a_held_outer_product_with_a_constant_vector_reads_its_entries_where_they_lie() {
    for n in [4i64, 65] {
        for (device, text) in written_by_writer(&spread(n)) {
            assert_eq!(
                lines_with(&text, &format!("aether::Item<Real, {n}, {n}> ")),
                Vec::<&str>::new(),
                "{text}"
            );
            let loops = element_loops(&text, &written_into(device, "hd0"));
            assert_eq!(loops.len(), 1, "{text}");
            // an outer product is read at the row and the column: no element is found by dividing
            assert!(loops[0].contains(&format!("hawk_lc < {n}")), "{text}");
            assert!(
                !loops[0].contains(" / ") && !loops[0].contains(" % "),
                "{text}"
            );
            // past the threshold the constant vector is its static table, as a constant matrix is
            let tables = lines_with(&text, "static const Real hawk_tb").len();
            assert_eq!(tables, usize::from(n == 65), "{text}");
        }
    }
}

#[test]
fn a_held_outer_product_with_a_constant_vector_gives_the_products_of_the_entries() {
    for n in [4usize, WIDE as usize] {
        let samples = 2;
        let v = small(n * samples, 5);
        let planes = [
            ("v", false, v.clone()),
            ("X", false, vec![0.0; n * n * samples]),
            ("hd0", true, vec![0.0; n * n * samples]),
        ];
        let got = run(
            &format!("spread_{n}"),
            &spread(n as i64),
            &plane_driver(&planes, samples),
        );
        let start = n * samples;
        let want: Vec<f64> = (0..n * n * samples)
            .map(|at| {
                let (k, s) = (at / samples, at % samples);
                v[(k / n) * samples + s] * ((k % n) % 3 + 1) as f64
            })
            .collect();
        assert_eq!(got[start..start + n * n * samples].to_vec(), want, "n {n}");
    }
}

/// The second arm of `held_dispatch`: the input plane, a splat of a scalar, or a table of constants.
#[derive(Clone, Copy, Debug)]
enum OtherArm {
    Plane,
    Splat,
    Table,
}

/// `Y = dispatch(k, outer(u, v), other)` over the vectors `u`, `v` of `n` and the selector `k` (a real plane cast to an
/// integer), the dispatch held in `hd1` and its first arm in `hd0`, as the held plan places them.
fn held_dispatch(n: i64, other: OtherArm) -> Fixture {
    let (c, line, sq) = (kinds(), [n], [n, n]);
    let (u, v) = (plane_of(c, "u", 0, &line), plane_of(c, "v", 1, &line));
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let key = make(
        c,
        "Op",
        "i32",
        &[e],
        "(('kind', 'cast'), ('literal', None))",
    );
    let first = held(c, typed(c, "outer", &[u, v], ""), "hd0", &sq);
    let second = match other {
        OtherArm::Plane => square(c, "A", 3, n),
        OtherArm::Splat => {
            let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
            shaped(
                c,
                "Op",
                "f64",
                &sq,
                &[half],
                &format!("(('kind', 'splat'), ('literal', ({n}, {n})))"),
            )
        }
        OtherArm::Table => {
            let entries: Vec<u32> = (0..n * n)
                .map(|k| {
                    make(
                        c,
                        "Const",
                        "f64",
                        &[],
                        &format!("(('literal', {}.0),)", k % 3),
                    )
                })
                .collect();
            typed(c, "vec", &entries, &format!("({n}, {n})"))
        }
    };
    let chosen = shaped(c, "Dispatch", "f64", &sq, &[key, first, second], "()");
    let slots = vec![
        wide(Role::PlaneIn, "u", 0, &line),
        wide(Role::PlaneIn, "v", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        wide(Role::PlaneIn, "A", 3, &sq),
        wide(Role::Mutable, "Y", 4, &sq),
        held_slot("hd0", 5, n * n),
        held_slot("hd1", 6, n * n),
    ];
    fixture(
        c,
        vec![assign(c, "Y", held(c, chosen, "hd1", &sq), &sq)],
        "Float64",
        slots,
    )
}

#[test]
fn a_held_dispatch_copies_its_chosen_arm_into_its_slice_in_each_branch() {
    for other in [OtherArm::Plane, OtherArm::Splat, OtherArm::Table] {
        for (device, text) in written_by_writer(&held_dispatch(WIDE, other)) {
            assert_eq!(
                lines_with(&text, "aether::Item<Real, 33, 33> "),
                Vec::<&str>::new(),
                "{other:?}\n{text}"
            );
            let into = written_into(device, "hd1");
            assert_eq!(element_loops(&text, &into).len(), 2, "{other:?}\n{text}");
        }
    }
}

#[test]
fn a_held_dispatch_gives_the_chosen_arm_of_each_sample() {
    let (n, samples) = (WIDE as usize, 2);
    let (u, v, a) = (
        small(n * samples, 5),
        small(n * samples, 7),
        small(n * n * samples, 3),
    );
    let planes = [
        ("u", false, u.clone()),
        ("v", false, v.clone()),
        ("e", false, vec![0.0, 1.0]),
        ("A", false, a.clone()),
        ("Y", false, vec![0.0; n * n * samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
        ("hd1", true, vec![0.0; n * n * samples]),
    ];
    let got = run(
        "held_dispatch",
        &held_dispatch(WIDE, OtherArm::Plane),
        &plane_driver(&planes, samples),
    );
    let start = 2 * n * samples + samples + n * n * samples;
    // sample 0 takes the outer product, sample 1 the plane
    let want: Vec<f64> = (0..n * n * samples)
        .map(|at| {
            let (k, s) = (at / samples, at % samples);
            if s == 0 {
                u[(k / n) * samples] * v[(k % n) * samples]
            } else {
                a[at]
            }
        })
        .collect();
    assert_eq!(got[start..start + n * n * samples].to_vec(), want);
}

/// `X = outer(w, v)` with `w` the vector of `n` entries each the scalar plane `c` (entries computed, not constants) and `v` the
/// input vector of `n`, the product held in `hd0` and stored whole.
fn computed_spread(n: i64) -> Fixture {
    let (c, line, sq) = (kinds(), [n], [n, n]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'c'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let scalar = shaped(c, "Leaf", "f64", &[], &[], fields);
    let doubled = typed(c, "add", &[scalar, scalar], "");
    let entries = vec![doubled; usize::try_from(n).expect("a length")];
    let w = typed(c, "vec", &entries, "");
    let v = plane_of(c, "v", 1, &line);
    let product = typed(c, "outer", &[w, v], "");
    let slots = vec![
        slot(Role::PlaneIn, "c", Dtype::F64, 0),
        wide(Role::PlaneIn, "v", 1, &line),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
    ];
    fixture(
        c,
        vec![assign(c, "X", held(c, product, "hd0", &sq), &sq)],
        "Float64",
        slots,
    )
}

#[test]
fn a_held_outer_product_of_a_computed_vector_reads_it_as_a_thread_item_by_element() {
    for n in [4i64, WIDE] {
        for (device, text) in written_by_writer(&computed_spread(n)) {
            assert_eq!(
                lines_with(&text, &format!("aether::Item<Real, {n}, {n}> ")),
                Vec::<&str>::new(),
                "{text}"
            );
            let loops = element_loops(&text, &written_into(device, "hd0"));
            assert_eq!(loops.len(), 1, "{text}");
            // an outer product is read at the row and the column: no element is found by dividing
            assert!(loops[0].contains(&format!("hawk_lc < {n}")), "{text}");
            assert!(
                !loops[0].contains(" / ") && !loops[0].contains(" % "),
                "{text}"
            );
            assert!(loops[0].contains(".data()[hawk_lr]"), "{text}");
        }
    }
}

#[test]
fn a_held_outer_product_of_a_computed_vector_gives_the_products_of_the_entries() {
    for n in [4usize, WIDE as usize] {
        let samples = 2;
        let v = small(n * samples, 5);
        let planes = [
            ("c", false, vec![1.5, -2.0]),
            ("v", false, v.clone()),
            ("X", false, vec![0.0; n * n * samples]),
            ("hd0", true, vec![0.0; n * n * samples]),
        ];
        let got = run(
            &format!("computed_spread_{n}"),
            &computed_spread(n as i64),
            &plane_driver(&planes, samples),
        );
        let start = samples + n * samples;
        let want: Vec<f64> = (0..n * n * samples)
            .map(|at| {
                let (k, s) = (at / samples, at % samples);
                2.0 * [1.5, -2.0][s] * v[(k % n) * samples + s]
            })
            .collect();
        assert_eq!(got[start..start + n * n * samples].to_vec(), want, "n {n}");
    }
}

/// A loop over `[0, trips)` at `depth` carrying the one value `name` of `shape` from `init` to `next(carry)`, leaving early when
/// `exit(next)` holds; returns the loop's value of the carry.
fn one_carry_loop(
    c: RxCtxPtr,
    (depth, trips, name, shape): (i64, i64, &str, &[i64]),
    init: u32,
    next: impl Fn(u32) -> u32,
    exit: impl Fn(u32) -> Option<u32>,
) -> u32 {
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        &format!("(('depth', {depth}), ('name', 'j{depth}'), ('bounds', None))"),
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        shape,
        &[],
        &format!("(('depth', {depth}), ('slot', 0), ('name', '{name}'))"),
    );
    let next = next(carry);
    let ended = exit(next);
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            &carry,
            1,
            &init,
            &next,
            0,
            trips,
            1,
            std::ptr::null(),
            0,
            ended.as_ref().map_or(std::ptr::null(), |e| e as *const u32),
            if ended.is_some() {
                &next
            } else {
                std::ptr::null()
            },
            usize::from(ended.is_some()),
            std::ptr::null(),
            0,
            std::ptr::null(),
            &mut lp,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    shaped(c, "LoopValue", "f64", shape, &[lp], "(('literal', 0),)")
}

/// `X = S` after an outer loop of 3 trips whose body runs an inner loop `r = r + 1` from 0 that leaves early at
/// `r >= e b`, then `S = S r` with the inner loop's value `r`: `S` an `n x n` matrix held in `hd0` and `hd1` and
/// `b = sum(S)` when `held_carry`, else the scalar plane `s` and `b = S`. The inner loop reads the outer carry, so it stays
/// nested; its suffix is a number past the walk's positions.
fn nested_early_exit(n: i64, held_carry: bool) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let read = |name: &str, index: i64| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", &[], &[], &fields)
    };
    let (one, zero) = (
        make(c, "Const", "f64", &[], "(('literal', 1.0),)"),
        make(c, "Const", "f64", &[], "(('literal', 0.0),)"),
    );
    let e = read("e", 0);
    let shape: &[i64] = if held_carry { &sq } else { &[] };
    let init = if held_carry {
        held(c, square(c, "A", 1, n), "hd0", &sq)
    } else {
        read("s", 1)
    };
    let outer = one_carry_loop(
        c,
        (0, 3, "S", shape),
        init,
        |s| {
            let r = one_carry_loop(
                c,
                (1, 64, "r", &[]),
                zero,
                |r| typed(c, "add", &[r, one], ""),
                |r| {
                    let bound = if held_carry {
                        typed(c, "sum", &[s], "")
                    } else {
                        s
                    };
                    Some(typed(c, "ge", &[r, typed(c, "mul", &[e, bound], "")], ""))
                },
            );
            let next = typed(c, "mul", &[s, r], "");
            if held_carry {
                held(c, next, "hd1", &sq)
            } else {
                next
            }
        },
        |_| None,
    );
    let mut slots = vec![slot(Role::PlaneIn, "e", Dtype::F64, 0)];
    if held_carry {
        slots.extend([
            wide(Role::PlaneIn, "A", 1, &sq),
            wide(Role::Mutable, "X", 2, &sq),
            held_slot("hd0", 3, n * n),
            held_slot("hd1", 4, n * n),
        ]);
        fixture(c, vec![assign(c, "X", outer, &sq)], "Float64", slots)
    } else {
        slots.extend([
            slot(Role::PlaneIn, "s", Dtype::F64, 1),
            slot(Role::Mutable, "X", Dtype::F64, 2),
        ]);
        fixture(
            c,
            vec![make(c, "Assign", "f64", &[outer], "(('name', 'X'),)")],
            "Float64",
            slots,
        )
    }
}

/// The host's `X` per sample after `nested_early_exit`, over `samples` samples of `e` and of the initial value.
fn nested_early_exit_run(held_carry: bool, e: &[f64], init: &[f64]) -> Vec<f64> {
    let samples = e.len();
    let mut planes = vec![("e", false, e.to_vec())];
    if held_carry {
        let size = init.len();
        planes.extend([
            ("A", false, init.to_vec()),
            ("X", false, vec![0.0; size]),
            ("hd0", true, vec![0.0; size]),
            ("hd1", true, vec![0.0; size]),
        ]);
    } else {
        planes.extend([
            ("s", false, init.to_vec()),
            ("X", false, vec![0.0; samples]),
        ]);
    }
    let got = run(
        "nested_early_exit",
        &nested_early_exit(WIDE, held_carry),
        &plane_driver(&planes, samples),
    );
    let start = samples + init.len();
    got[start..start + init.len()].to_vec()
}

/// Oracle: the loops of `nested_early_exit` stepped here per sample (`init` sample-fastest, `S` of `per_sample` entries);
/// every value is a small integer, so exact.
fn nested_early_exit_wanted(held_carry: bool, e: &[f64], init: &[f64]) -> Vec<f64> {
    let samples = e.len();
    let per_sample = init.len() / samples;
    let mut x = init.to_vec();
    for (sample, &e) in e.iter().enumerate() {
        let mut big_s: Vec<f64> = (0..per_sample)
            .map(|k| init[k * samples + sample])
            .collect();
        for _ in 0..3 {
            let bound = if held_carry {
                big_s.iter().sum()
            } else {
                big_s[0]
            };
            let mut r = 0.0;
            for _ in 0..64 {
                r += 1.0;
                if r >= e * bound {
                    break;
                }
            }
            big_s.iter_mut().for_each(|v| *v *= r);
        }
        for (k, v) in big_s.into_iter().enumerate() {
            x[k * samples + sample] = v;
        }
    }
    x
}

#[test]
fn a_nested_loop_with_an_early_exit_runs_whether_or_not_its_outer_carry_is_held() {
    let (e, scalar) = ([1.0, 0.5], [2.0, 6.0]);
    assert_eq!(
        nested_early_exit_run(false, &e, &scalar),
        nested_early_exit_wanted(false, &e, &scalar)
    );
    // positive entries, so the inner loop leaves at 35 and 17 trips in the first outer trip and runs all 64 after
    let matrix: Vec<f64> = small((WIDE * WIDE * 2) as usize, 3)
        .iter()
        .map(|v| v + 4.0)
        .collect();
    let e = [0.0078125, 0.00390625];
    assert_eq!(
        nested_early_exit_run(true, &e, &matrix),
        nested_early_exit_wanted(true, &e, &matrix)
    );
}

/// Two loops of 2 trips, the inner reading a value of the outer body (and, when `by_index`, the outer index), then the outer
/// step reading that value again: a value of `shape` `v` is carried and `X` is its final value. The inner body holds more
/// values than the outer scope keeps, so a reader the inner scope leaves behind would name a position past the outer scope.
fn inner_loop_reads_outer(shape: &[i64], by_index: bool) -> Fixture {
    let c = kinds();
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let v = shaped(c, "Leaf", "f64", shape, &[], fields);
    let konst = |literal: f64| {
        make(
            c,
            "Const",
            "f64",
            &[],
            &format!("(('literal', {literal:?}),)"),
        )
    };
    let (half, quarter, tenth) = (konst(0.5), konst(0.25), konst(0.1));
    let outer_index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j0'), ('bounds', None))",
    );
    let outer_carry = shaped(
        c,
        "LoopCarry",
        "f64",
        shape,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'acc'))",
    );
    // a value of the outer body that the inner body reads and the outer step reads again after the inner loop closed
    let shared = typed(c, "mul", &[outer_carry, quarter], "");
    let inner = one_carry_loop(
        c,
        (1, 2, "w", shape),
        outer_carry,
        |w| {
            let mut term = shared;
            if by_index {
                let at = typed(c, "mul", &[outer_index, tenth], "");
                term = typed(c, "add", &[term, at], "");
            }
            let kept = typed(c, "add", &[term, typed(c, "mul", &[w, half], "")], "");
            typed(c, "add", &[kept, typed(c, "mul", &[w, tenth], "")], "")
        },
        |_| None,
    );
    let next = typed(
        c,
        "add",
        &[typed(c, "add", &[outer_carry, inner], ""), shared],
        "",
    );
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            outer_index,
            &outer_carry,
            1,
            &v,
            &next,
            0,
            2,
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
    let value = shaped(c, "LoopValue", "f64", shape, &[lp], "(('literal', 0),)");
    fixture(
        c,
        vec![assign(c, "X", value, shape)],
        "Float64",
        vec![
            wide(Role::PlaneIn, "v", 0, shape),
            wide(Role::Mutable, "X", 1, shape),
        ],
    )
}

/// The host's `X` of `inner_loop_reads_outer` for `v`.
fn inner_loop_reads_outer_run(shape: &[i64], by_index: bool, v: &[f64]) -> Vec<f64> {
    let planes = [("v", false, v.to_vec()), ("X", false, vec![0.0; v.len()])];
    let got = run(
        &format!("inner_loop_reads_outer_{by_index}"),
        &inner_loop_reads_outer(shape, by_index),
        &plane_driver(&planes, 1),
    );
    got[v.len()..].to_vec()
}

#[test]
fn a_vector_carried_through_an_inner_loop_that_reads_the_outer_carry_is_written_and_run() {
    let v = [0.3, -0.2, 0.5];
    // the inner step is `w 0.6 + acc 0.25`: from `acc` it gives `0.85 acc`, then `0.76 acc`; the outer step adds it and `0.25 acc`
    let want: Vec<f64> = v.iter().map(|a| a * 2.01 * 2.01).collect();
    let got = inner_loop_reads_outer_run(&[3], false, &v);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-12, "{got:?} against {want:?}");
    }
}

#[test]
fn an_inner_loop_that_reads_the_outer_index_and_carry_is_written_and_run() {
    let v = [0.3, -0.2, 0.5];
    let got = inner_loop_reads_outer_run(&[3], true, &v);
    let step = |acc: f64, j: f64| {
        let w1 = acc * 0.6 + acc * 0.25 + j * 0.1;
        let w2 = w1 * 0.6 + acc * 0.25 + j * 0.1;
        acc + w2 + acc * 0.25
    };
    for (g, a) in got.iter().zip(&v) {
        let want = step(step(*a, 0.0), 1.0);
        assert!((g - want).abs() < 1e-12, "{got:?} against {want}");
    }
}

/// `steps="auto"`: each step `b = (A (t + 1)) A`, with `A (t + 1)` placed in `hd0` and `b` in `hd1`, then `x = b (1 x)`
/// and `t = t + 1` until `t >= 3`, over the input plane `A` of `n x n` and a mutable `x` of `n`: the step reads the input
/// leaf `A` inside the loop body. With `two_path`, the kernel the device writes a persistent entry for: its trips counted
/// by the uniform `steps`, a sample finished at `x[0] > 0`, one step of its own and the fused-steps word.
fn scaled_square_stepping(n: i64, two_path: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let steps = two_path.then(|| {
        let fields = "(('kind', 'vocab_read'), ('role', 'uniform'), ('name', 'steps'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
        shaped(c, "Leaf", "i32", &[], &[], fields)
    });
    let value = steps_until_three(c, (n, steps), |scaled, t| {
        let step = typed(c, "add", &[t, one], "");
        let scaled_a = held(c, typed(c, "mul", &[a, step], ""), "hd0", &sq);
        let product = held(c, typed(c, "mm", &[scaled_a, a], ""), "hd1", &sq);
        typed(c, "mv", &[product, scaled], "")
    });
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        held_slot("hd0", 2, n * n),
        held_slot("hd1", 3, n * n),
    ];
    let mut sinks = vec![assign(c, "x", value, &line)];
    if two_path {
        let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
        let first = make(
            c,
            "Op",
            "f64",
            &[value],
            "(('kind', 'component'), ('literal', 0))",
        );
        let past = make(
            c,
            "Op",
            "bool",
            &[first, zero],
            "(('kind', 'gt'), ('literal', None))",
        );
        sinks.push(make(c, "Finish", "bool", &[past], "(('name', 'done'),)"));
        slots.extend([
            slot(Role::Uniform, "steps", Dtype::integer("i32"), 4),
            slot(Role::Terminated, "done", Dtype::Bool, 5),
            slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 6),
            slot(Role::Lookup, "fused_steps", Dtype::integer("int32"), 7),
        ]);
    }
    let mut f = fixture(c, sinks, "Float64", slots);
    if two_path {
        f.unit.walk.as_mut().unwrap().finish = Some("done".into());
        f.unit.one_step = Some(aether_contract::types::OneStep {
            sinks: f.unit.sinks.clone(),
            walk: f.unit.walk.clone(),
        });
    }
    f
}

#[test]
fn a_step_reading_a_wide_input_binds_its_view_at_the_step_and_carries_none_of_it() {
    for two_path in [false, true] {
        let f = scaled_square_stepping(WIDE, two_path);
        let wing = aether_writers::unit::wing::WingView::of::<Device>();
        let (split, _) = aether_writers::sample_split(f.ctx, f.walk, &f.unit, wing, "")
            .unwrap_or_else(|why| panic!("{}", why.reason))
            .expect("the stepping kernel is split at its loop");
        let wide: Vec<&String> = split
            .live_ins
            .iter()
            .filter(|l| l.1.shape.len() == 2)
            .map(|l| &l.0)
            .collect();
        assert!(wide.is_empty(), "two-path {two_path}: {wide:?}");
        assert_eq!(
            split.step.lines[0].trim(),
            "const auto mtx_A_i = mtx_A[i];",
            "two-path {two_path}"
        );
    }
}

#[test]
fn the_persistent_entry_reads_a_wide_input_where_it_lies_and_copies_it_at_no_step() {
    let [_, device] = texts(&scaled_square_stepping(WIDE, true));
    let device = device.unwrap_or_else(|why| panic!("device: {}", why.reason));
    let persist = &device[device.find("k_persist(").expect("a persistent entry")..];
    let persist = &persist[..persist.find("k_range(").unwrap_or(persist.len())];
    assert!(!persist.contains("Item<Real, 33, 33> hawk_pl"), "{persist}");
    assert!(!persist.contains("Item<Real, 33, 33> mtx_A_i"), "{persist}");
    assert!(
        persist.contains("const auto mtx_A_i = mtx_A[i];"),
        "{persist}"
    );
}

#[test]
fn a_step_reading_a_wide_input_where_it_lies_carries_no_copy_of_it_and_gives_the_values_of_each_sample(
) {
    let (n, samples) = (WIDE as usize, 2);
    let (a, x0) = (small(n * n * samples, 3), small(n * samples, 5));
    let planes = [
        ("A", false, a.clone()),
        ("x", false, x0.clone()),
        ("hd0", true, vec![0.0; n * n * samples]),
        ("hd1", true, vec![0.0; n * n * samples]),
    ];
    let f = scaled_square_stepping(WIDE, false);
    // the host carries x and t per sample, never a row of A
    let [host, _] = texts(&f);
    let host = host.unwrap_or_else(|why| panic!("host: {}", why.reason));
    assert!(!host.contains("hawk_r_mtx_A_i"), "{host}");
    let got = run("wide_input_step", &f, &plane_driver(&planes, samples));
    // Oracle: three steps of x = ((t + 1) A A) x, entry by entry over small integers, so every order of the sums gives these bits
    let mut want = x0.clone();
    for s in 0..samples {
        let entry = |r: usize, c: usize| component(&a, (r, c, s), n, samples);
        let square: Vec<f64> = (0..n * n)
            .map(|k| (0..n).map(|j| entry(k / n, j) * entry(j, k % n)).sum())
            .collect();
        let mut x: Vec<f64> = (0..n).map(|r| x0[r * samples + s]).collect();
        for t in 0..3 {
            let scale = f64::from(t + 1);
            x = (0..n)
                .map(|r| (0..n).map(|c| scale * square[r * n + c] * x[c]).sum())
                .collect();
        }
        for r in 0..n {
            want[r * samples + s] = x[r];
        }
    }
    let start = n * n * samples;
    assert_eq!(got[start..start + n * samples].to_vec(), want);
}

#[test]
fn a_sample_split_whose_step_reads_a_wide_mutable_plane_by_value_is_refused_naming_its_size() {
    // a mutable plane keeps its own rule: read by element inside the loop, it is the head's copy, which the step would carry
    let (c, sq, line) = (kinds(), [WIDE, WIDE], [WIDE]);
    let m = square_of(c, "mutable", "M", 0, WIDE);
    let value = steps_until_three(c, (WIDE, None), |scaled, t| {
        let scaled_m = held(c, typed(c, "mul", &[m, t], ""), "hd0", &sq);
        typed(c, "mv", &[scaled_m, scaled], "")
    });
    let slots = vec![
        wide(Role::Mutable, "M", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        held_slot("hd0", 2, WIDE * WIDE),
    ];
    let f = fixture(c, vec![assign(c, "x", value, &line)], "Float64", slots);
    // the sample split, which the finishing kernels of every wing are written from, refuses it rather than copy it per step
    let wing = aether_writers::unit::wing::WingView::of::<Device>();
    let Err(why) = aether_writers::sample_split(f.ctx, f.walk, &f.unit, wing, "") else {
        panic!("the split carries a wide copy of M");
    };
    assert!(
        why.reason.contains("kernel 'k': each step reads a 33 x 33 matrix that the kernel computes before its steps"),
        "{}",
        why.reason
    );
    assert!(
        why.reason.ends_with("compute the matrix inside the step"),
        "{}",
        why.reason
    );
    for word in ["mut_M_i", "not in this build"] {
        assert!(!why.reason.contains(word), "{}", why.reason);
    }
}

/// The stage of a plain host unit, which the door's plan and class are asked for here.
fn host_stage() -> raptor_door::decl::rw_held_stage {
    use aether_writers::unit::wing::Wing;
    plain_stage(Host::FACTS, 0)
}

/// The build's form numbers of a host unit that states `frame` bytes for the body's frame (none when 0).
fn frame_settings(frame: i64) -> aether_contract::types::FormSettings {
    aether_contract::types::FormSettings {
        lazy_leaf_width: 8,
        rolled_fold_min: 4,
        lean_width: None,
        uniform_run: None,
        held_frame_bytes: (frame > 0).then_some(frame),
        group_local_scratch_bytes: None,
    }
}

/// The stage of a plain unit of the wing `facts` over a build that gives its body `frame` bytes.
fn plain_stage(
    facts: &aether_contract::wing::WingFacts,
    frame: i64,
) -> raptor_door::decl::rw_held_stage {
    stage_over(facts, frame, aether_writers::ir::analysis::Grouping::None)
}

/// The stage of a plain unit of the wing `facts` that holds `grouping`, over a build that gives its body `frame` bytes.
fn stage_over(
    facts: &aether_contract::wing::WingFacts,
    frame: i64,
    grouping: aether_writers::ir::analysis::Grouping,
) -> raptor_door::decl::rw_held_stage {
    aether_writers::ir::analysis::held_stage(
        facts,
        &aether_contract::types::Form::Plain,
        &frame_settings(frame),
        (grouping, &aether_contract::types::SinkPolicy::Plain),
    )
}

/// The stage of a plain device unit, whose held planes are element-major.
fn device_stage() -> raptor_door::decl::rw_held_stage {
    use aether_writers::unit::wing::Wing;
    plain_stage(Device::FACTS, 0)
}

/// Oracle: the layout is the wing's one-sample-per-thread fact on a thread stage only; a team stage keeps contiguous planes, and
/// a stage that runs once ranges over the run.
#[test]
fn a_stage_states_its_layout_from_the_wing_and_its_range_from_the_unit() {
    use aether_contract::types::{Form, Grid, TeamStage};
    use aether_writers::ir::analysis::held_stage;
    use aether_writers::unit::wing::Wing;
    use raptor_door::decl::{
        RW_HELD_CONTIGUOUS, RW_HELD_ELEMENT_MAJOR, RW_HELD_ONCE, RW_HELD_SAMPLE,
    };
    let team = Form::TeamStage(TeamStage {
        grid: Grid::Chunks,
        planes: vec![],
        reads: vec![],
        steps: vec![],
        active: None,
    });
    let stated = |facts, form: &Form| {
        let stage = held_stage(
            facts,
            form,
            &frame_settings(0),
            (
                aether_writers::ir::analysis::Grouping::None,
                &aether_contract::types::SinkPolicy::Plain,
            ),
        );
        (stage.unit, stage.layout)
    };
    let (device, host) = (Device::FACTS, Host::FACTS);
    assert_eq!(
        stated(device, &Form::Plain),
        (RW_HELD_SAMPLE, RW_HELD_ELEMENT_MAJOR)
    );
    assert_eq!(
        stated(device, &Form::Once),
        (RW_HELD_ONCE, RW_HELD_ELEMENT_MAJOR)
    );
    assert_eq!(stated(device, &team), (RW_HELD_SAMPLE, RW_HELD_CONTIGUOUS));
    assert_eq!(
        stated(host, &Form::Plain),
        (RW_HELD_SAMPLE, RW_HELD_CONTIGUOUS)
    );
    assert_eq!(
        stated(host, &Form::Once),
        (RW_HELD_ONCE, RW_HELD_CONTIGUOUS)
    );
}

/// The sinks the held plan of the door makes of `sinks` (each held value placed in its plane by a `resident`), and the name
/// and slice size of each plane it holds.
fn door_plan(
    c: RxCtxPtr,
    sinks: &[u32],
    stage: &raptor_door::decl::rw_held_stage,
) -> (Vec<u32>, Vec<(String, usize)>) {
    use raptor_door::decl::{rw_held_plan, rw_held_plane};
    let mut made = vec![u32::MAX; 64];
    let mut planes: Vec<rw_held_plane> = (0..16)
        .map(|_| rw_held_plane {
            name: [0; 16],
            dtype: 0,
            unit: 0,
            size: 0,
        })
        .collect();
    let (mut count, mut npl) = (0usize, 0usize);
    // SAFETY: the sinks are live handles of the context; `made` and `planes` hold the counts given, the names a terminated empty list.
    let status = unsafe {
        rw_held_plan(
            c.raw(),
            sinks.as_ptr(),
            sinks.len(),
            stage,
            c"".as_ptr(),
            made.as_mut_ptr(),
            made.len(),
            &mut count,
            planes.as_mut_ptr(),
            planes.len(),
            &mut npl,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    made.truncate(count);
    let planes = planes[..npl]
        .iter()
        .map(|p| {
            // SAFETY: the door writes each name terminated within its record.
            let name = unsafe { std::ffi::CStr::from_ptr(p.name.as_ptr()) };
            (name.to_str().unwrap().to_string(), p.size as usize)
        })
        .collect();
    (made, planes)
}

/// The signed permutation matrix of order 33 whose row `r` holds `scale` (negated on odd rows) in column `(m r + o) mod 33`,
/// row-major; every product of such matrices has one term per entry, so any order of its sums is exact.
fn signed_permutation(m: usize, o: usize, scale: f64) -> Vec<f64> {
    let n = WIDE as usize;
    let mut entries = vec![0.0; n * n];
    for r in 0..n {
        entries[r * n + (m * r + o) % n] = if r % 2 == 0 { scale } else { -scale };
    }
    entries
}

/// The product of two row-major matrices of order 33.
fn product(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = WIDE as usize;
    (0..n * n)
        .map(|k| (0..n).map(|j| x[k / n * n + j] * y[j * n + k % n]).sum())
        .collect()
}

/// The sample-fastest plane of the row-major matrices of each sample.
fn plane_from(samples: &[Vec<f64>]) -> Vec<f64> {
    let size = samples[0].len();
    (0..size * samples.len())
        .map(|e| samples[e % samples.len()][e / samples.len()])
        .collect()
}

/// The row-major matrix of sample `s` in a sample-fastest plane over `count` samples.
fn sample_of(plane: &[f64], s: usize, count: usize) -> Vec<f64> {
    (0..plane.len() / count)
        .map(|e| plane[e * count + s])
        .collect()
}

/// The 33 x 33 planes `a` and `b` (slots 0 and 1) and the selector `sel` (slot 2) of the door-plan rows.
fn door_inputs(c: RxCtxPtr) -> (u32, u32, u32) {
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'sel'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    (
        square(c, "a", 0, WIDE),
        square(c, "b", 1, WIDE),
        shaped(c, "Leaf", "i32", &[], &[], fields),
    )
}

/// A loop of 3 trips carrying two matrices of 33 x 33 from `inits`, each next value the product of the two carries, and its
/// two values after the loop.
fn two_carried_products(c: RxCtxPtr, inits: [u32; 2]) -> [u32; 2] {
    let sq = [WIDE, WIDE];
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carries: Vec<u32> = (0..2)
        .map(|slot| {
            shaped(
                c,
                "LoopCarry",
                "f64",
                &sq,
                &[],
                &format!("(('depth', 0), ('slot', {slot}), ('name', 'c{slot}'))"),
            )
        })
        .collect();
    let nexts = [
        typed(c, "mm", &[carries[0], carries[1]], ""),
        typed(c, "mm", &[carries[1], carries[0]], ""),
    ];
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            carries.as_ptr(),
            2,
            inits.as_ptr(),
            nexts.as_ptr(),
            0,
            3,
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
    [0, 1].map(|slot| {
        shaped(
            c,
            "LoopValue",
            "f64",
            &sq,
            &[lp],
            &format!("(('literal', {slot}),)"),
        )
    })
}

/// Runs the host text of the door's plan of `sinks` over two samples of `a`, `b` and the selector `sel`, with an output plane per
/// name of `outputs` (slots from 3, in order); returns the matrices of the outputs of each sample.
fn run_door_plan(
    test: &str,
    c: RxCtxPtr,
    sinks: &[u32],
    outputs: &[&str],
    inputs: ([Vec<f64>; 2], [Vec<f64>; 2], [i32; 2]),
) -> [Vec<Vec<f64>>; 2] {
    let (made, planes) = door_plan(c, sinks, &host_stage());
    assert!(!planes.is_empty(), "the plan holds the products");
    let sq = [WIDE, WIDE];
    let mut slots = vec![
        wide(Role::PlaneIn, "a", 0, &sq),
        wide(Role::PlaneIn, "b", 1, &sq),
        slot(Role::PlaneIn, "sel", Dtype::integer("int32"), 2),
    ];
    let mut index = 3;
    for name in outputs {
        slots.push(wide(Role::Mutable, name, index, &sq));
        index += 1;
    }
    for (name, size) in &planes {
        slots.push(held_slot(name, index, *size as i64));
        index += 1;
    }
    let f = fixture(c, made, "Float64", slots);
    let size = (WIDE * WIDE) as usize;
    let (a, b, k) = inputs;
    let mut values = vec![
        ("a", false, plane_from(&a)),
        ("b", false, plane_from(&b)),
        ("sel", false, vec![0.0; 2]),
    ];
    values.extend(
        outputs
            .iter()
            .map(|&name| (name, false, vec![0.0; 2 * size])),
    );
    values.extend(
        planes
            .iter()
            .map(|(name, size)| (name.as_str(), true, vec![0.0; 2 * size])),
    );
    // the selector plane holds 32-bit integers
    let driver = plane_driver(&values, 2).replace(
        "    static double sel[2] = {0.0, 0.0};\n",
        &format!("    static std::int32_t selWords[4] = {{{}, {}, 0, 0}};\n    double* sel = reinterpret_cast<double*>(selWords);\n", k[0], k[1]),
    );
    assert!(driver.contains("selWords"), "{driver}");
    let got = run(test, &f, &driver);
    let start = 2 + 2 * 2 * size;
    let output = |j: usize| &got[start + j * 2 * size..start + (j + 1) * 2 * size];
    [0, 1].map(|s| {
        (0..outputs.len())
            .map(|j| sample_of(output(j), s, 2))
            .collect()
    })
}

/// Two samples of `a` and `b`, signed permutations of different columns and scales, and the selector at 0 then 1.
fn door_data() -> ([Vec<f64>; 2], [Vec<f64>; 2], [i32; 2]) {
    (
        [signed_permutation(2, 1, 2.0), signed_permutation(4, 7, 1.0)],
        [signed_permutation(5, 3, 1.0), signed_permutation(7, 2, 3.0)],
        [0, 1],
    )
}

/// Oracle: three trips of `(c0, c1) = (c0 c1, c1 c0)` from `inits`, stepped here.
fn carried_products_wanted(mut c0: Vec<f64>, mut c1: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    for _ in 0..3 {
        (c0, c1) = (product(&c0, &c1), product(&c1, &c0));
    }
    (c0, c1)
}

/// The dispatch of the selector `key` over the matrices `arms`: the first at 0, the second at 1.
fn dispatch_of(c: RxCtxPtr, key: u32, arms: [u32; 2]) -> u32 {
    shaped(
        c,
        "Dispatch",
        "f64",
        &[WIDE, WIDE],
        &[key, arms[0], arms[1]],
        "()",
    )
}

#[test]
fn a_held_carry_keeps_its_plane_until_its_loop_value_is_read_last_and_gives_the_values_of_each_sample(
) {
    // Y0 = Q with H = LV0 a, G = H H, Q = G H made after the loop, then Y1 = LV1 read from the second carry's plane
    let c = kinds();
    let (a, b, _) = door_inputs(c);
    let sq = [WIDE, WIDE];
    let [first, second] = two_carried_products(c, [a, b]);
    let h = typed(c, "mm", &[first, a], "");
    let g = typed(c, "mm", &[h, h], "");
    let q = typed(c, "mm", &[g, h], "");
    let sinks = [assign(c, "y0", q, &sq), assign(c, "y1", second, &sq)];
    let data = door_data();
    let got = run_door_plan("carry_read_last", c, &sinks, &["y0", "y1"], data.clone());
    for (s, got) in got.iter().enumerate() {
        let (lv0, lv1) = carried_products_wanted(data.0[s].clone(), data.1[s].clone());
        let h = product(&lv0, &data.0[s]);
        let q = product(&product(&h, &h), &h);
        assert_eq!(got[0], q, "Y0, sample {s}");
        assert_eq!(got[1], lv1, "Y1, sample {s}");
    }
}

#[test]
fn a_held_carry_keeps_its_plane_from_its_initial_value_and_through_that_value_s_plane_and_gives_the_values_of_each_sample(
) {
    // the carries start from a and Q = Z Z with Z = a b; R = LV0 LV0 is made after the loop, then Y1 = LV1
    let c = kinds();
    let (a, b, _) = door_inputs(c);
    let sq = [WIDE, WIDE];
    let z = typed(c, "mm", &[a, b], "");
    let q = typed(c, "mm", &[z, z], "");
    let [first, second] = two_carried_products(c, [a, q]);
    let r = typed(c, "mm", &[first, first], "");
    let sinks = [assign(c, "r", r, &sq), assign(c, "y1", second, &sq)];
    let data = door_data();
    let got = run_door_plan("carry_from_init", c, &sinks, &["r", "y1"], data.clone());
    for (s, got) in got.iter().enumerate() {
        let z = product(&data.0[s], &data.1[s]);
        let (lv0, lv1) = carried_products_wanted(data.0[s].clone(), product(&z, &z));
        assert_eq!(got[0], product(&lv0, &lv0), "R, sample {s}");
        assert_eq!(got[1], lv1, "Y1, sample {s}");
    }
}

#[test]
fn dispatches_of_one_selector_keep_their_planes_apart_and_give_the_values_of_each_sample() {
    // D1 = dispatch(k, A, B) and D2 = dispatch(k, B, A); Z = D1 D1, Y = D2 D2
    let c = kinds();
    let (a, b, key) = door_inputs(c);
    let sq = [WIDE, WIDE];
    let (d1, d2) = (dispatch_of(c, key, [a, b]), dispatch_of(c, key, [b, a]));
    let (z, y) = (typed(c, "mm", &[d1, d1], ""), typed(c, "mm", &[d2, d2], ""));
    let sinks = [assign(c, "z", z, &sq), assign(c, "y", y, &sq)];
    let data = door_data();
    let got = run_door_plan("dispatch_group", c, &sinks, &["z", "y"], data.clone());
    for (s, got) in got.iter().enumerate() {
        let (first, other) = if data.2[s] == 0 {
            (&data.0[s], &data.1[s])
        } else {
            (&data.1[s], &data.0[s])
        };
        assert_eq!(got[0], product(first, first), "Z, sample {s}");
        assert_eq!(got[1], product(other, other), "Y, sample {s}");
    }
}

#[test]
fn a_value_an_arm_reads_keeps_its_plane_until_the_dispatch_and_gives_the_values_of_each_sample() {
    // X = A B (stored), H = X A the first arm, W = B A the second (stored), Y = dispatch(k, H, W)
    let c = kinds();
    let (a, b, key) = door_inputs(c);
    let sq = [WIDE, WIDE];
    let x = typed(c, "mm", &[a, b], "");
    let h = typed(c, "mm", &[x, a], "");
    let w = typed(c, "mm", &[b, a], "");
    let d = dispatch_of(c, key, [h, w]);
    let sinks = [
        assign(c, "x", x, &sq),
        assign(c, "d", d, &sq),
        assign(c, "w", w, &sq),
    ];
    let data = door_data();
    let got = run_door_plan("arm_operand", c, &sinks, &["x", "d", "w"], data.clone());
    for (s, got) in got.iter().enumerate() {
        let (a, b) = (&data.0[s], &data.1[s]);
        let (x, w) = (product(a, b), product(b, a));
        let y = if data.2[s] == 0 {
            product(&x, a)
        } else {
            w.clone()
        };
        assert_eq!(got[0], x, "X, sample {s}");
        assert_eq!(got[1], y, "Y, sample {s}");
        assert_eq!(got[2], w, "W, sample {s}");
    }
}

/// `y = b + (A x) (-1)` over the input plane `A` of `n x n` and the vectors `b` and `x` of `n`: the matrix-vector product read
/// inside an expression the thread keeps as an item.
fn product_in_an_item(n: i64) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let (b, x) = (plane_of(c, "b", 1, &line), plane_of(c, "x", 2, &line));
    let minus = make(c, "Const", "f64", &[], "(('literal', -1.0),)");
    let y = typed(
        c,
        "add",
        &[
            b,
            typed(c, "mul", &[typed(c, "mv", &[a, x], ""), minus], ""),
        ],
        "",
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "b", 1, &line),
        wide(Role::PlaneIn, "x", 2, &line),
        wide(Role::Mutable, "y", 3, &line),
    ];
    fixture(c, vec![assign(c, "y", y, &line)], "Float64", slots)
}

/// `C = A B` over the input planes `A` of `2 x 3` and `B` of `3 x 2`, both past the threshold, stored whole: `C`, of `2 x 2`, is
/// at it, so the thread keeps the product as an item.
fn small_product() -> Fixture {
    let c = kinds();
    let (a, b) = (plane_of(c, "A", 0, &[2, 3]), plane_of(c, "B", 1, &[3, 2]));
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &[2, 3]),
        wide(Role::PlaneIn, "B", 1, &[3, 2]),
        wide(Role::Mutable, "C", 2, &[2, 2]),
    ];
    fixture(
        c,
        vec![assign(c, "C", typed(c, "mm", &[a, b], ""), &[2, 2])],
        "Float64",
        slots,
    )
}

#[test]
fn a_wide_input_an_operator_expression_reads_is_taken_as_the_sample_s_item_and_gives_the_values_of_each_sample(
) {
    // y = b - A x with A of 3 x 3 (past the threshold, a fold the operator spells) in an expression the thread keeps as an item
    let (n, samples) = (3usize, 2);
    let (a, b, x) = (
        small(n * n * samples, 3),
        small(n * samples, 5),
        small(n * samples, 2),
    );
    let planes = [
        ("A", false, a.clone()),
        ("b", false, b.clone()),
        ("x", false, x.clone()),
        ("y", false, vec![0.0; n * samples]),
    ];
    let got = run(
        "item_product",
        &product_in_an_item(n as i64),
        &plane_driver(&planes, samples),
    );
    // Oracle: b - A x per sample, over small integers, so exact in any order
    let mut want = vec![0.0; n * samples];
    for s in 0..samples {
        for r in 0..n {
            let ax: f64 = (0..n)
                .map(|c| component(&a, (r, c, s), n, samples) * x[c * samples + s])
                .sum();
            want[r * samples + s] = b[r * samples + s] - ax;
        }
    }
    let start = (n * n + 2 * n) * samples;
    assert_eq!(got[start..].to_vec(), want);
}

#[test]
fn wide_inputs_a_product_spelled_as_an_operator_reads_are_taken_as_the_sample_s_items_and_give_the_values_of_each_sample(
) {
    let samples = 2;
    let (a, b) = (small(6 * samples, 3), small(6 * samples, 5));
    let planes = [
        ("A", false, a.clone()),
        ("B", false, b.clone()),
        ("C", false, vec![0.0; 4 * samples]),
    ];
    let got = run(
        "operator_product",
        &small_product(),
        &plane_driver(&planes, samples),
    );
    // Oracle: the product per sample over small integers, exact in any order (entry (r, c) of sample s at (r cols + c) samples + s)
    let mut want = vec![0.0; 4 * samples];
    for s in 0..samples {
        for k in 0..4 {
            let (r, c) = (k / 2, k % 2);
            want[k * samples + s] = (0..3)
                .map(|j| a[(r * 3 + j) * samples + s] * b[(j * 2 + c) * samples + s])
                .sum();
        }
    }
    assert_eq!(got[12 * samples..].to_vec(), want);
}

/// `steps="auto"` over the input plane `A` of `n x n` and a mutable `x` of `n`: each step `x = solve(lu(A^T), 1 x)` with the
/// factorisation of the transpose made ahead of the loop, a sample finished once `e > 1/2`, so the host writes it as a sample
/// split whose step makes the factorisation again; with `in_planes`, the transpose is held in `hd2` and the factorisation by its
/// parts in `hd0` and `hd1`, read in place.
fn transposed_solve_stepping(n: i64, in_planes: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let mut transposed = typed(c, "transpose", &[a], "");
    if in_planes {
        transposed = held(c, transposed, "hd2", &sq);
    }
    let mut factor = typed(c, "lu", &[transposed], "");
    if in_planes {
        factor = held_factor(c, factor, &[("hd0", "f64"), ("hd1", "i32")]);
    }
    let value = steps_until_three(c, (n, None), |scaled, _| {
        typed(c, "lu_solve", &[factor, scaled], "")
    });
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ];
    if in_planes {
        slots.extend([
            held_slot("hd0", 5, n * n),
            held_int_slot("hd1", 6, n + 1),
            held_slot("hd2", 7, n * n),
        ]);
    }
    let mut f = fixture(
        c,
        vec![assign(c, "x", value, &line), done],
        "Float64",
        slots,
    );
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}

#[test]
fn a_step_makes_again_the_factorisation_of_a_transpose_from_the_input_and_gives_the_values_of_each_sample(
) {
    // A upper triangular with dyadic entries, so lu(A^T) pivots nowhere and every solve is exact
    let samples = 2;
    let matrices = [[2.0, 1.0, 0.0, 2.0], [4.0, 2.0, 0.0, 1.0]];
    let starts = [[8.0, 4.0], [16.0, 8.0]];
    let a: Vec<f64> = (0..4 * samples)
        .map(|e| matrices[e % samples][e / samples])
        .collect();
    let x0: Vec<f64> = (0..2 * samples)
        .map(|e| starts[e % samples][e / samples])
        .collect();
    let planes = [
        ("A", false, a),
        ("x", false, x0),
        ("e", false, vec![0.0; samples]),
        ("done", false, vec![0.0; samples]),
        ("finished_count", true, vec![0.0; samples]),
    ];
    let got = run(
        "transposed_solve",
        &transposed_solve_stepping(2, false),
        &plane_driver(&planes, samples),
    );
    // Oracle: three solves of A^T y = x by substitution, per sample
    let mut want = vec![0.0; 2 * samples];
    for s in 0..samples {
        let [a00, a01, _, a11] = matrices[s];
        let mut x = starts[s];
        for _ in 0..3 {
            let y0 = x[0] / a00;
            x = [y0, (x[1] - a01 * y0) / a11];
        }
        want[s] = x[0];
        want[samples + s] = x[1];
    }
    assert_eq!(got[4 * samples..6 * samples].to_vec(), want);
}

/// Oracle: three solves of `A^T y = x` by substitution, `A^T` the exact permuted triangle of `factor_matrix`; past the order the
/// thread keeps, the factorisation of the transpose is held and each step reads it in place.
#[test]
fn a_step_reads_the_held_factorisation_of_a_transpose_in_place_and_gives_the_values_of_each_sample()
{
    let (samples, n) = (2, 9usize);
    let mut a = vec![0.0; n * n * samples];
    for s in 0..samples {
        let transposed = factor_matrix(Factor::Lu, n, s);
        for r in 0..n {
            for c in 0..n {
                a[(r * n + c) * samples + s] = transposed[c * n + r];
            }
        }
    }
    let x0: Vec<f64> = (0..n * samples)
        .map(|e| ((e * 3 + 1) % 5) as f64 - 2.0)
        .collect();
    let planes = [
        ("A", false, a),
        ("x", false, x0.clone()),
        ("e", false, vec![0.0; samples]),
        ("done", false, vec![0.0; samples]),
        ("finished_count", true, vec![0.0; samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
        ("hd1", true, vec![0.0; (n + 1) * samples]),
        ("hd2", true, vec![0.0; n * n * samples]),
    ];
    let f = transposed_solve_stepping(n as i64, true);
    let got = run(
        "held_transposed_solve",
        &f,
        &host_driver_with(&planes, &["hd1"], samples, (0, samples)),
    );
    let step = step_text::<Host>(&f);
    assert!(!step.contains("aether::linalg::lu<"), "{step}");
    let mut want = vec![0.0; n * samples];
    for s in 0..samples {
        let mut x: Vec<f64> = (0..n).map(|k| x0[k * samples + s]).collect();
        for _ in 0..3 {
            x = factor_step(Factor::Lu, &factor_matrix(Factor::Lu, n, s), n, &x);
        }
        for k in 0..n {
            want[k * samples + s] = x[k];
        }
    }
    let start = n * n * samples;
    assert_eq!(got[start..start + n * samples].to_vec(), want);
}

/// `steps="auto"`: `x = solve(lu(A A), 1 x)` each step, `A A` held in `hd2` and its factorisation by its parts in `hd0` and
/// `hd1`, made once ahead of the loop.
fn product_solve_stepping(n: i64) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let product = held(c, typed(c, "mm", &[a, a], ""), "hd2", &sq);
    let factor = held_factor(
        c,
        typed(c, "lu", &[product], ""),
        &[("hd0", "f64"), ("hd1", "i32")],
    );
    let value = steps_until_three(c, (n, None), |scaled, _| {
        typed(c, "lu_solve", &[factor, scaled], "")
    });
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        held_slot("hd0", 2, n * n),
        held_int_slot("hd1", 3, n + 1),
        held_slot("hd2", 4, n * n),
    ];
    fixture(c, vec![assign(c, "x", value, &line)], "Float64", slots)
}

#[test]
fn the_step_of_a_solve_of_a_product_made_ahead_of_the_loop_declares_no_factor_of_arrays_and_reads_its_held_slices(
) {
    for n in [16, 32] {
        let f = product_solve_stepping(n);
        for (writer, step) in [
            ("host", step_text::<Host>(&f)),
            ("device", step_text::<Device>(&f)),
        ] {
            assert!(
                !step.contains(&format!("aether::linalg::Lu<Real, {n}> ")),
                "{writer} {n}\n{step}"
            );
            assert!(
                !step.contains("aether::linalg::lu<"),
                "{writer} {n}\n{step}"
            );
            assert!(
                step.contains(&format!("aether::linalg::Lu<Real, {n}, ")),
                "{writer} {n}\n{step}"
            );
            for plane in ["lut_hd0.data()", "lut_hd1.data()"] {
                assert!(step.contains(plane), "{writer} {n}: {plane}\n{step}");
            }
        }
    }
}

/// `X = S` after 3 trips of `S = S r + r` from `S = A`, with `S` an `n x n` carry held in `hd0` and `hd1` and `r` the scalar
/// plane `r`: the next value is elementwise over the held carry and a value computed from it.
fn held_affine_steps(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'r'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
    let r = shaped(c, "Leaf", "f64", &[], &[], fields);
    let init = held(c, square(c, "A", 0, n), "hd0", &sq);
    let value = one_carry_loop(
        c,
        (0, 3, "S", &sq),
        init,
        |s| {
            let next = typed(c, "add", &[typed(c, "mul", &[s, r], ""), r], "");
            held(c, next, "hd1", &sq)
        },
        |_| None,
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        slot(Role::PlaneIn, "r", Dtype::F64, 1),
        wide(Role::Mutable, "X", 2, &sq),
        held_slot("hd0", 3, n * n),
        held_slot("hd1", 4, n * n),
    ];
    fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots)
}

#[test]
fn a_held_carry_stepped_by_an_elementwise_value_over_itself_gives_the_values_of_each_sample() {
    let (n, samples) = (WIDE as usize, 2);
    let size = n * n * samples;
    let (a, r) = (small(size, 3), vec![2.0, -1.0]);
    let planes = [
        ("A", false, a.clone()),
        ("r", false, r.clone()),
        ("X", false, vec![0.0; size]),
        ("hd0", true, vec![0.0; size]),
        ("hd1", true, vec![0.0; size]),
    ];
    let got = run(
        "held_affine",
        &held_affine_steps(WIDE),
        &plane_driver(&planes, samples),
    );
    // Oracle: three steps of S r + r per entry, over small integers, exact
    let want: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(e, &v)| (0..3).fold(v, |x, _| x * r[e % samples] + r[e % samples]))
        .collect();
    assert_eq!(got[size + samples..2 * size + samples].to_vec(), want);
}

/// `x` after 3 trips of a loop carrying `S` from the input plane `A` of `n x n` unchanged and `x` from the plane `x0`: with
/// `by_sum`, `x = x + sum(S)` over a scalar `x`, else `x = S x` over a vector of `n`.
fn unchanged_input_slot(n: i64, by_sum: bool) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let line: Vec<i64> = if by_sum { vec![] } else { vec![n] };
    let a = square(c, "A", 0, n);
    let x0 = plane_of(c, "x0", 1, &line);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let s = shaped(
        c,
        "LoopCarry",
        "f64",
        &sq,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'S'))",
    );
    let x = shaped(
        c,
        "LoopCarry",
        "f64",
        &line,
        &[],
        "(('depth', 0), ('slot', 1), ('name', 'x'))",
    );
    let next_x = if by_sum {
        typed(c, "add", &[x, typed(c, "sum", &[s], "")], "")
    } else {
        typed(c, "mv", &[s, x], "")
    };
    let (inits, nexts) = ([a, x0], [s, next_x]);
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [s, x].as_ptr(),
            2,
            inits.as_ptr(),
            nexts.as_ptr(),
            0,
            3,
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
    let value = shaped(c, "LoopValue", "f64", &line, &[lp], "(('literal', 1),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "x0", 1, &line),
        wide(Role::Mutable, "X", 2, &line),
    ];
    let (sinks, planes) = door_plan(c, &[assign(c, "X", value, &line)], &host_stage());
    assert!(planes.is_empty(), "{planes:?}");
    fixture(c, sinks, "Float64", slots)
}

#[test]
fn a_loop_slot_that_passes_a_wide_input_on_unchanged_is_read_where_it_lies_and_gives_the_values_of_each_sample(
) {
    let (n, samples) = (WIDE as usize, 2);
    for by_sum in [false, true] {
        let len = if by_sum { 1 } else { n };
        let (a, x0) = (small(n * n * samples, 3), small(len * samples, 5));
        let planes = [
            ("A", false, a.clone()),
            ("x0", false, x0.clone()),
            ("X", false, vec![0.0; len * samples]),
        ];
        // the slot is the input's proxy: no item of the matrix is made anywhere
        for text in written(&unchanged_input_slot(WIDE, by_sum)) {
            assert!(!text.contains("aether::Item<Real, 33, 33>"), "{text}");
        }
        let got = run(
            &format!("unchanged_slot_{by_sum}"),
            &unchanged_input_slot(WIDE, by_sum),
            &plane_driver(&planes, samples),
        );
        // Oracle: three trips per sample over small integers, exact in any order
        let mut want = vec![0.0; len * samples];
        for s in 0..samples {
            let entry = |r: usize, c: usize| component(&a, (r, c, s), n, samples);
            let mut x: Vec<f64> = (0..len).map(|r| x0[r * samples + s]).collect();
            for _ in 0..3 {
                x = if by_sum {
                    vec![x[0] + (0..n * n).map(|k| entry(k / n, k % n)).sum::<f64>()]
                } else {
                    (0..n)
                        .map(|r| (0..n).map(|c| entry(r, c) * x[c]).sum())
                        .collect()
                };
            }
            for (r, v) in x.into_iter().enumerate() {
                want[r * samples + s] = v;
            }
        }
        let start = (n * n + len) * samples;
        assert_eq!(got[start..].to_vec(), want, "by sum {by_sum}");
    }
}

/// `M = select(J > 0, J, 0.5 J)` and `s = sum(select(J > 0, 1, 0))` over the `rows x columns` input plane `J`, the flags of
/// the dtype `flags` (`f64` or `i32`): the comparison has two readers, a select stored whole and a select a fold reads. With
/// `held_mask` the comparison is held in `hd1`, with `held_flags` the flags in `hd2`, as the held plan holds a value past the
/// thread's limit.
fn masked(rows: i64, columns: i64, flags: &str, (held_mask, held_flags): (bool, bool)) -> Fixture {
    let (c, shape) = (kinds(), [rows, columns]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'J'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let j = shaped(c, "Leaf", "f64", &shape, &[], fields);
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let mut positive = typed(c, "gt", &[j, zero], "");
    let resident = |value: u32, dtype: &str, name: &str| {
        let fields = format!("(('kind', 'resident'), ('literal', '{name}'))");
        shaped(
            c,
            "Op",
            dtype,
            &shape,
            &[value, held_plane(c, name)],
            &fields,
        )
    };
    if held_mask {
        positive = resident(positive, "bool", "hd1");
    }
    let scaled = typed(c, "mul", &[half, j], "");
    let kept = shaped(c, "Select", "f64", &shape, &[positive, j, scaled], "()");
    let spread = |value: &str| {
        let scalar = make(c, "Const", flags, &[], &format!("(('literal', {value}),)"));
        let literal = format!("(('kind', 'splat'), ('literal', ({rows}, {columns})))");
        shaped(c, "Op", flags, &shape, &[scalar], &literal)
    };
    let (one, none) = if flags == "f64" {
        ("1.0", "0.0")
    } else {
        ("1", "0")
    };
    let mut counted = shaped(
        c,
        "Select",
        flags,
        &shape,
        &[positive, spread(one), spread(none)],
        "()",
    );
    if held_flags {
        counted = resident(counted, flags, "hd2");
    }
    let mut total = typed(c, "sum", &[counted], "");
    if flags != "f64" {
        total = typed(c, "cast", &[total], "'f64'");
    }
    let mut slots = vec![
        wide(Role::PlaneIn, "J", 0, &shape),
        wide(Role::Mutable, "M", 1, &shape),
        slot(Role::Mutable, "s", Dtype::F64, 2),
    ];
    if held_mask {
        slots.push(held_slot_of(
            Dtype::Bool,
            "hd1",
            slots.len() as i64,
            rows * columns,
        ));
    }
    if held_flags {
        let dtype = if flags == "f64" {
            Dtype::F64
        } else {
            Dtype::integer("int32")
        };
        slots.push(held_slot_of(
            dtype,
            "hd2",
            slots.len() as i64,
            rows * columns,
        ));
    }
    let sinks = vec![
        assign(c, "M", kept, &shape),
        make(c, "Assign", "f64", &[total], "(('name', 's'),)"),
    ];
    fixture(c, sinks, "Float64", slots)
}

/// Oracle: the select of small integers and their halves, and the count of the positive entries, computed here entry by
/// entry; every value is exact. Each case is run by both writers over two samples.
#[test]
fn a_comparison_read_by_an_element_loop_and_a_fold_gives_the_values_of_each_sample() {
    let cases = [
        (5, 5, "f64", false),
        (6, 4, "f64", false),
        (5, 5, "i32", false),
        (10, 8, "f64", true),
        (10, 8, "i32", true),
    ];
    for (rows, columns, flags, held_flags) in cases {
        let (n, samples) = (rows * columns, 2);
        let j: Vec<f64> = (0..n * samples)
            .map(|k| ((k * 5 + 3) % 9) as f64 - 4.0)
            .collect();
        let mut planes = vec![
            ("J", false, j.clone()),
            ("M", false, vec![0.0; n * samples]),
            ("s", true, vec![0.0; samples]),
        ];
        if held_flags {
            planes.push(("hd2", true, vec![0.0; n * samples]));
        }
        let want_m: Vec<f64> = j
            .iter()
            .map(|&x| if x > 0.0 { x } else { 0.5 * x })
            .collect();
        // entry `k` of sample `s` is at `k * samples + s`
        let want_s: Vec<f64> = (0..samples)
            .map(|s| (0..n).filter(|&k| j[k * samples + s] > 0.0).count() as f64)
            .collect();
        let f = masked(rows as i64, columns as i64, flags, (false, held_flags));
        let ints: &[&str] = if flags == "i32" { &["hd2"] } else { &[] };
        let test = format!("masked_{rows}_{columns}_{flags}");
        for (writer, got) in both_writers_over(&test, &f, &planes, (ints, &["s"]))
            .iter()
            .enumerate()
        {
            let label = format!("{rows} x {columns} {flags} held {held_flags} writer {writer}");
            assert_eq!(
                got[n * samples..2 * n * samples].to_vec(),
                want_m,
                "{label}"
            );
            assert_eq!(
                got[2 * n * samples..2 * n * samples + samples].to_vec(),
                want_s,
                "{label}"
            );
        }
    }
}

/// `M = where(J > 0, J, 0.5 J)` over the `rows x columns` input plane `J`, as the front end lowers it: the comparison is the
/// matrix of entries `J[r, c] > 0`, each a scalar comparison of a component, with the one reader.
fn where_by_components(rows: i64, columns: i64) -> Fixture {
    let (c, shape) = (kinds(), [rows, columns]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'J'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let j = shaped(c, "Leaf", "f64", &shape, &[], fields);
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let entries: Vec<u32> = (0..rows * columns)
        .map(|k| {
            let at = format!(
                "(('kind', 'component'), ('literal', ({}, {})))",
                k / columns,
                k % columns
            );
            let entry = shaped(c, "Op", "f64", &[], &[j], &at);
            typed(c, "gt", &[entry, zero], "")
        })
        .collect();
    let positive = typed(c, "vec", &entries, &format!("({rows}, {columns})"));
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let halved = typed(c, "mul", &[half, j], "");
    let value = shaped(c, "Select", "f64", &shape, &[positive, j, halved], "()");
    // the plan the door makes holds the matrix of comparisons past the thread's limit, and nothing else
    let (sinks, planes) = door_plan(c, &[assign(c, "M", value, &shape)], &host_stage());
    let mut slots = vec![
        wide(Role::PlaneIn, "J", 0, &shape),
        wide(Role::Mutable, "M", 1, &shape),
    ];
    for (name, size) in &planes {
        slots.push(held_slot_of(
            Dtype::Bool,
            name,
            slots.len() as i64,
            *size as i64,
        ));
    }
    fixture(c, sinks, "Float64", slots)
}

/// Oracle: the select of small integers and their halves, computed here entry by entry, is exact.
#[test]
fn a_select_over_a_matrix_of_comparisons_gives_the_values_of_each_sample() {
    for (rows, columns) in [(5, 5), (6, 4), (10, 8)] {
        let (n, samples) = (rows * columns, 2);
        let j: Vec<f64> = (0..n * samples)
            .map(|k| ((k * 5 + 3) % 9) as f64 - 4.0)
            .collect();
        let planes = [
            ("J", false, j.clone()),
            ("M", false, vec![0.0; n * samples]),
        ];
        let want: Vec<f64> = j
            .iter()
            .map(|&x| if x > 0.0 { x } else { 0.5 * x })
            .collect();
        let f = where_by_components(rows as i64, columns as i64);
        let held = f.unit.walk.as_ref().is_some_and(|w| w.slots.len() > 2);
        let mut planes = planes.to_vec();
        if held {
            planes.push(("hd0", true, vec![0.0; n * samples]));
        }
        for (writer, got) in both_writers(&format!("where_{rows}_{columns}"), &f, &planes)
            .iter()
            .enumerate()
        {
            let label = format!("{rows} x {columns} writer {writer}");
            assert_eq!(got[n * samples..2 * n * samples].to_vec(), want, "{label}");
        }
    }
}

/// The trips of a fused body: the word of fused steps (a lookup of the unit at `wire`), none when it is negative.
fn fused_trips(c: RxCtxPtr, wire: i64) -> u32 {
    let table = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', 'fused_steps'), ('quantity', None), ('wire_index', {wire}), ('sorted', False))");
    let word = shaped(c, "Leaf", "i32", &[], &[], &table);
    let none = make(c, "Const", "i32", &[], "(('literal', 0),)");
    let at = make(
        c,
        "At",
        "i32",
        &[word, none],
        "(('kind', 'at'), ('literal', None), ('edge', 'clamp'))",
    );
    let below = typed(c, "lt", &[at, none], "");
    shaped(c, "Select", "i32", &[], &[below, none, at], "()")
}

/// `steps="auto"` over `x, _ = lstsq(J, r)`: the input `J` (`rows x cols`), the input `r` of `rows` and a mutable `x` of `cols`;
/// the fused body runs three trips of `x = lstsq(J, r)` (with `varies`, `lstsq((t + 1) J, r)` at the trip `t`), the single
/// step once (with `varies`, `lstsq(J, r)` at `t = 0`). With `feedback`, each trip is `x = 0.5 lstsq(M, M (1 x))` over the
/// mutable `x` itself, as a step that reads what it wrote, with `M` the trip's matrix (`J`, or `(t + 1) J` with `varies`). No sample finishes before its trips are done.
fn lstsq_stepping(rows: i64, cols: i64, form: (bool, bool)) -> Fixture {
    lstsq_unit(rows, cols, form, false)
}

/// The fed-back, varying unit as a user writes it: `jt = (t + 1) J` with `t` a mutable scalar, `x = 0.5 lstsq(jt, r + jt x)`,
/// the step reading `x` and `t` themselves (a mutable plane and a mutable scalar read by a product over a held matrix).
fn lstsq_as_written(rows: i64, cols: i64) -> Fixture {
    lstsq_unit(rows, cols, (true, true), true)
}

/// `lstsq_stepping` and `lstsq_as_written`: with `written`, each trip and the single step solve for `r + M x` (the single
/// step over `M = (t + 1) J` of the mutable scalar `t`, read raw) and the unit has the mutable `t` after the lookups.
fn lstsq_unit(rows: i64, cols: i64, (varies, feedback): (bool, bool), written: bool) -> Fixture {
    let (c, line) = (kinds(), [cols]);
    let read = |name: &str, index: i64, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (j, r) = (read("J", 0, &[rows, cols]), read("r", 1, &[rows]));
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let fields = "(('kind', 'vocab_read'), ('role', 'uniform'), ('name', 'steps'), ('quantity', None), ('wire_index', 3), ('sorted', False))";
    let mut steps = shaped(c, "Leaf", "i32", &[], &[], fields);
    if feedback {
        steps = fused_trips(c, 6);
    }
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let value = steps_until_three(c, (cols, Some(steps)), |scaled, t| {
        let matrix = if varies {
            typed(c, "mul", &[j, typed(c, "add", &[t, one], "")], "")
        } else {
            j
        };
        if feedback {
            let product = typed(c, "mv", &[matrix, scaled], "");
            let rhs = if written {
                typed(c, "add", &[r, product], "")
            } else {
                product
            };
            let solved = typed(c, "lstsq", &[matrix, rhs], "");
            typed(c, "mul", &[half, solved], "")
        } else {
            typed(c, "lstsq", &[matrix, r], "")
        }
    });
    let single = if feedback {
        let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
        let x = shaped(c, "Leaf", "f64", &line, &[], fields);
        if written {
            let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 't'), ('quantity', None), ('wire_index', 7), ('sorted', False))";
            let t = shaped(c, "Leaf", "f64", &[], &[], fields);
            let m = typed(c, "mul", &[j, typed(c, "add", &[t, one], "")], "");
            let rhs = typed(c, "add", &[r, typed(c, "mv", &[m, x], "")], "");
            typed(c, "mul", &[half, typed(c, "lstsq", &[m, rhs], "")], "")
        } else {
            let rhs = typed(c, "mv", &[j, typed(c, "mul", &[one, x], "")], "");
            typed(c, "mul", &[half, typed(c, "lstsq", &[j, rhs], "")], "")
        }
    } else {
        typed(c, "lstsq", &[j, r], "")
    };
    // a sample finishes when its first unknown passes a bound no value reaches
    let bound = make(c, "Const", "f64", &[], "(('literal', 1e30),)");
    let finish = |value: u32| {
        let first = make(
            c,
            "Op",
            "f64",
            &[value],
            "(('kind', 'component'), ('literal', 0))",
        );
        let past = make(
            c,
            "Op",
            "bool",
            &[first, bound],
            "(('kind', 'gt'), ('literal', None))",
        );
        make(c, "Finish", "bool", &[past], "(('name', 'done'),)")
    };
    let mut slots = vec![
        wide(Role::PlaneIn, "J", 0, &[rows, cols]),
        wide(Role::PlaneIn, "r", 1, &[rows]),
        wide(Role::Mutable, "x", 2, &line),
        slot(Role::Uniform, "steps", Dtype::integer("i32"), 3),
        slot(Role::Terminated, "done", Dtype::Bool, 4),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 5),
        slot(Role::Lookup, "fused_steps", Dtype::integer("int32"), 6),
    ];
    if written {
        slots.push(slot(Role::Mutable, "t", Dtype::F64, 7));
    }
    // the held plan of the door over the kernel's sinks and the single step's together, as the front end asks for it
    let kernel = vec![assign(c, "x", value, &line), finish(value)];
    let step = vec![assign(c, "x", single, &line), finish(single)];
    let (made, planes) = door_plan(
        c,
        &[kernel.as_slice(), step.as_slice()].concat(),
        &host_stage(),
    );
    let (kernel, step) = made.split_at(kernel.len());
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, kernel.to_vec(), "Float64", slots);
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f.unit.build.linalg_max_dim = Some(32);
    // the fold threshold the front end states, for the form it sends
    if feedback {
        f.unit.build.form.rolled_fold_min = 16;
    }
    f.unit.one_step = Some(aether_contract::types::OneStep {
        sinks: step.to_vec(),
        walk: f.unit.walk.clone(),
    });
    f
}

/// The driver of the unit of `lstsq_stepping` over two samples: the planes `j`, `r` and `x` (component-major), the trips `steps`
/// the fused body may run, and the fused-steps word, which is 1 for the single step; `x` is printed. The device kernel is called
/// once per sample.
fn lstsq_driver(
    device: bool,
    planes: &[(&str, &[f64])],
    held: &[(String, usize)],
    (steps, word): (i32, i32),
    time: bool,
) -> String {
    let mut text = String::from("\nint main() {\n");
    for (name, values) in planes {
        let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
        text += &format!("    static double {name}[{}] = {{{}}};\n    eagle::plugin::GRefMirror h{name}{{}};\n    h{name}.data_ = {name};\n    h{name}.samples_ = 2;\n    h{name}.compStride_ = 2;\n    h{name}.deviceType_ = 1;\n", values.len(), entries.join(", "));
    }
    let scalar = |name: &str, ctype: &str, init: &str| {
        format!("    static {ctype} {name}[2] = {{{init}}};\n    eagle::plugin::ScalarHandle h{name}{{}};\n    h{name}.data = {name};\n    h{name}.samples = 2;\n    h{name}.deviceType = 1;\n")
    };
    text += &format!("    std::int32_t steps = {steps};\n");
    for (name, size) in held {
        text += &format!("    static double {name}[{}] = {{}};\n    eagle::plugin::ScalarHandle h{name}{{}};\n    h{name}.data = {name};\n    h{name}.samples = {};\n    h{name}.deviceType = 1;\n", 2 * size, 2 * size);
    }
    let handles: String = held.iter().map(|(name, _)| format!(", h{name}")).collect();
    let addresses: String = held.iter().map(|(name, _)| format!(", &h{name}")).collect();
    text += &scalar("done", "bool", "false, false");
    text += &scalar("finished", "std::uint64_t", "0, 0");
    text += &scalar("fused", "std::int32_t", &format!("{word}, {word}"));
    if time {
        text += &scalar("t", "double", "0.0, 0.0");
    }
    let (time_handle, time_address) = if time { (", ht", ", &ht") } else { ("", "") };
    if device {
        text += &format!("    for (unsigned s = 0; s < 2; ++s) {{\n        blockIdx.x = s; blockDim.x = 1; threadIdx.x = 0;\n        k_device(hJ, hr, hx, steps, hdone, hfinished, hfused{time_handle}{handles}, 0, 2, 2);\n    }}\n");
    } else {
        text += &format!("    std::int32_t n = 2;\n    void* params[{}] = {{&hJ, &hr, &hx, &steps, &hdone, &hfinished, &hfused{time_address}{addresses}, &n}};\n    k_host(params, 0, 2, 2);\n", 8 + held.len() + usize::from(time));
    }
    let size = planes[2].1.len();
    text + &format!("    for (int k = 0; k < {size}; ++k) std::printf(\"%.17g\\n\", x[k]);\n    return 0;\n}}\n")
}

/// Oracle: `J` is the identity over `rows - cols` zero rows in each sample, so the least-squares solution is the first `cols`
/// entries of `r` (a multiple of 3, so that every division below is exact): the single step gives them, the fused body gives them
/// too, or a third of them when the matrix is `(t + 1) J` at its last trip `t = 2`.
#[test]
fn a_least_squares_solve_in_a_stepping_kernel_gives_the_values_of_each_sample_on_both_paths() {
    for (rows, cols) in [(3, 2), (6, 4), (8, 4), (10, 8)] {
        let (m, n) = (rows as usize, cols as usize);
        let j: Vec<f64> = (0..m * n * 2)
            .map(|k| if (k / 2) / n == (k / 2) % n { 1.0 } else { 0.0 })
            .collect();
        let r: Vec<f64> = (0..m * 2)
            .map(|k| 3.0 * ((k * 7 + 1) % 5) as f64 - 6.0)
            .collect();
        // the unknowns the fed-back form starts from
        let x0: Vec<f64> = (0..n * 2).map(|k| 8.0 * (1 + k % 3) as f64).collect();
        for (varies, feedback) in [(false, false), (true, false), (false, true), (true, true)] {
            // the fed-back form runs as many trips as the word says
            for (word, trips) in [(1, 3), (if feedback { 3 } else { 0 }, 3)] {
                let single = word == 1;
                let want: Vec<f64> = (0..n * 2)
                    .map(|k| match (feedback, varies, single) {
                        (true, _, true) => x0[k] / 2.0,
                        (true, _, false) => x0[k] / 8.0,
                        (false, true, false) => r[k] / 3.0,
                        _ => r[k],
                    })
                    .collect();
                let f = lstsq_stepping(rows, cols, (varies, feedback));
                let held: Vec<(String, usize)> = f
                    .unit
                    .walk
                    .iter()
                    .flat_map(|walk| &walk.slots)
                    .filter(|slot| slot.name.starts_with("hd"))
                    .map(|slot| (slot.name.clone(), slot.shape[0] as usize))
                    .collect();
                let start = if feedback {
                    x0.clone()
                } else {
                    vec![0.0; n * 2]
                };
                let planes: [(&str, &[f64]); 3] = [("J", &j), ("r", &r), ("x", &start)];
                let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
                    .unwrap_or_else(|why| panic!("host: {}", why.reason));
                let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
                    .unwrap_or_else(|why| panic!("device: {}", why.reason));
                let label =
                    format!("{rows} x {cols} varies {varies} feedback {feedback} single {single}");
                let got = build_and_run(
                    "lstsq_stepping",
                    &host.text,
                    &lstsq_driver(false, &planes, &held, (trips, word), false),
                    &[],
                );
                assert_eq!(got, want, "host {label}");
                let text = on_the_host(&device.text);
                let got = build_and_run(
                    "lstsq_stepping_device",
                    &text,
                    &lstsq_driver(true, &planes, &held, (trips, word), false),
                    &[],
                );
                assert_eq!(got, want, "device {label}");
            }
        }
    }
}

/// Oracle: `J` is the identity over zero rows, so the solve of `(t + 1) J` against `r + (t + 1) J x` is `x + r / (t + 1)` in
/// its first `cols` entries and each trip keeps half of it: `x <- (x + r / (t + 1)) / 2` at the trips `t = 0, 1, 2`, and the
/// single step is the first of them. Two samples, three trips, the bound `1e-12` of a value of the size of `r`.
#[test]
fn a_least_squares_solve_over_a_varying_matrix_of_a_state_gives_the_values_of_each_sample_on_both_paths(
) {
    let (rows, cols) = (10, 8);
    let (m, n) = (rows as usize, cols as usize);
    let j: Vec<f64> = (0..m * n * 2)
        .map(|k| if (k / 2) / n == (k / 2) % n { 1.0 } else { 0.0 })
        .collect();
    let r: Vec<f64> = (0..m * 2)
        .map(|k| 3.0 * ((k * 7 + 1) % 5) as f64 - 6.0)
        .collect();
    let x0: Vec<f64> = (0..n * 2).map(|k| 8.0 * (1 + k % 3) as f64).collect();
    for (word, trips) in [(1, 3), (3, 3)] {
        let want: Vec<f64> = (0..n * 2)
            .map(|k| {
                (0..if word == 1 { 1 } else { trips })
                    .fold(x0[k], |x, t| 0.5 * (x + r[k] / f64::from(t + 1)))
            })
            .collect();
        let f = lstsq_as_written(rows, cols);
        let held: Vec<(String, usize)> = f
            .unit
            .walk
            .iter()
            .flat_map(|walk| &walk.slots)
            .filter(|slot| slot.name.starts_with("hd"))
            .map(|slot| (slot.name.clone(), slot.shape[0] as usize))
            .collect();
        let planes: [(&str, &[f64]); 3] = [("J", &j), ("r", &r), ("x", &x0)];
        let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("host: {}", why.reason));
        let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("device: {}", why.reason));
        let close = |got: &[f64], side: &str| {
            assert_eq!(got.len(), want.len(), "{side} word {word}");
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-12 * (1.0 + w.abs()),
                    "{side} word {word}: {g} against {w}"
                );
            }
        };
        let got = build_and_run(
            "lstsq_as_written",
            &host.text,
            &lstsq_driver(false, &planes, &held, (trips, word), true),
            &[],
        );
        close(&got, "host");
        let text = on_the_host(&device.text);
        let got = build_and_run(
            "lstsq_as_written_device",
            &text,
            &lstsq_driver(true, &planes, &held, (trips, word), true),
            &[],
        );
        close(&got, "device");
    }
}

/// The team stage of `qr_gram_solve(qr(J), J^T r)` over the 3 x 2 state `J` of the role `role` and the input `r` of 3: the stage
/// copies `J` into the scratch plane `tm0_a` by element and its gram right side `J^T r` into `tm0_b`.
fn qr_gram_stage_of(role: &str) -> Fixture {
    let c = kinds();
    let kind = if role == "mutable" {
        "prior_read"
    } else {
        "vocab_read"
    };
    let fields = format!("(('kind', '{kind}'), ('role', '{role}'), ('name', 'J'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
    let j = shaped(c, "Leaf", "f64", &[3, 2], &[], &fields);
    let r = plane_of(c, "r", 1, &[3]);
    let gram = typed(c, "mv", &[typed(c, "transpose", &[j], ""), r], "");
    let store = |name: &str, value: u32| {
        let index = make(c, "SampleIndex", "i64", &[], "()");
        make(
            c,
            "TeamStore",
            "f64",
            &[value, index],
            &format!("(('name', '{name}'),)"),
        )
    };
    let slots = vec![
        wide(
            if role == "mutable" {
                Role::Mutable
            } else {
                Role::PlaneIn
            },
            "J",
            0,
            &[3, 2],
        ),
        wide(Role::PlaneIn, "r", 1, &[3]),
        wide(Role::PlaneOut, "tm0_a", 2, &[6]),
        wide(Role::PlaneOut, "tm0_b", 3, &[2]),
    ];
    fixture(
        c,
        vec![store("tm0_a", j), store("tm0_b", gram)],
        "Float64",
        slots,
    )
}

/// The units that hold values, each named.
fn held_fixtures() -> Vec<(String, Fixture)> {
    let units = [
        ("products", held_products(WIDE, false, "hd1")),
        ("elementwise products", held_products(WIDE, true, "hd1")),
        ("transposed in place", transposed_in_place(WIDE)),
        ("table multiple", with_table(WIDE, true)),
        ("carried", carried(WIDE, "hd1")),
        ("stepping", stepping(WIDE, true)),
        ("parts", placed_product_of_parts(64)),
        ("doubled by element", doubled_by_element(64)),
        ("select of a mutable", held_select_of_a_mutable(64)),
        ("carried sum", carried_sum(WIDE)),
        ("splat", held_splat(64)),
        ("outer", held_outer(8)),
        ("in an arm", held_in_an_arm(WIDE)),
        ("spread", spread(WIDE)),
        ("dispatch", held_dispatch(WIDE, OtherArm::Plane)),
        ("computed spread", computed_spread(WIDE)),
        ("nested early exit", nested_early_exit(WIDE, true)),
        ("scaled square stepping", scaled_square_stepping(WIDE, true)),
        ("affine steps", held_affine_steps(WIDE)),
        ("masked", masked(10, 8, "f64", (true, true))),
        ("masked integers", masked(10, 8, "i32", (true, true))),
        (
            "least squares in a step 10 x 8",
            lstsq_stepping(10, 8, (true, false)),
        ),
        (
            "least squares in a step 10 x 8 varying fed back",
            lstsq_stepping(10, 8, (true, true)),
        ),
        (
            "least squares in a step 10 x 8 varying fed back as written",
            lstsq_as_written(10, 8),
        ),
        ("where 10 x 8", where_by_components(10, 8)),
    ];
    units
        .into_iter()
        .map(|(name, f)| (name.to_string(), f))
        .collect()
}

/// The device texts of the units that hold values, each named.
fn held_device_texts() -> Vec<(String, String)> {
    held_fixtures()
        .into_iter()
        .map(|(name, f)| {
            let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
                .unwrap_or_else(|why| panic!("{name}: {}", why.reason))
                .text;
            (name, text)
        })
        .collect()
}

#[test]
fn the_device_text_reads_and_writes_each_held_value_element_major_through_its_plane_s_own_view() {
    for (name, text) in held_device_texts() {
        let sliced: Vec<&str> = lines_with(&text, "itemAt<")
            .into_iter()
            .filter(|l| l.contains("lut_hd"))
            .collect();
        assert_eq!(sliced, Vec::<&str>::new(), "{name}\n{text}");
        // a held value's element is the plane's view at the element and the sample, never its slice's flat data
        let by_slice: Vec<&str> = text
            .lines()
            .filter(|l| {
                l.contains("hawk_hd")
                    && (l.contains(".data()[") || l.contains(".at(") || l.contains(".get()"))
            })
            .collect();
        assert_eq!(by_slice, Vec::<&str>::new(), "{name}\n{text}");
        // the element index of a held plane is the flat one: no division picks a row out of it
        let divided: Vec<&str> = text
            .lines()
            .filter(|l| {
                l.split("lut_hd").skip(1).any(|at| {
                    at.split(')')
                        .next()
                        .is_some_and(|index| index.contains('/'))
                })
            })
            .collect();
        assert_eq!(divided, Vec::<&str>::new(), "{name}\n{text}");
        // the proxy of each held value is taken from its view, a named local declared on the line before it
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        for (k, line) in lines.iter().enumerate() {
            if let Some(view) = line
                .strip_prefix("auto ")
                .and_then(|l| l.split(" = ").nth(1))
            {
                if let Some(view) = view.strip_suffix("_v[i];") {
                    let declared = format!("auto {view}_v = aether::View<");
                    assert!(
                        k > 0 && lines[k - 1].starts_with(&declared),
                        "{name}\n{text}"
                    );
                }
            }
        }
        assert!(text.contains("_v[i];"), "{name}\n{text}");
        assert!(
            text.contains(".extent(1))), lut_hd"),
            "the pitch is the plane's own slice count: {name}\n{text}"
        );
    }
}

/// `X = A B` and then `Y = C D`: the 5 x 5 and the 33 x 33 product held in turn in the one plane `hd0`, the first stored
/// before the second is made.
fn shared_plane() -> Fixture {
    let (c, small_sq, sq) = (kinds(), [5, 5], [WIDE, WIDE]);
    let (a, b) = (square(c, "A", 0, 5), square(c, "B", 1, 5));
    let (m, d) = (square(c, "C", 2, WIDE), square(c, "D", 3, WIDE));
    let first = held(c, typed(c, "mm", &[a, b], ""), "hd0", &small_sq);
    let second = held(c, typed(c, "mm", &[m, d], ""), "hd0", &sq);
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &small_sq),
        wide(Role::PlaneIn, "B", 1, &small_sq),
        wide(Role::PlaneIn, "C", 2, &sq),
        wide(Role::PlaneIn, "D", 3, &sq),
        wide(Role::Mutable, "X", 4, &small_sq),
        wide(Role::Mutable, "Y", 5, &sq),
        held_slot("hd0", 6, WIDE * WIDE),
    ];
    let sinks = vec![
        assign(c, "X", first, &small_sq),
        assign(c, "Y", second, &sq),
    ];
    fixture(c, sinks, "Float64", slots)
}

/// A device text as this machine builds it: `DEVICE_ON_THE_HOST` in front, the device's own attribute dropped (the host's word
/// that the host's library headers test for), and each read of a lane register (the lane id and the lanes below it, which the
/// persistent entry takes with inline assembly) a plain assignment of the first lane's value to the same variable, so that
/// every other statement of the entry is still type-checked and the entry builds and runs as one warp of one lane.
fn on_the_host(text: &str) -> String {
    let stand_in = |line: &str| -> String {
        let trimmed = line.trim_start();
        if !(trimmed.starts_with("asm volatile(") || trimmed.starts_with("asm(")) {
            return line.to_string();
        }
        let indent = &line[..line.len() - trimmed.len()];
        match trimmed
            .split("\"=r\"(")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
        {
            Some(variable) => format!("{indent}{variable} = 0u;"),
            None => format!("{indent}(void)0;"),
        }
    };
    let lines: Vec<String> = text
        .replace("__noinline__ ", "")
        .lines()
        .map(stand_in)
        .collect();
    format!("{DEVICE_ON_THE_HOST}{}\n", lines.join("\n"))
}

/// What a device text needs to be built for this machine: the device's qualifiers spelled as nothing and the launch's
/// coordinates as variables the driver sets before each sample's call.
const DEVICE_ON_THE_HOST: &str = "#define __device__\n#define __global__\n#define __forceinline__ inline\nstruct HawkDim { unsigned x; };\nstatic HawkDim blockIdx, blockDim, threadIdx;\ntemplate <class T, class U> T atomicAdd(T* p, U v) { T o = *p; *p += v; return o; }\ntemplate <class T, class U> T atomicMax(T* p, U v) { T o = *p; if (v > o) *p = v; return o; }\ntemplate <class T, class U> T atomicMin(T* p, U v) { T o = *p; if (v < o) *p = v; return o; }\ninline unsigned __activemask() { return 1u; }\ntemplate <class T> T max(T a, T b) { return a < b ? b : a; }\ninline int __ffs(unsigned v) { return __builtin_ffs(static_cast<int>(v)); }\ninline int __popc(unsigned v) { return __builtin_popcount(v); }\ninline unsigned __ballot_sync(unsigned, int p) { return p ? 1u : 0u; }\ninline bool __any_sync(unsigned, int p) { return p != 0; }\ntemplate <class T> T __shfl_sync(unsigned, T v, int, int = 32) { return v; }\ntemplate <class T> T __shfl_xor_sync(unsigned, T v, int, int = 32) { return v; }\n";

/// The driver of the device kernel `k_device` over the samples `base .. base + count` of `samples`: each plane of `planes`
/// (slot order) holds the entries given, element-major (entry `k` of the sample `s` at `k * samples + s`), a lookup plane
/// bound by its handle; one call per sample, as one thread runs one sample; every plane is printed after the run.
fn device_driver(
    planes: &[(&str, bool, Vec<f64>)],
    samples: usize,
    range: (usize, usize),
) -> String {
    device_driver_with(planes, (&[], &[]), samples, range)
}

/// `device_driver` with the lookup planes named in `ints` of `std::int32_t` entries and the scalar inputs named in
/// `scalars`, which the device reads through a scalar handle.
fn device_driver_with(
    planes: &[(&str, bool, Vec<f64>)],
    (ints, scalars): (&[&str], &[&str]),
    samples: usize,
    (base, count): (usize, usize),
) -> String {
    let mut text = String::from("\nint main() {\n");
    let mut params = vec![];
    for (name, lookup, values) in planes {
        text += &if *lookup || scalars.contains(name) {
            lookup_plane(name, values, ints.contains(name))
        } else {
            let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
            format!("    static double {name}[{}] = {{{}}};\n    eagle::plugin::GRefMirror h{name}{{}};\n    h{name}.data_ = {name};\n    h{name}.samples_ = {samples};\n    h{name}.compStride_ = {samples};\n    h{name}.deviceType_ = 1;\n", values.len(), entries.join(", "))
        };
        params.push(format!("h{name}"));
    }
    text += &format!(
        "    for (unsigned s = 0; s < {count}; ++s) {{\n        blockIdx.x = s; blockDim.x = 1; threadIdx.x = 0;\n        k_device({}, {base}, {count}, {samples});\n    }}\n",
        params.join(", ")
    );
    text + &printed(planes, ints)
}

/// Oracle: the two products multiplied out by hand over small integers, where every sum and product is exact; the held
/// plane after the run is the second product, element-major, in the two samples' columns and nowhere else.
#[test]
fn the_device_text_holds_a_5_by_5_and_then_a_33_by_33_value_in_one_plane_and_gives_the_values_of_each_sample(
) {
    let (samples, base, count, n) = (4, 1, 2, WIDE as usize);
    let (a, b) = (small(25 * samples, 3), small(25 * samples, 5));
    let (m, d) = (small(n * n * samples, 2), small(n * n * samples, 6));
    let untouched = -7.0;
    let planes = [
        ("A", false, a.clone()),
        ("B", false, b.clone()),
        ("C", false, m.clone()),
        ("D", false, d.clone()),
        ("X", false, vec![0.0; 25 * samples]),
        ("Y", false, vec![0.0; n * n * samples]),
        ("hd0", true, vec![untouched; n * n * samples]),
    ];
    let f = shared_plane();
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
    let driver = device_driver(&planes, samples, (base, count));
    // under the sanitisers too: a sample's proxy of a view that is gone would read freed stack
    let sanitisers = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"];
    let sanitised = build_and_run("shared_plane_sanitised", &text, &driver, &sanitisers);
    let got = build_and_run("shared_plane", &text, &driver, &[]);
    assert_eq!(sanitised, got);
    let product = |x: &[f64], y: &[f64], n: usize, (k, s): (usize, usize)| -> f64 {
        (0..n)
            .map(|j| {
                component(x, (k / n, j, s), n, samples) * component(y, (j, k % n, s), n, samples)
            })
            .sum()
    };
    let mut want_x = vec![0.0; 25 * samples];
    let (mut want_y, mut want_hd0) = (vec![0.0; n * n * samples], vec![untouched; n * n * samples]);
    for s in base..base + count {
        for k in 0..25 {
            want_x[k * samples + s] = product(&a, &b, 5, (k, s));
        }
        for k in 0..n * n {
            want_y[k * samples + s] = product(&m, &d, n, (k, s));
            want_hd0[k * samples + s] = want_y[k * samples + s];
        }
    }
    let start = 25 * samples * 2 + n * n * samples * 2;
    let (x, rest) = got[start..].split_at(25 * samples);
    let (y, hd0) = rest.split_at(n * n * samples);
    assert_eq!(x.to_vec(), want_x, "{}", device.text);
    assert_eq!(y.to_vec(), want_y, "{}", device.text);
    assert_eq!(hd0.to_vec(), want_hd0, "{}", device.text);
}

/// `X = (A B) (A B)` of `n x n` matrices, entry by entry over small integers, in the columns `columns` of a component-major plane
/// of `samples` samples (zero elsewhere): every sum and product is exact.
fn products_in(a: &[f64], b: &[f64], (n, samples): (usize, usize), columns: &[usize]) -> Vec<f64> {
    let mut x = vec![0.0; n * n * samples];
    for &s in columns {
        let p: Vec<f64> = (0..n * n)
            .map(|k| {
                (0..n)
                    .map(|j| {
                        component(a, (k / n, j, s), n, samples)
                            * component(b, (j, k % n, s), n, samples)
                    })
                    .sum()
            })
            .collect();
        for k in 0..n * n {
            x[k * samples + s] = (0..n).map(|j| p[(k / n) * n + j] * p[j * n + k % n]).sum();
        }
    }
    x
}

/// The values of `X` of `held_products(n)` in both arms, over a launch of `count` units from zero, each held plane of `slices`
/// slices of `n * n` and followed by its canary, the input planes of `samples` samples; host and device, in that order.
fn products_launched(
    (once, n): (bool, usize),
    (slices, samples, count): (usize, usize, usize),
) -> [Vec<f64>; 2] {
    let size = n * n * samples;
    let (a, b) = (small(size, 3), small(size, 5));
    let planes = [
        ("A", false, a),
        ("B", false, b),
        ("X", false, vec![0.0; size]),
        ("hd0", true, vec![0.0; n * n * slices]),
        ("hd1", true, vec![0.0; n * n * slices]),
    ];
    let f = held_products_in(n as i64, (false, "hd1"), once);
    let test = if once { "once" } else { "keys" };
    let host = run(test, &f, &host_driver(&planes, samples, (0, count)));
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
    let device = build_and_run(
        &format!("{test}_device"),
        &text,
        &device_driver(&planes, samples, (0, count)),
        &[],
    );
    [host, device].map(|got| got[2 * size..3 * size].to_vec())
}

/// Oracle: the products by hand at the unit's own index, for a matrix of 5 x 5 (the thread's own) and of 9 x 9 (past what it
/// keeps). A stage that runs once is launched over `(0, 1)` whatever the sample count and its held planes have one slice: it
/// writes that slice and no other, in both arms (the canary past it is kept).
#[test]
fn a_once_stage_holds_its_values_in_the_one_slice_of_its_planes_in_both_layouts() {
    let samples = 5;
    for n in [5, 9] {
        let want = products_in(
            &small(n * n * samples, 3),
            &small(n * n * samples, 5),
            (n, samples),
            &[0],
        );
        for got in products_launched((true, n), (1, samples, 1)) {
            assert_eq!(got, want, "{n} x {n}");
        }
    }
}

/// Oracle: the products by hand at each key, for a matrix of 5 x 5 and of 9 x 9. A stage over keys is launched over `(0, keys)`
/// and its held planes have a slice per key: the entry binds the key as the unit's index `i`, the writer takes each key's slice
/// at it, so each key writes its own, in both arms, and nothing past the last (the canary is kept).
#[test]
fn a_stage_over_keys_holds_each_key_s_values_in_its_own_slice_in_both_layouts() {
    let keys = 3;
    for n in [5, 9] {
        let want = products_in(
            &small(n * n * keys, 3),
            &small(n * n * keys, 5),
            (n, keys),
            &[0, 1, 2],
        );
        for got in products_launched((false, n), (keys, keys, keys)) {
            assert_eq!(got, want, "{n} x {n}");
        }
    }
}

/// Oracle: the refusal's own words. No kernel the lowering makes reaches it, as a team stage holds nothing: the stage here is
/// made by hand, a team stage of no steps that reads the held plane `hd0` in place, in both layouts.
#[test]
fn a_team_stage_made_by_hand_that_reads_a_held_plane_is_refused_by_name_in_both_layouts() {
    let (c, sq) = (kinds(), [WIDE, WIDE]);
    let a = square(c, "A", 0, WIDE);
    let plane = held_plane(c, "hd0");
    let fields = "(('kind', 'resident'), ('literal', 'hd0'))";
    let value = shaped(
        c,
        "Op",
        "f64",
        &sq,
        &[typed(c, "mm", &[a, a], ""), plane],
        fields,
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
        held_slot("hd0", 2, WIDE * WIDE),
    ];
    let mut f = fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots);
    f.unit.form = aether_contract::types::Form::TeamStage(aether_contract::types::TeamStage {
        grid: aether_contract::types::Grid::Chunks,
        planes: vec![],
        reads: vec![plane],
        steps: vec![],
        active: None,
    });
    for text in texts(&f) {
        let why = text.expect_err("a team stage reading a held plane is refused");
        assert!(
            why.reason.contains("a held plane read by a team stage"),
            "{}",
            why.reason
        );
    }
}

/// `y = ((A B)[1, 2], (A B)[2, 1])`: components of a held `n x n` product read where it lies.
fn held_component(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let product = held(c, typed(c, "mm", &[a, b], ""), "hd0", &sq);
    let entries: Vec<u32> = [(1, 2), (2, 1)]
        .iter()
        .map(|(r, k)| {
            let literal = format!("(('kind', 'component'), ('literal', ({r}, {k})))");
            make(c, "Op", "f64", &[product], &literal)
        })
        .collect();
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "y", 2, &[2]),
        held_slot("hd0", 3, n * n),
    ];
    let y = typed(c, "vec", &entries, "");
    fixture(c, vec![assign(c, "y", y, &[2])], "Float64", slots)
}

/// `X = M M` (held) with `M[r, c] = 2 A[c, r]` built entry by entry and held, as a matrix of parts is.
fn held_assembled(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let entries: Vec<u32> = (0..n * n)
        .map(|k| {
            let literal = format!(
                "(('kind', 'component'), ('literal', ({}, {})))",
                k % n,
                k / n
            );
            typed(c, "mul", &[make(c, "Op", "f64", &[a], &literal), two], "")
        })
        .collect();
    let m = held(
        c,
        typed(c, "vec", &entries, &format!("({n}, {n})")),
        "hd0",
        &sq,
    );
    let product = held(c, typed(c, "mm", &[m, m], ""), "hd1", &sq);
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
        held_slot("hd0", 2, n * n),
        held_slot("hd1", 3, n * n),
    ];
    fixture(c, vec![assign(c, "X", product, &sq)], "Float64", slots)
}

/// `y = (A B) v` over `n x n` matrices with a fold of `n` under the threshold, `A B` held: the product reads the held value.
fn held_small_product(n: i64) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let v = shaped(c, "Leaf", "f64", &line, &[], fields);
    let product = held(c, typed(c, "mm", &[a, b], ""), "hd0", &sq);
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::PlaneIn, "v", 2, &line),
        wide(Role::Mutable, "y", 3, &line),
        held_slot("hd0", 4, n * n),
    ];
    fixture(
        c,
        vec![assign(c, "y", typed(c, "mv", &[product, v], ""), &line)],
        "Float64",
        slots,
    )
}

/// The printed planes of `f` run over two samples by both writers: the host unit, and the device text built for this machine
/// by `DEVICE_ON_THE_HOST`, one call per sample.
fn both_writers(test: &str, f: &Fixture, planes: &[(&str, bool, Vec<f64>)]) -> [Vec<f64>; 2] {
    both_writers_with(test, f, planes, &[])
}

/// `both_writers` with the scalar outputs named in `scalars`, which the device writes through a scalar handle.
fn both_writers_with(
    test: &str,
    f: &Fixture,
    planes: &[(&str, bool, Vec<f64>)],
    scalars: &[&str],
) -> [Vec<f64>; 2] {
    both_writers_over(test, f, planes, (&[], scalars))
}

/// The driver with each lookup plane of `bools` declared as `bool` entries, whose canary is not kept (a bool cannot hold it).
fn as_bool_planes(driver: &str, bools: &[&str]) -> String {
    driver
        .lines()
        .map(|line| {
            let declared = bools.iter().any(|name| {
                line.trim_start()
                    .starts_with(&format!("static double {name}["))
            });
            let canary = bools
                .iter()
                .any(|name| line.contains(&format!("if ({name}[hawk_e] != 4096.5)")));
            if declared {
                let name = line
                    .split("static double ")
                    .nth(1)
                    .and_then(|r| r.split('[').next())
                    .unwrap_or_default();
                format!("    static bool {name}[4096] = {{}};")
            } else if canary {
                String::new()
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// `both_writers_with` with the lookup planes named in `ints` of `std::int32_t` entries.
fn both_writers_over(
    test: &str,
    f: &Fixture,
    planes: &[(&str, bool, Vec<f64>)],
    (ints, scalars): (&[&str], &[&str]),
) -> [Vec<f64>; 2] {
    let bools: Vec<&str> = f
        .unit
        .walk
        .iter()
        .flat_map(|walk| &walk.slots)
        .filter(|slot| slot.dtype == Dtype::Bool)
        .map(|slot| slot.name.as_str())
        .collect();
    let host = run(
        test,
        f,
        &as_bool_planes(&host_driver_with(planes, ints, 2, (0, 2)), &bools),
    );
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
    let driver = device_driver_with(planes, (ints, scalars), 2, (0, 2));
    let device = build_and_run(
        &format!("{test}_device"),
        &text,
        &as_bool_planes(&driver, &bools),
        &[],
    );
    [host, device]
}

/// The entry `(r, k)` of the product `A B` of the sample `s`, over planes of `n x n` values element-major.
fn product_entry(
    a: &[f64],
    b: &[f64],
    (r, k, s): (usize, usize, usize),
    n: usize,
    samples: usize,
) -> f64 {
    (0..n)
        .map(|j| component(a, (r, j, s), n, samples) * component(b, (j, k, s), n, samples))
        .sum()
}

/// Oracle: the entries of the product by hand over small integers, exact; both writers read them where the value lies.
#[test]
fn a_component_of_a_held_value_is_read_where_it_lies_and_gives_the_entry_of_each_sample() {
    let (n, samples) = (WIDE as usize, 2);
    let (a, b) = (small(n * n * samples, 3), small(n * n * samples, 5));
    let planes = [
        ("A", false, a.clone()),
        ("B", false, b.clone()),
        ("y", false, vec![0.0; 2 * samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
    ];
    let mut want = vec![0.0; 2 * samples];
    for s in 0..samples {
        want[s] = product_entry(&a, &b, (1, 2, s), n, samples);
        want[samples + s] = product_entry(&a, &b, (2, 1, s), n, samples);
    }
    let start = 2 * n * n * samples;
    for got in both_writers("component", &held_component(WIDE), &planes) {
        assert_eq!(got[start..start + 2 * samples].to_vec(), want);
    }
}

/// Oracle: `M M` with `M = 2 A^T` by hand over small integers, exact; the matrix of parts is written entry by entry into the
/// held plane by both writers.
#[test]
fn a_held_matrix_built_entry_by_entry_gives_its_product_in_each_sample() {
    let (n, samples) = (8usize, 2);
    let a = small(n * n * samples, 3);
    let planes = [
        ("A", false, a.clone()),
        ("X", false, vec![0.0; n * n * samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
        ("hd1", true, vec![0.0; n * n * samples]),
    ];
    let mut want = vec![0.0; n * n * samples];
    for s in 0..samples {
        let m = |r: usize, c: usize| 2.0 * component(&a, (c, r, s), n, samples);
        for k in 0..n * n {
            want[k * samples + s] = (0..n).map(|j| m(k / n, j) * m(j, k % n)).sum();
        }
    }
    for got in both_writers("assembled", &held_assembled(n as i64), &planes) {
        assert_eq!(got[n * n * samples..2 * n * n * samples].to_vec(), want);
    }
}

/// Oracle: `(A B) v` by hand over small integers, exact; a product under the fold threshold reads the held value whole.
#[test]
fn a_product_under_the_threshold_that_reads_a_held_value_gives_the_values_of_each_sample() {
    let (n, samples) = (3usize, 2);
    let (a, b, v) = (
        small(n * n * samples, 3),
        small(n * n * samples, 5),
        small(n * samples, 6),
    );
    let planes = [
        ("A", false, a.clone()),
        ("B", false, b.clone()),
        ("v", false, v.clone()),
        ("y", false, vec![0.0; n * samples]),
        ("hd0", true, vec![0.0; n * n * samples]),
    ];
    let mut want = vec![0.0; n * samples];
    for s in 0..samples {
        for r in 0..n {
            want[r * samples + s] = (0..n)
                .map(|k| product_entry(&a, &b, (r, k, s), n, samples) * v[k * samples + s])
                .sum();
        }
    }
    let start = 2 * n * n * samples + n * samples;
    for got in both_writers("small_product", &held_small_product(n as i64), &planes) {
        assert_eq!(got[start..start + n * samples].to_vec(), want);
    }
}

/// Every unit that holds a value: the fixtures of the device text rows and those read by component, entry and small product.
fn every_held_fixture() -> Vec<(String, Fixture)> {
    let mut all: Vec<(String, Fixture)> = held_fixtures();
    all.push(("where 5 x 5".into(), where_by_components(5, 5)));
    all.push(("where 6 x 4".into(), where_by_components(6, 4)));
    all.push((
        "a library call in each case".into(),
        factor_in_each_case(3, false),
    ));
    all.push((
        "a library call in each case and after".into(),
        factor_in_each_case(3, true),
    ));
    all.push((
        "least squares in a step 3 x 2".into(),
        lstsq_stepping(3, 2, (false, false)),
    ));
    all.push((
        "least squares in a step 6 x 4".into(),
        lstsq_stepping(6, 4, (true, false)),
    ));
    for n in GRAM_ORDERS {
        all.push((format!("gram cholesky {n}"), gram_factor_stepping(n)));
    }
    for n in [9, 16, 32] {
        all.push((
            format!("eigenvectors as state {n}"),
            vectors_as_state_stepping(n),
        ));
    }
    all.push((
        "least squares 10 x 8 fixed".into(),
        lstsq_stepping(10, 8, (false, true)),
    ));
    all.push(("component".into(), held_component(WIDE)));
    // a team stage copying a plane's row it also reads whole as the sample's item
    for (name, role) in [("an input", "plane_in"), ("a state", "mutable")] {
        all.push((format!("qr stage of {name}"), qr_gram_stage_of(role)));
    }
    for (name, unit) in [
        ("symmetrised outer", scratch_symmetrised()),
        ("scaled outer", scratch_scaled_outer()),
        ("team transpose", scratch_team_transpose()),
        ("select of zeros", scratch_select_of_zeros()),
        ("product of a transpose", scratch_product_of_a_transpose()),
        ("read across a store", scratch_read_across_a_store()),
        ("transcendental twice", scratch_transcendental_twice()),
        (
            "transpose of an input twice",
            scratch_transpose_of_an_input_read_twice(),
        ),
        (
            "transpose of a held value twice",
            scratch_transpose_of_a_held_value_read_twice(),
        ),
        (
            "transpose of a team plane twice",
            scratch_transpose_of_a_team_plane_read_twice(),
        ),
        (
            "copy of a transposed left operand",
            scratch_column_walked(Walked::Left),
        ),
        (
            "copy of a right operand",
            scratch_column_walked(Walked::Right),
        ),
        ("copy read both ways", scratch_column_walked(Walked::Both)),
        ("plain left operand", scratch_column_walked(Walked::Plain)),
    ] {
        all.push((format!("scratch {name}"), unit.f));
        all.push((format!("scratch {name} of the device plan"), unit.device));
    }
    all.push(("assembled".into(), held_assembled(8)));
    all.push(("small product".into(), held_small_product(3)));
    all.push(("small step".into(), stepping(4, true)));
    for (kind, n) in STEPPED_FACTORS {
        all.push((format!("{kind:?} stepping {n}"), factor_stepping(kind, n)));
    }
    for (read, n) in READS_OF_STORED {
        all.push((
            format!("read of a stored plane {read:?} {n}"),
            read_of_stored(read, n),
        ));
    }
    for store in BESIDES {
        all.push((
            format!("store {store:?} with a loop"),
            stored_in_a_kernel_with_a_loop(store),
        ));
    }
    for (kind, in_step) in SCALED_FACTORS {
        let place = if in_step { "step" } else { "kernel" };
        all.push((
            format!("scaled {kind:?} in a {place}"),
            scaled_factor(kind, 9, in_step),
        ));
    }
    all.push(("transposed held".into(), transposed_solve_stepping(9, true)));
    for (n, solve) in STEPPED_TABLES {
        all.push((
            format!("table stepping {n} {solve}"),
            table_stepping(n, solve),
        ));
    }
    all.push(("product solve 16".into(), product_solve_stepping(16)));
    for (kind, n) in [
        (Factor::Lu, 9),
        (Factor::Lu, 16),
        (Factor::Chol, 9),
        (Factor::Chol, 16),
    ] {
        all.push((
            format!("varying {kind:?} stepping {n}"),
            varying_factor_stepping(kind, n),
        ));
    }
    for n in CHOLESKY_DERIVATIVE_ORDERS {
        all.push((
            format!("cholesky reverse {n}"),
            cholesky_derivative(n, true),
        ));
        all.push((
            format!("cholesky forward {n}"),
            cholesky_derivative(n, false),
        ));
    }
    all.push(("product solve 32".into(), product_solve_stepping(32)));
    for (rows, cols) in [(6, 4), (10, 8)] {
        all.push((
            format!("least squares {rows}x{cols}"),
            least_squares(rows, cols),
        ));
    }
    for n in TRUTH_SELECTS {
        all.push((format!("truth select {n}"), truth_select_in_product(n)));
    }
    for form in BY_VALUE {
        all.push((format!("{form:?} operand"), by_value_operand(form)));
    }
    all
}

/// The driver of a run of `f` over two samples by the host unit `k_host` (`device` false) or the device text's `k_device`,
/// every slot in slot order: a uniform as its value (3), a scalar on the device and a lookup plane through a scalar handle
/// followed by its canary, any other plane through its mirror; each entry small and positive.
fn scope_driver(f: &Fixture, device: bool) -> String {
    let mut slots = f.unit.walk.as_ref().expect("a walk").slots.clone();
    slots.sort_by_key(|slot| slot.index);
    let (mut text, mut params, mut planes, mut ints, mut bools) = (
        String::from("\nint main() {\n"),
        vec![],
        vec![],
        vec![],
        vec![],
    );
    for (k, slot) in slots.iter().enumerate() {
        // the entry reads its arguments by their slot index: a gap would read past the arguments the driver passes
        assert_eq!(
            slot.index, k as i64,
            "the slots of a driven fixture are consecutive from 0: slot {} is at {}, where {k} is due",
            slot.name, slot.index
        );
        let name: &'static str = Box::leak(slot.name.clone().into_boxed_str());
        let int = slot.dtype != Dtype::F64;
        if slot.role == Role::Uniform {
            let ctype = if int { "std::int32_t" } else { "double" };
            text += &format!("    static {ctype} u{name} = 3;\n");
            params.push(if device {
                format!("u{name}")
            } else {
                format!("&u{name}")
            });
            continue;
        }
        let count = slot.shape.iter().product::<i64>() as usize * 2;
        let values: Vec<f64> = (0..count)
            .map(|e| ((e * 5 + k) % 4) as f64 * 0.25 + 0.5)
            .collect();
        // the device takes a team plane (a plane the kernel only writes) and a scalar by a handle
        let lookup = slot.role == Role::Lookup
            || (device && (slot.shape.is_empty() || slot.role == Role::PlaneOut));
        text += &if lookup {
            lookup_plane(name, &values, int)
        } else {
            let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
            format!("    static double {name}[{}] = {{{}}};\n    eagle::plugin::GRefMirror h{name}{{}};\n    h{name}.data_ = {name};\n    h{name}.samples_ = 2;\n    h{name}.compStride_ = 2;\n    h{name}.deviceType_ = 1;\n", values.len(), entries.join(", "))
        };
        params.push(if device {
            format!("h{name}")
        } else {
            format!("&h{name}")
        });
        if slot.dtype == Dtype::Bool && slot.role == Role::Lookup {
            bools.push(name);
        } else if int {
            ints.push(name);
        }
        planes.push((name, lookup, values));
    }
    text += &if device {
        format!("    for (unsigned s = 0; s < 2; ++s) {{\n        blockIdx.x = s; blockDim.x = 1; threadIdx.x = 0;\n        k_device({}, 0, 2, 2);\n    }}\n", params.join(", "))
    } else {
        format!("    std::int32_t n = 2;\n    void* params[{}] = {{{}, &n}};\n    k_host(params, 0, 2, 2);\n", params.len() + 1, params.join(", "))
    };
    as_bool_planes(&(text + &printed(&planes, &ints)), &bools)
}

/// The lines of `text` where a local of inferred type (an expression the library keeps for later lines) takes as an operand
/// an item made by value: a read (`.get()` not read at once by a component call), a brace list `aether::Item<..>{..}`, a
/// constant `aether::constant<..>(..)` or a view's item `view_item<..>(..)`. A value that is that item and nothing more is
/// the item, not an expression over it.
fn by_value_operands(text: &str) -> Vec<String> {
    // the compiler's check of the local's size follows its declaration on the host's lines
    let text = text
        .lines()
        .map(|line| line.split(" static_assert(sizeof(").next().unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    let text = text.as_str();
    const MADE: [&str; 3] = ["aether::Item<", "aether::constant<", "view_item<"];
    // where the item made at `at` ends: past the template's arguments, its brace list or call, whose brackets are counted
    // apart from the angles (a comparison inside the call is no angle); none where the template is only named as a type
    // (`aether::Item<Real, 9, 9>&`, `itemAt<aether::Item<Real, 9, 9>>`)
    let made_end = |v: &str, at: usize, m: &str| {
        let mut angles = 0;
        let args = v[at + m.len() - 1..].char_indices().find_map(|(k, ch)| {
            angles += match ch {
                '<' => 1,
                '>' => -1,
                _ => 0,
            };
            (angles == 0).then_some(at + m.len() + k)
        })?;
        if !v[args..].starts_with(['{', '(']) {
            return None;
        }
        let mut depth = 0;
        for (k, ch) in v[args..].char_indices() {
            match ch {
                '(' | '{' | '[' => depth += 1,
                ')' | '}' | ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(args + k + 1);
                    }
                }
                _ => {}
            }
        }
        Some(v.len())
    };
    text.lines()
        .filter(|line| {
            let Some((head, value)) = line.split_once(" = ") else {
                return false;
            };
            if !head
                .trim_start()
                .trim_start_matches("const ")
                .starts_with("auto ")
            {
                return false;
            }
            let value = value.trim().trim_end_matches(';');
            let reads = value
                .match_indices(".get()")
                .filter(|(at, _)| !value[at + 6..].starts_with('('))
                .count();
            let whole_read = reads == 1
                && value
                    .strip_suffix(".get()")
                    .is_some_and(|read| !read.contains(['(', ' ']));
            let made = MADE.iter().any(|m| {
                value.match_indices(m).any(|(at, _)| {
                    made_end(value, at, m).is_some_and(|end| at != 0 || end != value.len())
                })
            });
            (reads > 0 && !whole_read) || made
        })
        .map(|line| line.trim().to_string())
        .collect()
}

/// The host and device texts of the held fixture `name`: a writer's refusal fails the row that drives it, by name.
fn written_or_failed(name: &str, f: &Fixture) -> [String; 2] {
    texts(f).map(|text| text.unwrap_or_else(|why| panic!("{name}: {}", why.reason)))
}

/// A library node keeps its operands by reference, so the argument of a lazy node is a name: a tile proxy's `.expr()`, which is
/// a view made by value, is held in a local first and never spelt inside the node (a node over it would point at a temporary
/// that ends with its statement).
#[test]
fn no_lazy_node_of_any_held_fixture_takes_a_view_made_by_value_as_its_argument() {
    let mut fixtures = every_held_fixture();
    fixtures.push((
        "a window read whole by a function".into(),
        windowed_root(512),
    ));
    for (name, f) in fixtures {
        let texts = written_or_failed(&name, &f);
        for text in &texts {
            let inside: Vec<&str> = text
                .lines()
                .filter(|l| l.contains("aether::cwise") && l.contains(".expr()"))
                .collect();
            assert!(inside.is_empty(), "{name}: {inside:?}");
        }
    }
}

/// A fixture a writer refuses fails the use-after-scope row by its name and the refusal, never by a run.
#[test]
#[should_panic(
    expected = "a 48 x 40 solve: a least-squares solve or QR over a 48 x 40 matrix cannot be read by a step"
)]
fn a_held_fixture_a_writer_refuses_fails_the_use_after_scope_row_by_its_name() {
    written_or_failed("a 48 x 40 solve", &lstsq_stepping(48, 40, (false, false)));
}

/// Oracle: the compiler's use-after-scope check (on by default with the address check) and the scan `by_value_operands`.
/// The host text of every held fixture, and its device text built for this machine by `DEVICE_ON_THE_HOST`, runs over two
/// samples with the check on: a node that keeps a temporary past its line stops the run. The check does not see every such
/// temporary, so every text is scanned too; the lane registers a persistent entry reads are replaced by `on_the_host`. A text
/// a writer refuses fails the row.
#[test]
fn every_held_fixture_runs_clean_under_the_use_after_scope_check() {
    // unoptimised, so that every temporary keeps a slot of its own the check can mark dead at the end of its line
    let sanitisers = ["-O0", "-g", "-fsanitize=address"];
    let mut runs = vec![];
    assert_eq!(
        by_value_operands("const auto t1 = mtx_J_i.get().transpose();\nconst auto t4 = aether::outer(aether::Item<Real, 4>{hz0.v[0], hz0.v[1], hz0.v[2], hz0.v[3]}, vin_d_i);\nconst auto t5 = aether::Item<Real, 4>{a, b, c, d};\nconst auto mtx_J_i = mtx_J[i].get();\nauto hawk_lf0 = aether::linalg::Lu<Real, 3, aether::Item<Real, 3, 3>&>{aether::itemAt<aether::Item<Real, 3, 3>>(p)};\nconst auto hz1 = aether::constant<aether::extents<>>((s > static_cast<Real>(0.0)));"),
        [
            "const auto t1 = mtx_J_i.get().transpose();",
            "const auto t4 = aether::outer(aether::Item<Real, 4>{hz0.v[0], hz0.v[1], hz0.v[2], hz0.v[3]}, vin_d_i);"
        ]
    );
    for (name, f) in every_held_fixture() {
        let [host, device] = written_or_failed(&name, &f);
        let test = format!("scope_{}", name.replace(' ', "_"));
        let device = on_the_host(&device);
        // the check does not see a temporary a call returns and a node keeps (a lookup's `.get()` under a select runs clean)
        for (writer, text) in [("host", &host), ("device", &device)] {
            let found = by_value_operands(text);
            assert!(found.is_empty(), "{name} ({writer}): {found:?}");
        }
        runs.push((test.clone(), host, scope_driver(&f, false)));
        runs.push((format!("{test}_device"), device, scope_driver(&f, true)));
    }
    let width = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut failed = vec![];
    for chunk in runs.chunks(width) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|(test, text, main)| {
                    (
                        test,
                        scope.spawn(|| build_and_run(test, text, main, &sanitisers)),
                    )
                })
                .collect();
            for (test, handle) in handles {
                if handle.join().is_err() {
                    failed.push(test.clone());
                }
            }
        });
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Oracle: the host compiler. Every device text of a unit that holds a value builds on this machine through
/// `DEVICE_ON_THE_HOST`: a read of a held value the layout does not spell fails here, whatever its spelling.
#[test]
fn every_device_text_that_holds_a_value_builds_on_this_machine() {
    let cxx =
        std::env::var("CXX").expect("CXX names the C++ compiler the device text is checked with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let raptor = std::env::var("RAPTOR_IR")
        .expect("RAPTOR_IR names the raptor tree whose core headers the text includes");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("aether_held_device");
    std::fs::create_dir_all(&dir).unwrap();
    let mut failed = vec![];
    for (name, f) in every_held_fixture() {
        let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("{name}: {}", why.reason))
            .text;
        let source = dir.join(format!("{}.cpp", name.replace(' ', "_")));
        std::fs::write(&source, on_the_host(&text)).unwrap();
        let built = std::process::Command::new(&cxx)
            .args(["-std=c++20", "-fsyntax-only", "-DAETHER_CPP_MODE"])
            .arg(format!("-I{aether}"))
            .arg(format!("-I{eagle}"))
            .arg(format!("-I{aether}/tests/facts/cpu"))
            .arg(format!("-I{raptor}/rs/core/include"))
            .arg(&source)
            .output()
            .unwrap();
        if !built.status.success() {
            failed.push(format!(
                "{name}:\n{}",
                String::from_utf8_lossy(&built.stderr)
            ));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The factorisations a step reads in place, by the kind of their op.
#[derive(Clone, Copy, Debug)]
enum Factor {
    Lu,
    Chol,
    CholFrom,
    EighValues,
    Eigh,
}

/// `factor` placed by its parts in the held planes `planes` (real, int32, then work) as the held plan
/// places a factorisation a loop reads.
fn held_factor(c: RxCtxPtr, factor: u32, planes: &[(&str, &str)]) -> u32 {
    let mut ops = vec![factor];
    for (name, dtype) in planes {
        let fields = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', '{name}'))");
        ops.push(make(c, "Leaf", dtype, &[], &fields));
    }
    let ty = safe::ttype_of(c, factor).unwrap();
    let fields = format!("(('kind', 'resident'), ('literal', '{}'))", planes[0].0);
    tagged(
        c,
        ("Op", "f64", ty.tag.as_deref()),
        &ty.shape,
        &ops,
        &fields,
    )
}

/// The int32 held plane `name` at `index`, of `size` elements a slice.
fn held_int_slot(name: &str, index: i64, size: i64) -> Slot {
    Slot {
        shape: vec![size],
        ..slot(Role::Lookup, name, Dtype::integer("int32"), index)
    }
}

/// `steps="auto"` over the input plane `A` of `n x n` and a mutable `x` of `n`, the factorisation `kind` of `A` made ahead of
/// the loop and held by its parts in `hd0` (real), `hd1` (int32) and, for an eigendecomposition, `hd2` (work); each step
/// `x = solve(F, 1 x)` (lu, chol, chol_from: `A` the factor itself), `x = w * (1 x)` (the eigenvalues alone) or `x = V (w *
/// (1 x))` with `V` read ahead of the loop and held in `hd3`, until `t >= 3`; a sample is finished once `e > 1/2`, so the host
/// writes it as a sample split too.
fn factor_stepping(kind: Factor, n: i64) -> Fixture {
    factor_stepping_of(kind, n, Operand::Input)
}

/// `factor_stepping` with the factorisation the thread keeps (`held` false): it is made of `A I`, the product of the input
/// and the constant identity, which the head fills by a call of its own (the rolled product past the fold threshold); nothing
/// is held.
fn thread_factor_stepping(kind: Factor, n: i64) -> Fixture {
    factor_stepping_of(kind, n, Operand::Product)
}

/// `thread_factor_stepping` of a Cholesky factorisation of `A A^T + 4 I`, an operand the head makes in several lines, with the
/// fold threshold the front end sends.
fn gram_factor_stepping(n: i64) -> Fixture {
    let mut f = factor_stepping_of(Factor::Chol, n, Operand::Gram);
    f.unit.build.form.rolled_fold_min = 16;
    f
}

/// `factor_stepping` of the eigendecomposition at order `n`, the step also storing the eigenvectors it read ahead of the loop as
/// the state matrix `v`.
fn vectors_as_state_stepping(n: i64) -> Fixture {
    factor_stepping_of(Factor::Eigh, n, Operand::VectorsAsState)
}

/// What the factorisation of `factor_stepping_of` is made of.
#[derive(Clone, Copy, PartialEq)]
enum Operand {
    /// The input itself, the factorisation held in planes.
    Input,
    /// The product of the input and the constant identity, made in one line.
    Product,
    /// `A A^T + 4 I`, made in several lines.
    Gram,
    /// The input itself, as `Input`, with the eigenvectors the step also stores as the state matrix `v`.
    VectorsAsState,
}

fn factor_stepping_of(kind: Factor, n: i64, operand: Operand) -> Fixture {
    let held_planes = matches!(operand, Operand::Input | Operand::VectorsAsState);
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let input = square(c, "A", 0, n);
    let identity = || {
        let entries: Vec<u32> = (0..n * n)
            .map(|k| {
                let one = if k % (n + 1) == 0 { 1 } else { 0 };
                make(c, "Const", "f64", &[], &format!("(('literal', {one}.0),)"))
            })
            .collect();
        typed(c, "vec", &entries, &format!("({n}, {n})"))
    };
    let a = if operand == Operand::Gram {
        let product = typed(c, "mm", &[input, typed(c, "transpose", &[input], "")], "");
        let four = make(c, "Const", "f64", &[], "(('literal', 4.0),)");
        typed(
            c,
            "add",
            &[product, typed(c, "mul", &[four, identity()], "")],
            "",
        )
    } else if held_planes {
        input
    } else {
        typed(c, "mm", &[input, identity()], "")
    };
    let op = match kind {
        Factor::Lu => "lu",
        Factor::Chol => "chol",
        Factor::CholFrom => "chol_from",
        Factor::EighValues | Factor::Eigh => "eigh",
    };
    let factor = typed(c, op, &[a], "");
    let mut planes = vec![("hd0", "f64"), ("hd1", "i32")];
    if matches!(kind, Factor::EighValues | Factor::Eigh) {
        planes.push(("hd2", "f64"));
    }
    let f = if held_planes {
        held_factor(c, factor, &planes)
    } else {
        factor
    };
    let vectors = matches!(kind, Factor::Eigh).then(|| {
        let v = typed(c, "eigh_v", &[f], "");
        if held_planes {
            held(c, v, "hd3", &sq)
        } else {
            v
        }
    });
    let kept = (operand == Operand::VectorsAsState).then(|| ("v", &sq[..], vectors.unwrap()));
    let stepped = |scaled: u32, _: u32| match kind {
        Factor::Lu => typed(c, "lu_solve", &[f, scaled], ""),
        Factor::Chol | Factor::CholFrom => typed(c, "cho_solve", &[f, scaled], ""),
        Factor::EighValues => typed(c, "mul", &[typed(c, "eigh_w", &[f], ""), scaled], ""),
        Factor::Eigh => {
            let weighted = typed(c, "mul", &[typed(c, "eigh_w", &[f], ""), scaled], "");
            typed(c, "mv", &[vectors.unwrap(), weighted], "")
        }
    };
    let trips = (operand == Operand::VectorsAsState).then(|| fused_trips(c, 10));
    let (value, state) = steps_until_three_keeping(c, (&line, trips), kept, stepped);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let (real, ints) = match kind {
        Factor::Lu => (n * n, n + 1),
        Factor::Chol | Factor::CholFrom => (n * n, 1),
        Factor::EighValues => (n, 1),
        Factor::Eigh => (n * n + n, 1),
    };
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ];
    if held_planes {
        slots.push(held_slot("hd0", 5, real));
        slots.push(held_int_slot("hd1", 6, ints));
    }
    if held_planes && matches!(kind, Factor::EighValues | Factor::Eigh) {
        slots.push(held_slot("hd2", 7, n * n));
    }
    if held_planes && matches!(kind, Factor::Eigh) {
        slots.push(held_slot("hd3", 8, n * n));
    }
    let mut sinks = vec![assign(c, "x", value, &line), done];
    let mut step = vec![];
    if operand == Operand::VectorsAsState {
        slots.push(wide(Role::Mutable, "v", 9, &sq));
        slots.push(slot(
            Role::Lookup,
            "fused_steps",
            Dtype::integer("int32"),
            10,
        ));
        sinks.push(assign(c, "v", state.unwrap(), &sq));
        // the single step: the same solve over the mutable `x` itself, the vectors stored as the state matrix
        let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
        let x = shaped(c, "Leaf", "f64", &line, &[], fields);
        let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
        let single = stepped(typed(c, "mul", &[one, x], ""), one);
        step = vec![
            assign(c, "x", single, &line),
            done,
            assign(c, "v", vectors.unwrap(), &sq),
        ];
    }
    let mut f = fixture(c, sinks, "Float64", slots);
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    if !step.is_empty() {
        f.unit.one_step = Some(aether_contract::types::OneStep {
            sinks: step,
            walk: f.unit.walk.clone(),
        });
    }
    f
}

/// A factorisation of the input scaled by `1 + t / 4`, made where it is read: in each step of the loop (`t` the step's own
/// counter, `in_step`) or by a kernel with no loop (`t` is 1). Each step or the kernel then reads the factor: `x = solve(F, 1 x)`
/// (lu, chol) or `x = w * (1 x)` (the eigenvalues); `until t >= 3` in a step.
fn scaled_factor(kind: Factor, n: i64, in_step: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let (one, quarter) = (
        make(c, "Const", "f64", &[], "(('literal', 1.0),)"),
        make(c, "Const", "f64", &[], "(('literal', 0.25),)"),
    );
    // the plan holds the matrix of a factorisation that has no in-place entry in a plane of its own
    let in_place = matches!(kind, Factor::Lu | Factor::Chol);
    let make_operand = |t: u32| {
        let scale = typed(c, "add", &[one, typed(c, "mul", &[quarter, t], "")], "");
        let matrix = typed(c, "mul", &[scale, a], "");
        if in_place {
            matrix
        } else {
            held(c, matrix, "hd0", &sq)
        }
    };
    let op = match kind {
        Factor::Lu => "lu",
        Factor::Chol => "chol",
        Factor::CholFrom => "chol_from",
        _ => "eigh",
    };
    let solved = |factor: u32, scaled: u32| match kind {
        Factor::Lu => typed(c, "lu_solve", &[factor, scaled], ""),
        Factor::Chol | Factor::CholFrom => typed(c, "cho_solve", &[factor, scaled], ""),
        _ => typed(c, "mul", &[typed(c, "eigh_w", &[factor], ""), scaled], ""),
    };
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
    ];
    if !in_step {
        let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
        let x = shaped(c, "Leaf", "f64", &line, &[], fields);
        let factor = typed(c, op, &[make_operand(one)], "");
        let value = solved(factor, typed(c, "mul", &[one, x], ""));
        if !in_place {
            slots.push(held_slot("hd0", 2, n * n));
        }
        return fixture(c, vec![assign(c, "x", value, &line)], "Float64", slots);
    }
    let value = steps_until_three(c, (n, None), |scaled, t| {
        solved(typed(c, op, &[make_operand(t)], ""), scaled)
    });
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    slots.extend([
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ]);
    if !in_place {
        slots.push(held_slot("hd0", 5, n * n));
    }
    let mut f = fixture(
        c,
        vec![assign(c, "x", value, &line), done],
        "Float64",
        slots,
    );
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}

/// The matrix of sample `s` of `scaled_factor`: symmetric and diagonally dominant, diagonal alone for the eigenvalues, every
/// entry a small integer.
fn scaled_matrix(kind: Factor, n: usize, s: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            a[r * n + c] = if r == c {
                (2 * n + r + s) as f64
            } else if matches!(kind, Factor::Eigh | Factor::EighValues)
                || (matches!(kind, Factor::CholFrom) && c > r)
            {
                0.0
            } else {
                ((r + c) % 3) as f64
            };
        }
    }
    a
}

/// The values of `scaled_factor` over two samples: `steps` solves (or products by the eigenvalues) of `x`, the matrix scaled by
/// `1 + t / 4` at step `t` .
fn scaled_factor_values(kind: Factor, n: usize, in_step: bool) -> (Vec<f64>, Vec<f64>) {
    let samples = 2;
    let mut a = vec![0.0; n * n * samples];
    let mut x0 = vec![0.0; n * samples];
    for s in 0..samples {
        let m = scaled_matrix(kind, n, s);
        for (e, v) in m.iter().enumerate() {
            a[e * samples + s] = *v;
        }
        for k in 0..n {
            x0[k * samples + s] = (k + 1 + s) as f64;
        }
    }
    let mut want = vec![0.0; n * samples];
    for s in 0..samples {
        let m = scaled_matrix(kind, n, s);
        let mut x: Vec<f64> = (0..n).map(|k| x0[k * samples + s]).collect();
        for t in if in_step { 0..3 } else { 1..2 } {
            let scale = 1.0 + 0.25 * t as f64;
            x = match kind {
                Factor::Eigh | Factor::EighValues => {
                    (0..n).map(|k| scale * m[k * n + k] * x[k]).collect()
                }
                Factor::CholFrom => {
                    // `m` is the lower factor: solve `L L^T y = x`
                    let l: Vec<f64> = m.iter().map(|v| scale * v).collect();
                    let gram: Vec<f64> = (0..n * n)
                        .map(|e| (0..n).map(|k| l[e / n * n + k] * l[e % n * n + k]).sum())
                        .collect();
                    dense_solve(gram, n, x)
                }
                _ => {
                    let scaled: Vec<f64> = m.iter().map(|v| scale * v).collect();
                    dense_solve(scaled, n, x)
                }
            };
        }
        for k in 0..n {
            want[k * samples + s] = x[k];
        }
    }
    (a.into_iter().chain(x0).collect(), want)
}

/// The factorisations of a scaled input, made in a step and in a kernel with no loop.
const SCALED_FACTORS: [(Factor, bool); 8] = [
    (Factor::Lu, true),
    (Factor::Lu, false),
    (Factor::Chol, true),
    (Factor::Chol, false),
    (Factor::CholFrom, true),
    (Factor::CholFrom, false),
    (Factor::EighValues, true),
    (Factor::EighValues, false),
];

/// Oracle: the solves (or products by the eigenvalues) of `scaled_factor_values`, to a relative `1e-12`. The matrix is the
/// factor's own storage, written by one rolled loop: no plane holds it, and the in-place entry factors it there.
#[test]
fn a_scaled_matrix_only_a_factorisation_reads_is_written_into_the_factor_and_gives_the_values_of_each_sample(
) {
    let (samples, n) = (2, 9usize);
    for (kind, in_step) in SCALED_FACTORS {
        let (inputs, want) = scaled_factor_values(kind, n, in_step);
        let (a, x0) = inputs.split_at(n * n * samples);
        let mut planes = vec![("A", false, a.to_vec()), ("x", false, x0.to_vec())];
        if in_step {
            planes.extend([
                ("e", false, vec![0.0; samples]),
                ("done", false, vec![0.0; samples]),
                ("finished_count", true, vec![0.0; samples]),
            ]);
        }
        let in_place = matches!(kind, Factor::Lu | Factor::Chol);
        if !in_place {
            planes.push(("hd0", true, vec![0.0; n * n * samples]));
        }
        let f = scaled_factor(kind, n as i64, in_step);
        let name = format!("scaled_{kind:?}_{in_step}");
        let got = run(&name, &f, &plane_driver(&planes, samples));
        let got = &got[n * n * samples..(n * n + n) * samples];
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                "{kind:?} in_step {in_step}: entry {k} is {g}, want {w}"
            );
        }
        for text in [
            render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()),
            render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()),
        ] {
            let text = text.unwrap_or_else(|why| panic!("{}", why.reason)).text;
            let entry = match kind {
                Factor::Lu => "aether::linalg::luInPlace<9>(",
                Factor::Chol => "aether::linalg::choleskyInPlace<9>(",
                Factor::CholFrom => "aether::linalg::choleskyFrom<9>(",
                _ => "aether::linalg::eighValues<9>(",
            };
            assert!(text.contains(entry), "{kind:?} in_step {in_step}: {text}");
            // an operand of a factorisation with no in-place entry is held in its plane, never written into the factor
            assert_eq!(
                text.contains("hawk_hd"),
                !in_place,
                "{kind:?} in_step {in_step}: {text}"
            );
        }
    }
}

/// What a store of `2 A` into the plane `B` of a kernel with a loop is written beside.
#[derive(Clone, Copy, Debug)]
enum Beside {
    /// Nothing else reads `B`: the plan writes it straight into the plane.
    Alone,
    /// Another sink reads the prior value of `B` (`y = 3 B`).
    ReadByAnotherSink,
    /// The expression reads the destination (`B = 2 B`): the plan holds it.
    ReadsItsDestination,
}

const BESIDES: [Beside; 3] = [
    Beside::Alone,
    Beside::ReadByAnotherSink,
    Beside::ReadsItsDestination,
];

/// `steps="auto"` doubling a mutable `x` of 9 each step until `t >= 3`, and a store of a matrix of 81 elements into the mutable
/// plane `B` by a kernel that holds a loop, as `store` says.
fn stored_in_a_kernel_with_a_loop(store: Beside) -> Fixture {
    let (c, n) = (kinds(), 9i64);
    let (sq, line) = ([n, n], [n]);
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let three = make(c, "Const", "f64", &[], "(('literal', 3.0),)");
    let leaf = |name: &str, index: i64| {
        let fields = format!("(('kind', 'prior_read'), ('role', 'mutable'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", &sq, &[], &fields)
    };
    let a = square(c, "A", 0, n);
    let value = steps_until_three(c, (n, None), |scaled, _| {
        typed(c, "mul", &[two, scaled], "")
    });
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "B", 1, &sq),
        wide(Role::Mutable, "x", 2, &line),
    ];
    let b = match store {
        Beside::ReadsItsDestination => {
            let held_value = held(c, typed(c, "mul", &[two, leaf("B", 1)], ""), "hd0", &sq);
            slots.push(held_slot("hd0", 3, n * n));
            held_value
        }
        _ => typed(c, "mul", &[two, a], ""),
    };
    let mut sinks = vec![assign(c, "x", value, &line), assign(c, "B", b, &sq)];
    if matches!(store, Beside::ReadByAnotherSink) {
        slots.push(wide(Role::Mutable, "y", 3, &sq));
        sinks.push(assign(
            c,
            "y",
            typed(c, "mul", &[three, leaf("B", 1)], ""),
            &sq,
        ));
    }
    fixture(c, sinks, "Float64", slots)
}

/// Oracle: the matrix stored (and, beside it, `y`) over two samples, read back off the planes.
#[test]
fn a_store_in_a_kernel_with_a_loop_gives_the_values_of_each_sample_whatever_else_reads_its_plane() {
    let (samples, n) = (2, 9usize);
    for store in BESIDES {
        let a: Vec<f64> = (0..n * n * samples).map(|e| (e % 7) as f64 + 1.0).collect();
        let b0: Vec<f64> = (0..n * n * samples).map(|e| (e % 5) as f64 - 2.0).collect();
        let x0: Vec<f64> = (0..n * samples).map(|e| (e % 3) as f64 + 1.0).collect();
        let mut planes = vec![
            ("A", false, a.clone()),
            ("B", false, b0.clone()),
            ("x", false, x0.clone()),
        ];
        match store {
            Beside::ReadByAnotherSink => planes.push(("y", false, vec![0.0; n * n * samples])),
            Beside::ReadsItsDestination => planes.push(("hd0", true, vec![0.0; n * n * samples])),
            Beside::Alone => {}
        }
        let f = stored_in_a_kernel_with_a_loop(store);
        let got = run(
            &format!("store_{store:?}"),
            &f,
            &plane_driver(&planes, samples),
        );
        let matrix = n * n * samples;
        let stored: Vec<f64> = match store {
            Beside::ReadsItsDestination => b0.iter().map(|v| 2.0 * v).collect(),
            _ => a.iter().map(|v| 2.0 * v).collect(),
        };
        assert_eq!(got[matrix..2 * matrix].to_vec(), stored, "{store:?}: B");
        let kept: Vec<f64> = x0.iter().map(|v| 8.0 * v).collect();
        assert_eq!(
            got[2 * matrix..2 * matrix + n * samples].to_vec(),
            kept,
            "{store:?}: x"
        );
        if matches!(store, Beside::ReadByAnotherSink) {
            let read: Vec<f64> = b0.iter().map(|v| 3.0 * v).collect();
            assert_eq!(
                got[2 * matrix + n * samples..3 * matrix + n * samples].to_vec(),
                read,
                "y reads the prior B"
            );
        }
        let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{}", why.reason))
            .text;
        assert_eq!(
            text.contains("hawk_hd"),
            matches!(store, Beside::ReadsItsDestination),
            "{store:?}: {text}"
        );
    }
}

/// Where a kernel reads a mutable plane `m` it also stores into, relative to the store.
#[derive(Clone, Copy, Debug)]
enum ReadOfStored {
    /// `y = m[5]` then `m = 2 m`.
    BeforeTheStore,
    /// `m = 2 m` then `y = (2 m)[5]`: the read sees the stored value.
    OfTheStoredValue,
    /// `m = 2 m` listed first, then `y = m[5]` of the value the launch started with.
    OfThePriorValueAfterTheStore,
    /// `x` is stepped three times by `x = x + m` and `m = 2 m` follows the loop.
    InALoopBody,
}

const READS_OF_STORED: [(ReadOfStored, usize); 7] = [
    (ReadOfStored::BeforeTheStore, 128),
    (ReadOfStored::BeforeTheStore, 512),
    (ReadOfStored::OfTheStoredValue, 128),
    (ReadOfStored::OfTheStoredValue, 512),
    (ReadOfStored::OfThePriorValueAfterTheStore, 128),
    (ReadOfStored::InALoopBody, 128),
    (ReadOfStored::BeforeTheStore, 9),
];

/// A kernel over a mutable vector `m` of `n` elements (rank 1, so no plan places a value of it), a mutable scalar `y` and, for a
/// loop body, a mutable vector `x`; the sinks as `read` says. `n` of 9 is a vector no more than the thread's limit.
fn read_of_stored(read: ReadOfStored, n: usize) -> Fixture {
    let (c, line) = (kinds(), [n as i64]);
    let leaf = |name: &str, index: usize, role: &str| {
        let fields = format!("(('kind', '{}'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))", if role == "mutable" { "prior_read" } else { "vocab_read" });
        shaped(c, "Leaf", "f64", &line, &[], &fields)
    };
    let m = leaf("m", 0, "mutable");
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let entry = |value: u32| {
        make(
            c,
            "Op",
            "f64",
            &[value],
            "(('kind', 'component'), ('literal', 5))",
        )
    };
    let doubled = typed(c, "mul", &[m, two], "");
    let mut slots = vec![
        wide(Role::Mutable, "m", 0, &line),
        slot(Role::Mutable, "y", Dtype::F64, 1),
    ];
    let sinks = match read {
        ReadOfStored::BeforeTheStore => vec![
            assign(c, "y", entry(m), &[]),
            assign(c, "m", doubled, &line),
        ],
        ReadOfStored::OfTheStoredValue => vec![
            assign(c, "m", doubled, &line),
            assign(c, "y", entry(doubled), &[]),
        ],
        ReadOfStored::OfThePriorValueAfterTheStore => vec![
            assign(c, "m", doubled, &line),
            assign(c, "y", entry(m), &[]),
        ],
        ReadOfStored::InALoopBody => {
            slots.push(wide(Role::Mutable, "x", 2, &line));
            let x0 = {
                let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
                shaped(c, "Leaf", "f64", &line, &[], fields)
            };
            let _ = x0;
            let value = steps_until_three(c, (n as i64, None), |x, _| typed(c, "add", &[x, m], ""));
            vec![assign(c, "x", value, &line), assign(c, "m", doubled, &line)]
        }
    };
    let (made, planes) = door_plan(c, &sinks, &host_stage());
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    fixture(c, made, "Float64", slots)
}

/// Oracle: the plain evaluation over two samples, exact (small integers, doubling): `y` is `m[5]` of the start (`m[5]` doubled
/// for the stored value), `m` is doubled, and a looped `x` has gained `m` three times.
#[test]
fn a_read_of_a_mutable_plane_a_store_into_it_orders_is_the_plain_evaluation_whatever_the_size() {
    let samples = 2usize;
    for (read, n) in READS_OF_STORED {
        let m0: Vec<f64> = (0..n * samples).map(|e| (e % 7) as f64 + 1.0).collect();
        let x0: Vec<f64> = (0..n * samples).map(|e| (e % 3) as f64).collect();
        let mut planes = vec![("m", false, m0.clone()), ("y", false, vec![-1.0; samples])];
        if matches!(read, ReadOfStored::InALoopBody) {
            planes.push(("x", false, x0.clone()));
        }
        let f = read_of_stored(read, n);
        let got = run(
            &format!("read_of_stored_{read:?}_{n}"),
            &f,
            &plane_driver(&planes, samples),
        );
        let entry = |plane: &[f64], s: usize| plane[5 * samples + s];
        let want_m: Vec<f64> = m0.iter().map(|e| 2.0 * e).collect();
        let want_y: Vec<f64> = (0..samples)
            .map(|s| match read {
                ReadOfStored::OfTheStoredValue => 2.0 * entry(&m0, s),
                _ => entry(&m0, s),
            })
            .collect();
        assert_eq!(got[..n * samples].to_vec(), want_m, "{read:?} {n}: m");
        if !matches!(read, ReadOfStored::InALoopBody) {
            assert_eq!(
                got[n * samples..(n + 1) * samples].to_vec(),
                want_y,
                "{read:?} {n}: y"
            );
        } else {
            let at = (n + 1) * samples;
            let want_x: Vec<f64> = (0..n * samples).map(|e| x0[e] + 3.0 * m0[e]).collect();
            assert_eq!(
                got[at..at + n * samples].to_vec(),
                want_x,
                "{read:?} {n}: x"
            );
        }
    }
}

/// The factorisations a step reads in place and the orders they are read at: one past the order the thread keeps, and one more.
const STEPPED_FACTORS: [(Factor, i64); 10] = [
    (Factor::Lu, 9),
    (Factor::Lu, 16),
    (Factor::Chol, 9),
    (Factor::Chol, 16),
    (Factor::CholFrom, 9),
    (Factor::CholFrom, 16),
    (Factor::EighValues, 9),
    (Factor::EighValues, 16),
    (Factor::Eigh, 9),
    (Factor::Eigh, 16),
];

/// The orders of the Cholesky factorisation of `A A^T + 4 I` that a step reads from ahead of the loop, between what the thread
/// keeps and what is held.
const GRAM_ORDERS: [i64; 4] = [5, 6, 7, 8];

/// The samples of the factor rows: two run, `1` and `2`, between two that are never launched, whose slices are the canaries.
const FACTOR_SAMPLES: (usize, (usize, usize)) = (4, (1, 2));

/// The strides of the permutations of the samples of `factor_matrix`, each prime to every order the rows use.
const STRIDES: [usize; 4] = [5, 7, 11, 13];

/// The matrix `A` of sample `s` for `kind` at order `n`, row-major, every entry a small integer so that every solve and every
/// eigendecomposition below is exact: for lu a row permutation of an upper triangular matrix with a unit diagonal (each pivot
/// is the one nonzero left in its column, so no multiplier is made); for chol the product `L L^T` of a lower triangular `L` with
/// a unit diagonal (each pivot is 1); for chol_from that `L`; for eigh a diagonal matrix of distinct entries (no rotation passes
/// the skip test).
fn factor_matrix(kind: Factor, n: usize, s: usize) -> Vec<f64> {
    let sign = |k: usize| if (k + s).is_multiple_of(2) { 1.0 } else { -1.0 };
    let mut m = vec![0.0; n * n];
    match kind {
        Factor::Lu => {
            let mut u = vec![0.0; n * n];
            for i in 0..n {
                u[i * n + i] = sign(i);
                if i + 1 < n {
                    u[i * n + i + 1] = sign(i + 1);
                }
                if i % 3 == s % 3 && i + 2 < n {
                    u[i * n + i + 2] = 1.0;
                }
            }
            // row r of A is row (r * stride) % n of U, a permutation as the stride is prime to the orders used
            for r in 0..n {
                let from = (r * STRIDES[s]) % n;
                m[r * n..(r + 1) * n].copy_from_slice(&u[from * n..(from + 1) * n]);
            }
        }
        Factor::Chol | Factor::CholFrom => {
            let l = cholesky_lower(n, s);
            if matches!(kind, Factor::CholFrom) {
                return l;
            }
            for i in 0..n {
                for j in 0..n {
                    m[i * n + j] = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
                }
            }
        }
        Factor::EighValues | Factor::Eigh => {
            for i in 0..n {
                m[i * n + i] = ((i * STRIDES[s]) % n) as f64 - (n / 2) as f64;
            }
        }
    }
    m
}

/// The lower triangular factor of sample `s`: a unit diagonal and a first subdiagonal of entries `1` and `-1`.
fn cholesky_lower(n: usize, s: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        l[i * n + i] = 1.0;
        if i > 0 {
            l[i * n + i - 1] = if (i + s).is_multiple_of(2) { 1.0 } else { -1.0 };
        }
    }
    l
}

/// Oracle: one step of `kind` on `x` for the matrix `m` of order `n`, by substitution or by the eigenvalues read off the
/// diagonal, in exact integer arithmetic.
fn factor_step(kind: Factor, m: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let back = |u: &dyn Fn(usize, usize) -> f64, y: &[f64]| {
        let mut out = vec![0.0; n];
        for i in (0..n).rev() {
            let rest: f64 = (i + 1..n).map(|j| u(i, j) * out[j]).sum();
            out[i] = (y[i] - rest) / u(i, i);
        }
        out
    };
    match kind {
        Factor::Lu => {
            // A = P U: solve U x = P^T b, row r of A being the row `from` of U, the place of its first nonzero
            let mut y = vec![0.0; n];
            let mut rows = vec![0; n];
            for r in 0..n {
                let from = (0..n).find(|&k| m[r * n + k] != 0.0).unwrap();
                rows[from] = r;
            }
            for (k, &r) in rows.iter().enumerate() {
                y[k] = x[r];
            }
            back(&|i, j| m[rows[i] * n + j], &y)
        }
        Factor::Chol | Factor::CholFrom => {
            let l = if matches!(kind, Factor::CholFrom) {
                m.to_vec()
            } else {
                exact_lower(m, n)
            };
            let mut y = vec![0.0; n];
            for i in 0..n {
                let rest: f64 = (0..i).map(|j| l[i * n + j] * y[j]).sum();
                y[i] = (x[i] - rest) / l[i * n + i];
            }
            back(&|i, j| l[j * n + i], &y)
        }
        Factor::EighValues | Factor::Eigh => {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| m[a * n + a].total_cmp(&m[b * n + b]));
            let weighted: Vec<f64> = (0..n).map(|j| m[order[j] * n + order[j]] * x[j]).collect();
            if matches!(kind, Factor::EighValues) {
                return weighted;
            }
            // V e_j = e_order[j]: column j of V is the unit vector of the j-th smallest diagonal entry
            let mut out = vec![0.0; n];
            for (j, &row) in order.iter().enumerate() {
                out[row] = weighted[j];
            }
            out
        }
    }
}

/// The lower factor of the symmetric `m = L L^T` built by `factor_matrix`, by the Cholesky recurrence in exact integers.
fn exact_lower(m: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let d = m[j * n + j] - (0..j).map(|k| l[j * n + k] * l[j * n + k]).sum::<f64>();
        l[j * n + j] = d.sqrt();
        for i in j + 1..n {
            let s = m[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = s / l[j * n + j];
        }
    }
    l
}

/// A plane of a driver: its name, whether it is a lookup plane, and its values.
type Plane = (&'static str, bool, Vec<f64>);

/// The planes of `factor_stepping(kind, n)` over `FACTOR_SAMPLES`, component-major, the held ones all `untouched`, and the
/// names of the int32 ones.
fn factor_planes(kind: Factor, n: usize, untouched: f64) -> (Vec<Plane>, Vec<&'static str>) {
    let (samples, _) = FACTOR_SAMPLES;
    let mut a = vec![0.0; n * n * samples];
    for s in 0..samples {
        for (k, v) in factor_matrix(kind, n, s).into_iter().enumerate() {
            a[k * samples + s] = v;
        }
    }
    let x0: Vec<f64> = (0..n * samples)
        .map(|e| ((e * 5 + 3) % 7) as f64 - 3.0)
        .collect();
    let (real, ints) = match kind {
        Factor::Lu => (n * n, n + 1),
        Factor::Chol | Factor::CholFrom => (n * n, 1),
        Factor::EighValues => (n, 1),
        Factor::Eigh => (n * n + n, 1),
    };
    let mut planes = vec![
        ("A", false, a),
        ("x", false, x0),
        ("e", false, vec![0.0; samples]),
        ("done", false, vec![0.0; samples]),
        ("finished_count", true, vec![0.0; samples]),
        ("hd0", true, vec![untouched; real * samples]),
        ("hd1", true, vec![untouched; ints * samples]),
    ];
    if matches!(kind, Factor::EighValues | Factor::Eigh) {
        planes.push(("hd2", true, vec![untouched; n * n * samples]));
    }
    if matches!(kind, Factor::Eigh) {
        planes.push(("hd3", true, vec![untouched; n * n * samples]));
    }
    (planes, vec!["hd1"])
}

/// Oracle: three steps of `factor_step` per sample by exact integer arithmetic; every held factorisation is made once by the
/// head and read in place by each step, by both writers, and the samples never launched keep their `x` and their slices.
#[test]
fn a_factorisation_each_step_reads_in_place_gives_the_values_of_each_sample_on_both_writers() {
    let (samples, (base, count)) = FACTOR_SAMPLES;
    let untouched = -7.0;
    for (kind, n) in STEPPED_FACTORS {
        let n_ = n as usize;
        let (planes, ints) = factor_planes(kind, n_, untouched);
        let f = factor_stepping(kind, n);
        let test = format!("factor_{kind:?}_{n}");
        let host = run(
            &test,
            &f,
            &host_driver_with(&planes, &ints, samples, (base, count)),
        );
        let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("{kind:?} {n}, device: {}", why.reason));
        let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
        let driver = device_driver_with(&planes, (&ints, &["e", "done"]), samples, (base, count));
        let device = build_and_run(&format!("{test}_device"), &text, &driver, &[]);
        let mut want = planes[1].2.clone();
        for s in base..base + count {
            let m = factor_matrix(kind, n_, s);
            let mut x: Vec<f64> = (0..n_).map(|k| want[k * samples + s]).collect();
            for _ in 0..3 {
                x = factor_step(kind, &m, n_, &x);
            }
            for k in 0..n_ {
                want[k * samples + s] = x[k];
            }
        }
        let start = n_ * n_ * samples;
        for (got, writer) in [(&host, "host"), (&device, "device")] {
            assert_eq!(
                got[start..start + n_ * samples].to_vec(),
                want,
                "{kind:?} {n} {writer}"
            );
            // the held planes follow the inputs, the scalars and the finished count: only the launched samples' slices moved
            let mut at = start + n_ * samples + 3 * samples;
            for (name, _, values) in &planes[5..] {
                let size = values.len() / samples;
                let index = |k: usize, s: usize| {
                    if writer == "host" {
                        s * size + k
                    } else {
                        k * samples + s
                    }
                };
                for s in (0..samples).filter(|s| !(base..base + count).contains(s)) {
                    for k in 0..size {
                        assert_eq!(
                            got[at + index(k, s)],
                            untouched,
                            "{kind:?} {n} {writer}: {name}[{k}] of sample {s}"
                        );
                    }
                }
                at += values.len();
            }
        }
    }
}

/// The text of the step of the sample split of `f` in the writer `W`.
fn step_text<W: aether_writers::unit::wing::BodyWing>(f: &Fixture) -> String {
    let wing = aether_writers::unit::wing::WingView::of::<W>();
    let (split, _) = aether_writers::sample_split(f.ctx, f.walk, &f.unit, wing, "")
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .expect("the stepping kernel is split at its loop");
    split.step.text()
}

/// The library calls that make a factorisation.
const FACTOR_CALLS: [&str; 5] = [
    "aether::linalg::lu<",
    "aether::linalg::cholesky<",
    "aether::linalg::choleskyFrom<",
    "aether::linalg::eigh<",
    "aether::linalg::eighValues<",
];

#[test]
fn no_step_makes_a_held_factorisation_again_and_every_solve_reads_it_in_its_held_planes() {
    for (kind, n) in STEPPED_FACTORS {
        let f = factor_stepping(kind, n);
        for (writer, step) in [
            ("host", step_text::<Host>(&f)),
            ("device", step_text::<Device>(&f)),
        ] {
            for call in FACTOR_CALLS {
                assert!(
                    !step.contains(call),
                    "{kind:?} {n} {writer}: {call}\n{step}"
                );
            }
            // the struct is bound again over the planes: no struct of arrays
            assert!(
                !step.contains(&format!("<Real, {n}> hawk_lf")),
                "{kind:?} {n} {writer}\n{step}"
            );
            // a solve reads the factor in its planes; the eigenvalues a step reads cross the cut as a vector of the thread
            let solves = matches!(kind, Factor::Lu | Factor::Chol | Factor::CholFrom);
            assert!(
                !solves || step.contains("lut_hd0.data()"),
                "{kind:?} {n} {writer}\n{step}"
            );
        }
    }
}

/// The constant `n x n` table of a step: `4 I` for a solve, else small integers.
fn step_table(n: usize, solve: bool) -> Vec<f64> {
    (0..n * n)
        .map(|k| {
            let (r, col) = (k / n, k % n);
            match solve {
                true if r == col => 4.0,
                true => 0.0,
                false => ((r * n + col * 3) % 5) as f64 - 2.0,
            }
        })
        .collect()
}

/// `steps="auto"` over a mutable `x` of `n`, a constant table `T` of `n x n` made ahead of the loop (a value the thread keeps
/// at these orders); each step `x = T (1 x)`, or with `solve` `x = solve(lu(T), 1 x)` with `T = 4 I` and its factorisation
/// made ahead of the loop, until `t >= 3`; a sample is finished once `e > 1/2`, as in `factor_stepping`.
fn table_stepping(n: i64, solve: bool) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let entries: Vec<u32> = step_table(n as usize, solve)
        .iter()
        .map(|v| make(c, "Const", "f64", &[], &format!("(('literal', {v:?}),)")))
        .collect();
    let table = typed(c, "vec", &entries, &format!("({n}, {n})"));
    let factor = solve.then(|| typed(c, "lu", &[table], ""));
    let value = steps_until_three(c, (n, None), |scaled, _| match factor {
        Some(f) => typed(c, "lu_solve", &[f, scaled], ""),
        None => typed(c, "mv", &[table, scaled], ""),
    });
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ];
    let mut f = fixture(
        c,
        vec![assign(c, "x", value, &line), done],
        "Float64",
        slots,
    );
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}

/// The tables a step reads: of 25 and of 64 entries (products), and `4 I` of 64 entries under a solve.
const STEPPED_TABLES: [(i64, bool); 3] = [(5, false), (8, false), (8, true)];

/// Oracle: three steps of `T x` over small integers, or of `x / 4`, exact; the table the head declares is declared again in
/// the step that reads it, on both writers.
#[test]
fn a_step_reading_a_value_made_from_a_constant_table_gives_the_values_of_each_sample_on_both_writers(
) {
    let (samples, (base, count)) = FACTOR_SAMPLES;
    for (n, solve) in STEPPED_TABLES {
        let n_ = n as usize;
        let x0: Vec<f64> = (0..n_ * samples)
            .map(|e| ((e * 5 + 3) % 7) as f64 - 3.0)
            .collect();
        let planes = vec![
            ("A", false, vec![0.0; n_ * n_ * samples]),
            ("x", false, x0.clone()),
            ("e", false, vec![0.0; samples]),
            ("done", false, vec![0.0; samples]),
            ("finished_count", true, vec![0.0; samples]),
        ];
        let f = table_stepping(n, solve);
        let test = format!("table_step_{n}_{solve}");
        let host = run(&test, &f, &host_driver(&planes, samples, (base, count)));
        let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("{n} {solve}, device: {}", why.reason));
        let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
        let driver = device_driver_with(&planes, (&[], &["e", "done"]), samples, (base, count));
        let device = build_and_run(&format!("{test}_device"), &text, &driver, &[]);
        let table = step_table(n_, solve);
        let mut want = x0.clone();
        for s in base..base + count {
            let mut x: Vec<f64> = (0..n_).map(|k| x0[k * samples + s]).collect();
            for _ in 0..3 {
                x = (0..n_)
                    .map(|r| match solve {
                        true => x[r] / 4.0,
                        false => (0..n_).map(|k| table[r * n_ + k] * x[k]).sum(),
                    })
                    .collect();
            }
            for k in 0..n_ {
                want[k * samples + s] = x[k];
            }
        }
        let start = n_ * n_ * samples;
        for (got, writer) in [(&host, "host"), (&device, "device")] {
            assert_eq!(
                got[start..start + n_ * samples].to_vec(),
                want,
                "{n} {solve} {writer}"
            );
        }
    }
}

/// `x = lstsq(J, r)` over the per-sample input `J` of `rows x cols` and `r` of `rows`, stored into `x` of `cols`.
fn least_squares(rows: i64, cols: i64) -> Fixture {
    let c = kinds();
    let leaf = |name: &str, wire, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {wire}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (j, r) = (leaf("J", 0, &[rows, cols]), leaf("r", 1, &[rows]));
    let x = shaped(c, "Op", "f64", &[cols], &[j, r], "(('kind', 'lstsq'),)");
    let slots = vec![
        wide(Role::PlaneIn, "J", 0, &[rows, cols]),
        wide(Role::PlaneIn, "r", 1, &[rows]),
        wide(Role::Mutable, "x", 2, &[cols]),
    ];
    let mut f = fixture(c, vec![assign(c, "x", x, &[cols])], "Float64", slots);
    // the largest order the library factors in a thread, as the backends state it
    f.unit.build.linalg_max_dim = Some(32);
    f.unit.build.form.rolled_fold_min = 16;
    f
}

/// The planes of `least_squares(rows, cols)` over two samples, component-major, and the exact solution of each sample. Column
/// `k` of `J` is `3 d` at row `k` and, for the first `rows - cols` columns, `4 d` at row `cols + k` (`d` a power of two by
/// sample and column), so `J^T J` is diagonal with the squares `25 d^2` and `9 d^2` and every step of the normal equations is
/// exact; `r` is `3 m` and `4 m` in the same rows, so `x_k = m_k / d_k`.
fn least_squares_planes(rows: usize, cols: usize) -> (Vec<Plane>, Vec<f64>) {
    let samples = 2;
    let (mut j, mut r, mut x) = (
        vec![0.0; rows * cols * samples],
        vec![0.0; rows * samples],
        vec![0.0; cols * samples],
    );
    for s in 0..samples {
        for k in 0..cols {
            let d = f64::from(1u32 << ((k + s) % 4));
            let m = ((k * 3 + s) % 7) as f64 - 3.0;
            j[(k * cols + k) * samples + s] = 3.0 * d;
            r[k * samples + s] = 3.0 * m;
            if k < rows - cols {
                j[((cols + k) * cols + k) * samples + s] = 4.0 * d;
                r[(cols + k) * samples + s] = 4.0 * m;
            }
            x[k * samples + s] = m / d;
        }
    }
    let planes = vec![
        ("J", false, j),
        ("r", false, r),
        ("x", false, vec![0.0; cols * samples]),
    ];
    (planes, x)
}

/// Oracle: the exact solution of `least_squares_planes`. Both writers give it at an input the thread keeps (6 x 4) and at one
/// it reads in place (10 x 8), where an operand read by value once bound an expression to a dead copy of the input.
#[test]
fn a_least_squares_solve_of_an_input_read_in_place_gives_the_solution_of_each_sample_on_both_writers(
) {
    for (rows, cols) in [(6usize, 4usize), (10, 8)] {
        let (planes, want) = least_squares_planes(rows, cols);
        let test = format!("least_squares_{rows}x{cols}");
        for got in both_writers(&test, &least_squares(rows as i64, cols as i64), &planes) {
            let start = rows * cols * 2 + rows * 2;
            assert_eq!(got[start..].to_vec(), want, "{rows} x {cols}");
        }
    }
}

/// `X = S S` with `S = select(T, A, B)` and `T` the constant lower triangle of `n x n` truths: the select is read by two
/// operands of the product, so it is an item of its own made by one expression, whose condition is the table of truths.
fn truth_select_in_product(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let entries: Vec<u32> = (0..n * n)
        .map(|k| {
            let truth = if k % n <= k / n { "True" } else { "False" };
            make(c, "Const", "bool", &[], &format!("(('literal', {truth}),)"))
        })
        .collect();
    let lower = typed(c, "vec", &entries, &format!("({n}, {n})"));
    let chosen = shaped(c, "Select", "f64", &sq, &[lower, a, b], "()");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
    ];
    let mut f = fixture(
        c,
        vec![assign(c, "X", typed(c, "mm", &[chosen, chosen], ""), &sq)],
        "Float64",
        slots,
    );
    // the build's own threshold: a table of more than 16 truths, in a value of at most 64 the thread keeps
    f.unit.build.form.rolled_fold_min = 16;
    f
}

/// The sizes of the truth-table select: 25 truths in a value the thread keeps, and 64 at the thread's limit.
const TRUTH_SELECTS: [i64; 2] = [5, 8];

/// Oracle: the product over small integers, exact. A truth table a select reads inside an expression is an item of truths,
/// which the select takes whole, on both writers.
#[test]
fn a_select_inside_an_expression_takes_its_truth_table_whole_and_gives_the_values_of_each_sample() {
    for n in TRUTH_SELECTS.map(|n| n as usize) {
        let samples = 2;
        let (a, b) = (small(n * n * samples, 3), small(n * n * samples, 5));
        let planes = [
            ("A", false, a.clone()),
            ("B", false, b.clone()),
            ("X", false, vec![0.0; n * n * samples]),
        ];
        let chosen = |r: usize, j: usize, s: usize| {
            component(if j <= r { &a } else { &b }, (r, j, s), n, samples)
        };
        let mut want = vec![0.0; n * n * samples];
        for s in 0..samples {
            for r in 0..n {
                for col in 0..n {
                    want[(r * n + col) * samples + s] =
                        (0..n).map(|j| chosen(r, j, s) * chosen(j, col, s)).sum();
                }
            }
        }
        let test = format!("truth_select_product_{n}");
        for got in both_writers(&test, &truth_select_in_product(n as i64), &planes) {
            assert_eq!(got[2 * n * n * samples..].to_vec(), want, "n = {n}");
        }
    }
}

/// A value an operand reads by value under an expression three stores read, so the writer binds the expression for later
/// lines: `outer(w, d)` with `w` a ray's four values, a vector of four reads or a splat, and `select(s > 0, L, B)` with `L`
/// a lookup leaf of `3 x 3`, and the predicated `dispatch(s, B, L)`, whose chain of selects reads `L` the same way (the driver's `s` of 3 takes the
/// last case, so the run reads `L`).
#[derive(Debug, Clone, Copy)]
enum ByValue {
    Ray,
    Vec,
    Splat,
    LookupSelect,
    LookupDispatch,
}

const BY_VALUE: [ByValue; 5] = [
    ByValue::Ray,
    ByValue::Vec,
    ByValue::Splat,
    ByValue::LookupSelect,
    ByValue::LookupDispatch,
];

/// The fixture of `form`, its slots consecutive: `o`, `d`, `s`, then `L` and `B` for the select, then the stores `X`, `Y`,
/// `Z`; built at the fold threshold of 16, so that each value stays one expression.
fn by_value_operand(form: ByValue) -> Fixture {
    let c = kinds();
    let read = |role: &str, name: &str, index: i64, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (o, d, s) = (
        read("plane_in", "o", 0, &[3]),
        read("plane_in", "d", 1, &[3]),
        read("plane_in", "s", 2, &[]),
    );
    let (value, shape): (u32, Vec<i64>) = match form {
        ByValue::Ray => (
            typed(
                c,
                "outer",
                &[typed(c, "ray_sphere", &[o, d, o, s, s], ""), d],
                "",
            ),
            vec![4, 3],
        ),
        ByValue::Vec => (
            typed(c, "outer", &[typed(c, "vec", &[s, s, s, s], ""), d], ""),
            vec![4, 3],
        ),
        ByValue::Splat => {
            let splat = shaped(
                c,
                "Op",
                "f64",
                &[4],
                &[s],
                "(('kind', 'splat'), ('literal', (4,)))",
            );
            (typed(c, "outer", &[splat, d], ""), vec![4, 3])
        }
        ByValue::LookupSelect => {
            let (lut, b) = (
                read("lookup", "L", 3, &[3, 3]),
                read("plane_in", "B", 4, &[3, 3]),
            );
            let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
            let cond = typed(c, "gt", &[s, zero], "");
            (
                shaped(c, "Select", "f64", &[3, 3], &[cond, lut, b], "()"),
                vec![3, 3],
            )
        }
        ByValue::LookupDispatch => {
            let (lut, b) = (
                read("lookup", "L", 3, &[3, 3]),
                read("plane_in", "B", 4, &[3, 3]),
            );
            let key = make(
                c,
                "Op",
                "i32",
                &[s],
                "(('kind', 'cast'), ('literal', None))",
            );
            (
                shaped(
                    c,
                    "PredicatedDispatch",
                    "f64",
                    &[3, 3],
                    &[key, lut, b],
                    "()",
                ),
                vec![3, 3],
            )
        }
    };
    let mut slots = vec![
        wide(Role::PlaneIn, "o", 0, &[3]),
        wide(Role::PlaneIn, "d", 1, &[3]),
        slot(Role::PlaneIn, "s", Dtype::F64, 2),
    ];
    if let ByValue::LookupSelect | ByValue::LookupDispatch = form {
        slots.push(wide(Role::Lookup, "L", 3, &[3, 3]));
        slots.push(wide(Role::PlaneIn, "B", 4, &[3, 3]));
    }
    let mut sinks = vec![];
    for name in ["X", "Y", "Z"] {
        slots.push(wide(Role::Mutable, name, slots.len() as i64, &shape));
        sinks.push(assign(c, name, value, &shape));
    }
    let mut f = fixture(c, sinks, "Float64", slots);
    f.unit.build.form.rolled_fold_min = 16;
    f
}

/// A least-squares solve past the largest size one sample factors in its own thread, in a step, is refused by its size and
/// what to do, in the user's words and with none of the writer's, with the single step refused alike.
#[test]
fn a_least_squares_solve_in_a_step_past_what_one_thread_factors_is_refused_naming_its_size() {
    for text in texts(&lstsq_stepping(48, 40, (false, false))) {
        let why = text
            .expect_err("a 48 x 40 solve is not written inside a thread")
            .reason;
        assert!(
            why.contains(
                "least-squares solve or QR over a 48 x 40 matrix cannot be read by a step"
            ),
            "{why}"
        );
        assert!(why.contains("solve it before the steps"), "{why}");
        for word in ["not in this build", "team stage", "thread"] {
            assert!(!why.contains(word), "{why}");
        }
    }
}

/// The orders of a factorisation the thread keeps that a step reads: at the fold threshold (16 elements), one past it, and
/// up to the thread's limit (64), where the head fills the product the factorisation is made of by a call of its own.
const THREAD_FACTOR_ORDERS: [i64; 4] = [4, 5, 6, 8];

/// The solution of `m y = x` by Gaussian elimination with partial pivoting, `m` row-major of order `n`.
fn dense_solve(mut m: Vec<f64>, n: usize, mut x: Vec<f64>) -> Vec<f64> {
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&a, &b| m[a * n + col].abs().total_cmp(&m[b * n + col].abs()))
            .unwrap();
        for k in 0..n {
            m.swap(col * n + k, pivot * n + k);
        }
        x.swap(col, pivot);
        for row in col + 1..n {
            let ratio = m[row * n + col] / m[col * n + col];
            for k in col..n {
                m[row * n + k] -= ratio * m[col * n + k];
            }
            x[row] -= ratio * x[col];
        }
    }
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| m[row * n + k] * x[k]).sum();
        x[row] = (x[row] - tail) / m[row * n + row];
    }
    x
}

/// Oracle: three solves against `A A^T + 4 I` per sample, in `f64`; the Cholesky factorisation of the product, made in several
/// lines ahead of the loop, is read by each step, on both writers.
#[test]
fn a_factorisation_of_a_product_made_in_several_lines_gives_the_values_of_each_sample_on_both_writers(
) {
    let (samples, (base, count)) = FACTOR_SAMPLES;
    for n in GRAM_ORDERS {
        let n_ = n as usize;
        let (mut planes, _) = factor_planes(Factor::Chol, n_, 0.0);
        planes.truncate(5);
        let f = gram_factor_stepping(n);
        let test = format!("gram_factor_{n}");
        let host = run(
            &test,
            &f,
            &host_driver_with(&planes, &[], samples, (base, count)),
        );
        let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("{n}, device: {}", why.reason));
        let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
        let driver = device_driver_with(&planes, (&[], &["e", "done"]), samples, (base, count));
        let device = build_and_run(&format!("{test}_device"), &text, &driver, &[]);
        let mut want = planes[1].2.clone();
        for s in base..base + count {
            let a: Vec<f64> = (0..n_ * n_).map(|k| planes[0].2[k * samples + s]).collect();
            let mut m = vec![0.0; n_ * n_];
            for (r, c) in (0..n_).flat_map(|r| (0..n_).map(move |c| (r, c))) {
                let dot: f64 = (0..n_).map(|k| a[r * n_ + k] * a[c * n_ + k]).sum();
                m[r * n_ + c] = dot + if r == c { 4.0 } else { 0.0 };
            }
            let mut x: Vec<f64> = (0..n_).map(|k| want[k * samples + s]).collect();
            for _ in 0..3 {
                x = dense_solve(m.clone(), n_, x);
            }
            for k in 0..n_ {
                want[k * samples + s] = x[k];
            }
        }
        let start = n_ * n_ * samples;
        for (got, writer) in [(&host, "host"), (&device, "device")] {
            let got = &got[start..start + n_ * samples];
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                    "{n} {writer} {k}: {g} against {w}"
                );
            }
        }
    }
}

/// Oracle: three steps of `factor_step` per sample by exact integer arithmetic, as for the held factorisations; the
/// factorisation the thread keeps is made again in each step from the input, on both writers.
#[test]
fn a_factorisation_the_thread_keeps_made_of_a_product_gives_the_values_of_each_sample_on_both_writers(
) {
    let (samples, (base, count)) = FACTOR_SAMPLES;
    for kind in [
        Factor::Lu,
        Factor::Chol,
        Factor::CholFrom,
        Factor::EighValues,
        Factor::Eigh,
    ] {
        for n in THREAD_FACTOR_ORDERS {
            let n_ = n as usize;
            let (mut planes, ints) = factor_planes(kind, n_, 0.0);
            planes.truncate(5);
            let f = thread_factor_stepping(kind, n);
            let test = format!("thread_factor_{kind:?}_{n}");
            let host = run(
                &test,
                &f,
                &host_driver_with(&planes, &[], samples, (base, count)),
            );
            let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
                .unwrap_or_else(|why| panic!("{kind:?} {n}, device: {}", why.reason));
            let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
            let driver = device_driver_with(&planes, (&[], &["e", "done"]), samples, (base, count));
            let device = build_and_run(&format!("{test}_device"), &text, &driver, &[]);
            let _ = &ints;
            let mut want = planes[1].2.clone();
            for s in base..base + count {
                let m = factor_matrix(kind, n_, s);
                let mut x: Vec<f64> = (0..n_).map(|k| want[k * samples + s]).collect();
                for _ in 0..3 {
                    x = factor_step(kind, &m, n_, &x);
                }
                for k in 0..n_ {
                    want[k * samples + s] = x[k];
                }
            }
            let start = n_ * n_ * samples;
            for (got, writer) in [(&host, "host"), (&device, "device")] {
                assert_eq!(
                    got[start..start + n_ * samples].to_vec(),
                    want,
                    "{kind:?} {n} {writer}"
                );
            }
        }
    }
}

/// The order of the matrices of the scratch rows: past the thread's limit of 64 elements, and small enough to multiply out by
/// hand over two samples.
const SCRATCH: usize = 10;

/// The fold threshold the front end sends.
const FRONT_END_FOLD: i64 = 16;

/// A unit of the scratch rows: the input vectors `a` and `b`, the input matrices `pk` and `pj`, and the mutable matrix `m`
/// (slots 0 to 4), the outputs by name (slots after them, `m` being its own slot), and the planes the door's held plan makes.
struct Scratch {
    /// The unit of the host's plan.
    f: Fixture,
    /// The unit of the device's plan, whose held planes are element-major, and the planes it makes.
    device: Fixture,
    device_planes: Vec<(String, usize)>,
    /// The sinks before the held plan, in which a value that the plan places answers HELD.
    before: Vec<u32>,
    /// The values the row names, by position.
    values: Vec<u32>,
    outputs: Vec<&'static str>,
    /// The team planes the sinks store into, each of `SCRATCH * SCRATCH` elements a sample.
    teams: Vec<&'static str>,
    planes: Vec<(String, usize)>,
}

/// A sink of a scratch unit: a store of the value into the plane of that name, or into the sample's slice of a team plane.
enum Store {
    Plane(&'static str, u32),
    Team(&'static str, u32),
}

/// The class the door gives `node` under `sinks`.
fn door_class(c: RxCtxPtr, sinks: &[u32], node: u32) -> i32 {
    let mut found = -1;
    // SAFETY: the sinks and the node are live handles of the context and `found` is valid for one write.
    let status = unsafe {
        raptor_door::decl::rw_held_class(
            c.raw(),
            sinks.as_ptr(),
            sinks.len(),
            &host_stage(),
            node,
            &mut found,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    found
}

/// The inputs of a scratch unit: `a`, `b`, `pk`, `pj`, `m` and the team plane `tm0_k`'s read.
type Inputs = [u32; 6];

/// The scratch unit whose sinks `build` makes from the inputs: each is a store `(name, value)` into the plane `name`, and the
/// values the row names. Each writer's unit is built in a context of its own and planned for its own stage.
fn scratch(build: impl Fn(RxCtxPtr, Inputs) -> (Vec<Store>, Vec<u32>)) -> Scratch {
    let (host, device) = (
        scratch_planned(&build, &host_stage()),
        scratch_planned(&build, &device_stage()),
    );
    Scratch {
        f: host.f,
        device: device.f,
        device_planes: device.planes,
        before: host.before,
        values: host.values,
        outputs: host.outputs,
        teams: host.teams,
        planes: host.planes,
    }
}

/// A scratch unit planned for one stage.
struct Planned {
    f: Fixture,
    before: Vec<u32>,
    values: Vec<u32>,
    outputs: Vec<&'static str>,
    teams: Vec<&'static str>,
    planes: Vec<(String, usize)>,
}

/// The scratch unit of `build` in a new context, planned for `stage`.
fn scratch_planned(
    build: &impl Fn(RxCtxPtr, Inputs) -> (Vec<Store>, Vec<u32>),
    stage: &raptor_door::decl::rw_held_stage,
) -> Planned {
    let (c, n) = (kinds(), SCRATCH as i64);
    let (line, sq) = ([n], [n, n]);
    let inputs = [
        plane_of(c, "a", 0, &line),
        plane_of(c, "b", 1, &line),
        plane_of(c, "pk", 2, &sq),
        plane_of(c, "pj", 3, &sq),
        square_of(c, "mutable", "m", 4, n),
        team_read_of(c, "tm0_k", &sq),
    ];
    let (stores, values) = build(c, inputs);
    let mut slots = vec![
        wide(Role::PlaneIn, "a", 0, &line),
        wide(Role::PlaneIn, "b", 1, &line),
        wide(Role::PlaneIn, "pk", 2, &sq),
        wide(Role::PlaneIn, "pj", 3, &sq),
        wide(Role::Mutable, "m", 4, &sq),
        held_slot("tm0_k", 5, n * n),
    ];
    let (mut outputs, mut teams, mut before) = (vec![], vec![], vec![]);
    for store in &stores {
        match *store {
            Store::Plane(name, value) => {
                let shape = safe::ttype_of(c, value).unwrap().shape;
                before.push(assign(c, name, value, &shape));
                if name != "m" && !outputs.contains(&name) {
                    slots.push(wide(Role::Mutable, name, slots.len() as i64, &sq));
                    outputs.push(name);
                }
            }
            Store::Team(name, value) => {
                let index = make(c, "SampleIndex", "i64", &[], "()");
                let fields = format!("(('role', 'plane_out'), ('name', '{name}'))");
                before.push(make(c, "TeamStore", "f64", &[value, index], &fields));
                slots.push(wide(Role::PlaneOut, name, slots.len() as i64, &[n * n]));
                teams.push(name);
            }
        }
    }
    let (made, planes) = door_plan(c, &before, stage);
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    f.unit.build.form.rolled_fold_min = FRONT_END_FOLD;
    Planned {
        f,
        before,
        values,
        outputs,
        teams,
        planes,
    }
}

/// The read of the sample's own slice of the team plane `name`, a value of `shape`.
fn team_read_of(c: RxCtxPtr, name: &str, shape: &[i64]) -> u32 {
    let fields = format!("(('kind', 'vocab_read'), ('role', 'lookup'), ('name', '{name}'), ('quantity', None), ('wire_index', 5), ('sorted', False))");
    let plane = make(c, "Leaf", "f64", &[], &fields);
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

/// The planes of the scratch rows over two samples: small integers, so every product is exact; the team plane holds one slice
/// a sample.
fn scratch_data() -> [Vec<f64>; 6] {
    let (vector, matrix) = (SCRATCH * 2, SCRATCH * SCRATCH * 2);
    [
        small(vector, 3),
        small(vector, 5),
        small(matrix, 4),
        small(matrix, 6),
        small(matrix, 2),
        small(matrix, 7),
    ]
}

/// The planes of the host or device run of `s` over `data`, in slot order, and the offset of each output among the printed values.
fn scratch_planes(
    s: &Scratch,
    data: &[Vec<f64>; 6],
    held: &[(String, usize)],
) -> Vec<(String, bool, Vec<f64>)> {
    let size = SCRATCH * SCRATCH * 2;
    let mut planes: Vec<(String, bool, Vec<f64>)> = ["a", "b", "pk", "pj", "m", "tm0_k"]
        .into_iter()
        .zip(data)
        .map(|(name, values)| (name.to_string(), name == "tm0_k", values.clone()))
        .collect();
    planes.extend(
        s.outputs
            .iter()
            .map(|name| (name.to_string(), false, vec![0.0; size])),
    );
    planes.extend(
        s.teams
            .iter()
            .map(|name| (name.to_string(), false, vec![0.0; size])),
    );
    planes.extend(
        held.iter()
            .map(|(name, size)| (name.clone(), true, vec![0.0; 2 * size])),
    );
    planes
}

/// The planes of a run as the drivers take them, their names borrowed.
fn lent(planes: &[(String, bool, Vec<f64>)]) -> Vec<(&str, bool, Vec<f64>)> {
    planes
        .iter()
        .map(|(name, lookup, values)| (name.as_str(), *lookup, values.clone()))
        .collect()
}

/// The matrices each output holds after the run of the host text and of the device text of `s` over `data`, each a row-major
/// matrix per sample in the plane's own order (entry `k` of sample `x` at `k * 2 + x`), as `[host, device]`; `m` is printed
/// too, after the others.
fn scratch_run(test: &str, s: &Scratch, data: &[Vec<f64>; 6]) -> [Vec<(String, Vec<f64>)>; 2] {
    let host_planes = scratch_planes(s, data, &s.planes);
    let device_planes = scratch_planes(s, data, &s.device_planes);
    let host = run(test, &s.f, &plane_driver(&lent(&host_planes), 2));
    let device = render_with::<Device>(
        s.device.ctx,
        s.device.walk,
        s.device.device_json().as_bytes(),
    )
    .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let text = format!("{DEVICE_ON_THE_HOST}{}", device.text);
    let device = build_and_run(
        &format!("{test}_device"),
        &text,
        &device_driver_with(&lent(&device_planes), (&[], &s.teams), 2, (0, 2)),
        &[],
    );
    [(host, &host_planes), (device, &device_planes)].map(|(printed, planes)| {
        let mut at = 0;
        let mut found = vec![];
        for (name, _, values) in planes {
            if name == "m" || s.outputs.contains(&name.as_str()) || s.teams.contains(&name.as_str())
            {
                found.push((name.clone(), printed[at..at + values.len()].to_vec()));
            }
            at += values.len();
        }
        found
    })
}

/// The host's text of the scratch unit of the host's plan and the device's of the device's plan, each with whether it is the
/// device's.
fn scratch_texts(s: &Scratch) -> Vec<(bool, String)> {
    let host = render_with::<Host>(s.f.ctx, s.f.walk, s.f.unit.to_json().as_bytes());
    let device = render_with::<Device>(
        s.device.ctx,
        s.device.walk,
        s.device.device_json().as_bytes(),
    );
    [(false, host), (true, device)]
        .into_iter()
        .map(|(device, text)| {
            (
                device,
                text.unwrap_or_else(|why| panic!("{}", why.reason)).text,
            )
        })
        .collect()
}

/// The matrix the run printed for the plane `name`.
fn printed_matrix<'r>(run: &'r [(String, Vec<f64>)], name: &str) -> &'r [f64] {
    &run.iter().find(|(found, _)| found == name).unwrap().1
}

/// The `n x n` matrix of each sample of `plane`, `(r, c)` in `entry(r, c, s)`, as a plane's own order has it.
fn matrix_plane(entry: impl Fn(usize, usize, usize) -> f64) -> Vec<f64> {
    let n = SCRATCH;
    (0..n * n * 2)
        .map(|e| entry(e / 2 / n, e / 2 % n, e % 2))
        .collect()
}

/// Entry `r` of sample `s` of an input vector.
fn at_vector(v: &[f64], r: usize, s: usize) -> f64 {
    v[r * 2 + s]
}

/// Entry `(r, c)` of sample `s` of an input matrix.
fn at_matrix(m: &[f64], r: usize, c: usize, s: usize) -> f64 {
    component(m, (r, c, s), SCRATCH, 2)
}

/// The text has no held plane of the plan, and exactly `loops` loops over the rows and columns of the `SCRATCH * SCRATCH`
/// elements, each rolled and finding no element by dividing.
fn assert_no_plane_and_loops(s: &Scratch, loops: usize) {
    let end = format!("hawk_lc < {SCRATCH}");
    for (device, text) in scratch_texts(s) {
        assert!(!text.contains("hawk_hd"), "device {device}: {text}");
        let found = lines_with(&text, &end);
        assert_eq!(found.len(), loops, "device {device}: {text}");
        for line in found {
            assert!(!line.contains(" / ") && !line.contains(" % "), "{line}");
        }
        // a team store keeps its loops rolled on the device alone, which marks the outer loop of a nest and not its inner one
        let rolled = match (device, s.teams.is_empty()) {
            (true, _) => loops,
            (false, true) => 2 * loops,
            (false, false) => 0,
        };
        assert_eq!(text.matches("AETHER_NO_UNROLL()").count(), rolled, "{text}");
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
    }
}

/// `bar = ((outer(a, b) + transpose(outer(a, b))) * 0.5) * -1`, stored whole.
fn scratch_symmetrised() -> Scratch {
    scratch(|c, [a, b, ..]| {
        let outer = typed(c, "outer", &[a, b], "");
        let swapped = typed(c, "transpose", &[outer], "");
        let sum = typed(c, "add", &[outer, swapped], "");
        let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
        let minus = make(c, "Const", "f64", &[], "(('literal', -1.0),)");
        let scaled = typed(c, "mul", &[sum, half], "");
        let bar = typed(c, "mul", &[scaled, minus], "");
        (
            vec![Store::Plane("bar", bar)],
            vec![outer, swapped, sum, bar],
        )
    })
}

#[test]
fn a_symmetrised_outer_product_stored_whole_is_one_loop_over_the_destination_and_holds_no_plane() {
    let s = scratch_symmetrised();
    assert!(s.planes.is_empty(), "{:?}", s.planes);
    assert_no_plane_and_loops(&s, 1);
}

#[test]
fn a_symmetrised_outer_product_stored_whole_gives_the_entries_of_each_sample_on_both_writers() {
    let (s, data) = (scratch_symmetrised(), scratch_data());
    let want = matrix_plane(|r, c, x| {
        -0.5 * (at_vector(&data[0], r, x) * at_vector(&data[1], c, x)
            + at_vector(&data[0], c, x) * at_vector(&data[1], r, x))
    });
    for got in scratch_run("symmetrised", &s, &data) {
        assert_eq!(printed_matrix(&got, "bar"), want);
    }
}

/// `bar = outer(a, b) * -1`, stored whole.
fn scratch_scaled_outer() -> Scratch {
    scratch(|c, [a, b, ..]| {
        let outer = typed(c, "outer", &[a, b], "");
        let minus = make(c, "Const", "f64", &[], "(('literal', -1.0),)");
        let bar = typed(c, "mul", &[outer, minus], "");
        (vec![Store::Plane("bar", bar)], vec![outer, bar])
    })
}

#[test]
fn a_scaled_outer_product_stored_whole_is_one_loop_over_the_destination_and_holds_no_plane() {
    let s = scratch_scaled_outer();
    assert!(s.planes.is_empty(), "{:?}", s.planes);
    assert_no_plane_and_loops(&s, 1);
}

#[test]
fn a_scaled_outer_product_stored_whole_gives_the_entries_of_each_sample_on_both_writers() {
    let (s, data) = (scratch_scaled_outer(), scratch_data());
    let want = matrix_plane(|r, c, x| -at_vector(&data[0], r, x) * at_vector(&data[1], c, x));
    for got in scratch_run("scaled_outer", &s, &data) {
        assert_eq!(printed_matrix(&got, "bar"), want);
    }
}

/// `tm0_t = transpose(k)`, the whole value stored into the sample's slice of a team plane.
fn scratch_team_transpose() -> Scratch {
    scratch(|c, [_, _, k, ..]| {
        let swapped = typed(c, "transpose", &[k], "");
        (vec![Store::Team("tm0_t", swapped)], vec![swapped])
    })
}

#[test]
fn a_transpose_stored_into_a_team_plane_is_one_loop_over_the_plane_and_holds_no_plane() {
    let s = scratch_team_transpose();
    assert!(s.planes.is_empty(), "{:?}", s.planes);
    assert_no_plane_and_loops(&s, 1);
    assert_eq!(
        door_class(s.f.ctx, &s.before, s.values[0]),
        RW_HELD_CLASS_STRAIGHT
    );
}

#[test]
fn a_transpose_stored_into_a_team_plane_gives_the_transposed_entries_of_each_sample_on_both_writers(
) {
    let (s, data) = (scratch_team_transpose(), scratch_data());
    let n = SCRATCH;
    let [host, device] = scratch_run("team_transpose", &s, &data);
    // the plane holds the slice of sample `x` whole, entry `e` of it the operand's entry at the swapped index
    let want: Vec<f64> = (0..2 * n * n)
        .map(|e| at_matrix(&data[2], e % n, e / n % n, e / (n * n)))
        .collect();
    for got in [host, device] {
        assert_eq!(printed_matrix(&got, "tm0_t"), want);
    }
}

/// `x = select(k < j, k, splat(0.0))`, stored whole.
fn scratch_select_of_zeros() -> Scratch {
    scratch(|c, [_, _, k, j, _, _]| {
        let below = typed(c, "lt", &[k, j], "");
        let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
        let n = SCRATCH;
        let zeros = shaped(
            c,
            "Op",
            "f64",
            &[n as i64, n as i64],
            &[zero],
            &format!("(('kind', 'splat'), ('literal', ({n}, {n})))"),
        );
        let chosen = shaped(
            c,
            "Select",
            "f64",
            &[n as i64, n as i64],
            &[below, k, zeros],
            "()",
        );
        (vec![Store::Plane("x", chosen)], vec![zeros, chosen])
    })
}

#[test]
fn a_select_whose_other_arm_is_a_splat_of_zero_is_one_loop_and_fills_no_plane_with_zeros() {
    let s = scratch_select_of_zeros();
    assert!(s.planes.is_empty(), "{:?}", s.planes);
    assert_no_plane_and_loops(&s, 1);
    assert_eq!(
        door_class(s.f.ctx, &s.before, s.values[0]),
        RW_HELD_CLASS_AT_READER
    );
}

#[test]
fn a_select_whose_other_arm_is_a_splat_of_zero_gives_the_entries_of_each_sample_on_both_writers() {
    let (s, data) = (scratch_select_of_zeros(), scratch_data());
    let want = matrix_plane(|r, c, x| {
        let k = at_matrix(&data[2], r, c, x);
        if k < at_matrix(&data[3], r, c, x) {
            k
        } else {
            0.0
        }
    });
    for got in scratch_run("select_of_zeros", &s, &data) {
        assert_eq!(printed_matrix(&got, "x"), want);
    }
}

/// `y = k * transpose(j)`, a product that reads the transpose as its view.
fn scratch_product_of_a_transpose() -> Scratch {
    scratch(|c, [_, _, k, j, _, _]| {
        let swapped = typed(c, "transpose", &[j], "");
        let product = typed(c, "mm", &[k, swapped], "");
        (vec![Store::Plane("y", product)], vec![swapped, product])
    })
}

#[test]
fn a_product_reads_the_transpose_of_its_operand_as_a_view_and_no_plane_holds_the_transpose() {
    let s = scratch_product_of_a_transpose();
    assert_eq!(
        door_class(s.f.ctx, &s.before, s.values[0]),
        RW_HELD_CLASS_VIEW
    );
    // the product is held and copied, the transpose is neither
    assert_eq!(s.planes.len(), 1, "{:?}", s.planes);
    for (device, text) in scratch_texts(&s) {
        assert!(
            text.contains("aether::rt::transposed("),
            "device {device}: {text}"
        );
        assert_eq!(text.matches("aether::rt::matMat(").count(), 1, "{text}");
    }
}

#[test]
fn a_product_of_a_transpose_gives_the_entries_of_each_sample_on_both_writers() {
    let (s, data) = (scratch_product_of_a_transpose(), scratch_data());
    let n = SCRATCH;
    let want = matrix_plane(|r, c, x| {
        (0..n)
            .map(|i| at_matrix(&data[2], r, i, x) * at_matrix(&data[3], c, i, x))
            .sum()
    });
    for got in scratch_run("product_of_a_transpose", &s, &data) {
        assert_eq!(printed_matrix(&got, "y"), want);
    }
}

/// `y1 = 2 m`, then `m = k + 1`, then `y2 = 2 m + k`: the doubled `m` has two readers and a store into the plane it reads lies
/// between them.
fn scratch_read_across_a_store() -> Scratch {
    scratch(|c, [_, _, k, _, m, _]| {
        let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
        let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
        let doubled = typed(c, "mul", &[m, two], "");
        let next = typed(c, "add", &[k, one], "");
        let later = typed(c, "add", &[doubled, k], "");
        (
            vec![
                Store::Plane("y1", doubled),
                Store::Plane("m", next),
                Store::Plane("y2", later),
            ],
            vec![doubled],
        )
    })
}

#[test]
fn a_value_with_two_readers_and_a_store_into_its_operand_between_them_is_held_by_the_plan() {
    let s = scratch_read_across_a_store();
    assert_eq!(
        door_class(s.f.ctx, &s.before, s.values[0]),
        RW_HELD_CLASS_HELD
    );
    assert_eq!(s.planes.len(), 1, "{:?}", s.planes);
}

#[test]
fn a_value_read_before_and_after_a_store_into_its_operand_keeps_the_value_from_before_on_both_writers(
) {
    let (s, data) = (scratch_read_across_a_store(), scratch_data());
    let before = |r: usize, c: usize, x: usize| 2.0 * at_matrix(&data[4], r, c, x);
    for got in scratch_run("read_across_a_store", &s, &data) {
        assert_eq!(printed_matrix(&got, "y1"), matrix_plane(before));
        assert_eq!(
            printed_matrix(&got, "m"),
            matrix_plane(|r, c, x| at_matrix(&data[2], r, c, x) + 1.0)
        );
        assert_eq!(
            printed_matrix(&got, "y2"),
            matrix_plane(|r, c, x| before(r, c, x) + at_matrix(&data[2], r, c, x))
        );
    }
}

/// `y1 = sqrt(k)` and `y2 = 2 sqrt(k)`: a square root has two readers and is no kind the core lets a reader recompute.
fn scratch_transcendental_twice() -> Scratch {
    scratch(|c, [_, _, k, ..]| {
        let root = typed(c, "sqrt", &[k], "");
        let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
        let doubled = typed(c, "mul", &[root, two], "");
        (
            vec![Store::Plane("y1", root), Store::Plane("y2", doubled)],
            vec![root],
        )
    })
}

#[test]
fn a_transcendental_with_two_readers_is_held_by_the_plan() {
    let s = scratch_transcendental_twice();
    assert_eq!(
        door_class(s.f.ctx, &s.before, s.values[0]),
        RW_HELD_CLASS_HELD
    );
    assert_eq!(s.planes.len(), 1, "{:?}", s.planes);
}

#[test]
fn a_transcendental_with_two_readers_gives_its_root_to_each_on_both_writers() {
    let (s, mut data) = (scratch_transcendental_twice(), scratch_data());
    // squares, whose roots are exact
    data[2] = data[2].iter().map(|v| v * v).collect();
    let root = |r: usize, c: usize, x: usize| at_matrix(&data[2], r, c, x).sqrt();
    for got in scratch_run("transcendental_twice", &s, &data) {
        assert_eq!(printed_matrix(&got, "y1"), matrix_plane(root));
        assert_eq!(
            printed_matrix(&got, "y2"),
            matrix_plane(|r, c, x| 2.0 * root(r, c, x))
        );
    }
}

/// `Y = dispatch(k, solve(lu(2 A), b), cho_solve(chol(2 A), b))` over the input `A` of `n x n`, the input `b` of `n` and the
/// selector `k` (the input `e` cast to an integer): both cases take the same operand `2 A` of a library call, each in its
/// own scope. With `read_after`, `Z = solve(lu(2 A), b)` follows the dispatch and reads the same operand again outside both
/// cases.
fn factor_in_each_case(n: i64, read_after: bool) -> Fixture {
    let (c, line, sq) = (kinds(), [n], [n, n]);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let key = make(
        c,
        "Op",
        "i32",
        &[e],
        "(('kind', 'cast'), ('literal', None))",
    );
    let (a, b) = (square(c, "A", 0, n), plane_of(c, "b", 1, &line));
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let doubled = typed(c, "mul", &[two, a], "");
    let by_lu = typed(c, "lu_solve", &[typed(c, "lu", &[doubled], ""), b], "");
    let by_chol = typed(c, "cho_solve", &[typed(c, "chol", &[doubled], ""), b], "");
    let chosen = shaped(c, "Dispatch", "f64", &line, &[key, by_lu, by_chol], "()");
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "b", 1, &line),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        wide(Role::Mutable, "Y", 3, &line),
    ];
    let mut stmts = vec![assign(c, "Y", chosen, &line)];
    if read_after {
        let again = typed(c, "lu_solve", &[typed(c, "lu", &[doubled], ""), b], "");
        stmts.push(assign(c, "Z", again, &line));
        slots.push(wide(Role::Mutable, "Z", 4, &line));
    }
    fixture(c, stmts, "Float64", slots)
}

/// Oracle: `A` diagonal with entries twice a square of a power of two, so each solve is exact. A library call's held copy of its
/// operand belongs to the scope that made it: each case holds its own, and a read after the dispatch holds its own again, on
/// both writers.
#[test]
fn a_library_call_in_each_case_holds_its_own_copy_of_its_operand_and_gives_the_values_of_each_sample(
) {
    let (n, samples) = (3usize, 2);
    let mut a = vec![0.0; n * n * samples];
    for s in 0..samples {
        for k in 0..n {
            // twice a square, so that the Cholesky factor of `2 A` is exact too
            a[(k * n + k) * samples + s] =
                2.0 * f64::from(1u32 << (2 * k)) * ((s + 1) * (s + 1)) as f64;
        }
    }
    let b: Vec<f64> = (0..n * samples).map(|e| (e % 5) as f64 - 2.0).collect();
    let want: Vec<f64> = (0..n * samples)
        .map(|e| b[e] / (2.0 * a[((e / samples) * (n + 1)) * samples + e % samples]))
        .collect();
    for read_after in [false, true] {
        // sample 0 takes the first case, sample 1 the second
        let mut planes = vec![
            ("A", false, a.clone()),
            ("b", false, b.clone()),
            ("e", false, vec![0.0, 1.0]),
            ("Y", false, vec![0.0; n * samples]),
        ];
        let mut expected = want.clone();
        if read_after {
            planes.push(("Z", false, vec![0.0; n * samples]));
            expected.extend_from_slice(&want);
        }
        let name = if read_after {
            "factor_in_each_case_and_after"
        } else {
            "factor_in_each_case"
        };
        for got in both_writers_with(
            name,
            &factor_in_each_case(n as i64, read_after),
            &planes,
            &["e"],
        ) {
            let start = n * n * samples + n * samples + samples;
            assert_eq!(got[start..].to_vec(), expected);
        }
    }
}

/// How a step of `matrix_stepping` reads the matrix it carries through an operator expression.
#[derive(Debug, Clone, Copy)]
enum CarriedRead {
    /// `x = xᵀ + x`
    TransposeSum,
    /// `x = xᵀ A + x`
    TransposeProduct,
}

/// `steps="auto"` over a mutable matrix `x` of `n x n` and the input `A` of `n x n`: each step reads `x` through `read`,
/// stores the result into `x`, and the next step reads it again, until `t >= 3`.
fn matrix_stepping(n: i64, read: CarriedRead) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let value = steps_until_three_over(c, (&sq, None), |x, _| {
        let turned = typed(c, "transpose", &[x], "");
        let term = match read {
            CarriedRead::TransposeSum => turned,
            CarriedRead::TransposeProduct => typed(c, "mm", &[turned, a], ""),
        };
        typed(c, "add", &[term, x], "")
    });
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &sq),
    ];
    fixture(c, vec![assign(c, "x", value, &sq)], "Float64", slots)
}

/// Oracle: the three steps on integers in plain arithmetic, exact in `f64`, per sample. A step that stores into the matrix it
/// reads through an operator expression reads the stored value in the next step, on both writers, past the fold threshold
/// of 4 elements. A product over a carry of 81 elements needs the carry's own planes, which the plan gives a
/// carried matrix that wide (`carried`).
#[test]
fn a_step_that_reads_its_matrix_through_an_operator_and_stores_into_it_reads_the_stored_value_in_the_next_step(
) {
    let samples = 2usize;
    for read in [CarriedRead::TransposeSum, CarriedRead::TransposeProduct] {
        let orders: &[usize] = match read {
            CarriedRead::TransposeSum => &[3, 5, 9],
            CarriedRead::TransposeProduct => &[3, 5],
        };
        for &n in orders {
            let a: Vec<f64> = (0..n * n * samples)
                .map(|e| (e % 3 == 0) as u8 as f64)
                .collect();
            let x0: Vec<f64> = (0..n * n * samples)
                .map(|e| ((e * 7) % 5 == 1) as u8 as f64)
                .collect();
            let at = |v: &[f64], r: usize, k: usize, s: usize| v[(r * n + k) * samples + s];
            let mut want = x0.clone();
            for _ in 0..3 {
                let mut next = vec![0.0; want.len()];
                for s in 0..samples {
                    for r in 0..n {
                        for k in 0..n {
                            let term = match read {
                                CarriedRead::TransposeSum => at(&want, k, r, s),
                                CarriedRead::TransposeProduct => {
                                    (0..n).map(|m| at(&want, m, r, s) * at(&a, m, k, s)).sum()
                                }
                            };
                            next[(r * n + k) * samples + s] = term + at(&want, r, k, s);
                        }
                    }
                }
                want = next;
            }
            let planes = [("A", false, a.clone()), ("x", false, x0)];
            let test = format!("matrix_stepping_{read:?}_{n}");
            for got in both_writers_with(&test, &matrix_stepping(n as i64, read), &planes, &[]) {
                assert_eq!(got[n * n * samples..].to_vec(), want, "{read:?}, n = {n}");
            }
        }
    }
}

/// `X = select(s > 0, (T + Tᵀ) 0.5, A + B)` with `T = A B` over the inputs `A`, `B` of `n x n` and `s`, built at the fold
/// threshold of 16; a product past the thread's limit of 64 elements is placed in `hd0`, as the plan places it.
fn symmetric_select_store(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 's'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let s = shaped(c, "Leaf", "f64", &[], &[], fields);
    let mut t = typed(c, "mm", &[a, b], "");
    if n * n > 64 {
        t = held(c, t, "hd0", &sq);
    }
    let (half, zero) = (
        make(c, "Const", "f64", &[], "(('literal', 0.5),)"),
        make(c, "Const", "f64", &[], "(('literal', 0.0),)"),
    );
    let both = typed(c, "add", &[t, typed(c, "transpose", &[t], "")], "");
    let symmetric = typed(c, "mul", &[both, half], "");
    let cond = typed(c, "gt", &[s, zero], "");
    let other = typed(c, "add", &[a, b], "");
    let value = shaped(c, "Select", "f64", &sq, &[cond, symmetric, other], "()");
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        slot(Role::PlaneIn, "s", Dtype::F64, 2),
        wide(Role::Mutable, "X", 3, &sq),
    ];
    if n * n > 64 {
        slots.push(held_slot("hd0", 4, n * n));
    }
    let mut f = fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots);
    f.unit.build.form.rolled_fold_min = 16;
    f
}

/// Oracle: the product and the select in plain arithmetic on integers, exact in `f64`. A select over a value of the thread
/// (at most 64 elements) is the library's one fused select; past the thread's limit the store is written by element and
/// reads the item a library call fills where it lies, its transpose at the swapped index, never a copy of either.
#[test]
fn a_select_over_a_value_of_the_thread_is_one_fused_select_and_past_it_reads_the_product_in_place_and_gives_the_values_of_each_sample(
) {
    let samples = 2usize;
    for n in [5usize, 8, 9] {
        let f = symmetric_select_store(n as i64);
        for (device, text) in written_by_writer(&f) {
            let label = format!("n = {n}, device {device}");
            if n * n <= 64 {
                assert_eq!(
                    lines_with(&text, "for (std::int32_t hawk_l"),
                    Vec::<&str>::new(),
                    "{label}"
                );
                // the whole value stored at once, its select over the product's item and its transpose kept as references
                assert_eq!(lines_with(&text, "mut_X[i] = ").len(), 1, "{label}");
                assert_eq!(
                    lines_with(&text, &format!("const aether::Item<Real, {n}, {n}> ")),
                    Vec::<&str>::new(),
                    "{label}"
                );
            }
            if n * n > 64 {
                // the transpose read at the swapped index of the product's own slice
                assert_eq!(
                    lines_with(&text, &format!("hawk_lc * {n} + hawk_lr")).len(),
                    1,
                    "{label}"
                );
            }
            let copies: Vec<&str> = text
                .lines()
                .filter(|line| line.contains("const aether::Item<") && line.contains(" = hawk_la0"))
                .collect();
            assert_eq!(copies, Vec::<&str>::new(), "{label}");
        }
        let a: Vec<f64> = (0..n * n * samples).map(|e| (e % 5) as f64 - 2.0).collect();
        let b: Vec<f64> = (0..n * n * samples).map(|e| (e % 3) as f64).collect();
        let at = |v: &[f64], r: usize, k: usize, s: usize| v[(r * n + k) * samples + s];
        let product = |r: usize, k: usize, s: usize| -> f64 {
            (0..n).map(|m| at(&a, r, m, s) * at(&b, m, k, s)).sum()
        };
        // sample 0 takes the symmetric part, sample 1 the sum
        let selector = [1.0, -1.0];
        let mut want = vec![0.0; n * n * samples];
        for s in 0..samples {
            for r in 0..n {
                for k in 0..n {
                    want[(r * n + k) * samples + s] = if selector[s] > 0.0 {
                        (product(r, k, s) + product(k, r, s)) * 0.5
                    } else {
                        at(&a, r, k, s) + at(&b, r, k, s)
                    };
                }
            }
        }
        let mut planes = vec![
            ("A", false, a.clone()),
            ("B", false, b.clone()),
            ("s", false, selector.to_vec()),
            ("X", false, vec![0.0; n * n * samples]),
        ];
        if n * n > 64 {
            planes.push(("hd0", true, vec![0.0; n * n * samples]));
        }
        let test = format!("symmetric_select_store_{n}");
        let start = 2 * n * n * samples + samples;
        for got in both_writers_with(&test, &f, &planes, &["s"]) {
            assert_eq!(
                got[start..start + n * n * samples].to_vec(),
                want,
                "n = {n}"
            );
        }
    }
}

#[test]
fn a_team_store_of_a_vector_keeps_its_loop_rolled_on_the_device_and_leaves_the_host_loop_alone() {
    let s = scratch(|_, [a, ..]| (vec![Store::Team("tm0_v", a)], vec![a]));
    for (device, text) in scratch_texts(&s) {
        let loops = lines_with(
            &text,
            &format!("hawk_lk < {SCRATCH}; ++hawk_lk) wout_tm0_v"),
        );
        assert_eq!(loops.len(), 1, "device {device}: {text}");
        let marks = text.matches("AETHER_NO_UNROLL()").count();
        assert_eq!(marks, usize::from(device), "device {device}: {text}");
    }
}

/// A product in a step that reads the held matrix of `stepping` at the fold threshold of 16 takes the item a loop body made of
/// its vector where it lies: the step's library call copies neither of its operands.
#[test]
fn a_product_in_a_step_reads_the_item_its_body_made_where_it_lies() {
    let mut f = stepping(16, true);
    f.unit.build.form.rolled_fold_min = 16;
    for (device, text) in written_by_writer(&f) {
        assert_eq!(
            lines_with(&text, "const aether::Item<Real, 16> hawk_it"),
            Vec::<&str>::new(),
            "device {device}"
        );
    }
}

extern "C" {
    fn rx_rule_vjp(
        ctx: *mut rx_ctx,
        table: *const std::ffi::c_char,
        kind: *const std::ffi::c_char,
        node: u32,
        cot: u32,
        buf: *mut u32,
        cap: usize,
        n: *mut usize,
    ) -> i32;
    fn rx_rule_jvp(
        ctx: *mut rx_ctx,
        table: *const std::ffi::c_char,
        kind: *const std::ffi::c_char,
        node: u32,
        tangent_of: *const u32,
        tangent: *const u32,
        count: usize,
        buf: *mut u32,
        cap: usize,
        n: *mut usize,
    ) -> i32;
}

/// The nodes the library's derivative program of `kind` gives for `node`: with `cot`, the reverse's (operand, adjoint)
/// pairs flattened; with `tangent`, the forward's one tangent, given the (operand, tangent) pairs.
fn derivative(
    c: RxCtxPtr,
    kind: &str,
    node: u32,
    (cot, tangent): (Option<u32>, &[(u32, u32)]),
) -> Vec<u32> {
    let (table, kind) = (
        std::ffi::CString::new("linalg").unwrap(),
        std::ffi::CString::new(kind).unwrap(),
    );
    let (mut buf, mut n) = (vec![0u32; 16], 0usize);
    let (of, by): (Vec<u32>, Vec<u32>) = tangent.iter().copied().unzip();
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        match cot {
            Some(cot) => rx_rule_vjp(
                c.raw(),
                table.as_ptr(),
                kind.as_ptr(),
                node,
                cot,
                buf.as_mut_ptr(),
                16,
                &mut n,
            ),
            None => rx_rule_jvp(
                c.raw(),
                table.as_ptr(),
                kind.as_ptr(),
                node,
                of.as_ptr(),
                by.as_ptr(),
                of.len(),
                buf.as_mut_ptr(),
                16,
                &mut n,
            ),
        }
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    buf.truncate(n);
    buf
}

/// `X` the derivative of `L = chol(A).L` over the input `A` of `n x n`, the input `G` of `n x n` its seed, as the front end
/// derives it from the library's programs: with `reverse`, the adjoint of `A` for the adjoint `G` of `L`; else the tangent
/// of `L` for the tangent `G` of `A`. The held plan of the door places what it holds.
fn cholesky_derivative(n: i64, reverse: bool) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, g) = (square(c, "A", 0, n), square(c, "G", 1, n));
    let factor = typed(c, "chol", &[a], "");
    let lower = typed(c, "chol_factor", &[factor], "");
    let value = if reverse {
        let to_factor = derivative(c, "chol_factor", lower, (Some(g), &[]));
        let to_input = derivative(c, "chol", factor, (Some(to_factor[1]), &[]));
        to_input[1]
    } else {
        let of_factor = derivative(c, "chol", factor, (None, &[(a, g)]))[0];
        derivative(c, "chol_factor", lower, (None, &[(factor, of_factor)]))[0]
    };
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "G", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
    ];
    let (made, planes) = door_plan(c, &[assign(c, "X", value, &sq)], &host_stage());
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    fixture(c, made, "Float64", slots)
}

/// The orders of the Cholesky derivatives `every_held_fixture` builds and runs: below, at and past the thread's limit, and
/// the largest a sample factors in its own thread.
const CHOLESKY_DERIVATIVE_ORDERS: [i64; 5] = [5, 8, 9, 16, 24];

/// `steps="auto"` over a matrix that varies with the step: `x = solve(lu((t + 1) A), 1 x)` (or `cho_solve` of `chol`) each step
/// until `t >= 3`, over the input `A` of `n x n` and a mutable `x` of `n`; the held plan of the door places what it holds.
fn varying_factor_stepping(kind: Factor, n: i64) -> Fixture {
    let (c, sq, line) = (kinds(), [n, n], [n]);
    let a = square(c, "A", 0, n);
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let value = steps_until_three(c, (n, None), |scaled, t| {
        let matrix = typed(c, "mul", &[a, typed(c, "add", &[t, one], "")], "");
        match kind {
            Factor::Lu => typed(c, "lu_solve", &[typed(c, "lu", &[matrix], ""), scaled], ""),
            _ => typed(
                c,
                "cho_solve",
                &[typed(c, "chol", &[matrix], ""), scaled],
                "",
            ),
        }
    });
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
    ];
    let (made, planes) = door_plan(c, &[assign(c, "x", value, &line)], &host_stage());
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    fixture(c, made, "Float64", slots)
}

/// `y1 = pkT pj` and `y2 = pk + pkT`: the transpose of an input is read by a product, which takes its view, and by an
/// elementwise value, which reads the operand at the swapped index.
fn scratch_transpose_of_an_input_read_twice() -> Scratch {
    scratch(|c, [_, _, k, j, ..]| {
        let swapped = typed(c, "transpose", &[k], "");
        let product = typed(c, "mm", &[swapped, j], "");
        let sum = typed(c, "add", &[k, swapped], "");
        (
            vec![Store::Plane("y1", product), Store::Plane("y2", sum)],
            vec![swapped],
        )
    })
}

/// The same, over a held value `h = pk pj`: `y1 = hT pk` and `y2 = h + hT`.
fn scratch_transpose_of_a_held_value_read_twice() -> Scratch {
    scratch(|c, [_, _, k, j, ..]| {
        let held_product = typed(c, "mm", &[k, j], "");
        let swapped = typed(c, "transpose", &[held_product], "");
        let product = typed(c, "mm", &[swapped, k], "");
        let sum = typed(c, "add", &[held_product, swapped], "");
        (
            vec![Store::Plane("y1", product), Store::Plane("y2", sum)],
            vec![swapped],
        )
    })
}

/// The same, over the team plane `tm0_k`: `y1 = tT pj` and `y2 = t + tT`.
fn scratch_transpose_of_a_team_plane_read_twice() -> Scratch {
    scratch(|c, [_, _, _, j, _, t]| {
        let swapped = typed(c, "transpose", &[t], "");
        let product = typed(c, "mm", &[swapped, j], "");
        let sum = typed(c, "add", &[t, swapped], "");
        (
            vec![Store::Plane("y1", product), Store::Plane("y2", sum)],
            vec![swapped],
        )
    })
}

/// How the products of a column-walk row read the team plane `tm0_k` as `t`; `b = pj + pj` is held in an element-major plane
/// of its own, so the products' other operand needs no copy.
#[derive(Clone, Copy, PartialEq)]
enum Walked {
    /// `y1 = tT b`: the transposed left operand, walked down its columns.
    Left,
    /// `y1 = b t`: the plain right operand, walked down its columns.
    Right,
    /// `y1 = tT b` and `y2 = b t`: one value walked down its columns by two products.
    Both,
    /// `y1 = t b`: the plain left operand, walked along its rows.
    Plain,
}

/// The scratch unit whose products read the team plane `tm0_k` as `walked` says.
fn scratch_column_walked(walked: Walked) -> Scratch {
    scratch(|c, [_, _, _, j, _, t]| {
        let b = typed(c, "add", &[j, j], "");
        let left = |c| {
            let swapped = typed(c, "transpose", &[t], "");
            typed(c, "mm", &[swapped, b], "")
        };
        let stores = match walked {
            Walked::Left => vec![Store::Plane("y1", left(c))],
            Walked::Right => vec![Store::Plane("y1", typed(c, "mm", &[b, t], ""))],
            Walked::Both => vec![
                Store::Plane("y1", left(c)),
                Store::Plane("y2", typed(c, "mm", &[b, t], "")),
            ],
            Walked::Plain => vec![Store::Plane("y1", typed(c, "mm", &[t, b], ""))],
        };
        (stores, vec![t])
    })
}

/// The lines of a device text that fill a held plane, element-major, from the team plane's item `hawk_la<k>`.
fn copy_fills(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| line.contains("(hawk_lk, i.global()) = hawk_la"))
        .collect()
}

/// Oracle: on the device a team plane, which lies sample-major, is copied ONCE into an element-major held plane for the products
/// that walk it down its columns (a transposed left operand, a plain right operand, both at once), filled by one element loop,
/// and the products read the copy; a plain left operand is read where it lies; the host's plan has no copy and its text no
/// fill. Values of each sample on both writers.
#[test]
fn a_team_plane_a_product_walks_down_its_columns_is_read_from_one_element_major_copy_on_the_device()
{
    let data = scratch_data();
    let n = SCRATCH;
    let team = |r: usize, c: usize, x: usize| data[5][x * n * n + r * n + c];
    let b = |r, c, x| 2.0 * at_matrix(&data[3], r, c, x);
    let swapped = |r, c, x| team(c, r, x);
    let product = |a: &dyn Fn(usize, usize, usize) -> f64,
                   b: &dyn Fn(usize, usize, usize) -> f64| {
        matrix_plane(|r, c, x| (0..n).map(|i| a(r, i, x) * b(i, c, x)).sum())
    };
    for (walked, test) in [
        (Walked::Left, "copy_left"),
        (Walked::Right, "copy_right"),
        (Walked::Both, "copy_both"),
        (Walked::Plain, "copy_plain"),
    ] {
        let s = scratch_column_walked(walked);
        let copies = usize::from(walked != Walked::Plain);
        assert_eq!(
            s.device_planes.len(),
            s.planes.len() + copies,
            "{test}: {:?} {:?}",
            s.planes,
            s.device_planes
        );
        for (device, text) in scratch_texts(&s) {
            let fills = copy_fills(&text);
            assert_eq!(
                fills.len(),
                usize::from(device) * copies,
                "{test} device {device}: {text}"
            );
            if fills.is_empty() {
                continue;
            }
            // the copy's plane `lut_hd<k>` is read by its item `hawk_hd<k>_<position>`
            let plane = &fills[0][fills[0].find("lut_hd").unwrap()..];
            let copy = plane[..plane.find('(').unwrap()].replace("lut_", "hawk_");
            let products: Vec<&str> = text
                .lines()
                .filter(|line| line.contains("matMat("))
                .collect();
            assert_eq!(
                products.len(),
                1 + usize::from(walked == Walked::Both),
                "{test}: {text}"
            );
            for line in products {
                assert!(
                    line.contains(&format!("{copy}_")),
                    "{test}: the product reads the copy: {line}\n{text}"
                );
            }
        }
        let want = match walked {
            Walked::Left | Walked::Both => product(&swapped, &b),
            Walked::Right => product(&b, &team),
            Walked::Plain => product(&team, &b),
        };
        for got in scratch_run(test, &s, &data) {
            assert_eq!(printed_matrix(&got, "y1"), want, "{test}");
            if walked == Walked::Both {
                assert_eq!(printed_matrix(&got, "y2"), product(&b, &team), "{test}");
            }
        }
    }
}

/// Both stores of a transpose read twice, from the matrices `x` and `y` of each sample as `(r, c, s)`.
fn assert_transpose_read_twice(
    test: &str,
    s: &Scratch,
    data: &[Vec<f64>; 6],
    x: impl Fn(usize, usize, usize) -> f64,
    y: impl Fn(usize, usize, usize) -> f64,
) {
    let n = SCRATCH;
    // the product is of the transpose of `x` with `y`; the sum of `x` and its transpose
    let product = matrix_plane(|r, c, s| (0..n).map(|i| x(i, r, s) * y(i, c, s)).sum());
    let sum = matrix_plane(|r, c, s| x(r, c, s) + x(c, r, s));
    for got in scratch_run(test, s, data) {
        assert_eq!(printed_matrix(&got, "y2"), sum, "{test}");
        assert_eq!(printed_matrix(&got, "y1"), product, "{test}");
    }
}

#[test]
fn the_transpose_of_an_input_read_by_a_product_and_an_elementwise_value_gives_the_values_of_each_sample_on_both_writers(
) {
    let (s, data) = (scratch_transpose_of_an_input_read_twice(), scratch_data());
    let (x, y) = (
        |r, c, s| at_matrix(&data[2], r, c, s),
        |r, c, s| at_matrix(&data[3], r, c, s),
    );
    assert_transpose_read_twice("transpose_input_twice", &s, &data, x, y);
}

#[test]
fn the_transpose_of_a_held_value_read_by_a_product_and_an_elementwise_value_gives_the_values_of_each_sample_on_both_writers(
) {
    let (s, data) = (
        scratch_transpose_of_a_held_value_read_twice(),
        scratch_data(),
    );
    let n = SCRATCH;
    let held = |r: usize, c: usize, x: usize| -> f64 {
        (0..n)
            .map(|i| at_matrix(&data[2], r, i, x) * at_matrix(&data[3], i, c, x))
            .sum()
    };
    let product = matrix_plane(|r, c, x| {
        (0..n)
            .map(|i| held(i, r, x) * at_matrix(&data[2], i, c, x))
            .sum()
    });
    let sum = matrix_plane(|r, c, x| held(r, c, x) + held(c, r, x));
    for got in scratch_run("transpose_held_twice", &s, &data) {
        assert_eq!(printed_matrix(&got, "y2"), sum);
        assert_eq!(printed_matrix(&got, "y1"), product);
    }
}

#[test]
fn the_transpose_of_a_team_plane_read_by_a_product_and_an_elementwise_value_gives_the_values_of_each_sample_on_both_writers(
) {
    let (s, data) = (
        scratch_transpose_of_a_team_plane_read_twice(),
        scratch_data(),
    );
    let n = SCRATCH;
    // the plane holds the slice of sample `x` whole
    let team = |r: usize, c: usize, x: usize| data[5][x * n * n + r * n + c];
    let y = |r, c, x| at_matrix(&data[3], r, c, x);
    assert_transpose_read_twice("transpose_team_twice", &s, &data, team, y);
}

/// The samples a thread box holds in the refusal row.
const BOX_SAMPLES: i64 = 4;
/// The order of the matrices the rows that hold values use, above the elements the thread keeps.
const HELD_ORDER: i64 = 9;

/// A box along the samples, `stride` samples between two of a thread's samples.
fn sample_box(stride: i64) -> aether_contract::types::ThreadBox {
    aether_contract::types::ThreadBox {
        axis: Some(0),
        t: BOX_SAMPLES,
        stride,
    }
}

/// The unit that holds values: over the sample `s` (as a real),
/// `B` the `n x n` matrix of `s` everywhere, a value no sample's own `A = C C` of the matrix `C` of ones, and the stores
/// `y = sum(B B + B + A)` and `z = sum(A B)`.
fn holding_values() -> (Fixture, Vec<(String, usize)>) {
    holding_values_in(0)
}

/// `holding_values` over a build that gives the body's frame `frame` bytes.
fn holding_values_in(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    let (c, n) = (kinds(), HELD_ORDER);
    let sq = [n, n];
    let b = sample_matrix(c);
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let ones = shaped(
        c,
        "Op",
        "f64",
        &sq,
        &[one],
        "(('kind', 'splat'), ('literal', None))",
    );
    let a = typed(c, "mm", &[ones, ones], "");
    let squared = typed(c, "mm", &[b, b], "");
    let d = typed(c, "add", &[typed(c, "add", &[squared, b], ""), a], "");
    let y = typed(c, "sum", &[d], "");
    let z = typed(c, "sum", &[typed(c, "mm", &[a, b], "")], "");
    holding_unit_in_frame(c, &[("y", y), ("z", z)], frame)
}

/// The unit storing each scalar `(name, value)` of `stores` into its plane, and the held planes its plan makes.
fn holding_unit(c: RxCtxPtr, stores: &[(&str, u32)]) -> (Fixture, Vec<(String, usize)>) {
    holding_unit_in_frame(c, stores, 0)
}

/// `holding_unit` over a build that gives the body's frame `frame` bytes: the values the plan puts in the frame have no plane.
fn holding_unit_in_frame(
    c: RxCtxPtr,
    stores: &[(&str, u32)],
    frame: i64,
) -> (Fixture, Vec<(String, usize)>) {
    use aether_writers::unit::wing::Wing;
    let sinks: Vec<u32> = stores
        .iter()
        .map(|&(name, value)| assign(c, name, value, &[]))
        .collect();
    let stage = plain_stage(Host::FACTS, frame);
    let (made, planes) = door_plan(c, &sinks, &stage);
    let mut slots: Vec<Slot> = stores
        .iter()
        .enumerate()
        .map(|(index, &(name, _))| slot(Role::Mutable, name, Dtype::F64, index as i64))
        .collect();
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// The `n x n` matrix of the sample `s` (as a real) everywhere.
fn sample_matrix(c: RxCtxPtr) -> u32 {
    let sample = make(c, "SampleIndex", "i32", &[], "()");
    let s = typed(c, "cast", &[sample], "'f64'");
    shaped(
        c,
        "Op",
        "f64",
        &[HELD_ORDER, HELD_ORDER],
        &[s],
        "(('kind', 'splat'), ('literal', None))",
    )
}

/// The unit of the loop rows: `w = sum(M)` of the loop `M = M + B` of three trips from `M = B`, `B` the matrix of the sample
/// everywhere, its carry held.
fn holding_loop() -> (Fixture, Vec<(String, usize)>) {
    let c = kinds();
    let b = sample_matrix(c);
    let w = typed(c, "sum", &[three_trips(c, b, b)], "");
    holding_unit(c, &[("w", w)])
}

/// The value of the loop `M = M + step` of three trips from `M = start` (a counted loop, with no exit test: a loop the box
/// fuses), its carry a matrix of the start's shape beside a scalar carry `t` counting the trips.
fn three_trips(c: RxCtxPtr, start: u32, step: u32) -> u32 {
    three_trips_over(c, start, |_| step)
}

/// `three_trips` whose step is made from the carry `m` by `step`.
fn three_trips_over(c: RxCtxPtr, start: u32, step: impl Fn(u32) -> u32) -> u32 {
    three_trips_of(c, (start, &[HELD_ORDER, HELD_ORDER]), step)
}

/// `three_trips_over` whose carry `m` has the shape `shape`.
fn three_trips_of(c: RxCtxPtr, (start, shape): (u32, &[i64]), step: impl Fn(u32) -> u32) -> u32 {
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let m = shaped(
        c,
        "LoopCarry",
        "f64",
        shape,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'm'))",
    );
    let t = make(
        c,
        "LoopCarry",
        "f64",
        &[],
        "(('depth', 0), ('slot', 1), ('name', 't'))",
    );
    let (zero, one) = (
        make(c, "Const", "f64", &[], "(('literal', 0.0),)"),
        make(c, "Const", "f64", &[], "(('literal', 1.0),)"),
    );
    let carries = [m, t];
    let starts = [start, zero];
    let nexts = [
        typed(c, "add", &[m, step(m)], ""),
        typed(c, "add", &[t, one], ""),
    ];
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            carries.as_ptr(),
            carries.len(),
            starts.as_ptr(),
            nexts.as_ptr(),
            0,
            3,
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
    shaped(c, "LoopValue", "f64", shape, &[lp], "(('literal', 0),)")
}

/// The host run of the unit that holds values over `samples` samples: `y` and `z` of each sample.
fn holding_values_run(test: &str, samples: usize) -> [Vec<f64>; 2] {
    let printed = holding_run(test, holding_values(), &["y", "z"], samples);
    [0, 1].map(|k| printed[k * samples..(k + 1) * samples].to_vec())
}

/// The host run of the unit `(f, planes)` over `samples` samples, its stores `names` first: everything it prints.
fn holding_run(
    test: &str,
    (f, planes): (Fixture, Vec<(String, usize)>),
    names: &[&str],
    samples: usize,
) -> Vec<f64> {
    let mut driven: Vec<(String, bool, Vec<f64>)> = names
        .iter()
        .map(|name| (name.to_string(), false, vec![0.0; samples]))
        .collect();
    driven.extend(
        planes
            .iter()
            .map(|(name, size)| (name.clone(), true, vec![0.0; size * samples])),
    );
    run(test, &f, &plane_driver(&lent(&driven), samples))
}

/// The frame a build gives the body: the bytes of the three 9 x 9 values of `holding_values` and well past them.
const FRAME_BYTES: i64 = 131072;

/// The host run of `holding_values_in(frame)` over `samples` samples with the flags `extra`: what it prints.
fn frame_run(test: &str, frame: i64, samples: usize, extra: &[&str]) -> Vec<f64> {
    run_built(
        holding_values_in(frame),
        &["y", "z"],
        (test, samples),
        extra,
    )
}

/// The host run of the unit `built` (its stored scalars `outs`, its planes) over `samples` samples with the flags `extra`: what
/// it prints.
fn run_built(
    (f, planes): (Fixture, Vec<(String, usize)>),
    outs: &[&str],
    (test, samples): (&str, usize),
    extra: &[&str],
) -> Vec<f64> {
    let mut driven: Vec<(String, bool, Vec<f64>)> = outs
        .iter()
        .map(|name| (name.to_string(), false, vec![0.0; samples]))
        .collect();
    driven.extend(
        planes
            .iter()
            .map(|(name, size)| (name.clone(), true, vec![0.0; size * samples])),
    );
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    build_and_run(
        test,
        &host.text,
        &plane_driver(&lent(&driven), samples),
        extra,
    )
}

/// The unit of the interchanged loop `m = m + (m B) B` of three trips from `B` (`B` the matrix of the sample everywhere), stored
/// as `w = sum(m)`, over a build that gives the body `frame` bytes: the products of a trip are made in the lane's iteration.
fn framed_loop(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    let c = kinds();
    let b = sample_matrix(c);
    let w = typed(
        c,
        "sum",
        &[three_trips_over(c, b, |m| {
            typed(c, "mm", &[typed(c, "mm", &[m, b], ""), b], "")
        })],
        "",
    );
    holding_unit_in_frame(c, &[("w", w)], frame)
}

/// Oracle: in the interchanged form the arrays of a trip's products stand inside the lane's iteration, after `if (hawk_lane_on)`
/// and past its guard, and the lane loops promise nothing.
#[test]
fn the_frame_arrays_of_an_interchanged_loop_stand_in_the_iteration_of_a_sample_that_is_on() {
    let (f, planes) = framed_loop(FRAME_BYTES);
    let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    let tile = text.find("hawk_tile").expect("the interchanged form");
    let on = text.find("if (hawk_lane_on) {").expect(&text);
    let array = text.find("alignas(64) Real hawk_fr").expect(&text);
    assert!(tile < on && on < array, "{text}");
    // the carries keep their planes; the products made in the iteration have none
    assert!(planes.len() < framed_loop(0).1.len(), "{planes:?}");
    assert!(!text.contains("ivdep"), "{text}");
}

/// The stack the compiler gives each function of the host text `text` at the optimisation `level` (`-fstack-usage`), by name. `test`
/// names the folder it builds in, so it is unique among the rows that run side by side.
fn stack_usage(test: &str, text: &str, level: &str) -> Vec<(String, u64)> {
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the host unit is built with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    // one folder under the build tree for each caller's name, which no other row of the process shares; a folder an earlier run
    // left is cleared first
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("aether_stack_{test}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("k.cpp");
    std::fs::write(&source, text).unwrap();
    let mut build = std::process::Command::new(cxx);
    build
        .args([
            "-std=c++20",
            level,
            "-DAETHER_CPP_MODE",
            "-fstack-usage",
            "-c",
        ])
        .arg(format!("-I{aether}"))
        .arg(format!("-I{eagle}"))
        .arg(format!("-I{aether}/tests/facts/cpu"));
    if let Ok(raptor) = std::env::var("RAPTOR_IR") {
        build.arg(format!("-I{raptor}/rs/core/include"));
    }
    let built = build
        .arg("-o")
        .arg(dir.join("k.o"))
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let usage = std::fs::read_to_string(dir.join("k.su"))
        .unwrap_or_else(|why| panic!("the compiler wrote no stack usage: {why}"));
    std::fs::remove_dir_all(&dir).unwrap();
    usage
        .lines()
        .filter_map(|line| {
            let mut parts = line.split('\t');
            let name = parts.next()?.to_string();
            let bytes = parts.next()?.parse().ok()?;
            // clang states `static`; gcc states a frame it realigns for an `alignas` local as `dynamic,bounded`, whose figure is the
            // upper bound of that frame. A plain `dynamic` frame (alloca, a variable-length array) has no bound and is refused.
            let kind = parts.next();
            assert!(
                matches!(kind, Some("static" | "dynamic,bounded")),
                "{name} has a stack the compiler cannot bound: {kind:?}"
            );
            Some((name, bytes))
        })
        .collect()
}

/// The unit `y = sum(select(S S > S, A, S S'))` of the input plane `A` and `S` the matrix of the sample everywhere, `S'` its
/// transpose: the select's condition and its second arm are values the plan holds, its first arm is the plane itself. The
/// plan puts them in the frame when `frame` allows.
fn selecting_unit(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    let (c, sq) = (kinds(), [HELD_ORDER, HELD_ORDER]);
    let s = sample_matrix(c);
    let a = square(c, "A", 0, HELD_ORDER);
    let cond = shaped(
        c,
        "Op",
        "bool",
        &sq,
        &[typed(c, "mm", &[s, s], ""), s],
        "(('kind', 'gt'), ('literal', None))",
    );
    let other = typed(c, "mm", &[s, typed(c, "transpose", &[s], "")], "");
    let chosen = shaped(c, "Select", "f64", &sq, &[cond, a, other], "()");
    let chosen = typed(c, "mm", &[chosen, s], "");
    let sinks = [assign(c, "M", chosen, &sq)];
    use aether_writers::unit::wing::Wing;
    let (made, planes) = door_plan(c, &sinks, &plain_stage(Host::FACTS, frame));
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "M", 1, &sq),
    ];
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// The host run of `selecting_unit(frame)` over `samples` samples of the plane `A` with the flags `extra`: what it prints.
fn selecting_run(test: &str, frame: i64, samples: usize, extra: &[&str]) -> Vec<f64> {
    let (f, planes) = selecting_unit(frame);
    let size = (HELD_ORDER * HELD_ORDER) as usize;
    let a: Vec<f64> = (0..size * samples).map(|k| (k % 7) as f64 - 2.0).collect();
    let mut driven = vec![
        ("A".to_string(), false, a),
        ("M".to_string(), false, vec![0.0; size * samples]),
    ];
    driven.extend(
        planes
            .iter()
            .map(|(name, size)| (name.clone(), true, vec![0.0; size * samples])),
    );
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let got = build_and_run(
        test,
        &host.text,
        &plane_driver(&lent(&driven), samples),
        extra,
    );
    got[size * samples..2 * size * samples].to_vec()
}

/// Oracle: the plane build. A select between the plane itself and values the plan holds gives the bits of its plane build, with
/// and without the poison fill.
#[test]
fn a_select_over_values_in_the_frame_gives_the_bits_of_its_plane_build() {
    for samples in [3, 5] {
        let want = selecting_run("sel_plane", 0, samples, &[]);
        assert_eq!(selecting_run("sel_frame", FRAME_BYTES, samples, &[]), want);
        let poisoned = selecting_run("sel_poison", FRAME_BYTES, samples, &["-DHAWK_FRAME_POISON"]);
        assert_eq!(poisoned, want);
    }
}

/// The kernel `y = c ? a @ b : 0` (`c` false on the first two samples; `arm` 2 puts the product on the false arm) at order `n`,
/// stored whole into `M`, with `extra` stores of the select into further planes (a second reader of the select).
/// Optionally one thing changed, by name: `varying` (the other arm is the plane `A`), `matrix_condition`, `plane_read` (the
/// product reads `M`, the plane it is stored into), `sum_reader` (the select feeds a product), `elementwise` (not a library
/// product), `compensated` (a compensated sink), `group` (the stores in a group), `float32` (a float32 build).
fn guarded_variant(
    n: i64,
    arm: u8,
    extra: &[&str],
    change: &str,
) -> (Fixture, Vec<(String, usize)>) {
    let (c, sq) = (kinds(), [n, n]);
    let sample = make(c, "SampleIndex", "i32", &[], "()");
    let s = typed(c, "cast", &[sample], "'f64'");
    let limit = make(c, "Const", "f64", &[], "(('literal', 1.5),)");
    let at = if change == "matrix_condition" {
        sq.to_vec()
    } else {
        vec![]
    };
    let cond = shaped(
        c,
        "Op",
        "bool",
        &at,
        &[
            if change == "matrix_condition" {
                square(c, "A", 0, n)
            } else {
                s
            },
            limit,
        ],
        "(('kind', 'gt'), ('literal', None))",
    );
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let zeros = if change == "varying" {
        square(c, "A", 0, n)
    } else {
        shaped(
            c,
            "Op",
            "f64",
            &sq,
            &[zero],
            "(('kind', 'splat'), ('literal', None))",
        )
    };
    let left = if change == "plane_read" {
        square_of(c, "mutable", "M", 2, n)
    } else {
        square(c, "A", 0, n)
    };
    let product = typed(
        c,
        if change == "elementwise" { "add" } else { "mm" },
        &[left, square(c, "B", 1, n)],
        "",
    );
    let ops = if arm == 1 {
        [cond, product, zeros]
    } else {
        [cond, zeros, product]
    };
    let chosen = shaped(c, "Select", "f64", &sq, &ops, "()");
    let stored = if change == "sum_reader" {
        typed(c, "mm", &[chosen, square(c, "B", 1, n)], "")
    } else {
        chosen
    };
    let mut sinks = vec![assign(c, "M", stored, &sq)];
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "M", 2, &sq),
    ];
    for (k, name) in extra.iter().enumerate() {
        sinks.push(assign(c, name, chosen, &sq));
        slots.push(wide(Role::Mutable, name, 3 + k as i64, &sq));
    }
    use aether_writers::unit::wing::Wing;
    let mut stage = plain_stage(Host::FACTS, FRAME_BYTES);
    // a compensated sum and a group state stores that are not the slice of a plane
    if matches!(change, "compensated" | "group") {
        stage.stores = raptor_door::decl::RW_HELD_STORES_SLICED;
    }
    if change == "group" {
        let members: String = sinks.iter().map(|n| format!("#{n},")).collect();
        sinks = vec![make(
            c,
            "Group",
            "bool",
            &[],
            &format!("(('membership', 'count'), ('count', 8), ('grid', ()), ('axes', ()), ('max_size', None), ('scratch', ()), ('body_sinks', ({members})))"),
        )];
    }
    let (made, planes) = door_plan(c, &sinks, &stage);
    if change == "compensated" {
        slots.push(wide(Role::Mutable, "Mc", 3, &sq));
    }
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let scalar = if change == "float32" {
        "Float32"
    } else {
        "Float64"
    };
    let mut f = fixture(c, made, scalar, slots);
    if change == "compensated" {
        f.unit.kind.sink = aether_contract::types::SinkPolicy::Compensated {
            plane: "Mc".into(),
            output_slot: None,
            output_names: vec!["M".into()],
        };
    }
    let stated = frame_settings(FRAME_BYTES);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// The host text of `guarded_variant`, or the refusal it is given, as one string.
fn guarded_text(change: &str) -> String {
    let (f, _) = guarded_variant(33, 1, &[], change);
    match render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()) {
        Ok(host) => host.text,
        Err(why) => format!("refused: {}", why.reason),
    }
}

/// The host text and the values of `M` over `samples` samples of `guarded_variant`.
fn guarded_run(
    test: &str,
    n: i64,
    arm: u8,
    extra: &[&str],
) -> (String, Vec<(String, usize)>, Vec<f64>) {
    guarded_run_as(test, (n, arm), extra, "")
}

/// `guarded_run` of the variant `change`; a `float32` build is driven with planes of floats.
fn guarded_run_as(
    test: &str,
    (n, arm): (i64, u8),
    extra: &[&str],
    change: &str,
) -> (String, Vec<(String, usize)>, Vec<f64>) {
    let (f, planes) = guarded_variant(n, arm, extra, change);
    let (size, samples) = ((n * n) as usize, 4usize);
    let input = |salt: usize| -> Vec<f64> {
        (0..size * samples)
            .map(|k| ((k * 7 + salt) % 11) as f64 * 0.37 - 1.1)
            .collect()
    };
    let mut driven = vec![
        ("A".to_string(), false, input(1)),
        ("B".to_string(), false, input(5)),
        ("M".to_string(), false, vec![0.0; size * samples]),
    ];
    for name in extra {
        driven.push((name.to_string(), false, vec![0.0; size * samples]));
    }
    driven.extend(
        planes
            .iter()
            .map(|(name, size)| (name.clone(), true, vec![0.0; size * samples])),
    );
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let got = build_and_run(
        test,
        &host.text,
        &plane_driver(&lent(&driven), samples),
        &[],
    );
    (
        host.text,
        planes,
        got[2 * size * samples..3 * size * samples].to_vec(),
    )
}

/// Oracle: the same kernel with the select read twice (a second store), which the plan holds in a plane as before. The guarded
/// text has no plane for the product, spells the guard, and gives the bits of the held build on both arms and on the samples
/// where the condition is false (which hold the constant); the plane it drops is the 8712 bytes of an order-33 matrix.
#[test]
fn a_product_selected_against_a_constant_and_stored_whole_has_no_plane_and_the_held_builds_bits() {
    let n = 33;
    for arm in [1u8, 2] {
        let (text, planes, got) = guarded_run(&format!("guard_{arm}"), n, arm, &[]);
        let (held_text, _, want) = guarded_run(&format!("guard_held_{arm}"), n, arm, &["N"]);
        assert!(planes.is_empty(), "arm {arm}: {planes:?}");
        assert!(!text.contains("hd0"), "arm {arm}: {text}");
        assert!(
            !text.contains("aether::constant<aether::extents<33, 33>>"),
            "arm {arm}: the splat is declared: {text}"
        );
        let condition = if arm == 1 { "if (" } else { "if (!" };
        assert!(text.contains(condition), "arm {arm}: {text}");
        // the product is over the limit of an element loop that rolls, so the constant is one loop, as before the one predicate
        assert!(text.contains("hawk_gk"), "arm {arm}: {text}");
        assert!(
            held_text.contains("hawk_fr"),
            "arm {arm}: the second reader keeps the product in the frame: {held_text}"
        );
        assert_eq!(got, want, "arm {arm}");
        // the sample is the last extent of the plane: element `e` of sample `k` lies at `e * 4 + k`
        let of = |k: usize| got.iter().skip(k).step_by(4).copied().collect::<Vec<f64>>();
        let (false_samples, true_samples) = ([of(0), of(1)], [of(2), of(3)]);
        let (zeros, products) = if arm == 1 {
            (false_samples, true_samples)
        } else {
            (true_samples, false_samples)
        };
        assert!(
            zeros.iter().flatten().all(|v| *v == 0.0),
            "arm {arm}: the constant arm"
        );
        assert!(
            products.iter().flatten().any(|v| *v != 0.0),
            "arm {arm}: the product arm"
        );
    }
}

/// Oracle: the shapes the guard does not cover keep the text they had: a varying other arm, a condition of rank two, a product that
/// reads the plane it is stored into, a select that a product reads, and a product that is not a library call write no guard.
#[test]
fn a_select_that_is_not_the_guarded_shape_keeps_its_own_text() {
    for change in [
        "varying",
        "matrix_condition",
        "plane_read",
        "sum_reader",
        "elementwise",
    ] {
        let (f, _) = guarded_variant(9, 1, &[], change);
        let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{change}: {}", why.reason));
        assert!(!host.text.contains("hawk_gd"), "{change}: {}", host.text);
    }
}

/// Oracle: in a float32 build the constant is written in float32 and the guard gives the bits of the build that holds the product
/// (the select read twice), on both arms.
#[test]
fn a_guarded_store_in_a_float32_build_writes_its_constant_in_float32_on_both_arms() {
    for arm in [1u8, 2] {
        let (text, planes, got) =
            guarded_run_as(&format!("guard32_{arm}"), (33, arm), &[], "float32");
        let (_, _, want) =
            guarded_run_as(&format!("guard32_held_{arm}"), (33, arm), &["N"], "float32");
        assert!(
            planes.is_empty() && text.contains("hawk_gd"),
            "arm {arm}: {text}"
        );
        assert!(text.contains("precision: float32"), "arm {arm}");
        assert!(text.contains("static_cast<Real>(0.0)"), "arm {arm}: {text}");
        assert_eq!(got, want, "arm {arm}");
        assert!(
            got.iter().any(|v| *v != 0.0) && got.contains(&0.0),
            "arm {arm}"
        );
    }
}

/// Oracle: the kernel of the guarded shape under a compensated sink and under a group is written without the guard: the plan states
/// those stores as sliced (the group's request is refused, as no plane holds its product).
#[test]
fn a_compensated_store_and_a_group_are_written_without_the_guard() {
    for change in ["compensated", "group"] {
        let text = guarded_text(change);
        assert!(!text.contains("hawk_gd"), "{change}: {text}");
    }
}

/// Oracle: a compensated policy, a group and a unit that is not plain state stores that are not the sample's slice.
#[test]
fn only_a_plain_unit_with_no_group_and_no_compensated_sum_states_plain_stores() {
    use aether_contract::types::{Form, SinkPolicy};
    use aether_writers::ir::analysis::{stores_are_plain, Grouping};
    let compensated = SinkPolicy::Compensated {
        plane: "c".into(),
        output_slot: None,
        output_names: vec![],
    };
    assert!(stores_are_plain(
        &Form::Plain,
        Grouping::None,
        &SinkPolicy::Plain
    ));
    assert!(!stores_are_plain(
        &Form::Plain,
        Grouping::None,
        &compensated
    ));
    assert!(!stores_are_plain(
        &Form::Plain,
        Grouping::Key,
        &SinkPolicy::Plain
    ));
    assert!(!stores_are_plain(
        &Form::Once,
        Grouping::None,
        &SinkPolicy::Plain
    ));
}

/// The unit `x = F(S S)` of the library call `op` over a product the plan holds (`S` the matrix of the sample everywhere): a
/// factorisation takes it in place, and its solve or its values are stored.
fn factor_consuming_unit(op: &str, frame: i64) -> (Fixture, Vec<(String, usize)>) {
    use aether_writers::unit::wing::Wing;
    let (c, n) = (kinds(), HELD_ORDER);
    let s = sample_matrix(c);
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let ones = shaped(
        c,
        "Op",
        "f64",
        &[n],
        &[one],
        "(('kind', 'splat'), ('literal', None))",
    );
    let factor = typed(c, op, &[typed(c, "mm", &[s, s], "")], "");
    let value = match op {
        "lu" => typed(c, "lu_solve", &[factor, ones], ""),
        "chol" => typed(c, "cho_solve", &[factor, ones], ""),
        _ => typed(c, "eigh_w", &[factor], ""),
    };
    let (made, planes) = door_plan(
        c,
        &[assign(c, "x", value, &[n])],
        &plain_stage(Host::FACTS, frame),
    );
    let mut slots = vec![wide(Role::Mutable, "x", 0, &[n])];
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// Oracle: the compiler. A value in the frame is an operand as the same value over a slice of a plane is, for each kind of
/// consumer the writer spells: a select over the plane itself, the in-place factorisations, the copies and the library products
/// of the other rows. Each unit's host text, built with a frame, compiles at -O0 and -O3.
#[test]
fn a_value_in_the_frame_is_an_operand_of_every_consumer_as_a_value_in_a_plane_is() {
    let units = [
        ("select", selecting_unit(FRAME_BYTES).0),
        ("lu", factor_consuming_unit("lu", FRAME_BYTES).0),
        ("chol", factor_consuming_unit("chol", FRAME_BYTES).0),
        ("eigh", factor_consuming_unit("eigh", FRAME_BYTES).0),
        ("products", holding_values_in(FRAME_BYTES).0),
        ("loop", framed_loop(FRAME_BYTES).0),
        ("keyed", keyed_holding_unit(FRAME_BYTES).0),
    ];
    for (label, f) in units {
        let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{label}: {}", why.reason))
            .text;
        assert!(text.contains("alignas(64) Real hawk_fr"), "{label}: {text}");
        for level in ["-O0", "-O3"] {
            let usage = stack_usage(&format!("operand_{label}{level}"), &text, level);
            let (name, bytes) = usage
                .iter()
                .find(|(name, _)| name.contains("k_host"))
                .unwrap_or_else(|| panic!("{label} {level}: {usage:?}"));
            assert!(
                *bytes <= HOST_FUNCTION_STACK_BYTES,
                "{label} {level}: {name} takes {bytes} bytes of stack"
            );
            // the entry's frame and the deepest single frame it can call (a frame of the library's, which no row of the text sizes)
            let others: u64 = usage
                .iter()
                .filter(|u| &u.0 != name)
                .map(|u| u.1)
                .max()
                .unwrap_or(0);
            assert!(
                others + bytes <= OBJECT_STACK_BYTES,
                "{label} {level}: {usage:?}"
            );
        }
    }
}

/// Oracle: the plane build. The interchanged loop gives the bits of its plane build over launches of one tile, below it and past
/// it, with and without the poison fill.
#[test]
fn an_interchanged_loop_with_a_frame_gives_the_bits_of_its_plane_build_with_and_without_the_poison_fill(
) {
    for samples in [3, 70] {
        let want = run_built(framed_loop(0), &["w"], ("loop_plane", samples), &[]);
        let plain = run_built(
            framed_loop(FRAME_BYTES),
            &["w"],
            ("loop_frame", samples),
            &[],
        );
        let poisoned = run_built(
            framed_loop(FRAME_BYTES),
            &["w"],
            ("loop_poison", samples),
            &["-DHAWK_FRAME_POISON"],
        );
        assert_eq!(plain[..samples], want[..samples], "{samples}");
        assert_eq!(poisoned[..samples], want[..samples], "{samples}");
    }
}

/// Oracle: in a sample split the arrays of a step's products stand inside the iteration of the chunk's lane, which carries
/// no promise of independent iterations (clang's hint stays, gcc's `ivdep` goes).
#[test]
fn the_frame_arrays_of_a_split_step_stand_in_the_sample_iteration_of_its_chunk() {
    let (f, _) = split_holding_unit(FRAME_BYTES);
    let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    let trip = text.find("hawk_trip = 0;;").expect(&text);
    let inner = trip + text[trip..].find("hawk_l = 0").expect(&text);
    // a function whose rows together pass the sum it keeps whole holds its frame arrays in slots
    let array = text
        .find("alignas(64) Real hawk_fr")
        .or_else(|| text.find("Real* const hawk_fr"))
        .expect(&text);
    assert!(inner < array, "{text}");
    assert!(!text.contains("ivdep"), "{text}");
}

/// Oracle: with a frame the host text holds the values in arrays of the sample's own iteration (`alignas(64)`, one each, no
/// plane, no `lut_hd`, no plane among the unit's) and the loops that declare them carry no promise of independent iterations;
/// the same unit with no frame holds planes and keeps the promise.
#[test]
fn a_host_unit_with_a_frame_holds_its_values_in_arrays_of_the_sample_s_iteration_and_promises_no_independence(
) {
    let (framed, planes) = holding_values_in(FRAME_BYTES);
    assert_eq!(planes, vec![], "a value in the frame has no plane");
    let host = render_with::<Host>(framed.ctx, framed.walk, framed.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason))
        .text;
    assert!(host.contains("alignas(64) Real hawk_fr"), "{host}");
    assert!(!host.contains("lut_hd"), "{host}");
    assert!(!host.contains("ivdep"), "{host}");
    assert!(
        host.contains("#pragma clang loop vectorize(enable)"),
        "{host}"
    );
    // the array is declared inside the sample loop
    let loop_at = host
        .find("for (aether::offset_t hawk_j")
        .expect("the sample loop");
    assert!(
        host.find("alignas(64) Real hawk_fr").unwrap() > loop_at,
        "{host}"
    );
    let (plain, planes) = holding_values_in(0);
    assert!(!planes.is_empty());
    let plain = render_with::<Host>(plain.ctx, plain.walk, plain.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason))
        .text;
    assert!(
        plain.contains("ivdep") && !plain.contains("hawk_fr"),
        "{plain}"
    );
}

/// Oracle: the plane build. A frame array and a plane hold the same values in every sample, at launches below one tile, of one,
/// one above and with a partial last tile, built with and without the fill that makes a read before a write show.
#[test]
fn a_host_unit_with_a_frame_gives_the_bits_of_its_plane_build_with_and_without_the_poison_fill() {
    for samples in [3, 4, 5, 9, 22] {
        let want = frame_run("frame_plane", 0, samples, &[]);
        let plain = frame_run("frame_off", FRAME_BYTES, samples, &[]);
        let poisoned = frame_run(
            "frame_poison",
            FRAME_BYTES,
            samples,
            &["-DHAWK_FRAME_POISON"],
        );
        assert_eq!(&plain[..2 * samples], &want[..2 * samples], "{samples}");
        assert_eq!(&poisoned[..2 * samples], &want[..2 * samples], "{samples}");
    }
}

/// The kernel of `solve_stepping` that steps `x = (x B) B` of order `HELD_ORDER` three times (`B` the matrix of the sample
/// everywhere) and finishes a sample whose scalar `e` passes one half, over a build that gives the body `frame` bytes: the host
/// writes it as a sample split, each product of the step held by the plan.
fn split_holding_unit(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    use aether_writers::unit::wing::Wing;
    let (c, sq) = (kinds(), [HELD_ORDER, HELD_ORDER]);
    let b = sample_matrix(c);
    let value = steps_until_three_over(c, (&sq, None), |scaled, _| {
        typed(c, "mm", &[typed(c, "mm", &[scaled, b], ""), b], "")
    });
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'e'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let e = shaped(c, "Leaf", "f64", &[], &[], fields);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = make(
        c,
        "Op",
        "bool",
        &[e, half],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let sinks = [assign(c, "x", value, &sq), done];
    let (made, planes) = door_plan(c, &sinks, &plain_stage(Host::FACTS, frame));
    let mut slots = vec![
        wide(Role::PlaneIn, "x0", 0, &sq),
        wide(Role::Mutable, "x", 1, &sq),
        slot(Role::PlaneIn, "e", Dtype::F64, 2),
        slot(Role::Terminated, "done", Dtype::Bool, 3),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 4),
    ];
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// The matrix `x` of the lane `rank` of a group, as a real, everywhere.
fn rank_matrix(c: RxCtxPtr, rank: u32) -> u32 {
    let s = typed(c, "cast", &[rank], "'f64'");
    shaped(
        c,
        "Op",
        "f64",
        &[HELD_ORDER, HELD_ORDER],
        &[s],
        "(('kind', 'splat'), ('literal', None))",
    )
}

/// The unit of a keyed group (its lanes are the rows of one key) whose lane holds three products of order `HELD_ORDER`, over a
/// build that gives the body `frame` bytes, and the planes the plan makes.
fn keyed_holding_unit(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    keyed_holding_with(frame, false)
}

/// `keyed_holding_unit` with, when `beside`, the sink `z = sum((S S) S)` of the sample matrix `S` beside the group: written
/// outside every phase.
fn keyed_holding_beside(frame: i64) -> (Fixture, Vec<(String, usize)>) {
    keyed_holding_with(frame, true)
}

fn keyed_holding_with(frame: i64, beside: bool) -> (Fixture, Vec<(String, usize)>) {
    use aether_writers::unit::wing::Wing;
    let c = kinds();
    let x = make(
        c,
        "Leaf",
        "f64",
        &[],
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))",
    );
    let rank = make(c, "GroupRank", "i32", &[], "()");
    let b = rank_matrix(c, rank);
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let ones = shaped(
        c,
        "Op",
        "f64",
        &[HELD_ORDER, HELD_ORDER],
        &[one],
        "(('kind', 'splat'), ('literal', None))",
    );
    let a = typed(c, "mm", &[ones, ones], "");
    let squared = typed(c, "mm", &[b, b], "");
    let d = typed(c, "add", &[typed(c, "add", &[squared, b], ""), a], "");
    let value = typed(c, "sum", &[typed(c, "mm", &[d, a], "")], "");
    let scratch = make(
        c,
        "Scratch",
        "f64",
        &[],
        "(('kind', 'scratch'), ('role', 'scratch'), ('name', 't'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', (('rank', 8),)))",
    );
    let fill = make(
        c,
        "Update",
        "f64",
        &[typed(c, "add", &[value, x], ""), rank],
        "(('kind', 'update'), ('role', 'scratch'), ('name', 't'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', (('rank', 8),)))",
    );
    let read = make(
        c,
        "At",
        "f64",
        &[scratch, rank],
        "(('kind', 'at'), ('literal', None), ('edge', 'clamp'))",
    );
    let store = assign(c, "y", read, &[]);
    let group = make(
        c,
        "Group",
        "bool",
        &[make(c, "Const", "i32", &[], "(('literal', 1),)")],
        &format!(
            "(('membership', 'key'), ('keys', 4), ('count', None), ('grid', ()), ('axes', ()), ('max_size', 8), ('scratch', (#{scratch},)), ('body_sinks', (#{fill}, #{store})))"
        ),
    );
    let stage = stage_over(
        Host::FACTS,
        frame,
        aether_writers::ir::analysis::Grouping::Key,
    );
    let mut sinks = vec![group];
    if beside {
        let s = sample_matrix(c);
        let value = typed(
            c,
            "sum",
            &[typed(c, "mm", &[typed(c, "mm", &[s, s], ""), s], "")],
            "",
        );
        sinks.push(assign(c, "z", value, &[]));
    }
    let (made, planes) = door_plan(c, &sinks, &stage);
    let mut slots = vec![
        slot(Role::Mutable, "y", Dtype::F64, 0),
        slot(Role::PlaneIn, "x", Dtype::F64, 1),
        slot(
            Role::Lookup,
            &aether_contract::names::key_order_slot(),
            Dtype::integer("int32"),
            2,
        ),
        slot(
            Role::Lookup,
            &aether_contract::names::key_starts_slot(),
            Dtype::integer("int32"),
            3,
        ),
    ];
    for (name, size) in &planes {
        slots.push(held_slot(name, slots.len() as i64, *size as i64));
    }
    let mut f = fixture(c, made, "Float64", slots);
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    (f, planes)
}

/// The values `y` of the keyed unit over `x` and the keys that hold the samples `order` from `starts` on: lane `r` of a key
/// holds the sum of `(d a)` of the lane's matrices (`d = (9 r^2 + r + 9) J`, `a = 9 J`, `J` ones of order 9) and `x`. Every term is
/// a small whole number, so the sums are exact in any order.
fn keyed_wanted(x: &[f64], order: &[i32], starts: &[i32]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for key in starts.windows(2) {
        for (rank, &sample) in order[key[0] as usize..key[1] as usize].iter().enumerate() {
            let r = rank as f64;
            y[sample as usize] = 6561.0 * (9.0 * r * r + r + 9.0) + x[sample as usize];
        }
    }
    y
}

/// The host run of the keyed unit over 5 samples of 2 keys with the flags `extra`: what it prints for `y`.
fn keyed_run(test: &str, extra: &[&str]) -> Vec<f64> {
    let (f, _) = keyed_holding_unit(FRAME_BYTES);
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let (order, starts) = ([4, 0, 2, 3, 1], [0, 3, 5]);
    let (order_name, starts_name) = (
        aether_contract::names::key_order_slot(),
        aether_contract::names::key_starts_slot(),
    );
    let planes = [
        ("y", false, vec![0.0; 5]),
        ("x", false, vec![0.5, 1.5, 2.5, 3.5, 4.5]),
        (
            order_name.as_str(),
            true,
            order.iter().map(|&v| f64::from(v)).collect(),
        ),
        (
            starts_name.as_str(),
            true,
            starts.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let main = host_driver_with(&planes, &[&order_name, &starts_name], 5, (0, 2));
    let got = build_and_run(test, &host.text, &main, extra);
    assert_eq!(
        got[..5],
        keyed_wanted(&planes[1].2, &order, &starts)[..],
        "{test}"
    );
    got
}

/// Oracle: the kernel with three held products gives the values computed here whether the frame arrays start as NaN or as
/// they are, so no value is read before it is written.
#[test]
fn a_keyed_kernel_with_held_products_gives_the_same_bits_with_and_without_the_poison_fill() {
    let plain = keyed_run("key_plain", &[]);
    let poisoned = keyed_run("key_poison", &["-DHAWK_FRAME_POISON"]);
    assert_eq!(plain, poisoned);
}

/// Oracle: the sink written beside a keyed group is one of its phases, so its arrays stand with the others at the top of the key
/// iteration, before the first loop over the key's samples; written on its own, outside every phase, its text is not one key's
/// iteration and no frame holds its values: refused by name.
#[test]
fn a_sink_beside_a_keyed_group_holds_its_arrays_at_the_top_of_the_key_iteration_or_is_refused() {
    let (f, _) = keyed_holding_beside(FRAME_BYTES);
    let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    let key = text.find("hawk_g = base").expect(&text);
    let first = text.find("hawk_rank = 0").expect(&text);
    let last_array = text.rfind("alignas(64) Real hawk_fr").expect(&text);
    assert!(key < last_array && last_array < first, "{text}");
    assert!(
        text.contains("hawk_fr1_"),
        "the beside sink's arrays: {text}"
    );
    let beside = f.unit.sinks.clone();
    let why = aether_writers::body::render_body_over_with_needs(
        f.ctx,
        f.walk,
        &f.unit,
        aether_writers::unit::wing::WingView::of::<Host>(),
        "    ",
        &beside,
    )
    .expect_err("a sink rendered outside a phase of a keyed group");
    // the plan's class call already refuses a render of the unit outside its phases ("not under the sinks"); the writer's own
    // refusal stands behind it
    assert!(
        why.reason.contains("not under the sinks")
            || why.reason.contains("outside a phase of a keyed group"),
        "{}",
        why.reason
    );
}

/// Oracle: the keyed kernel that holds three products has no plane argument for them under a frame, and its arrays stand at the
/// top of the key iteration, before the key's lane loops and not inside one.
#[test]
fn the_arrays_of_a_keyed_kernel_stand_at_the_top_of_the_key_iteration_with_no_plane_argument() {
    let (f, planes) = keyed_holding_unit(FRAME_BYTES);
    assert_eq!(planes, vec![], "a value in the frame has no plane");
    let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("{}", why.reason))
        .text;
    let key = text.find("hawk_g = base").expect("the key iteration");
    let inner = text.find("hawk_rank = 0").expect("a lane loop");
    let array = text.find("alignas(64) Real hawk_fr").expect(&text);
    assert!(key < array && array < inner, "{text}");
    assert!(
        !text.contains("lut_hd") && !text.contains("ivdep"),
        "{text}"
    );
}

/// The unit of `holding_values_in(FRAME_BYTES)` in the scope form `form` of the host body, and the text that opens that scope.
fn framed_scope(form: &str) -> (Fixture, &'static str) {
    let (mut f, _) = holding_values_in(FRAME_BYTES);
    let walk = f.unit.walk.as_mut().unwrap();
    let n = walk.slots.len() as i64;
    match form {
        "active" => {
            f.unit.active = Some(aether_contract::types::Active {
                map_binding: None,
                count_binding: "lut_live".into(),
                group: 1,
                map_bits: aether_contract::types::MapBits::B32,
                samples: true,
                fault: None,
            });
            walk.slots
                .push(slot(Role::Lookup, "live", Dtype::integer("int32"), n));
            (f, "auto hawk_sample = [&]")
        }
        _ => {
            f.unit.segment = Some(aether_contract::types::Segment {
                offsets_binding: "lut_runs".into(),
                j: 0,
            });
            walk.slots
                .push(slot(Role::Lookup, "runs", Dtype::integer("int32"), n));
            (f, "hawk_seg_")
        }
    }
}

/// Oracle: each per-sample scope of the host body holds the frame arrays inside it, after the line that opens the scope, and
/// the loops around it carry no promise of independent iterations: the active set's per-sample lambda and a segment's run.
#[test]
fn the_frame_arrays_of_an_active_set_and_of_a_segment_stand_in_the_scope_of_one_sample() {
    for form in ["active", "segment"] {
        let (f, opens) = framed_scope(form);
        let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{form}: {}", why.reason))
            .text;
        let at = text.find(opens).unwrap_or_else(|| panic!("{form}: {text}"));
        let array = text
            .find("alignas(64) Real hawk_fr")
            .unwrap_or_else(|| panic!("{form}: {text}"));
        assert!(array > at, "{form}: {text}");
        assert!(
            !text.contains("lut_hd") && !text.contains("ivdep"),
            "{form}: {text}"
        );
    }
}

/// Oracle: the device writer runs one sample per thread, whose planes are element-major and which has no frame: a build that
/// states frame bytes changes nothing of the device text, and a unit that holds values on it keeps its planes.
#[test]
fn the_device_text_of_a_unit_that_holds_values_is_the_same_whatever_frame_the_build_states() {
    let texts = [None, Some(FRAME_BYTES)].map(|frame| {
        let (mut f, planes) = holding_values_in(0);
        assert!(!planes.is_empty(), "the device keeps planes");
        f.unit.build.form.held_frame_bytes = frame;
        render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("device: {}", why.reason))
            .text
    });
    assert_eq!(texts[0], texts[1]);
}

/// Oracle: a unit that holds a value is never boxed, so a box that reaches a writer on such a unit is refused by name, in both
/// writers, before any text.
#[test]
fn a_unit_that_holds_a_value_is_refused_a_thread_box_by_name() {
    let (mut f, _) = holding_values();
    f.unit.thread_box = Some(sample_box(1));
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes());
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes());
    for got in [host.map(|r| r.text), device.map(|r| r.text)] {
        let why = got.expect_err("a unit that holds a value, boxed");
        assert!(
            why.reason
                .contains("a unit that holds a value is not boxed"),
            "{}",
            why.reason
        );
    }
}

/// Oracle: a box its text cannot hold (a terminated flag) is dropped before any wing renders, also on a unit that holds a
/// value: the text is the unboxed one.
#[test]
fn a_holding_unit_whose_box_its_text_cannot_hold_is_written_unboxed() {
    let (mut f, _) = holding_values();
    f.unit.thread_box = Some(sample_box(1));
    let walk = f.unit.walk.as_mut().expect("the unit's slots");
    let index = walk.slots.len() as i64;
    walk.slots
        .push(slot(Role::Terminated, "done", Dtype::F64, index));
    for text in texts(&f) {
        let text = text.unwrap_or_else(|why| panic!("{}", why.reason));
        assert!(!text.contains("hawk_box_own"), "{text}");
    }
}

/// Oracle: the sums by hand, every entry of `B B + B + A` being `n s^2 + s + n` and of `A B` being `n^2 s`: a unit that holds
/// values gives each sample its own values on the host build, for a launch below one tile, of one, one sample above and with
/// a last partial tile. A value no sample's own is written by every sample and read by all of them; each sample's values lie
/// in its own slices.
#[test]
fn a_unit_that_holds_values_gives_each_sample_its_values_at_every_launch_size() {
    let n = HELD_ORDER as f64;
    for samples in [3, 4, 5, 7, 8, 9, 22] {
        let test = format!("holding_values_{samples}");
        let [y, z] = holding_values_run(&test, samples);
        let want_y: Vec<f64> = (0..samples)
            .map(|s| n * n * (n * (s * s) as f64 + s as f64 + n))
            .collect();
        let want_z: Vec<f64> = (0..samples).map(|s| n * n * n * n * s as f64).collect();
        assert_eq!(y, want_y, "{test}: y");
        assert_eq!(z, want_z, "{test}: z");
    }
}

/// Oracle: the sum by hand (every entry of `M` after its three trips is `4 s`): a loop whose matrix carry is held gives each
/// sample its own carry on the host build, for a launch below one tile, of one, one sample above and with a last partial tile;
/// every trip writes the carry into the sample's own slice and reads it back there.
#[test]
fn a_loop_carrying_a_held_matrix_gives_each_sample_its_own_carry_at_every_launch_size() {
    let n = HELD_ORDER as f64;
    for samples in [3, 4, 5, 7, 8, 9, 22] {
        let test = format!("holding_loop_{samples}");
        let got = holding_run(&test, holding_loop(), &["w"], samples);
        let want: Vec<f64> = (0..samples).map(|s| n * n * 4.0 * s as f64).collect();
        assert_eq!(got[..samples], want[..], "{test}");
    }
}

/// Oracle: a held value is bound at the unit's own sample `i`, in every binding of its slice: the text names no other sample.
#[test]
fn a_held_value_is_bound_at_the_unit_s_own_sample() {
    let (f, _) = holding_values();
    // the host keeps held planes contiguous, each slice an item bound at the sample; the device's element-major views are
    // indexed by the sample in the line of each element
    for text in written(&f).into_iter().take(1) {
        let bindings: Vec<&str> = text
            .lines()
            .filter(|line| line.contains("aether::itemAt<") && line.contains("lut_hd"))
            .collect();
        assert!(!bindings.is_empty(), "{text}");
        for line in bindings {
            assert!(line.contains("i.global()"), "{line}");
        }
        assert!(!text.contains("hawk_box_own"), "{text}");
    }
}

fn chain(depth: usize) -> Fixture {
    let (c, line) = (kinds(), [512i64]);
    let fields = |name: &str, i: i64| {
        format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {i}), ('sorted', False))")
    };
    let a = shaped(c, "Leaf", "f64", &[], &[], &fields("a", 0));
    let x = shaped(c, "Leaf", "f64", &line, &[], &fields("x", 1));
    let mut acc = x;
    for _ in 0..depth {
        let m = typed(c, "mul", &[acc, a], "");
        acc = typed(c, "add", &[m, x], "");
    }
    let slots = vec![
        slot(Role::PlaneIn, "a", Dtype::F64, 0),
        wide(Role::PlaneIn, "x", 1, &line),
        wide(Role::Mutable, "y", 2, &line),
    ];
    fixture(c, vec![assign(c, "y", acc, &line)], "Float64", slots)
}

/// The chain of `depth` over a build that gives the body `frame` bytes.
fn framed_chain(depth: usize, frame: i64) -> Fixture {
    let mut f = chain(depth);
    let stated = frame_settings(frame);
    f.unit.build.form.held_frame_bytes = stated.held_frame_bytes;
    f
}

/// The fastest of five host renders of `f`.
fn fastest_render(f: &Fixture) -> std::time::Duration {
    (0..5)
        .map(|_| {
            let start = std::time::Instant::now();
            render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
                .unwrap_or_else(|why| panic!("{}", why.reason));
            start.elapsed()
        })
        .min()
        .unwrap()
}

/// Oracle: the writer asks the plan about each value of a chain once, so a render grows with the depth. Four times the depth costs
/// 4 times the time when it does and 16 times when each value's answer is worked out again down its readers to the store; the bound
/// sits between at 10. The tests see no count of the questions asked, so the clock is the witness, at depths where a render is a
/// few milliseconds.
#[test]
fn a_deep_chain_is_written_in_time_that_grows_in_proportion_to_its_depth() {
    // the same on a build that gives the body a frame: the stage is worked out once, never per node
    for frame in [0, FRAME_BYTES] {
        let (shallow, deep) = (
            fastest_render(&framed_chain(300, frame)),
            fastest_render(&framed_chain(1200, frame)),
        );
        assert!(
            deep < shallow * 10,
            "frame {frame}: depth 300 took {shallow:?} and depth 1200 took {deep:?}"
        );
    }
}

/// `y = L1 + L2` of two step loops over the vector `x` of `n`: the first squares each element at every step, the second takes a
/// library product `B x`. The two bodies are slots of one scope in turn, at the same positions.
fn sibling_loops(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let b = square(c, "B", 0, n);
    let first = steps_until_three(c, (n, None), |scaled, _| {
        typed(c, "mul", &[scaled, scaled], "")
    });
    let second = steps_until_three(c, (n, None), |scaled, _| typed(c, "mv", &[b, scaled], ""));
    let both = typed(c, "add", &[first, second], "");
    let slots = vec![
        wide(Role::PlaneIn, "B", 0, &[n, n]),
        wide(Role::Mutable, "x", 1, &line),
        wide(Role::Mutable, "y", 2, &line),
    ];
    fixture(c, vec![assign(c, "y", both, &line)], "Float64", slots)
}

/// Each loop of two siblings is written from its own body: the product of the second is a library call in its step, the square
/// of the first is not.
#[test]
fn two_sibling_loops_are_each_written_from_their_own_body() {
    for text in written(&sibling_loops(WIDE)) {
        assert!(text.contains("aether::rt::matVecItems("), "{text}");
    }
}

/// `Y = W + H B` with `H = A A` held, `B` an input and `W = A * B` made before them, all of `n x n`: the second product is a
/// matrix of more than 64 elements that no plane holds.
fn product_held_nowhere(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let w = typed(c, "mul", &[a, b], "");
    let held_product = held(c, typed(c, "mm", &[a, a], ""), "hd0", &sq);
    let q = typed(c, "mm", &[held_product, b], "");
    let u = typed(c, "add", &[w, q], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
        held_slot("hd0", 3, n * n),
    ];
    fixture(c, vec![assign(c, "Y", u, &sq)], "Float64", slots)
}

/// A matrix product of more than 64 elements is read by an elementwise value only where a plane holds it: no plane, no text. That is
/// what lets the answers a writer keeps for its elementwise values ignore the text a product has been given.
#[test]
fn a_matrix_product_no_plane_holds_that_an_elementwise_value_reads_is_refused_by_name() {
    for text in texts(&product_held_nowhere(WIDE)) {
        let why = text.expect_err("a product no plane holds is refused");
        assert!(
            why.reason
                .contains("elements (mm) is read whole where no plane holds it"),
            "{}",
            why.reason
        );
    }
}

/// The forward derivative of the chain with respect to `a`: the value `acc` of each step is read by the next step's value and by
/// the next step's derivative, so every value but the last has two readers.
fn forward_chain(depth: usize) -> Fixture {
    let (c, line) = (kinds(), [512i64]);
    let leaf = |name: &str, wire: i64, shape: &[i64]| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {wire}), ('sorted', False))");
        shaped(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (a, da, x) = (leaf("a", 0, &[]), leaf("da", 1, &[]), leaf("x", 2, &line));
    let (mut acc, mut dacc) = (x, typed(c, "mul", &[x, da], ""));
    for _ in 0..depth {
        let carried = typed(c, "mul", &[dacc, a], "");
        let moved = typed(c, "mul", &[acc, da], "");
        dacc = typed(c, "add", &[carried, moved], "");
        acc = typed(c, "add", &[typed(c, "mul", &[acc, a], ""), x], "");
    }
    let slots = vec![
        slot(Role::PlaneIn, "a", Dtype::F64, 0),
        slot(Role::PlaneIn, "da", Dtype::F64, 1),
        wide(Role::PlaneIn, "x", 2, &line),
        wide(Role::Mutable, "y", 3, &line),
    ];
    fixture(c, vec![assign(c, "y", dacc, &line)], "Float64", slots)
}

/// Oracle: a value of the chain that two values read is computed once in the loop over the elements and read by its name, so the
/// text grows by the same amount at every step. Spelt out again in each reader it grows with the square of the depth: the bytes
/// of a step are 4 times as many at depth 1200 as at depth 300; the bound is between at 1.5.
#[test]
fn a_deep_forward_derivative_is_written_in_text_that_grows_in_proportion_to_its_depth() {
    let (shallow, deep) = (written(&forward_chain(300)), written(&forward_chain(1200)));
    for (which, (few, many)) in shallow.iter().zip(&deep).enumerate() {
        let (per_few, per_many) = (few.len() as f64 / 300.0, many.len() as f64 / 1200.0);
        assert!(
            per_many < per_few * 1.5,
            "writer {which}: {per_few:.0} bytes a step at depth 300 and {per_many:.0} at depth 1200"
        );
    }
}

/// Oracle: the same chain's derivative is written in time that grows in proportion to its depth (see the chain's row).
#[test]
fn a_deep_forward_derivative_is_written_in_time_that_grows_in_proportion_to_its_depth() {
    let (shallow, deep) = (
        fastest_render(&forward_chain(300)),
        fastest_render(&forward_chain(1200)),
    );
    assert!(
        deep < shallow * 10,
        "depth 300 took {shallow:?} and depth 1200 took {deep:?}"
    );
}

/// The derivative of three steps names each value two values read once, by element, and reads it by that name.
#[test]
fn a_value_two_values_read_is_named_once_in_the_loop_over_the_elements() {
    for text in written(&forward_chain(3)) {
        assert!(
            text.matches(" hawk_e0 = ").count() == 1 && text.matches("hawk_e0").count() >= 3,
            "{text}"
        );
    }
}

/// The finishing stepping kernel `x = 2 x + t` over a mutable `x` of the `line` shape, until `t >= 3`, the trips counted by the
/// uniform `steps`: the host splits it by sample, its rows the carry `x` and the loop's scalars.
fn state_stepping(line: &[i64]) -> Fixture {
    let c = kinds();
    let fields = "(('kind', 'vocab_read'), ('role', 'uniform'), ('name', 'steps'), ('quantity', None), ('wire_index', 3), ('sorted', False))";
    let steps = shaped(c, "Leaf", "i32", &[], &[], fields);
    let value = steps_until_three_over(c, (line, Some(steps)), |scaled, t| {
        typed(c, "add", &[typed(c, "add", &[scaled, scaled], ""), t], "")
    });
    let bound = make(c, "Const", "f64", &[], "(('literal', 1e30),)");
    let first = make(
        c,
        "Op",
        "f64",
        &[value],
        "(('kind', 'component'), ('literal', 0))",
    );
    let past = make(
        c,
        "Op",
        "bool",
        &[first, bound],
        "(('kind', 'gt'), ('literal', None))",
    );
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let slots = vec![
        wide(Role::Mutable, "x", 2, line),
        slot(Role::Uniform, "steps", Dtype::integer("i32"), 3),
        slot(Role::Terminated, "done", Dtype::Bool, 4),
        slot(Role::Lookup, "finished_count", Dtype::integer("uint64"), 5),
        slot(Role::Lookup, "fused_steps", Dtype::integer("int32"), 6),
    ];
    let mut f = fixture(c, vec![assign(c, "x", value, line), done], "Float64", slots);
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}

/// The finishing stepping kernel over a state of `line`, built for the host the rows run on: the stack bytes the contract's form
/// settings hold for one host body (the tile bounds a build states are set where the text is rendered).
fn wide_state_unit(line: &[i64]) -> Fixture {
    state_stepping(line)
}

/// The text of `wide_state_unit(line)`, built under the tile bounds of a build whose tile rule has room: 64 to 1024 samples.
fn wide_state_text(line: &[i64]) -> Result<String, Refusal> {
    let f = wide_state_unit(line);
    let json = f
        .unit
        .to_json()
        .replace("\"tile\":[4,64]", "\"tile\":[64,1024]");
    render_with::<Host>(f.ctx, f.walk, json.as_bytes()).map(|written| written.text)
}

/// The tile the text spells for its interchanged loops, and the tile its rule chose.
fn tiles_of(text: &str) -> (i64, i64) {
    let number = |line: &str, key: &str| {
        line.split(key)
            .nth(1)
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse::<i64>().ok())
            .unwrap_or_else(|| panic!("{key} in {line}"))
    };
    let spelled = text
        .lines()
        .find(|l| l.contains("hawk_tile ="))
        .expect(text);
    let rule = text
        .lines()
        .find(|l| l.contains("host tile rule"))
        .expect(text);
    (number(spelled, "hawk_tile = "), number(rule, "tile="))
}

/// The interchanged stepping kernel `x = 2 x + t` over a state of `width`, in the scalar `scalar`, built under the tile bounds the
/// product's host build states (64 to 1024) and the form's stack bytes.
fn interchanged_state_text(width: i64, scalar: &str) -> Result<String, Refusal> {
    let c = kinds();
    let line = [width];
    let value = steps_until_three_over(c, (&line, None), |scaled, t| {
        typed(c, "add", &[typed(c, "add", &[scaled, scaled], ""), t], "")
    });
    let slots = vec![wide(Role::Mutable, "x", 1, &line)];
    let f = fixture(c, vec![assign(c, "x", value, &line)], scalar, slots);
    let json = f
        .unit
        .to_json()
        .replace("\"tile\":[4,64]", "\"tile\":[64,1024]");
    render_with::<Host>(f.ctx, f.walk, json.as_bytes()).map(|written| written.text)
}

/// Oracle: the interchanged loop's rows are sized at the tile the host's constant gives on the target's vectors (16 reals of 8 bytes
/// on 16-byte vectors), and the build's tile minimum never raises it: states of 1000, 1024 and 2048 reals build, and the text keeps
/// the constant. A float32 state counts its rows at 4 bytes.
#[test]
fn an_interchanged_kernel_with_a_wide_state_builds_at_the_host_s_own_tile() {
    for (scalar, widths) in [
        ("Float64", [1000, 1024, 2048]),
        ("Float32", [1024, 1500, 1984]),
    ] {
        for width in widths {
            let text = interchanged_state_text(width, scalar)
                .unwrap_or_else(|why| panic!("{scalar} {width}: {}", why.reason));
            assert!(
                text.contains("hawk_tile = hawk_abi::kHostLoopTile;"),
                "{scalar} {width}"
            );
        }
    }
}

/// Oracle: a state vector of 1024 and of 2048 reals builds at the tile the tile rule chose, whatever its rows take.
#[test]
fn a_stepping_kernel_with_a_wide_state_builds_at_the_tile_the_rule_chose() {
    for width in [1024, 2048] {
        let text =
            wide_state_text(&[width]).unwrap_or_else(|why| panic!("{width}: {}", why.reason));
        let (spelled, rule) = tiles_of(&text);
        assert_eq!(spelled, rule, "{width}");
    }
}

/// The driver of the unit of `state_stepping` over `samples`: the plane `x` (component-major) and three trips; `x` is printed.
fn state_driver(x0: &[f64], samples: usize) -> String {
    let entries: Vec<String> = x0.iter().map(|v| format!("{v:?}")).collect();
    let scalar = |name: &str, ctype: &str| {
        format!("    static {ctype} {name}[{samples}] = {{}};\n    eagle::plugin::ScalarHandle h{name}{{}};\n    h{name}.data = {name};\n    h{name}.samples = {samples};\n    h{name}.deviceType = 1;\n")
    };
    let mut text = format!("\nint main() {{\n    static double x[{}] = {{{}}};\n    eagle::plugin::GRefMirror hx{{}};\n    hx.data_ = x;\n    hx.samples_ = {samples};\n    hx.compStride_ = {samples};\n    hx.deviceType_ = 1;\n", x0.len(), entries.join(", "));
    text += "    std::int32_t steps = 3;\n";
    text += &scalar("done", "bool");
    text += &scalar("finished", "std::uint64_t");
    text += &scalar("fused", "std::int32_t");
    text += &format!("    std::int32_t n = {samples};\n    void* params[] = {{nullptr, nullptr, &hx, &steps, &hdone, &hfinished, &hfused, &n}};\n    k_host(params, 0, {samples}, {samples});\n");
    text + &format!(
        "    for (int k = 0; k < {}; ++k) std::printf(\"%.17g\\n\", x[k]);\n    return 0;\n}}\n",
        x0.len()
    )
}

/// Oracle: the text the host writes never calls the runtime: no symbol of its entry points (`eg_`) in any text of these kernels.
#[test]
fn the_host_text_of_a_wide_kernel_calls_no_runtime_entry() {
    let mut texts = vec![];
    for line in [vec![1024], vec![650], vec![256]] {
        texts.push(wide_state_text(&line).unwrap());
    }
    texts.push(
        render_with::<Host>(
            framed_loop(FRAME_BYTES).0.ctx,
            framed_loop(FRAME_BYTES).0.walk,
            framed_loop(FRAME_BYTES).0.unit.to_json().as_bytes(),
        )
        .unwrap()
        .text,
    );
    for text in texts {
        let calls = text
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| word.starts_with("eg_"))
            .collect::<Vec<_>>();
        assert!(calls.is_empty(), "{calls:?}");
    }
}

/// The most stack one host function of a fixture takes, at -O0 and -O3: a quarter of the smallest thread's stack (512 KiB).
const HOST_FUNCTION_STACK_BYTES: u64 = 128 << 10;

/// The most stack the entry and the deepest other frame of one object take together: three quarters of the smallest thread's stack.
const OBJECT_STACK_BYTES: u64 = 384 << 10;

// A value the thread keeps is written flat up to `thread_elements_max` elements, one statement for each; a held value rolls from
// `rolled_fold_min`.

/// `y = v + w` over the input vectors of `n`, stored whole into the output `y`.
fn pair_sum(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let sum = typed(
        c,
        "add",
        &[plane_of(c, "v", 0, &line), plane_of(c, "w", 1, &line)],
        "",
    );
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::PlaneIn, "w", 1, &line),
        wide(Role::Mutable, "y", 2, &line),
    ];
    fixture(c, vec![assign(c, "y", sum, &line)], "Float64", slots)
}

/// The text of the host and the device has no loop over elements.
fn has_no_element_loop(text: &str) -> bool {
    !text.contains("hawk_lk <") && !text.contains("hawk_lc <")
}

#[test]
fn a_value_of_64_elements_in_the_thread_is_written_flat() {
    for text in written_flat(&elementwise(8)) {
        assert!(has_no_element_loop(&text), "{text}");
    }
    for text in written_flat(&pair_sum(64)) {
        assert!(has_no_element_loop(&text), "{text}");
    }
}

#[test]
fn a_value_of_65_elements_in_the_thread_rolls() {
    for text in written(&pair_sum(65)) {
        assert!(!has_no_element_loop(&text), "{text}");
    }
    for text in written(&elementwise(9)) {
        assert!(!has_no_element_loop(&text), "{text}");
    }
}

#[test]
fn a_5_by_5_product_of_held_values_keeps_its_loop() {
    for (device, text) in written_by_writer(&held_outer(5)) {
        let loops = element_loops(&text, &written_into(device, "hd0"));
        assert_eq!(loops.len(), 1, "{text}");
    }
}

/// Oracle: the sums of small integers are exact in any order; the flat text of 64 elements gives the bits of the rolled text of
/// 65 over the same first 64 elements.
#[test]
fn the_flat_text_gives_the_values_of_the_rolled_text_bit_for_bit() {
    let (v, w) = (small(65, 3), small(65, 5));
    let values = |n: usize| {
        let planes = [
            ("v", false, v[..n].to_vec()),
            ("w", false, w[..n].to_vec()),
            ("y", false, vec![0.0; n]),
        ];
        run(
            &format!("pair_sum_{n}"),
            &pair_sum(n as i64),
            &plane_driver(&planes, 1),
        )[2 * n..]
            .to_vec()
    };
    let (flat, rolled) = (values(64), values(65));
    let bits = |xs: &[f64]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&flat), bits(&rolled[..64]));
    let want: Vec<f64> = v.iter().zip(&w).map(|(a, b)| a + b).collect();
    assert_eq!(bits(&rolled), bits(&want));
}

// One row for each site that asks the rolling predicate: a kernel that reaches the site with a value of 17 to 64 elements of
// the thread, which is flat, and its twin past 64, which rolls.

/// `s = sum(2 A)` over `A` of `n x n`: the sum of a matrix the thread computes.
fn sum_of_a_computed_matrix(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let twice = typed(c, "mul", &[a, two], "");
    let s = typed(c, "sum", &[twice], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        slot(Role::Mutable, "s", Dtype::F64, 1),
    ];
    let sink = make(c, "Assign", "f64", &[s], "(('name', 's'),)");
    fixture(c, vec![sink], "Float64", slots)
}

/// `y = mv(A, x)` with `A` of `rows x 8`.
fn product_of_rows(rows: i64) -> Fixture {
    long_product(rows)
}

#[test]
fn a_matrix_sum_of_25_computed_elements_is_not_rolled() {
    for text in written_flat(&sum_of_a_computed_matrix(5)) {
        assert!(!text.contains("aether::rt::sum("), "{text}");
    }
}

#[test]
fn a_constant_table_of_25_elements_is_inline_and_of_81_is_static() {
    for text in written_flat(&table(5)) {
        assert!(!text.contains("static const Real hawk_tb"), "{text}");
    }
    for text in written_flat(&table(9)) {
        assert!(text.contains("static const Real hawk_tb"), "{text}");
    }
    for text in written_flat(&lower_select(5)) {
        assert!(!text.contains("hawk_tb"), "{text}");
    }
    for text in written_flat(&lower_select(9)) {
        assert!(text.contains("static const bool hawk_tb"), "{text}");
    }
}

#[test]
fn a_product_of_25_elements_is_flat_and_one_over_an_operand_of_80_is_rolled() {
    for text in written_flat(&small_matrix_product(5)) {
        assert!(!text.contains("aether::rt::mat"), "{text}");
    }
    for text in written_flat(&product_of_rows(10)) {
        assert!(text.contains("aether::rt::matVecItems("), "{text}");
    }
}

/// `Y = A B` over the planes `A` and `B` of `n x n`.
fn small_matrix_product(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let product = typed(c, "mm", &[square(c, "A", 0, n), square(c, "B", 1, n)], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
    ];
    fixture(c, vec![assign(c, "Y", product, &sq)], "Float64", slots)
}

fn solve_read_twice(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let factor = typed(c, "lu", &[a], "");
    let x = typed(c, "lu_solve", &[factor, b], "");
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let z = typed(c, "mul", &[x, two], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        wide(Role::Mutable, "Z", 3, &sq),
    ];
    let sinks = vec![assign(c, "X", x, &sq), assign(c, "Z", z, &sq)];
    fixture(c, sinks, "Float64", slots)
}

/// `y = select(t, h, w)` with `t` a constant vector of `n` booleans, `h` the sum `v + w` the plan holds in `hd0`: the select reads a
/// held value, so it rolls whatever its size, and reads its truths where they lie when they are a table of its own.
fn select_of_a_held_value(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let (v, w) = (plane_of(c, "v", 0, &line), plane_of(c, "w", 1, &line));
    let entries: Vec<u32> = (0..n)
        .map(|k| {
            let truth = if k % 3 == 0 { "True" } else { "False" };
            make(c, "Const", "bool", &[], &format!("(('literal', {truth}),)"))
        })
        .collect();
    let truths = typed(c, "vec", &entries, "");
    let held_sum = held(c, typed(c, "add", &[v, w], ""), "hd0", &line);
    let m = shaped(c, "Select", "f64", &line, &[truths, held_sum, w], "()");
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::PlaneIn, "w", 1, &line),
        wide(Role::Mutable, "y", 2, &line),
        held_slot("hd0", 3, n),
    ];
    fixture(c, vec![assign(c, "y", m, &line)], "Float64", slots)
}

/// `y = v + c` with `c` a constant vector of `n` entries: the vector's operands are scalars, so only its own size decides.
fn sum_with_a_constant_vector(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let entries: Vec<u32> = (0..n)
        .map(|k| {
            make(
                c,
                "Const",
                "f64",
                &[],
                &format!("(('literal', {}.0),)", k % 3),
            )
        })
        .collect();
    let table = typed(c, "vec", &entries, "");
    let sum = typed(c, "add", &[plane_of(c, "v", 0, &line), table], "");
    let slots = vec![
        wide(Role::PlaneIn, "v", 0, &line),
        wide(Role::Mutable, "y", 1, &line),
    ];
    fixture(c, vec![assign(c, "y", sum, &line)], "Float64", slots)
}

/// `Y = mm(A^T, B)` over `A` and `B` of `n x n`.
fn product_of_a_transpose(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let turned = typed(c, "transpose", &[square(c, "A", 0, n)], "");
    let product = typed(c, "mm", &[turned, square(c, "B", 1, n)], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
    ];
    fixture(c, vec![assign(c, "Y", product, &sq)], "Float64", slots)
}

#[test]
fn a_library_result_read_twice_is_stored_flat_at_25_elements() {
    for text in written_flat(&solve_read_twice(5)) {
        assert!(!text.contains("aether::rt::store("), "{text}");
    }
}

#[test]
fn a_truth_table_of_20_elements_a_held_select_reads_is_inline() {
    for text in written_flat(&select_of_a_held_value(20)) {
        assert!(text.contains(".data()[hawk_lk] ? "), "{text}");
        assert!(!text.contains("hawk_tb"), "{text}");
    }
    for text in written_flat(&select_of_a_held_value(65)) {
        assert!(text.contains("static const bool hawk_tb"), "{text}");
    }
}

#[test]
fn the_transpose_a_flat_product_reads_is_a_value_of_its_own() {
    for text in written_flat(&product_of_a_transpose(5)) {
        assert!(!text.contains("= ;"), "{text}");
        assert!(!text.contains("aether::rt::mat"), "{text}");
    }
}

#[test]
fn a_constant_vector_of_65_is_a_static_table_and_one_of_64_is_inline() {
    for text in written_flat(&sum_with_a_constant_vector(65)) {
        assert!(text.contains("static const Real hawk_tb"), "{text}");
    }
    for text in written_flat(&sum_with_a_constant_vector(64)) {
        assert!(!text.contains("static const Real hawk_tb"), "{text}");
    }
}

/// Oracle: a plane of 17 to 64 elements is read where it lies, whatever the thread keeps flat: the full sum of an input matrix
/// is `aether::rt::sum`, a mutable plane the unit also writes is the sample's proxy, not a copy.
#[test]
fn a_plane_of_25_elements_is_read_where_it_lies() {
    for text in written(&elementwise(5)) {
        assert!(text.contains("aether::rt::sum(mtx_A_i)"), "{text}");
    }
    for text in written(&held_select_of_a_mutable(20)) {
        assert!(text.contains("const auto mut_bf_i = mut_bf[i];"), "{text}");
    }
    for text in written(&transposed_in_place(5)) {
        assert!(text.contains("const auto mut_A_i = mut_A[i];"), "{text}");
    }
}

/// The same 25 elements are one library expression when the thread keeps the matrix and an element loop when the plan holds it:
/// the form is the placement (`by_element_in_the_thread`), the rolling rule only says where a loop over what is written by
/// element is rolled.
#[test]
fn a_matrix_of_25_is_one_expression_in_the_thread_and_a_loop_when_held() {
    for text in written(&elementwise(5)) {
        assert!(has_no_element_loop(&text), "{text}");
    }
    for text in written(&held_outer(5)) {
        assert!(!has_no_element_loop(&text), "{text}");
    }
}

/// The host texts the flat loops once moved, by the FNV-1a digest of the text the host writes with the flat limit the wing states
/// (none): the text it wrote before the flat loops, with the scratch layout the host unit carries since.
const HOST_TEXTS_BEFORE_THE_FLAT_LOOPS: [(&str, u64); 19] = [
    ("outer", 0xf13a354b27c970ae),
    ("spread", 0x89241df8be85d7ae),
    ("least squares in a step 10 x 8", 0xcc0c9f2da2f5d41c),
    ("where 5 x 5", 0x1ce2013d59540f84),
    ("where 6 x 4", 0x76fc350a3c22d8c8),
    ("least squares in a step 6 x 4", 0x4c52c41f9efcee5c),
    ("gram cholesky 5", 0xa51f1f3e71fefadc),
    ("gram cholesky 6", 0x22c50ba9efd40b36),
    ("gram cholesky 7", 0x979467f37a4bac22),
    ("gram cholesky 8", 0x5d73f03f5f536cb1),
    ("table stepping 5 false", 0x949f4222ab75e2d0),
    ("table stepping 8 false", 0x9cb11be786e81628),
    ("table stepping 8 true", 0xad9848443e984fff),
    ("cholesky reverse 5", 0x2d2d5d86838790bf),
    ("cholesky forward 5", 0xe733b776dc287109),
    ("cholesky reverse 8", 0xf583b8fc4aa85c0c),
    ("cholesky forward 8", 0x885e2356eb9ae5a9),
    ("truth select 5", 0x23d9d3dc839af3f0),
    ("truth select 8", 0x10da1a3987cc76f6),
];

/// Oracle: the text of the host wing before the flat loops: the host states no flat limit, so a value the thread keeps rolls from
/// the rolling threshold as it did, and the host text of each kernel the flat loops moved has the digest it had.
#[test]
fn the_host_text_of_the_kernels_the_flat_loops_moved_is_the_text_it_was_before() {
    let fnv = |text: &str| {
        text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    };
    let fixtures = every_held_fixture();
    for (name, digest) in HOST_TEXTS_BEFORE_THE_FLAT_LOOPS {
        let (_, f) = fixtures.iter().find(|(n, _)| n == name).expect(name);
        let [host, _] = texts(f);
        assert_eq!(
            fnv(&host.unwrap_or_else(|why| panic!("{name}: {}", why.reason))),
            digest,
            "{name}"
        );
    }
}

const COUPLED_STATE_BITS: u64 = 14748406994151408421;

/// The host unit of the finishing stepping kernel over a state of `width` reals, with what the writer states of its scratch.
fn coupled_state(width: i64) -> aether_writers::unit::entry::Written {
    let f = state_stepping(&[width]);
    render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason))
}

/// The bits of what the stepping kernel gives over `samples` samples of a state of `width` reals, through the driver that hands
/// the entry a buffer of the stated bytes.
fn coupled_state_bits(test: &str, width: i64, samples: usize) -> u64 {
    let x0: Vec<f64> = (0..width as usize * samples)
        .map(|k| ((k * 5 + 3) % 11) as f64 * 0.25 - 1.0)
        .collect();
    let host = coupled_state(width);
    let got = build_and_run(test, &host.text, &state_driver(&x0, samples), &[]);
    got.iter().fold(0xcbf2_9ce4_8422_2325, |hash, x| {
        (hash ^ x.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Oracle: the text before the scratch existed (the same driver, three samples, the state of 2048 reals the old tile rule built
/// at the tile it chose): its values by their FNV-1a digest.
#[test]
fn a_coupled_state_of_four_by_five_hundred_twelve_builds_and_runs_with_the_bits_it_had() {
    assert_eq!(
        coupled_state_bits("coupled_2048", 2048, 3),
        COUPLED_STATE_BITS
    );
}

/// Oracle: the compiler. The unit states in its facts the bytes the text exports as `<entry>_scratch_bytes`.
#[test]
fn the_scratch_bytes_the_text_exports_are_the_bytes_the_unit_states() {
    let host = coupled_state(2048);
    let stated = host
        .facts
        .host_scratch_bytes
        .expect("a host text states its scratch");
    assert!(stated >= 2048 * 8, "{stated}");
    let main = "\nint main() {\n    std::printf(\"%llu\\n\", static_cast<unsigned long long>(k_host_scratch_bytes));\n    return 0;\n}\n";
    let got = build_and_run("scratch_symbol", &host.text, main, &[]);
    assert_eq!(got, vec![stated as f64]);
}

/// Compiles `text` for syntax and the compiler's own checks; the compiler's messages when it refuses.
fn compile_refusal(test: &str, text: &str) -> Option<String> {
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the host unit is built with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("aether_plant_{test}"));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("k.cpp");
    std::fs::write(&source, text).unwrap();
    let mut build = std::process::Command::new(cxx);
    build
        .args(["-std=c++20", "-fsyntax-only", "-DAETHER_CPP_MODE"])
        .arg(format!("-I{aether}"))
        .arg(format!("-I{eagle}"))
        .arg(format!("-I{aether}/tests/facts/cpu"));
    if let Ok(raptor) = std::env::var("RAPTOR_IR") {
        build.arg(format!("-I{raptor}/rs/core/include"));
    }
    let built = build.arg(&source).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    (!built.status.success()).then(|| String::from_utf8_lossy(&built.stderr).into_owned())
}

/// Oracle: the compiler. A slot the compiled type does not fit in, planted into the text of a unit that compiles, is refused at
/// compile time by the slot's own check.
#[test]
fn a_slot_too_small_for_its_type_fails_to_compile() {
    let text = coupled_state(2048).text;
    assert_eq!(compile_refusal("slot_whole", &text), None);
    let at = text
        .find("static_assert(sizeof(")
        .expect("the text checks its slots");
    let line_end = at + text[at..].find(" <= ").unwrap();
    let after = line_end + 4;
    let digits = text[after..].find(|c: char| !c.is_ascii_digit()).unwrap();
    let planted = format!("{}1{}", &text[..after], &text[after + digits..]);
    let refused = compile_refusal("slot_small", &planted).expect("a slot of one byte compiles");
    assert!(refused.contains("does not fit its slot"), "{refused}");
}

/// Oracle: the compiler. A value wider than the stack threshold left as an `auto` local is refused at compile time by the check
/// the writer puts beside each local that stays on the stack.
#[test]
fn a_wide_auto_value_left_on_the_stack_fails_to_compile() {
    let found = every_held_fixture().into_iter().find_map(|(_, f)| {
        let [host, _] = texts(&f);
        host.ok().filter(|text| text.contains("host stack: "))
    });
    let text = found.expect("a fixture keeps a narrow value on the stack");
    assert_eq!(compile_refusal("auto_narrow", &text), None);
    let check = text
        .find("static_assert(sizeof(")
        .map(|_| ())
        .and(text.find("host stack: "))
        .unwrap();
    let start = text[..check].rfind("const auto ").unwrap();
    let eq = start + text[start..].find(" = ").unwrap();
    let end = eq + text[eq..].find("; static_assert").unwrap();
    let planted = format!(
        "{} = aether::Item<Real, 65>{{}}{}",
        &text[..eq],
        &text[end..]
    );
    let refused = compile_refusal("auto_wide", &planted).expect("a wide auto compiles");
    assert!(refused.contains("host stack: "), "{refused}");
}

/// Oracle: the compiler. A state of 512 reals takes at most the stack bound in every frame of its object and the bound for the
/// object, at -O0 and -O3, every line static.
#[test]
fn a_coupled_state_keeps_its_stack_under_the_bound_at_both_levels() {
    let text = coupled_state(512).text;
    for level in ["-O0", "-O3"] {
        let usage = stack_usage(&format!("coupled_stack{level}"), &text, level);
        assert!(
            usage.iter().all(|u| u.1 <= HOST_FUNCTION_STACK_BYTES),
            "{level}: {usage:?}"
        );
        let entry = usage.iter().find(|u| u.0.contains("k_host")).unwrap().1;
        let others = usage
            .iter()
            .filter(|u| !u.0.contains("k_host"))
            .map(|u| u.1)
            .max()
            .unwrap_or(0);
        assert!(entry + others <= OBJECT_STACK_BYTES, "{level}: {usage:?}");
    }
}

/// Oracle: the compiler. A kernel whose rows are all within the wing's stack bound holds nothing in scratch: the unit states 0
/// bytes and the text exports the same figure.
#[test]
fn a_kernel_with_only_narrow_rows_states_no_scratch_and_exports_the_figure() {
    let f = pair_sum(8);
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    assert_eq!(host.facts.host_scratch_bytes, Some(0), "{}", host.text);
    assert!(
        host.text
            .contains("k_host_scratch_bytes = hawk_scratch_total"),
        "{}",
        host.text
    );
    assert!(
        host.text.contains("hawk_scratch_total = 0;"),
        "{}",
        host.text
    );
}

/// Oracle: the text before host scratch spelled the loads of a state of 8 reals (64 bytes, within the wing's 256) as values of the
/// function, `const aether::Item<Real, 8> x = lane_get<...>(...)`; so does the text now, and no slot holds one.
#[test]
fn the_row_loads_of_a_narrow_state_are_values_of_the_function_not_slots() {
    let text = coupled_state(8).text;
    let loads: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("hawk_abi::lane_get<aether::Item<Real, 8>"))
        .collect();
    assert!(loads.len() >= 2, "{text}");
    assert!(
        loads
            .iter()
            .all(|l| l.trim_start().starts_with("const aether::Item<Real, 8> ")),
        "{loads:?}"
    );
    assert!(!text.contains("hawk_type_hawk_v"), "{text}");
}

/// Oracle: by hand, the matrices, the factor and its work of an eigendecomposition of order 9 are a few KiB, under the 32 KiB a
/// function keeps: the host text of the stepping kernel has no scratch slot and its unit states 0 bytes.
#[test]
fn the_text_of_an_eigendecomposition_of_order_9_has_no_slot() {
    let fixtures = every_held_fixture();
    for name in ["Eigh stepping 9", "EighValues stepping 9"] {
        let (_, f) = fixtures.iter().find(|(n, _)| n == name).expect(name);
        let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{name}: {}", why.reason));
        assert!(
            !host.text.contains("scratch_at(hawk_scratch"),
            "{name}: {}",
            host.text
        );
        assert_eq!(host.facts.host_scratch_bytes, Some(0), "{name}");
    }
}

/// `Z = sum over j of (A + B) * (A + j)` over the 3 x 3 inputs `A` and `B`, `terms` terms deep: a sum of matrix values the host
/// writes as one lazy expression of the library.
fn deep_matrix_sum(terms: usize) -> Fixture {
    let (c, sq) = (kinds(), [3, 3]);
    let a = square(c, "A", 0, 3);
    let b = square(c, "B", 1, 3);
    let ab = typed(c, "add", &[a, b], "");
    let mut sum = typed(c, "mul", &[ab, a], "");
    for j in 1..terms {
        let k = make(c, "Const", "f64", &[], &format!("(('literal', {j}.5),)"));
        let shifted = typed(c, "add", &[a, k], "");
        sum = typed(c, "add", &[sum, typed(c, "mul", &[ab, shifted], "")], "");
    }
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Z", 2, &sq),
    ];
    fixture(c, vec![assign(c, "Z", sum, &sq)], "Float64", slots)
}

/// Oracle: the compiler. A sum of many matrix values is a lazy expression whose own object is as wide as every operand it holds by
/// value, however few bytes the matrix is; the host text of it compiles whatever the number of terms.
#[test]
fn a_lazy_sum_of_many_matrix_values_compiles_on_the_host() {
    for terms in [2, 8, 24] {
        let f = deep_matrix_sum(terms);
        let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("{terms}: {}", why.reason))
            .text;
        if let Some(refused) = compile_refusal(&format!("lazy_sum_{terms}"), &text) {
            panic!(
                "{terms} terms: {}\n{refused}",
                refused.lines().take(4).collect::<Vec<_>>().join("\n")
            );
        }
    }
}

/// The unit `w = sum(v)` of the loop of three trips from `v` the vector of 8 entries of the sample, whose step is `x_depth`,
/// `x_0 = v` and `x_k = x_(k-1) + x_(k-1)`: a body in which every value reads the one before it twice.
fn doubling_loop(depth: usize) -> Fixture {
    let c = kinds();
    let sample = make(c, "SampleIndex", "i32", &[], "()");
    let s = typed(c, "cast", &[sample], "'f64'");
    let v = shaped(
        c,
        "Op",
        "f64",
        &[8],
        &[s],
        "(('kind', 'splat'), ('literal', None))",
    );
    let looped = three_trips_of(c, (v, &[8]), |m| {
        (0..depth).fold(m, |x, _| typed(c, "add", &[x, x], ""))
    });
    let w = typed(c, "sum", &[looped], "");
    fixture(
        c,
        vec![assign(c, "w", w, &[])],
        "Float64",
        vec![slot(Role::Mutable, "w", Dtype::F64, 0)],
    )
}

/// Oracle: the writers' own bound. Whether a value of a loop's body reads a held value is asked once per node, so a body in
/// which every value reads the one before it twice is written in time linear in its depth, on both writers; asked afresh
/// at every read, a depth of 40 takes 2^40 questions.
#[test]
fn a_loop_body_whose_values_each_read_the_one_before_twice_is_written_in_seconds() {
    let (done, finished) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        if finished
            .recv_timeout(std::time::Duration::from_secs(30))
            .is_err()
        {
            // the test harness captures the test's own prints, and an exit discards them: the line goes to the stream itself
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "the render of a 40-deep loop body did not return within 30 s"
            );
            std::process::exit(101);
        }
    });
    let f = doubling_loop(40);
    render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    done.send(()).unwrap();
    watchdog.join().unwrap();
}

/// The first line of a host text that assigns to a name its latest declaration made `const`.
fn assigned_constant(text: &str) -> Option<String> {
    let mut constant: std::collections::HashMap<&str, bool> = std::collections::HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        let Some((head, _)) = line.split_once(" = ").filter(|_| !line.starts_with("for ")) else {
            continue;
        };
        let name = head.rsplit(' ').next().unwrap_or(head);
        if head.contains(' ') && !head.contains('(') && !head.contains('[') {
            constant.insert(name, line.starts_with("const "));
        } else if constant.get(name) == Some(&true) {
            return Some(line.to_string());
        }
    }
    None
}

/// Oracle: the compiler's rule that a constant is not assigned. No host text of a held fixture assigns to a local it declared
/// `const`, whether the local sits among the function's locals or in its scratch.
#[test]
fn no_host_text_of_a_held_fixture_assigns_to_a_constant() {
    let mut found = vec![];
    for (name, f) in every_held_fixture() {
        let Ok(text) =
            render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).map(|r| r.text)
        else {
            continue;
        };
        if let Some(line) = assigned_constant(&text) {
            found.push(format!("{name}: {line}"));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// `X = (A + B)` with the element `K` of it set to 7, over a vector of `n` reals.
fn last_element_set(n: i64) -> Fixture {
    let (c, line) = (kinds(), [n]);
    let read = |name: &str, index: i64| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))");
        shaped(c, "Leaf", "f64", &line, &[], &fields)
    };
    let sum = typed(c, "add", &[read("A", 0), read("B", 1)], "");
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'K'), ('quantity', None), ('wire_index', 3), ('sorted', False))";
    let at = shaped(c, "Leaf", "i32", &[], &[], fields);
    let seven = make(c, "Const", "f64", &[], "(('literal', 7.0),)");
    let set = shaped(
        c,
        "Op",
        "f64",
        &line,
        &[sum, at, seven],
        "(('kind', 'set_component_at'),)",
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &line),
        wide(Role::PlaneIn, "B", 1, &line),
        wide(Role::Mutable, "X", 2, &line),
        slot(Role::PlaneIn, "K", Dtype::integer("i32"), 3),
    ];
    fixture(c, vec![assign(c, "X", set, &line)], "Float64", slots)
}

/// `X = (A + T) (A + 2 T)` with `T` the transpose of `A`, over `n x n` matrices: the transpose and the sums are read twice, so each
/// is a local of the text, a lazy object as wide as the matrix and more.
fn transposed_sums(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let t = typed(c, "transpose", &[a], "");
    let two = make(c, "Const", "f64", &[], "(('literal', 2.0),)");
    let s = typed(c, "add", &[a, t], "");
    let u = typed(c, "add", &[a, typed(c, "mul", &[t, two], "")], "");
    let product = typed(c, "mul", &[s, u], "");
    let sum = typed(c, "add", &[product, typed(c, "mul", &[s, t], "")], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
    ];
    fixture(c, vec![assign(c, "X", sum, &sq)], "Float64", slots)
}

/// `X = S + S^T` with `S` the scalar-chosen matrix `a > 0 ? (A + A^T) / 2 : 0`, over `n x n` matrices: the choice is read twice, so
/// it is a local of the text and a copy of it is a local too.
fn chosen_symmetric(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 2), ('sorted', False))";
    let k = shaped(c, "Leaf", "f64", &[], &[], fields);
    let zero = make(c, "Const", "f64", &[], "(('literal', 0.0),)");
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let cond = typed(c, "gt", &[k, zero], "");
    let mean = typed(
        c,
        "mul",
        &[
            typed(c, "add", &[a, typed(c, "transpose", &[a], "")], ""),
            half,
        ],
        "",
    );
    let nothing = shaped(
        c,
        "Op",
        "f64",
        &sq,
        &[zero],
        "(('kind', 'splat'), ('literal', (0, 0)))",
    );
    let chosen = shaped(c, "Select", "f64", &sq, &[cond, mean, nothing], "()");
    let sum = typed(
        c,
        "add",
        &[chosen, typed(c, "transpose", &[chosen], "")],
        "",
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "X", 1, &sq),
        slot(Role::PlaneIn, "k", Dtype::F64, 2),
    ];
    fixture(c, vec![assign(c, "X", sum, &sq)], "Float64", slots)
}

/// Oracle: the rule that no object of inferred type is left past the stack bound. Every constant of inferred type in a host text
/// (a node of the graph, a copy of another local, an operator over locals, a call's result) is written through the helper that
/// evaluates an expression wider than the bound into its item; the guard line after it is the compiler's check of the rest.
#[test]
fn every_constant_of_inferred_type_in_a_host_text_is_written_through_the_bound() {
    let mut bare = vec![];
    let mut fixtures = every_held_fixture();
    fixtures.push(("a chosen symmetric part".into(), chosen_symmetric(6)));
    fixtures.push(("transposed sums".into(), transposed_sums(6)));
    for (name, f) in fixtures {
        let Ok(text) =
            render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).map(|r| r.text)
        else {
            continue;
        };
        for line in text.lines().map(str::trim) {
            let Some(rest) = line.strip_prefix("const auto ") else {
                continue;
            };
            let Some((_, value)) = rest.split_once(" = ") else {
                continue;
            };
            let value = value.split(';').next().unwrap_or(value);
            let item = value.contains(".get()")
                || value.contains(".eval()")
                || (value.ends_with(']') && !value.contains('('))
                || ["aether::Item<", "aether::constant<", "view_item<"]
                    .iter()
                    .any(|made| value.contains(made));
            if line.contains("static_assert(sizeof(")
                && !item
                && !value.starts_with("hawk_abi::bounded<")
            {
                bare.push(format!("{name}: {line}"));
            }
        }
    }
    assert!(bare.is_empty(), "{}", bare[..bare.len().min(8)].join("\n"));
}

/// Oracle: the compiler. The host text of every held fixture compiles, so a local form written only in some functions (a wide
/// carry kept as a local, a value a later line assigns) is held to the compiler's own rules where it is written.
#[test]
fn the_host_text_of_every_held_fixture_compiles() {
    let mut fixtures = every_held_fixture();
    // a carry the loop's own variable holds, wide and narrow, whose elements a trip writes
    fixtures.push((
        "a wide carry written by element".into(),
        doubled_by_element_held(64, false),
    ));
    fixtures.push((
        "a narrow carry written by element".into(),
        doubled_by_element_held(8, false),
    ));
    // the derivatives of a factor, whose first-level nodes and copies of them are lazy objects wider than a stack value
    for n in 2..=9 {
        for reverse in [false, true] {
            fixtures.push((
                format!("a factor derivative {n} {reverse}"),
                cholesky_derivative(n, reverse),
            ));
        }
    }
    // a transpose and sums over it, read twice, as wide as a stack value or wider
    for n in [3, 4, 5, 6, 7] {
        fixtures.push((format!("transposed sums of order {n}"), transposed_sums(n)));
    }
    for n in [3, 5, 6, 7] {
        fixtures.push((
            format!("a chosen symmetric part of order {n}"),
            chosen_symmetric(n),
        ));
    }
    // a wide value one element of which is set
    fixtures.push((
        "a wide value with an element set".into(),
        last_element_set(64),
    ));
    fixtures.push((
        "a narrow value with an element set".into(),
        last_element_set(8),
    ));
    let refused: Vec<String> = fixtures
        .into_iter()
        .enumerate()
        .filter_map(|(k, (name, f))| {
            let text = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
                .ok()?
                .text;
            let why = compile_refusal(&format!("held_all_{k}"), &text)?;
            Some(format!(
                "{name}: {}",
                why.lines().find(|l| l.contains("error")).unwrap_or("")
            ))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// Oracle: the slot lines of a host text. A value built in a slot is written through the bound of its own slot, the bytes the layout
/// gave it, so a lazy expression that fits the slot stays lazy and only one wider than its slot is evaluated into its item.
#[test]
fn a_value_built_in_a_slot_is_bounded_by_its_slot_and_not_by_zero() {
    for (name, f) in every_held_fixture() {
        let Ok(text) =
            render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).map(|r| r.text)
        else {
            continue;
        };
        assert!(!text.contains("bounded<0>"), "{name}");
    }
    let f = every_held_fixture()
        .into_iter()
        .find(|(n, _)| n == "least squares 10x8")
        .expect("the fixture")
        .1;
    let [host, _] = texts(&f);
    let host = host.unwrap();
    assert!(
        host.contains("const auto t1 = hawk_abi::bounded<640>(hz0.transpose());"),
        "{host}"
    );
}

/// `v = maximum(minimum(a, b), d)` over three 3-vectors, and `E = maximum(A, s)` and `F = minimum(s, A)` over a 2 x 2 matrix
/// `A` and a scalar `s`.
fn keeping_extrema() -> Fixture {
    let (c, line, sq) = (kinds(), [3], [2, 2]);
    let a = plane_of(c, "a", 0, &line);
    let b = plane_of(c, "b", 1, &line);
    let d = plane_of(c, "d", 2, &line);
    let m = plane_of(c, "A", 3, &sq);
    let s = plane_of(c, "s", 4, &[]);
    let v = typed(c, "maximum", &[typed(c, "minimum", &[a, b], ""), d], "");
    let e = typed(c, "maximum", &[m, s], "");
    let f = typed(c, "minimum", &[s, m], "");
    let slots = vec![
        wide(Role::PlaneIn, "a", 0, &line),
        wide(Role::PlaneIn, "b", 1, &line),
        wide(Role::PlaneIn, "d", 2, &line),
        wide(Role::PlaneIn, "A", 3, &sq),
        slot(Role::PlaneIn, "s", Dtype::F64, 4),
        wide(Role::Mutable, "v", 5, &line),
        wide(Role::Mutable, "E", 6, &sq),
        wide(Role::Mutable, "F", 7, &sq),
    ];
    let sinks = vec![
        assign(c, "v", v, &line),
        assign(c, "E", e, &sq),
        assign(c, "F", f, &sq),
    ];
    fixture(c, sinks, "Float64", slots)
}

/// Oracle: the component-wise forms of the math header that keep a missing value, `aether::cwiseMaximum` and `cwiseMinimum`,
/// in both texts; never `cwiseMax` or `cwiseMin`, which drop one. The inner call is held in a local of its own, as every
/// operand that is not a name, and a scalar on the left is broadcast to the matrix's extents.
#[test]
fn a_vector_and_matrix_maximum_and_minimum_keep_a_missing_value_component_wise() {
    for text in written(&keeping_extrema()) {
        assert_eq!(
            lines_with(&text, "aether::cwiseMinimum(vin_a_i, vin_b_i)").len(),
            1,
            "{text}"
        );
        for line in [
            "mut_v[i] = aether::cwiseMaximum(hz0, vin_d_i);",
            "mut_E[i] = aether::cwiseMaximum(mtx_A_i, psc_s_i);",
            "mut_F[i] = aether::cwiseMinimum(hz1, mtx_A_i);",
        ] {
            assert_eq!(lines_with(&text, line).len(), 1, "{line}\n{text}");
        }
        for dropping in ["cwiseMax(", "cwiseMin("] {
            assert_eq!(lines_with(&text, dropping).len(), 0, "{text}");
        }
    }
}

/// `W = B` scaled by one, then `for j in range(3): W = W W`: the value after the loop, `B^8`, over `n x n` matrices that the
/// thread keeps as items of its own.
fn squared_three_times(c: RxCtxPtr, b: u32, n: i64) -> u32 {
    let sq = [n, n];
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        &sq,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'w'))",
    );
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let init = typed(c, "mul", &[one, b], "");
    let next = typed(c, "mm", &[carry, carry], "");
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
    shaped(c, "LoopValue", "f64", &sq, &[lp], "(('literal', 0),)")
}

/// `X = A` scaled by one, `Y = X B`, `W = B^8` by a loop, `Z = W X` over `n x n` matrices: the library call after the loop
/// reads `X` again, which a call before the loop already held in a copy of its own.
fn product_read_again_after_a_loop(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let x = typed(c, "mul", &[one, a], "");
    let y = typed(c, "mm", &[x, b], "");
    let z = typed(c, "mm", &[squared_three_times(c, b, n), x], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
        wide(Role::Mutable, "Z", 3, &sq),
    ];
    let sinks = vec![assign(c, "Y", y, &sq), assign(c, "Z", z, &sq)];
    fixture(c, sinks, "Float64", slots)
}

/// `X = A` scaled by one, `S = X B + B X`, `W = B^8` by a loop, `Y = S`, `Z = W` over `n x n` matrices: the sum is made
/// before the loop over its two products, each held in a local of its own, and stored after it.
fn sum_of_products_stored_after_a_loop(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let (a, b) = (square(c, "A", 0, n), square(c, "B", 1, n));
    let one = make(c, "Const", "f64", &[], "(('literal', 1.0),)");
    let x = typed(c, "mul", &[one, a], "");
    let s = typed(
        c,
        "add",
        &[typed(c, "mm", &[x, b], ""), typed(c, "mm", &[b, x], "")],
        "",
    );
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
        wide(Role::Mutable, "Z", 3, &sq),
    ];
    let sinks = vec![
        assign(c, "Y", s, &sq),
        assign(c, "Z", squared_three_times(c, b, n), &sq),
    ];
    fixture(c, sinks, "Float64", slots)
}

/// The product `L R` of two row-major `n x n` matrices.
fn matrix_product(l: &[f64], r: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n).map(|k| l[i * n + k] * r[k * n + j]).sum();
        }
    }
    out
}

/// The planes `A`, `B`, `Y`, `Z` of `n x n` matrices over two samples after the host unit of `f` ran, and the inputs given.
fn two_loop_run(test: &str, f: &Fixture, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (samples, size) = (2, n * n * 2);
    let (a, b) = (small(size, 3), small(size, 5));
    let planes = [
        ("A", false, a.clone()),
        ("B", false, b.clone()),
        ("Y", false, vec![0.0; size]),
        ("Z", false, vec![0.0; size]),
    ];
    let got = run(test, f, &plane_driver(&planes, samples));
    (
        a,
        b,
        got[2 * size..3 * size].to_vec(),
        got[3 * size..4 * size].to_vec(),
    )
}

/// Oracle: the products of small integers computed here entry by entry are exact (every partial sum stays below 2^53), so
/// any order of a sum gives these bits. At 5 x 5 the copy of `X` held for the product before the loop is not in scope after
/// it: the product after the loop reads `X` across the cut.
#[test]
fn a_value_held_for_a_product_before_a_loop_is_read_again_after_the_loop() {
    let (n, samples) = (5, 2);
    let f = product_read_again_after_a_loop(n as i64);
    let (a, b, y, z) = two_loop_run("read_again_after_a_loop", &f, n);
    for s in 0..samples {
        let (a, b) = (sample_of(&a, s, samples), sample_of(&b, s, samples));
        let mut w = b.clone();
        for _ in 0..TRIPS {
            w = matrix_product(&w, &w, n);
        }
        assert_eq!(
            sample_of(&y, s, samples),
            matrix_product(&a, &b, n),
            "Y, sample {s}"
        );
        assert_eq!(
            sample_of(&z, s, samples),
            matrix_product(&w, &a, n),
            "Z, sample {s}"
        );
    }
}

/// Oracle: as above, exact products of small integers. At 2 x 2, at the fixture's fold threshold, a product is an
/// expression, so each product of the sum is held in a local before the loop and the sum is stored after it: each local
/// crosses the cut with the type of its product.
#[test]
fn a_sum_of_products_made_before_a_loop_and_stored_after_it_is_written_and_gives_the_sum() {
    let (n, samples) = (2, 2);
    let f = sum_of_products_stored_after_a_loop(n as i64);
    let (a, b, y, z) = two_loop_run("sum_stored_after_a_loop", &f, n);
    for s in 0..samples {
        let (a, b) = (sample_of(&a, s, samples), sample_of(&b, s, samples));
        let mut w = b.clone();
        for _ in 0..TRIPS {
            w = matrix_product(&w, &w, n);
        }
        let sum: Vec<f64> = matrix_product(&a, &b, n)
            .iter()
            .zip(matrix_product(&b, &a, n))
            .map(|(l, r)| l + r)
            .collect();
        assert_eq!(sample_of(&y, s, samples), sum, "Y, sample {s}");
        assert_eq!(sample_of(&z, s, samples), w, "Z, sample {s}");
    }
}

/// `C = A; for j in range(3): C = C B`, the carry held in `hd0` and each trip's product held in `hd1`, then `Y = C B` and
/// `Z = C A`, each held in a plane of its own: the value the loop leaves lies in the carry's slot (the plan's class for it is
/// in memory), read by two products after the loop.
fn carried_read_twice(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square(c, "A", 0, n);
    let b = square(c, "B", 1, n);
    let index = make(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'j'), ('bounds', None))",
    );
    let carry = shaped(
        c,
        "LoopCarry",
        "f64",
        &sq,
        &[],
        "(('depth', 0), ('slot', 0), ('name', 's'))",
    );
    let init = held(c, a, "hd0", &sq);
    let product = held(c, typed(c, "mm", &[carry, b], ""), "hd1", &sq);
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [carry].as_ptr(),
            1,
            [init].as_ptr(),
            [product].as_ptr(),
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
    let value = shaped(c, "LoopValue", "f64", &sq, &[lp], "(('literal', 0),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "Y", 2, &sq),
        wide(Role::Mutable, "Z", 3, &sq),
        held_slot("hd0", 4, n * n),
        held_slot("hd1", 5, n * n),
        held_slot("hd2", 6, n * n),
        held_slot("hd3", 7, n * n),
    ];
    let y = held(c, typed(c, "mm", &[value, b], ""), "hd2", &sq);
    let z = held(c, typed(c, "mm", &[value, a], ""), "hd3", &sq);
    fixture(
        c,
        vec![assign(c, "Y", y, &sq), assign(c, "Z", z, &sq)],
        "Float64",
        slots,
    )
}

/// The planes `A`, `B`, `Y`, `Z` and the held planes of `carried_read_twice` over two samples, the held ones untouched.
fn read_twice_planes() -> Vec<(&'static str, bool, Vec<f64>)> {
    let size = (WIDE * WIDE * 2) as usize;
    let mut planes = vec![
        ("A", false, small(size, 3)),
        ("B", false, small(size, 5)),
        ("Y", false, vec![0.0; size]),
        ("Z", false, vec![0.0; size]),
    ];
    for name in ["hd0", "hd1", "hd2", "hd3"] {
        planes.push((name, true, vec![0.0; size]));
    }
    planes
}

/// Oracle: `Y = A B^3 B` and `Z = A B^3 A` per sample, computed here entry by entry over small integers, so every sum is exact
/// in any order (each stays below 2^53). Both writers read the slot the loop leaves its value in where it lies: no item holds
/// the value on the stack, and no local is bound to the slot's view; on the host a cut lies between the loop and both readers.
#[test]
fn a_loop_value_left_in_its_held_slot_is_read_in_place_by_two_products_on_both_writers() {
    let (n, samples) = (WIDE as usize, 2);
    let f = carried_read_twice(WIDE);
    for (device, text) in written_by_writer(&f) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(lines_with(&text, "auto t"), Vec::<&str>::new(), "{text}");
        // each product reads the slot's view, and nothing writes the slot between the two readers of the loop's value
        let lines: Vec<&str> = text.lines().collect();
        let (y, z) = (", hawk_hd0_2, mtx_B_i);", ", hawk_hd0_2, mtx_A_i);");
        let products = lines_with(&text, "aether::rt::matMat(");
        assert!(
            products.iter().all(|line| line.contains(", hawk_hd0_2, ")),
            "{text}"
        );
        let writes = if device {
            written_into(true, "hd0")
        } else {
            "hawk_hd0_2.data()[hawk_lk] = ".into()
        };
        for (at, _) in lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.contains(z))
        {
            let before = lines[..at]
                .iter()
                .rposition(|line| line.contains(y))
                .expect("Y read first");
            assert!(
                lines[before..at].iter().all(|line| !line.contains(&writes)),
                "{text}"
            );
        }
        assert!(!lines_with(&text, z).is_empty(), "{text}");
    }
    let planes = read_twice_planes();
    let host = run("read_twice", &f, &plane_driver(&planes, samples));
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let device = build_and_run(
        "read_twice_device",
        &on_the_host(&device.text),
        &device_driver(&planes, samples, (0, samples)),
        &[],
    );
    let size = n * n * samples;
    for got in [host, device] {
        for s in 0..samples {
            let (a, b) = (
                sample_of(&planes[0].2, s, samples),
                sample_of(&planes[1].2, s, samples),
            );
            let mut c = a.clone();
            for _ in 0..TRIPS {
                c = matrix_product(&c, &b, n);
            }
            let (y, z) = (&got[2 * size..3 * size], &got[3 * size..4 * size]);
            assert_eq!(
                sample_of(y, s, samples),
                matrix_product(&c, &b, n),
                "Y, sample {s}"
            );
            assert_eq!(
                sample_of(z, s, samples),
                matrix_product(&c, &a, n),
                "Z, sample {s}"
            );
        }
    }
}
