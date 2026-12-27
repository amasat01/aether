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
use raptor_door::decl::{rx_ctx, rx_make, rx_make_op};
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
        slot(Role::Lookup, "hd0", Dtype::F64, 2),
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

/// `value` placed in the held plane `name`, as the held plan places it.
fn held(c: RxCtxPtr, value: u32, name: &str, shape: &[i64]) -> u32 {
    let plane = held_plane(c, name);
    let fields = format!("(('kind', 'resident'), ('literal', '{name}'))");
    shaped(c, "Op", "f64", shape, &[value, plane], &fields)
}

/// `X = (A B) (A B)` with `A B` held in `hd0` and the product read by the store held in `second`, as the held plan places
/// them; with `elementwise`, `A B` is `A * 2` instead.
fn held_products(n: i64, elementwise: bool, second: &str) -> Fixture {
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
        slot(Role::Lookup, "hd1", Dtype::F64, 4),
    ];
    fixture(c, vec![assign(c, "X", second, &sq)], "Float64", slots)
}

/// `A = transpose(A)` in place: the transpose reads the plane the store writes, so the held plan holds it in `hd0` and the
/// store copies it back.
fn transposed_in_place(n: i64) -> Fixture {
    let (c, sq) = (kinds(), [n, n]);
    let a = square_of(c, "mutable", "A", 0, n);
    let t = held(c, typed(c, "transpose", &[a], ""), "hd0", &sq);
    let slots = vec![
        wide(Role::Mutable, "A", 0, &sq),
        slot(Role::Lookup, "hd0", Dtype::F64, 1),
    ];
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
    for text in written(&held_products(WIDE, false, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        for (plane, writes) in [
            ("hd0", "(hawk_hd0_2, mtx_A_i, mtx_B_i);"),
            ("hd1", "(hawk_hd1_5, hawk_hd0_2, hawk_hd0_2);"),
        ] {
            let slice =
                format!("= aether::itemAt<aether::Item<Real, 33, 33>>(lut_{plane}.data() + ");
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
    for text in written(&held_products(WIDE, true, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(&text, "hawk_hd0_2.data()[hawk_lk] = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_lk < 1089; ++hawk_lk)"), "{text}");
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
    let mut text = String::from("\nint main() {\n");
    let mut params = vec![];
    for (name, lookup, values) in planes {
        let entries: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
        text += &format!(
            "    static double {name}[{}] = {{{}}};\n",
            values.len(),
            entries.join(", ")
        );
        text += &if *lookup {
            format!("    eagle::plugin::ScalarHandle h{name};\n    h{name}.data = {name};\n    h{name}.samples = {};\n", values.len())
        } else {
            let stride = values.len() / samples;
            format!("    eagle::plugin::GRefMirror h{name};\n    h{name}.data_ = {name};\n    h{name}.samples_ = {samples};\n    h{name}.compStride_ = {samples};\n    h{name}.deviceType_ = 1;\n    (void){stride};\n")
        };
        params.push(format!("&h{name}"));
    }
    text += &format!(
        "    std::int32_t n = {samples};\n    void* params[{}] = {{{}, &n}};\n    k_host(params, 0, {samples}, {samples});\n",
        params.len() + 1,
        params.join(", ")
    );
    for (name, _, values) in planes {
        text += &format!(
            "    for (int k = 0; k < {}; ++k) std::printf(\"%.17g\\n\", {name}[k]);\n",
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
        slots.push(slot(Role::Lookup, "hd0", Dtype::F64, 2));
        slots.push(slot(Role::Lookup, "hd1", Dtype::F64, 3));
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
        let loops = lines_with(&text, "mut_Y[i].at(hawk_lk / 33, hawk_lk % 33) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(
            loops[0].contains("mtx_A_i.at(hawk_lk / 33, hawk_lk % 33) + hawk_la0.data()[hawk_lk]"),
            "{text}"
        );
        assert_eq!(lines_with(&text, "mut_Y[i] = ").len(), 0, "{text}");
    }
}

#[test]
fn a_held_multiple_of_a_table_is_one_rolled_loop_reading_the_table_in_place() {
    for text in written(&with_table(WIDE, true)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(
            lines_with(&text, "static const Real hawk_tb").len(),
            1,
            "{text}"
        );
        let loops = lines_with(&text, ".data()[hawk_lk] = ");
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
    let value = shaped(c, "LoopValue", "f64", &sq, &[lp], "(('literal', 0),)");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
        slot(Role::Lookup, "hd1", Dtype::F64, 4),
    ];
    fixture(c, vec![assign(c, "X", value, &sq)], "Float64", slots)
}

#[test]
fn a_held_carry_lives_in_its_plane_across_trips_and_takes_each_next_value_from_the_other() {
    for text in written(&carried(WIDE, "hd1")) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        assert_eq!(lines_with(&text, "].get()"), Vec::<&str>::new(), "{text}");
        // the interchanged host form writes a trip in each of its segments, each copying by element
        let copies = lines_with(&text, ".data()[hawk_lk] = hawk_hd1_");
        assert!(!copies.is_empty(), "{text}");
        for copy in copies {
            assert!(
                copy.contains("hawk_lk < 1089; ++hawk_lk) hawk_hd0_2.data()[hawk_lk] = "),
                "{text}"
            );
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

/// The loop of the stepping fixtures over a mutable `x` of `n`: `x = step(1 x)` and `t = t + 1` each step until `t >= 3`;
/// returns the loop's value of `x`.
fn steps_until_three(c: RxCtxPtr, n: i64, step: impl Fn(u32) -> u32) -> u32 {
    let line = [n];
    let fields = "(('kind', 'prior_read'), ('role', 'mutable'), ('name', 'x'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
    let x0 = shaped(c, "Leaf", "f64", &line, &[], fields);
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
        &line,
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
    let next_x = step(typed(c, "mul", &[one, x], ""));
    let next_t = typed(c, "add", &[t, one], "");
    let ended = typed(c, "ge", &[next_t, end], "");
    let nexts = [next_x, next_t];
    let mut lp = u32::MAX;
    // SAFETY: every array holds live handles of the context and is as long as its count; `lp` receives the loop.
    let status = unsafe {
        rx_new_loop(
            c.raw(),
            index,
            [x, t].as_ptr(),
            2,
            [x0, zero].as_ptr(),
            nexts.as_ptr(),
            0,
            64,
            1,
            std::ptr::null(),
            0,
            &ended,
            nexts.as_ptr(),
            2,
            std::ptr::null(),
            0,
            std::ptr::null(),
            &mut lp,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    shaped(c, "LoopValue", "f64", &line, &[lp], "(('literal', 0),)")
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
    let value = steps_until_three(c, n, |scaled| typed(c, "mv", &[b, scaled], ""));
    let mut slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::Mutable, "x", 1, &line),
    ];
    if held_product {
        slots.push(slot(Role::Lookup, "hd0", Dtype::F64, 2));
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
fn a_33_by_33_value_no_plan_covers_is_refused_naming_the_kernel_and_the_value() {
    let (c, sq) = (kinds(), [WIDE, WIDE]);
    let a = square(c, "A", 0, WIDE);
    let b = square(c, "B", 1, WIDE);
    let product = typed(c, "mm", &[a, b], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &sq),
        wide(Role::PlaneIn, "B", 1, &sq),
        wide(Role::Mutable, "X", 2, &sq),
    ];
    let f = fixture(c, vec![assign(c, "X", product, &sq)], "Float64", slots);
    for text in texts(&f) {
        let why = text.expect_err("a refusal").reason;
        assert!(
            why.contains("kernel 'k': a value of 1089 elements (mm) that the plan holds nowhere"),
            "{why}"
        );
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

/// Oracle: a factorisation's value is its work struct, which the thread keeps and the library fills in place; a plan that
/// places it in a plane leaves no item of the factor's size on the stack, and its eigenvalues are read from the struct.
#[test]
fn a_held_factorisation_is_its_work_struct_and_takes_no_item_of_its_size() {
    let (c, n) = (kinds(), 8);
    let a = square(c, "A", 0, n);
    let eigh = typed(c, "eigh", &[a], "");
    // the plan's resident keeps the type of the value it places, the factor's tag with it
    let (plane, tag) = (held_plane(c, "hd0"), c"eigh_factor");
    let fields = "(('kind', 'resident'), ('literal', 'hd0'))";
    let (ops, mut factor) = ([eigh, plane], u32::MAX);
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.raw(),
            c"Op".as_ptr(),
            c"f64".as_ptr(),
            [n, n].as_ptr(),
            2,
            tag.as_ptr(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr().cast(),
            fields.len(),
            &mut factor,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    let values = typed(c, "eigh_w", &[factor], "");
    let slots = vec![
        wide(Role::PlaneIn, "A", 0, &[n, n]),
        wide(Role::Mutable, "w", 1, &[n]),
        slot(Role::Lookup, "hd0", Dtype::F64, 2),
    ];
    let f = fixture(c, vec![assign(c, "w", values, &[n])], "Float64", slots);
    for text in written(&f) {
        assert!(
            text.contains("aether::linalg::EighValues<Real, 8> hawk_lf0;"),
            "{text}"
        );
        assert!(!text.contains("aether::Item<Real, 8, 8>"), "{text}");
        assert!(text.contains("hawk_lf0.w"), "{text}");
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
        let loops = lines_with(&text, "mut_M[i].at(hawk_lk / 33, hawk_lk % 33) = ");
        assert_eq!(loops.len(), 1, "{text}");
        assert!(loops[0].contains("hawk_lk < 1089; ++hawk_lk)"), "{text}");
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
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
    let slice = "hawk_hd0_";
    let written: Vec<&str> = text
        .lines()
        .filter(|l| l.contains(slice) && l.contains(".data()[") && l.contains("] = "))
        .collect();
    assert!(!written.is_empty(), "{text}");
    assert!(
        text.contains(".data()[hawk_lk]") || text.contains(".data()[0]"),
        "{text}"
    );
    assert!(!text.contains("aether::rt::store(hawk_hd0_"), "{text}");
}

/// `r = v; for j in range(n): r[j] = 2 v[j]`, the carry `r` held in `hd0` and each next value, a write of one element, in
/// `hd1`, as the held plan places them.
fn doubled_by_element(n: i64) -> Fixture {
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
    let next = held(
        c,
        typed(c, "set_component_at", &[carry, index, entry], ""),
        "hd1",
        &line,
    );
    let init = held(c, v, "hd0", &line);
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
        slot(Role::Lookup, "hd0", Dtype::F64, 2),
        slot(Role::Lookup, "hd1", Dtype::F64, 3),
    ];
    let mut f = fixture(c, vec![assign(c, "X", value, &line)], "Float64", slots);
    // a store at a run-time index is costed for either width of the scalar
    f.unit.machine.select_weight.float32 = Some(1.5);
    f.unit.build.form.lean_width = Some(8);
    f
}

#[test]
fn a_held_carry_written_one_element_a_trip_is_stored_into_its_plane_and_takes_no_item() {
    for text in written(&doubled_by_element(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        // one element store into the carry's slice a trip (in each form the text holds), and no copy of the carry anywhere
        let stores: Vec<&str> = text
            .lines()
            .filter(|line| {
                line.trim_start().starts_with("hawk_hd0_2(hawk_k") && line.contains(") = ")
            })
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
        slot(Role::Lookup, "hd0", Dtype::F64, 4),
        slot(Role::Lookup, "hd1", Dtype::F64, 5),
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
    for text in written(&held_select_of_a_mutable(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(&text, "hawk_lk < 64; ++hawk_lk) hawk_hd0_");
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
        slot(Role::Lookup, "hd1", Dtype::F64, 4),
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
    let loops = lines_with(&text, "hawk_lk < 1089; ++hawk_lk) hawk_hd1_");
    assert!(!loops.is_empty(), "{text}");
    assert!(
        loops
            .iter()
            .all(|line| line.contains("hawk_hd0_") && line.contains(".data()[hawk_lk]")),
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
    ];
    fixture(c, vec![assign(c, "X", product, &line)], "Float64", slots)
}

#[test]
fn a_held_splat_is_its_scalar_written_into_its_slice_by_element() {
    for text in written(&held_splat(64)) {
        assert_eq!(items_on_the_stack(&text), Vec::<&str>::new(), "{text}");
        let loops = lines_with(&text, "hawk_lk < 64; ++hawk_lk) hawk_hd0_");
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
    for text in written(&product_of_a_sum(64)) {
        let items = items_on_the_stack(&text);
        assert!(
            items
                .iter()
                .any(|line| line.contains("aether::Item<Real, 64>")),
            "{text}"
        );
    }
}

#[test]
fn a_vector_past_the_threshold_a_library_makes_is_an_item_of_the_thread() {
    for text in written(&long_product(64)) {
        assert!(text.contains("aether::Item<Real, 64>"), "{text}");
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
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
    for (n, items) in [(8, 0), (4, 1)] {
        for text in written(&held_outer(n)) {
            // a doubled vector of at most `rolled_fold_min` elements is its own item, read by element
            assert_eq!(items_on_the_stack(&text).len(), items, "{text}");
            let loops = lines_with(&text, &format!("hawk_lk < {}; ++hawk_lk) hawk_hd0_", n * n));
            assert_eq!(loops.len(), 1, "{text}");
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
    let value = steps_until_three(c, n, |scaled| typed(c, "lu_solve", &[factor, scaled], ""));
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
#[test]
fn a_factorisation_each_step_reads_is_made_again_in_the_step_and_never_rides_with_its_sample() {
    for per_sample in [true, false] {
        let [host, _] = texts(&solve_stepping(16, per_sample))
            .map(|text| text.unwrap_or_else(|why| panic!("{}", why.reason)));
        // no row stores the work struct as a matrix, and no step reads one back
        assert!(!host.contains("Item<Real, 16, 16>(hawk_lf"), "{host}");
        assert!(
            !host.contains("<aether::Item<Real, 16, 16>, hawk_"),
            "{host}"
        );
        // the step fills its own work struct ahead of the solve that reads it
        let step = &host[host
            .find("hawk_abi::lane_get")
            .expect("a step reading its lanes")..];
        let fill = step
            .find("aether::linalg::lu<16>(")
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
        slot(Role::Lookup, "hd0", Dtype::F64, 4),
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
        slot(Role::Lookup, "hd0", Dtype::F64, 2),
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
    for n in [4i64, WIDE] {
        for text in written(&spread(n)) {
            assert_eq!(
                lines_with(&text, &format!("aether::Item<Real, {n}, {n}> ")),
                Vec::<&str>::new(),
                "{text}"
            );
            let loops = lines_with(&text, &format!("hawk_lk < {}; ++hawk_lk) hawk_hd0_", n * n));
            assert_eq!(loops.len(), 1, "{text}");
            // past the threshold the constant vector is its static table, as a constant matrix is
            let tables = lines_with(&text, "static const Real hawk_tb").len();
            assert_eq!(tables, usize::from(n == WIDE), "{text}");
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
        slot(Role::Lookup, "hd0", Dtype::F64, 5),
        slot(Role::Lookup, "hd1", Dtype::F64, 6),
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
        for text in written(&held_dispatch(WIDE, other)) {
            assert_eq!(
                lines_with(&text, "aether::Item<Real, 33, 33> "),
                Vec::<&str>::new(),
                "{other:?}\n{text}"
            );
            let copies = lines_with(&text, "hawk_lk < 1089; ++hawk_lk) hawk_hd1_");
            assert_eq!(copies.len(), 2, "{other:?}\n{text}");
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
        slot(Role::Lookup, "hd0", Dtype::F64, 3),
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
        for text in written(&computed_spread(n)) {
            assert_eq!(
                lines_with(&text, &format!("aether::Item<Real, {n}, {n}> ")),
                Vec::<&str>::new(),
                "{text}"
            );
            let loops = lines_with(&text, &format!("hawk_lk < {}; ++hawk_lk) hawk_hd0_", n * n));
            assert_eq!(loops.len(), 1, "{text}");
            assert!(loops[0].contains(".data()[hawk_lk / "), "{text}");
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
