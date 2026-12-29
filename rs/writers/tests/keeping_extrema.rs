//! The maximum and the minimum that keep a missing value are written by every writer as calls of their own, nested as the
//! program nests them, and the host text and the C text compute the rule of `aether::math::maximum` and `minimum`: not a number
//! when either operand is, else the larger or the smaller. The device text, which only a machine with a card runs, is held to
//! its spelling.
//!
//! The unit is `y = maximum(minimum(a0, a1), a2)`. Needs `CXX`, `CC`, `RAPTOR_IR` and `HAWK_EAGLE_INCLUDE` as `integers.rs` does.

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
use common::{leaf, op, slot, Fixture};
use std::path::{Path, PathBuf};
use std::process::Command;
use stored::stored;
use writer_device::Device;
use writer_host::Host;

/// The operand rows `(a0, a1, a2)`: ordinary values, a missing value in each place, and infinities of either sign.
const ROWS: [(&str, &str, &str); 8] = [
    ("1.0", "2.0", "0.0"),
    ("NAN", "2.0", "0.0"),
    ("1.0", "NAN", "0.0"),
    ("1.0", "2.0", "NAN"),
    ("INFINITY", "2.0", "3.0"),
    ("-INFINITY", "2.0", "-5.0"),
    ("1.0", "INFINITY", "INFINITY"),
    ("-1.0", "4.0", "-2.0"),
];

/// Oracle: the rule by hand, row by row. `fmax` and `fmin` instead give 2, 1 and 1 in the rows with a missing value.
const EXPECTED: [&str; 8] = ["1", "nan", "nan", "nan", "3", "-5", "inf", "-1"];

/// The unit `y = maximum(minimum(a0, a1), a2)`, or with `outer` and `inner` in place of the two kinds.
fn unit(outer: &str, inner: &str) -> Fixture {
    let slots = (0..3)
        .map(|j| slot(Role::PlaneIn, &format!("a{j}"), Dtype::F64, j + 1))
        .collect();
    stored("Float64", slots, |c, real| {
        let a: Vec<u32> = (0..3)
            .map(|j| leaf(c, "plane_in", &format!("a{j}"), real, j + 1))
            .collect();
        let smaller = op(c, inner, real, &[a[0], a[1]]);
        op(c, outer, real, &[smaller, a[2]])
    })
}

/// The environment's value of `name`.
fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run these tests"))
}

/// A fresh scratch folder for `test`.
fn scratch(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("keeping_extrema_{test}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds `sources` of `dir` with `compiler` and `flags`, runs the program and returns its printed lines; `text` is shown
/// when the build fails.
fn run(dir: &Path, compiler: &str, flags: &[String], sources: &[&str], text: &str) -> Vec<String> {
    let exe = dir.join("run");
    let built = Command::new(compiler)
        .args(flags)
        .args(sources.iter().map(|s| dir.join(s)))
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}\n{text}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(&exe).output().unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    String::from_utf8(ran.stdout)
        .unwrap()
        .lines()
        .map(String::from)
        .collect()
}

/// The rows as the initialisers of the planes `a0` to `a2`.
fn planes() -> String {
    let column = |j: usize| {
        ROWS.iter()
            .map(|r| [r.0, r.1, r.2][j])
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "    static double a0[8] = {{{}}};\n    static double a1[8] = {{{}}};\n    static double a2[8] = {{{}}};\n    \
         static double y[8];\n",
        column(0),
        column(1),
        column(2)
    )
}

/// The printing of `y`, one line per row; a missing value is printed as `nan` whatever its sign bit.
const PRINT: &str =
    "    for (int r = 0; r < 8; r++) { if (isnan(y[r])) printf(\"nan\\n\"); else printf(\"%g\\n\", y[r]); }\n    return 0;\n}\n";

/// Oracle: the spelling the math header states, one call per operation with the inner call as the outer one's first operand.
#[test]
fn a_nested_maximum_and_minimum_are_written_as_nested_calls_by_every_writer() {
    let f = unit("maximum", "minimum");
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).unwrap();
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()).unwrap();
    let c = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    for (writer, text) in [("host", &host.body), ("device", &device.body)] {
        assert!(
            text.contains("aether::math::maximum(aether::math::minimum("),
            "{writer}:\n{text}"
        );
    }
    // the C text names every value of a sample, its neighbours' included, so the inner call's value is the outer's operand
    for line in [
        "v2_0 = hawk_minimum(v0_0, v1_0);",
        "v4_0 = hawk_maximum(v2_0, v3_0);",
    ] {
        assert!(c.source.contains(line), "{line}\n{}", c.source);
    }
    for name in ["hawk_maximum", "hawk_minimum"] {
        let written = format!("static inline hawk_real_t {name}(hawk_real_t a, hawk_real_t b)");
        assert_eq!(c.source.matches(&written).count(), 1, "{}", c.source);
    }
    embedded_c::embedded_build("keeping_extrema", f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("{why}\n{}", c.source));
}

/// Oracle: a unit that takes neither has neither function written; its `fmax` and `fmin` stand where the two calls stood.
#[test]
fn a_unit_without_them_has_no_maximum_or_minimum_written_into_it() {
    let f = unit("max", "min");
    let c = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    for line in ["v2_0 = fmin(v0_0, v1_0);", "v4_0 = fmax(v2_0, v3_0);"] {
        assert!(c.source.contains(line), "{line}\n{}", c.source);
    }
    for name in ["hawk_maximum", "hawk_minimum"] {
        assert!(!c.source.contains(name), "{}", c.source);
    }
}

#[test]
fn a_nested_maximum_and_minimum_keep_a_missing_value_in_the_host_text() {
    let f = unit("maximum", "minimum");
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).unwrap();
    let dir = scratch("host");
    let mut call = "    eagle::plugin::ScalarHandle h[4];\n    double* data[4] = {y, a0, a1, a2};\n    void* params[4];\n".to_string();
    call += "    for (int j = 0; j < 4; j++) { h[j].data = data[j]; h[j].samples = 8; params[j] = &h[j]; }\n";
    call += "    k_host(params, 0, 8, 8);\n";
    let main = format!(
        "{}\n#include <cmath>\n#include <cstdio>\nusing std::isnan;\n{}",
        host.text,
        common::with_scratch(&format!("int main() {{\n{}{call}{PRINT}", planes()))
    );
    std::fs::write(dir.join("k.cpp"), &main).unwrap();
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let flags = vec![
        "-std=c++20".into(),
        "-O1".into(),
        "-DAETHER_CPP_MODE".into(),
        format!("-I{aether}"),
        format!("-I{}", env("HAWK_EAGLE_INCLUDE")),
        format!("-I{}/rs/core/include", env("RAPTOR_IR")),
    ];
    assert_eq!(
        run(&dir, &env("CXX"), &flags, &["k.cpp"], &host.text),
        EXPECTED
    );
}

#[test]
fn a_nested_maximum_and_minimum_keep_a_missing_value_in_the_c_text() {
    let f = unit("maximum", "minimum");
    let unit = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    let dir = scratch("c");
    std::fs::write(dir.join("k.h"), &unit.header).unwrap();
    std::fs::write(dir.join("k.c"), &unit.source).unwrap();
    let mut call = "    k_args_t args = {0};\n    args.mut_y = y;\n".to_string();
    for j in 0..3 {
        call += &format!("    args.psc_a{j} = a{j};\n");
    }
    call += "    if (k_c(&args, 0, 8, 8) != HAWK_OK) return 1;\n";
    let main = format!(
        "#include <math.h>\n#include <stdio.h>\n#include \"k.h\"\nint main(void) {{\n{}{call}{PRINT}",
        planes()
    );
    std::fs::write(dir.join("main.c"), main).unwrap();
    let flags = vec!["-std=c99".to_string(), "-O1".into(), "-lm".into()];
    assert_eq!(
        run(
            &dir,
            &std::env::var("CC").unwrap_or_else(|_| "cc".into()),
            &flags,
            &["k.c", "main.c"],
            &unit.source
        ),
        EXPECTED
    );
}
