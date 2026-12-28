//! A choice whose condition is itself a choice between truth values computes the same values through every writer: the author
//! text built as ordinary C++, the host text and the C text are each run over every combination of NaN and number in the two
//! tested operands; the device text, which only a machine with a card runs, is held to the property the values rest on: each
//! `?` of a written text stands in a parenthesised group of its own.
//!
//! The unit is `y = where(where(isnan(a0), isnan(a0), isnan(a1)), a2, a3)`. Needs `CXX`, `CC`, `RAPTOR_IR` and
//! `HAWK_EAGLE_INCLUDE` as `integers.rs` does.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Role};
use aether_writers::author::kernel_text;
use aether_writers::unit::wing::render_with;
use common::{leaf, make, op, slot, Fixture};
use std::path::{Path, PathBuf};
use std::process::Command;
use stored::stored;
use writer_device::Device;
use writer_host::Host;

/// The operand rows `(a0, a1)`, with `a2 = 2` and `a3 = 3` in every row.
const ROWS: [(&str, &str); 4] = [
    ("1.0", "1.0"),
    ("NAN", "1.0"),
    ("1.0", "NAN"),
    ("NAN", "NAN"),
];

/// Oracle: the program by hand: the inner choice is true exactly when `a0` or `a1` is NaN, which picks `a2`. Reading the text
/// as `isnan(a0) ? isnan(a0) : (isnan(a1) ? a2 : a3)` instead gives 1 for the rows where `a0` is NaN.
const EXPECTED: [&str; 4] = ["3", "2", "2", "2"];

/// The unit, over the planes `a0` to `a3`.
fn unit() -> Fixture {
    let slots = (0..4)
        .map(|j| slot(Role::PlaneIn, &format!("a{j}"), Dtype::F64, j + 1))
        .collect();
    stored("Float64", slots, |c, real| {
        let a: Vec<u32> = (0..4)
            .map(|j| leaf(c, "plane_in", &format!("a{j}"), real, j + 1))
            .collect();
        let first = op(c, "isnan", "bool", &[a[0]]);
        let second = op(c, "isnan", "bool", &[a[1]]);
        let either = make(c, "Select", "bool", &[first, first, second], "()");
        make(c, "Select", real, &[either, a[2], a[3]], "()")
    })
}

/// The environment's value of `name`.
fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run these tests"))
}

/// A fresh scratch folder for `test`.
fn scratch(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("nested_choices_{test}"));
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

/// The flags of a C++ build against the library, in the normal arm.
fn cxx_flags() -> Vec<String> {
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    vec![
        "-std=c++20".into(),
        "-O1".into(),
        "-DAETHER_CPP_MODE".into(),
        format!("-I{aether}"),
        format!("-I{}", env("HAWK_EAGLE_INCLUDE")),
        format!("-I{}/rs/core/include", env("RAPTOR_IR")),
    ]
}

/// The rows as the initialisers of the planes `a0` and `a1`.
fn planes() -> String {
    let first: Vec<&str> = ROWS.iter().map(|r| r.0).collect();
    let second: Vec<&str> = ROWS.iter().map(|r| r.1).collect();
    format!(
        "    static double a0[4] = {{{}}};\n    static double a1[4] = {{{}}};\n    static double a2[4] = {{2, 2, 2, 2}};\n    \
         static double a3[4] = {{3, 3, 3, 3}};\n    static double y[4];\n",
        first.join(", "),
        second.join(", ")
    )
}

/// The printing of `y`, one line per row.
const PRINT: &str = "    for (int r = 0; r < 4; r++) printf(\"%g\\n\", y[r]);\n    return 0;\n}\n";

/// Whether every `?` of `text` stands alone in its parenthesised group, or alone at the outside of its line (the right side of
/// a statement): a choice used as an operand cannot then take a neighbouring operand into itself.
fn each_choice_is_grouped(text: &str) -> bool {
    text.lines().all(|line| {
        let (mut open, mut outside): (Vec<usize>, usize) = (vec![], 0);
        for c in line.chars() {
            match c {
                '(' => open.push(0),
                ')' => {
                    open.pop();
                }
                '?' => {
                    let count = open.last_mut().unwrap_or(&mut outside);
                    *count += 1;
                    if *count > 1 {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    })
}

#[test]
fn a_choice_on_a_choice_of_truth_values_computes_the_program_in_the_author_text() {
    let f = unit();
    let text = kernel_text(f.ctx, &f.unit.sinks, "k", &[]).unwrap();
    let dir = scratch("author");
    let main = format!(
        "{text}\n#include <cmath>\n#include <cstdio>\nint main() {{\n{}    for (int r = 0; r < 4; r++) k(a0[r], a1[r], a2[r], a3[r], \
         y[r]);\n{PRINT}",
        planes()
    );
    std::fs::write(dir.join("k.cpp"), &main).unwrap();
    let facts = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/facts/cpu");
    let mut flags = cxx_flags();
    flags.extend([
        "-include".into(),
        "raptor_facts.h".into(),
        format!("-I{facts}"),
    ]);
    assert_eq!(
        run(&dir, &env("CXX"), &flags, &["k.cpp"], &text),
        EXPECTED,
        "{text}"
    );
}

#[test]
fn a_choice_on_a_choice_of_truth_values_computes_the_program_in_the_host_text() {
    let f = unit();
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).unwrap();
    let dir = scratch("host");
    let mut call = "    eagle::plugin::ScalarHandle h[5];\n    double* data[5] = {y, a0, a1, a2, a3};\n    void* params[5];\n".to_string();
    call += "    for (int j = 0; j < 5; j++) { h[j].data = data[j]; h[j].samples = 4; params[j] = &h[j]; }\n";
    call += "    k_host(params, 0, 4, 4);\n";
    let main = format!(
        "{}\n#include <cmath>\n#include <cstdio>\n{}",
        host.text,
        common::with_scratch(&format!("int main() {{\n{}{call}{PRINT}", planes()))
    );
    std::fs::write(dir.join("k.cpp"), &main).unwrap();
    assert_eq!(
        run(&dir, &env("CXX"), &cxx_flags(), &["k.cpp"], &host.text),
        EXPECTED
    );
}

#[test]
fn a_choice_on_a_choice_of_truth_values_computes_the_program_in_the_c_text() {
    let f = unit();
    let unit = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    let dir = scratch("c");
    std::fs::write(dir.join("k.h"), &unit.header).unwrap();
    std::fs::write(dir.join("k.c"), &unit.source).unwrap();
    let mut call = "    k_args_t args = {0};\n    args.mut_y = y;\n".to_string();
    for j in 0..4 {
        call += &format!("    args.psc_a{j} = a{j};\n");
    }
    call += "    if (k_c(&args, 0, 4, 4) != HAWK_OK) return 1;\n";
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

/// The device text is run on a machine with a card; here it is held to the property the host and C values rest on.
#[test]
fn every_choice_of_each_written_text_stands_in_a_group_of_its_own() {
    let f = unit();
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes()).unwrap();
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes()).unwrap();
    let c = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    let author = kernel_text(f.ctx, &f.unit.sinks, "k", &[]).unwrap();
    for (writer, text) in [
        ("device", &device.body),
        ("host", &host.body),
        ("c", &c.source),
        ("author", &author),
    ] {
        assert!(each_choice_is_grouped(text), "{writer}:\n{text}");
    }
}
