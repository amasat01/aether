//! The shapes the reader leaves by name stop the raise at the syntax gate, and the error names
//! the function, the author's file and line and the way out. The compiler is the one that
//! refuses (a left statement with a traced condition does not compile); the driver connects its
//! first error to the construct that was left. `CXX`, `RAPTOR_IR` and `LDLIBS` as in `lines.rs`.

use std::fs;
use std::path::{Path, PathBuf};

use aether_raise::pipeline::run;
use aether_raise::request::Request;
use aether_raise::RaiseError;

fn setting(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run these tests")))
}

/// Raises `m::k` of a header `m.h` holding `kernel` and returns the error it stops with.
fn refused(name: &str, kernel: &str) -> (RaiseError, PathBuf) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("inc")).unwrap();
    fs::create_dir_all(dir.join("out")).unwrap();
    let dir = fs::canonicalize(dir).unwrap();
    let header = format!("#include \"aether/raise/real.h\"\n#include \"aether/expr/Terminated.h\"\nnamespace m {{\nusing aether::Mutable;\nusing aether::PerSample;\nusing aether::Real;\n{kernel}}}\n");
    fs::write(dir.join("inc/m.h"), header).unwrap();
    fs::write(dir.join("entry.cpp"), "#include <m.h>\n").unwrap();
    let req = Request {
        entry: dir.join("entry.cpp"),
        kernels: vec!["m::k".to_string()],
        roots: vec![dir.clone()],
        includes: vec![dir.join("inc")],
        defines: vec![],
        cxx: setting("CXX"),
        std: "c++20".into(),
        trace_include: Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        ir: setting("RAPTOR_IR"),
        link: std::env::var("LDLIBS")
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect(),
        depfile: None,
        out: dir.join("out"),
        keep: false,
    };
    (run(&req).unwrap_err(), dir.join("inc/m.h"))
}

/// The error is a refusal at the syntax gate that names the kernel, the function, the author's
/// file and line, the kind and the way out, on one line.
fn assert_names(err: &RaiseError, file: &Path, line: usize, function: &str, kind: &str, way: &str) {
    assert_eq!(err.step, "syntax gate");
    let place = format!("{}:{line}: {kind} in {function}", file.display());
    for wanted in ["while raising m::k", place.as_str(), way] {
        assert!(err.message.contains(wanted), "{wanted}\n{err}");
    }
    assert!(!err.message.contains('\n'));
}

/// The error is a refusal at the syntax gate that names the file, the line and the source text of a call that
/// hands a traced value to code written for plain numbers, and the way out.
fn assert_foreign(err: &RaiseError, file: &Path, line: usize, call: &str) {
    assert_eq!(err.step, "syntax gate");
    let place = format!("{}:{line}: `{call}` passes a traced value", file.display());
    for wanted in [
        place.as_str(),
        "only code written in this library's vocabulary can be raised",
    ] {
        assert!(err.message.contains(wanted), "{wanted}\n{err}");
    }
    assert!(!err.message.contains('\n'));
}

#[test]
fn a_standard_function_without_an_overload_stops_the_raise_naming_the_call() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    y = std::lgamma(v);
}
";
    let (err, file) = refused("refused_standard", kernel);
    assert_foreign(&err, &file, 8, "y = std::lgamma(v);");
}

#[test]
fn a_helper_written_for_plain_numbers_stops_the_raise_naming_the_call() {
    let kernel = "\
inline double knee(double value) {
    return value < 0.0 ? 0.0 : value;
}
inline void k(PerSample<Real> v, Mutable<Real> y) {
    y = knee(v);
}
";
    let (err, file) = refused("refused_helper", kernel);
    assert_foreign(&err, &file, 11, "y = knee(v);");
}

#[test]
fn a_ternary_used_as_an_assignable_value_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real a = v;
    Real b = v * 2.0;
    (v > 1.0 ? a : b) = 3.0;
    y = a + b;
}
";
    let (err, file) = refused("refused_lvalue", kernel);
    assert_names(
        &err,
        &file,
        10,
        "m::k",
        "ternary-as-lvalue",
        "assigned to, addressed or bound to a reference",
    );
}

#[test]
fn an_early_return_in_a_function_returning_a_reference_stops_the_raise_by_name() {
    let kernel = "\
inline Real& pick(Real& a, Real& b, Real c) {
    if (c > 1.0) {
        return a;
    }
    return b;
}
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real a = v;
    Real b = v * 2.0;
    y = pick(a, b, v);
}
";
    let (err, file) = refused("refused_reference", kernel);
    assert_names(
        &err,
        &file,
        9,
        "m::pick",
        "return-in-branch",
        "or a function that returns a reference",
    );
}

#[test]
fn a_statement_cut_by_a_preprocessor_conditional_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real r = v;
    if (r > 1.0) {
        r = r * 2.0;
    }
#if defined(MORE)
    else {
        r = r * 3.0;
    }
#endif
    y = r;
}
";
    let (err, file) = refused("refused_cut", kernel);
    assert_names(
        &err,
        &file,
        9,
        "m::k",
        "cut-by-preprocessor",
        "keep each `#if` branch around whole statements",
    );
}

/// The error is the refusal of a misplaced group declaration: the file, the line, the kind and the way out.
fn assert_names_group(err: &RaiseError, file: &Path, line: usize, kind: &str, way: &str) {
    assert_eq!(err.step, "group");
    let place = format!("{}:{line}: {kind} in m::k", file.display());
    for wanted in [place.as_str(), way] {
        assert!(err.message.contains(wanted), "{wanted}\n{err}");
    }
}

#[test]
fn a_group_declared_after_another_statement_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real doubled = v * 2.0;
    aether::Group g = aether::group(aether::lanes(8));
    y = g.sum(doubled);
}
";
    let (err, file) = refused("refused_group_late", kernel);
    assert_names_group(&err, &file, 9, "group-late", "first statement");
}

#[test]
fn a_second_group_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    aether::Group h = aether::group(aether::lanes(4));
    y = g.sum(v) + h.sum(v);
}
";
    let (err, file) = refused("refused_group_twice", kernel);
    assert_names_group(&err, &file, 9, "group-twice", "one group");
}

#[test]
fn a_group_inside_a_branch_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    if (v > 1.0) {
        aether::Group g = aether::group(aether::lanes(8));
        y = g.sum(v);
    }
}
";
    let (err, file) = refused("refused_group_nested", kernel);
    assert_names_group(&err, &file, 9, "group-nested", "not inside a branch");
}

#[test]
fn a_read_of_the_finished_mask_stops_the_raise_saying_why() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y, aether::Terminated finished) {
    y = v + finished;
}
";
    let (err, file) = refused("refused_finished_read", kernel);
    let place = format!(
        "{}:8: `y = v + finished;` reads the launch's finished mask",
        file.display()
    );
    for wanted in [
        place.as_str(),
        "a finished sample is not run, so a kernel never sees the mask set",
        "the launch skips finished samples itself",
    ] {
        assert!(err.message.contains(wanted), "{wanted}\n{err}");
    }
}

/// The error is a refusal at the syntax gate of a loop exit the reader left: the file, the line, the kind and the way out.
fn assert_loop_exit(err: &RaiseError, file: &Path, line: usize, kind: &str, way: &str) {
    assert_names(err, file, line, "m::k", kind, way);
}

#[test]
fn two_breaks_on_traced_values_in_one_loop_stop_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real r = v;
    for (int n = 0; n < 4; ++n) {
        if (r > 3.0) break;
        r = r * 2.0;
        if (r > 5.0) break;
    }
    y = r;
}
";
    let (err, _) = refused("refused_two_breaks", kernel);
    assert!(
        err.message
            .contains("a counted `for` holds one `if (condition) break;` on a traced value"),
        "{err}"
    );
    assert!(
        err.message.contains("join the two conditions with `||`"),
        "{err}"
    );
}

#[test]
fn a_break_that_is_not_the_exit_form_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real r = v;
    for (int n = 0; n < 4; ++n) {
        if (r > 3.0) {
            r = 0.0;
            break;
        } else {
            r = r * 2.0;
        }
    }
    y = r;
}
";
    let (err, file) = refused("refused_plain_break", kernel);
    assert_loop_exit(
        &err,
        &file,
        12,
        "break-not-exit",
        "read only as `if (condition) break;`",
    );
}

#[test]
fn a_continue_in_a_counted_loop_stops_the_raise_by_name() {
    let kernel = "\
inline void k(PerSample<Real> v, Mutable<Real> y) {
    Real r = v;
    for (int n = 0; n < 4; ++n) {
        if (r > 3.0) continue;
        r = r * 2.0;
    }
    y = r;
}
";
    let (err, file) = refused("refused_continue", kernel);
    assert_loop_exit(
        &err,
        &file,
        10,
        "continue",
        "skip the rest of a turn with an `if` around it",
    );
}
