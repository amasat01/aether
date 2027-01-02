//! Written text raised again is the program it was written from (equal canonical digests): a kernel whose conditions join
//! traced comparisons with `||`, `&&` and `!`, alone, nested and as the condition of a choice, and a choice on one
//! comparison; and a family of nested expressions, every infix, prefix and choice form the writers emit holding every form of
//! its operand's type in each operand position. `CXX`, `RAPTOR_IR` and `LDLIBS` as in `lines.rs`.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

use std::ffi::c_char;
use std::fs;
use std::path::{Path, PathBuf};

use aether_raise::pipeline::run;
use aether_raise::request::Request;
use aether_writers::author::kernel_text;
use raptor_door::decl::rx_ctx;
use raptor_door::safe::{self, RxCtxPtr};

extern "C" {
    fn rx_ctx_new() -> *mut rx_ctx;
    fn rx_ctx_free(ctx: *mut rx_ctx);
    fn rw_declare_kinds(ctx: *mut rx_ctx) -> i32;
    fn rx_load(
        ctx: *mut rx_ctx,
        text: *const c_char,
        n: usize,
        roots: *mut u32,
        cap: usize,
        nroots: *mut usize,
    ) -> i32;
    fn rx_canonical(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        n: usize,
        declared_kt: *const c_char,
        force_access: *const c_char,
        exempt_kt: *const c_char,
        out: *mut u32,
    ) -> i32;
}

/// The kernels: a choice on one comparison, a joined condition alone, nested and mixed with `!`, and a three-way choice
/// in a loop body.
const KERNELS: &str = "\
#pragma once
#include \"aether/raise/real.h\"
namespace m {
using aether::Mutable;
using aether::PerSample;
using aether::Real;
inline void single(PerSample<Real> a, PerSample<Real> b, Mutable<Real> y) { y = a > b ? a : b; }
inline void either(PerSample<Real> a, PerSample<Real> b, Mutable<Real> y) { y = (a > 0.0) || (b > 0.0) ? a : b; }
inline void both(PerSample<Real> a, PerSample<Real> b, Mutable<Real> y) { y = (a > 0.0) && (b > 0.0) ? a : b; }
inline void nested(PerSample<Real> a, PerSample<Real> b, Mutable<Real> y)
{
    y = !((a > 0.0) && !(b < a)) || ((b > 1.0) && (a != b)) ? a - b : b;
}
inline void threeWay(PerSample<Real> a, PerSample<Real> b, Mutable<Real> y)
{
    Real t = a;
    for (int step = 0; step < 4; ++step) {
        t = (t > b) || (t < -b) ? t * 0.5 : ((t > 0.0) && (b > 1.0) ? t + b : t - b);
    }
    y = t;
}
}
";

/// The kernels, by their unqualified names, each with an operator its written text holds.
const NAMES: [(&str, &str); 5] = [
    ("single", " ? "),
    ("either", " || "),
    ("both", " && "),
    ("nested", "!"),
    ("threeWay", " && "),
];

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run these tests")))
}

/// A request over the scratch folder `name`, whose `inc/<header>` holds `text`, raising `kernels`.
fn raise(name: &str, header: &str, text: &str, kernels: &[String]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("inc")).unwrap();
    let dir = fs::canonicalize(dir).unwrap();
    fs::write(dir.join("inc").join(header), text).unwrap();
    fs::write(dir.join("entry.cpp"), format!("#include <{header}>\n")).unwrap();
    let req = Request {
        entry: dir.join("entry.cpp"),
        kernels: kernels.to_vec(),
        roots: vec![dir.clone()],
        includes: vec![dir.join("inc")],
        defines: vec![],
        cxx: env("CXX"),
        std: "c++20".into(),
        trace_include: Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        ir: env("RAPTOR_IR"),
        link: std::env::var("LDLIBS")
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect(),
        depfile: None,
        out: dir.join("out"),
        keep: false,
    };
    if let Err(why) = run(&req) {
        panic!("{name} does not raise: {why}");
    }
    dir.join("out")
}

/// The canonical digest of the raised program in `ir` and its author text, written as the kernel `name`.
fn digest_and_text(ir: &Path, name: &str) -> (String, String) {
    let dump = fs::read_to_string(ir).unwrap();
    // SAFETY: the context is made here, used only through the calls below and freed at the end.
    let ctx = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    // SAFETY: the context is live; the wing kinds are declared before the load.
    assert_eq!(unsafe { rw_declare_kinds(ctx.raw()) }, 0);
    let (mut roots, mut count, mut walk) = (vec![0u32; 64], 0usize, 0u32);
    let none: *const c_char = std::ptr::null();
    // SAFETY: the text, the root buffer and the walk are valid for the lengths given.
    let status = unsafe {
        rx_load(
            ctx.raw(),
            dump.as_ptr().cast(),
            dump.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &mut count,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(ctx));
    // SAFETY: as above.
    let status = unsafe {
        rx_canonical(
            ctx.raw(),
            roots.as_ptr(),
            count,
            none,
            none,
            none,
            &mut walk,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(ctx));
    let digest = safe::digest(ctx, walk).unwrap();
    let text = kernel_text(ctx, &roots[..count], name, &[]);
    // SAFETY: the context is live and nothing reads it afterwards.
    unsafe { rx_ctx_free(ctx.raw()) };
    (
        digest,
        text.unwrap_or_else(|why| panic!("{name} is not written: {why}")),
    )
}

/// Oracle: the digest of the first raise; the second raise reads only the text the writers wrote from it.
#[test]
fn joined_conditions_written_back_raise_to_the_program_they_were_written_from() {
    let first = raise(
        "logic_first",
        "m.h",
        KERNELS,
        &NAMES.map(|(n, _)| format!("m::{n}")),
    );
    // the round trip alone would not see a join recorded as the other one: `||` is the `lor` node, `&&` the `land` node
    let recorded = |name: &str| fs::read_to_string(first.join(format!("m_{name}.ir"))).unwrap();
    let (lor, land) = ("('kind', 'lor')", "('kind', 'land')");
    assert!(recorded("either").contains(lor) && !recorded("either").contains(land));
    assert!(recorded("both").contains(land) && !recorded("both").contains(lor));
    for (name, operator) in NAMES {
        let (digest, text) = digest_and_text(&first.join(format!("m_{name}.ir")), name);
        assert!(
            text.contains(operator),
            "{name} is written without {operator}: {text}"
        );
        let (includes, body): (Vec<&str>, Vec<&str>) =
            text.lines().partition(|l| l.starts_with('#'));
        let source = format!(
            "{}\nnamespace roundtrip {{\n{}\n}}\n",
            includes.join("\n"),
            body.join("\n")
        );
        let again = raise(
            &format!("logic_again_{name}"),
            "source.h",
            &source,
            &[format!("roundtrip::{name}")],
        );
        let (read_back, _) = digest_and_text(&again.join(format!("roundtrip_{name}.ir")), name);
        assert_eq!(read_back, digest, "{name}: written as\n{text}");
    }
}

/// The forms of a real value over `a` and `b`, each written whole in its own parentheses.
const REAL_FORMS: [&str; 6] = [
    "(a + b)",
    "(a - b)",
    "(a * b)",
    "(a / b)",
    "(-a)",
    "((a > b) ? a : b)",
];

/// The forms of a truth value over `a` and `b`, each written whole in its own parentheses.
const TRUTH_FORMS: [&str; 9] = [
    "(a < b)",
    "(a <= b)",
    "(a > b)",
    "(a >= b)",
    "(a == b)",
    "(a != b)",
    "((a < b) && (a > b))",
    "((a < b) || (a > b))",
    "(!(a < b))",
];

/// Each operand position of each form, `H` the operand, over `c` and `d`: a truth value is stored through a choice.
fn real_holes() -> Vec<String> {
    let mut holes = vec![];
    for op in ["+", "-", "*", "/"] {
        holes.push(format!("(H {op} c)"));
        holes.push(format!("(c {op} H)"));
    }
    for op in ["<", "<=", ">", ">=", "==", "!="] {
        holes.push(format!("((H {op} c) ? c : d)"));
        holes.push(format!("((c {op} H) ? c : d)"));
    }
    holes.push("(-H)".into());
    holes.push("((c < d) ? H : c)".into());
    holes.push("((c < d) ? c : H)".into());
    holes
}

/// Each operand position of a truth value, `H` the operand, over `c` and `d`.
fn truth_holes() -> Vec<String> {
    vec![
        "((H && (c < d)) ? c : d)".into(),
        "(((c < d) && H) ? c : d)".into(),
        "((H || (c < d)) ? c : d)".into(),
        "(((c < d) || H) ? c : d)".into(),
        "((!H) ? c : d)".into(),
        "(H ? c : d)".into(),
        "(((c < d) ? H : (c > d)) ? c : d)".into(),
        "(((c < d) ? (c > d) : H) ? c : d)".into(),
    ]
}

/// Oracle: the digest of the first raise of each shape, read from source written by hand with every form in its own
/// parentheses; the second raise reads only the text the writers wrote from it.
#[test]
fn every_form_in_every_operand_position_written_back_raises_to_the_program_it_was_written_from() {
    let mut shapes = vec![];
    for hole in real_holes() {
        shapes.extend(REAL_FORMS.iter().map(|form| hole.replace('H', form)));
    }
    let choice = TRUTH_FORMS.len() - 1;
    for hole in truth_holes() {
        shapes.extend(TRUTH_FORMS.iter().map(|form| hole.replace('H', form)));
        shapes.push(hole.replace('H', "((a > b) ? (a < b) : (a == b))"));
    }
    assert_eq!(shapes.len(), 23 * 6 + 8 * (choice + 2));
    let parameters = "PerSample<Real> a, PerSample<Real> b, PerSample<Real> c, PerSample<Real> d, Mutable<Real> y";
    let mut source = String::from(
        "#pragma once\n#include \"aether/raise/real.h\"\nnamespace m {\nusing aether::Mutable;\nusing aether::PerSample;\n\
         using aether::Real;\n",
    );
    for (j, shape) in shapes.iter().enumerate() {
        source += &format!("inline void s{j}({parameters}) {{ y = {shape}; }}\n");
    }
    source += "}\n";
    let names: Vec<String> = (0..shapes.len()).map(|j| format!("s{j}")).collect();
    let first = raise(
        "forms_first",
        "m.h",
        &source,
        &names.iter().map(|n| format!("m::{n}")).collect::<Vec<_>>(),
    );
    let (mut includes, mut bodies, mut digests) = (vec![], vec![], vec![]);
    for name in &names {
        let (digest, text) = digest_and_text(&first.join(format!("m_{name}.ir")), name);
        for line in text.lines() {
            if line.starts_with('#') {
                if !includes.contains(&line.to_string()) {
                    includes.push(line.to_string());
                }
            } else {
                bodies.push(line.to_string());
            }
        }
        digests.push(digest);
    }
    let written = format!(
        "{}\nnamespace roundtrip {{\n{}\n}}\n",
        includes.join("\n"),
        bodies.join("\n")
    );
    let again = raise(
        "forms_again",
        "source.h",
        &written,
        &names
            .iter()
            .map(|n| format!("roundtrip::{n}"))
            .collect::<Vec<_>>(),
    );
    let differ: Vec<&String> = names
        .iter()
        .zip(&digests)
        .zip(&shapes)
        .filter(|((name, digest), _)| {
            digest_and_text(&again.join(format!("roundtrip_{name}.ir")), name).0 != **digest
        })
        .map(|(_, shape)| shape)
        .collect();
    assert!(
        differ.is_empty(),
        "read back as another program: {differ:#?}"
    );
}
