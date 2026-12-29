//! Every text spells an IR integer from its dtype's row: no unit holds an integer of its own, the 32-bit index integer is 32
//! bits in the host, device and C texts, and the C text computes it in its own width with the numerics contract's edges.
//!
//! The units are written from built graphs.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
#[path = "common/scratch.rs"]
mod scratch;
use raptor_ir as _;
use raptor_wings as _;

#[path = "common/embedded_c.rs"]
mod embedded_c;

use aether_contract::types::{Access, Dtype, Role, Slot, Unit, Walk};
use aether_writers::unit::wing::render_with;
use raptor_door::decl::rx_ctx;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, CString};
use writer_device::Device;
use writer_host::Host;

extern "C" {
    fn rx_ctx_new() -> *mut rx_ctx;
    fn rx_ctx_free(ctx: *mut rx_ctx);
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
    fn rx_canonical(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        n: usize,
        declared_kt: *const c_char,
        force: *const c_char,
        exempt_kt: *const c_char,
        out: *mut u32,
    ) -> i32;
}

/// A unit as the contract writes it, of the scalar given (`Float64`, `Float32`).
fn unit_json(scalar: &str) -> String {
    format!(
        r#"{{"v":3,"name":"k","scalar":"{scalar}","kind":{{"guard":{{"Masks":[]}},"samples":false,"sink":"Plain"}},"form":"Plain","sinks":[],"segment":null,"thread_box":null,"planed_scratch":[],"rows":1,"team":null,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
    )
}

/// A node of the class over the operands.
fn make(c: RxCtxPtr, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
    let (class, dtype) = (CString::new(class).unwrap(), CString::new(dtype).unwrap());
    let mut out = u32::MAX;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.raw(),
            class.as_ptr(),
            dtype.as_ptr(),
            [].as_ptr(),
            0,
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

/// A leaf of the role, name and dtype, the slot `index` of the walk.
fn leaf(c: RxCtxPtr, role: &str, name: &str, dtype: &str, index: usize) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))"
    );
    make(c, "Leaf", dtype, &[], &fields)
}

/// An operation of the kind over the operands.
fn op(c: RxCtxPtr, kind: &str, dtype: &str, ops: &[u32]) -> u32 {
    make(
        c,
        "Op",
        dtype,
        ops,
        &format!("(('kind', '{kind}'), ('literal', None))"),
    )
}

/// A slot of the walk.
fn slot(role: Role, name: &str, dtype: Dtype, index: i64) -> Slot {
    Slot {
        role,
        name: name.into(),
        dtype,
        shape: vec![],
        index,
        axes: None,
        zeroed: false,
    }
}

/// A built graph: the context, its walk and the unit written over it.
struct Fixture {
    ctx: RxCtxPtr,
    walk: u32,
    unit: Unit,
}

impl Fixture {
    /// The unit as the device writer reads it: selects written as branches, the only form the device writes.
    fn device_json(&self) -> String {
        let mut unit = self.unit.clone();
        unit.build.blend = false;
        unit.to_json()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: the context was made by `fixture` and nothing reads it after this.
        unsafe { rx_ctx_free(self.ctx.raw()) };
    }
}

/// `y = real(body(c))` for the scalar given, the walk's slots `y` first and then `slots`.
fn fixture(scalar: &str, slots: Vec<Slot>, body: impl Fn(RxCtxPtr) -> u32) -> Fixture {
    let real = if scalar == "Float32" { "f32" } else { "f64" };
    stored(scalar, real, slots, |c| {
        let value = body(c);
        op(c, "cast", real, &[value])
    })
}

/// `y = body(c)` for the scalar given, `y` a plane of `dtype` and the walk's first slot, then `slots`.
fn stored(scalar: &str, dtype: &str, slots: Vec<Slot>, body: impl Fn(RxCtxPtr) -> u32) -> Fixture {
    // SAFETY: the context is made here and freed by the fixture's drop.
    let c = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    let value = body(c);
    let y = make(c, "Assign", dtype, &[value], "(('name', 'y'),)");
    let mut all = vec![slot(Role::Mutable, "y", dtype_of(dtype), 0)];
    all.extend(slots);
    over(c, scalar, vec![y], all)
}

/// The fixture of the graph of `sinks` in `c`, its unit of the scalar given over the walk's `slots`.
fn over(c: RxCtxPtr, scalar: &str, sinks: Vec<u32>, slots: Vec<Slot>) -> Fixture {
    let mut walk = u32::MAX;
    // SAFETY: the sink list holds one live handle and `walk` receives the handle of the walk.
    let status = unsafe {
        rx_canonical(
            c.raw(),
            sinks.as_ptr(),
            sinks.len(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &mut walk,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    let mut unit = Unit::from_json(&unit_json(scalar)).expect("a unit");
    unit.sinks = sinks;
    unit.walk = Some(Walk {
        access: Access::SampleLocal,
        finish: None,
        slots,
    });
    Fixture { ctx: c, walk, unit }
}

/// `y = real((k * 3) // n)` over an `i32` plane `k` and an `i32` uniform `n`.
fn index_arithmetic(scalar: &str) -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "k", Dtype::integer("i32"), 1),
        slot(Role::Uniform, "n", Dtype::integer("i32"), 2),
    ];
    fixture(scalar, slots, |c| {
        let k = leaf(c, "plane_in", "k", "i32", 1);
        let three = make(c, "Const", "i32", &[], "(('literal', 3),)");
        let n = leaf(c, "uniform", "n", "i32", 2);
        let product = op(c, "mul", "i32", &[k, three]);
        op(c, "floordiv", "i32", &[product, n])
    })
}

/// `y = real(m * u + w)` over an `i64` plane `m`, an `int32` uniform `u` and a `uint32` plane `w`.
fn mixed_widths(scalar: &str) -> Fixture {
    let slots = vec![
        slot(Role::PlaneIn, "m", Dtype::integer("i64"), 1),
        slot(Role::Uniform, "u", Dtype::integer("int32"), 2),
        slot(Role::PlaneIn, "w", Dtype::integer("uint32"), 3),
    ];
    fixture(scalar, slots, |c| {
        let m = leaf(c, "plane_in", "m", "i64", 1);
        let u = leaf(c, "uniform", "u", "int32", 2);
        let w = leaf(c, "plane_in", "w", "uint32", 3);
        let wide = op(c, "cast", "i64", &[u]);
        let product = op(c, "mul", "i64", &[m, wide]);
        let real = op(c, "cast", "f64", &[w]);
        let whole = op(c, "cast", "f64", &[product]);
        op(c, "add", "f64", &[whole, real])
    })
}

/// The host, device and C texts of a fixture.
fn texts(f: &Fixture) -> Vec<(&'static str, String)> {
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let device = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason));
    let c = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    vec![
        ("host", host.text),
        ("device", device.text),
        ("c", c.header + &c.source),
    ]
}

/// The names a `long long` may declare: the run door's sample positions, which stay signed 64-bit whatever the IR's integers
/// are, and the exported table of the unit's layout sizes. Neither holds a value of an IR dtype.
const NOT_IR: [&str; 8] = [
    "hawk_i",
    "hawk_flat",
    "base",
    "count",
    "nSamples",
    "n_samples",
    "hawk_n",
    "eagle_layout_sizes",
];

/// Oracle: the IR dtypes of the fixtures are `i32`, `i64`, `int32` and `uint32`, whose rows are 32 or 64 bits and which every
/// text spells `{u}int{bits}_t`; a statement that spells `long long` may only be one of a name of `NOT_IR`.
#[test]
fn no_text_written_for_any_fixture_contains_long_long_for_an_ir_dtype() {
    for (name, f) in [
        ("index arithmetic", index_arithmetic("Float64")),
        ("mixed widths", mixed_widths("Float64")),
    ] {
        for (text_name, text) in texts(&f) {
            assert!(
                !text.contains("using Int "),
                "{name}, {text_name}: the unit declares an integer of its own\n{text}"
            );
            for statement in text.split([';', '{']).filter(|s| s.contains("long long")) {
                assert!(
                    NOT_IR.iter().any(|p| statement.contains(p)),
                    "{name}, {text_name}: `long long` for a value of an IR dtype: {statement}\n{text}"
                );
            }
        }
    }
}

/// The sanitizers every built text runs under, with no recovery: a signed overflow, a real converted to an integer that cannot
/// hold it, or a shift past the width stops the run instead of printing a value the target's hardware happens to give.
const SANITIZE: [&str; 2] = [
    "-fsanitize=signed-integer-overflow,float-cast-overflow,shift",
    "-fno-sanitize-recover=all",
];

/// Compiles the C unit of `f` with `main` (C99, the environment's `CC`, else `cc`, under `SANITIZE`), runs it and returns what
/// it printed.
fn run_c(test: &str, f: &Fixture, main: &str) -> String {
    let unit = writer_c::c::write(f.ctx, f.walk, &f.unit)
        .unwrap_or_else(|why| panic!("c: {}", why.reason));
    let dir = std::env::temp_dir().join(format!("aether_integers_{test}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.h"), &unit.header).unwrap();
    std::fs::write(dir.join("k.c"), &unit.source).unwrap();
    std::fs::write(
        dir.join("main.c"),
        format!("#include <stdio.h>\n#include <stdlib.h>\n#include \"k.h\"\n{main}"),
    )
    .unwrap();
    let exe = dir.join("run");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let built = std::process::Command::new(cc)
        .args(["-std=c99", "-O1"])
        .args(SANITIZE)
        .arg("-o")
        .arg(&exe)
        .arg(dir.join("k.c"))
        .arg(dir.join("main.c"))
        .arg("-lm")
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&built.stderr),
        unit.source
    );
    let ran = std::process::Command::new(&exe).output().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    String::from_utf8(ran.stdout).unwrap()
}

/// Oracle: the numerics contract: a signed quotient by -1 is the negation wrapped to the row's 32 bits, so the 32-bit minimum
/// divided by -1 is the minimum itself; a 64-bit computation would give 2147483648 instead. `k * 3` with `k = -715827883` wraps
/// the same way: -2147483649 is 2147483647 in 32 bits.
#[test]
fn min_over_minus_one_on_a_32_bit_index_is_guarded_in_the_c_text() {
    let f = fixture(
        "Float64",
        vec![
            slot(Role::PlaneIn, "k", Dtype::integer("i32"), 1),
            slot(Role::Uniform, "n", Dtype::integer("i32"), 2),
        ],
        |c| {
            let k = leaf(c, "plane_in", "k", "i32", 1);
            let n = leaf(c, "uniform", "n", "i32", 2);
            op(c, "floordiv", "i32", &[k, n])
        },
    );
    let main = "int main(void) {\n    const int32_t k[2] = {INT32_MIN, 7};\n    hawk_real_t y[2] = {0, 0};\n    k_args_t args = {0};\n    args.psc_k = k;\n    args.uni_n = -1;\n    args.mut_y = y;\n    if (k_c(&args, 0, 2, 2) != HAWK_OK) return 1;\n    printf(\"%.1f %.1f\\n\", (double)y[0], (double)y[1]);\n    return 0;\n}\n";
    assert_eq!(
        run_c("min_over_minus_one", &f, main).trim(),
        "-2147483648.0 -7.0"
    );
    let wrap = index_arithmetic("Float64");
    let main = "int main(void) {\n    const int32_t k[1] = {-715827883};\n    hawk_real_t y[1] = {0};\n    k_args_t args = {0};\n    args.psc_k = k;\n    args.uni_n = 1;\n    args.mut_y = y;\n    if (k_c(&args, 0, 1, 1) != HAWK_OK) return 1;\n    printf(\"%.1f\\n\", (double)y[0]);\n    return 0;\n}\n";
    assert_eq!(run_c("product_wraps", &wrap, main).trim(), "2147483647.0");
}

/// Oracle: 16,777,217 (2^24 + 1), which a 32-bit float cannot hold: the read of `x` at the index the `i32` plane `k` holds is
/// `x[16777217]`, whose value is set apart from its neighbours.
#[test]
fn an_index_past_2_24_in_a_float32_c_unit_reads_the_right_element() {
    let f = fixture(
        "Float32",
        vec![
            slot(Role::PlaneIn, "k", Dtype::integer("i32"), 1),
            slot(Role::Lookup, "x", Dtype::F32, 2),
        ],
        |c| {
            let k = leaf(c, "plane_in", "k", "i32", 1);
            let x = leaf(c, "lookup", "x", "f32", 2);
            make(c, "At", "f32", &[x, k], "(('edge', 'unchecked'),)")
        },
    );
    let main = "int main(void) {\n    const int32_t k[1] = {16777217};\n    float* x = calloc(16777220, sizeof(float));\n    float y[1] = {0};\n    k_args_t args = {0};\n    if (!x) return 1;\n    x[16777216] = 1.0f;\n    x[16777217] = 2.0f;\n    x[16777218] = 3.0f;\n    args.psc_k = k;\n    args.lut_x = x;\n    args.lut_x_len = 16777220;\n    args.mut_y = y;\n    if (k_c(&args, 0, 1, 1) != HAWK_OK) return 1;\n    printf(\"%.1f\\n\", (double)y[0]);\n    free(x);\n    return 0;\n}\n";
    assert_eq!(run_c("past_two_to_the_24", &f, main).trim(), "2.0");
}

/// Compiles the host unit of `f` with `main` (C++20, `CXX`, under `SANITIZE`), runs it and returns what it printed. Needs `CXX`
/// (a C++20 compiler with the sanitizers) and `HAWK_EAGLE_INCLUDE` (the folder holding `plugin/gref_layout.h`).
fn run_host(test: &str, f: &Fixture, main: &str) -> String {
    run_host_with(test, f, main, &[])
}

/// `run_host` with the build's `defines` (`NAME=value`) added, as a backend passes them.
fn run_host_with(test: &str, f: &Fixture, main: &str, defines: &[&str]) -> String {
    let host = render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
        .unwrap_or_else(|why| panic!("host: {}", why.reason));
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the host unit is built with");
    let eagle = std::env::var("HAWK_EAGLE_INCLUDE")
        .expect("HAWK_EAGLE_INCLUDE names the folder holding plugin/gref_layout.h");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dir = std::env::temp_dir().join(format!(
        "aether_integers_host_{test}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("k.cpp");
    std::fs::write(
        &source,
        format!(
            "{}\n#include <cmath>\n#include <cstdio>\n{}",
            host.text,
            scratch::with_scratch(main)
        ),
    )
    .unwrap();
    let exe = dir.join("run");
    let mut build = std::process::Command::new(cxx);
    build
        .args(["-std=c++20", "-O1", "-DAETHER_CPP_MODE"])
        .args(SANITIZE)
        .args(defines.iter().map(|d| format!("-D{d}")))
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
        "{}\n{}",
        String::from_utf8_lossy(&ran.stderr),
        host.text
    );
    String::from_utf8(ran.stdout).unwrap()
}

/// Oracle: the same as the C text's: `k * 3` with `k = -715827883` is -2147483649, which wraps to 2147483647 in the 32 bits of an
/// `i32`. Under `SANITIZE` a product written as a plain signed multiply stops the run instead of printing.
#[test]
fn an_i32_index_product_past_2_31_wraps_in_the_host_unit_as_in_the_c_text() {
    let f = index_arithmetic("Float64");
    let main = "\nint main() {\n    double y[1] = {0};\n    std::int32_t k[1] = {-715827883};\n    std::int32_t n = 1;\n    eagle::plugin::ScalarHandle hy, hk;\n    hy.data = y;\n    hy.samples = 1;\n    hk.data = k;\n    hk.samples = 1;\n    void* params[3] = {&hy, &hk, &n};\n    k_host(params, 0, 1, 1);\n    std::printf(\"%.1f\\n\", y[0]);\n    return 0;\n}\n";
    assert_eq!(run_host("product", &f, main).trim(), "2147483647.0");
}

/// The contract's `Dtype` of the IR dtype `name`.
fn dtype_of(name: &str) -> Dtype {
    match name {
        "f32" => Dtype::F32,
        "f64" => Dtype::F64,
        integer => Dtype::integer(integer),
    }
}

/// The element type of a plane of the IR dtype `name` in a driver, C or C++; a real plane is the unit's own real.
fn driver_type(name: &str, host: bool) -> &'static str {
    match (name, host) {
        ("i32" | "int32", _) => "int32_t",
        ("i64", _) => "int64_t",
        ("uint32", _) => "uint32_t",
        (_, true) => "Real",
        (_, false) => "hawk_real_t",
    }
}

/// `y = kind(a0, ..)`: one operation of dtype `out` over planes `a{j}` of the dtypes `inputs`, stored into `y` of dtype `out`.
fn planes(scalar: &str, kind: &str, out: &str, inputs: &[&str]) -> Fixture {
    let slots = inputs
        .iter()
        .enumerate()
        .map(|(j, d)| slot(Role::PlaneIn, &format!("a{j}"), dtype_of(d), j as i64 + 1))
        .collect();
    stored(scalar, out, slots, |c| {
        let leaves: Vec<u32> = inputs
            .iter()
            .enumerate()
            .map(|(j, d)| leaf(c, "plane_in", &format!("a{j}"), d, j + 1))
            .collect();
        op(c, kind, out, &leaves)
    })
}

/// The body of a driver's `main`: the input planes `a{j}` of the dtypes `inputs` holding the literals of `rows` (one row per
/// sample), the output plane `y` of dtype `out`, then `run` (the unit's call over every sample) and one printed line per sample.
fn driver(out: &str, inputs: &[&str], rows: &[&[&str]], host: bool, run: &str) -> String {
    let n = rows.len();
    let mut text = String::new();
    for (j, d) in inputs.iter().enumerate() {
        let values: Vec<&str> = rows.iter().map(|r| r[j]).collect();
        text += &format!(
            "    static {} a{j}[{n}] = {{{}}};\n",
            driver_type(d, host),
            values.join(", ")
        );
    }
    text += &format!("    static {} y[{n}];\n{run}", driver_type(out, host));
    let print = if out == "i64" {
        "printf(\"%lld\\n\", (long long)y[r]);"
    } else {
        "printf(\"%.17g\\n\", (double)y[r]);"
    };
    text + &format!("    for (int r = 0; r < {n}; r++) {print}\n    return 0;\n}}\n")
}

/// What the C text of `f` prints for each row (see `driver`).
fn c_values(test: &str, f: &Fixture, out: &str, inputs: &[&str], rows: &[&[&str]]) -> Vec<String> {
    let n = rows.len();
    let mut call = "    k_args_t args = {0};\n    args.mut_y = y;\n".to_string();
    for j in 0..inputs.len() {
        call += &format!("    args.psc_a{j} = a{j};\n");
    }
    call += &format!("    if (k_c(&args, 0, {n}, {n}) != HAWK_OK) return 1;\n");
    let main = format!(
        "#include <math.h>\nint main(void) {{\n{}",
        driver(out, inputs, rows, false, &call)
    );
    run_c(test, f, &main).lines().map(String::from).collect()
}

/// What the host text of `f` prints for each row (see `driver`).
fn host_values(
    test: &str,
    f: &Fixture,
    out: &str,
    inputs: &[&str],
    rows: &[&[&str]],
) -> Vec<String> {
    let n = rows.len();
    let mut call = "    eagle::plugin::ScalarHandle hy;\n    hy.data = y;\n".to_string();
    call += &format!("    hy.samples = {n};\n");
    let mut params = vec!["&hy".to_string()];
    for j in 0..inputs.len() {
        call += &format!("    eagle::plugin::ScalarHandle h{j};\n    h{j}.data = a{j};\n    h{j}.samples = {n};\n");
        params.push(format!("&h{j}"));
    }
    call += &format!(
        "    void* params[{}] = {{{}}};\n    k_host(params, 0, {n}, {n});\n",
        params.len(),
        params.join(", ")
    );
    let main = format!("int main() {{\n{}", driver(out, inputs, rows, true, &call));
    run_host(test, f, &main).lines().map(String::from).collect()
}

/// The reals a cast to an integer is tried at: NaN, both infinities, values past every bound of every integer dtype, the
/// first value past each 32-bit bound and the 64-bit one (each a power of two, so every real type holds it), and values inside.
const REALS: [(&str, f64); 13] = [
    ("NAN", f64::NAN),
    ("INFINITY", f64::INFINITY),
    ("-INFINITY", f64::NEG_INFINITY),
    ("3e9", 3e9),
    ("-3e9", -3e9),
    ("1e19", 1e19),
    ("-1e19", -1e19),
    ("2147483648.0", 2147483648.0),
    ("-2147483649.0", -2147483649.0),
    ("4294967296.0", 4294967296.0),
    ("9223372036854775808.0", 9223372036854775808.0),
    ("7.9", 7.9),
    ("-7.9", -7.9),
];

/// The value of the real `x` (already of the unit's real type) converted to the integer dtype `dtype` as the numerics contract
/// states it: toward zero, saturating at the dtype's limits, NaN to 0. Oracle: Rust's `as` conversion, which is defined as
/// exactly that.
fn saturated(x: f64, dtype: &str) -> i128 {
    match dtype {
        "i32" | "int32" => i128::from(x as i32),
        "uint32" => i128::from(x as u32),
        _ => i128::from(x as i64),
    }
}

/// Oracle: `saturated` (Rust's defined conversion, the rule of the library's `integer::fromReal`). A real cast to an integer
/// gives the same value in the host text as in the C text for every real, NaN and the infinities included, at both widths:
/// the C text holds the 64-bit `i64` as an integer, so a real past its bound gives the bound itself. Under `SANITIZE` a
/// conversion the integer cannot hold stops the run.
#[test]
fn a_real_cast_to_an_index_integer_saturates_in_the_host_unit_as_in_the_c_text() {
    let rows: Vec<[&str; 1]> = REALS.iter().map(|(text, _)| [*text]).collect();
    let rows: Vec<&[&str]> = rows.iter().map(|r| r.as_slice()).collect();
    for out in ["i32", "int32", "uint32", "i64"] {
        let f = planes("Float64", "cast", out, &["f64"]);
        let host = host_values(&format!("cast_{out}"), &f, out, &["f64"], &rows);
        let c = c_values(&format!("cast_{out}"), &f, out, &["f64"], &rows);
        for (k, (text, x)) in REALS.iter().enumerate() {
            let want = saturated(*x, out).to_string();
            assert_eq!(host[k], want, "host, {text} to {out}");
            assert_eq!(c[k], want, "c, {text} to {out}");
        }
    }
}

/// Oracle: `saturated` of the real as the unit's real type holds it: a real stored to an integer plane saturates at the
/// integer's own bounds in both real modes (a float32 3e9 to an `i32` is 2147483647, the value the host text gives), and NaN
/// gives 0. Run under `SANITIZE`, so a conversion the integer cannot hold stops the run.
#[test]
fn a_real_stored_to_an_integer_plane_saturates_at_the_integers_bounds_in_both_real_modes() {
    let rows: Vec<[&str; 1]> = REALS.iter().map(|(text, _)| [*text]).collect();
    let rows: Vec<&[&str]> = rows.iter().map(|r| r.as_slice()).collect();
    for (scalar, real, single) in [("Float32", "f32", true), ("Float64", "f64", false)] {
        for out in ["i32", "int32", "uint32", "i64"] {
            let f = planes(scalar, "cast", out, &[real]);
            let c = c_values(&format!("store_{real}_{out}"), &f, out, &[real], &rows);
            for (k, (text, x)) in REALS.iter().enumerate() {
                let x = if single { f64::from(*x as f32) } else { *x };
                assert_eq!(
                    c[k],
                    saturated(x, out).to_string(),
                    "{real} {text} to {out}"
                );
            }
        }
    }
}

/// `x` of the integer dtype `dtype` wrapped to its width, two's complement.
fn wrap(x: i128, dtype: &str) -> i128 {
    match dtype {
        "i32" | "int32" => i128::from(x as i32),
        "uint32" => i128::from(x as u32),
        _ => i128::from(x as i64),
    }
}

/// The bits of the integer dtype `dtype`.
fn bits(dtype: &str) -> i128 {
    if dtype == "i64" {
        64
    } else {
        32
    }
}

/// Oracle: the numerics contract's shift (the plane rule applied by the row's bits): `x << n` wraps to the width for
/// `0 <= n < bits` and is 0 otherwise; `x >> n` is the arithmetic shift for `0 <= n < bits`, otherwise 0, or -1 for a negative
/// `x`. Under `SANITIZE` a shift by the width or more, or a guard at the wrong width, stops the run.
#[test]
fn a_shift_at_and_past_the_width_gives_the_plane_rule_in_the_c_text() {
    for dtype in ["i32", "i64"] {
        let w = bits(dtype);
        let pairs: Vec<(i128, i128)> = [1, -8]
            .into_iter()
            .flat_map(|x| [1, w - 1, w, w + 1, 2 * w - 1, 64, -1].map(|n| (x, n)))
            .collect();
        let texts: Vec<[String; 2]> = pairs
            .iter()
            .map(|(x, n)| [x.to_string(), n.to_string()])
            .collect();
        let rows: Vec<Vec<&str>> = texts
            .iter()
            .map(|r| r.iter().map(String::as_str).collect())
            .collect();
        let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
        for kind in ["shl", "shr"] {
            let f = planes("Float64", kind, dtype, &[dtype, dtype]);
            let c = c_values(
                &format!("{kind}_{dtype}"),
                &f,
                dtype,
                &[dtype, dtype],
                &rows,
            );
            for (k, (x, n)) in pairs.iter().enumerate() {
                let inside = (0..w).contains(n);
                let want = match (kind, inside) {
                    ("shl", true) => wrap(x << n, dtype),
                    ("shr", true) => x >> n,
                    ("shl", false) => 0,
                    _ => -i128::from(*x < 0),
                };
                assert_eq!(c[k], want.to_string(), "{dtype}: {x} {kind} {n}");
            }
        }
    }
}

/// Oracle: the same plane rule as the C text's, at the 64 bits of the operation's own `i64` type: a shift of an `i64` plane by
/// an `i32` count is one helper of the `i64` type, whose count converts to it. Under `SANITIZE` a shift by the width or more
/// stops the run.
#[test]
fn a_shift_of_an_i64_by_an_i32_count_gives_the_plane_rule_in_the_host_text() {
    let pairs: Vec<(i128, i128)> = [1, -8]
        .into_iter()
        .flat_map(|x| [1, 31, 32, 63, 64, 65, -1].map(|n| (x, n)))
        .collect();
    let texts: Vec<[String; 2]> = pairs
        .iter()
        .map(|(x, n)| [x.to_string(), n.to_string()])
        .collect();
    let rows: Vec<Vec<&str>> = texts
        .iter()
        .map(|r| r.iter().map(String::as_str).collect())
        .collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    for kind in ["shl", "shr"] {
        let f = planes("Float64", kind, "i64", &["i64", "i32"]);
        let host = host_values(&format!("{kind}_widths"), &f, "i64", &["i64", "i32"], &rows);
        for (k, (x, n)) in pairs.iter().enumerate() {
            let want = match (kind, (0..64).contains(n)) {
                ("shl", true) => wrap(x << n, "i64"),
                ("shr", true) => x >> n,
                ("shl", false) => 0,
                _ => -i128::from(*x < 0),
            };
            assert_eq!(host[k], want.to_string(), "{x} {kind} {n}");
        }
    }
}

/// One operation of a signed integer dtype at the edges of its range: (kind, operands, the numerics contract's result).
type Edge = (&'static str, Vec<i128>, i128);

/// The edges of the signed dtype `dtype`: the negation and the absolute value of the minimum are the minimum itself (they wrap),
/// the minimum divided by -1 is the minimum and its remainder is 0 (the divisor guard), and the maximum plus one and the minimum
/// minus one wrap. For the 64-bit `i64` the rows past 2^53 (the last integer every value below which a float64 holds) are
/// exact: 2^53 + 1, a product of it, and a product past the maximum that wraps.
fn edges(dtype: &str) -> Vec<Edge> {
    let (least, most) = if dtype == "i64" {
        (i128::from(i64::MIN), i128::from(i64::MAX))
    } else {
        (i128::from(i32::MIN), i128::from(i32::MAX))
    };
    let mut rows: Vec<Edge> = vec![
        ("neg", vec![least], least),
        ("abs", vec![least], least),
        ("abs", vec![-5], 5),
        ("floordiv", vec![least, -1], least),
        ("mod", vec![least, -1], 0),
        ("mod", vec![-7, 2], 1),
        ("add", vec![most, 1], least),
        ("sub", vec![least, 1], most),
        ("neg", vec![most], -most),
        ("mul", vec![most, 2], -2),
    ];
    if dtype == "i64" {
        let past = (1i128 << 53) + 1;
        rows.extend([
            ("add", vec![1 << 53, 1], past),
            ("mul", vec![past, 3], 3 * past),
            ("floordiv", vec![3 * past, 3], past),
        ]);
    }
    rows
}

/// The literal of `x` in a driver: the 64-bit minimum is not a literal of C, so it is written as an expression.
fn literal(x: i128) -> String {
    if x == i128::from(i64::MIN) {
        "(-9223372036854775807LL - 1)".into()
    } else {
        x.to_string()
    }
}

/// Oracle: `edges`, the numerics contract's results. Each operation is run in the C text and in the host text under `SANITIZE`, in
/// both real modes (an integer does not depend on the unit's real), so a negation, a sum or a quotient written as a plain signed
/// operator stops the run, a remainder of the minimum by -1 that is computed traps, and an integer held as a real loses the
/// rows past 2^53 (or past 2^24 in the float32 mode).
#[test]
fn the_edges_of_a_signed_index_wrap_and_divide_guarded_in_the_c_and_host_texts() {
    for scalar in ["Float64", "Float32"] {
        for dtype in ["i32", "i64"] {
            for (k, (kind, args, want)) in edges(dtype).into_iter().enumerate() {
                let inputs = vec![dtype; args.len()];
                let row: Vec<String> = args.iter().map(|x| literal(*x)).collect();
                let row: Vec<&str> = row.iter().map(String::as_str).collect();
                let f = planes(scalar, kind, dtype, &inputs);
                let test = format!("{kind}_{dtype}_{k}_{scalar}");
                let c = c_values(&test, &f, dtype, &inputs, &[&row]);
                let host = host_values(&test, &f, dtype, &inputs, &[&row]);
                assert_eq!(
                    c,
                    [want.to_string()],
                    "c: {kind} {args:?} of {dtype}, {scalar}"
                );
                assert_eq!(host, c, "host: {kind} {args:?} of {dtype}, {scalar}");
            }
        }
    }
}

/// Oracle: two's complement modulo 2^64 (`wrap`): the greatest `i64` read from a plane, added to 0 and to 1 and stored, is
/// itself and the least `i64`; 2^53 plus 1 is 2^53 + 1. A float64 holds none of these past 2^53, so a text that holds an
/// integer as a real gives another value, and under `SANITIZE` its conversion back to the integer stops the run.
#[test]
fn the_greatest_i64_in_a_plane_goes_through_an_add_and_a_store_exactly() {
    let most = i128::from(i64::MAX);
    let pairs = [(most, 0), (most, 1), (1 << 53, 1)];
    let texts: Vec<[String; 2]> = pairs
        .iter()
        .map(|(x, y)| [literal(*x), literal(*y)])
        .collect();
    let rows: Vec<Vec<&str>> = texts
        .iter()
        .map(|r| r.iter().map(String::as_str).collect())
        .collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    let f = planes("Float64", "add", "i64", &["i64", "i64"]);
    let c = c_values("most_i64", &f, "i64", &["i64", "i64"], &rows);
    let host = host_values("most_i64", &f, "i64", &["i64", "i64"], &rows);
    for (k, (x, y)) in pairs.iter().enumerate() {
        assert_eq!(c[k], wrap(x + y, "i64").to_string(), "c: {x} + {y}");
    }
    assert_eq!(host, c);
}

/// Oracle: the input itself. An `i64` plane read and stored unchanged round-trips 2^53 + 1, its negation and the least `i64`
/// in both real modes; a text that holds an integer as a real rounds 2^53 + 1 to 2^53 (or past 2^24 in the float32 mode).
#[test]
fn an_i64_plane_round_trips_two_to_the_53_plus_one_exactly() {
    let past = (1i128 << 53) + 1;
    let values = [past, -past, i128::from(i64::MIN)];
    let texts: Vec<String> = values.iter().map(|x| literal(*x)).collect();
    let rows: Vec<[&str; 1]> = texts.iter().map(|x| [x.as_str()]).collect();
    let rows: Vec<&[&str]> = rows.iter().map(|r| r.as_slice()).collect();
    for scalar in ["Float64", "Float32"] {
        let slots = vec![slot(Role::PlaneIn, "a0", Dtype::integer("i64"), 1)];
        let f = stored(scalar, "i64", slots, |c| {
            leaf(c, "plane_in", "a0", "i64", 1)
        });
        let c = c_values(&format!("round_trip_{scalar}"), &f, "i64", &["i64"], &rows);
        let want: Vec<String> = values.iter().map(i128::to_string).collect();
        assert_eq!(c, want, "{scalar}");
    }
}

/// The sample index of a unit whose IR types it `int32` (a winner's sample, cast to `uint32` beside a keyed store) is
/// written in the host unit in its row's width, `std::int32_t`, rather than refused. Reference: the unit spelling of
/// `int32` in the contract's integer table and the run's sample index 3.
#[test]
fn a_sample_index_of_dtype_int32_is_written_in_the_host_unit() {
    let f = stored("Float64", "uint32", vec![], |c| {
        let sample = make(c, "SampleIndex", "int32", &[], "()");
        make(
            c,
            "Op",
            "uint32",
            &[sample],
            "(('kind', 'cast'), ('literal', 'uint32'))",
        )
    });
    let main = "\nint main() {\n    std::uint32_t y[4] = {9, 9, 9, 9};\n    eagle::plugin::ScalarHandle hy;\n    hy.data = y;\n    hy.samples = 4;\n    void* params[1] = {&hy};\n    k_host(params, 0, 4, 4);\n    std::printf(\"%u\\n\", (unsigned)y[3]);\n    return 0;\n}\n";
    assert_eq!(run_host("sample_int32", &f, main).trim(), "3");
}

/// Oracle: the literal itself. An `i64` constant past 2^53 (2^53 + 1) added to 0 read from a plane is stored exactly; a literal
/// written as a real rounds it to 2^53.
#[test]
fn an_i64_constant_past_two_to_the_53_is_written_exactly() {
    let slots = vec![slot(Role::PlaneIn, "a0", Dtype::integer("i64"), 1)];
    let f = stored("Float64", "i64", slots, |c| {
        let a = leaf(c, "plane_in", "a0", "i64", 1);
        let past = make(c, "Const", "i64", &[], "(('literal', 9007199254740993),)");
        op(c, "add", "i64", &[a, past])
    });
    let c = c_values("i64_literal", &f, "i64", &["i64"], &[&["0"]]);
    assert_eq!(c, ["9007199254740993"]);
}

/// `w[0] = min(w[0], sample)` over the samples, `sample` the sample's number as a plane integer of `lanes` (the winner plane of
/// a kernel of that index width): the sink a winner launch writes.
fn winner(lanes: &str) -> Fixture {
    // SAFETY: the context is made here and freed by the fixture's drop.
    let c = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    let sample = make(c, "SampleIndex", "i64", &[], "()");
    let lane = op(c, "cast", lanes, &[sample]);
    let first = make(c, "Const", "i64", &[], "(('literal', 0),)");
    let record = make(
        c,
        "Update",
        lanes,
        &[lane, first],
        "(('kind', 'update'), ('role', 'plane_out'), ('name', 'w'), ('op', 'min'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'zero'), ('axes', ()))",
    );
    let w = slot(Role::PlaneOut, "w", Dtype::integer(lanes), 0);
    over(c, "Float64", vec![record], vec![w])
}

/// The first sample of the run past 2^32 and the run's samples: the samples a kernel of index width 64 numbers.
const WIDE_BASE: u64 = (1 << 32) + 5;

/// Oracle: the minimum of the sample numbers `WIDE_BASE`, `WIDE_BASE + 1`, `WIDE_BASE + 2` over an all-ones winner is `WIDE_BASE`,
/// which only a 64-bit unsigned winner holds; the C text folds it in order, under `SANITIZE`.
#[test]
fn a_winner_of_index_width_64_records_a_sample_past_2_32_in_the_c_text() {
    let f = winner("uint64");
    let main = format!(
        "int main(void) {{\n    uint64_t w[1] = {{UINT64_MAX}};\n    k_args_t args = {{0}};\n    args.wout_w = w;\n    if (k_c(&args, {WIDE_BASE}LL, 3, {WIDE_BASE}LL + 3) != HAWK_OK) return 1;\n    printf(\"%llu\\n\", (unsigned long long)w[0]);\n    return 0;\n}}\n"
    );
    assert_eq!(
        run_c("wide_winner", &f, &main).trim(),
        WIDE_BASE.to_string()
    );
}

/// Oracle: as for the C text: the host text's atomic minimum at the winner's 64 bits keeps `WIDE_BASE` over an all-ones winner.
/// The unit is built as a backend builds a kernel of index width 64: with the library's 64-bit address type.
#[test]
fn a_winner_of_index_width_64_records_a_sample_past_2_32_in_the_host_text() {
    let f = winner("uint64");
    let main = format!(
        "\nint main() {{\n    std::uint64_t w[1] = {{~std::uint64_t{{0}}}};\n    eagle::plugin::ScalarHandle hw;\n    hw.data = w;\n    hw.samples = 1;\n    void* params[1] = {{&hw}};\n    k_host(params, {WIDE_BASE}LL, 3, {WIDE_BASE}LL + 3);\n    std::printf(\"%llu\\n\", static_cast<unsigned long long>(w[0]));\n    return 0;\n}}\n"
    );
    let printed = run_host_with("wide_winner", &f, &main, &["RAPTOR_ADDRESS_BITS=64"]);
    assert_eq!(printed.trim(), WIDE_BASE.to_string());
}

/// Oracle: the integer table's `uint64` row spelled for the unit text, and the library's atomic minimum, which the device
/// instantiates at 64-bit unsigned (`atomicMin` on `unsigned long long`).
#[test]
fn a_winner_of_index_width_64_is_a_64_bit_unsigned_plane_in_the_device_text() {
    let f = winner("uint64");
    let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason))
        .text;
    assert!(text.contains("aether::View<std::uint64_t"), "{text}");
    assert!(
        text.contains("aether::accum::atomic::minAt(wout_w("),
        "{text}"
    );
    assert!(text.contains("static_cast<std::uint64_t>("), "{text}");
}

/// `finish done when x > 0.5`, counting the samples it finishes in the plane `finished_count` of `count`.
fn finishing(count: &str) -> Fixture {
    // SAFETY: the context is made here and freed by the fixture's drop.
    let c = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    let x = leaf(c, "plane_in", "x", "f64", 2);
    let half = make(c, "Const", "f64", &[], "(('literal', 0.5),)");
    let past = op(c, "gt", "bool", &[x, half]);
    let done = make(c, "Finish", "bool", &[past], "(('name', 'done'),)");
    let slots = vec![
        slot(Role::Terminated, "done", Dtype::Bool, 0),
        slot(Role::Lookup, "finished_count", Dtype::integer(count), 1),
        slot(Role::PlaneIn, "x", Dtype::F64, 2),
    ];
    let mut f = over(c, "Float64", vec![done], slots);
    f.unit.walk.as_mut().unwrap().finish = Some("done".into());
    f
}

/// The count a run starts from, one below 2^32, and what it ends at after the two of three samples that finish:
/// 2^32 + 1, which only a 64-bit count holds.
const COUNT_FROM: u64 = (1 << 32) - 1;

/// The samples `x` of the finishing runs: the first and last pass 0.5 and finish.
const FINISHING_X: &str = "{1.0, 0.0, 1.0}";

/// Oracle: two of the three samples finish (x > 0.5), so the count goes from `COUNT_FROM` to `COUNT_FROM + 2`, past 2^32;
/// the C text adds them in order, under `SANITIZE`.
#[test]
fn a_finished_count_of_index_width_64_passes_2_32_in_the_c_text() {
    let f = finishing("uint64");
    let main = format!(
        "int main(void) {{\n    uint64_t count[1] = {{{COUNT_FROM}ULL}};\n    uint8_t done[3] = {{0}};\n    double x[3] = {FINISHING_X};\n    k_args_t args = {{0}};\n    args.trm_done = done;\n    args.lut_finished_count = count;\n    args.psc_x = x;\n    if (k_c(&args, 0, 3, 3) != HAWK_OK) return 1;\n    printf(\"%llu\\n\", (unsigned long long)count[0]);\n    return 0;\n}}\n"
    );
    assert_eq!(
        run_c("wide_count", &f, &main).trim(),
        (COUNT_FROM + 2).to_string()
    );
}

/// Oracle: as for the C text; the host text commits the samples' tally to the count at its 64 bits.
#[test]
fn a_finished_count_of_index_width_64_passes_2_32_in_the_host_text() {
    let f = finishing("uint64");
    let main = format!(
        "\nint main() {{\n    std::uint64_t count[1] = {{{COUNT_FROM}ULL}};\n    bool done[3] = {{false, false, false}};\n    double x[3] = {FINISHING_X};\n    eagle::plugin::ScalarHandle hd, hc, hx;\n    hd.data = done;\n    hd.samples = 3;\n    hc.data = count;\n    hc.samples = 1;\n    hx.data = x;\n    hx.samples = 3;\n    void* params[3] = {{&hd, &hc, &hx}};\n    k_host(params, 0, 3, 3);\n    std::printf(\"%llu\\n\", static_cast<unsigned long long>(count[0]));\n    return 0;\n}}\n"
    );
    let printed = run_host_with("wide_count", &f, &main, &["RAPTOR_ADDRESS_BITS=64"]);
    assert_eq!(printed.trim(), (COUNT_FROM + 2).to_string());
}

/// Oracle: the integer table's `uint64` row in the unit text, and CUDA's 64-bit `atomicAdd`, which takes
/// `unsigned long long`; no 32-bit cell is named for the count.
#[test]
fn a_finished_count_of_index_width_64_is_added_at_64_bits_in_the_device_text() {
    let f = finishing("uint64");
    let text = render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
        .unwrap_or_else(|why| panic!("device: {}", why.reason))
        .text;
    assert!(text.contains("const_cast<std::uint64_t*>("), "{text}");
    assert!(
        text.contains("atomicAdd(reinterpret_cast<unsigned long long*>(cell), 1u);"),
        "{text}"
    );
    assert!(!text.contains("std::uint32_t"), "{text}");
}

/// Oracle: the count of finished samples is an unsigned plane integer; a signed one is refused by name in every wing.
#[test]
fn a_finished_count_of_a_signed_dtype_is_refused_by_name_in_every_wing() {
    let f = finishing("int32");
    let (json, device) = (f.unit.to_json(), f.device_json());
    let reasons = [
        writer_c::c::write(f.ctx, f.walk, &f.unit)
            .err()
            .map(|why| why.reason),
        render_with::<Host>(f.ctx, f.walk, json.as_bytes())
            .err()
            .map(|why| why.reason),
        render_with::<Device>(f.ctx, f.walk, device.as_bytes())
            .err()
            .map(|why| why.reason),
    ];
    for reason in reasons {
        let reason = reason.expect("a signed count is refused");
        assert!(
            reason.contains("dtype int32, which is not an unsigned plane integer"),
            "{reason}"
        );
    }
}

/// Oracle: the embedded backend's build card: every integer operation of every plane and index row is written with operands
/// of its own row, so the C text compiles with no conversion warning.
#[test]
fn every_integer_operation_of_every_row_compiles_under_the_embedded_build_card() {
    for dtype in ["i32", "i64", "int32", "uint32", "uint64"] {
        for (kind, arity) in [
            ("shl", 2),
            ("shr", 2),
            ("floordiv", 2),
            ("mod", 2),
            ("band", 2),
            ("bor", 2),
            ("bxor", 2),
            ("min", 2),
            ("max", 2),
            ("minimum", 2),
            ("maximum", 2),
            ("clamp_index", 2),
            ("abs", 1),
            ("neg", 1),
        ] {
            let f = planes("Float64", kind, dtype, &vec![dtype; arity]);
            embedded_c::embedded_build(&format!("{kind}_{dtype}"), f.ctx, f.walk, &f.unit)
                .unwrap_or_else(|why| panic!("{kind} of {dtype}: {why}"));
        }
    }
}

/// `y = outer(inner(a0, a1), a2)` over three planes of the integer dtype `dtype`, `y` of the same dtype.
fn nested_extrema(dtype: &str, outer: &str, inner: &str) -> Fixture {
    let slots = (0..3)
        .map(|j| slot(Role::PlaneIn, &format!("a{j}"), dtype_of(dtype), j + 1))
        .collect();
    stored("Float64", dtype, slots, |c| {
        let a: Vec<u32> = (0..3)
            .map(|j| leaf(c, "plane_in", &format!("a{j}"), dtype, j as usize + 1))
            .collect();
        let smaller = op(c, inner, dtype, &[a[0], a[1]]);
        op(c, outer, dtype, &[smaller, a[2]])
    })
}

/// Oracle: the writers' own integer `max` and `min`: on integer elements no value is missing, so the maximum and minimum that
/// keep one are written as exactly the text of the unit that takes `max` and `min`, in every writer.
#[test]
fn an_integer_maximum_and_minimum_are_written_as_the_integer_max_and_min() {
    let keeping = nested_extrema("int32", "maximum", "minimum");
    let plain = nested_extrema("int32", "max", "min");
    let host = |f: &Fixture| {
        render_with::<Host>(f.ctx, f.walk, f.unit.to_json().as_bytes())
            .unwrap_or_else(|why| panic!("host: {}", why.reason))
            .body
    };
    let device = |f: &Fixture| {
        render_with::<Device>(f.ctx, f.walk, f.device_json().as_bytes())
            .unwrap_or_else(|why| panic!("device: {}", why.reason))
            .body
    };
    let c = |f: &Fixture| {
        writer_c::c::write(f.ctx, f.walk, &f.unit)
            .unwrap_or_else(|why| panic!("c: {}", why.reason))
            .source
    };
    assert_eq!(host(&keeping), host(&plain));
    assert_eq!(device(&keeping), device(&plain));
    assert_eq!(c(&keeping), c(&plain));
    assert!(
        !host(&keeping).contains("aether::math::"),
        "{}",
        host(&keeping)
    );
}

/// Oracle: Rust's `i32::max` and `i32::min` over the rows, the 32-bit bounds included.
#[test]
fn an_integer_maximum_of_a_minimum_computes_the_larger_of_the_smaller_in_the_host_and_c_texts() {
    let values: [[i32; 3]; 5] = [
        [1, 2, 0],
        [-5, 3, -7],
        [i32::MIN, 0, i32::MIN + 1],
        [i32::MAX, i32::MAX - 1, -1],
        [4, 4, 4],
    ];
    let texts: Vec<[String; 3]> = values
        .iter()
        .map(|r| {
            r.map(|x| {
                if x == i32::MIN {
                    "-2147483647 - 1".into()
                } else {
                    x.to_string()
                }
            })
        })
        .collect();
    let rows: Vec<Vec<&str>> = texts
        .iter()
        .map(|r| r.iter().map(String::as_str).collect())
        .collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    let want: Vec<String> = values
        .iter()
        .map(|r| r[0].min(r[1]).max(r[2]).to_string())
        .collect();
    let f = nested_extrema("int32", "maximum", "minimum");
    let inputs = ["int32"; 3];
    assert_eq!(
        host_values("extrema_int32", &f, "int32", &inputs, &rows),
        want
    );
    assert_eq!(c_values("extrema_int32", &f, "int32", &inputs, &rows), want);
}

/// `y = table[k]` under the edge rule `edge`, over a one-axis table of reals and an index plane `k` of dtype `index`.
fn table_at(index: &str, edge: &str) -> Fixture {
    let slots = vec![
        slot(Role::Lookup, "table", Dtype::F64, 1),
        slot(Role::PlaneIn, "k", dtype_of(index), 2),
    ];
    stored("Float64", "f64", slots, |c| {
        let table = make(
            c,
            "Leaf",
            "f64",
            &[],
            "(('kind', 'table_read'), ('role', 'lookup'), ('name', 'table'), ('quantity', None), ('wire_index', 1), ('sorted', False), ('axes', ()))",
        );
        let k = leaf(c, "plane_in", "k", index, 2);
        make(
            c,
            "At",
            "f64",
            &[table, k],
            &format!("(('kind', 'at'), ('literal', None), ('edge', '{edge}'))"),
        )
    })
}

/// Oracle: the embedded backend's build card: a read of a table at an index of each index row (the IR reads a table only at
/// `i32` or `i64`, both signed), under every edge rule, compiles with no warning.
#[test]
fn a_table_read_at_an_index_of_every_index_row_compiles_under_the_embedded_build_card() {
    for index in ["i32", "i64"] {
        for edge in ["clamp", "wrap", "zero", "unchecked"] {
            let f = table_at(index, edge);
            embedded_c::embedded_build(&format!("at_{index}_{edge}"), f.ctx, f.walk, &f.unit)
                .unwrap_or_else(|why| panic!("{edge} read at {index}: {why}"));
        }
    }
}

/// Oracle: the embedded backend's build card: a draw of each distribution from a seed plane of every integer row and a constant
/// counter writes its stream words in `uint64_t` alone, so the C text compiles with no warning.
#[test]
fn a_draw_from_a_seed_of_every_integer_row_compiles_under_the_embedded_build_card() {
    for seed in ["i32", "i64", "int32", "uint32", "uint64"] {
        for kind in ["random_uniform", "random_normal"] {
            let slots = vec![slot(Role::PlaneIn, "seed", dtype_of(seed), 1)];
            let f = stored("Float64", "f64", slots, |c| {
                let s = leaf(c, "plane_in", "seed", seed, 1);
                let counter = make(c, "Const", "i32", &[], "(('literal', 3),)");
                op(c, kind, "f64", &[s, counter])
            });
            embedded_c::embedded_build(&format!("{kind}_{seed}"), f.ctx, f.walk, &f.unit)
                .unwrap_or_else(|why| panic!("{kind} from {seed}: {why}"));
        }
    }
}
