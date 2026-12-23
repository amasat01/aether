//! The plain-C writer's promises about its own text: the audit refuses a spelling its rules forbid (each rule its own text), a
//! unit it writes passes its own audit, and the report it starts states its audit verdict and the deviations of its rules, with
//! the entry for a kernel that compares reals for exact equality.
//!
//! The unit is written from a built graph.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_wings as _;

use aether_contract::json::{Contract, Json};
use aether_contract::types::{Access, Dtype, Role, Slot, Unit, Walk};
use codec::sha256;
use raptor_door::decl::{rx_canonical, rx_ctx_free, rx_ctx_new, rx_last_error, rx_make};
use raptor_door::safe::RxCtxPtr;
use raptor_ir::record::Ctx;
use std::ffi::{CStr, CString};
use writer_c::audit::audit;
use writer_c::render;

/// A unit of the shape the writer makes.
const CLEAN: &str = "/* u.c */\n#include <math.h>\n#include \"u.h\"\nint f(void)\n{\n    for (;;) {\n        return 0;\n    }\n}\n";

/// Oracle: the rule list in the module text; the clean unit has no hit.
#[test]
fn a_clean_unit_has_no_hit() {
    assert_eq!(
        audit(CLEAN, "/* u.h */\n", "u"),
        [] as [std::string::String; 0]
    );
}

/// Oracle: one text per rule, each naming its rule.
#[test]
fn each_rule_names_itself() {
    let cases = [
        ("int *p = malloc(4);\n", "audit.token"),
        ("#include <stdio.h>\n", "audit.include"),
        ("int a; // c\n", "audit.comment"),
        ("int a[2] = {1, 2};\n", "audit.init"),
        ("for (;;) return;\n", "audit.for"),
        ("switch (x) {\n", "audit.token"),
    ];
    for (text, rule) in cases {
        let hits = audit(text, "", "u");
        assert!(hits.iter().any(|h| h.contains(rule)), "{text}: {hits:?}");
    }
}

/// Oracle: words inside block comments and string literals are prose, not code.
#[test]
fn prose_is_not_read_as_code() {
    assert_eq!(
        audit("/* malloc goto */\nchar *s = \"free\";\n", "", "u"),
        [] as [std::string::String; 0]
    );
}

/// A unit of `Float64` over no sinks yet, as the contract writes it.
const UNIT: &str = r#"{"v":3,"name":"k","scalar":"Float64","kind":{"guard":{"Masks":[]},"samples":false,"sink":"Plain"},"form":"Plain","sinks":[],"segment":null,"thread_box":null,"planed_scratch":[],"rows":1,"team":null,"build":{"form":{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2},"fold_form":"Auto","lanes":{"run_max":8,"tile":[4,64]},"cells_row":0,"blend":true,"warps":1},"machine":{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{"l1d_bytes":65536,"l2_bytes":4194304},"select_weight":{"float64":1.5}},"exports":{"Sizes":[1,2,3,4,5]},"literal_table":false}"#;

/// A node of the class and dtype over the operands, in the context `c`.
fn make(c: *mut Ctx, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
    let (class, dtype, fields) = (
        CString::new(class).unwrap(),
        CString::new(dtype).unwrap(),
        CString::new(fields).unwrap(),
    );
    let mut out = 0;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.cast(),
            class.as_ptr(),
            dtype.as_ptr(),
            [].as_ptr(),
            0,
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr(),
            fields.as_bytes().len(),
            &mut out,
        )
    };
    // SAFETY: the context is live; the error text is NUL-terminated and read before the next call.
    let why = || unsafe { CStr::from_ptr(rx_last_error(c.cast_const().cast())) }.to_string_lossy();
    assert_eq!(status, 0, "{}", why());
    out
}

/// A kernel `y = real(x <op> z)` over two real planes, as the writer reads it: the context and the rendered document.
fn rendered(kind: &str) -> Json {
    // SAFETY: the context is made here and freed at the end of this function.
    let ctx = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    let c = ctx.raw().cast::<Ctx>();
    let leaf = |name: &str, index: usize| {
        make(
            c,
            "Leaf",
            "f64",
            &[],
            &format!("((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", {name:?}), (\"quantity\", None), (\"wire_index\", {index}), (\"sorted\", False))"),
        )
    };
    let (x, z) = (leaf("x", 1), leaf("z", 2));
    let compared = make(
        c,
        "Op",
        "bool",
        &[x, z],
        &format!("((\"kind\", {kind:?}), (\"literal\", None))"),
    );
    let value = make(
        c,
        "Op",
        "f64",
        &[compared],
        "((\"kind\", \"cast\"), (\"literal\", None))",
    );
    let y = make(c, "Assign", "f64", &[value], "(('name', 'y'),)");
    let mut walk = u32::MAX;
    // SAFETY: the sink list holds one live handle and `walk` receives the handle of the walk.
    let status = unsafe {
        rx_canonical(
            c.cast(),
            [y].as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &mut walk,
        )
    };
    assert_eq!(status, 0);
    let slot = |role, name: &str, index| Slot {
        role,
        name: name.into(),
        dtype: Dtype::F64,
        shape: vec![],
        index,
        axes: None,
        zeroed: false,
    };
    let mut unit = Unit::from_json(UNIT).expect("a unit");
    unit.sinks = vec![y];
    unit.walk = Some(Walk {
        access: Access::SampleLocal,
        finish: None,
        slots: vec![
            slot(Role::Mutable, "y", 0),
            slot(Role::PlaneIn, "x", 1),
            slot(Role::PlaneIn, "z", 2),
        ],
    });
    let written = render(ctx, walk, unit.to_json().as_bytes()).expect("a unit text");
    // SAFETY: the context was made above and nothing reads it after this.
    unsafe { rx_ctx_free(ctx.raw()) };
    Contract::parse(&written.text)
        .expect("the document is JSON")
        .0
}

/// The report's member of the name, as its JSON text.
fn member(report: &Json, name: &str) -> String {
    report
        .get(name)
        .unwrap_or_else(|| panic!("the report has no {name}"))
        .to_text()
}

/// Oracle: the verdict and the three reasons the report of an embedded-C unit has always stated, worked by hand: the audit is
/// clean (the writer ran it on its own text) and states the SHA-256 of the source and the header it read, as the document holds them, and the deviations are the checker rules the text cannot satisfy, three of them,
/// a fourth for the exact comparison of reals the kernel makes, naming the walk position of the site.
#[test]
fn the_report_states_the_audit_verdict_and_four_deviations_for_an_exact_float_compare() {
    let document = rendered("eq");
    let report = document.get("report").expect("a report");
    let digest = |key: &str| {
        sha256::hex(
            document
                .get(key)
                .and_then(Json::str)
                .expect("a text")
                .as_bytes(),
        )
    };
    let audited = format!(
        r#"{{"hits":[],"sha256":{{"c":"{}","h":"{}"}}}}"#,
        digest("c"),
        digest("h")
    );
    assert_eq!(member(report, "audit"), audited);
    let sites = member(report, "fp_equality_sites");
    assert_ne!(sites, "[]", "the kernel compares reals for equality");
    let deviations = report.get("deviations").expect("deviations").arr().to_vec();
    let rules: Vec<_> = deviations
        .iter()
        .map(|d| {
            d.get("rule")
                .and_then(|r| r.str())
                .unwrap_or("")
                .to_string()
        })
        .collect();
    assert_eq!(
        rules,
        [
            "misra-c2012-8.7",
            "misra-c2012-9.3",
            "misra-c2012-2.3",
            "float-equality"
        ]
    );
    assert_eq!(member(&deviations[3], "sites"), sites);
    assert_eq!(member(&deviations[3], "category"), r#""note""#);
}

/// Oracle: the same kernel with an ordering compare states no equality site and so only the three standing deviations.
#[test]
fn a_kernel_without_an_exact_compare_states_three_deviations() {
    let document = rendered("lt");
    let report = document.get("report").expect("a report");
    assert_eq!(member(report, "fp_equality_sites"), "[]");
    assert_eq!(report.get("deviations").expect("deviations").arr().len(), 3);
}
