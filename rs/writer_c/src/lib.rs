//! The plain-C wing of the writers: a unit of elementwise nodes as a freestanding C99 translation unit, its header and its
//! report, written as one JSON document the C library builds from. It states the wing's facts (`C`).
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
// the IR core and the wing analyses the door declares resolve against these crates in the test binary
#[cfg(test)]
use raptor_ir as _;
#[cfg(test)]
use raptor_wings as _;

pub mod audit;
pub mod c;
pub mod door;

use aether_contract::answer::Facts;
use aether_contract::answer::Meta;
use aether_contract::json::Json;
use aether_contract::refuse::{nib, unknown, Refusal};
use aether_contract::wing::WingFacts;
use aether_writers::unit::entry::{lowered, mix_planes, Written};
use aether_writers::unit::wing::Wing;
use c::{ArgumentRecord, CReport, DomainSite, IndexSite};
use codec::sha256;
use raptor_door::safe::RxCtxPtr;
use std::borrow::Cow;

/// The plain-C wing: a loop over the samples, in the float64 and float32 modes, the units of a library built together. Its
/// text is written whole by `render`, not around a body the core renders.
pub struct C;

impl Wing for C {
    const FACTS: &'static WingFacts = &WingFacts {
        name: Cow::Borrowed("c"),
        meta_word: Cow::Borrowed("host"),
        sample_per_thread: false,
        writes_emulated: false,
        emulated: aether_contract::wing::EMULATED,
        writes_warp_form: false,
        box_lanes_max: 0,
        flat_loop_elements: 0,
        unit_image: false,
        unit_includes: Cow::Borrowed(c::UNIT_INCLUDES),
        stack_value_bytes: 0,
    };
}

/// The plain-C unit of a walk and a build contract. Its text is the document the C library builds from: the source, the header
/// and the report the writer started, as one JSON object.
///
/// # Errors
/// A refusal when the text is not a unit or a node of it is not written by the plain-C writer.
pub fn render(ctx: RxCtxPtr, walk: u32, unit: &[u8]) -> Result<Written, Refusal> {
    let text = std::str::from_utf8(unit).map_err(|_| unknown("a unit whose text is not UTF-8"))?;
    let prepared = lowered(ctx, walk, text)?;
    let written = c::write(ctx, prepared.walk, &prepared.unit)?;
    let name = prepared.unit.name.clone();
    let hits = audit::audit(&written.source, &written.header, &name);
    if !hits.is_empty() {
        return Err(nib(hits.join("\n")));
    }
    let report = c_report_json(&written.report, &written.source, &written.header);
    let document = Json::Obj(vec![
        ("c".into(), Json::Str(written.source.clone())),
        ("h".into(), Json::Str(written.header)),
        ("report".into(), report),
    ]);
    Ok(Written {
        text: document.to_text(),
        body: written.source,
        meta: Meta {
            target: C::FACTS.meta_word.to_string(),
            precision: "float64".into(),
            vectorised: false,
            thread_box: None,
        },
        facts: Facts {
            symbol: format!("{name}_c"),
            mix_planes: mix_planes(ctx, prepared.walk)?,
            ..Facts::default()
        },
        entry: name,
    })
}

/// The report the plain-C writer started, as the document's JSON object; its audit states the SHA-256 of the source and of the
/// header it read, as written, so a build can tell the text the audit read from any other.
fn c_report_json(report: &CReport, source: &str, header: &str) -> Json {
    let number = |n: i64| Json::Num(n.to_string());
    let text = |t: &str| Json::Str(t.into());
    let argument = |a: &ArgumentRecord| {
        let mut members = vec![
            ("field".into(), text(&a.field)),
            ("role".into(), text(a.role)),
            ("dir".into(), text(a.dir)),
            ("dtype".into(), text(&a.dtype)),
            (
                "shape".into(),
                Json::Arr(a.shape.iter().map(|&d| number(d)).collect()),
            ),
        ];
        if let Some(length) = &a.length {
            members.push(("length".into(), text(length)));
        }
        Json::Obj(members)
    };
    let loop_row = |(i, trips): (usize, &i64)| {
        Json::Obj(vec![
            ("node".into(), Json::Str(format!("loop{i}"))),
            ("trips".into(), number(*trips)),
        ])
    };
    let index_row = |site: &IndexSite| {
        let (status, reason) = if site.proven {
            ("proven", "literal indices inside the plane's stated axes")
        } else {
            ("clamped", "a run-time index into a plane")
        };
        Json::Obj(vec![
            ("node".into(), number(site.node)),
            ("kind".into(), text("table_read")),
            ("status".into(), text(status)),
            ("reason".into(), text(reason)),
            ("length".into(), Json::Null),
        ])
    };
    let domain_row = |site: &DomainSite| {
        Json::Obj(vec![
            ("node".into(), number(site.node)),
            ("op".into(), text(site.op)),
            (
                "status".into(),
                text(if site.safe { "safe" } else { "unknown" }),
            ),
            ("reason".into(), text(&site.reason)),
        ])
    };
    let budgets = Json::Obj(vec![
        ("max_trips".into(), number(report.loop_trips.iter().sum())),
        (
            "loops".into(),
            Json::Arr(report.loop_trips.iter().enumerate().map(loop_row).collect()),
        ),
        (
            "ops".into(),
            Json::Obj(
                report
                    .ops
                    .iter()
                    .map(|(k, n)| (k.to_string(), number(*n)))
                    .collect(),
            ),
        ),
        ("fp64_ops".into(), number(report.fp64_ops)),
        (
            "static_bytes".into(),
            Json::Obj(vec![
                ("tapes".into(), number(0)),
                ("carries".into(), number(report.carried_bytes)),
                ("temporaries".into(), number(report.temporary_bytes)),
                (
                    "estimate".into(),
                    number(report.temporary_bytes + report.carried_bytes),
                ),
                ("total".into(), Json::Null),
            ]),
        ),
    ]);
    let words = |words: &[&str]| Json::Arr(words.iter().map(|w| text(w)).collect());
    Json::Obj(vec![
        ("kernel".into(), text(&report.kernel)),
        ("generator".into(), text(c::GENERATOR)),
        ("walk_digest".into(), text(&report.walk_digest)),
        (
            "scalar_mode".into(),
            Json::Str(format!("float{}", report.float_bits)),
        ),
        (
            "interface".into(),
            Json::Arr(report.interface.iter().map(argument).collect()),
        ),
        ("budgets".into(), budgets),
        (
            "indices".into(),
            Json::Arr(report.index_sites.iter().map(index_row).collect()),
        ),
        (
            "fp_domain".into(),
            Json::Arr(report.domain_sites.iter().map(domain_row).collect()),
        ),
        (
            "fp_equality_sites".into(),
            Json::Arr(report.equality_sites.iter().map(|&at| number(at)).collect()),
        ),
        ("int_division_sites".into(), Json::Arr(vec![])),
        ("int_ub_sites".into(), Json::Arr(vec![])),
        ("literal_specials".into(), Json::Arr(vec![])),
        (
            "libm".into(),
            Json::Arr(report.libm.iter().map(|n| text(n)).collect()),
        ),
        ("helpers".into(), Json::Arr(vec![])),
        ("core".into(), Json::Arr(vec![])),
        ("core_version".into(), text(c::GENERATOR)),
        ("deviations".into(), deviations(&report.equality_sites)),
        ("unsupported_checked".into(), words(&c::REFUSED)),
        // the writer ran the audit on its own text and refused a hit, so a text that is answered has none
        (
            "audit".into(),
            Json::Obj(vec![
                ("hits".into(), Json::Arr(vec![])),
                (
                    "sha256".into(),
                    Json::Obj(vec![
                        ("c".into(), text(&sha256::hex(source.as_bytes()))),
                        ("h".into(), text(&sha256::hex(header.as_bytes()))),
                    ]),
                ),
            ]),
        ),
    ])
}

/// The rules of the checker the text cannot satisfy, as `(rule, category, reason)`.
const DEVIATIONS: [(&str, &str, &str); 3] = [
    ("misra-c2012-8.7", "advisory", "the entry function and its args struct are the unit's exported API, referenced from the consumer's translation unit, so a single-unit analysis cannot see the reference"),
    ("misra-c2012-9.3", "required", "the emitted C contains no brace initialiser; the audit's audit.init rule refuses any `= {` in the source, so the checker's partial-initialiser report has nothing to apply to"),
    ("misra-c2012-2.3", "advisory", "the HAWK_EMBEDDED_TYPES block is the same text in every header of a build, so a unit that reads no integer still declares hawk_int_t for the units beside it"),
];

/// The deviations of the text from the checker's rules: the three standing ones, and one more naming the walk positions when
/// the kernel compares reals for exact equality (`sites` is not empty).
fn deviations(sites: &[i64]) -> Json {
    let word = |t: &str| Json::Str(t.into());
    let mut rows: Vec<Json> = DEVIATIONS
        .iter()
        .map(|(rule, category, reason)| {
            Json::Obj(vec![
                ("rule".into(), word(rule)),
                ("category".into(), word(category)),
                ("reason".into(), word(reason)),
            ])
        })
        .collect();
    if !sites.is_empty() {
        rows.push(Json::Obj(vec![
            ("rule".into(), word("float-equality")),
            ("category".into(), word("note")),
            (
                "sites".into(),
                Json::Arr(sites.iter().map(|n| Json::Num(n.to_string())).collect()),
            ),
            ("reason".into(), word("the kernel compares reals for exact equality at these walk positions as its author wrote it; the C keeps the comparison and records each site for review")),
        ]));
    }
    Json::Arr(rows)
}
