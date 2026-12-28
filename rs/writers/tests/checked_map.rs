//! A caller's index map is read range-checked: the contract states the fault binding of the map
//! and carries it through the wire, and each writer refuses by name a fault binding it cannot
//! honour and a form that reads the map words without skipping a sample.
// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

use aether_contract::refuse::RefusalKind;
use aether_contract::types::{Grid, MapBits, MapFault, Step, StepOp, TeamStage, Unit};
use aether_writers::stage_body;
use aether_writers::unit::entry::Render;
use aether_writers::unit::wing::WingView;
use raptor_door::safe::RxCtxPtr;
use writer_device::Device;
use writer_host::Host;

/// A host unit over a caller's 64-bit map in groups of two, range-checked into `lk_fault` under map
/// slot 3, with a walk of no slots.
const CHECKED_UNIT: &str = r#"{"v":3,"name":"k","scalar":"Float64","kind":{"guard":"Default","samples":true,"sink":"Plain"},"form":"Plain","sinks":[],"walk":{"access":"SampleLocal","slots":[]},"active":{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","samples":false,"fault":{"binding":"lk_fault","map_slot":3}},"planed_scratch":[],"rows":1,"build":{"form":{"lazy_leaf_width":8,"rolled_fold_min":4,"host_stack_bytes":2097152,"uniform_run":2},"fold_form":"Auto","lanes":{"run_max":8,"tile":[4,64]},"cells_row":0,"blend":true,"warps":1},"machine":{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{"l1d_bytes":65536,"l2_bytes":4194304},"select_weight":{"float64":1.5}},"exports":{"Sizes":[1,2,3,4,5]},"literal_table":false}"#;

/// The checked unit as the contract reads it.
fn checked_unit() -> Unit {
    Unit::from_json(CHECKED_UNIT).unwrap()
}

#[test]
fn the_fault_binding_of_a_caller_map_crosses_the_wire_and_reads_back_equal() {
    let unit = checked_unit();
    let fault = unit.active.as_ref().and_then(|a| a.fault.clone());
    assert_eq!(
        fault,
        Some(MapFault {
            binding: "lk_fault".into(),
            map_slot: 3
        })
    );
    let text = unit.to_json();
    assert!(
        text.contains(r#""fault":{"binding":"lk_fault","map_slot":3}"#),
        "{text}"
    );
    assert_eq!(Unit::from_json(&text).unwrap(), unit);
}

#[test]
fn a_fault_binding_with_a_member_missing_or_unknown_is_refused_by_name() {
    let missing = CHECKED_UNIT.replace(r#","map_slot":3"#, "");
    let why = Unit::from_json(&missing).unwrap_err();
    assert!(why.reason.contains("map_slot"), "{}", why.reason);
    let unknown = CHECKED_UNIT.replace(r#""map_slot":3"#, r#""map_slot":3,"word":1"#);
    let why = Unit::from_json(&unknown).unwrap_err();
    assert!(why.reason.contains("word"), "{}", why.reason);
}

#[test]
fn a_set_without_a_fault_binding_reads_back_without_one() {
    let plain = CHECKED_UNIT.replace(r#","fault":{"binding":"lk_fault","map_slot":3}"#, "");
    let unit = Unit::from_json(&plain).unwrap();
    assert_eq!(unit.active.as_ref().unwrap().fault, None);
    assert!(!unit.to_json().contains(r#""fault""#));
}

/// The refusal both writers give the unit, before either reads the graph.
fn refusals(unit: &Unit) -> [aether_contract::refuse::Refusal; 2] {
    let input = Render {
        unit,
        body: String::new(),
        needs_random: false,
        needs: Default::default(),
        functions: String::new(),
    };
    let on_host =
        writer_host::render::render(unsafe { RxCtxPtr::new(std::ptr::null_mut()) }, 0, &input)
            .map(|_| ())
            .unwrap_err();
    let on_device =
        writer_device::render::render(unsafe { RxCtxPtr::new(std::ptr::null_mut()) }, 0, &input)
            .map(|_| ())
            .unwrap_err();
    [on_host, on_device]
}

#[test]
fn a_fault_binding_without_a_map_or_with_a_negative_slot_is_refused_by_both_writers() {
    let mut prefix = checked_unit();
    prefix.active.as_mut().unwrap().map_binding = None;
    for why in refusals(&prefix) {
        assert_eq!(why.kind, RefusalKind::BadRequest);
        assert!(
            why.reason.contains("fault binding but no map"),
            "{}",
            why.reason
        );
    }
    let mut negative = checked_unit();
    negative
        .active
        .as_mut()
        .unwrap()
        .fault
        .as_mut()
        .unwrap()
        .map_slot = -2;
    for why in refusals(&negative) {
        assert_eq!(why.kind, RefusalKind::BadRequest);
        assert!(why.reason.contains("map slot -2"), "{}", why.reason);
    }
}

/// A team stage over the unit's caller map, of `bits`-bit words, whose one step is a keyed Gram
/// sum of the scratch `u` into the plane `g`.
fn stage_over(unit: &Unit, bits: MapBits) -> TeamStage {
    let mut active = unit.active.clone().unwrap();
    active.map_bits = bits;
    TeamStage {
        grid: Grid::Keys,
        planes: vec![],
        reads: vec![],
        steps: vec![Step {
            op: StepOp::BlockSum,
            n: 2,
            k: 2,
            m: 1,
            max_chunks: 0,
            planes: vec![
                ("u".into(), "u".into()),
                ("v".into(), "u".into()),
                ("out".into(), "g".into()),
            ],
            key_axes: None,
        }],
        active: Some(active),
    }
}

/// A keyed sum over a caller's map of either width reads each key's own rows on both targets: the
/// text is the one over no map, and it names neither the map, its count nor its fault plane.
#[test]
fn a_keyed_sum_over_a_caller_map_reads_its_own_rows_and_never_the_map_on_both_targets() {
    for wing in [WingView::of::<Host>(), WingView::of::<Device>()] {
        let unit = checked_unit();
        let mut plain = stage_over(&unit, MapBits::B32);
        plain.active = None;
        let plain = stage_body(
            unsafe { RxCtxPtr::new(std::ptr::null_mut()) },
            &unit,
            &plain,
            wing,
        )
        .unwrap()
        .text;
        assert!(
            plain.contains("blockSum<2, 2>(hawk_tm, hawk_out + hawk_key, hawk_u, hawk_v, hawk_key * hawk_rows, hawk_rows, 2, 2, nullptr, 2 * hawk_keys, hawk_keys, 1);"),
            "{plain}"
        );
        for bits in [MapBits::B32, MapBits::B64] {
            let text = stage_body(
                unsafe { RxCtxPtr::new(std::ptr::null_mut()) },
                &unit,
                &stage_over(&unit, bits),
                wing,
            )
            .unwrap()
            .text;
            assert_eq!(text, plain);
            for binding in ["lk_map", "lk_count", "lk_fault"] {
                assert!(!text.contains(binding), "{text}");
            }
        }
    }
}

/// Under a sample set a stage's rows are only those the stage before it stored; an input plane read
/// in place would add every sample's row, listed or not, so such a stage is refused by name.
#[test]
fn a_team_stage_over_a_sample_set_that_reads_an_input_in_place_is_refused_by_name() {
    let unit = checked_unit();
    let mut stage = stage_over(&unit, MapBits::B32);
    stage.reads = vec![1];
    let why = stage_body(
        unsafe { RxCtxPtr::new(std::ptr::null_mut()) },
        &unit,
        &stage,
        WingView::of::<Host>(),
    )
    .map(|_| ())
    .unwrap_err();
    assert_eq!(why.kind, RefusalKind::NotWritten);
    assert!(
        why.reason
            .contains("a team stage over a sample set that reads an input plane in place"),
        "{}",
        why.reason
    );
}
