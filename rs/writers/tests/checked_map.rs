//! A caller's index map is read range-checked: the contract states the fault binding of the map
//! and carries it through the wire, and each writer refuses by name a fault binding it cannot
//! honour and a form that reads the map words without skipping a lane.
use aether_writers::contract::types::{Grid, MapBits, MapFault, Target, TeamStage, Unit};
use aether_writers::unit::entry::Render;
use aether_writers::unit::{device, host};
use aether_writers::{stage_body, RefusalKind};

/// A host unit over a caller's 64-bit map in groups of two, range-checked into `lk_fault` under map
/// slot 3, with a walk of no slots.
const CHECKED_UNIT: &str = r#"{"v":1,"name":"k","target":"Host","scalar":"Float64","kind":{"guard":"Default","lanes":true,"sink":"Plain"},"form":"Plain","sinks":[],"walk":{"access":"SampleLocal","slots":[]},"active":{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","lane_set":false,"fault":{"binding":"lk_fault","map_slot":3}},"planed_scratch":[],"rows":1,"build":{"form":{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2},"fold_form":"Auto","lanes":{"run_max":8,"tile":[4,64]},"cells_row":0,"blend":true,"warps":1},"machine":{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{"l1d_bytes":65536,"l2_bytes":4194304,"source":"probe"},"select_weight":{"float64":1.5}},"exports":{"Sizes":[1,2,3,4,5]},"literal_table":false}"#;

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
fn refusals(unit: &Unit) -> [aether_writers::Refusal; 2] {
    let input = Render {
        unit,
        body: String::new(),
        needs_random: false,
        needs: Default::default(),
        functions: String::new(),
    };
    let on_host = host::render::render(std::ptr::null_mut(), 0, &input)
        .map(|_| ())
        .unwrap_err();
    let on_device = device::render::render(std::ptr::null_mut(), 0, &input)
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

/// A team stage over the unit's caller map, of `bits`-bit words.
fn stage_over(unit: &Unit, bits: MapBits) -> TeamStage {
    let mut active = unit.active.clone().unwrap();
    active.map_bits = bits;
    TeamStage {
        grid: Grid::Keys,
        planes: vec![],
        reads: vec![],
        steps: vec![],
        active: Some(active),
    }
}

#[test]
fn a_team_stage_over_a_caller_map_is_written_on_both_targets_and_a_wide_map_still_refused() {
    for target in [Target::Host, Target::Device] {
        let mut unit = checked_unit();
        unit.target = target;
        let stage = stage_over(&unit, MapBits::B32);
        assert!(stage_body(std::ptr::null_mut(), &unit, &stage).is_ok());
        let wide = stage_over(&unit, MapBits::B64);
        let why = stage_body(std::ptr::null_mut(), &unit, &wide)
            .map(|_| ())
            .unwrap_err();
        assert_eq!(why.kind, RefusalKind::NotWritten);
        assert!(
            why.reason.contains("an index map that is not 32 bits wide"),
            "{}",
            why.reason
        );
    }
}
