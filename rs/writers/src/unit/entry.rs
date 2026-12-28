//! The pipeline every wing's unit is written through: the unit read once into a typed `Unit` with its least-squares nodes
//! lowered (`lowered`), the body the core writes for it, the wing's text around the body and what the writer decided about
//! the unit (`written`). The wing is a type parameter: the core reads it only through `WingView`.
use crate::body::frame::needs::{Need, Needs, Rendered};
use crate::ir::refused;
use crate::unit::wing::{BodyWing, WingView};
use aether_contract::answer::Meta;
use aether_contract::answer::{CompanionFact, Facts, StepFacts, TeamAnswer};
use aether_contract::json::Contract;
use aether_contract::refuse::{fault, nib, unknown, Refusal};
use aether_contract::types::{Dtype, Form, Role, SinkPolicy, TeamShape, Unit};
use raptor_door::safe::{self, RxCtxPtr};

/// A written unit: the text, the body inside it, the entry name, the facts (`Meta`) and what the writer decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    /// The unit's whole translation-unit text.
    pub text: String,
    /// The body inside the text.
    pub body: String,
    /// The entry function's name.
    pub entry: String,
    /// The unit's facts: target word, mode, vectorised and the thread box .
    pub meta: Meta,
    /// What the writer decided about the unit that its caller states.
    pub facts: Facts,
}

/// What one render owns besides the unit: the body it wrote and whether that body draws random
/// numbers.
pub struct Render<'a> {
    /// The typed description of the unit.
    pub unit: &'a Unit,
    /// The body inside the unit's text.
    pub body: String,
    /// Whether the body draws random numbers.
    pub needs_random: bool,
    /// What the body needs from the unit, recorded while the walk wrote it.
    pub needs: Needs,
    /// The definitions of the functions the body calls, written ahead of the entry; empty when it calls none.
    pub functions: String,
}

/// A request read once: the walk handle it loaded and its typed unit.
pub struct Prepared {
    /// The walk handle the request loaded.
    pub walk: u32,
    /// The typed unit of the request.
    pub unit: Unit,
}

/// The body of the unit and whether it draws random numbers, written here (a team stage's body is
/// the stage's, not the walk's), with the needs recorded while the walk's own render wrote it (a
/// composed body merges those of its parts).
fn body_of<A: BodyWing>(
    ctx: RxCtxPtr,
    prepared: &Prepared,
) -> Result<(String, bool, Needs), Refusal> {
    let (walk, unit) = (prepared.walk, &prepared.unit);
    let wing = WingView::of::<A>();
    let rendered = if let Some(group) = crate::unit::group::of(ctx, walk, unit)? {
        A::group_body(ctx, walk, unit, group)?
    } else if let Form::TeamStage(stage) = &unit.form {
        crate::unit::team_stage::stage_body(ctx, unit, stage, wing)?
    } else if let Form::Fused(_) = &unit.form {
        crate::unit::fused::fused_body(ctx, walk, unit, wing, "        ")?
    } else if let Some(boxed) = crate::unit::boxed::boxed_body(ctx, walk, unit, wing)? {
        boxed
    } else if let Some(parts) = crate::unit::two_path::two_path_body(ctx, walk, unit, wing)? {
        Rendered {
            text: parts.joined(),
            needs: parts.needs,
        }
    } else {
        crate::body::render_body_with_needs(ctx, walk, unit, wing, "        ")?
    };
    let random = rendered.needs.has(Need::Random);
    Ok((rendered.text, random, rendered.needs))
}

/// The unit a request describes: its typed JSON, which carries `"v"`; the old shape is refused by name.
fn read_unit(json: &str) -> Result<Unit, Refusal> {
    let parsed = Contract::parse(json)?;
    if parsed.get("v").is_none() {
        return Err(unknown(
            "an old-shape contract (a typed contract carries \"v\")",
        ));
    }
    let unit = Unit::from_value(&parsed.0)?;
    for slot in unit.walk.iter().flat_map(|w| &w.slots) {
        if let Dtype::Integer(name) = &slot.dtype {
            if crate::spell::integers::row(name).is_none() {
                return Err(unknown(format!(
                    "slot {} of dtype {name}, which the IR's integer table has no row for",
                    slot.name
                )));
            }
        }
    }
    Ok(unit)
}

/// Drops the thread box of a unit whose text cannot hold one: a compensated sum keeps its correction per sample, and a walk
/// that reads a terminated flag skips samples a box would run together. Every wing reads the box after this step, so none
/// sees a box it cannot write. A unit that holds values in the walk `walk` is refused instead: its held plan was made for
/// the box (contiguous planes, the box's axis), and the stage it would render without the box is not the one planned.
fn without_unholdable_box(ctx: RxCtxPtr, walk: u32, unit: &mut Unit) -> Result<(), Refusal> {
    let compensated = !matches!(unit.kind.sink, SinkPolicy::Plain);
    let terminated = unit
        .walk
        .iter()
        .flat_map(|w| &w.slots)
        .any(|slot| slot.role == Role::Terminated);
    if !(compensated || terminated) || unit.thread_box.is_none() {
        return Ok(());
    }
    if walk != u32::MAX && crate::unit::boxed::holds(ctx, walk)? {
        return Err(nib(format!(
            "a unit that holds values and a thread box its text cannot hold ({}): its held values were planned for the box, so the box is decided before the plan",
            if compensated { "a compensated sum" } else { "a terminated flag" }
        )));
    }
    unit.thread_box = None;
    Ok(())
}

/// Reads the request once and takes the unit with its least-squares nodes lowered first, as the old
/// flow does before it
/// renders: the walk taken again over the lowered sinks (with the unit's declared slots), the single step's sinks lowered
/// with them, and the
/// unit and the contract
/// naming them. Nothing changes without such a node.
///
/// # Errors
/// A refusal when the text is not a unit or its least-squares nodes are not lowered.
pub fn lowered(ctx: RxCtxPtr, walk: u32, contract_json: &str) -> Result<Prepared, Refusal> {
    let mut unit = read_unit(contract_json)?;
    without_unholdable_box(ctx, walk, &mut unit)?;
    let unchanged = |walk, unit| Prepared { walk, unit };
    if walk == u32::MAX {
        return Ok(unchanged(walk, unit));
    }
    let max_dim = unit.build.linalg_max_dim;
    // one pass over the sinks of the kernel and those of its single step, so a node both share is lowered once
    let step_sinks = unit
        .one_step
        .as_ref()
        .map_or(vec![], |step| step.sinks.clone());
    let all = [unit.sinks.as_slice(), step_sinks.as_slice()].concat();
    let Some(new_sinks) = crate::ir::analysis::lowered_sinks(ctx, &all, max_dim)? else {
        return Ok(unchanged(walk, unit));
    };
    let (kernel, step) = new_sinks.split_at(unit.sinks.len());
    let walk = safe::canonical_like(ctx, kernel, walk).map_err(refused)?;
    unit.sinks = kernel.to_vec();
    if let Some(one_step) = unit.one_step.as_mut() {
        one_step.sinks = step.to_vec();
    }
    Ok(unchanged(walk, unit))
}

/// The written unit of what `lowered` read, by the wing `A`.
pub(crate) fn written<A: BodyWing>(
    ctx: RxCtxPtr,
    mut prepared: Prepared,
) -> Result<Written, Refusal> {
    let team = A::team(ctx, &prepared.unit)?;
    if let Some(team) = team {
        prepared.unit.rows = team.lanes;
        prepared.unit.team = Some(TeamShape {
            threads: team.threads,
            warps: team.warps,
        });
    }
    let (body, needs_random, mut needs) = body_of::<A>(ctx, &prepared)?;
    let (functions, function_needs) =
        crate::body::function::definitions(ctx, &prepared.unit, WingView::of::<A>())?;
    needs.merge(&function_needs);
    let walk = prepared.walk;
    let render_input = Render {
        unit: &prepared.unit,
        body,
        needs_random,
        needs,
        functions,
    };
    let mut source = A::render(ctx, walk, &render_input)?;
    source.facts = facts_of::<A>(ctx, walk, &prepared.unit, &source, team)?;
    Ok(source)
}

/// What the writer decided about a rendered unit: the exported symbol (an entry carries its wing's suffix), the row planes
/// of its sample sums and its companion planes, and the team the wing decided for a warp stage.
fn facts_of<A: BodyWing>(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    source: &Written,
    team: Option<TeamAnswer>,
) -> Result<Facts, Refusal> {
    let slots = &unit
        .walk
        .as_ref()
        .ok_or_else(|| fault("a unit without a walk"))?
        .slots;
    Ok(Facts {
        symbol: A::symbol(&source.entry),
        row_planes: crate::unit::sums::row_planes(ctx, &unit.sinks, slots)?,
        companions: crate::ir::analysis::companions(ctx, walk)?
            .into_iter()
            .map(|(plane, target)| CompanionFact {
                fold_entry: A::fold_entry(&source.entry, &target),
                plane,
                target,
            })
            .collect(),
        step: step_of(ctx, walk, unit, WingView::of::<A>())?,
        mix_planes: mix_planes(ctx, walk)?,
        // the device render knows whether it cut the fast entries and names them
        persist_function: source.facts.persist_function.clone(),
        range_function: source.facts.range_function.clone(),
        persist_gate: source.facts.persist_gate.clone(),
        range_gate: source.facts.range_gate.clone(),
        fault_slot: fault_slot(unit),
        team,
    })
}

/// The map slot of the fault plane the unit's range-checked map reads claim a bad word in: the unit's active set states it, and
/// every wing that writes a unit over such a set writes its reads checked (or refuses the unit).
fn fault_slot(unit: &Unit) -> Option<i64> {
    unit.active.as_ref()?.fault.as_ref().map(|f| f.map_slot)
}

/// The branch-mix plane of each auto dispatch group of the walk, by the group's name (`dispatch<n>`, n its place among the walk's
/// dispatches).
///
/// # Errors
/// A refusal when the IR is not read.
pub fn mix_planes(ctx: RxCtxPtr, walk: u32) -> Result<Vec<(String, String)>, Refusal> {
    let mut out = vec![];
    for (index, &node) in safe::dispatch_nodes(ctx, walk)
        .map_err(refused)?
        .iter()
        .enumerate()
    {
        if safe::is_a(ctx, node, "auto_dispatch").map_err(refused)? {
            let group = format!("dispatch{index}");
            out.push((group.clone(), crate::ir::runtime_names::mix_plane(&group)));
        }
    }
    Ok(out)
}

/// The step of a finishing unit, from the sample split of its body; none when the unit does not
/// finish or its body is not that shape.
fn step_of(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    wing: WingView,
) -> Result<Option<StepFacts>, Refusal> {
    let finishes = unit.walk.as_ref().is_some_and(|w| w.finish.is_some());
    if !finishes {
        return Ok(None);
    }
    Ok(
        crate::lanes::sample_split(ctx, walk, unit, wing, "        ")?.map(|(split, _)| {
            StepFacts {
                ops: split.op_count as i64,
                entry_counts: split.guard.is_some(),
            }
        }),
    )
}

#[cfg(test)]
mod tests {
    //! What a written unit states about its range-checked map reads.
    use super::fault_slot;
    use aether_contract::types::{Dtype, Unit};

    /// A host unit of no slots, over the active set given as JSON (`null` for none).
    fn unit_over(active: &str) -> Unit {
        Unit::from_json(&format!(
            r#"{{"v":3,"name":"k","scalar":"Float64","kind":{{"guard":"Default","samples":true,"sink":"Plain"}},"form":"Plain","sinks":[],"walk":{{"access":"SampleLocal","slots":[]}},"active":{active},"planed_scratch":[],"rows":1,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
        ))
        .expect("a unit")
    }

    /// Oracle: the map slot the unit's active set names, read by hand from the JSON.
    #[test]
    fn a_unit_over_a_range_checked_map_states_its_fault_slot_and_any_other_none() {
        let checked = unit_over(
            r#"{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","samples":false,"fault":{"binding":"lk_fault","map_slot":3}}"#,
        );
        assert_eq!(fault_slot(&checked), Some(3));
        let unchecked = unit_over(
            r#"{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","samples":false}"#,
        );
        assert_eq!(fault_slot(&unchecked), None);
        assert_eq!(fault_slot(&unit_over("null")), None);
    }

    /// A unit whose walk has one plane slot `w` of the wire dtype `dtype`.
    fn slot_of(dtype: &str) -> String {
        format!(
            r#"{{"v":3,"name":"k","scalar":"Float64","kind":{{"guard":"Default","samples":true,"sink":"Plain"}},"form":"Plain","sinks":[],"walk":{{"access":"SampleLocal","slots":[{{"role":"PlaneOut","name":"w","dtype":"{dtype}","shape":[],"index":0,"axes":null,"zeroed":false}}]}},"planed_scratch":[],"rows":1,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
        )
    }

    /// Oracle: the IR's integer table (`rx_integer`) has rows `uint64` and `uint32` and none for `int16`.
    #[test]
    fn a_slot_integer_is_one_of_the_ir_table_and_any_other_is_refused_by_name() {
        let wide = super::read_unit(&slot_of("Uint64")).expect("a uint64 plane");
        let slots = &wide.walk.as_ref().unwrap().slots;
        assert_eq!(slots[0].dtype, Dtype::integer("uint64"));
        assert!(super::read_unit(&slot_of("Uint32")).is_ok());
        let why = super::read_unit(&slot_of("Int16")).unwrap_err();
        assert_eq!(
            why.reason,
            "not in this build: slot w of dtype int16, which the IR's integer table has no row for"
        );
    }
}
