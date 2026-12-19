//! The pipeline every arm's unit is written through: the unit read once into a typed `Unit` with its least-squares nodes
//! lowered (`lowered`), the body the core writes for it, the arm's text around the body and what the writer decided about
//! the unit (`written`). The arm is a type parameter: the core reads it only through `ArmView`.
use crate::body::frame::needs::{Need, Needs, Rendered};
use crate::ir::refused;
use crate::unit::arm::{ArmView, BodyArm};
use crate::unit::Meta;
use aether_contract::answer::{CompanionFact, Facts, StepFacts};
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{fault, unknown, Refusal};
use aether_contract::types::{Dtype, Form, Unit};
use raptor_door::safe::{self, RxCtxPtr};

/// A written unit: the text, the body inside it, the entry name, the facts JSON (`Meta::json`) and what the writer decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    /// The unit's whole translation-unit text.
    pub text: String,
    /// The body inside the text.
    pub body: String,
    /// The entry function's name.
    pub entry: String,
    /// The unit's facts: target word, mode, vectorised and the thread box (`Meta::json` writes them as JSON).
    pub meta: Meta,
    /// What the writer decided about the unit that its caller states.
    pub facts: Facts,
}

impl Meta {
    /// The facts as JSON text: target, mode, vectorised and the thread box (null when none).
    pub fn json(&self) -> String {
        Json::Obj(self.members()).to_text()
    }

    /// The facts as the members of a JSON object: `target`, `mode`, `vectorised` and `box` (`{axis, T, stride}`, null when
    /// none).
    pub fn members(&self) -> Vec<(String, Json)> {
        let number = |n: i64| Json::Num(n.to_string());
        let boxed = match &self.thread_box {
            Some(aether_contract::types::ThreadBox {
                axis: Some(axis),
                t,
                stride,
            }) => Json::Obj(vec![
                ("axis".into(), number(*axis)),
                ("T".into(), number(*t)),
                ("stride".into(), number(*stride)),
            ]),
            _ => Json::Null,
        };
        vec![
            ("target".into(), Json::Str(self.target.into())),
            ("mode".into(), Json::Str(self.mode.into())),
            ("vectorised".into(), Json::Bool(self.vectorised)),
            ("box".into(), boxed),
        ]
    }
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
fn body_of<A: BodyArm>(
    ctx: RxCtxPtr,
    prepared: &Prepared,
) -> Result<(String, bool, Needs), Refusal> {
    let (walk, unit) = (prepared.walk, &prepared.unit);
    let arm = ArmView::of::<A>();
    let rendered = if let Some(group) = crate::unit::group::of(ctx, walk, unit)? {
        A::group_body(ctx, walk, unit, group)?
    } else if let Form::TeamStage(stage) = &unit.form {
        crate::unit::team_stage::stage_body(ctx, unit, stage, arm)?
    } else if let Form::Fused(_) = &unit.form {
        crate::unit::fused::fused_body(ctx, walk, unit, arm, "        ")?
    } else if let Some(boxed) = crate::unit::boxed::boxed_body(ctx, walk, unit, arm)? {
        boxed
    } else if let Some(parts) = crate::unit::two_path::two_path_body(ctx, walk, unit, arm)? {
        Rendered {
            text: parts.joined(),
            needs: parts.needs,
        }
    } else {
        crate::body::render_body_with_needs(ctx, walk, unit, arm, "        ")?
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

/// Reads the request once and takes the unit with its least-squares nodes lowered first, as the old
/// flow does before it
/// renders: the walk taken again over the lowered sinks (with the unit's declared slots) and the
/// unit and the contract
/// naming them. Nothing changes without such a node.
///
/// # Errors
/// A refusal when the text is not a unit or its least-squares nodes are not lowered.
pub fn lowered(ctx: RxCtxPtr, walk: u32, contract_json: &str) -> Result<Prepared, Refusal> {
    let mut unit = read_unit(contract_json)?;
    let unchanged = |walk, unit| Prepared { walk, unit };
    if walk == u32::MAX {
        return Ok(unchanged(walk, unit));
    }
    let max_dim = unit.build.linalg_max_dim;
    let Some(new_sinks) = crate::ir::analysis::lowered_sinks(ctx, &unit.sinks, max_dim)? else {
        return Ok(unchanged(walk, unit));
    };
    let walk = safe::canonical_like(ctx, &new_sinks, walk).map_err(refused)?;
    unit.sinks = new_sinks;
    Ok(unchanged(walk, unit))
}

/// The written unit of what `lowered` read, by the arm `A`.
pub(crate) fn written<A: BodyArm>(ctx: RxCtxPtr, prepared: Prepared) -> Result<Written, Refusal> {
    let (body, needs_random, mut needs) = body_of::<A>(ctx, &prepared)?;
    let (functions, function_needs) =
        crate::body::function::definitions(ctx, &prepared.unit, ArmView::of::<A>())?;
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
    source.facts = facts_of::<A>(ctx, walk, &prepared.unit, &source)?;
    Ok(source)
}

/// What the writer decided about a rendered unit: the exported symbol (an entry carries its arm's suffix), the row planes
/// of its sample sums and its companion planes.
fn facts_of<A: BodyArm>(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    source: &Written,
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
        step: step_of(ctx, walk, unit, ArmView::of::<A>())?,
        mix_planes: mix_planes(ctx, walk)?,
        // the device render knows whether it cut the fast entries and names them
        persist_function: source.facts.persist_function.clone(),
        range_function: source.facts.range_function.clone(),
        persist_gate: source.facts.persist_gate.clone(),
        range_gate: source.facts.range_gate.clone(),
        fault_slot: fault_slot(unit),
    })
}

/// The map slot of the fault plane the unit's range-checked map reads claim a bad word in: the unit's active set states it, and
/// every arm that writes a unit over such a set writes its reads checked (or refuses the unit).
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

/// The step of a finishing unit, from the lane split of its body; none when the unit does not
/// finish or its body is not that shape.
fn step_of(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    arm: ArmView,
) -> Result<Option<StepFacts>, Refusal> {
    let finishes = unit.walk.as_ref().is_some_and(|w| w.finish.is_some());
    if !finishes {
        return Ok(None);
    }
    Ok(
        crate::lanes::lane_split(ctx, walk, unit, arm, "        ")?.map(|(split, _)| StepFacts {
            ops: split.op_count as i64,
            entry_counts: split.guard.is_some(),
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
            r#"{{"v":2,"name":"k","scalar":"Float64","kind":{{"guard":"Default","lanes":true,"sink":"Plain"}},"form":"Plain","sinks":[],"walk":{{"access":"SampleLocal","slots":[]}},"active":{active},"planed_scratch":[],"rows":1,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304,"source":"probe"}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
        ))
        .expect("a unit")
    }

    /// Oracle: the map slot the unit's active set names, read by hand from the JSON.
    #[test]
    fn a_unit_over_a_range_checked_map_states_its_fault_slot_and_any_other_none() {
        let checked = unit_over(
            r#"{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","lane_set":false,"fault":{"binding":"lk_fault","map_slot":3}}"#,
        );
        assert_eq!(fault_slot(&checked), Some(3));
        let unchecked = unit_over(
            r#"{"map_binding":"lk_map","count_binding":"lk_count","group":2,"map_bits":"B64","lane_set":false}"#,
        );
        assert_eq!(fault_slot(&unchecked), None);
        assert_eq!(fault_slot(&unit_over("null")), None);
    }

    /// A unit whose walk has one plane slot `w` of the wire dtype `dtype`.
    fn slot_of(dtype: &str) -> String {
        format!(
            r#"{{"v":2,"name":"k","scalar":"Float64","kind":{{"guard":"Default","lanes":true,"sink":"Plain"}},"form":"Plain","sinks":[],"walk":{{"access":"SampleLocal","slots":[{{"role":"PlaneOut","name":"w","dtype":"{dtype}","shape":[],"index":0,"axes":null,"zeroed":false}}]}},"planed_scratch":[],"rows":1,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304,"source":"probe"}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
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
