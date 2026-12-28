//! The host translation unit: declarations, entry and loop around a rendered body, written from the
//! walk, the build
//! contract and the body string. A construct this build does not write yet is refused as `not in
//! this build: <construct>`.
use super::text::*;
use crate::interchange;
use crate::lane_text::{
    host_mask_helpers, FRAME_ITERATIONS, FRAME_TRIP_ITERATIONS, INDEPENDENT_ITERATIONS,
    TRIP_ITERATIONS,
};
use crate::split;
use aether_contract::answer::Facts;
use aether_contract::answer::Meta;
use aether_contract::names::binding_name;
use aether_contract::names::ZEROED_PLANE;
use aether_contract::refuse::{bad, fault, nib, Refusal};
use aether_contract::types::{Active, Form, Machine, SinkPolicy, Unit};
use aether_writers::body::frame::needs::Need;
use aether_writers::body::frame::needs::Needs as BodyNeeds;
use aether_writers::body::Class;
use aether_writers::ir::analysis as an;
use aether_writers::ir::refused;
use aether_writers::kind::OpKind;
use aether_writers::spell::integers::{integer_type, Text};
use aether_writers::unit::entry::{Render, Written};
use aether_writers::unit::sums::*;
use aether_writers::unit::two_path;
use aether_writers::unit::wing::WingView;
use aether_writers::unit::wing::{BodyWing, Wing};
use aether_writers::unit::*;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The host's spellings of the helpers that have one wing per target.
const HOST_WINGS: Wings = Wings {
    accum_add: WING_ACCUM_ADD,
    accum_add_compensated: WING_ACCUM_ADD_COMPENSATED,
    accum_or: WING_ACCUM_OR,
    finish_count: |_| Some(WING_FINISH_COUNT),
    mix_count: WING_MIX_COUNT,
    spacing: WING_SPACING,
    tiled: "",
    warp_sum: "",
    sample_sum_warp: "",
    banded_include: "",
    banded_sum: "",
    banded_ss_helpers: "",
    banded_shuffles: &[],
};

/// The `params[k]` cast one slot's by-value mirror is read through.
fn deref(s: &Slot) -> Result<String, Refusal> {
    let shape = an::mirror_of(&s.role, &s.dtype, s.shape.len())?;
    Ok(if shape == "value" {
        format!(
            "*static_cast<const {}*>(params[{}])",
            view_type(s)?,
            s.index
        )
    } else {
        format!(
            "*static_cast<const eagle::plugin::{shape}*>(params[{}])",
            s.index
        )
    })
}

/// The entry's argument bindings: each slot read from `params[k]`, a rank-0 mask bound through the
/// host's mask type.
fn unpack(ctx: RxCtxPtr, walk: u32, w: &Walk) -> Result<String, Refusal> {
    let mask = |s: &Slot| -> Result<Option<String>, Refusal> {
        if !is_mask(w, s) {
            return Ok(None);
        }
        let id = binding_name(&s.role, s.shape.len(), &s.name)?;
        Ok(Some(format!(
            "    const hawk_abi::HostMask {id} =\n        hawk_abi::host_mask({});",
            deref(s)?
        )))
    };
    unpack_lines(ctx, walk, w, &deref, &mask)
}

/// Whether the slot is a rank-0 terminated mask of a sample-local walk, which the host binds
/// through its mask type.
fn is_mask(w: &Walk, s: &Slot) -> bool {
    w.cls == "sample_local" && s.role == "terminated" && s.shape.is_empty() && s.dtype == "bool"
}

/// The text that opens the loop over a contiguous run of samples: the plain loop, or the blocked
/// loop that fills the lane guards first under the lane-guard macro.
fn contiguous_loop(guards: &[String], finish: Option<&FinishLanes>) -> String {
    let plain = format!("{INDEPENDENT_ITERATIONS}\n    for (aether::offset_t hawk_j = hawk_lo; hawk_j < hawk_hi; ++hawk_j) {{");
    if guards.is_empty() {
        return plain;
    }
    let mut l: Vec<String> = vec!["#if HAWK_HOST_LANE_GUARDS".into()];
    for k in 0..guards.len() {
        l.push(format!(
            "    alignas(64) HAWK_LANE_T hawk_lanes{k}[hawk_abi::kHostLaneBlock];"
        ))
    }
    l.push("    for (aether::offset_t hawk_blo = hawk_lo; hawk_blo < hawk_hi;".into());
    l.push("         hawk_blo += hawk_abi::kHostLaneBlock) {".into());
    l.push(
        "    const aether::offset_t hawk_bhi = hawk_abi::lane_block_end(hawk_blo, hawk_hi);".into(),
    );
    for (k, g) in guards.iter().enumerate() {
        l.push(format!("    const hawk_abi::HostLaneMask hawk_lane{k} =\n        {g}.lanes(hawk_lanes{k}, hawk_blo, hawk_bhi);"))
    }
    if let Some(FinishLanes { mask, counter, .. }) = finish {
        l.push(format!(
            "    const hawk_abi::HostMask hawk_finish_mask = {mask};"
        ));
        l.push(format!("    const auto& hawk_finish_count = {counter};"));
        l.push("    HAWK_LANE_T hawk_finished = 0.0;".into());
    }
    for (k, g) in guards.iter().enumerate() {
        l.push(format!(
            "    const hawk_abi::HostLaneMask {g} = hawk_lane{k};"
        ))
    }
    if let Some(FinishLanes {
        mask,
        twin,
        counter,
        ..
    }) = finish
    {
        let k = guards.iter().position(|g| g == mask).unwrap_or(0);
        l.push(format!(
            "    const hawk_abi::HostLaneFinish {twin}{{hawk_lanes{k}, hawk_blo}};"
        ));
        l.push(format!(
            "    const hawk_abi::HostLaneTally {counter}{{&hawk_finished}};"
        ));
        l.push(format!("    (void){twin};"));
        l.push(format!("    (void){counter};"));
    }
    l.extend([
        INDEPENDENT_ITERATIONS.to_string(),
        "    for (aether::offset_t hawk_j = hawk_blo; hawk_j < hawk_bhi; ++hawk_j) {".into(),
        "#else".into(),
        plain,
        "#endif".into(),
    ]);
    l.join("\n")
}

/// The text that closes the loop `contiguous_loop` opened, with the finish commit when the lanes
/// finish.
fn contiguous_close(guards: &[String], finish: Option<&FinishLanes>) -> String {
    if guards.is_empty() {
        return "    }".into();
    }
    let commit = finish.map_or(String::new(), |FinishLanes { mask, .. }| format!("\n    hawk_abi::finish_lanes(hawk_finish_mask, hawk_lanes{}, hawk_blo, hawk_bhi, hawk_finished, hawk_finish_count);", guards.iter().position(|g| g == mask).unwrap_or(0)));
    format!("    }}\n#if HAWK_HOST_LANE_GUARDS{commit}\n    }}\n#endif")
}

/// Whether a loop of the walk leaves the lanes vectorised: an interchanged loop must be a
/// speculative step with no library
/// call in the loops nested in it; any other loop needs a compile-time trip count the compiler
/// fully unrolls (or one nested
/// in an interchanged loop).
fn loop_keeps_lanes(
    ctx: RxCtxPtr,
    node: u32,
    lanes: &[u32],
    inner_of_lanes: &[u32],
) -> Result<bool, Refusal> {
    if lanes.contains(&node) {
        if !an::speculative_step(ctx, node)? {
            return Ok(false);
        }
        // a library call inside a loop nested in an interchanged one stays scalar
        let mut inside = safe::body_nodes(ctx, node).map_err(refused)?;
        inside.extend(
            safe::field_nodes(ctx, node, "nexts")
                .map_err(refused)?
                .unwrap_or_default(),
        );
        inside.extend(
            safe::field_nodes(ctx, node, "exit_cond")
                .map_err(refused)?
                .unwrap_or_default(),
        );
        for inner in an::loops_flat(ctx, &inside)? {
            if !safe::class_is(ctx, inner, "Loop").map_err(refused)? {
                continue;
            }
            for h in an::loops_flat(ctx, &safe::body_nodes(ctx, inner).map_err(refused)?)? {
                if an::is_library_call(ctx, h)? {
                    return Ok(false);
                }
            }
        }
        return Ok(true);
    }
    // a loop with a run-time trip count, or more trips than the compiler fully unrolls, stays its
    // lane's own `for`
    let dynamic = aether_writers::ir::spelled_text(ctx, node, "dynamic")?.is_some();
    let trip = safe::field_int(ctx, node, "trip")
        .map_err(refused)?
        .ok_or_else(|| fault("loop trip is not a number"))?;
    Ok(!(dynamic
        || (trip > aether_contract::names::UNROLL_LIMIT && !inner_of_lanes.contains(&node))))
}

/// Whether an operation is a factorisation or a consumer of one: each branches per lane.
fn branches_per_lane(kind: Option<OpKind>) -> bool {
    use OpKind::*;
    matches!(
        kind,
        Some(
            Lu | Chol
                | Eigh
                | CholFrom
                | Qr
                | LuSolve
                | LuSolveT
                | ChoSolve
                | TriLower
                | TriUpperT
                | QrSolve
                | QrGramSolve
        )
    )
}

/// Whether the host loop over samples vectorises: the verdict of the host's rules, over the IR
/// answers it asks for.
fn vectorises(ctx: RxCtxPtr, walk: u32, w: &Walk, machine: &Machine) -> Result<bool, Refusal> {
    let lanes = an::interchanged_loops(ctx, walk)?;
    if w.cls != "sample_local" && !(w.cls == "cross_sample_read" && !lanes.is_empty()) {
        return Ok(false);
    }
    // a fixed-count loop nested in an interchanged one is vectorised across the lanes whatever its
    // length
    let mut inner_of_lanes: Vec<u32> = vec![];
    for &lp in &lanes {
        let inside = an::loops_flat(ctx, &safe::body_nodes(ctx, lp).map_err(refused)?)?;
        for h in inside {
            if safe::class_is(ctx, h, "Loop").map_err(refused)? {
                inner_of_lanes.push(h)
            }
        }
    }
    let (exact, routed) = (machine.exact_libm, machine.routed_pow);
    for node in an::kernel_nodes(ctx, walk)? {
        if exact
            && an::is_library_call(ctx, node)?
            && !(routed && OpKind::of_op(ctx, node)? == Some(OpKind::Pow))
        {
            return Ok(false);
        }
        // a factorisation or a consumer branches per lane (a pivot search or a convergence skip):
        // the kinds are the writer's rule
        if an::is_linalg(ctx, node)? && branches_per_lane(OpKind::of_op(ctx, node)?) {
            return Ok(false);
        }
        match Class::of(ctx, node)? {
            // a strategy kind (auto, predicated) is a dispatch too
            class if class.as_str().ends_with("Dispatch") => {
                if an::switch_form(ctx, node)? {
                    return Ok(false);
                }
            }
            Class::Loop if !loop_keeps_lanes(ctx, node, &lanes, &inner_of_lanes)? => {
                return Ok(false)
            }
            _ => {}
        }
    }
    Ok(true)
}

/// The names of a finish epilogue that moved onto a guarded mask.
pub struct FinishLanes {
    /// The lane guard of the terminated mask the finish reads.
    pub mask: String,
    /// The lane finish object that stands for the mask's twin.
    pub twin: String,
    /// The finished-count binding the lanes tally into.
    pub counter: String,
    /// The C++ type of the count of finished samples.
    pub count: String,
}

/// The C++ type of the count of finished samples of a finishing walk.
fn count_type(w: &Walk) -> Result<String, Refusal> {
    let dtype = aether_writers::unit::finish_count_dtype(w)?
        .ok_or_else(|| nib("a finish of a walk that does not finish"))?;
    integer_type(Text::Unit, &dtype).ok_or_else(|| nib(format!("a count of dtype {dtype}")))
}

/// The lane form of a walk: how the host loop runs its lanes.
pub struct LaneShape {
    /// Whether the loop runs its lanes side by side.
    pub simd: bool,
    /// The lane-guard names of the walk's masks.
    pub guards: Vec<String>,
    /// The finish epilogue, when it moves onto a guarded mask.
    pub finish: Option<FinishLanes>,
}

/// The unit's lane shape and optional loop forms: what the entry's loop is built around.
struct EntryShape {
    /// The kernel's walk, as the entry reads its slots.
    walk: Walk,
    /// Whether the loop runs its lanes side by side, with its lane guards and finish epilogue.
    lane: LaneShape,
    /// Whether a team stage runs the plain lane loop, a team of one.
    team: bool,
    /// The active-set form of the unit, when it has one.
    active: Option<Active>,
    /// The segment form: the offsets binding and the segment index.
    segment: Option<(String, i64)>,
    /// The thread box form: the box's period and stride.
    boxed: Option<(i64, i64)>,
    /// Whether the unit writes its entry as a single-step path and a fused one.
    two_path: bool,
}

/// The interchanged-loop form of a unit, when its walk has one: the loops the host runs
/// interchanged are a sample split for
/// a finishing kernel, else the body cut at them, run as trips outside and the tile's lanes inside.
#[derive(Default)]
struct Interchange {
    /// The lane text, when the unit has the interchanged form.
    text: Option<String>,
    /// The needs of the lane text, recorded while it was written.
    needs: aether_writers::body::frame::needs::Needs,
    /// The prelude and export of a sample split.
    split: Option<SplitExtra>,
}

/// The helper text and the export a sample split adds to the unit.
struct SplitExtra {
    /// The helpers the split's text needs.
    prelude: String,
    /// The split's exported function.
    export: String,
}

/// Refuses the unit shapes the host text does not write: a two-path entry the unit does not
/// support, staged rows and the banded mode.
fn refuse_unwritten(unit: &Unit, m: &Mode, two_path: bool) -> Result<(), Refusal> {
    refuse_bad_fault(unit.active.as_ref())?;
    for (set, what) in [
        (unit.one_step.is_some() && !two_path, "two-path entry"),
        (
            two_path && (unit.thread_box.is_some() || unit.team.is_some()),
            "two-path entry with a box or a team",
        ),
        (unit.rows != 1, "staged rows"),
        (m.cells, "banded mode"),
    ] {
        if set {
            return Err(nib(what));
        }
    }
    Ok(())
}

/// The helpers the text adds after the common prelude: the sample split's own, the interchanged
/// loops' (with the tile helper when
/// their text names it), or the blend and mask helpers the body asks for.
fn extra_prelude(
    interchange: &Interchange,
    masks: bool,
    blend: bool,
    finish: Option<&FinishLanes>,
) -> String {
    let mask_helpers = if masks {
        host_mask_helpers(finish.map(|f| f.count.as_str()))
    } else {
        String::new()
    };
    if let Some(split) = &interchange.split {
        format!("{BLEND_HELPERS}\n{}", split.prelude)
    } else if interchange.text.is_some() {
        format!(
            "{BLEND_HELPERS}\n{}",
            interchange::prelude(&mask_helpers, interchange.needs.has(Need::TileLane))
        )
    } else {
        let blend_helpers = if blend {
            format!("{BLEND_HELPERS}\n")
        } else {
            String::new()
        };
        format!("{blend_helpers}{mask_helpers}")
    }
}

/// Whether the unit's frame is the plain one, so the interchanged forms may apply: the unit's own
/// body and loop, with no
/// active set, box, segment, run commits or sample sums.
fn is_plain_frame(unit: &Unit, scanned: &BodyNeeds, sums: &[u32]) -> bool {
    matches!(unit.form, Form::Plain)
        && unit.active.is_none()
        && unit.thread_box.is_none()
        && unit.segment.is_none()
        && scanned.runs.is_empty()
        && sums.is_empty()
}

/// The sample split of a finishing kernel, when the unit has one: its text, needs, prelude and
/// export.
fn sample_split_form(
    ctx: RxCtxPtr,
    walk: u32,
    (unit, others, shed): (&Unit, &[(String, usize)], i64),
    shape: &EntryShape,
    fin: &FinishLanes,
    m: &Mode,
) -> Result<Option<Interchange>, Refusal> {
    let real_bytes = if m.real == "float" { 4 } else { 8 };
    let finish = (fin.mask.clone(), fin.twin.clone(), fin.counter.clone());
    let split = split::split_unit(
        ctx,
        walk,
        unit,
        &split::SplitRequest {
            name: &unit.name,
            guards: &shape.lane.guards,
            finish: &finish,
            count: &fin.count,
            real_bytes,
            others,
            shed,
        },
    )?;
    Ok(split.map(|split| Interchange {
        text: Some(split.text),
        needs: split.needs,
        split: Some(SplitExtra {
            prelude: split.prelude,
            export: split.export,
        }),
    }))
}

/// The interchanged-loop form of the unit: a finishing kernel as a sample split, else the body cut at
/// the loops the host runs
/// interchanged. Empty when the frame is not the plain one or the walk has neither.
fn interchange_of(
    ctx: RxCtxPtr,
    walk: u32,
    (input, shed): (&Render, i64),
    shape: &EntryShape,
    sums: &[u32],
) -> Result<Interchange, Refusal> {
    let unit = input.unit;
    // a group writes its own loops over the lanes, one per phase: a loop of the body stays inside the lane loop
    if aether_writers::unit::group::of(ctx, walk, unit)?.is_some() {
        return Ok(Interchange::default());
    }
    let scanned = &input.needs;
    let eligible = is_plain_frame(unit, scanned, sums)
        && !scanned.has(Need::AccumCompensated)
        && !scanned.has(Need::AccumCompensatedAt)
        && !scanned.has(Need::StoreCompensated)
        && an::lane_form_access(ctx, walk)?;
    if !eligible {
        return Ok(Interchange::default());
    }
    if let Some(fin) = &shape.lane.finish {
        let m = mode_of(unit.scalar);
        let others = input.needs.stack_arrays.clone();
        if let Some(found) = sample_split_form(ctx, walk, (unit, &others, shed), shape, fin, &m)? {
            return Ok(found);
        }
    }
    let cut = an::interchanged_loops(ctx, walk)?;
    if cut.is_empty() {
        return Ok(Interchange::default());
    }
    let (segments, mut needs) = aether_writers::lanes::sample_segments(
        ctx,
        walk,
        unit,
        WingView::of::<super::Host>(),
        "        ",
        &cut,
    )?;
    let others: Vec<(String, usize)> = input
        .needs
        .stack_arrays
        .iter()
        .chain(&needs.stack_arrays)
        .cloned()
        .collect();
    let bound = interchange::StackBound {
        limit: unit.build.form.host_stack_bytes.filter(|bytes| *bytes > 0),
        others: &others,
        tile_min: unit.build.lanes.tile.map_or(8, |tile| tile.0).max(1),
        real_bytes: if mode_of(unit.scalar).real == "float" {
            4
        } else {
            8
        },
        vector_bytes: crate::stack::vector_bytes(unit.machine.vector_isa.as_deref()),
    };
    let text = interchange::loop_interchange_text(&segments, (&unit.name, &bound), &mut needs)?;
    Ok(Interchange {
        text: Some(text),
        needs,
        split: None,
    })
}

/// The prelude flags of the unit's text: the body's recorded needs, what the unit itself adds, and
/// what the interchanged
/// loop names (it may name a library the body does not).
fn needs_of_unit(
    input: &Render,
    shape: &EntryShape,
    has_companions: bool,
    folds_axes: bool,
    has_sums: bool,
    interchange: &Interchange,
) -> Result<Needs, Refusal> {
    let unit = input.unit;
    let scanned = &input.needs;
    let mut needs = needs_of_body(
        scanned,
        input.needs_random,
        has_companions,
        aether_writers::unit::finish_count_dtype(&shape.walk)?,
        has_sums,
        unit.build.cells_row,
    );
    needs.fold_axes = folds_axes;
    // a compensated kind's scattered target commits through a run of the kind's correction plane:
    // the helper is needed there too
    let compensated_kind = matches!(unit.kind.sink, SinkPolicy::Compensated { .. });
    if compensated_kind && scanned.has(Need::CompensatedRun) {
        needs.compensated = true
    }
    if interchange.text.is_some() {
        needs.linalg |= interchange.needs.has(Need::Linalg);
        needs.rt |= interchange.needs.has(Need::Rt)
    }
    Ok(needs)
}

/// The lines of the entry's body: the loop around the body (with its run commits), the sample-sum
/// frame, or the branch
/// between the single-step and the fused loops of a two-path unit; wrapped in the interchanged form
/// when the unit has one.
fn entry_lines(
    ctx: RxCtxPtr,
    walk: u32,
    input: &Render,
    shape: &EntryShape,
    frame: Option<(String, String)>,
    tiled: &Option<String>,
    sums: &[u32],
) -> Result<Vec<String>, Refusal> {
    if aether_writers::unit::group::of(ctx, walk, input.unit)?.is_some() {
        return Ok(vec![input.body.clone()]);
    }
    if matches!(input.unit.form, Form::Once) {
        // A run-wide value has no sample: the entry's range arguments go unused and the body is the whole entry. The expression
        // library reads every value at a sample position, and a run-wide value is the same at each, so the first stands for all.
        let frame = "    (void)nSamples;\n    (void)base;\n    (void)count;\n    const aether::SampleIndex i = aether::SampleIndex::make(0);\n    (void)i;";
        return Ok(vec![frame.to_string(), input.body.clone()]);
    }
    let runs = &input.needs.runs;
    let (prologue, epilogue) = loop_frame(&shape.lane, &shape.active, &shape.segment, shape.boxed)?;
    if shape.two_path {
        if !runs.is_empty() || !sums.is_empty() {
            return Err(nib("a two-path unit with run commits or sample sums"));
        }
        let unit = input.unit;
        let two_path::BodyParts { single, fused, .. } =
            two_path::parts(ctx, walk, unit, WingView::of::<super::Host>())?;
        let (step_handle, step_walk) = two_path::step_walk(ctx, walk, unit)?;
        let step_lane = lane_shape(ctx, step_handle, &step_walk, shape.team, &shape.active)?;
        let (one_open, one_close) =
            loop_frame(&step_lane, &shape.active, &shape.segment, shape.boxed)?;
        let one = PathLines {
            open: one_open,
            body: single,
            close: one_close,
        };
        let many = PathLines {
            open: prologue,
            body: fused,
            close: epilogue,
        };
        return two_path_lines(one, many, tiled);
    }
    let framed = match frame {
        Some((open, close)) => vec![open, input.body.clone(), close],
        None => vec![prologue, input.body.clone(), epilogue],
    };
    Ok(tiled_or(tiled, with_runs(framed, runs)?))
}

/// The export lines of the unit: its exported sizes, and the sample split's export or the blank line
/// the interchanged text
/// follows.
fn export_lines(unit: &Unit, interchange: &Interchange) -> Result<String, Refusal> {
    let base = exports(&unit.exports, aether_writers::unit::LIBRARY_SIZES)?;
    Ok(match &interchange.split {
        Some(split) => format!("{base}\n{}", split.export),
        None if interchange.text.is_some() => format!("{base}\n"),
        None => base,
    })
}

/// The lines of one fold entry per companion: the kernel's own signature and arguments, one fold of
/// the companion into its
/// target over the call's range.
fn companion_folds(
    ctx: RxCtxPtr,
    walk: u32,
    w: &Walk,
    name: &str,
    companions: &[(String, String)],
) -> Result<Vec<String>, Refusal> {
    let mut lines = vec![];
    for (comp, target) in companions {
        lines.extend([signature(&fold_name(name, target)), "{".into(), unpack(ctx, walk, w)?,
            "    const std::int64_t hawk_end = base + count;\n    for (std::int64_t hawk_i = base; hawk_i < hawk_end; ++hawk_i) {\n        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n        (void)hawk_i;\n        (void)nSamples;".into(),
            format!("        hawk_abi::fold_companion({}, {}, i);", binding_name(ZEROED_PLANE, 0, target)?, binding_name(ZEROED_PLANE, 0, comp)?), "    }".into(), "}".into(), String::new()]);
    }
    Ok(lines)
}

/// The text of the unit and its facts, from the unit, the body written for it and the contract the
/// frame reads.
pub fn render(ctx: RxCtxPtr, walk: u32, input: &Render) -> Result<Written, Refusal> {
    render_shedding(ctx, walk, input, 0)
}

/// `render`, the sample split's tile chosen so that its arrays shed `shed` bytes: zero at first, then the bytes by which the whole
/// function was found over the build's stack.
fn render_shedding(
    ctx: RxCtxPtr,
    walk: u32,
    input: &Render,
    shed: i64,
) -> Result<Written, Refusal> {
    let unit = input.unit;
    let name = unit.name.clone();
    let m = mode_of(unit.scalar);
    let typed_walk = unit.walk.as_ref();
    let w = walk_from(typed_walk.ok_or_else(|| nib("a unit without a kernel walk"))?);
    let two_path = two_path::step_of(unit).is_some();
    refuse_unwritten(unit, &m, two_path)?;
    let companions = an::companions(ctx, walk)?;
    let sums = sample_sum_nodes(ctx, &unit.sinks)?;
    refuse_unwritten_contract(ctx, &unit.name, &sums, "the host text")?;
    let team = unit.team.is_some();
    let active = unit.active.clone();
    let lane = lane_shape(ctx, walk, &w, team, &active)?;
    let frame = if sums.is_empty() {
        None
    } else {
        refuse_grouped_sum(&unit.name, active.as_ref())?;
        Some(sample_sum_frame(
            ctx,
            walk,
            &sums,
            &w,
            unit.build.cells_row,
            active.as_ref(),
        )?)
    };
    let shape = EntryShape {
        walk: w,
        lane,
        team,
        active,
        segment: unit
            .segment
            .as_ref()
            .map(|s| (s.offsets_binding.clone(), s.j)),
        boxed: unit.thread_box.as_ref().map(|b| (b.t, b.stride)),
        two_path,
    };
    let interchange = interchange_of(ctx, walk, (input, shed), &shape, &sums)?;
    let needs = needs_of_unit(
        input,
        &shape,
        !companions.is_empty(),
        folds_axes(&shape.walk, &companions),
        !sums.is_empty(),
        &interchange,
    )?;
    let masks =
        shape.walk.cls == "sample_local" && shape.walk.slots.iter().any(|s| s.role == "terminated");
    let blend = input.needs.has(Need::Blend) || input.needs.has(Need::SelectItem);
    let extra = extra_prelude(&interchange, masks, blend, shape.lane.finish.as_ref());
    let entry = entry_lines(ctx, walk, input, &shape, frame, &interchange.text, &sums)?;
    let mut parts = vec![
        format!("// HAWK-emitted host translation unit (precision: {}).\n// Body text is the ONE renderer's; this file is the entry wrapper.\n", m.id),
        prelude(
            &m,
            super::Host::SPELLING.helper_qualifier,
            &super::Host::FACTS.unit_includes,
            &HOST_WINGS,
            &needs,
        )?,
        extra,
        export_lines(unit, &interchange)?,
        input.functions.clone(),
        signature(&name),
        "{".into(),
        unpack(ctx, walk, &shape.walk)?,
    ];
    parts.extend(entry);
    parts.extend(["}".into(), String::new()]);
    parts.extend(companion_folds(ctx, walk, &shape.walk, &name, &companions)?);
    let vectorised =
        shape.boxed.is_none() && !two_path && vectorises(ctx, walk, &shape.walk, &unit.machine)?;
    let mut text = aether_writers::body::function::resume_lines(&parts.join("\n"))
        .replace("HAWK_LANE_T", m.real);
    let real_bytes = if m.real == "float" { 4 } else { 8 };
    if let Some(over) = check_stack(
        unit,
        &text,
        real_bytes,
        shed == 0 && interchange.split.is_some(),
    )? {
        return render_shedding(ctx, walk, input, over);
    }
    // a loop whose body declares an array of the frame carries no promise of independent iterations
    if text.contains("alignas(64) Real hawk_fr") {
        text = text.replace(INDEPENDENT_ITERATIONS, FRAME_ITERATIONS);
        text = text.replace(TRIP_ITERATIONS, FRAME_TRIP_ITERATIONS);
    }
    Ok(Written {
        text,
        body: input.body.clone(),
        entry: name,
        meta: Meta {
            target: super::Host::FACTS.meta_word.to_string(),
            precision: m.id.into(),
            vectorised,
            thread_box: unit.thread_box.clone(),
        },
        facts: Facts::default(),
    })
}

/// Refuses by name a host function whose stack arrays pass the bytes the build allows one host body, and every host function under a
/// build that states none. Every array and work struct the text spells counts, each at its full size, with no reuse of one
/// by another, so the sum holds at every optimisation level. The tile rule and the interchange tile have lowered the tiles first,
/// so a function refused here does not fit at the smallest tile: the refusal names its largest arrays.
fn check_stack(
    unit: &Unit,
    text: &str,
    real_bytes: i64,
    split_may_lower: bool,
) -> Result<Option<i64>, Refusal> {
    let limit = unit.build.form.host_stack_bytes.unwrap_or(0);
    let found = crate::stack::arrays(
        text,
        &crate::stack::Symbols::of(unit.machine.vector_isa.as_deref(), real_bytes),
    );
    if limit <= 0 {
        // a host form states the bound: a build that gives none (absent, zero or negative) gets no host text, whatever the function declares
        let named: Vec<String> = found
            .iter()
            .filter(|(name, _)| name.starts_with("hawk_fr"))
            .map(|(name, bytes)| format!("{name} {bytes} bytes"))
            .collect();
        let frame = if named.is_empty() {
            String::new()
        } else {
            format!(" ({})", named.join(", "))
        };
        return Err(nib(format!(
            "{}: the build states no bound of one thread's stack for a host body (`host_stack_bytes`), so the host text is not written{frame}",
            unit.name
        )));
    }
    let sum: i64 = found.iter().map(|a| a.1).sum();
    if sum <= limit {
        return Ok(None);
    }
    // the sample split's tile is the one term the rule chose: it is lowered by what the whole function is over
    if split_may_lower {
        return Ok(Some(sum - limit));
    }
    Err(crate::stack::refuse(
        &unit.name,
        &found,
        limit,
        &format!(
            "at the smallest tile of {} samples",
            crate::stack::tile(
                text,
                &crate::stack::Symbols::of(unit.machine.vector_isa.as_deref(), real_bytes)
            )
        ),
    ))
}

/// The lane form of a walk: whether the host loop runs its lanes side by side, the lane-guard names
/// of its masks, and the
/// finish epilogue's names when it moves onto a guarded mask.
fn lane_shape(
    ctx: RxCtxPtr,
    walk: u32,
    w: &Walk,
    team: bool,
    active: &Option<Active>,
) -> Result<LaneShape, Refusal> {
    let reads_position = active.is_some() && reads_sample_position(ctx, walk)?;
    let simd = w.cls == "sample_local"
        && !team
        && !active
            .as_ref()
            .is_some_and(|a| a.group > 1 || reads_position);
    let guards: Vec<String> = if simd {
        w.slots
            .iter()
            .filter(|s| is_mask(w, s))
            .map(|s| binding_name(&s.role, s.shape.len(), &s.name))
            .collect::<Result<_, _>>()?
    } else {
        vec![]
    };
    let finish = match &w.finish {
        Some(f) if guards.contains(&binding_name("terminated", 0, f)?) => Some(FinishLanes {
            mask: binding_name("terminated", 0, f)?,
            twin: format!("{}_w", binding_name("terminated", 0, f)?),
            counter: binding_name("lookup", 0, aether_contract::names::FINISHED_PLANE)?,
            count: count_type(w)?,
        }),
        _ => None,
    };
    Ok(LaneShape {
        simd,
        guards,
        finish,
    })
}

/// Whether any node of the walk reads the sample's position.
fn reads_sample_position(ctx: RxCtxPtr, walk: u32) -> Result<bool, Refusal> {
    for node in safe::walk_order(ctx, walk).map_err(refused)? {
        if safe::class_is(ctx, node, "SamplePosition").map_err(refused)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The loop around a body, over the lanes of a walk whose `lane_shape` is given: the index prologue
/// and epilogue of the entry.
/// `active`, `segment` and `boxed` are the unit's own forms.
fn loop_frame(
    shape: &LaneShape,
    active: &Option<Active>,
    segment: &Option<(String, i64)>,
    boxed: Option<(i64, i64)>,
) -> Result<(String, String), Refusal> {
    let (simd, guards, finish) = (shape.simd, &shape.guards, &shape.finish);
    let loop_head = "        const std::int64_t hawk_i = static_cast<std::int64_t>(hawk_j);\n        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_j));\n        (void)hawk_i;\n        (void)nSamples;";
    let index = |p: i64| format!("aether::SampleIndex::make(static_cast<std::size_t>({p}))");
    let fin_args: Vec<String> = finish
        .as_ref()
        .map_or(vec![], |f| vec![f.twin.clone(), f.counter.clone()]);
    let prologue = match (&segment, simd) {
        _ if active.is_some() => {
            let a = active.as_ref().unwrap();
            let (count_expr, unchecked) = active_reads(a, "hawk_t");
            let bound = format!("    const std::int64_t hawk_live = static_cast<std::int64_t>({count_expr});\n    const std::int64_t hawk_end = base + count;\n    const std::int64_t hawk_stop = hawk_end < hawk_live ? hawk_end : hawk_live;\n");
            if !simd {
                // a caller's map word is range-checked before it names a sample
                let (check, sample_expr) = match checked_read(a, "hawk_t", FAULT_CLAIM, "continue") {
                    Some((lines, sample)) => (format!("{lines}\n"), sample),
                    None => (String::new(), unchecked),
                };
                let past = if a.group > 1 { "        if (hawk_i >= nSamples) continue;\n" } else { "" };
                format!("{bound}    for (std::int64_t hawk_t = base; hawk_t < hawk_stop; ++hawk_t) {{\n{check}        const std::int64_t hawk_i = static_cast<std::int64_t>({sample_expr});\n{past}        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n        (void)hawk_i;\n        (void)nSamples;")
            } else {
                let mut params: String = guards.iter().map(|g| format!(", const auto& {g}")).collect();
                if let [t, k] = fin_args.as_slice() { params += &format!(", auto&& {t}, const auto& {k}") }
                format!("{bound}    auto hawk_sample = [&](const std::int64_t hawk_i{params})\n        __attribute__((always_inline)) {{\n        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n        (void)hawk_i;\n        (void)nSamples;")
            }
        }
        _ if boxed.is_some() => {
            // the body is the box frame the renderer composed over the entry's lane variable
            let (t, st) = boxed.unwrap_or((1, 1));
            format!("    const std::int64_t hawk_end = base + count;\n    for (std::int64_t hawk_t = base; hawk_t < hawk_end; ++hawk_t) {{\n        const long long hawk_box_own = hawk_t + hawk_t / {st} * {};\n        if (hawk_box_own >= nSamples) break;", (t - 1) * st)
        }
        (None, true) => format!("    const aether::offset_t hawk_lo =\n        static_cast<aether::offset_t>(base);\n    const aether::offset_t hawk_hi =\n        static_cast<aether::offset_t>(base + count);\n{}\n{loop_head}", contiguous_loop(guards, finish.as_ref())),
        (None, false) => "    const std::int64_t hawk_end = base + count;\n    for (std::int64_t hawk_i = base; hawk_i < hawk_end; ++hawk_i) {\n        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n        (void)hawk_i;\n        (void)nSamples;".to_string(),
        (Some((off, j)), simd) => {
            let (b, e) = (format!("{off}[{}].eval()", index(*j)), format!("{off}[{}].eval()", index(j + 1)));
            if simd {
                format!("    const std::int64_t hawk_seg_end = static_cast<std::int64_t>({e});\n    const std::int64_t hawk_seg_begin = static_cast<std::int64_t>({b}) + base;\n    const std::int64_t hawk_seg_stop = hawk_seg_begin + count < hawk_seg_end\n        ? hawk_seg_begin + count : hawk_seg_end;\n    const aether::offset_t hawk_lo = static_cast<aether::offset_t>(hawk_seg_begin);\n    const aether::offset_t hawk_hi = hawk_seg_stop > hawk_seg_begin\n        ? static_cast<aether::offset_t>(hawk_seg_stop) : hawk_lo;\n{}\n{loop_head}", contiguous_loop(guards, finish.as_ref()))
            } else {
                format!("    const std::int64_t hawk_seg_begin = static_cast<std::int64_t>({b});\n    const std::int64_t hawk_seg_end = static_cast<std::int64_t>({e});\n    for (std::int64_t hawk_tid = base; hawk_tid < base + count; ++hawk_tid) {{\n        const std::int64_t hawk_i = hawk_seg_begin + hawk_tid;\n        if (hawk_i >= hawk_seg_end) break;\n        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n        (void)hawk_i;\n        (void)nSamples;")
            }
        }
    };
    let epilogue = if let (Some(a), true) = (&active, simd) {
        let at = |pos: &str| format!("static_cast<std::int64_t>({})", active_reads(a, pos).1);
        let args: String = guards
            .iter()
            .chain(fin_args.iter())
            .map(|g| format!(", {g}"))
            .collect();
        // the identity path runs the positions themselves; under a caller's map it also needs them
        // inside the samples, and the other path reads each word range-checked
        let (inside, check, sample) = match checked_read(a, "hawk_t", FAULT_CLAIM, "continue") {
            Some((lines, sample)) => {
                // the tail of the last group, cut by the sample count, is skipped without a fault
                let tail = match a.group {
                    1 => String::new(),
                    _ => format!("        if ({sample} >= nSamples) continue;\n"),
                };
                (
                    " && hawk_stop <= nSamples",
                    format!("{lines}\n{tail}"),
                    format!("static_cast<std::int64_t>({sample})"),
                )
            }
            None => ("", String::new(), at("hawk_t")),
        };
        format!("    }};\n    bool hawk_identity = base >= hawk_stop\n        || ({} == base && {} == hawk_stop - 1{inside});\n    if (hawk_identity) {{\n        std::int64_t hawk_strays = 0;\n        for (std::int64_t hawk_t = base; hawk_t < hawk_stop; ++hawk_t)\n            hawk_strays |= {} ^ hawk_t;\n        hawk_identity = hawk_strays == 0;\n    }}\n    if (hawk_identity) {{\n    const aether::offset_t hawk_lo = static_cast<aether::offset_t>(base);\n    const aether::offset_t hawk_hi = hawk_stop > base\n        ? static_cast<aether::offset_t>(hawk_stop) : hawk_lo;\n{}\n        hawk_sample(static_cast<std::int64_t>(hawk_j){args});\n{}\n    }} else {{\n{INDEPENDENT_ITERATIONS}\n    for (std::int64_t hawk_t = base; hawk_t < hawk_stop; ++hawk_t) {{\n{check}        hawk_sample({sample}{args});\n    }}\n    }}", at("base"), at("hawk_stop - 1"), at("hawk_t"), contiguous_loop(guards, finish.as_ref()), contiguous_close(guards, finish.as_ref()))
    } else if simd {
        contiguous_close(guards, finish.as_ref())
    } else {
        "    }".to_string()
    };
    Ok((prologue, epilogue))
}

/// The three texts of one path of a two-path entry: the loop's opening, the body inside it and its
/// close.
struct PathLines {
    /// The index prologue that opens the loop.
    open: String,
    /// The body of the path.
    body: String,
    /// The epilogue that closes the loop.
    close: String,
}

/// The entry lines of a two-path unit: a branch on the fused-steps word between the single step's
/// loop and the fused one.
fn two_path_lines(
    single: PathLines,
    fused: PathLines,
    tiled: &Option<String>,
) -> Result<Vec<String>, Refusal> {
    let word = format!(
        "{}[aether::SampleIndex::make(static_cast<std::size_t>(0))].eval()",
        binding_name("lookup", 0, "fused_steps")?
    );
    let mut lines = vec![
        format!("    if ({word} == 1) {{"),
        single.open,
        single.body,
        single.close,
        "    } else {".to_string(),
    ];
    lines.extend(tiled_or(tiled, vec![fused.open, fused.body, fused.close]));
    lines.push("    }".to_string());
    Ok(lines)
}

/// The plain loop, or the interchanged loop under its macro with the plain one kept as the
/// macro-off build.
fn tiled_or(tiled: &Option<String>, plain: Vec<String>) -> Vec<String> {
    match tiled {
        None => plain,
        Some(text) => std::iter::once("#if HAWK_HOST_INTERCHANGE".to_string())
            .chain([text.clone(), "#else".to_string()])
            .chain(plain)
            .chain(["#endif".to_string()])
            .collect(),
    }
}

/// The serial loop over the rows that start in the call's range, and its close, for the sample-sum
/// sinks. A row is `row` consecutive launch positions; under an active set the position `hawk_i`
/// runs the sample the set names (its live count bounds the positions, its map names the sample).
fn sample_sum_frame(
    ctx: RxCtxPtr,
    walk: u32,
    sums: &[u32],
    w: &Walk,
    row: i64,
    active: Option<&Active>,
) -> Result<(String, String), Refusal> {
    if row < 1 || row & (row - 1) != 0 {
        return Err(bad(format!(
            "the host wing's cells.row must be a power of two; it is {row}"
        )));
    }
    let sinks = sum_sinks(ctx, walk, sums, w)?;
    sum_frame_text(&sinks, row, active)
}

/// The text of the sample-sum frame over the `sinks` read off the graph, in rows of `row` positions.
fn sum_frame_text(
    sinks: &[SumSink],
    row: i64,
    active: Option<&Active>,
) -> Result<(String, String), Refusal> {
    let live = active.map(|a| active_reads(a, "0").0);
    // a mapped set reads the sample of the position; a prefix set and a plain run take the position itself
    let sample_at = |position: &str| match active {
        Some(a) if a.map_binding.is_some() => active_reads(a, position).1,
        _ => position.to_string(),
    };
    // a caller's map: a live position reads its word range-checked, and a word outside the samples
    // claims the fault plane and leaves its slot of the row at the fold's identity, like a position
    // past the live count; no read goes through it
    let checked = active.zip(live.as_ref()).and_then(|(a, count)| {
        let (check, sample) = checked_read(a, "hawk_i", FAULT_CLAIM, "hawk_runs = false")?;
        let check = check.replace('\n', "\n    ");
        Some((format!("        std::int64_t hawk_s = 0;\n        bool hawk_runs = hawk_i < static_cast<std::int64_t>({count});\n        if (hawk_runs) {{\n    {check}\n            hawk_s = hawk_runs ? {sample} : 0;\n        }}\n"), "hawk_s".to_string()))
    });
    let (formed, sample) = checked.unwrap_or_else(|| (String::new(), sample_at("hawk_i")));
    let width = sinks.len() as i64;
    let store = store_lambda(sinks, 1, row, false)?;
    let pair = pair_directions(sinks)?;
    let elem = sinks[0].element.clone();
    // columns of different folds each fold with their own op and start from their own identity
    let mixed = pair.is_none() && sinks.iter().any(|sink| sink.op != sinks[0].op);
    // a slot that holds no sample is a NaN, which never wins, in a fold of pairs; else the identity of the op
    let nan = format!("static_cast<{elem}>(__builtin_nan(\"\"))");
    let (store, fill) = if let Some(directions) = &pair {
        let fill = format!(
            "    for (int hawk_k = 0; hawk_k < {}; ++hawk_k) hawk_ss_rows[hawk_k] = {nan};\n",
            row * width
        );
        let lambda = pair_row_lambda(
            &elem,
            width,
            row,
            directions,
            &nan,
            &sample_at("hawk_first + hawk_l"),
        );
        (format!("{store}\n{lambda}"), fill)
    } else if mixed {
        let codes = sinks
            .iter()
            .map(|sink| op_code(&sink.op))
            .collect::<Result<Vec<_>, _>>()?;
        let fill = mixed_declarations(&elem, row, &codes);
        (
            format!("{store}\n{}", mixed_row_lambda(&elem, width, row)),
            fill,
        )
    } else {
        let fill = identity_fill(&sinks[0].op, row * width, "hawk_ss_rows", &elem)?;
        (store, fill)
    };
    let opened = format!("    const std::int64_t hawk_lo = (base + {r1}) / {row} * {row};\n    std::int64_t hawk_hi = (base + count + {r1}) / {row} * {row};\n    if (hawk_hi > nSamples) hawk_hi = nSamples;\n    {elem} hawk_ss_rows[{row} * {width}] = {{}};\n{fill}    std::int64_t hawk_row = 0;\n{}\n    for (std::int64_t hawk_i = hawk_lo; hawk_i < hawk_hi; ++hawk_i) {{\n        {elem}* const hawk_ss = hawk_ss_rows + (hawk_i & {r1}) * {width};\n{formed}        const aether::SampleIndex i =\n            aether::SampleIndex::make(static_cast<std::size_t>({sample}));", store, r1 = row - 1);
    // an active-set run: a sample at or past the live count adds the identity (its row is still
    // stored)
    let opened = match &live {
        Some(_) if !formed.is_empty() => format!("{opened}\n        if (hawk_runs) {{"),
        Some(count) => {
            format!("{opened}\n        if (hawk_i < static_cast<std::int64_t>({count})) {{")
        }
        None => opened,
    };
    let identity = if pair.is_some() {
        nan.clone()
    } else if mixed {
        "hawk_ss_identity[hawk_k]".to_string()
    } else if sinks[0].op == "sum" {
        "0".to_string()
    } else {
        format!(
            "hawk_abi::ssIdentity_<{}, {elem}>()",
            op_code(&sinks[0].op)?
        )
    };
    let skip = if live.is_some() {
        format!("\n        }} else {{\n            for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) hawk_ss[hawk_k] = {identity};\n        }}\n")
    } else {
        String::new()
    };
    let fold = if pair.is_some() {
        "hawk_pair_row(hawk_row << 5);".to_string()
    } else if mixed {
        "hawk_mixed_row();".to_string()
    } else {
        format!(
            "hawk_abi::sampleSumRow_<{width}, {}>(hawk_ss_rows, hawk_ss_store);",
            op_code(&sinks[0].op)?
        )
    };
    let closed = format!("{skip}        if ((hawk_i & 31) == 31 || hawk_i + 1 == hawk_hi) {{\n            hawk_row = hawk_i >> 5;\n            {fold}\n        }}\n    }}");
    Ok((opened, closed))
}

/// The declarations and fill of a row whose columns fold differently: `hawk_ss_ops` the op code of each column and
/// `hawk_ss_identity` the value an empty slot of it holds (0, -inf, +inf), then every slot of the row set to it.
fn mixed_declarations(elem: &str, row: i64, codes: &[i64]) -> String {
    let width = codes.len();
    let list = |item: &dyn Fn(i64) -> String| {
        codes
            .iter()
            .map(|&c| item(c))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let ops = list(&|code| code.to_string());
    let identities = list(&|code| format!("hawk_abi::ssIdentity_<{code}, {elem}>()"));
    format!(
        "    const int hawk_ss_ops[{width}] = {{{ops}}};\n    const {elem} hawk_ss_identity[{width}] = {{{identities}}};\n    for (int hawk_k = 0; hawk_k < {row} * {width}; ++hawk_k) hawk_ss_rows[hawk_k] = hawk_ss_identity[hawk_k % {width}];\n"
    )
}

/// The row fold of a unit whose columns fold differently: the pairwise tree of the row sum, each column combined by its own op
/// (`hawk_ss_ops`: the compensated sum, or the NaN-ignoring extreme), stored through `hawk_ss_store`, slots left at their
/// identities.
fn mixed_row_lambda(elem: &str, width: i64, row: i64) -> String {
    format!(
        "    auto hawk_mixed_row = [&]() {{
        {elem} hawk_ss_comp[{row} * {width}] = {{}};
        for (int hawk_off = {row} / 2; hawk_off >= 1; hawk_off >>= 1)
            for (int hawk_l = 0; hawk_l < hawk_off; ++hawk_l)
                for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) {{
                    const int hawk_a = hawk_l * {width} + hawk_k;
                    const int hawk_b = (hawk_l + hawk_off) * {width} + hawk_k;
                    if (hawk_ss_ops[hawk_k] == 0)
                        hawk_abi::pairCombine_<0>(hawk_ss_rows[hawk_a], hawk_ss_comp[hawk_a], hawk_ss_rows[hawk_b], hawk_ss_comp[hawk_b]);
                    else
                        hawk_ss_rows[hawk_a] = hawk_abi::ssExtreme_(hawk_ss_ops[hawk_k], hawk_ss_rows[hawk_a], hawk_ss_rows[hawk_b]);
                }}
        for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) hawk_ss_store(hawk_k, hawk_ss_rows[hawk_k], hawk_ss_comp[hawk_k]);
        for (int hawk_k = 0; hawk_k < {row} * {width}; ++hawk_k) hawk_ss_rows[hawk_k] = hawk_ss_identity[hawk_k % {width}];
    }};"
    )
}

/// The row fold of a unit that asks for a position: the winner of the `row` slots of each column, a pair (value, lane), through the
/// same pairwise tree as the row sum, stored as (value, lane) by `hawk_ss_store`. A NaN never wins; equal values go to the lower lane
/// (the lower slot); a column with no winner has the lane `nSamples`. Slots are left holding no sample (`nan`). A column wins by
/// its own direction; when all share one, the comparison is written once. The lane of a slot is `lane`, the sample its launch
/// position `hawk_first + hawk_l` runs, so a tie goes to the lowest sample.
fn pair_row_lambda(
    elem: &str,
    width: i64,
    row: i64,
    directions: &[&str],
    nan: &str,
    lane: &str,
) -> String {
    let uniform = directions.iter().all(|d| *d == directions[0]);
    let (declare, beats) = if uniform {
        let wins = if directions[0] == "max" { ">" } else { "<" };
        (String::new(), format!("hawk_b {wins} hawk_a"))
    } else {
        let flags: Vec<&str> = directions
            .iter()
            .map(|d| if *d == "max" { "true" } else { "false" })
            .collect();
        (
            format!(
                "        const bool hawk_ss_max[{width}] = {{{}}};\n",
                flags.join(", ")
            ),
            "(hawk_ss_max[hawk_k] ? hawk_b > hawk_a : hawk_b < hawk_a)".to_string(),
        )
    };
    format!(
        "    auto hawk_pair_row = [&](std::int64_t hawk_first) {{
{declare}        {elem} hawk_ss_lane[{row} * {width}];
        for (int hawk_l = 0; hawk_l < {row}; ++hawk_l)
            for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) {{
                const {elem} hawk_v = hawk_ss_rows[hawk_l * {width} + hawk_k];
                hawk_ss_lane[hawk_l * {width} + hawk_k] =
                    hawk_v != hawk_v ? static_cast<{elem}>(nSamples) : static_cast<{elem}>({lane});
            }}
        for (int hawk_off = {row} / 2; hawk_off >= 1; hawk_off >>= 1)
            for (int hawk_l = 0; hawk_l < hawk_off; ++hawk_l)
                for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) {{
                    {elem}& hawk_a = hawk_ss_rows[hawk_l * {width} + hawk_k];
                    {elem}& hawk_al = hawk_ss_lane[hawk_l * {width} + hawk_k];
                    const {elem} hawk_b = hawk_ss_rows[(hawk_l + hawk_off) * {width} + hawk_k];
                    const {elem} hawk_bl = hawk_ss_lane[(hawk_l + hawk_off) * {width} + hawk_k];
                    const bool hawk_take = hawk_a != hawk_a ? hawk_b == hawk_b
                        : hawk_b == hawk_b && ({beats} || (hawk_b == hawk_a && hawk_bl < hawk_al));
                    if (hawk_take) {{
                        hawk_a = hawk_b;
                        hawk_al = hawk_bl;
                    }}
                }}
        for (int hawk_k = 0; hawk_k < {width}; ++hawk_k) hawk_ss_store(hawk_k, hawk_ss_rows[hawk_k], hawk_ss_lane[hawk_k]);
        for (int hawk_k = 0; hawk_k < {row} * {width}; ++hawk_k) hawk_ss_rows[hawk_k] = {nan};
    }};"
    )
}

/// The name of the entry that folds the companion plane of `target` into it, for the unit's entry `name`.
fn fold_name(name: &str, target: &str) -> String {
    format!("{name}__fold_{target}")
}

/// The symbol the host text exports for the entry that folds a companion plane into `target`, for the unit's
/// entry `name`.
pub fn fold_entry(name: &str, target: &str) -> String {
    exported(&fold_name(name, target))
}

/// The symbol the host text exports for the entry named `name`: the one place that names it.
pub(crate) fn exported(name: &str) -> String {
    format!("{name}_host")
}

/// The signature of the host entry named `name`.
fn signature(name: &str) -> String {
    let symbol = exported(name);
    format!("extern \"C\" void {symbol}(void* const* params,\n    std::int64_t base,\n    std::int64_t count,\n    std::int64_t nSamples)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_contract::types::MapBits;

    #[test]
    fn contiguous_loop_forms() {
        assert!(contiguous_loop(&[], None).ends_with("hawk_j < hawk_hi; ++hawk_j) {"));
        assert!(contiguous_loop(&["trm_x".into()], None)
            .contains("trm_x.lanes(hawk_lanes0, hawk_blo, hawk_bhi)"));
        assert_eq!(contiguous_close(&[], None), "    }");
    }

    /// The loop frame of a caller's map, plain or side by side.
    fn checked_frame(bits: MapBits, group: i64, simd: bool) -> (String, String) {
        let lane = LaneShape {
            simd,
            guards: vec![],
            finish: None,
        };
        loop_frame(
            &lane,
            &Some(aether_writers::testing::checked_set(bits, group)),
            &None,
            None,
        )
        .unwrap()
    }

    /// The host loop over a caller's map, each width, group and loop form: the word is read and
    /// checked before it names a sample, a word outside the samples claims cell 0 by one
    /// compare-and-swap from -1 to the map's slot, only the winner stores the word, and the lane is
    /// skipped; the side-by-side form runs the positions themselves only inside the samples.
    #[test]
    fn a_caller_map_is_read_range_checked_on_the_host() {
        for (bits, width) in [(MapBits::B32, 32), (MapBits::B64, 64)] {
            for group in [1, 4] {
                for simd in [false, true] {
                    let (open, close) = checked_frame(bits, group, simd);
                    let text = format!("{open}\n{close}");
                    let at = if group > 1 { "(hawk_t) / 4" } else { "hawk_t" };
                    let sample = if group > 1 {
                        "hawk_w * 4 + (hawk_t) % 4"
                    } else {
                        "hawk_w"
                    };
                    let use_line = if simd {
                        format!("hawk_sample(static_cast<std::int64_t>({sample}));")
                    } else {
                        format!("const std::int64_t hawk_i = static_cast<std::int64_t>({sample});")
                    };
                    let order = [
                        format!("const long long hawk_w = static_cast<long long>(reinterpret_cast<const std::int{width}_t*>(lk_map.data())[{at}]);"),
                        if group > 1 {
                            "if (hawk_w < 0 || hawk_w >= (static_cast<long long>(nSamples) + 3) / 4) {".into()
                        } else {
                            "if (hawk_w < 0 || hawk_w >= static_cast<long long>(nSamples)) {".into()
                        },
                        "compare_exchange_strong(hawk_unclaimed, 5))".into(),
                        "std::atomic_ref<std::int64_t>(hawk_fault[1]).store(hawk_w);".into(),
                        "            continue;\n        }".into(),
                        use_line,
                    ];
                    let places: Vec<usize> = order
                        .iter()
                        .map(|line| {
                            text.find(line.as_str())
                                .unwrap_or_else(|| panic!("{line}\n{text}"))
                        })
                        .collect();
                    assert!(places.windows(2).all(|p| p[0] < p[1]), "{text}");
                    // the last group's tail is skipped in both loop forms
                    let tail = text
                        .contains("if (hawk_w * 4 + (hawk_t) % 4 >= nSamples) continue;")
                        || text.contains("if (hawk_i >= nSamples) continue;");
                    assert_eq!(tail, group > 1, "{text}");
                    assert_eq!(
                        text.contains("hawk_stop - 1 && hawk_stop <= nSamples)"),
                        simd,
                        "{text}"
                    );
                }
            }
        }
    }

    /// A sum sink `total` of `op` into an output plane of doubles, with no companion.
    fn total(op: &str) -> SumSink {
        SumSink {
            op: op.into(),
            role: "out".into(),
            name: "total".into(),
            element: "double".into(),
            companion: None,
        }
    }

    /// The sum frame over a caller's map, each width: a live position reads its word checked, a
    /// word outside the samples claims the fault and clears the lane's run, and only then is the
    /// sample formed and the body entered; a cleared lane's slot takes the fold's identity.
    #[test]
    fn a_sum_over_samples_reads_a_caller_map_checked_before_the_sample_is_formed() {
        for (bits, width) in [(MapBits::B32, 32), (MapBits::B64, 64)] {
            for (op, identity) in [("sum", "0"), ("max", "hawk_abi::ssIdentity_<1, double>()")] {
                let set = aether_writers::testing::checked_set(bits, 1);
                let (open, close) = sum_frame_text(&[total(op)], 32, Some(&set)).unwrap();
                let text = format!("{open}\n{close}");
                let order = [
                    "bool hawk_runs = hawk_i < static_cast<std::int64_t>(reinterpret_cast<const std::int32_t*>(lk_count.data())[0]);".to_string(),
                    "if (hawk_runs) {".into(),
                    format!("const long long hawk_w = static_cast<long long>(reinterpret_cast<const std::int{width}_t*>(lk_map.data())[hawk_i]);"),
                    "if (hawk_w < 0 || hawk_w >= static_cast<long long>(nSamples)) {".into(),
                    "compare_exchange_strong(hawk_unclaimed, 5))".into(),
                    "hawk_runs = false;".into(),
                    "hawk_s = hawk_runs ? hawk_w : 0;".into(),
                    "aether::SampleIndex::make(static_cast<std::size_t>(hawk_s));\n        if (hawk_runs) {".into(),
                    format!("}} else {{\n            for (int hawk_k = 0; hawk_k < 1; ++hawk_k) hawk_ss[hawk_k] = {identity};"),
                ];
                let places: Vec<usize> = order
                    .iter()
                    .map(|line| {
                        text.find(line.as_str())
                            .unwrap_or_else(|| panic!("{line}\n{text}"))
                    })
                    .collect();
                assert!(places.windows(2).all(|p| p[0] < p[1]), "{text}");
                assert_eq!(text.matches("lk_map.data()").count(), 1, "{text}");
            }
        }
    }

    /// A position over samples under a caller's map names its winner's sample by the map word,
    /// read only for a slot that holds a value: a cleared lane's slot holds no sample (NaN) and its
    /// word is not read again.
    #[test]
    fn a_position_over_samples_reads_a_word_only_for_a_slot_that_holds_a_value() {
        let set = aether_writers::testing::checked_set(MapBits::B32, 1);
        let (open, _) = sum_frame_text(&[total("argmin")], 32, Some(&set)).unwrap();
        assert!(open.contains("hawk_v != hawk_v ? static_cast<double>(nSamples) : static_cast<double>(reinterpret_cast<const std::int32_t*>(lk_map.data())[hawk_first + hawk_l]);"), "{open}");
        assert!(open.contains("hawk_s = hawk_runs ? hawk_w : 0;"), "{open}");
    }

    /// A set without a fault binding keeps the sum frame it always had: no run flag, the word read
    /// in place.
    #[test]
    fn a_sum_over_a_map_without_a_fault_binding_keeps_its_unchecked_frame() {
        let mut set = aether_writers::testing::checked_set(MapBits::B32, 1);
        set.fault = None;
        let (open, _) = sum_frame_text(&[total("sum")], 32, Some(&set)).unwrap();
        assert!(!open.contains("hawk_runs"), "{open}");
        assert!(open.contains("aether::SampleIndex::make(static_cast<std::size_t>(reinterpret_cast<const std::int32_t*>(lk_map.data())[hawk_i]));\n        if (hawk_i < static_cast<std::int64_t>(reinterpret_cast<const std::int32_t*>(lk_count.data())[0])) {"), "{open}");
    }

    /// Compiles the C++ program `source` with the environment's C++ compiler (`CXX`, else `c++`),
    /// runs it and returns what it printed.
    fn run_cxx(name: &str, source: &str) -> String {
        let dir = std::env::temp_dir().join(format!("aether_host_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (file, exe) = (dir.join("entry.cpp"), dir.join("entry"));
        std::fs::write(&file, source).unwrap();
        let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
        // the library's own headers, so a test runs the collective calls the text names
        let headers = concat!("-I", env!("CARGO_MANIFEST_DIR"), "/../..");
        let mut build = std::process::Command::new(cxx);
        build.args(["-std=c++20", "-O0", "-fsanitize=address", headers]);
        // the library's address type comes from the IR contract's integer header
        if let Ok(raptor) = std::env::var("RAPTOR_IR") {
            build.arg(format!("-I{raptor}/rs/core/include"));
        }
        let built = build.arg("-o").arg(&exe).arg(&file).output().unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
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

    /// Oracle: the lane whose word is inside the samples runs (`y = 2x + 1` at its sample), the lane
    /// whose word is outside is skipped and writes nothing, and the fault cells hold the map's slot
    /// (5) and that word. The emitted frame is compiled as written; only the views, the sample index
    /// and the entry around it are stood in here.
    #[test]
    fn an_emitted_checked_read_runs_the_sample_inside_and_claims_the_word_outside() {
        let cases = [
            (1, "{2, 7}", 2, 4, "0 0 61 0 | 5 7\n"),
            (2, "{1, 9}", 4, 4, "0 0 61 81 | 5 9\n"),
            // the group of word 2 starts exactly at the sample count: a fault
            (2, "{0, 2}", 4, 4, "21 41 0 0 | 5 2\n"),
            // over 3 samples, word 1 names the last group, cut by the count: its sample 3 is the
            // tail, skipped without a fault; word 2's group does not exist: a fault
            (2, "{1, 2}", 4, 3, "0 0 61 0 | 5 2\n"),
            // words equal to their positions: the side-by-side form takes its identity path
            (1, "{0, 1}", 2, 4, "21 41 0 0 | -1 -1\n"),
        ];
        for (bits, width) in [(MapBits::B32, 32), (MapBits::B64, 64)] {
            for (group, map, count, samples, expected) in cases {
                for simd in [false, true] {
                    let (open, close) = checked_frame(bits, group, simd);
                    let body = "        y[hawk_i] = 2.0 * x[hawk_i] + 1.0;";
                    let source = format!(
                        r#"#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
namespace aether {{
using offset_t = std::int64_t;
struct SampleIndex {{ std::size_t at; static SampleIndex make(std::size_t k) {{ return {{k}}; }} }};
}}
struct View {{ const void* p; const void* data() const {{ return p; }} }};
static void entry(View lk_map, View lk_count, View lk_fault, double* y, const double* x,
    std::int64_t base, std::int64_t count, std::int64_t nSamples) {{
{open}
{body}
{close}
}}
int main() {{
    std::int{width}_t map[2] = {map};
    std::uint32_t live = {count};
    std::int64_t cells[2] = {{-1, -1}};
    double x[4] = {{10, 20, 30, 40}}, y[4] = {{0, 0, 0, 0}};
    entry(View{{map}}, View{{&live}}, View{{cells}}, y, x, 0, {count}, {samples});
    std::printf("%g %g %g %g | %lld %lld\n", y[0], y[1], y[2], y[3], (long long)cells[0], (long long)cells[1]);
}}
"#
                    );
                    let printed = run_cxx(&format!("{width}_{group}_{simd}"), &source);
                    assert_eq!(printed, expected, "{source}");
                }
            }
        }
    }

    /// The sum frame over the map `map` (of `width`-bit words, three live) compiled as written and
    /// run over 8 samples, with the row fold stood in by a plain sum in slot order; prints the
    /// total and the fault cells.
    fn run_sum(set: &Active, width: i64, map: &str) -> String {
        let (open, close) = sum_frame_text(&[total("sum")], 32, Some(set)).unwrap();
        let source = format!(
            r#"#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
namespace aether {{
struct SampleIndex {{ std::size_t at; static SampleIndex make(std::size_t k) {{ return {{k}}; }} }};
}}
namespace hawk_abi {{
template <int N, int OP = 0, class E, class Store>
void sampleSumRow_(E* terms, Store&& store) {{
    for (int k = 0; k < N; ++k) {{
        E s = 0;
        for (int l = 0; l < 32; ++l) s += terms[l * N + k];
        store(k, s, E(0));
    }}
    for (int k = 0; k < 32 * N; ++k) terms[k] = 0;
}}
}}
struct View {{ const void* p; const void* data() const {{ return p; }} }};
struct Out {{ double* p; double* data() const {{ return p; }} }};
static void entry(View lk_map, View lk_count, View lk_fault, Out out_total, const double* x,
    std::int64_t base, std::int64_t count, std::int64_t nSamples) {{
{open}
            hawk_ss[0] = x[i.at];
{close}
}}
int main() {{
    // the unchecked frame reads a word at every position up to the sample count
    std::int{width}_t map[8] = {map};
    std::uint32_t live = 3;
    std::int64_t cells[2] = {{-1, -1}};
    double x[8] = {{1, 2, 4, 8, 16, 32, 64, 128}}, total[1] = {{0}};
    entry(View{{map}}, View{{&live}}, View{{cells}}, Out{{total}}, x, 0, 8, 8);
    double plain = 0;
    for (int k = 0; k < 3; ++k)
        if (map[k] >= 0 && map[k] < 8) plain += x[map[k]];
    std::printf("%g %g | %lld %lld\n", total[0], plain, (long long)cells[0], (long long)cells[1]);
}}
"#
        );
        run_cxx(&format!("sum_{width}_{}", set.fault.is_some()), &source)
    }

    /// Oracle: the plain loop over the live words that are inside the samples. Words in range give
    /// that sum, the same as the unchecked frame; a word far outside the samples (a read through it
    /// would leave the plane, which the address sanitizer stops) adds nothing and its word and the
    /// map's slot are in the fault cells.
    #[test]
    fn an_emitted_checked_sum_adds_the_samples_inside_and_claims_the_word_outside() {
        for (bits, width) in [(MapBits::B32, 32), (MapBits::B64, 64)] {
            let checked = aether_writers::testing::checked_set(bits, 1);
            let mut plain = checked.clone();
            plain.fault = None;
            assert_eq!(run_sum(&checked, width, "{5, 1, 6}"), "98 98 | -1 -1\n");
            assert_eq!(run_sum(&plain, width, "{5, 1, 6}"), "98 98 | -1 -1\n");
            assert_eq!(
                run_sum(&checked, width, "{5, 1000000, 6}"),
                "96 96 | 5 1000000\n"
            );
        }
    }

    /// A host unit over the caller's 32-bit map of `checked_set`, as the contract reads it: the
    /// keyed stage below takes its target and scalar from it.
    fn keyed_unit() -> aether_contract::types::Unit {
        let active = r#"{"map_binding":"lk_map","count_binding":"lk_count","group":1,"map_bits":"B32","samples":true,"fault":{"binding":"lk_fault","map_slot":5}}"#;
        let text = format!(
            r#"{{"v":3,"name":"k","scalar":"Float64","kind":{{"guard":"Default","samples":true,"sink":"Plain"}},"form":"Plain","sinks":[],"walk":{{"access":"SampleLocal","slots":[]}},"active":{active},"planed_scratch":[],"rows":1,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
        );
        aether_contract::types::Unit::from_json(&text).unwrap()
    }

    /// The two stages of a keyed Gram sum over 32 samples of 2 values in 4 keys of 8 rows, compiled
    /// as written: the source stage under the caller's map stores each listed sample's values at
    /// the sample's own place of a scratch the run starts zeroed, then the keyed stage sums each
    /// key's block. Prints, per map, the fault cells and whether every key's block is within the
    /// summation bound of the oracle; `name` names its build folder.
    fn run_keyed_gram(name: &str, maps: &[&[i32]]) -> String {
        let (open, close) = checked_frame(MapBits::B32, 1, false);
        let stage = aether_contract::types::TeamStage {
            grid: aether_contract::types::Grid::Keys,
            planes: vec![],
            reads: vec![],
            steps: vec![aether_contract::types::Step {
                op: aether_contract::types::StepOp::BlockSum,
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
            active: keyed_unit().active,
        };
        let keyed = aether_writers::unit::team_stage::stage_body(
            unsafe { RxCtxPtr::new(std::ptr::null_mut()) },
            &keyed_unit(),
            &stage,
            WingView::of::<crate::Host>(),
        )
        .unwrap()
        .text;
        let runs: String = maps
            .iter()
            .map(|map| {
                let words: Vec<String> = map.iter().map(i32::to_string).collect();
                format!(
                    "    {{ const std::int32_t map[] = {{{}}}; run(map, {}); }}\n",
                    words.join(", "),
                    map.len()
                )
            })
            .collect();
        let source = format!(
            r#"#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#define RAPTOR_LINALG_TEAM_MAX_DIM 64
#include "aether/linalg/team/BlockSum.h"
using Real = double;
struct View {{ const void* p; const void* data() const {{ return p; }} }};
struct Out {{ double* p; double* data() const {{ return p; }} }};
constexpr int samples = 32, width = 2, keys = 4;
static void source(View lk_map, View lk_count, View lk_fault, double* u, const double* x,
    std::int64_t base, std::int64_t count, std::int64_t nSamples) {{
{open}
        for (int hawk_k = 0; hawk_k < width; ++hawk_k) u[hawk_i * width + hawk_k] = x[hawk_i * width + hawk_k];
{close}
}}
static void keyed(View lk_map, View lk_count, View lk_fault, Out wout_u, Out wout_g,
    std::int64_t base, std::int64_t count, std::int64_t nSamples) {{
    for (std::int64_t hawk_i = base; hawk_i < base + count; ++hawk_i) {{
{keyed}
    }}
}}
static double x[samples * width];
static void run(const std::int32_t* map, std::uint32_t live) {{
    double u[samples * width] = {{}}, g[width * width * keys] = {{}};
    double want[width * width * keys] = {{}}, mass[width * width * keys] = {{}};
    std::int64_t cells[2] = {{-1, -1}};
    source(View{{map}}, View{{&live}}, View{{cells}}, u, x, 0, live, samples);
    keyed(View{{map}}, View{{&live}}, View{{cells}}, Out{{u}}, Out{{g}}, 0, keys, samples);
    // oracle: each key's block over its listed samples inside the samples, in long double
    long double exact[width * width * keys] = {{}};
    for (std::uint32_t t = 0; t < live; ++t) {{
        const std::int32_t s = map[t];
        if (s < 0 || s >= samples) continue;
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < width; ++j) {{
                const int at = (i * width + j) * keys + s / (samples / keys);
                exact[at] += static_cast<long double>(x[s * width + i]) * x[s * width + j];
                mass[at] += std::fabs(x[s * width + i] * x[s * width + j]);
            }}
    }}
    int off = 0;
    for (int at = 0; at < width * width * keys; ++at) {{
        want[at] = static_cast<double>(exact[at]);
        // the block sum's bound: 2 * rows * eps * sum |u v| over the key's rows
        const double bound = 2.0 * (samples / keys) * std::numeric_limits<double>::epsilon() * mass[at];
        if (!(std::fabs(g[at] - want[at]) <= bound)) ++off;
    }}
    std::printf("%lld %lld | %d off\n", (long long)cells[0], (long long)cells[1], off);
}}
int main() {{
    for (int s = 0; s < samples * width; ++s) x[s] = 1.0 / (3.0 + s) - 0.1 * (s % 7);
{runs}}}
"#
        );
        run_cxx(name, &source)
    }

    /// Oracle: per key, the long-double sum of the outer products of its listed samples inside the
    /// samples. A keyed sum is right for any order of the map (ascending, reversed, permuted, keys
    /// interleaved) and no word of another key enters a key's block.
    #[test]
    fn a_keyed_sum_over_a_caller_map_is_right_for_any_order_of_the_map() {
        let maps: [&[i32]; 4] = [
            &[0, 3, 9, 17, 18, 30],
            &[30, 18, 9, 3, 0, 17],
            &[0, 18, 3, 30, 9],
            &[0, 8, 1, 9],
        ];
        assert_eq!(
            run_keyed_gram("keyed_order", &maps),
            "-1 -1 | 0 off\n".repeat(4)
        );
    }

    /// Oracle as above. A word outside the samples claims the fault cells (the map's slot, the
    /// word) and drops only its own share: every key, the stray word's neighbours included,
    /// matches the sum over its listed samples inside the samples.
    #[test]
    fn a_stray_word_in_a_keyed_sum_claims_the_fault_and_drops_only_its_own_share() {
        let maps: [&[i32]; 3] = [&[0, 3, 9, 40, 17, 18, 30], &[0, 1, 9, 40], &[17, -2, 9, 0]];
        assert_eq!(
            run_keyed_gram("keyed_stray", &maps),
            "5 40 | 0 off\n5 40 | 0 off\n5 -2 | 0 off\n"
        );
    }

    /// The host's vectorising verdict over a built graph.
    mod verdict {
        use super::super::{vectorises, Machine};
        use aether_contract::types::{Isa, SelectWeight};
        use aether_writers::unit::Walk;
        use raptor_door::decl::rx_ctx;
        use raptor_door::safe::RxCtxPtr;
        use std::ffi::{c_char, CString};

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

        /// A 64-bit node of the class over the operands.
        fn make(c: RxCtxPtr, class: &str, ops: &[u32], fields: &str) -> u32 {
            let (class, dtype) = (CString::new(class).unwrap(), CString::new("f64").unwrap());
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
            assert_eq!(status, 0);
            out
        }

        /// Whether the host loop of `out = kind(x, y)` (two operands for `pow`, one for `sin`) vectorises on a machine whose
        /// libm is exact or not and which routes `pow` or not.
        fn vectorised(kind: &str, exact_libm: bool, routed_pow: bool) -> bool {
            // SAFETY: the context is made here, used only through the calls below and freed at the end.
            let c = unsafe { RxCtxPtr::new(rx_ctx_new()) };
            let plane = |name: &str| {
                make(
                    c,
                    "Leaf",
                    &[],
                    &format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"),
                )
            };
            let operands: Vec<u32> = if kind == "pow" {
                vec![plane("x"), plane("y")]
            } else {
                vec![plane("x")]
            };
            let call = make(
                c,
                "Op",
                &operands,
                &format!("(('kind', '{kind}'), ('literal', None))"),
            );
            let sink = make(c, "Assign", &[call], "(('name', 'o'),)");
            let mut walk = 0u32;
            // SAFETY: one sink handle, a declaration of no slot (its one index width) and no exempt slot, and a live context.
            let status = unsafe {
                rx_canonical(
                    c.raw(),
                    &sink,
                    1,
                    c"[IndexWidth(bits=32)]".as_ptr(),
                    std::ptr::null(),
                    c"[]".as_ptr(),
                    &mut walk,
                )
            };
            assert_eq!(status, 0);
            let machine = Machine {
                isa: Some(Isa::Arm64),
                vector_isa: Some("neon".into()),
                exact_libm,
                routed_pow,
                caches: None,
                select_weight: SelectWeight {
                    float64: None,
                    float32: None,
                },
            };
            let sample_local = Walk {
                cls: "sample_local".into(),
                finish: None,
                slots: vec![],
            };
            let answer = vectorises(c, walk, &sample_local, &machine).unwrap();
            // SAFETY: the context is not used again.
            unsafe { rx_ctx_free(c.raw()) };
            answer
        }

        // The old rule (the host vector verdict): a library call stays scalar under an exact libm, except that a machine that
        // routes powers keeps `pow` alone among them in the vector loop; where the libm is not exact no library call blocks.
        #[test]
        fn a_pow_call_vectorises_under_an_exact_libm_only_when_the_machine_routes_powers() {
            assert!(vectorised("pow", true, true));
            assert!(!vectorised("pow", true, false));
        }

        #[test]
        fn another_library_call_stays_scalar_under_an_exact_libm_whether_or_not_powers_are_routed()
        {
            assert!(!vectorised("sin", true, true));
            assert!(!vectorised("sin", true, false));
        }

        #[test]
        fn no_library_call_blocks_the_vector_loop_where_the_libm_is_not_exact() {
            assert!(vectorised("sin", false, false));
            assert!(vectorised("pow", false, false));
        }
    }
}
