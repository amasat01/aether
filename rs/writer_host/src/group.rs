//! The host body of a unit whose walk is a group of lanes: groups run one after another inside one call, each wholly on the
//! calling thread, and each phase of a group is one loop over its lanes.
//!
//! The call's range is a range of GROUPS: `base` is the first group and `count` the number of groups, `nSamples` the lanes of
//! the whole launch. The lanes of a group are found from the IR's own facts of the group: `count` N takes the consecutive
//! lanes `[g * N, g * N + size)` (the last group of a launch may be partial, and its `size` is its real one); `axes` takes the
//! lanes along the spanned axes of the launch's lane grid, the other axes enumerating the groups in sample order; `key` takes the
//! lanes of one key: the runtime puts the lanes of the launch in the stable order of their keys before the call, so group `g` is
//! the keys' run `order[starts[g]]` up to `order[starts[g + 1]]`, in sample order, and a key no lane holds is an empty group.
//!
//! A phase reads scratch at its own place or at a place moved from it by a whole number. When a phase moves a place, its lanes
//! are cut where the edge rules act: the interior lanes (every moved place is in the plane) are one loop with plain indices,
//! and the few lanes at the two ends are written separately with the edge rule folding the index. No index in the interior
//! loop carries a remainder or a branch, which keeps the compiler's vectoriser on it.
use aether_contract::refuse::Refusal;
use aether_contract::types::Unit;
use aether_writers::body::frame::needs::{Needs, Rendered};
use aether_writers::body::{render_phase_with_needs, PhaseForm};
use aether_writers::spell::group::element_bytes;
use aether_writers::spell::group::{
    group_calls, group_function_open, key_runs_declarations, lane_pointer_declarations,
    scratch_declare, scratch_slice, work_declare, work_slice,
};
use aether_writers::unit::group::*;
use aether_writers::unit::wing::WingView;
use raptor_door::safe::RxCtxPtr;

/// How the loops of a group reach the lanes of the planes.
struct LoopLanes<'a> {
    /// The expression of the lane of place `hawk_rank` of the group (`lane_expression`).
    lane: &'a str,
    /// The bindings of the output planes the loops write through a hoisted pointer (`output_planes`).
    outputs: &'a [String],
    /// The reduces and scans of the group: the loop that stores the operands of one is followed by its statements.
    combines: &'a [Combine],
}

/// The text of one chunk of a phase: its loops, and, when the chunk stores the operands of reduces or scans, the statements that
/// reduce or scan them.
fn chunk_text(
    ctx: RxCtxPtr,
    walk: u32,
    (unit, wing): (&Unit, WingView),
    sinks: &[u32],
    lanes: &LoopLanes,
    (label, phase, run_index): (&str, usize, usize),
    needs: &mut Needs,
) -> Result<String, Refusal> {
    let mut text = loop_text(
        ctx,
        walk,
        (unit, wing),
        sinks,
        lanes,
        (label, phase, run_index),
        needs,
    )?;
    for combine in lanes.combines.iter().filter(|c| sinks.contains(&c.node)) {
        for line in combine.lines()? {
            text.push_str(&format!("\n{GROUP_INDENT}{line}"));
        }
    }
    Ok(text)
}

/// The text of the loops of one chunk of a phase: its loop over the interior lanes, and, when the chunk moves a scratch place, the
/// loop over the edge lanes beside it.
fn loop_text(
    ctx: RxCtxPtr,
    walk: u32,
    (unit, wing): (&Unit, WingView),
    sinks: &[u32],
    lanes: &LoopLanes,
    (label, phase, run_index): (&str, usize, usize),
    needs: &mut Needs,
) -> Result<String, Refusal> {
    let (before, after) = reach(ctx, sinks, &unit.name)?;
    let interior = render_phase_with_needs(
        ctx,
        walk,
        unit,
        wing,
        LOOP_INDENT,
        sinks,
        PhaseForm {
            edge_lanes: false,
            pointer_outputs: lanes.outputs,
            phase: run_index,
        },
    )?;
    needs.merge(&interior.needs);
    let binding = lane_binding(lanes.lane);
    if before + after == 0 {
        return Ok(format!(
            "{GROUP_INDENT}// {label}\n{GROUP_INDENT}for (std::int64_t hawk_rank = 0; hawk_rank < hawk_size; ++hawk_rank) {{\n{binding}\n{}\n{GROUP_INDENT}}}",
            interior.text
        ));
    }
    let edge = render_phase_with_needs(
        ctx,
        walk,
        unit,
        wing,
        LOOP_INDENT,
        sinks,
        PhaseForm {
            edge_lanes: true,
            pointer_outputs: lanes.outputs,
            phase: run_index,
        },
    )?;
    needs.merge(&edge.needs);
    let (a, b) = (format!("hawk_lo{phase}"), format!("hawk_hi{phase}"));
    Ok([
        format!("{GROUP_INDENT}// {label}: the interior lanes, then the lanes at the edges"),
        format!("{GROUP_INDENT}const std::int64_t {a} = hawk_size < {before} ? hawk_size : {before};"),
        format!("{GROUP_INDENT}const std::int64_t {b} = hawk_size - {after} > {a} ? hawk_size - {after} : {a};"),
        format!("{GROUP_INDENT}for (std::int64_t hawk_rank = {a}; hawk_rank < {b}; ++hawk_rank) {{"),
        binding.clone(),
        interior.text,
        format!("{GROUP_INDENT}}}"),
        format!("{GROUP_INDENT}for (std::int64_t hawk_edge = 0; hawk_edge < {a} + (hawk_size - {b}); ++hawk_edge) {{"),
        format!("{LOOP_INDENT}const std::int64_t hawk_rank = hawk_edge < {a} ? hawk_edge : hawk_edge - {a} + {b};"),
        binding,
        edge.text,
        format!("{GROUP_INDENT}}}"),
    ]
    .join("\n"))
}

/// The group's body: the scratch arrays, then the loop over the groups of the call with one loop per phase inside.
pub fn group_body(ctx: RxCtxPtr, walk: u32, unit: &Unit, group: u32) -> Result<Rendered, Refusal> {
    let wing = WingView::of::<crate::Host>();
    let plan = Plan::read(ctx, unit, group, wing)?;
    // the group's own index, as each of the two group loops spells it: a count group's function is given its first lane
    let group_index = match &plan.lanes {
        Lanes::Count(n) => format!("(hawk_base / {n})"),
        Lanes::Axes(_) | Lanes::Key(_) => "hawk_g".to_string(),
    };
    let (mut scratch, mut slices) = (vec![], vec![]);
    let mut stack: Vec<(String, usize)> = vec![];
    for combine in &plan.combines {
        if combine.planed {
            slices.push(work_slice(
                combine.node,
                &combine.dtype,
                (combine.bound, &group_index),
            )?);
        } else {
            scratch.push(work_declare(combine.node, &combine.dtype, combine.bound)?);
            stack.push((
                format!("work array of node {}", combine.node),
                element_bytes(&combine.dtype) * combine.bound.max(0) as usize,
            ));
        }
    }
    for plane in &plan.scratch {
        if unit.planed_scratch.contains(&plane.name) {
            slices.extend(scratch_slice(
                &plane.name,
                &plane.dtype,
                &plane.shape,
                (plane.bound, &group_index),
            )?);
        } else {
            scratch.extend(scratch_declare(
                &plane.name,
                &plane.dtype,
                &plane.shape,
                plane.bound,
            )?);
            stack.push((
                format!("scratch {}", plane.name),
                element_bytes(&plane.dtype)
                    * plane.shape.iter().product::<usize>()
                    * plane.bound.max(0) as usize,
            ));
        }
    }
    let lane = lane_expression(&plan.lanes);
    let outputs = plan.pointer_outputs()?;
    let mut text: Vec<String> = vec![];
    for hoisted in &plan.hoisted {
        text.extend(
            lane_pointer_declarations(&hoisted.binding()?, hoisted.rank, hoisted.written)
                .into_iter()
                .map(|line| format!("    {line}")),
        );
    }
    let loop_lanes = LoopLanes {
        lane: &lane,
        outputs: &outputs,
        combines: &plan.combines,
    };
    let mut needs = Needs::default();
    needs.stack_arrays.extend(stack);
    let mut per_group: Vec<String> = vec![];
    for (run_index, run) in plan.runs.iter().enumerate() {
        per_group.push(chunk_text(
            ctx,
            walk,
            (unit, wing),
            &run.sinks,
            &loop_lanes,
            (&run.label, run.phase, run_index),
            &mut needs,
        )?);
    }
    match &plan.lanes {
        Lanes::Count(n) => {
            text.push(group_function_open());
            text.extend(scratch.iter().map(|line| format!("{GROUP_INDENT}{line}")));
            text.extend(slices.iter().map(|line| format!("{GROUP_INDENT}{line}")));
            text.extend(per_group);
            text.push("    };".to_string());
            text.extend(group_calls(*n));
        }
        Lanes::Axes(axes) => {
            text.extend(scratch.iter().map(|line| format!("    {line}")));
            text.push(
                "    for (std::int64_t hawk_g = base; hawk_g < base + count; ++hawk_g) {"
                    .to_string(),
            );
            text.extend(slices.iter().map(|line| format!("{GROUP_INDENT}{line}")));
            text.extend(axes_group_lines(axes, &plan.size));
            text.extend(per_group);
            text.push("    }".to_string());
        }
        Lanes::Key(_) => {
            text.extend(key_runs_declarations()?);
            text.extend(scratch.iter().map(|line| format!("    {line}")));
            text.push(
                "    for (std::int64_t hawk_g = base; hawk_g < base + count; ++hawk_g) {"
                    .to_string(),
            );
            text.extend(slices.iter().map(|line| format!("{GROUP_INDENT}{line}")));
            text.extend(key_run_lines());
            // what the phases hold for the whole key lives at the top of its iteration
            for array in &needs.key_arrays {
                text.extend(
                    array
                        .lines
                        .iter()
                        .map(|line| format!("{GROUP_INDENT}{line}")),
                );
                needs.stack_arrays.push((array.name.clone(), array.bytes));
            }
            text.extend(per_group);
            text.push("    }".to_string());
        }
    }
    Ok(Rendered {
        text: text.join("\n"),
        needs,
    })
}
