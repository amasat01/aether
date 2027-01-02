//! The device body of a unit whose walk is a group of lanes: a block serves one group, and each phase is a loop over the group's
//! lanes strided over the block's threads, with a barrier between phases.
//!
//! The call's range is a range of GROUPS: block `b` is the group `base + b`, and the launch asks for the dynamic shared memory of
//! the scratch the unit keeps local, the sum of those arrays' bytes each rounded up to eight; a scratch the runtime holds
//! (`planed_scratch`) is the block's slice of a device plane instead. A phase reads scratch at its own place or at a
//! place moved from it by a whole number: the lanes of a phase that moves a place fold the index by the edge rule, since the
//! interior/edge cut of the host's loops would only split work the threads already share. A group-wide reduce or scan runs on the
//! block's first thread over the work array the phase's loop stored, between two barriers, with the same statements as the host's,
//! so both targets give the same bits.
use aether_contract::names::work_array;
use aether_contract::refuse::Refusal;
use aether_contract::types::Unit;
use aether_writers::body::frame::needs::{Needs, Rendered};
use aether_writers::body::{render_phase_with_needs, PhaseForm};
use aether_writers::spell::group::{
    key_runs_declarations, lane_pointer_declarations, scratch_array, scratch_slice, scratch_type,
    work_slice,
};
use aether_writers::unit::group::{
    axes_group_lines, key_run_lines, lane_binding, lane_expression, reach, Combine, Lanes, Plan,
    GROUP_INDENT,
};
use aether_writers::unit::wing::WingView;
use raptor_door::safe::RxCtxPtr;

/// The indent of the statements inside a phase loop: the lane's binding and the phase's body.
const LOOP_INDENT: &str = "            ";

/// One entry of the group's scratch that the block keeps in its shared memory: its arrays, one after another, `bound` elements
/// each.
struct Carved {
    /// The element type of the arrays.
    dtype: String,
    /// The names of the arrays: one per component of a scratch value, one for a work array.
    arrays: Vec<String>,
    /// The elements of each array: the lanes of the largest group.
    bound: i64,
}

/// The entries the block keeps in its shared memory: the local scratch planes, then the local work arrays of the reduces and
/// scans.
fn carved(plan: &Plan, unit: &Unit) -> Vec<Carved> {
    let scratch = plan
        .scratch
        .iter()
        .filter(|plane| !unit.planed_scratch.contains(&plane.name))
        .map(|plane| {
            let components: usize = plane.shape.iter().product();
            Carved {
                dtype: plane.dtype.clone(),
                arrays: (0..components)
                    .map(|k| scratch_array(&plane.name, (!plane.shape.is_empty()).then_some(k)))
                    .collect(),
                bound: plane.bound,
            }
        });
    let work = plan
        .combines
        .iter()
        .filter(|combine| !combine.planed)
        .map(|combine| Carved {
            dtype: combine.dtype.clone(),
            arrays: vec![work_array(combine.node)],
            bound: combine.bound,
        });
    scratch.chain(work).collect()
}

/// The lines that carve the arrays of `entries` out of the block's dynamic shared memory, one entry after another from offset zero,
/// each starting on an eight-byte boundary. Empty without entries.
fn carve(entries: &[Carved]) -> Result<Vec<String>, Refusal> {
    if entries.is_empty() {
        return Ok(vec![]);
    }
    let mut lines = vec!["    extern __shared__ __align__(8) char hawk_scratch[];".to_string()];
    let mut offset = "0".to_string();
    for (k, entry) in entries.iter().enumerate() {
        let element = scratch_type(&entry.dtype)?;
        let bytes = format!(
            "sizeof({element}) * {} * {}",
            entry.bound,
            entry.arrays.len()
        );
        lines.push(format!(
            "    constexpr std::size_t hawk_scratch_at{k} = {offset};"
        ));
        for (component, array) in entry.arrays.iter().enumerate() {
            lines.push(format!(
                "    {element}* const {array} = reinterpret_cast<{element}*>(hawk_scratch + hawk_scratch_at{k}) + {component} * {};",
                entry.bound
            ));
        }
        offset = format!("hawk_scratch_at{k} + (({bytes}) + 7) / 8 * 8");
    }
    Ok(lines)
}

/// The declarations of the arrays of the entries the runtime holds in planes: the block's slice of each.
fn slices(plan: &Plan, unit: &Unit) -> Result<Vec<String>, Refusal> {
    let mut lines = vec![];
    for plane in &plan.scratch {
        if unit.planed_scratch.contains(&plane.name) {
            lines.extend(scratch_slice(
                &plane.name,
                &plane.dtype,
                &plane.shape,
                (plane.bound, "hawk_g"),
            )?);
        }
    }
    for combine in plan.combines.iter().filter(|combine| combine.planed) {
        lines.push(work_slice(
            combine.node,
            &combine.dtype,
            (combine.bound, "hawk_g"),
        )?);
    }
    Ok(lines
        .into_iter()
        .map(|line| format!("    {line}"))
        .collect())
}

/// The statements after a loop that stored the operands of `ending`: once every thread has stored, the block's first thread
/// reduces or scans each work array in place, and once it has, every thread binds the values of the reduces.
fn combine_lines(ending: &[&Combine]) -> Result<Vec<String>, Refusal> {
    if ending.is_empty() {
        return Ok(vec![]);
    }
    let mut lines = vec![
        format!("{GROUP_INDENT}__syncthreads();"),
        format!("{GROUP_INDENT}if (threadIdx.x == 0) {{"),
    ];
    for combine in ending {
        lines.extend(
            combine
                .fold()?
                .into_iter()
                .map(|line| format!("{LOOP_INDENT}{line}")),
        );
    }
    lines.push(format!("{GROUP_INDENT}}}"));
    lines.push(format!("{GROUP_INDENT}__syncthreads();"));
    for combine in ending {
        lines.extend(
            combine
                .binding()?
                .map(|line| format!("{GROUP_INDENT}{line}")),
        );
    }
    Ok(lines)
}

/// The statements that set `hawk_base` (the lane of rank 0) and `hawk_size` for the group `hawk_g`.
fn group_lines(lanes: &Lanes, size: &str) -> Result<Vec<String>, Refusal> {
    Ok(match lanes {
        Lanes::Count(n) => vec![
            format!("{GROUP_INDENT}const std::int64_t hawk_base = hawk_g * {n};"),
            format!("{GROUP_INDENT}const std::int64_t hawk_size = nSamples - hawk_base < {n} ? nSamples - hawk_base : {n};"),
        ],
        Lanes::Axes(axes) => axes_group_lines(axes, size),
        Lanes::Key(max) => {
            let mut lines = key_run_lines();
            // the runtime refuses a run over the stated size; a replayed graph learns of it only after the replay, so the block
            // leaves such a group alone: its shared arrays hold no more lanes
            lines.extend(max.map(|max| format!("{GROUP_INDENT}if (hawk_size > {max}) return;")));
            lines
        }
    })
}

/// The body of the unit: the scratch, the block's group, and one strided loop per run with a barrier between runs.
pub fn group_body(ctx: RxCtxPtr, walk: u32, unit: &Unit, group: u32) -> Result<Rendered, Refusal> {
    let plan = Plan::read(ctx, unit, group, WingView::of::<crate::Device>())?;
    let outputs = plan.pointer_outputs()?;
    let lane = lane_expression(&plan.lanes);
    let mut text = carve(&carved(&plan, unit))?;
    for hoisted in &plan.hoisted {
        text.extend(
            lane_pointer_declarations(&hoisted.binding()?, hoisted.rank, hoisted.written)
                .into_iter()
                .map(|line| format!("    {line}")),
        );
    }
    if matches!(plan.lanes, Lanes::Key(_)) {
        text.extend(key_runs_declarations()?);
    }
    text.extend([
        "    const std::int64_t hawk_g = base + static_cast<std::int64_t>(blockIdx.x);".to_string(),
        "    if (hawk_g >= base + count) return;".to_string(),
    ]);
    text.extend(group_lines(&plan.lanes, &plan.size)?);
    text.extend(slices(&plan, unit)?);
    let mut needs = Needs::default();
    for (k, run) in plan.runs.iter().enumerate() {
        let (before, after) = reach(ctx, &run.sinks, &unit.name)?;
        let phase = render_phase_with_needs(
            ctx,
            walk,
            unit,
            WingView::of::<crate::Device>(),
            LOOP_INDENT,
            &run.sinks,
            PhaseForm {
                edge_lanes: before + after != 0,
                pointer_outputs: &outputs,
                phase: 0,
            },
        )?;
        needs.merge(&phase.needs);
        text.push(format!("{GROUP_INDENT}// {}", run.label));
        text.push(format!(
            "{GROUP_INDENT}for (std::int64_t hawk_rank = threadIdx.x; hawk_rank < hawk_size; hawk_rank += blockDim.x) {{"
        ));
        text.push(lane_binding(&lane));
        text.push(phase.text);
        text.push(format!("{GROUP_INDENT}}}"));
        let ending: Vec<&Combine> = plan
            .combines
            .iter()
            .filter(|combine| run.sinks.contains(&combine.node))
            .collect();
        text.extend(combine_lines(&ending)?);
        if k + 1 < plan.runs.len() {
            text.push(format!("{GROUP_INDENT}__syncthreads();"));
        }
    }
    Ok(Rendered {
        text: text.join("\n"),
        needs,
    })
}
