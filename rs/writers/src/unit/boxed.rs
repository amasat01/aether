//! The body of a thread-box unit: the plain body for a launch of fewer rows than the box holds, and
//! the boxed body (the
//! sinks copied once per lane of the box), joined in one frame that picks between them at run time.
use crate::body::frame::needs::Rendered;
use crate::body::{is_held_plane, kind_of, render_body_over_with_needs, Class, OpKind};
use crate::ir::analysis as an;
use crate::ir::refused;
use crate::unit::wing::WingView;
use aether_contract::refuse::{nib, Refusal};
use aether_contract::types::Unit;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The box of a unit: (lanes per thread, stride, sample axis).
fn box_record(unit: &Unit) -> Option<(usize, i64, usize)> {
    let record = unit.thread_box.as_ref()?;
    Some((
        record.t as usize,
        record.stride,
        record.axis.unwrap_or(0) as usize,
    ))
}

/// The two bodies of a boxed unit joined by the `nSamples` test, or `None` when the unit has no
/// box. A box whose sinks
/// the analysis cannot copy is refused by name.
pub fn boxed_body(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    wing: WingView,
) -> Result<Option<Rendered>, Refusal> {
    let Some((lanes, stride, axis)) = box_record(unit) else {
        return Ok(None);
    };
    let sinks = unit.sinks.clone();
    let copies = an::boxed_sinks(ctx, &sinks, axis, lanes, stride)
        .map_err(|why| nib(format!("a boxed unit ({why})")))?;
    let plain = render_body_over_with_needs(ctx, walk, unit, wing, &" ".repeat(16), &sinks)?;
    let boxed_walk = safe::canonical_like(ctx, &copies, walk).map_err(refused)?;
    let boxed = render_body_over_with_needs(ctx, boxed_walk, unit, wing, &" ".repeat(12), &copies)?;
    let mut needs = plain.needs.clone();
    needs.merge(&boxed.needs);
    let shifted_tail = !holds(ctx, walk)?;
    Ok(Some(Rendered {
        text: frame(
            (lanes as i64, stride, shifted_tail),
            &plain.text,
            &boxed.text,
        ),
        needs,
    }))
}

/// Whether the unit holds a value in a held plane: a `resident` op under its sinks places one there.
pub(crate) fn holds(ctx: RxCtxPtr, walk: u32) -> Result<bool, Refusal> {
    let nodes = an::loops_flat(ctx, &safe::walk_order(ctx, walk).map_err(refused)?)?;
    for node in nodes {
        let class = Class::of(ctx, node)?;
        if kind_of(ctx, node, &class)? == Some(OpKind::Resident) {
            let operands = safe::operands(ctx, node).map_err(refused)?;
            if operands.len() > 1 && is_held_plane(ctx, operands[1])? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The frame that runs the boxed body over a thread's box, or, for fewer rows than the box holds, the plain body over each
/// sample the thread owns in turn. A thread whose last sample lies past the samples runs the box shifted back to end at the
/// last sample when `shifted_tail` holds; a unit that holds values runs the plain body over its own samples instead, so that
/// no sample, and no slice of a held plane, is written by two threads.
fn frame((lanes, stride, shifted_tail): (i64, i64, bool), plain: &str, boxed: &str) -> String {
    let bind = |pad: &str| {
        format!("const aether::SampleIndex i =\n{pad}    aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n{pad}(void)hawk_i;\n{pad}(void)nSamples;")
    };
    let (pad8, pad12, pad16) = (" ".repeat(8), " ".repeat(12), " ".repeat(16));
    let own = "hawk_box_own";
    let each_own_sample = [
        format!("{pad12}for (long long hawk_k = 0; hawk_k < {lanes}; ++hawk_k) {{"),
        format!("{pad16}const long long hawk_i = {own} + hawk_k * {stride};"),
        format!("{pad16}if (hawk_i >= nSamples) break;"),
        format!("{pad16}{}", bind(&pad16)),
        plain.to_string(),
        format!("{pad12}}}"),
    ]
    .join("\n");
    let mut text = vec![
        format!("{pad8}if (nSamples < {}) {{", lanes * stride),
        each_own_sample.clone(),
    ];
    if shifted_tail {
        text.extend([
            format!("{pad8}}} else {{"),
            format!(
                "{pad12}const long long hawk_i = {own} + {} < nSamples",
                (lanes - 1) * stride
            ),
            format!(
                "{pad12}    ? {own} : nSamples - {} + {own} % {stride};",
                lanes * stride
            ),
        ]);
    } else {
        text.extend([
            format!(
                "{pad8}}} else if ({own} + {} < nSamples) {{",
                (lanes - 1) * stride
            ),
            format!("{pad12}const long long hawk_i = {own};"),
        ]);
    }
    text.extend([format!("{pad12}{}", bind(&pad12)), boxed.to_string()]);
    if !shifted_tail {
        text.extend([format!("{pad8}}} else {{"), each_own_sample]);
    }
    text.push(format!("{pad8}}}"));
    text.join("\n")
}
