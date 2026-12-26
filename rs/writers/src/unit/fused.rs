//! A fused lane group: one kernel record holding several lanes, each with its own sinks and walk.
//! The body is the samples' bodies
//! in order, each in a scope of its own led by a `// sample <name>` comment, rendered by the same
//! renderer as a solo kernel.
use crate::body::frame::needs::{Needs, Rendered};
use crate::body::render_body_over_with_needs;
use crate::ir::refused;
use crate::unit::wing::WingView;
use aether_contract::refuse::{nib, Refusal};
use aether_contract::types::{Form, Unit};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The body of a fused group: per lane, the open comment, the lane's body rendered
/// over its own sinks and walk, and the close comment. A lane name given twice is refused, as the
/// old composer does.
pub fn fused_body(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    wing: WingView,
    indent: &str,
) -> Result<Rendered, Refusal> {
    let Form::Fused(lanes) = &unit.form else {
        return Err(nib("a fused group without lanes"));
    };
    if lanes.is_empty() {
        return Err(nib("a fused group with no lanes"));
    }
    let mut seen: Vec<&str> = vec![];
    let mut chunks: Vec<String> = vec![];
    let mut needs = Needs::default();
    for lane in lanes {
        let name = lane.name.as_str();
        if seen.contains(&name) {
            return Err(nib("a fused group with two lanes of one name"));
        }
        seen.push(name);
        let sinks = &lane.sinks;
        let lane_walk = safe::canonical_like(ctx, sinks, walk).map_err(refused)?;
        let inner = format!("{indent}    ");
        chunks.push(format!("{indent}{{  // lane {name}"));
        let lane_body = render_body_over_with_needs(ctx, lane_walk, unit, wing, &inner, sinks)?;
        needs.merge(&lane_body.needs);
        chunks.push(lane_body.text);
        chunks.push(format!("{indent}}}  // lane {name}"));
    }
    Ok(Rendered {
        text: chunks.join("\n"),
        needs,
    })
}
