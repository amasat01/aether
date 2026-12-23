//! The cut of a loop for the lane interchange and the sample split, and the wing text for each.
pub mod cut;
pub mod model;
pub mod split;

use crate::unit::wing::WingView;
use raptor_door::safe::RxCtxPtr;

use crate::body::frame::needs::Needs;
use crate::body::render_cut;
use aether_contract::refuse::{fault, Refusal};
use aether_contract::types::Unit;

/// The body cut at the given top-level loops, which the host runs interchanged: `None` when a
/// value crossing a cut has no recorded type (the unit then keeps its plain body).
pub fn sample_segments(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    wing: WingView,
    indent: &str,
    cut: &[u32],
) -> Result<(cut::SampleSegments, Needs), Refusal> {
    let mut emitter = cut::CutEmitter::default();
    render_cut(ctx, walk, unit, wing, indent, cut, &mut emitter)?;
    emitter
        .done
        .ok_or_else(|| fault("the cut render did not finish"))
}

/// The body cut at its one loop for the sample split of a finishing kernel: `None` when the body is
/// not that shape.
pub fn sample_split(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &Unit,
    wing: WingView,
    indent: &str,
) -> Result<Option<(split::SampleSplit, Needs)>, Refusal> {
    let Some(lp) = split::candidate(ctx, walk)? else {
        return Ok(None);
    };
    let mut emitter = split::SplitEmitter::new(lp);
    render_cut(ctx, walk, unit, wing, indent, &[lp], &mut emitter)?;
    Ok(emitter.done)
}
