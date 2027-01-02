//! The interpolated read of a one-axis lookup plane, found again in the IR.
//!
//! The IR holds a read at a real coordinate already written as `At` reads and arithmetic (the
//! expansion the IR core makes of its sample node), so the author spelling `table.sample(x, ...)`
//! is recognised by the shape that expansion has. Every part of the shape is stated below and the
//! nodes are compared by identity, which the IR core's deduplication makes exact: anything that
//! is not the expansion exactly is written as the reads and arithmetic it is.
use super::graph::Graph;
use crate::ir::refused;
use crate::kind::OpKind;
use aether_contract::refuse::Refusal;
use raptor_door::safe;

/// A read at a real coordinate: the plane, the coordinate, the filter and the edge rule.
pub(super) struct Sampled {
    /// The leaf of the lookup plane.
    pub plane: u32,
    /// The real coordinate, in index units.
    pub coordinate: u32,
    /// `nearest` or `linear`.
    pub filter: &'static str,
    /// `clamp`, `wrap` or `zero`.
    pub edge: String,
}

/// The sampled read `node` is the expansion of, when it is one.
pub(super) fn recognize(g: &Graph, node: u32) -> Result<Option<Sampled>, Refusal> {
    match g.class(node)? {
        "At" => nearest(g, node),
        "Op" if OpKind::of(g.ctx, node)? == OpKind::Add => linear(g, node),
        _ => Ok(None),
    }
}

/// The operands of `node` when it is an operation of kind `kind`.
fn operands_of(g: &Graph, node: u32, kind: OpKind) -> Result<Option<Vec<u32>>, Refusal> {
    if OpKind::of_op(g.ctx, node)? != Some(kind) {
        return Ok(None);
    }
    Ok(Some(g.operands(node)?))
}

/// The edge rule of an `At` of a lookup plane that a sampled read has: its plane and rule.
fn lookup_edge(g: &Graph, at: u32) -> Result<Option<(u32, String)>, Refusal> {
    let operands = g.operands(at)?;
    let edge = g.text(at, "edge")?;
    let is_table = g.class(operands[0])? == "Leaf" && operands.len() == 2;
    Ok(
        (is_table && matches!(edge.as_str(), "clamp" | "wrap" | "zero"))
            .then(|| (operands[0], edge)),
    )
}

/// Whether `node` is the number `value`, an integer or a real constant.
fn is_number(g: &Graph, node: u32, value: f64) -> Result<bool, Refusal> {
    if g.class(node)? != "Const" {
        return Ok(false);
    }
    Ok(
        match safe::field_scalar(g.ctx, node, "literal").map_err(refused)? {
            safe::Scalar::Int(v) => v as f64 == value,
            safe::Scalar::Real(v) => v == value,
            _ => false,
        },
    )
}

/// `whole(floor(x))`: the whole index an expansion reads at, with the node of `x` and of the floor.
fn whole_floor(g: &Graph, index: u32) -> Result<Option<(u32, u32)>, Refusal> {
    let Some(cast) = operands_of(g, index, OpKind::Cast)? else {
        return Ok(None);
    };
    let Some(floor) = operands_of(g, cast[0], OpKind::Floor)? else {
        return Ok(None);
    };
    Ok(Some((floor[0], cast[0])))
}

/// `At(plane, whole(floor(x + 0.5)))`: the nearest element.
fn nearest(g: &Graph, at: u32) -> Result<Option<Sampled>, Refusal> {
    let Some((plane, edge)) = lookup_edge(g, at)? else {
        return Ok(None);
    };
    let index = g.operands(at)?[1];
    let Some((shifted, _)) = whole_floor(g, index)? else {
        return Ok(None);
    };
    let Some(sum) = operands_of(g, shifted, OpKind::Add)? else {
        return Ok(None);
    };
    Ok(is_number(g, sum[1], 0.5)?.then(|| Sampled {
        plane,
        coordinate: sum[0],
        filter: "nearest",
        edge,
    }))
}

/// `(1 - w) * At(plane, i) + w * At(plane, i + 1)` with `i = whole(floor(x))` and `w = x - floor(x)`.
fn linear(g: &Graph, total: u32) -> Result<Option<Sampled>, Refusal> {
    let terms = g.operands(total)?;
    let (Some(first), Some(second)) = (
        operands_of(g, terms[0], OpKind::Mul)?,
        operands_of(g, terms[1], OpKind::Mul)?,
    ) else {
        return Ok(None);
    };
    let (complement, low_read, weight, high_read) = (first[0], first[1], second[0], second[1]);
    if g.class(low_read)? != "At" || g.class(high_read)? != "At" {
        return Ok(None);
    }
    let Some((plane, edge)) = lookup_edge(g, low_read)? else {
        return Ok(None);
    };
    let (low, high) = (g.operands(low_read)?[1], g.operands(high_read)?[1]);
    let same_site = g.operands(high_read)?[0] == plane && g.text(high_read, "edge")? == edge;
    let Some((coordinate, floor)) = whole_floor(g, low)? else {
        return Ok(None);
    };
    let Some(step) = operands_of(g, high, OpKind::Add)? else {
        return Ok(None);
    };
    let Some(fraction) = operands_of(g, weight, OpKind::Sub)? else {
        return Ok(None);
    };
    let Some(rest) = operands_of(g, complement, OpKind::Sub)? else {
        return Ok(None);
    };
    let shape = same_site
        && step[0] == low
        && is_number(g, step[1], 1.0)?
        && fraction == [coordinate, floor]
        && rest[1] == weight
        && is_number(g, rest[0], 1.0)?;
    Ok(shape.then_some(Sampled {
        plane,
        coordinate,
        filter: "linear",
        edge,
    }))
}
