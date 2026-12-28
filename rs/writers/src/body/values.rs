//! Values that are read, not computed: leaves, indexed reads, literals, plane extents, the sample
//! index and selects.
use super::frame::needs::Need;
use super::{Frame, Out};
use crate::body::{kind_of, Class, OpKind};
use crate::ir::refused;
use crate::spell::{self};
use aether_contract::refuse::{nib, Refusal};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// A leaf: a plane or scalar read from the kernel's arguments, bound whole or as its `[i]` proxy.
pub fn leaf(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let h = f.node(p).h;
    let (role, name) = (
        text_field(f.ctx(), h, "role")?,
        text_field(f.ctx(), h, "name")?,
    );
    if crate::ir::analysis::is_scratch(f.ctx(), h)? {
        // the plane a placement writes: its lane proxy, or no text at all where the walk is not
        // placed
        if f.placed {
            return super::placed::plane_leaf(f, p);
        }
        f.set_text(p, String::new());
        return Ok(Out::Bound);
    }
    let (rank, numel, dtype) = (
        f.node(p).rank(),
        f.node(p).numel(),
        f.node(p).ty.dtype.clone(),
    );
    // a leaf only read element by element (static component reads) is bound as the `[i]` proxy, not
    // copied whole: a mutable
    // plane of rank 1 always, any other beyond the width threshold
    let uses = reader_kinds(f, p)?;
    let only_components = !uses.is_empty()
        && uses.iter().all(|(kind, slot, _)| {
            *slot == 0 && matches!(kind, Some(OpKind::Component | OpKind::ComponentAt))
        });
    // a read-only row read at a runtime index is served by the plane's own view, at any width
    let runtime = only_components
        && role == "plane_in"
        && rank == 1
        && uses
            .iter()
            .any(|(kind, _, _)| *kind == Some(OpKind::ComponentAt));
    // a plane a library call or a team store reads is bound as its proxy too
    let in_place = role != "mutable" || super::stores::rtstore::served_in_place(f, &name)?;
    // a mutable plane past the fold threshold is read where it lies too, when every store into it comes after its reads
    let wide_mutable = in_place && super::ops::rolls(f, p);
    let proxy = rank > 0
        && !matches!(role.as_str(), "uniform" | "nsamples")
        && (role != "mutable" || wide_mutable)
        && super::linalg::leaf_is_proxy(f, p);
    let lazy = proxy
        || rank > 0
            && only_components
            && match role.as_str() {
                "uniform" | "nsamples" => false,
                "mutable" => rank == 1 && in_place,
                _ => numel > f.unit.build.form.lazy_leaf_width as usize || runtime,
            };
    f.set_lazy(p, lazy);
    let text = if lazy {
        format!(
            "{}[i]",
            aether_contract::names::binding_name(&role, rank, &name)?
        )
    } else if rank > 0 {
        if f.group_phase && is_lane_pointer_plane(f, h, &role)? {
            spell::group::lane_row(
                &aether_contract::names::binding_name(&role, rank, &name)?,
                (&dtype, &f.node(p).ty.shape),
            )?
        } else {
            spell::row_leaf(&role, rank, &name)?
        }
    } else if f.group_phase && is_lane_pointer_plane(f, h, &role)? {
        format!(
            "{}[hawk_i]",
            spell::group::lane_pointer(&aether_contract::names::binding_name(&role, 0, &name)?)
        )
    } else {
        spell::leaf(&role, &name, 0, &dtype)?
    };
    Ok(Out::Value(text, Some(role)))
}

/// Whether a leaf is read through a hoisted pointer in a group phase: an input plane without named axes (see
/// `unit::group::input_planes`, which declares the pointers by the same rule).
pub(crate) fn is_lane_pointer_plane(f: &Frame, leaf: u32, role: &str) -> Result<bool, Refusal> {
    Ok(role == "plane_in" && !has_axes(f, leaf)?)
}

/// An indexed read of a leaf at another sample or cell, spelled by the leaf's role.
pub fn at(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let n = &f.node(p);
    let (leaf_p, ops_n, rank) = (f.opp(p)[0], n.ops.len(), n.rank());
    let leaf_h = f.node(leaf_p).h;
    if f.node(leaf_p).class == Class::Scratch {
        return super::scratch::read(f, p);
    }
    if ops_n == 2
        && f.node(f.opp(p)[1]).class == Class::RoleConst
        && text_field(f.ctx(), f.node(f.opp(p)[1]).h, "label")? == "param_cell"
    {
        let cell = spell::param_cell(
            &text_field(f.ctx(), leaf_h, "role")?,
            &text_field(f.ctx(), leaf_h, "name")?,
        )?;
        f.set_text(p, cell);
        return Ok(Out::Bound);
    }
    if f.node(leaf_p).class != Class::Leaf || ops_n < 2 {
        return Err(nib("an indexed read of a non-leaf"));
    }
    let role = text_field(f.ctx(), leaf_h, "role")?;
    let indices: Vec<String> = f.opp(p)[1..].iter().map(|&q| f.text(q).clone()).collect();
    let text = spell::at(
        &role,
        &text_field(f.ctx(), leaf_h, "name")?,
        &indices,
        &text_field(f.ctx(), f.node(p).h, "edge")?,
        (&f.node(p).ty.dtype, &f.node(p).ty.shape),
        has_axes(f, leaf_h)?,
    )?;
    if text.contains("aether::edge::") {
        f.need(Need::Edge);
    }
    if text.contains("hawk_abi::view_item<") {
        f.need(Need::ViewItem);
    }
    // a plane read at another sample that only library calls read is their per-sample operand as it
    // is, not a copy of the row
    if rank > 0
        && !matches!(role.as_str(), "lookup" | "wide_in")
        && super::linalg::leaf_is_proxy(f, p)
    {
        f.set_lazy(p, true);
        return Ok(Out::Value(
            text.trim_end_matches(".get()").to_string(),
            None,
        ));
    }
    Ok(Out::Value(text, None))
}

/// Whether a plane leaf declares axes (a plane without them has one runtime axis).
fn has_axes(f: &Frame, leaf: u32) -> Result<bool, Refusal> {
    Ok(safe::axes_declared(f.ctx(), leaf).map_err(refused)? > 0)
}

/// The extent of one axis of a plane.
pub fn axis_extent(f: &Frame, p: usize) -> Result<Out, Refusal> {
    let leaf = f.node(f.opp(p)[0]).h;
    let axis = safe::field_int(f.ctx(), f.node(p).h, "axis")
        .map_err(refused)?
        .unwrap_or(0);
    Ok(Out::Value(
        spell::axis_extent(
            &text_field(f.ctx(), leaf, "role")?,
            f.node(f.opp(p)[0]).rank(),
            &text_field(f.ctx(), leaf, "name")?,
            axis,
            has_axes(f, leaf)?,
            &f.node(p).ty.dtype,
        )?,
        None,
    ))
}

/// The launch position of the sample: `hawk_t` under an index map of lanes, else the lane's own
/// index.
pub fn sample_position(f: &Frame, p: usize) -> Result<Out, Refusal> {
    Ok(Out::Value(
        format!(
            "static_cast<{}>({})",
            spell::index_integer(&f.node(p).ty.dtype)?,
            if f.unit.kind.samples {
                "hawk_t"
            } else {
                "hawk_i"
            }
        ),
        None,
    ))
}

/// The index of the sample.
pub fn sample_index(f: &Frame, p: usize) -> Result<Out, Refusal> {
    Ok(Out::Value(spell::sample_index(&f.node(p).ty.dtype)?, None))
}

/// The value of a rank-0 real constant at `p`, else none.
pub(crate) fn real_value(f: &Frame, p: usize) -> Option<f64> {
    let n = f.node(p);
    if n.class != Class::Const || n.rank() != 0 || !matches!(n.ty.dtype.as_str(), "f64" | "f32") {
        return None;
    }
    match literal_of(f.ctx(), n.h).ok()? {
        safe::Scalar::Real(v) => Some(v),
        safe::Scalar::Int(v) => Some(v as f64),
        _ => None,
    }
}

/// A constant, spelled for its type and rank.
pub fn constant(f: &Frame, p: usize) -> Result<Out, Refusal> {
    let n = &f.node(p);
    if f.banded() && matches!(n.ty.dtype.as_str(), "f64" | "f32") {
        return match real_value(f, p) {
            Some(v) if n.rank() == 0 => spell::band_literal(v).map(|t| Out::Value(t, None)),
            _ => Err(nib("a banded literal")),
        };
    }
    Ok(Out::Value(
        spell::constant(&n.ty.dtype, n.rank(), &held_of(&literal_of(f.ctx(), n.h)?))?,
        None,
    ))
}

/// A select between two values: a conditional expression when both wings may run freely, else the
/// library's select.
pub fn select(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    if let Some(out) = super::guarded::select_store(f, p)? {
        return Ok(out);
    }
    if let Some(out) = super::ops::element_loop(f, p)? {
        return Ok(out);
    }
    let (o1, o2) = (f.node(p).ops[1], f.node(p).ops[2]);
    let host = f.unit.build.blend && evaluates_freely(f, o1, o2)?;
    let mut args = vec![];
    for q in f.opp(p).to_vec() {
        let text = f.text(q).clone();
        args.push(f.held_operand(q, text));
    }
    let (cond_rank, dtype, shape) = (
        f.node(f.opp(p)[0]).rank(),
        f.node(p).ty.dtype.clone(),
        f.node(p).ty.shape.clone(),
    );
    let bytes = shape.iter().product::<usize>() * crate::spell::group::element_bytes(&dtype);
    let mut used = vec![];
    let text = spell::select(
        &mut used,
        host,
        cond_rank,
        &dtype,
        &shape,
        &args,
        &mut |t| f.hoist_sized(t, bytes),
    )?;
    f.hold_needs(p, &used);
    Ok(Out::Value(text, None))
}

/// Whether both wings may run whatever the condition says: no computed-index read, tape, loop or
/// run-time component index below them.
fn evaluates_freely(f: &Frame, a: u32, b: u32) -> Result<bool, Refusal> {
    let (mut stack, mut seen) = (vec![a, b], vec![]);
    while let Some(h) = stack.pop() {
        if seen.contains(&h) {
            continue;
        }
        seen.push(h);
        let class = Class::of(f.ctx(), h)?;
        if matches!(
            class,
            Class::At
                | Class::TeamRead
                | Class::TapeRead
                | Class::TapeWrite
                | Class::Loop
                | Class::Dispatch
        ) {
            return Ok(false);
        }
        if matches!(
            kind_of(f.ctx(), h, &class)?,
            Some(OpKind::ComponentAt | OpKind::SetComponentAt | OpKind::AddAt)
        ) {
            return Ok(false);
        }
        stack.extend(safe::operands(f.ctx(), h).map_err(refused)?);
    }
    Ok(true)
}

/// How a leaf is read: (op kind, none for another class; operand index) of each reader. A loop reads its carried
/// initial values itself; what
/// its body takes from outside is read by the body's own nodes, nested loops included.
pub(super) fn reader_kinds(
    f: &Frame,
    p: usize,
) -> Result<Vec<(Option<OpKind>, usize, u32)>, Refusal> {
    let leaf = f.node(p).h;
    let mut uses = vec![];
    let mut loops: Vec<u32> = vec![];
    for &(user, slot) in f.users(p) {
        let node = &f.node(user);
        if node.class == Class::Loop {
            if slot
                < safe::field_nodes(f.ctx(), node.h, "carries")
                    .map_err(refused)?
                    .unwrap_or_default()
                    .len()
            {
                uses.push((None, slot, node.h))
            }
            loops.push(node.h);
        } else {
            uses.push((node.kind, slot, node.h))
        }
    }
    while let Some(lp) = loops.pop() {
        for h in safe::body_nodes(f.ctx(), lp).map_err(refused)? {
            let class = Class::of(f.ctx(), h)?;
            let kind = kind_of(f.ctx(), h, &class)?;
            if class == Class::Loop {
                let carries = safe::field_nodes(f.ctx(), h, "carries")
                    .map_err(refused)?
                    .unwrap_or_default()
                    .len();
                for (slot, o) in safe::operands(f.ctx(), h)
                    .map_err(refused)?
                    .into_iter()
                    .enumerate()
                {
                    if o == leaf && slot < carries {
                        uses.push((kind, slot, h))
                    }
                }
                loops.push(h);
                continue;
            }
            for (slot, o) in safe::operands(f.ctx(), h)
                .map_err(refused)?
                .into_iter()
                .enumerate()
            {
                if o == leaf {
                    uses.push((kind, slot, h))
                }
            }
        }
    }
    Ok(uses)
}

/// The scalar a node's `literal` field holds (a number, a flag, a tuple of integers or nothing).
pub(crate) fn literal_of(ctx: RxCtxPtr, h: u32) -> Result<safe::Scalar, Refusal> {
    safe::field_scalar(ctx, h, "literal").map_err(refused)
}

/// The value of a constant as the spelling takes it: a number, a flag, or the kind of anything
/// else.
pub(super) fn held_of(scalar: &safe::Scalar) -> spell::Held<'_> {
    match scalar {
        safe::Scalar::Int(v) => spell::Held::Int(*v),
        safe::Scalar::Real(v) => spell::Held::Real(*v),
        safe::Scalar::Flag(v) => spell::Held::Flag(*v),
        other => spell::Held::Other(other.kind_name()),
    }
}

/// The static index a `component` node reads: the integers of its `literal` field. A literal that
/// is not integers is not in this build.
pub fn component_index(ctx: RxCtxPtr, h: u32) -> Result<Vec<i64>, Refusal> {
    match literal_of(ctx, h)? {
        safe::Scalar::Ints(index) => Ok(index),
        safe::Scalar::Int(v) => Ok(vec![v]),
        other => Err(nib(format!("component index of {}", other.kind_name()))),
    }
}

/// A node's text field (a kind, role, name, label or the like) without quotes, read through the
/// typed reader; a field that
/// holds nothing reads as the empty text.
pub(crate) fn text_field(ctx: RxCtxPtr, h: u32, name: &str) -> Result<String, Refusal> {
    Ok(crate::ir::spelled_text(ctx, h, name)?.unwrap_or_default())
}
