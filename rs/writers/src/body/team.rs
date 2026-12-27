//! Team nodes: reads, copies and stores of a team stage.
use super::{linalg, Frame, Out};
use crate::body::frame::needs::Need;
use crate::body::values::text_field;
use crate::body::Class;
use crate::ir::refused;
use aether_contract::names::binding_name;
use aether_contract::refuse::{nib, Refusal};
use raptor_door::safe;

/// A team node met in the walk: a read renders its value here; a store or copy is a sink, written
/// with the other sinks.
pub fn stmt(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    if f.node(p).class == Class::TeamRead {
        read(f, p)
    } else {
        Ok(Out::Bound)
    }
}

/// The offset of the sample's own slice of a scratch plane: `static_cast<std::size_t>(<index>) *
/// <size>`.
pub(super) fn slice_base(index: &str, size: usize) -> String {
    format!("static_cast<std::size_t>({index}) * {size}")
}

/// A vector or matrix a team stage left in the lane's own slice of its scratch plane. The slice is the row-major item itself, so
/// the value is read where it lies: a copy would take the stack of every thread the device holds, by the size of the matrix. A
/// value of at most `rolled_fold_min` elements is copied into a fresh item ahead of the line that uses it, as such a value is
/// kept in registers.
fn read(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let (plane_p, index_p) = (f.opp(p)[0], f.opp(p)[1]);
    let plane = binding_name(
        &text_field(f.ctx(), f.node(plane_p).h, "role")?,
        f.node(plane_p).rank(),
        &text_field(f.ctx(), f.node(plane_p).h, "name")?,
    )?;
    if f.node(p).rank() == 0 {
        return Err(nib("a team read of a scalar"));
    }
    // the slice index is the sample's own: no rule folds it, so a rule other than `unchecked` would be dropped silently
    if text_field(f.ctx(), f.node(p).h, "edge")? != "unchecked" {
        return Err(nib("a team read under an edge rule"));
    }
    let size = f.node(p).numel();
    let base = slice_base(f.text(index_p), size);
    if size > f.unit.build.form.rolled_fold_min as usize {
        refuse_stored(f, plane_p)?;
        let out = linalg::item_in_place(f, p, &format!("{plane}.data() + {base}"))?;
        f.set_text(p, out);
        return Ok(Out::Bound);
    }
    let out = linalg::fresh_item(f, p)?;
    f.emit(format!("for ({} hawk_lk = 0; hawk_lk < {size}; ++hawk_lk) {out}.data()[hawk_lk] = {plane}.data()[{base} + hawk_lk];", crate::spell::counter_type()));
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// Refuses a read in place of a scratch plane the same body stores into: the store would change the value under its readers.
fn refuse_stored(f: &Frame, plane: usize) -> Result<(), Refusal> {
    let name = text_field(f.ctx(), f.node(plane).h, "name")?;
    for &sink in f.sinks() {
        let stored = f.node(f.at(sink)?);
        if matches!(stored.class, Class::TeamStore | Class::TeamCopy)
            && text_field(f.ctx(), stored.h, "name")? == name
        {
            return Err(nib(format!(
                "a team read of the scratch plane '{name}', which the same stage stores into"
            )));
        }
    }
    Ok(())
}

/// How the operand of a store holds its elements, by what the value is, never by what its name looks like: a row of a plane
/// bound as its proxy is read through it (`.at`), every other value reaches the store as an `aether::Item` (a library result,
/// a held copy, an assembled vector, a team read, or a plane's row the line read ahead as the sample's item), whose elements
/// are `data()`.
#[derive(Clone, Copy)]
pub(super) enum Held {
    /// A row of a plane, read through its proxy.
    Proxy,
    /// An `aether::Item`, read through `data()`.
    Item,
}

/// Element `hawk_lk` (row-major) of a per-sample operand held as `how`; a value in a held plane is read where its layout puts
/// it.
pub(super) fn element(
    f: &Frame,
    held: &str,
    shape: &[usize],
    how: Held,
    at: &super::ops::Index,
) -> String {
    if let Some(element) = super::layout::held_element(f, held, at.flat()) {
        return element;
    }
    match (how, shape.len()) {
        (Held::Item, _) => format!("{held}.data()[{}]", at.flat()),
        (Held::Proxy, 1) => format!("{held}.at({})", at.flat()),
        (Held::Proxy, _) => format!("{held}.at({}, {})", at.row(), at.column()),
    }
}

/// A store of a value into the lane's own slice of a team stage's scratch plane. A scalar is one
/// assignment; a vector or
/// matrix is one loop over its elements, or (for a copy) a loop its team's threads share.
pub fn store(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    let (value_p, index_p) = (f.opp(p)[0], f.opp(p)[1]);
    let shape = f.node(value_p).ty.shape.clone();
    let (value, index) = (f.text(value_p).clone(), f.text(index_p).clone());
    let h = f.node(p).h;
    if shape.is_empty() {
        return write_scalar(f, h, &value, &index);
    }
    let copy = f.node(p).class == Class::TeamCopy;
    // a value the plan computes at its reader's index, or writes straight into this plane, is spelt in the loop
    if super::ops::is_spelt_by_store(f, value_p)? {
        return write(f, h, (&index, &shape, copy), |f, at| {
            super::ops::element_value(f, value_p, at)
        });
    }
    let held = linalg::operand(f, value_p, &value)?;
    // a leaf the line read ahead as the sample's item is an item, whose elements are `data()`; any other leaf is its proxy
    let how = if matches!(f.node(value_p).class, Class::Leaf | Class::At)
        && !linalg::declared_as_item(f, &held)
    {
        Held::Proxy
    } else {
        Held::Item
    };
    write(f, h, (&index, &shape, copy), |f, at| {
        Ok(element(f, &held, &shape, how, at))
    })
}

/// A log store inside a loop body, whose operands have no place of their own in the walk and are
/// rendered by handle: a scalar value into the slot its index names. A value of rank > 0 is refused
/// by name.
pub fn store_in_loop(f: &mut Frame, h: u32) -> Result<(), Refusal> {
    let operands = safe::operands(f.ctx(), h).map_err(refused)?;
    if !crate::body::ty_of(f.ctx(), operands[0])?.shape.is_empty() {
        return Err(nib("a log store of a rank > 0 value inside a loop body"));
    }
    let (value, index) = (f.arg(operands[0])?, f.arg(operands[1])?);
    write_scalar(f, h, &value, &index)
}

/// The plane the store at the node `h` writes.
fn target_of(f: &Frame, h: u32) -> Result<String, Refusal> {
    binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )
}

/// The statement of a store of the scalar `value` into the sample's own slice (`index`) of the scratch plane the node `h` names.
fn write_scalar(f: &mut Frame, h: u32, value: &str, index: &str) -> Result<(), Refusal> {
    let target = target_of(f, h)?;
    let base = slice_base(index, 1);
    f.emit(format!("{target}.data()[{base}] = {value};"));
    Ok(())
}

/// The loop of a store of a vector or matrix of `shape` into the sample's own slice (`index`) of the scratch plane the node `h`
/// names, `element` the text of each element it writes. A copy is a loop the team's threads share, over the flat index; any
/// other is one loop over the flat index or over rows and columns, as the element texts ask.
fn write(
    f: &mut Frame,
    h: u32,
    (index, shape, copy): (&str, &[usize], bool),
    element: impl FnOnce(&mut Frame, &super::ops::Index) -> Result<String, Refusal>,
) -> Result<(), Refusal> {
    let target = target_of(f, h)?;
    let size: usize = shape.iter().product();
    let base = slice_base(index, size);
    if !copy {
        return super::ops::emit_element_loop(f, shape, false, |f, at| {
            Ok(format!(
                "{target}.data()[{base} + hawk_lk] = {};",
                element(f, at)?
            ))
        });
    }
    let at = super::ops::Index::flat_of("hawk_lk", shape.last().copied().unwrap_or(1));
    let assign = format!("{target}.data()[{base} + hawk_lk] = {};", element(f, &at)?);
    f.need(Need::Linalg);
    f.need(Need::Team);
    f.emit(format!("{{ const aether::linalg::team::Team hawk_tm = aether::linalg::team::Team::here(); for ({} hawk_lk = hawk_tm.rank(); hawk_lk < {size}; hawk_lk += hawk_tm.size()) {assign} }}", crate::spell::counter_type()));
    Ok(())
}
