//! A product read only by a per-sample select against a constant, whose select is stored whole into an output: the held plan gives
//! both no plane (`Lives::SelectStore`). The product is written at its select: when the condition picks it, the product's own call
//! with the store's slice for its destination; otherwise the constant, element by element, in the store's element type. The select's
//! text is then the slice, so the store writes nothing more. The writer reads the class and the guard; it tests nothing of the shape.
use super::values::text_field;
use super::{Class, Frame, Name, NameKind, Out};
use crate::ir::analysis::{held_guard, Lives};
use crate::kind::OpKind;
use aether_contract::names::binding_name;
use aether_contract::refuse::{nib, Refusal};

/// Whether the node at `p` is a product written at its select, so nothing is written at its own place.
pub(super) fn is_deferred(f: &Frame, p: usize) -> Result<bool, Refusal> {
    Ok(matches!(f.node(p).kind, Some(OpKind::Mm | OpKind::Mv))
        && super::ops::lives(f, p)? == Lives::SelectStore)
}

/// Whether the node at `p` is the splat of a constant whose readers are all selects the plan gave to a guarded store: each writes
/// the constant itself, so the splat is never declared.
pub(super) fn is_spent_splat(f: &Frame, p: usize) -> Result<bool, Refusal> {
    if f.node(p).kind != Some(OpKind::Splat) || f.users(p).len() != f.fanout(p) {
        return Ok(false);
    }
    for &(u, _) in f.users(p) {
        if f.node(u).class != Class::Select || super::ops::lives(f, u)? != Lives::SelectStore {
            return Ok(false);
        }
    }
    Ok(!f.users(p).is_empty())
}

/// The text of the slice the store of the guarded value writes: `target[i]`.
fn slice(f: &Frame, store: u32) -> Result<String, Refusal> {
    let target = binding_name(
        &text_field(f.ctx(), store, "role")?,
        0,
        &text_field(f.ctx(), store, "name")?,
    )?;
    Ok(format!("{target}[i]"))
}

/// The name the guarded product's destination is declared as, declared once ahead of the select's branches: the store's slice.
pub(super) fn destination(f: &mut Frame, p: usize) -> Result<String, Refusal> {
    let name = format!("hawk_gd{p}");
    if f.buf.decls.iter().any(|d| d.name.text == name) {
        return Ok(name);
    }
    let guard = held_guard(f.ctx(), f.sinks(), &f.held_stage(), f.node(p).h)?;
    let value = slice(f, guard.store)?;
    // the declaration reads the plane and the sample index alone: the names the value's own line reads stay pending for it
    let pending = f.table.take_reads();
    f.declare_var(
        Name::new(name.clone(), NameKind::LeafView),
        "auto".into(),
        Some(&value),
    );
    for read in pending {
        f.table.add_read(&read)
    }
    Ok(name)
}

/// The text of a select the plan gave to a guarded store, or none when it has another class.
pub(super) fn select_store(f: &mut Frame, s: usize) -> Result<Option<Out>, Refusal> {
    if super::ops::lives(f, s)? != Lives::SelectStore {
        return Ok(None);
    }
    let guard = held_guard(f.ctx(), f.sinks(), &f.held_stage(), f.node(s).h)?;
    let (cond, first, second) = (f.opp(s)[0], f.opp(s)[1], f.opp(s)[2]);
    let (product, constant, picked) = match guard.arm {
        1 => (first, second, "if ("),
        _ => (second, first, "if (!"),
    };
    let ty = f.node(s).ty.clone();
    if ty.shape.len() != 2 {
        return Err(nib("a guarded store of a value that is not a matrix"));
    }
    let value = if f.node(constant).kind == Some(OpKind::Splat) {
        f.text(f.opp(constant)[0]).clone()
    } else {
        f.text(constant).clone()
    };
    let element = crate::spell::element_type(&ty.dtype)?;
    let dest = destination(f, product)?;
    let condition = f.text(cond).clone();
    f.emit(format!("{picked}({condition})) {{"));
    let outer = f.buf.indent.clone();
    f.buf.indent.push_str("    ");
    let written = super::ops::op_written(f, product)?;
    if let Out::Value(text, _) = written {
        f.need(super::frame::needs::Need::Rt);
        f.emit(format!("aether::rt::store({dest}, {text});"));
    }
    f.buf.indent = outer.clone();
    f.emit("} else {".into());
    f.buf.indent.push_str("    ");
    let (rows, columns) = (ty.shape[0], ty.shape[1]);
    // the constant is an element loop like any other: the one predicate says whether it rolls
    if super::ops::rolls(f, s) {
        f.emit(format!(
            "for ({} hawk_gk = 0; hawk_gk < {}; ++hawk_gk) {dest}.at(hawk_gk / {columns}, hawk_gk % {columns}) = static_cast<{element}>({value});",
            crate::spell::counter_type(),
            rows * columns
        ));
    } else {
        for k in 0..rows * columns {
            f.emit(format!(
                "{dest}.at({}, {}) = static_cast<{element}>({value});",
                k / columns,
                k % columns
            ));
        }
    }
    f.buf.indent = outer;
    f.emit("}".into());
    f.set_text(s, slice(f, guard.store)?);
    Ok(Some(Out::Bound))
}
