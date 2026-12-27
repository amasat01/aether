//! Linear algebra: factorisations, solves and field reads through aether::linalg.
use super::{Frame, NameKind, Out};
use crate::body::frame::needs::Need;
use crate::body::values::{literal_of, text_field};
use crate::body::{Class, OpKind};
use aether_contract::names::binding_name;
use aether_contract::refuse::{nib, Refusal};
use raptor_door::safe;
use safe::Scalar;

/// The op kinds that are written through the library.
pub fn is_factor_kind(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Lu
            | OpKind::Chol
            | OpKind::Eigh
            | OpKind::CholFrom
            | OpKind::Qr
            | OpKind::LuSolve
            | OpKind::LuSolveT
            | OpKind::ChoSolve
            | OpKind::TriLower
            | OpKind::TriUpperT
            | OpKind::CholFactor
            | OpKind::EighW
            | OpKind::EighV
            | OpKind::LuDet
    ) || is_info_kind(kind)
}

/// The kinds whose value is an item of its own shape a library call fills: a solve or a field read of a factor.
pub(super) fn is_item_result(kind: OpKind) -> bool {
    solve_name(kind).or(triangular_name(kind)).is_some()
        || matches!(kind, OpKind::CholFactor | OpKind::EighW | OpKind::EighV)
}

/// The kinds that read the `info` field of a factor.
fn is_info_kind(kind: OpKind) -> bool {
    matches!(kind, OpKind::LuInfo | OpKind::CholInfo | OpKind::EighInfo)
}

/// The library call a solve kind is spelled with.
fn solve_name(kind: OpKind) -> Option<&'static str> {
    Some(match kind {
        OpKind::LuSolve => "luSolve",
        OpKind::LuSolveT => "luSolveT",
        OpKind::ChoSolve => "choSolve",
        _ => return None,
    })
}

/// The library call of a solve against the factor's lower triangle alone.
fn triangular_name(kind: OpKind) -> Option<&'static str> {
    Some(match kind {
        OpKind::TriLower => "triLower",
        OpKind::TriUpperT => "triUpperT",
        _ => return None,
    })
}

/// The element type the library is instantiated with.
fn element(dtype: &str) -> Result<&'static str, Refusal> {
    match dtype {
        "f64" | "f32" => Ok("Real"),
        d => Err(nib(format!("linear algebra over dtype {d}"))),
    }
}

/// The extents of a shape as a comma-separated list, as a template argument list spells them.
fn extents(shape: &[usize]) -> String {
    shape
        .iter()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The node classes that store a value into a team or log plane.
const STORE_CLASSES: [&str; 4] = ["TeamStore", "TeamCopy", "ScatterLog", "LogStore"];

/// Whether a leaf is a library operand bound as the plane's own `[i]` proxy: every one of its
/// readers is a library call
/// taking it as the matrix (factorisation) or the right-hand side (solve), a team store, or a
/// component read, and at least one is a call.
pub fn leaf_is_proxy(f: &Frame, p: usize) -> bool {
    if is_wide_input(f, p) {
        return true;
    }
    let (mut proxied, mut all_read) = (false, true);
    let readers = super::values::reader_kinds(f, p).unwrap_or_default();
    all_read &= !readers.is_empty();
    for (kind, slot, reader) in readers {
        let stored = slot == 0
            && STORE_CLASSES
                .iter()
                .any(|k| safe::class_is(f.ctx(), reader, k).unwrap_or(false));
        let library_use = stored || (matches!(kind, Some(OpKind::Lu | OpKind::Chol | OpKind::Eigh | OpKind::CholFrom)) && slot == 0)
            || (kind.is_some_and(|k| solve_name(k).or(triangular_name(k)).is_some()) && slot == 1)
            // a rolled product reads its operands as proxies, and so does a value no statement
            // renders
            // a placed value's store loop reads its operand by element, and so does a value only
            // that loop reads
            || (f.placed && (f.absorbed.contains(&reader) || kind == Some(OpKind::Resident)))
            || super::ops::is_rolled_handle(f, reader) || super::ops::reads_operands_in_place(f, reader)
            || held_resident(f, reader) || safe::walk_position(f.ctx(), f.walk(), reader).ok().is_some_and(|u| super::ops::is_absorbed(f, u as usize).unwrap_or(false));
        proxied |= library_use;
        all_read &= library_use || (kind == Some(OpKind::Component) && slot == 0);
    }
    proxied && all_read
}

/// Whether the leaf at `p` is an input or lookup plane above the item limit: the sample's row read where it lies, whoever
/// reads it, as the plane does not change while the sample runs.
pub(super) fn is_wide_input(f: &Frame, p: usize) -> bool {
    f.node(p).class == Class::Leaf
        && !super::ops::is_thread_item(f, p)
        && text_field(f.ctx(), f.node(p).h, "role")
            .is_ok_and(|role| matches!(role.as_str(), "plane_in" | "lookup"))
}

/// The plane target a library result is written into directly: the own-column store of the only
/// reader, when the kernel has
/// no loop and never reads that plane's prior value. None when the result goes to a fresh local.
pub(super) fn direct_target(f: &Frame, p: usize) -> Result<Option<String>, Refusal> {
    if f.fanout(p) != 1 || f.nodes().any(|n| n.class == Class::Loop) {
        return Ok(None);
    }
    let mut read_planes = vec![];
    for n in f.nodes().filter(|n| n.class == Class::Leaf) {
        if text_field(f.ctx(), n.h, "role")? == "mutable" {
            read_planes.push(text_field(f.ctx(), n.h, "name")?)
        }
    }
    let stated = crate::ir::analysis::companions(f.ctx(), f.walk())?;
    let mut companions = vec![];
    for &s in f.sinks() {
        let sink = &f.node(f.at(s)?);
        if sink.class == Class::AccumUpdate {
            companions.push(crate::ir::analysis::correction_plane(
                &stated,
                &text_field(f.ctx(), sink.h, "name")?,
            )?)
        }
    }
    for &s in f.sinks() {
        let sp = f.at(s)?;
        let sink = &f.node(sp);
        if sink.class != Class::Assign || sink.ops.len() != 1 || f.opp(sp)[0] != p {
            continue;
        }
        let name = text_field(f.ctx(), sink.h, "name")?;
        if read_planes.contains(&name) || companions.contains(&name) {
            return Ok(None);
        }
        return Ok(Some(format!(
            "{}[i]",
            binding_name(&text_field(f.ctx(), sink.h, "role")?, sink.rank(), &name)?
        )));
    }
    Ok(None)
}

/// The type of an item that holds the value at `p`.
fn item_type(f: &Frame, p: usize) -> Result<String, Refusal> {
    let ty = &f.node(p).ty;
    Ok(format!(
        "aether::Item<{}, {}>",
        element(&ty.dtype)?,
        extents(&ty.shape)
    ))
}

/// Declares the value at `p` as the item whose elements lie at `address`, read where they are, named by the shared counter;
/// returns its name.
pub(super) fn item_in_place(f: &mut Frame, p: usize, address: &str) -> Result<String, Refusal> {
    let name = f.names.fresh_item();
    let item = item_type(f, p)?;
    let text = name.text.clone();
    let value = format!("aether::itemAt<{item}>({address})");
    f.declare_as(name, format!("{item}&"), Some(&value));
    Ok(text)
}

/// Declares an unset `aether::Item` for library calls to fill, named by the shared counter, or the item in its slice when the
/// value is held; returns its name.
pub(super) fn fresh_item(f: &mut Frame, p: usize) -> Result<String, Refusal> {
    if let Some(leaf) = held_leaf(f, p)? {
        return held_item_at(f, p, leaf);
    }
    refuse_unplanned(f, p)?;
    let name = f.names.fresh_item();
    let cty = item_type(f, p)?;
    let text = name.text.clone();
    f.declare_as(name, cty, None);
    Ok(text)
}

/// Whether a text names a fresh item of a library call (those are filled element by element through
/// `data()`).
pub(super) fn is_fresh(f: &Frame, name: &str) -> bool {
    let found = f.buf.decls.iter().find(|d| {
        d.name.text == name
            && (d.name.kind == NameKind::FreshItem
                || d.name.kind == NameKind::LeafView && d.cty.starts_with("aether::Item<"))
    });
    found.is_some()
}

/// Whether the value named `name` lies in a plane: an item in a slice declared here, or a carry the held plan keeps in a plane
/// (whose view a scope outside declares).
pub(super) fn lies_in_plane(f: &Frame, name: &str) -> Result<bool, Refusal> {
    Ok(is_fresh(f, name) || is_held_carry(f, name)?)
}

/// Whether `name` is a carry of a loop of the walk that the held plan keeps in a plane (the view of its slice, an item), as
/// the loop that carries it recorded when it was emitted.
pub(super) fn is_held_carry(f: &Frame, name: &str) -> Result<bool, Refusal> {
    Ok(f.carry_names()
        .iter()
        .flat_map(|c| &c.locals)
        .any(|(n, held)| n == name && *held))
}

/// Whether the node at `q` is the leaf of a held plane: the lookup plane the held plan reads by `table_read`.
fn is_held_leaf(f: &Frame, q: usize) -> Result<bool, Refusal> {
    let n = f.node(q);
    Ok(n.class == Class::Leaf
        && text_field(f.ctx(), n.h, "kind")? == "table_read"
        && text_field(f.ctx(), n.h, "role")? == "lookup")
}

/// The position of the held plane's leaf a `resident` op at `p` places its value in; none for any other node.
pub(super) fn held_plane_of(f: &Frame, p: usize) -> Result<Option<usize>, Refusal> {
    if f.node(p).class != Class::Op || f.node(p).kind != Some(OpKind::Resident) {
        return Ok(None);
    }
    let leaf = f.opp(p)[1];
    Ok(is_held_leaf(f, leaf)?.then_some(leaf))
}

/// Whether the node (by handle) is a `resident` op placing its value in a held plane, which reads it by element.
fn held_resident(f: &Frame, h: u32) -> bool {
    safe::walk_position(f.ctx(), f.walk(), h)
        .ok()
        .is_some_and(|u| held_plane_of(f, u as usize).ok().flatten().is_some())
}

/// The position of the held plane's leaf the value at `p` is placed in by its `resident` reader, if it is held.
pub(super) fn held_leaf(f: &Frame, p: usize) -> Result<Option<usize>, Refusal> {
    for &(u, slot) in f.users(p) {
        if slot == 0 {
            if let Some(leaf) = held_plane_of(f, u)? {
                return Ok(Some(leaf));
            }
        }
    }
    Ok(None)
}

/// The elements of one slice of the held plane `name`: the largest value the walk places in it, which is the size the held
/// plan gave the plane, as every value of a plane is placed by the walk the plan was made for.
fn slice_size(f: &Frame, name: &str) -> Result<usize, Refusal> {
    let mut size = 0;
    for p in 0..f.nodes().count() {
        if let Some(leaf) = held_plane_of(f, p)? {
            if text_field(f.ctx(), f.node(leaf).h, "name")? == name {
                size = size.max(f.node(p).numel());
            }
        }
    }
    Ok(size)
}

/// Refuses an item of its own for a value of rank 2 or more past the fold threshold: the held plan places every such value in
/// a plane, reads it where it lies or writes it straight, so an item left for the stack is a value the plan missed. A vector
/// is placement's or the thread's, an item of its own where placement left it.
fn refuse_unplanned(f: &Frame, p: usize) -> Result<(), Refusal> {
    let numel = f.node(p).numel();
    if f.node(p).rank() < 2 || numel <= f.unit.build.form.rolled_fold_min as usize {
        return Ok(());
    }
    let what = match f.node(p).kind {
        Some(kind) => kind.to_string(),
        None => f.node(p).class.to_string(),
    };
    Err(nib(format!(
        "kernel '{}': a value of {numel} elements ({what}) that the plan holds nowhere would take the stack",
        f.unit.name
    )))
}

/// Declares the value at `p` as the item in the sample's own slice of the held plane at `leaf`, written and read where it
/// lies (`hawk_<plane>_<position>`); returns its name.
pub(super) fn held_item_at(f: &mut Frame, p: usize, leaf: usize) -> Result<String, Refusal> {
    let name = text_field(f.ctx(), f.node(leaf).h, "name")?;
    let plane = binding_name("lookup", 0, &name)?;
    // the sample's own index wherever the body runs: a persistent entry claims samples, a tile runs several
    let base = super::team::slice_base("i.global()", slice_size(f, &name)?);
    let item = item_type(f, p)?;
    let text = format!("hawk_{name}_{p}");
    let value = format!("aether::itemAt<{item}>({plane}.data() + {base})");
    f.declare_var(
        super::Name::new(text.clone(), NameKind::LeafView),
        format!("{item}&"),
        Some(&value),
    );
    Ok(text)
}

/// Whether an earlier declaration named `name` a materialised row or item (so a library can read it
/// in place).
fn declared_as_item(f: &Frame, name: &str) -> bool {
    // the names a loop body gives its values are not recorded as items
    let found = f.buf.decls.iter().find(|d| {
        d.name.text == name
            && d.constant
            && d.name.kind != NameKind::BodyTemp
            && d.value.as_ref().is_some_and(|value| {
                d.cty == "auto" && value.ends_with("[i].get()")
                    || d.cty.starts_with("aether::Item<")
            })
    });
    found.is_some()
}

/// The name an earlier declaration gave to the held item of `text`, if one did.
fn held_item_of(f: &Frame, text: &str) -> Option<String> {
    let found = f
        .buf
        .decls
        .iter()
        .find(|d| d.name.kind == NameKind::HeldItem && d.value.as_deref() == Some(text));
    found.map(|d| d.name.text.clone())
}

/// A value as the per-sample operand a library call reads by element. A plane leaf is its proxy
/// (the leaf's own local
/// when bound as one, else `plane[i]`), a named item itself, any other value an item held once and
/// declared ahead.
pub(super) fn operand(f: &mut Frame, source: usize, arg: &str) -> Result<String, Refusal> {
    let (class, rank) = (f.node(source).class.clone(), f.node(source).rank());
    // a value that lives in a plane: its proxy
    if f.proxies.iter().any(|x| x.name == arg) {
        f.record_read(source);
        return Ok(arg.to_string());
    }
    if matches!(class, Class::Leaf | Class::LoopCarry)
        && rank > 0
        && f.is_lazy(source)
        && f.node(source).numel() > f.unit.build.form.rolled_fold_min as usize
    {
        // a plane past the fold threshold bound as its proxy, a mutable one read before any store into it, and a loop slot
        // that passes such a plane on unchanged
        f.record_read(source);
        return Ok(arg.to_string());
    }
    if class == Class::Leaf && rank > 0 {
        let (role, name) = (
            text_field(f.ctx(), f.node(source).h, "role")?,
            text_field(f.ctx(), f.node(source).h, "name")?,
        );
        if matches!(
            role.as_str(),
            "mutable" | "uniform" | "nsamples" | "lookup" | "wide_in"
        ) {
            return Err(nib(format!("a library operand from a {role} leaf")));
        }
        return if leaf_is_proxy(f, source) {
            f.record_read(source);
            Ok(arg.to_string())
        } else {
            Ok(format!(
                "{}[i]",
                binding_name(&role, f.node(source).rank(), &name)?
            ))
        };
    }
    if class == Class::At {
        // a plane read at another lane bound as its proxy is the operand as it is
        return if f.is_lazy(source) {
            f.record_read(source);
            Ok(arg.to_string())
        } else {
            Err(nib("a library operand read at another sample"))
        };
    }
    f.record_read(source);
    let assembled = f.node(source).kind == Some(OpKind::Vec);
    if is_fresh(f, arg) || assembled {
        return Ok(arg.to_string());
    }
    held_item(f, source, arg)
}

/// The name of a value materialised once as a const item, declared ahead of the line on first use
/// (`arg` is its expression).
pub(super) fn held_item(f: &mut Frame, source: usize, arg: &str) -> Result<String, Refusal> {
    // a value the held plan placed, and a carry it keeps in a plane, is the view of its slice, an item already: the view is a
    // declaration of the scope that placed the value, readable from every body nested in it
    if declared_as_item(f, arg)
        || held_plane_of(f, source)?.is_some()
        || f.node(source).class == Class::LoopCarry && is_held_carry(f, arg)?
    {
        return Ok(arg.to_string());
    }
    if let Some(held) = held_item_of(f, arg) {
        return Ok(held);
    }
    refuse_unplanned(f, source)?;
    let held = f.names.held_item();
    let cty = format!(
        "aether::Item<{}, {}>",
        element(&f.node(source).ty.dtype)?,
        extents(&f.node(source).ty.shape)
    );
    let text = held.text.clone();
    f.declare_as(held, cty, Some(arg));
    Ok(text)
}

/// `aether::linalg::<name><targs>(args)`.
fn call(name: &str, targs: &[usize], args: &[&str]) -> String {
    let targs = if targs.is_empty() {
        String::new()
    } else {
        format!(
            "<{}>",
            targs
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    format!("aether::linalg::{name}{targs}({})", args.join(", "))
}

/// Whether the op kind is a factorisation, whose value is its work struct: the thread keeps it (the lowering leaves no factorisation
/// past the target's `linalg_max_dim`) and the library fills it in place.
pub(crate) fn is_factorisation(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Lu | OpKind::Chol | OpKind::CholFrom | OpKind::Eigh
    )
}

/// A factorisation: declares the struct (`hawk_lf<k>`) and fills it in place from the matrix
/// operand; the value is its name.
/// Eigenvalues alone use the cheaper struct when no `eigh_v` reads this factor.
fn factorisation(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    let n = f.node(f.opp(p)[0]).ty.shape[0];
    let factor = f.names.factor();
    let name = factor.text.clone();
    let vectors = f
        .nodes()
        .enumerate()
        .any(|(q, m)| m.kind == Some(OpKind::EighV) && f.opp(q).first() == Some(&p));
    let (function, structure) = match (kind, vectors) {
        (OpKind::Lu, _) => ("lu", "Lu"),
        (OpKind::Chol, _) => ("cholesky", "Cholesky"),
        (OpKind::CholFrom, _) => ("choleskyFrom", "Cholesky"),
        (OpKind::Eigh, false) => ("eighValues", "EighValues"),
        (OpKind::Eigh, true) => ("eigh", "Eigh"),
        _ => return Err(nib(format!("op {kind} of rank > 0"))),
    };
    let elem = element(&f.node(p).ty.dtype)?;
    f.need(Need::Linalg);
    f.declare_var(
        factor,
        format!("aether::linalg::{structure}<{elem}, {n}>"),
        None,
    );
    let matrix = f.opp(p)[0];
    let held = operand(f, matrix, &f.text(matrix).clone())?;
    f.emit(format!("{};", call(function, &[n], &[&name, &held])));
    f.set_text(p, name);
    Ok(Out::Bound)
}

/// Whether a value is the literal identity matrix (an assembled square matrix of ones on the
/// diagonal and zeros elsewhere).
pub(super) fn is_identity(f: &Frame, q: usize) -> Result<bool, Refusal> {
    let node = &f.node(q);
    if node.kind != Some(OpKind::Vec) || node.rank() != 2 || node.ty.shape[0] != node.ty.shape[1] {
        return Ok(false);
    }
    let n = node.ty.shape[0];
    for (k, &entry) in f.opp(q).iter().enumerate() {
        if f.node(entry).class != Class::Const {
            return Ok(false);
        }
        let want = if k / n == k % n { 1.0 } else { 0.0 };
        let held = match literal_of(f.ctx(), f.node(entry).h)? {
            Scalar::Int(v) => Some(v as f64),
            Scalar::Real(v) => Some(v),
            _ => None,
        };
        if held != Some(want) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A solve (`luSolve`, `choSolve`, `triLower`, ...) or a field read (`choleskyFactor`, the eigen
/// fields): written by
/// statements ahead of the line into the plane directly or into a fresh item; the value is that
/// target.
fn consumer(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    let n = f.node(f.opp(p)[0]).ty.shape[0];
    let out = match direct_target(f, p)? {
        Some(target) => target,
        None => fresh_item(f, p)?,
    };
    let factor = f.text(f.opp(p)[0]).clone();
    if solve_name(kind).is_some() || triangular_name(kind).is_some() {
        let rhs = f.opp(p)[1];
        let columns = if f.node(rhs).rank() == 2 {
            f.node(rhs).ty.shape[1]
        } else {
            1
        };
        if kind == OpKind::LuSolve && is_identity(f, rhs)? {
            f.emit(format!("{};", call("luInverse", &[], &[&factor, &out])));
            f.set_text(p, out);
            return Ok(Out::Bound);
        }
        let held = operand(f, rhs, &f.text(rhs).clone())?;
        let text = match triangular_name(kind) {
            Some(name) => call(name, &[n, columns], &[&format!("{factor}.l"), &held, &out]),
            None => call(
                solve_name(kind).unwrap_or_default(),
                &[columns],
                &[&factor, &held, &out],
            ),
        };
        f.emit(format!("{text};"));
    } else if kind == OpKind::CholFactor {
        f.emit(format!(
            "{};",
            call("choleskyFactor", &[], &[&factor, &out])
        ));
    } else {
        let field = if kind == OpKind::EighW { "w" } else { "v" };
        let shape = f.node(p).ty.shape.clone();
        let count: usize = shape.iter().product();
        let slot = if is_fresh(f, &out) {
            format!("{out}.data()[hawk_lk]")
        } else if shape.len() == 1 {
            format!("{out}.at(hawk_lk)")
        } else {
            format!("{out}.at(hawk_lk / {}, hawk_lk % {})", shape[1], shape[1])
        };
        f.emit(format!("for ({} hawk_lk = 0; hawk_lk < {count}; ++hawk_lk) {slot} = {factor}.{field}[hawk_lk];", crate::spell::counter_type()));
    }
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// The text of a factor kind: a factorisation, a solve or field read, `<factor>.info`, or the
/// determinant call.
pub fn op(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    match kind {
        _ if is_factorisation(kind) => factorisation(f, p, kind),
        _ if is_info_kind(kind) => Ok(Out::Value(format!("{}.info", f.text(f.opp(p)[0])), None)),
        OpKind::LuDet => Ok(Out::Value(call("luDet", &[], &[f.text(f.opp(p)[0])]), None)),
        OpKind::LuSolve
        | OpKind::LuSolveT
        | OpKind::ChoSolve
        | OpKind::TriLower
        | OpKind::TriUpperT
        | OpKind::CholFactor
        | OpKind::EighW
        | OpKind::EighV => consumer(f, p, kind),
        _ => Err(nib(format!("op {kind} of rank > 0"))),
    }
}
