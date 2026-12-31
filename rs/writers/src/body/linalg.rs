//! Linear algebra: factorisations, solves and field reads through aether::linalg.
use super::{Frame, NameKind, Out};
use crate::body::frame::needs::Need;
use crate::body::values::{literal_of, text_field};
use crate::body::{Class, Node, OpKind};
use aether_contract::names::binding_name;
use aether_contract::refuse::{fault, nib, not_written, Refusal};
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

/// The element type the library is instantiated with: only real numbers, as linear algebra is over floats alone. The element
/// type of any other elementwise value is `spell::element_type`.
pub(super) fn element(dtype: &str) -> Result<&'static str, Refusal> {
    match dtype {
        "f64" | "f32" => Ok("Real"),
        d => Err(nib(format!("linear algebra over dtype {d}"))),
    }
}

/// The extents of a shape as a comma-separated list, as a template argument list spells them.
pub(super) fn extents(shape: &[usize]) -> String {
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

/// What the walk's own nodes and sinks state about its planes, which no write during the render changes: the walk's rows are
/// fixed once built.
#[derive(Default)]
pub(crate) struct WalkReads {
    /// The mutable planes some node of the walk reads.
    read_planes: Vec<String>,
    /// The pairs (correction plane, plane it corrects) the walk states.
    stated: Vec<(String, String)>,
    /// The planes the compensated accumulates among the sinks write; each needs its correction plane stated.
    accumulated: Vec<String>,
    /// Whether a loop is a node of the walk.
    has_loop: bool,
}

impl WalkReads {
    /// What the frame's walk and sinks state.
    pub(crate) fn of(f: &Frame) -> Result<Self, Refusal> {
        let stated = crate::ir::analysis::companions(f.ctx(), f.walk())?;
        let mut accumulated = vec![];
        for &s in f.sinks() {
            let sink = &f.node(f.at(s)?);
            if sink.class == Class::AccumUpdate {
                accumulated.push(text_field(f.ctx(), sink.h, "name")?)
            }
        }
        Ok(WalkReads {
            read_planes: mutable_leaves(f, f.walk_nodes())?,
            stated,
            accumulated,
            has_loop: f.walk_nodes().iter().any(|n| n.class == Class::Loop),
        })
    }
}

/// The names of the mutable planes the leaves among `nodes` read.
fn mutable_leaves(f: &Frame, nodes: &[Node]) -> Result<Vec<String>, Refusal> {
    let mut names = vec![];
    for n in nodes.iter().filter(|n| n.class == Class::Leaf) {
        if text_field(f.ctx(), n.h, "role")? == "mutable" {
            names.push(text_field(f.ctx(), n.h, "name")?)
        }
    }
    Ok(names)
}

/// The plane target a library result is written into directly: the own-column store of the only reader. A value the plan writes
/// straight is settled by the plan; any other needs a kernel without a loop and a plane no node reads. None when the result goes to a fresh local.
pub(super) fn direct_target(f: &Frame, p: usize) -> Result<Option<String>, Refusal> {
    // a value the plan writes straight is settled against the loops of the kernel; the writer's own rule for a value the plan
    // does not place keeps the kernel without a loop
    let planned = super::ops::lives(f, p)? == crate::ir::analysis::Lives::Straight;
    let walk = &f.walk_reads;
    // an open loop scope only exists inside a loop of the walk, and a loop body holds no leaf (a leaf depends on no carry), so
    // the walk's own nodes say all there is to know about loops and planes read
    if f.fanout(p) != 1 || (!planned && walk.has_loop) {
        return Ok(None);
    }
    // the plan settles the plane a value it writes straight is stored into; any other value is the writer's own to place, and it
    // is never stored in place into a plane some node of the kernel reads
    let mut companions = vec![];
    for plane in &walk.accumulated {
        companions.push(crate::ir::analysis::correction_plane(&walk.stated, plane)?)
    }
    for &s in f.sinks() {
        let sp = f.at(s)?;
        let sink = &f.node(sp);
        if sink.class != Class::Assign || sink.ops.len() != 1 || f.opp(sp)[0] != p {
            continue;
        }
        let name = text_field(f.ctx(), sink.h, "name")?;
        if (!planned && walk.read_planes.contains(&name)) || companions.contains(&name) {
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
pub(super) fn item_type(f: &Frame, p: usize) -> Result<String, Refusal> {
    let ty = &f.node(p).ty;
    Ok(format!(
        "aether::Item<{}, {}>",
        crate::spell::element_type(&ty.dtype)?,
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
    if let Some(resident) = held_resident_of(f, p)? {
        return super::layout::held_bind(f, p, resident);
    }
    let name = f.names.fresh_item();
    if super::ops::lives(f, p)? == crate::ir::analysis::Lives::Frame {
        return super::layout::frame_item(f, p, name);
    }
    // a product the plan gave to a guarded store takes the store's slice, as a frame value takes its array
    if super::ops::lives(f, p)? == crate::ir::analysis::Lives::SelectStore {
        return super::guarded::destination(f, p);
    }
    refuse_unplanned(f, p)?;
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
            && (d.name.kind == NameKind::FreshItem || super::layout::is_held_slice(f, name))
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
    super::is_held_plane(f.ctx(), f.node(q).h)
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

/// The position of the `resident` op that places the value at `p` in a held plane, if it is held.
pub(super) fn held_resident_of(f: &Frame, p: usize) -> Result<Option<usize>, Refusal> {
    for &(u, slot) in f.users(p) {
        if slot == 0 && held_plane_of(f, u)?.is_some() {
            return Ok(Some(u));
        }
    }
    Ok(None)
}

/// The position of the held plane's leaf the value at `p` is placed in by its `resident` reader, if it is held.
pub(super) fn held_leaf(f: &Frame, p: usize) -> Result<Option<usize>, Refusal> {
    Ok(held_resident_of(f, p)?.map(|u| f.opp(u)[1]))
}

/// The elements of one slice of the held plane `name`: the largest value the walk places in it, which is the size the held
/// plan gave the plane, as every value of a plane is placed by the walk the plan was made for.
pub(super) fn slice_size(f: &Frame, name: &str) -> Result<usize, Refusal> {
    let mut size = 0;
    for p in 0..f.nodes().count() {
        if held_plane_of(f, p)?.is_none() {
            continue;
        }
        // a factorisation lays its parts in each of its planes; any other value fills the one plane it names
        let value = f.opp(p)[0];
        let sizes = match f.node(value).kind {
            Some(kind) if is_factorisation(kind) => {
                let n = f.node(f.opp(value)[0]).ty.shape[0];
                let (_, structure, row) = factor_form(f, value, kind)?;
                super::layout::factor_plane_sizes(f.ctx(), (row, structure), n)?
            }
            _ => vec![f.node(p).numel()],
        };
        for (&leaf, &taken) in f.opp(p)[1..].iter().zip(&sizes) {
            if text_field(f.ctx(), f.node(leaf).h, "name")? == name {
                size = size.max(taken);
            }
        }
    }
    Ok(size)
}

/// Refuses an item of its own for a value of rank 2 or more past the thread's limit: the held plan places every such value in
/// a plane, reads it where it lies or writes it straight, so a value read as a whole that no plane holds would be an item on
/// the stack. The refusal names the class the plan gives the value, which tells a value the plan missed from one the writer
/// does not read as the plan says. A vector is placement's or the thread's, an item of its own where placement left it.
fn refuse_unplanned(f: &Frame, p: usize) -> Result<(), Refusal> {
    let numel = f.node(p).numel();
    if f.node(p).rank() < 2 || numel <= f.thread_elements_max {
        return Ok(());
    }
    let what = match f.node(p).kind {
        Some(kind) => kind.to_string(),
        None => f.node(p).class.to_string(),
    };
    let class = super::ops::lives(f, p)?;
    Err(fault(format!(
        "kernel '{}': a value of {numel} elements ({what}) is read whole where no plane holds it, and an item of the thread \
         holds at most {} elements (the held plan's class for it: {class:?})",
        f.unit.name, f.thread_elements_max
    )))
}

/// Whether an earlier declaration named `name` a materialised row or item (so a library can read it
/// in place): a constant item, a constant read of a plane's item, or the item a library call fills, which no later line
/// writes again.
pub(super) fn declared_as_item(f: &Frame, name: &str) -> bool {
    let found = f.buf.decls.iter().find(|d| {
        d.name.text == name
            && (d.name.kind == NameKind::FreshItem
                || d.constant
                    && d.value.as_ref().is_some_and(|value| {
                        d.cty.starts_with("aether::Item<")
                            // a loop body's own read is not recorded as an item
                            || d.name.kind != NameKind::BodyTemp
                                && d.cty == "auto"
                                && value.ends_with("[i].get()")
                    }))
    });
    found.is_some()
}

/// The held copy an earlier library call made of the value of the node at `source`, while its declaration is in scope: keyed
/// on the node, whose value is the same wherever it is read (a store into a plane makes a new node), never on its text. Only
/// a local declared as a held item is a copy to reuse (a hoisted operand may be an unevaluated expression), and the reuse
/// is a read of it, so a cut lets it cross when a later segment reads it.
fn held_item_of(f: &Frame, source: usize) -> Option<String> {
    let h = f.node(source).h;
    let held = f
        .held_items
        .iter()
        .rev()
        .find(|(node, name)| {
            *node == h
                && f.buf
                    .decls
                    .iter()
                    .any(|d| d.name.text == *name && d.name.kind == NameKind::HeldItem)
        })
        .map(|(_, name)| name.clone())?;
    f.add_read(&held);
    Some(held)
}

/// A value as the per-sample operand a library call or a fold reads by element. A plane leaf is its proxy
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
        && super::ops::rolls(f, source)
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
        // a leaf the line read ahead as the sample's item (a state the step reads once) is that item
        if declared_as_item(f, arg) {
            f.record_read(source);
            return Ok(arg.to_string());
        }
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

/// `operand` for a library call, which reads real numbers alone: any other element type is refused by name.
pub(super) fn library_operand(f: &mut Frame, source: usize, arg: &str) -> Result<String, Refusal> {
    element(&f.node(source).ty.dtype)?;
    operand(f, source, arg)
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
    if let Some(held) = held_item_of(f, source) {
        return Ok(held);
    }
    let held = f.names.held_item();
    if super::ops::lives(f, source)? == crate::ir::analysis::Lives::Frame {
        let text = super::layout::frame_item(f, source, held)?;
        f.emit(format!("{text} = {arg};"));
        let h = f.node(source).h;
        f.held_items.push((h, text.clone()));
        return Ok(text);
    }
    // a forward loop's carried value at one trip is its row of the loop's tape, an item where it lies: it is read there, and a
    // plane the plan places it in is filled from there
    if f.node(source).class == Class::TapeRead {
        return Ok(arg.to_string());
    }
    refuse_unplanned(f, source)?;
    let cty = format!(
        "aether::Item<{}, {}>",
        crate::spell::element_type(&f.node(source).ty.dtype)?,
        extents(&f.node(source).ty.shape)
    );
    let text = held.text.clone();
    f.declare_as(held, cty, Some(arg));
    let h = f.node(source).h;
    f.held_items.push((h, text.clone()));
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

/// A factorisation: declares the struct (`hawk_lf<k>`), its parts in the held planes when the held plan holds it, and fills it
/// in place from the matrix operand (an eigendecomposition held also takes its held work part); the value is its name.
fn factorisation(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    let n = f.node(f.opp(p)[0]).ty.shape[0];
    let (function, structure, row) = factor_form(f, p, kind)?;
    let elem = element(&f.node(p).ty.dtype)?;
    f.need(Need::Linalg);
    let (name, work) = match held_resident_of(f, p)? {
        Some(resident) => super::layout::held_factor_bind(f, (row, structure, n, elem), resident)?,
        None => {
            let factor = f.names.factor();
            let name = factor.text.clone();
            if f.wing().facts.stack_value_bytes > 0 {
                factor_in_scratch(f, factor, (structure, elem, n), p)?
            } else {
                f.declare_var(
                    factor,
                    format!("aether::linalg::{structure}<{elem}, {n}>"),
                    None,
                );
                (name, None)
            }
        }
    };
    let matrix = f.opp(p)[0];
    if super::ops::is_written_into_factor(f, matrix)? {
        return factor_in_place(f, p, (&name, function, n));
    }
    let held = library_operand(f, matrix, &f.text(matrix).clone())?;
    let mut args = vec![name.clone(), held];
    args.extend(work);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    f.emit(format!("{};", call(function, &[n], &args)));
    f.set_text(p, name);
    Ok(Out::Bound)
}

/// The work struct of a factorisation the host keeps in the thread's scratch, and for an eigendecomposition its `n x n` work part
/// (the library's own form would take it on the stack): the struct's name and the work part's, if it has one.
fn factor_in_scratch(
    f: &mut Frame,
    factor: super::Name,
    (structure, elem, n): (&str, &str, usize),
    p: usize,
) -> Result<(String, Option<String>), Refusal> {
    use crate::spell::slot::{Init, Slot};
    let element = if f.node(f.opp(p)[0]).ty.dtype == "f32" {
        4
    } else {
        8
    };
    // the compiler checks this model against the type at the slot
    let bytes = crate::spell::group::factor_struct_bytes(structure, n, element)
        .ok_or_else(|| nib(format!("the work struct {structure}")))?;
    let name = factor.text.clone();
    let slot = Slot {
        array: false,
        ty: format!("aether::linalg::{structure}<{elem}, {n}>"),
        name: name.clone(),
        count: bytes.to_string(),
        init: Init::None,
    };
    f.declare_slot(factor, &slot);
    if !matches!(structure, "Eigh" | "EighValues") {
        return Ok((name, None));
    }
    let work = format!("{name}_s");
    let part = Slot {
        array: false,
        ty: format!("aether::Item<{elem}, {n}, {n}>"),
        name: work.clone(),
        count: (n * n * element).to_string(),
        init: Init::None,
    };
    f.declare_slot(super::Name::new(work.clone(), NameKind::Local), &part);
    Ok((name, Some(work)))
}

/// A factorisation whose matrix the plan has written straight into its storage: the loop over the matrix's elements writes each
/// one into the factor's own matrix, and the in-place entry factors it there, with no item, no plane and no copy.
fn factor_in_place(
    f: &mut Frame,
    p: usize,
    (name, function, n): (&str, &str, usize),
) -> Result<Out, Refusal> {
    let matrix = f.opp(p)[0];
    let member = if function == "lu" { "a" } else { "l" };
    let shape = f.node(matrix).ty.shape.clone();
    let target = format!("{name}.{member}");
    super::ops::emit_element_loop(f, &shape, true, |f, at| {
        let slot = match super::layout::held_element(f, &target, at.flat()) {
            Some(held) => held,
            None => format!("{target}[{}]", at.flat()),
        };
        let element = super::ops::element_value(f, matrix, at)?;
        Ok(format!("{slot} = {element};"))
    })?;
    f.emit(format!(
        "{};",
        call(&format!("{function}InPlace"), &[n], &[name])
    ));
    f.set_text(p, name.to_string());
    Ok(Out::Bound)
}

/// The library call and struct of the factorisation at `p`: eigenvalues alone take the cheaper struct when no `eigh_v` reads
/// the factor.
/// The library call and struct of the factorisation at `p`, and the kind of its rows in the core's table of held parts.
fn factor_form(
    f: &Frame,
    p: usize,
    kind: OpKind,
) -> Result<(&'static str, &'static str, &'static str), Refusal> {
    // the vectors are read from the factor, or from the `resident` op that holds it
    let mut factor = vec![p];
    factor.extend(
        f.users(p)
            .iter()
            .filter(|&&(_, slot)| slot == 0)
            .map(|&(u, _)| u),
    );
    factor.retain(|&q| q == p || f.node(q).kind == Some(OpKind::Resident));
    let vectors = f.nodes().enumerate().any(|(q, m)| {
        m.kind == Some(OpKind::EighV) && f.opp(q).first().is_some_and(|o| factor.contains(o))
    });
    Ok(match (kind, vectors) {
        (OpKind::Lu, _) => ("lu", "Lu", "lu"),
        (OpKind::Chol, _) => ("cholesky", "Cholesky", "chol"),
        (OpKind::CholFrom, _) => ("choleskyFrom", "Cholesky", "chol_from"),
        (OpKind::Eigh, false) => ("eighValues", "EighValues", "eigh_values"),
        (OpKind::Eigh, true) => ("eigh", "Eigh", "eigh"),
        _ => return Err(nib(format!("op {kind} of rank > 0"))),
    })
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
        let held = library_operand(f, rhs, &f.text(rhs).clone())?;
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
        let slot = if let Some(slot) = super::layout::held_element(f, &out, "hawk_lk") {
            slot
        } else if is_fresh(f, &out) {
            format!("{out}.data()[hawk_lk]")
        } else if shape.len() == 1 {
            format!("{out}.at(hawk_lk)")
        } else {
            format!("{out}.at(hawk_lk / {}, hawk_lk % {})", shape[1], shape[1])
        };
        let part = super::layout::held_element(f, &format!("{factor}.{field}"), "hawk_lk")
            .unwrap_or_else(|| format!("{factor}.{field}[hawk_lk]"));
        f.emit(format!(
            "for ({} hawk_lk = 0; hawk_lk < {count}; ++hawk_lk) {slot} = {part};",
            crate::spell::counter_type()
        ));
    }
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// The text of a factor kind: a factorisation, a solve or field read, `aether::linalg::info(<factor>)`, or the
/// determinant call.
pub fn op(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    match kind {
        _ if is_factorisation(kind) => factorisation(f, p, kind),
        _ if is_info_kind(kind) => Ok(Out::Value(
            call("info", &[], &[f.text(f.opp(p)[0]).as_str()]),
            None,
        )),
        OpKind::LuDet => Ok(Out::Value(call("luDet", &[], &[f.text(f.opp(p)[0])]), None)),
        OpKind::LuSolve
        | OpKind::LuSolveT
        | OpKind::ChoSolve
        | OpKind::TriLower
        | OpKind::TriUpperT
        | OpKind::CholFactor
        | OpKind::EighW
        | OpKind::EighV => consumer(f, p, kind),
        OpKind::Qr | OpKind::QrSolve | OpKind::QrGramSolve | OpKind::QrInfo => {
            Err(past_one_thread(f, p))
        }
        _ => Err(nib(format!("op {kind} of rank > 0"))),
    }
}

/// The refusal of a QR over a matrix past the size one sample factors inside a step: a least-squares solve of that size cannot
/// be read by a step.
fn past_one_thread(f: &Frame, p: usize) -> Refusal {
    let matrix = f.node(f.opp(p)[0]).ty.shape.clone();
    let size = match matrix[..] {
        [rows, columns] => format!(" over a {rows} x {columns} matrix"),
        _ => String::new(),
    };
    let limit = f.unit.build.linalg_max_dim.map_or(String::new(), |max| {
        format!(", more than the {max} a step factors in each direction")
    });
    not_written(format!(
        "a least-squares solve or QR{size} cannot be read by a step{limit}: solve it before the steps, or use a smaller matrix"
    ))
}
