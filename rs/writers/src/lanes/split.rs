//! The sample split of a finishing kernel: the body cut at its one lowered loop with a tail
//! break. The text before the loop
//! (its head), one trip of the loop and the text after it (its tail) are rendered apart, so the
//! host can run the trips of
//! a whole tile of samples side by side.
use super::cut::{Carry, CutLoop};
pub use super::model::{SampleFree, SampleSplit};
use crate::body::frame::namer::NameKind;
use crate::body::frame::needs::Needs;
use crate::body::loops::{body_fanout, int, read_head, render_scope, LoopHead};
use crate::body::Buffer;
use crate::body::Class;
use crate::body::{Frame, LoopEmitter, Ty};
use crate::ir::analysis::{loops_flat, speculative_step};
use crate::ir::refused;
use crate::kind::OpKind;
use crate::spell::ident;
use aether_contract::refuse::{fault, not_written, Refusal};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::collections::BTreeSet;

/// The one top-level loop the split admits: a tail break, counted from 0 by 1 with a static or
/// runtime bound, no inner
/// loop, tape or per-iteration commit, and no tape or counter anywhere in the kernel.
pub fn candidate(ctx: RxCtxPtr, walk: u32) -> Result<Option<u32>, Refusal> {
    let order = safe::walk_order(ctx, walk).map_err(refused)?;
    let mut loops = vec![];
    for &h in &order {
        if safe::class_is(ctx, h, "Loop").map_err(refused)? {
            loops.push(h)
        }
    }
    if loops.len() != 1 {
        return Ok(None);
    }
    let lp = loops[0];
    for h in loops_flat(ctx, &order)? {
        if safe::class_is(ctx, h, "TapeRead").map_err(refused)?
            || safe::class_is(ctx, h, "LoopCount").map_err(refused)?
        {
            return Ok(None);
        }
    }
    let (carries, nexts) = (
        safe::field_node_list(ctx, lp, "carries")
            .map_err(refused)?
            .unwrap_or_default(),
        safe::field_node_list(ctx, lp, "nexts")
            .map_err(refused)?
            .unwrap_or_default(),
    );
    let exit_values = safe::field_node_list(ctx, lp, "exit_values")
        .map_err(refused)?
        .unwrap_or_default();
    let tail = !safe::field_node_list(ctx, lp, "exit_cond")
        .map_err(refused)?
        .unwrap_or_default()
        .is_empty()
        && exit_values == nexts
        && exit_values != carries;
    if !tail
        || !safe::field_node_list(ctx, lp, "body_sinks")
            .map_err(refused)?
            .unwrap_or_default()
            .is_empty()
    {
        return Ok(None);
    }
    let plain = safe::field_scalar(ctx, lp, "start").map_err(refused)? == safe::Scalar::Int(0)
        && safe::field_scalar(ctx, lp, "step").map_err(refused)? == safe::Scalar::Int(1)
        && !safe::field_flag(ctx, lp, "count_tail")
            .map_err(refused)?
            .unwrap_or(false);
    if !plain {
        return Ok(None);
    }
    for h in safe::body_nodes(ctx, lp).map_err(refused)? {
        if safe::class_is(ctx, h, "Loop").map_err(refused)?
            || safe::class_is(ctx, h, "TapeRead").map_err(refused)?
            || safe::class_is(ctx, h, "LoopCount").map_err(refused)?
        {
            return Ok(None);
        }
    }
    Ok(Some(lp))
}

/// Opens the trip's scope for the split loop: the body's nodes, the index and the carries take slots beyond the flat table;
/// each carry reads through its usual name.
fn open_split_scope(
    f: &mut Frame,
    head: &LoopHead,
    index: &str,
) -> Result<crate::body::frame::scopes::LoopScope, Refusal> {
    let scope = f.open_loop(head.index_h, &head.carries, &head.body)?;
    let base = scope.base;
    f.set_text(base, index.to_string());
    for (j, c) in head.carries.iter().enumerate() {
        let slot = f.slot_of(*c);
        f.set_name_text(slot, head.names[j].clone())
    }
    Ok(scope)
}

/// Declares the trip's results: each carry's next value and the tail break's flag; returns the next values' names and the
/// flag's name.
fn declare_split_results(f: &mut Frame, head: &LoopHead) -> Result<(Vec<String>, String), Refusal> {
    let (pos, exit_cond) = (head.pos, head.exit_cond.unwrap());
    let next_names: Vec<String> = (0..head.names.len())
        .map(|j| f.names.next(pos, j).text)
        .collect();
    for (j, next) in next_names.iter().enumerate() {
        let value = f.arg(head.nexts[j])?;
        if let Some(source) = crate::body::loops::wide_held_source(f, head.nexts[j])? {
            f.declare_as(f.names.next(pos, j), head.elems[j].clone(), None);
            crate::body::loops::copy_from_held(f, next, (&source, head.nexts[j]))?;
        } else {
            f.declare_as(f.names.next(pos, j), head.elems[j].clone(), Some(&value));
        }
    }
    let flag = f.names.exit_flag(pos).text;
    let value = f.arg(exit_cond)?;
    f.declare_as(f.names.exit_flag(pos), "bool".to_string(), Some(&value));
    Ok((next_names, flag))
}

/// Renders one trip of the split loop into its own text, the carried values read through their
/// usual names.
fn emit_split(f: &mut Frame, cuts: &mut Vec<CutLoop>, lp: u32) -> Result<(), Refusal> {
    let ctx = f.ctx();
    let head = read_head(f, lp)?;
    let pos = head.pos;
    let held = crate::body::loops::held_carries(f, &head.inits)?;
    f.record_carries(pos, head.names.clone(), held);
    let init_texts = head
        .inits
        .iter()
        .map(|&i| f.peek_arg(i))
        .collect::<Result<Vec<_>, _>>()?;
    let index = f
        .names
        .index(
            pos,
            &ident(&safe::text_field(f.ctx(), head.index_h, "name").map_err(refused)?),
        )
        .text;
    let count = match safe::field_node_list(ctx, lp, "count")
        .map_err(refused)?
        .unwrap_or_default()
        .first()
    {
        Some(&c) => Some(f.arg(c)?),
        None => None,
    };
    let trip = int(f, lp, "trip")?;
    let mark = f.buf.lines.len();
    let buffer = f.open_buffer();
    let scope = open_split_scope(f, &head, &index)?;
    let base = scope.base;
    let fan = body_fanout(f, &head, base)?;
    render_scope(f, &head, base, &fan, None, &[])?;
    let (next_names, flag) = declare_split_results(f, &head)?;
    f.close_loop(scope);
    let step = f.close_buffer(buffer);
    let mut carries = vec![];
    for j in 0..head.names.len() {
        carries.push(Carry {
            name: head.names[j].clone(),
            ty: head.types[j].clone(),
            init: init_texts[j].clone(),
            next: next_names[j].clone(),
            init_reads: f.reads_of(head.inits[j])?,
        })
    }
    cuts.push(CutLoop {
        mark,
        step,
        carries,
        index,
        itype: crate::body::loops::index_type(f, &head)?,
        start: 0,
        by: 1,
        trips: trip,
        exit: flag,
        speculative: false,
        bounds: None,
        bounds_reads: Default::default(),
        count,
    });
    Ok(())
}

/// Whether a value reads nothing per sample: parameters, sample counts, table lengths and
/// constants by non-random ops.
fn sample_free(f: &Frame, root: u32) -> Result<bool, Refusal> {
    let (mut stack, mut seen) = (vec![root], vec![]);
    while let Some(h) = stack.pop() {
        if seen.contains(&h) {
            continue;
        }
        seen.push(h);
        match Class::of(f.ctx(), h)? {
            Class::AxisExtent | Class::Const | Class::RoleConst => {}
            Class::Leaf => {
                if !matches!(
                    safe::text_field(f.ctx(), h, "role")
                        .map_err(refused)?
                        .as_str(),
                    "uniform" | "nsamples"
                ) {
                    return Ok(false);
                }
            }
            Class::Op => {
                if matches!(
                    OpKind::of(f.ctx(), h)?,
                    OpKind::RandomUniform | OpKind::RandomNormal
                ) {
                    return Ok(false);
                }
                stack.extend(safe::operands(f.ctx(), h).map_err(refused)?);
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// `(j, rises)` when the exit condition compares the next value of exactly one scalar real
/// carry to a sample-free bound.
fn exit_order(f: &Frame, lp: u32) -> Result<Option<(usize, bool)>, Refusal> {
    let cond = safe::field_node_list(f.ctx(), lp, "exit_cond")
        .map_err(refused)?
        .unwrap_or_default()[0];
    if !safe::class_is(f.ctx(), cond, "Op").map_err(refused)? {
        return Ok(None);
    }
    let kind = OpKind::of(f.ctx(), cond)?;
    let ops = safe::operands(f.ctx(), cond).map_err(refused)?;
    if ops.len() != 2 || !matches!(kind, OpKind::Ge | OpKind::Gt | OpKind::Le | OpKind::Lt) {
        return Ok(None);
    }
    let (nexts, carries) = (
        safe::field_node_list(f.ctx(), lp, "nexts")
            .map_err(refused)?
            .unwrap_or_default(),
        safe::field_node_list(f.ctx(), lp, "carries")
            .map_err(refused)?
            .unwrap_or_default(),
    );
    for first in 0..2 {
        let (value, bound) = (ops[first], ops[1 - first]);
        let kind = if first == 0 {
            kind
        } else {
            match kind {
                OpKind::Ge => OpKind::Le,
                OpKind::Gt => OpKind::Lt,
                OpKind::Le => OpKind::Ge,
                _ => OpKind::Gt,
            }
        };
        let hits: Vec<usize> = (0..nexts.len()).filter(|&j| nexts[j] == value).collect();
        if hits.len() != 1 || !sample_free(f, bound)? {
            continue;
        }
        let ty = crate::body::ty_of(f.ctx(), carries[hits[0]])?;
        if ty.shape.is_empty() && matches!(ty.dtype.as_str(), "f64" | "f32") {
            return Ok(Some((hits[0], matches!(kind, OpKind::Ge | OpKind::Gt))));
        }
    }
    Ok(None)
}

/// The values the head names and one trip reads, with their types; `None` when one trip reads a head value that is not on the
/// loop's boundary.
fn live_values(
    f: &Frame,
    lp: u32,
    cut: &CutLoop,
    head: &BTreeSet<String>,
) -> Result<Option<Vec<(String, Ty)>>, Refusal> {
    let carry_count = cut.carries.len();
    let mut live_ins: Vec<(String, Ty)> = vec![];
    for &free in safe::operands(f.ctx(), lp)
        .map_err(refused)?
        .iter()
        .skip(carry_count)
    {
        let name = f.arg(free)?;
        if head.contains(&name) && !live_ins.iter().any(|l| l.0 == name) {
            live_ins.push((name, crate::body::ty_of(f.ctx(), free)?));
        }
    }
    let step_mentions = cut.step.reads_of(head);
    let boundary: BTreeSet<&String> = live_ins.iter().map(|l| &l.0).collect();
    if step_mentions.iter().any(|w| !boundary.contains(w)) {
        return Ok(None);
    }
    live_ins.retain(|l| step_mentions.contains(&l.0));
    Ok(Some(live_ins))
}

/// The head lines of the views the step reads, which it binds again at its start, and those views taken out of the live
/// values: a view of the sample's slice of a held plane, or one bound in one line from nothing the head computes (a plane at the
/// sample), is bound from the sample index wherever the step runs, never copied.
fn rebound_views(pre: &Buffer, live_ins: &mut Vec<(String, Ty)>) -> BTreeSet<usize> {
    let head = pre.declared_all();
    let views: Vec<(usize, String)> = pre
        .decls
        .iter()
        .filter(|d| {
            (is_slice_view(d) || is_view_of_nothing_computed(pre, &head, d))
                && live_ins.iter().any(|l| l.0 == d.name.text)
        })
        .map(|d| (d.line, d.name.text.clone()))
        .collect();
    live_ins.retain(|l| !views.iter().any(|view| view.1 == l.0));
    let mut at: BTreeSet<usize> = views.iter().map(|view| view.0).collect();
    // a sample's proxy is taken from a view of the whole plane, declared just before it in the head, and a view of a table
    // reads the table the head declares: those lines are bound again too
    for &(line, _) in &views {
        for name in head_names_in(pre, &head, line) {
            let view = pre.decls.iter().find(|d| d.name.text == name);
            let read = |d: &&crate::body::frame::buffer::Decl| {
                (is_slice_view(d) || d.name.kind == NameKind::Table) && !at.contains(&d.line)
            };
            if let Some(view) = view.filter(read) {
                at.insert(view.line);
            }
        }
    }
    at
}

/// Whether a declaration of the head is a view of the sample's own slice of a plane, or of the plane it is taken from, bound
/// from the plane and the sample index alone.
fn is_slice_view(d: &crate::body::frame::buffer::Decl) -> bool {
    d.name.kind == NameKind::LeafView
}

/// Whether a live value is above the item limit: a matrix that carrying would copy whole into the lane of every sample and back
/// at every step.
fn is_wide(f: &Frame, ty: &Ty) -> bool {
    ty.shape.len() >= 2 && ty.shape.iter().product::<usize>() > f.thread_elements_max
}

/// A shape written as the user writes a size: `37 x 33`.
fn sized(shape: &[usize]) -> String {
    let sides: Vec<String> = shape.iter().map(ToString::to_string).collect();
    sides.join(" x ")
}

/// The wide live values the head binds in one constant line from the inputs and other live values, taken out of the live values
/// and bound again by the step, as a value that reads nothing per sample is: a wide matrix cannot ride in a lane.
fn rebound_wide(
    f: &Frame,
    pre: &Buffer,
    (at, live_ins): (&mut BTreeSet<usize>, &mut Vec<(String, Ty)>),
    sample_free: &SampleFree,
) {
    let head = pre.declared_all();
    let wide: Vec<String> = live_ins
        .iter()
        .filter(|(name, ty)| is_wide(f, ty) && !sample_free.names.contains(name))
        .map(|l| l.0.clone())
        .collect();
    for name in wide {
        let mut lines = BTreeSet::new();
        if bound_from_inputs(pre, (&head, live_ins), &name, &mut lines) {
            at.extend(lines);
            live_ins.retain(|l| l.0 != name);
        }
    }
}

/// Refuses a live value above the item limit that the step reads from the head by value and the head computes in more than one
/// line: carrying it would copy it whole into the lane of every sample and back at every step. A value that reads nothing per
/// sample, or that is bound in one line, is bound again instead.
fn refuse_wide_live_ins(
    f: &Frame,
    live_ins: &[(String, Ty)],
    sample_free: &SampleFree,
) -> Result<(), Refusal> {
    let wide = live_ins
        .iter()
        .find(|(name, ty)| is_wide(f, ty) && !sample_free.names.contains(name));
    match wide {
        Some((_, ty)) => Err(not_written(format!(
            "kernel '{}': each step reads a {} matrix that the kernel computes before its steps in more than one line, and no step keeps more than {} values of one sample from step to step: compute the matrix inside the step",
            f.unit.name,
            sized(&ty.shape),
            f.thread_elements_max
        ))),
        None => Ok(()),
    }
}

/// The head lines of each factorisation the step reads, made again at its start from its operand, and those factorisations
/// taken out of the live values: a factorisation is its work struct in the thread, never copied into a lane. Its operand is
/// reached in the step as a view bound again, a live value, or a value carried as one when it is at most `thread_elements_max`
/// elements; any other operand is refused, as carrying it would copy it into the lane.
fn rebound_factors(
    f: &Frame,
    (lp, carry_count): (u32, usize),
    pre: &Buffer,
    (at, live_ins): (&mut BTreeSet<usize>, &mut Vec<(String, Ty)>),
) -> Result<(), Refusal> {
    let head = pre.declared_all();
    for &free in safe::operands(f.ctx(), lp)
        .map_err(refused)?
        .iter()
        .skip(carry_count)
    {
        let name = f.arg(free)?;
        let factor = Class::of(f.ctx(), free)? == Class::Op
            && crate::body::is_factorisation(OpKind::of(f.ctx(), free)?);
        if !factor || !live_ins.iter().any(|l| l.0 == name) {
            continue;
        }
        live_ins.retain(|l| l.0 != name);
        let decl = pre
            .decls
            .iter()
            .find(|d| d.name.text == name)
            .ok_or_else(|| fault("a factorisation the head does not declare"))?;
        // the library call that fills the work struct is the first line after its declaration that names it
        let fill = (decl.line + 1..pre.lines.len())
            .find(|&k| crate::body::frame::buffer::tokens(&pre.lines[k]).any(|w| w == name))
            .ok_or_else(|| fault("a factorisation the head never fills"))?;
        at.extend([decl.line, fill]);
        let operands = safe::operands(f.ctx(), free).map_err(refused)?;
        for text in &head_names_in(pre, &head, fill) {
            if *text == name || live_ins.iter().any(|l| &l.0 == text) {
                continue;
            }
            if bound_from_inputs(pre, (&head, live_ins), text, at) {
                continue;
            }
            // a small operand the head fills by a call of its own rides with its sample; the head names the operand by the
            // item it declares from the operand's spelling
            let operand = operands.iter().find_map(|&o| {
                let spelled = f.arg(o).ok()?;
                let made_of = |d: &&crate::body::frame::buffer::Decl| {
                    d.one_line
                        && pre.lines[d.line]
                            .trim_end_matches(';')
                            .ends_with(&format!("= {spelled}"))
                };
                let named = spelled == *text
                    || pre
                        .decls
                        .iter()
                        .filter(made_of)
                        .any(|d| d.name.text == *text);
                let ty = crate::body::ty_of(f.ctx(), o).ok()?;
                named.then_some(ty)
            });
            match operand {
                Some(ty) if ty.shape.iter().product::<usize>() <= f.thread_elements_max => {
                    live_ins.push((text.clone(), ty))
                }
                Some(ty) => {
                    return Err(not_written(format!(
                        "kernel '{}': each step reads a factorisation of a {} matrix that the kernel computes before its steps in more than one line, and no step keeps more than {} values of one sample from step to step: compute the factorisation inside the step",
                        f.unit.name,
                        sized(&ty.shape),
                        f.thread_elements_max
                    )))
                }
                None => return Err(fault("a factorisation filled from a value no operand makes")),
            }
        }
    }
    Ok(())
}

/// The head's names that its line `k` spells, in the order they appear.
fn head_names_in(pre: &Buffer, head: &BTreeSet<String>, k: usize) -> Vec<String> {
    let mut names: Vec<String> = vec![];
    for word in crate::body::frame::buffer::tokens(&pre.lines[k]) {
        if head.contains(word) && !names.iter().any(|n| n == word) {
            names.push(word.to_string());
        }
    }
    names
}

/// Whether the head's `name` is bound in one constant line from the inputs alone, each head name it reads bound so in turn or a
/// live value, which the step's lanes bind; when it is, the lines that bind it again (those of what it reads too, not those of
/// a live value) are added to `at`.
fn bound_from_inputs(
    pre: &Buffer,
    (head, live_ins): (&BTreeSet<String>, &[(String, Ty)]),
    name: &str,
    at: &mut BTreeSet<usize>,
) -> bool {
    let Some(d) = pre.decls.iter().find(|d| d.name.text == name) else {
        return false;
    };
    // a mutable plane's copy keeps what the head read: the step is not to read the plane again
    if !(d.one_line && d.constant) || d.name.kind == NameKind::RowLeaf {
        return false;
    }
    let mut lines = BTreeSet::from([d.line]);
    for read in &head_names_in(pre, head, d.line) {
        let live = live_ins.iter().any(|l| &l.0 == read);
        if read != name && !live && !bound_from_inputs(pre, (head, live_ins), read, &mut lines) {
            return false;
        }
    }
    at.extend(lines);
    true
}

/// Whether a declaration of the head is a view bound in one line from nothing the head computes: a plane at the sample, the
/// sample's slice of a held plane, or a table of constants (which the head declares, and which is bound again with it).
fn is_view_of_nothing_computed(
    pre: &Buffer,
    head: &BTreeSet<String>,
    d: &crate::body::frame::buffer::Decl,
) -> bool {
    let view = d.name.kind == NameKind::LeafView || d.cty.ends_with('&');
    view && d.one_line
        && d.constant
        && pre.reads[d.line]
            .iter()
            .all(|name| *name == d.name.text || !head.contains(name) || is_table(pre, name))
}

/// Whether the head declares `name` as a table of constants.
fn is_table(pre: &Buffer, name: &str) -> bool {
    pre.decls
        .iter()
        .any(|d| d.name.text == name && d.name.kind == NameKind::Table)
}

/// The step with the head's lines at `at` (in the head's order) written again at its start, with what they read and declare.
fn bound_again(pre: &Buffer, step: &Buffer, at: &[usize]) -> Buffer {
    let mut bound = step.clone();
    if at.is_empty() {
        return bound;
    }
    let count = at.len();
    bound.lines.splice(
        0..0,
        at.iter()
            .map(|&k| format!("{}{}", step.indent, pre.lines[k].trim())),
    );
    bound
        .reads
        .splice(0..0, at.iter().map(|&k| pre.reads[k].clone()));
    for decl in &mut bound.decls {
        decl.line += count;
    }
    let copied = at.iter().enumerate().filter_map(|(line, &k)| {
        pre.decls
            .iter()
            .find(|d| d.line == k)
            .map(|d| crate::body::frame::buffer::Decl { line, ..d.clone() })
    });
    for (slot, decl) in copied.enumerate() {
        bound.decls.insert(slot, decl);
    }
    for mark in &mut bound.marks {
        mark.1 += count;
    }
    bound
}

/// The one-line declarations in the head of the live values that read nothing per sample and of the values they read.
fn sample_free_lines(
    f: &Frame,
    lp: u32,
    carry_count: usize,
    live_ins: &[(String, Ty)],
    pre: &Buffer,
) -> Result<SampleFree, Refusal> {
    let mut free_names: Vec<String> = vec![];
    for &free in safe::operands(f.ctx(), lp)
        .map_err(refused)?
        .iter()
        .skip(carry_count)
    {
        if sample_free(f, free)? {
            free_names.push(f.arg(free)?)
        }
    }
    let sample_free_names: Vec<String> = live_ins
        .iter()
        .map(|l| l.0.clone())
        .filter(|n| free_names.contains(n))
        .collect();
    let chain = pre.one_line_chain(&sample_free_names);
    Ok(SampleFree {
        at: chain.iter().map(|d| d.line).collect(),
        names: chain.iter().map(|d| d.name.text.clone()).collect(),
    })
}

/// The operations of the loop's own body nodes.
fn count_ops(f: &Frame, lp: u32) -> Result<usize, Refusal> {
    let mut op_count = 0;
    for h in safe::body_nodes(f.ctx(), lp).map_err(refused)? {
        if safe::class_is(f.ctx(), h, "Op").map_err(refused)? {
            op_count += 1
        }
    }
    Ok(op_count)
}

/// The loop emitter of the sample split: records the one loop's trip, and at the end the split of the render with its needs.
pub(crate) struct SplitEmitter {
    /// The loop the split is cut at.
    lp: u32,
    /// The cut loops written so far (at most the one).
    cuts: Vec<CutLoop>,
    /// The finished split and needs, set by `finish`; `None` when the body is not that shape.
    pub(crate) done: Option<(SampleSplit, Needs)>,
}

impl SplitEmitter {
    /// An emitter for the split at `lp`.
    pub(crate) fn new(lp: u32) -> Self {
        SplitEmitter {
            lp,
            cuts: vec![],
            done: None,
        }
    }
}

impl LoopEmitter for SplitEmitter {
    fn emit(&mut self, f: &mut Frame, lp: u32) -> Result<(), Refusal> {
        emit_split(f, &mut self.cuts, lp)
    }
    fn finish(&mut self, f: &Frame, guard: Option<String>) -> Result<(), Refusal> {
        let split = assemble(f, &self.cuts, guard, self.lp)?;
        self.done = split.map(|split| (split, f.recorded_needs()));
        Ok(())
    }
    fn one_trip(&self) -> bool {
        true
    }
}

/// The split of a finished render, or `None` when the tail reads a value the head named or one
/// trip reads a head value
/// that is not on the loop's boundary.
fn assemble(
    f: &Frame,
    cuts: &[CutLoop],
    guard: Option<String>,
    lp: u32,
) -> Result<Option<SampleSplit>, Refusal> {
    let Some(cut) = cuts.first() else {
        return Ok(None);
    };
    let (start, end) = if guard.is_some() {
        (1, f.buf.lines.len() - 1)
    } else {
        (0, f.buf.lines.len())
    };
    let (pre, post) = (f.buf.slice(start, cut.mark), f.buf.slice(cut.mark, end));
    // every name the head declares, set or not: an item a library call fills is declared without a value
    let head = pre.declared_all();
    let post_mentions = post.reads_of(&head);
    if !post_mentions.is_empty() {
        return Ok(None);
    }
    let carry_count = cut.carries.len();
    let Some(mut live_ins) = live_values(f, lp, cut, &head)? else {
        return Ok(None);
    };
    let mut at = rebound_views(&pre, &mut live_ins);
    rebound_factors(f, (lp, carry_count), &pre, (&mut at, &mut live_ins))?;
    let sample_free = sample_free_lines(f, lp, carry_count, &live_ins, &pre)?;
    rebound_wide(f, &pre, (&mut at, &mut live_ins), &sample_free);
    refuse_wide_live_ins(f, &live_ins, &sample_free)?;
    let step = bound_again(&pre, &cut.step, &at.into_iter().collect::<Vec<_>>());
    let op_count = count_ops(f, lp)?;
    Ok(Some(SampleSplit {
        guard,
        pre,
        step,
        post,
        carries: cut.carries.clone(),
        live_ins,
        count: cut.count.clone(),
        stop: int(f, lp, "stop")?,
        index: cut.index.clone(),
        index_type: cut.itype.clone(),
        exit: cut.exit.clone(),
        speculative: speculative_step(f.ctx(), lp)?,
        op_count,
        exit_order: exit_order(f, lp)?,
        sample_free,
    }))
}
