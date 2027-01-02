//! Operations: scalar and tensor spellings, casts, integer calls and index clamps.
use super::{linalg, Frame, Node, Out, Span};
use crate::body::frame::namer::{Name, NameKind};
use crate::body::frame::needs::Need;
use crate::body::values::{component_index, literal_of, real_value, text_field};
use crate::body::{Class, OpKind};
use crate::ir::analysis::{held_class, Lives};
use crate::spell::{self};
use aether_contract::refuse::{nib, Refusal};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use safe::Scalar;

/// The text of the operation at position `p`: a statement bound ahead of the line (`Out::Bound`) or
/// the expression that
/// stands for it. The operation kinds are told apart by family: rolled folds, whole-value forms (a
/// value placed in its plane,
/// a raw block, a store), scalar spellings, and tensor spellings (library calls, rays, expression
/// methods).
pub fn op(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    // a product the plan gave to a guarded store is written at its select, under the select's condition
    if super::guarded::is_deferred(f, p)? {
        f.set_text(p, String::new());
        return Ok(Out::Bound);
    }
    op_written(f, p)
}

/// The text of the operation at `p`, written where it is asked for.
pub(super) fn op_written(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let kind = f.op_kind(p)?;
    if is_absorbed(f, p)? || super::guarded::is_spent_splat(f, p)? {
        f.set_text(p, String::new());
        return Ok(Out::Bound);
    }
    if let Some(out) = element_loop(f, p)? {
        return Ok(out);
    }
    if kind == OpKind::WarpSum {
        f.need(crate::body::frame::needs::Need::WarpSum);
        let value = f.text(f.opp(p)[0]).clone();
        let partial = if f.node(f.opp(p)[0]).rank() > 0 {
            format!("{value}.sum()")
        } else {
            value
        };
        return Ok(Out::Value(
            format!("hawk_abi::warp_sum<Real>(static_cast<Real>({partial}))"),
            None,
        ));
    }
    if let Some(out) = rolled_fold(f, p, kind)? {
        return Ok(out);
    }
    if kind == OpKind::Vec && (f.node(p).rank() == 2 || is_constant_table(f, p)) && rolls(f, p) {
        return assembled(f, p);
    }
    // a runtime-index read spells its own form of the plane it reads, so it records only what it embeds
    let args: Vec<String> = if matches!(
        kind,
        OpKind::ComponentAt
            | OpKind::Resident
            | OpKind::RayTri
            | OpKind::RayAabb
            | OpKind::RaySphere
    ) {
        f.opp(p).iter().map(|&q| f.peek(q).clone()).collect()
    } else {
        f.opp(p).iter().map(|&q| f.text(q).clone()).collect()
    };
    if let Some(out) = whole_value(f, p, kind, &args)? {
        return Ok(out);
    }
    if kind == OpKind::Transpose
        && is_read_by_products(f, p)
        && super::layout::is_held_proxy(f, &args[0])
    {
        // the plan's view of the held value, which each product reads through `product_operand`
        f.need(Need::Rt);
        return Ok(Out::Value(
            format!("aether::rt::transposed({})", args[0]),
            None,
        ));
    }
    let args = item_operands(f, p, kind, args)?;
    let ranks: Vec<usize> = f.opp(p).iter().map(|&q| f.node(q).rank()).collect();
    match scalar_text(f, p, kind, &args, &ranks)? {
        Some(text) => Ok(Out::Value(text, None)),
        None => tensor_value(f, p, kind, &args, &ranks),
    }
}

/// The operands of an operator expression as it takes them: a proxy past the threshold (a wide input, or a loop slot that
/// passes one on), which every other reader reads where it lies, is read here as the sample's item; a component read takes
/// the proxy as it is, and a linear-algebra operation its operands as they are bound. Each passes `Frame::held_operand`.
fn item_operands(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: Vec<String>,
) -> Result<Vec<String>, Refusal> {
    // a linear-algebra operation reads its operands through `linalg::operand`, a held value as its proxy
    if matches!(kind, OpKind::Component | OpKind::ComponentAt) || linalg::is_factor_kind(kind) {
        return Ok(args);
    }
    let mut operands = vec![];
    for (text, q) in args.into_iter().zip(f.opp(p).to_vec()) {
        if super::layout::is_held_proxy(f, &text) {
            return Err(nib(format!(
                "an operator expression ({kind}) over the held value {text}, which this target reads only by element or through a library call"
            )));
        }
        // a plane read through its proxy is made an item for an operator expression, whatever its size, on a wing that writes
        // such values flat (an operation that does not roll takes its operands whole); on another only past the thread's limit
        let whole = f.wing().facts.flat_loop_elements > 0 || !is_thread_item(f, q);
        let text = if f.is_lazy(q) && whole {
            format!("{text}.get()")
        } else {
            text
        };
        operands.push(f.held_operand(q, text));
    }
    Ok(operands)
}

/// Whether the product at `p` reads a held value that only a library call takes whole, itself or through its transpose: it is
/// rolled whatever its size.
fn reads_held_proxy(f: &Frame, p: usize) -> bool {
    f.opp(p).iter().any(|&q| {
        let read = match f.node(q).kind {
            Some(OpKind::Transpose) => f.opp(q)[0],
            _ => q,
        };
        super::layout::is_held_proxy(f, f.text(read))
    })
}

/// Whether every reader of the value at `p` is a product, which reads a transpose through its operand.
fn is_read_by_products(f: &Frame, p: usize) -> bool {
    !f.users(p).is_empty()
        && f.users(p)
            .iter()
            .all(|&(u, _)| matches!(f.node(u).kind, Some(OpKind::Mv | OpKind::Mm)))
}

/// A product or a vector reduction past the fold threshold, spelled as its `aether::rt` twin; none
/// for any other operation.
fn rolled_fold(f: &mut Frame, p: usize, kind: OpKind) -> Result<Option<Out>, Refusal> {
    let h = f.node(p).h;
    let shape = |slot: usize| f.node(f.opp(p)[slot]).ty.shape.clone();
    let (fold, size) = match kind {
        OpKind::Mv | OpKind::Mm => (shape(0).get(1).copied().unwrap_or(0), f.node(p).numel()),
        OpKind::Dot | OpKind::Sum | OpKind::Norm if shape(0).len() == 1 => (shape(0)[0], 1),
        _ => (0, 0),
    };
    let held = matches!(kind, OpKind::Mv | OpKind::Mm) && reads_held_proxy(f, p);
    let rolled = held
        || fold + size > 0
            && crate::ir::analysis::fold_rolled(
                f.ctx(),
                h,
                roll_above(f, p) as i64,
                f.unit.build.fold_form.name(),
            )?;
    if !rolled {
        return Ok(None);
    }
    if matches!(kind, OpKind::Dot | OpKind::Sum | OpKind::Norm) {
        return rolled_reduction(f, p, kind).map(Some);
    }
    rolled_product(f, p, kind).map(Some)
}

/// The operations that are written as a whole, whatever their rank: a value placed in its plane,
/// the full sum of a matrix, a
/// raw block, a refused least-squares solve, a store at a runtime index. None for any other kind.
fn whole_value(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: &[String],
) -> Result<Option<Out>, Refusal> {
    // a value placed in its plane: the host text has no planes, so the value is its own text and is
    // never named
    if let Some(leaf) = linalg::held_plane_of(f, p)? {
        return held(f, p, leaf).map(Some);
    }
    if kind == OpKind::Resident && f.placed {
        return super::placed::resident(f, p).map(Some);
    }
    if kind == OpKind::Resident {
        // not placed (a device text, or a host text without lane planes): the value is its own text
        f.record_read(f.opp(p)[0]);
        f.set_text(p, args[0].clone());
        return Ok(Some(Out::Bound));
    }
    if kind == OpKind::Sum && f.node(f.opp(p)[0]).rank() == 2 {
        return matrix_sum(f, p).map(Some);
    }
    if matches!(
        kind,
        OpKind::Lstsq | OpKind::LstsqGramSolve | OpKind::LstsqInfo
    ) {
        return Err(nib(format!(
            "op {kind}: least squares is lowered by raptor.wings.base.lstsq before the seam"
        )));
    }
    if matches!(kind, OpKind::SetComponentAt | OpKind::AddAt) {
        return super::stores::storeplan::store(f, p).map(Some);
    }
    Ok(None)
}

/// Writes, in a banded unit, the fused add of a product, and `exp`, `sin` and `cos`: the raw twin when every reader takes a raw band, the
/// shared `sincos` of a sine and cosine of one operand at the top scope, else none (the plain math call).
fn banded_special(f: &mut Frame, p: usize, kind: OpKind, args: &[String]) -> Option<String> {
    if f.banded() && args.len() == 2 {
        if let Some(text) = literal_op(f, p, kind, args) {
            return Some(text);
        }
        if kind == OpKind::Add {
            return fused_add(f, p, args);
        }
    }
    if !f.banded() || args.len() != 1 {
        return None;
    }
    if matches!(kind, OpKind::Sin | OpKind::Cos) {
        if let Some((sin, cos)) = banded_sincos(f, p, kind, &args[0]) {
            return Some(if kind == OpKind::Sin { sin } else { cos });
        }
    }
    let float = matches!(f.node(p).ty.dtype.as_str(), "f64" | "f32");
    let users = f.users(p);
    let twin = float
        && !users.is_empty()
        && users
            .iter()
            .all(|&(u, _)| f.node(u).kind.is_some_and(spell::raw_reader));
    if twin {
        spell::banded_raw_twin(kind, &args[0])
    } else {
        None
    }
}

/// `x <op> c` with exactly one real literal operand, by its exact class (see `spell::literal_op`).
fn literal_op(f: &Frame, p: usize, kind: OpKind, args: &[String]) -> Option<String> {
    if !matches!(kind, OpKind::Add | OpKind::Sub | OpKind::Mul | OpKind::Div) {
        return None;
    }
    let ops = f.opp(p);
    match (real_value(f, ops[0]), real_value(f, ops[1])) {
        (Some(c), None) => spell::literal_op(kind, &args[1], c, true),
        (None, Some(c)) => spell::literal_op(kind, &args[0], c, false),
        _ => None,
    }
}

/// `a*b + c` (either order) as the fused intake `fma(a, b, c)`: a float add whose product has this add alone as
/// reader, is not named, and has no literal factor, and whose addend is a plane read or a normalised result (a door); else none
/// (the add is left to the raw chain, the plain operator).
fn fused_add(f: &mut Frame, p: usize, args: &[String]) -> Option<String> {
    if !matches!(f.node(p).ty.dtype.as_str(), "f64" | "f32") {
        return None;
    }
    let float =
        |q: usize| matches!(f.node(q).ty.dtype.as_str(), "f64" | "f32") && f.node(q).rank() == 0;
    for j in 0..2 {
        let (prod, addend) = (f.opp(p)[j], f.opp(p)[1 - j]);
        let operands = f.opp(prod).clone();
        let n = f.node(addend);
        let door = n.class == Class::Op && n.kind.is_some_and(spell::banded_door);
        if f.node(prod).kind != Some(OpKind::Mul)
            || operands.len() != 2
            || f.fanout(prod) != 1
            || f.is_declared(f.peek(prod))
            || operands.iter().any(|&o| f.node(o).class == Class::Const)
            || !(matches!(n.class, Class::Leaf | Class::At) || door)
            || !float(addend)
        {
            continue;
        }
        let (a, b) = (f.text(operands[0]).clone(), f.text(operands[1]).clone());
        return Some(spell::banded_fma(&a, &b, &args[1 - j]));
    }
    None
}

/// The names of the shared sine and cosine of the operand of the sine or cosine at `p`: bound the first time one of the
/// pair is reached; none when the node is not one of a pair at the top scope.
fn banded_sincos(f: &mut Frame, p: usize, kind: OpKind, arg: &str) -> Option<(String, String)> {
    let top = f.walk_count();
    let operand = f.opp(p)[0];
    let partner = if kind == OpKind::Sin {
        OpKind::Cos
    } else {
        OpKind::Sin
    };
    let paired = (0..top)
        .any(|q| f.node(q).kind == Some(partner) && f.opp(q)[0] == operand && f.is_outside(q));
    if p >= top || !f.is_outside(p) || !paired {
        return None;
    }
    if let Some((_, s, c)) = f.sincos.iter().find(|e| e.0 == operand) {
        return Some((s.clone(), c.clone()));
    }
    let k = f.sincos.len();
    let (sin, cos) = (format!("hawk_sin{k}"), format!("hawk_cos{k}"));
    let [bind, call] = spell::banded_sincos(&sin, &cos, arg);
    f.emit_bare(bind);
    f.emit(call);
    f.sincos.push((operand, sin.clone(), cos.clone()));
    Some((sin, cos))
}

/// Refuses, in a banded unit, the operations whose banded spelling is not written: an explicit fma.
fn refuse_banded_forms(f: &Frame, kind: OpKind) -> Result<(), Refusal> {
    if !f.banded() {
        return Ok(());
    }
    if kind == OpKind::Fma {
        return Err(nib("a banded fma (the fused form)"));
    }
    Ok(())
}

/// The text of a scalar operation (every operand of rank 0, or the index clamp, sign and cast of
/// one scalar); none when the
/// operation is a tensor one.
fn scalar_text(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: &[String],
    ranks: &[usize],
) -> Result<Option<String>, Refusal> {
    let rank = f.node(p).rank();
    let dtype = f.node(p).ty.dtype.clone();
    if kind == OpKind::ClampIndex && rank == 0 {
        return Ok(Some(clamp_index_text(f, p, args)?));
    }
    if kind == OpKind::Sign && rank == 0 && ranks == [0] {
        return Ok(Some(sign_text(f, &args[0])));
    }
    if kind == OpKind::Cast && rank == 0 && ranks == [0] {
        let source = f.node(f.opp(p)[0]).ty.dtype.clone();
        let mut used = vec![];
        let text = spell::cast_op(&args[0], &dtype, &source, &mut used)?;
        f.hold_needs(p, &used);
        return Ok(Some(text));
    }
    refuse_banded_forms(f, kind)?;
    if rank == 0 && ranks.iter().all(|&r| r == 0) {
        if let Some(text) = banded_special(f, p, kind, args) {
            return Ok(Some(text));
        }
    }
    if rank == 0 && ranks.iter().all(|&r| r == 0) {
        let mut used = vec![];
        let text = spell::scalar_op(kind, args, &dtype, &mut used)?;
        f.hold_needs(p, &used);
        return Ok(Some(text));
    }
    Ok(None)
}

/// An index clamp of a scalar: the library call, or, where one range test of the group's span
/// proves every read of the group
/// in range, the plain read guarded by that test.
fn clamp_index_text(f: &mut Frame, p: usize, args: &[String]) -> Result<String, Refusal> {
    f.need(Need::Integers);
    let integer = crate::spell::index_integer(&f.node(p).ty.dtype)?;
    let held = format!(
        "aether::integer::clampIndex<{integer}>({})",
        args.join(", ")
    );
    Ok(match f.span(p) {
        None => held,
        Some(Span { base, lo, hi }) => {
            let b = format!("static_cast<{integer}>({})", f.text(base));
            format!("(__builtin_expect(({b} >= static_cast<{integer}>({})) & ({b} < {} - static_cast<{integer}>({hi})), 1) ? {} : {held})", -lo, args[1], args[0])
        }
    })
}

/// The sign of a scalar: it maps NaN to itself (the argument is read twice, so it is held in a name
/// unless it is one).
fn sign_text(f: &mut Frame, arg: &str) -> String {
    let is_name = arg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !arg.starts_with(|c: char| c.is_ascii_digit());
    let x = if is_name {
        arg.to_string()
    } else {
        f.hoist(arg.to_string())
    };
    format!("(aether::math::isnan({x}) ? {x} : aether::math::sign({x}))")
}

/// Whether an operand text is the lane proxy of a placed value.
fn is_proxy(f: &Frame, text: &str) -> bool {
    f.proxies.iter().any(|x| x.name == text)
}

/// The text of an operation over tensors: a library call, a ray primitive, a read at a runtime
/// index, an element read, an
/// expression method, or the tensor spelling.
fn tensor_value(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: &[String],
    ranks: &[usize],
) -> Result<Out, Refusal> {
    let h = f.node(p).h;
    if linalg::is_factor_kind(kind) {
        return linalg::op(f, p, kind);
    }
    if matches!(kind, OpKind::RayTri | OpKind::RayAabb | OpKind::RaySphere) {
        return Ok(Out::Value(ray_call(f, p, kind, args, ranks)?, None));
    }
    if kind == OpKind::ComponentAt {
        return super::stores::rtstore::component_at(f, p);
    }
    // a placed value is an aether expression to the whole-value ops; a static element read reads it
    // by element
    if kind == OpKind::Component && args.first().is_some_and(|a| is_proxy(f, a)) {
        let index = component_index(f.ctx(), h)?;
        return Ok(Out::Value(
            format!("{}.at({})", args[0], join_index(&index)),
            None,
        ));
    }
    // a tile proxy's expression is a view made by value, which a library node keeps by reference: like every operand that is
    // not a name it is held in a local first
    let mut held = vec![];
    for (a, q) in args.iter().zip(f.opp(p).to_vec()) {
        held.push(if is_proxy(f, a) && kind != OpKind::Component {
            f.held_operand(q, format!("{a}.expr()"))
        } else {
            a.clone()
        });
    }
    let args = held;
    if let Some(text) = expression_method(kind, &args, ranks) {
        return Ok(Out::Value(text, None));
    }
    spell_tensor(f, p, kind, &args, ranks)
}

/// The integers of a static index spelled as C++ arguments: `2` or `1, 2`.
fn join_index(index: &[i64]) -> String {
    index
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The tensor spelling of an operation. A static read of a mutable plane served in place is named
/// where it stands, ahead of
/// the stores.
fn spell_tensor(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: &[String],
    ranks: &[usize],
) -> Result<Out, Refusal> {
    let h = f.node(p).h;
    let (dtype, shape) = (f.node(p).ty.dtype.clone(), f.node(p).ty.shape.clone());
    let component = if kind == OpKind::Component {
        component_index(f.ctx(), h)?
    } else {
        vec![]
    };
    let source = f.opp(p).first().copied();
    if kind == OpKind::Component {
        let at: Vec<usize> = component.iter().map(|&k| k as usize).collect();
        if let Some(text) = super::layout::held_component(f, &args[0], &at) {
            return Ok(Out::Value(text, None));
        }
    }
    let lazy_source = if kind == OpKind::Component {
        source
            .filter(|&q| f.is_lazy(q))
            .map(|q| text_field(f.ctx(), f.node(q).h, "role").is_ok_and(|role| role == "mutable"))
    } else {
        None
    };
    let op = spell::TensorOp {
        kind,
        args,
        ranks,
        dtype: &dtype,
        shape: &shape,
        component: &component,
        lazy_source,
    };
    // a parameter of a function is an item with no sample: its component is read by position alone
    let of_param =
        kind == OpKind::Component && source.is_some_and(|q| f.node(q).class == Class::Param);
    let text = if of_param {
        let ks: Vec<String> = component.iter().map(i64::to_string).collect();
        format!("{}.get<{}>()", op.args[0], ks.join(", "))
    } else {
        spell::tensor_op(&op, &mut |t| f.hoist(t))?
    };
    if lazy_source == Some(true) && !f.nodes().any(|n| n.class == Class::Loop) {
        let name = text_field(f.ctx(), f.node(f.opp(p)[0]).h, "name")?;
        if super::stores::rtstore::plane_is_stored(f, &name)? {
            return Ok(super::stores::rtstore::named_before_store(f, p, &text));
        }
    }
    Ok(Out::Value(text, None))
}

/// One index clamp read at `base + offset`, by its own position.
struct ClampRead {
    /// The position of the clamp.
    at: usize,
    /// The position of the runtime base of the index.
    base: usize,
    /// The static offset added to the base.
    offset: i64,
}

/// The clamp reads that share one base position and one bound position.
struct ClampGroup {
    /// The position of the base the group shares.
    base: usize,
    /// The position of the bound the index is clamped to.
    bound: usize,
    /// The reads of the group, in walk order.
    reads: Vec<ClampRead>,
}

/// The `clamp_index` reads at `base + c` (c a static integer) that share `base` and the bound, two
/// or more per group: each maps to
/// (base position, min c, max c) of its group, by its own position.
pub fn clamp_spans(
    ctx: RxCtxPtr,
    nodes: &[Node],
    opp: &[Vec<usize>],
) -> Result<Vec<Option<Span>>, Refusal> {
    let int = |q: usize| -> Result<Option<i64>, Refusal> {
        if nodes[q].class != Class::Const {
            return Ok(None);
        }
        Ok(match literal_of(ctx, nodes[q].h)? {
            Scalar::Int(v) => Some(v),
            _ => None,
        })
    };
    let mut groups: Vec<ClampGroup> = vec![];
    for (p, n) in nodes.iter().enumerate() {
        if n.kind != Some(OpKind::ClampIndex) {
            continue;
        }
        let (index, bound) = (opp[p][0], opp[p][1]);
        let (mut base, mut offset) = (index, 0i64);
        if matches!(nodes[index].kind, Some(OpKind::Add | OpKind::Sub)) && opp[index].len() == 2 {
            let (a, b) = (opp[index][0], opp[index][1]);
            let add = nodes[index].kind == Some(OpKind::Add);
            if let Some(c) = int(b)? {
                (base, offset) = (a, if add { c } else { -c })
            } else if add {
                if let Some(c) = int(a)? {
                    (base, offset) = (b, c)
                }
            }
        }
        let read = ClampRead {
            at: p,
            base,
            offset,
        };
        match groups
            .iter_mut()
            .find(|g| (g.base, g.bound) == (base, bound))
        {
            Some(group) => group.reads.push(read),
            None => groups.push(ClampGroup {
                base,
                bound,
                reads: vec![read],
            }),
        }
    }
    let mut spans = vec![None; nodes.len()];
    for group in groups.iter().filter(|g| g.reads.len() >= 2) {
        let offsets = group.reads.iter().map(|r| r.offset);
        let (lo, hi) = (offsets.clone().min().unwrap(), offsets.max().unwrap());
        for read in &group.reads {
            spans[read.at] = Some(Span {
                base: read.base,
                lo,
                hi,
            })
        }
    }
    Ok(spans)
}

/// The whole-value operations of aether's expressions that are one method or free function over the
/// operand texts:
/// the quaternion calls, the vector views and the component-wise quotient of two tensors. None for
/// any other kind.
fn expression_method(kind: OpKind, args: &[String], ranks: &[usize]) -> Option<String> {
    let method0 = match kind {
        OpKind::QuatConj => "quatConj",
        OpKind::QuatRecip => "quatReciprocal",
        OpKind::AsPure => "asPureQuaternion",
        OpKind::AsVec3 => "asBack3DVector",
        _ => "",
    };
    let method1 = match kind {
        OpKind::QuatMul => "quatMul",
        OpKind::QuatRotate => "quatRotate",
        _ => "",
    };
    match (args.len(), kind) {
        (1, _) if !method0.is_empty() => Some(format!("{}.{method0}()", args[0])),
        (2, _) if !method1.is_empty() => Some(format!("{}.{method1}({})", args[0], args[1])),
        (2, OpKind::Div) if ranks[0] > 0 && ranks[1] > 0 => {
            Some(format!("aether::cwiseDiv({}, {})", args[0], args[1]))
        }
        _ => None,
    }
}

/// A product past the fold threshold, as its `aether::rt` twin written into a fresh item ahead of
/// the line that uses it.
/// A transposed operand is read through its own operand, so the transposed value is never built.
fn rolled_product(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    let out = linalg::fresh_item(f, p)?;
    let (left, right) = (
        product_operand(f, f.opp(p)[0])?,
        product_operand(f, f.opp(p)[1])?,
    );
    let twin = if kind == OpKind::Mv {
        "matVecItems"
    } else {
        "matMat"
    };
    f.need(Need::Rt);
    f.emit(format!("aether::rt::{twin}({out}, {left}, {right});"));
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// A fold over a vector past the threshold, as its `aether::rt` twin reading its operands per
/// sample.
fn rolled_reduction(f: &mut Frame, p: usize, kind: OpKind) -> Result<Out, Refusal> {
    let mut operands = vec![];
    for k in 0..f.opp(p).len() {
        let q = f.opp(p)[k];
        let arg = f.text(q).clone();
        operands.push(linalg::operand(f, q, &arg)?)
    }
    f.need(Need::Rt);
    Ok(Out::Value(
        format!("aether::rt::{kind}({})", operands.join(", ")),
        None,
    ))
}

/// The full reduction of a matrix: past the fold threshold `aether::rt::sum` reading the matrix where it lies, else the
/// Frobenius inner product with a matrix of ones, which is held once ahead of the line.
fn matrix_sum(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let q = f.opp(p)[0];
    if is_wide_matrix(f, q) {
        let arg = f.text(q).clone();
        let operand = linalg::operand(f, q, &arg)?;
        f.need(Need::Rt);
        return Ok(Out::Value(format!("aether::rt::sum({operand})"), None));
    }
    let ty = f.node(q).ty.clone();
    let extents = ty
        .shape
        .iter()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let one = super::placed::cast("1", &ty.dtype)?;
    let ones = f.hoist(format!(
        "aether::constant<aether::extents<{extents}>>({one})"
    ));
    Ok(Out::Value(format!("{}.matDot({ones})", f.text(q)), None))
}

/// An operand of a rolled product as a per-sample operand: a transpose is `aether::rt::transposed`
/// of its operand.
fn product_operand(f: &mut Frame, q: usize) -> Result<String, Refusal> {
    if f.node(q).kind == Some(OpKind::Transpose) {
        let inner = product_operand(f, f.opp(q)[0])?;
        f.need(Need::Rt);
        return Ok(format!("aether::rt::transposed({inner})"));
    }
    let arg = f.text(q).clone();
    linalg::library_operand(f, q, &arg)
}

/// A matrix built from more entries than the fold threshold, or a vector of that many constants. Entries that are all
/// constants are a table of static storage (`hawk_tb<position>`, row-major) read where it lies; any other entries are stored
/// into a fresh item, one statement each.
fn assembled(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    if is_constant_table(f, p) {
        return table(f, p);
    }
    let out = linalg::fresh_item(f, p)?;
    let columns = f.node(p).ty.shape[1];
    for (k, &entry) in f.opp(p).clone().iter().enumerate() {
        let slot = super::layout::proxy_element(f, &out, &k.to_string())
            .unwrap_or_else(|| format!("{out}({}, {})", k / columns, k % columns));
        let line = format!("{slot} = {};", f.text(entry));
        f.emit(line);
    }
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// Whether the matrix or vector at `p`, built from more entries than the fold threshold, is all constants: a table of static
/// storage.
fn is_constant_table(f: &Frame, p: usize) -> bool {
    !f.banded() && f.opp(p).iter().all(|&q| f.node(q).class == Class::Const)
}

/// Whether the value at `q` is a table of truths every reader of which reads by element (the condition of a select written
/// by a loop over its elements): it is indexed where it lies. A reader written as one expression takes the table as an item.
fn is_truth_table(f: &Frame, q: usize) -> Result<bool, Refusal> {
    if !(f.node(q).kind == Some(OpKind::Vec)
        && f.node(q).ty.dtype == "bool"
        && rolls(f, q)
        && is_constant_table(f, q))
    {
        return Ok(false);
    }
    for &(u, _) in f.users(q) {
        if !(is_written_straight(f, u)? || is_fused(f, u)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A matrix or vector of constants as `static const <element> hawk_tb<position>[<elements>] = {...};`: a real one read through
/// `aether::itemAt`, a table of truths indexed where an element loop reads it.
fn table(f: &mut Frame, p: usize) -> Result<Out, Refusal> {
    let mut entries = vec![];
    for &q in f.opp(p) {
        entries.push(f.text(q).clone());
    }
    let element = match f.node(p).ty.dtype.as_str() {
        "f64" | "f32" => "Real",
        "bool" => "bool",
        d => return Err(nib(format!("a table of constants of dtype {d}"))),
    };
    let name = format!("hawk_tb{p}");
    f.declare_table(Name::new(name.clone(), NameKind::Table), element, &entries);
    if is_truth_table(f, p)? {
        f.set_text(p, name);
        return Ok(Out::Bound);
    }
    // a table of truths read whole is an item of truths, which the library's select takes as its condition
    let out = if element == "bool" {
        let item = format!(
            "aether::Item<bool, {}>",
            linalg::extents(&f.node(p).ty.shape)
        );
        let out = f.names.fresh_item();
        let text = out.text.clone();
        let value = format!("aether::itemAt<{item}>({name})");
        f.declare_as(out, format!("{item}&"), Some(&value));
        text
    } else {
        linalg::item_in_place(f, p, &name)?
    };
    f.set_text(p, out);
    Ok(Out::Bound)
}

/// Whether an operation (by handle) is a product or a fold the threshold and the form spell as its
/// `aether::rt` twin.
pub(super) fn is_rolled_handle(f: &Frame, h: u32) -> bool {
    if !safe::class_is(f.ctx(), h, "Op").unwrap_or(false) {
        return false;
    }
    if !OpKind::of(f.ctx(), h).is_ok_and(|kind| {
        matches!(
            kind,
            OpKind::Mv | OpKind::Mm | OpKind::Dot | OpKind::Sum | OpKind::Norm
        )
    }) {
        return false;
    }
    // a value a loop's scope holds is at its slot, as it is where it is spelled
    let limit = f.pos_of(h).map_or(f.unit.build.form.rolled_fold_min, |p| {
        roll_above(f, p) as i64
    });
    crate::ir::analysis::fold_rolled(f.ctx(), h, limit, f.unit.build.fold_form.name())
        .unwrap_or(false)
}

/// Whether the operation at a position is a rolled product (which reads its transposed operands
/// through them).
pub(super) fn is_rolled_product(f: &Frame, p: usize) -> bool {
    matches!(f.node(p).kind, Some(OpKind::Mv | OpKind::Mm))
        && (is_rolled_handle(f, f.node(p).h) || reads_held_proxy(f, p))
}

/// Whether a value is read only through the operand it hides: a transpose every reader of which is
/// a rolled product or a held plane's copy (which
/// read through it), or the identity matrix a solve replaces by an inverse. No statement renders
/// such a value.
pub(super) fn is_absorbed(f: &Frame, p: usize) -> Result<bool, Refusal> {
    if f.node(p).class != Class::Op || f.users(p).is_empty() {
        return Ok(false);
    }
    let kind = f.op_kind(p)?;
    if kind == OpKind::Transpose {
        let mut through = f.users(p).len() == f.fanout(p);
        for &(u, _) in f.users(p) {
            // an element loop reads a wide transpose through its operand
            through &= is_rolled_product(f, u)
                || linalg::held_plane_of(f, u)?.is_some()
                || is_wide_transpose(f, p) && (is_written_straight(f, u)? || is_fused(f, u)?);
        }
        return Ok(through);
    }
    if kind == OpKind::Vec && linalg::is_identity(f, p)? {
        return Ok(f.users(p).len() == f.fanout(p)
            && f.users(p)
                .iter()
                .all(|&(u, slot)| slot == 1 && f.node(u).kind == Some(OpKind::LuSolve)));
    }
    Ok(false)
}

/// A ray primitive: the library returns its four values by value, held once, and the node is the
/// item of them. A vector operand
/// goes in as a per-sample operand the library reads by element; a rank-0 one as it is.
fn ray_call(
    f: &mut Frame,
    p: usize,
    kind: OpKind,
    args: &[String],
    ranks: &[usize],
) -> Result<String, Refusal> {
    let function = match kind {
        OpKind::RayTri => "rayTriangle",
        OpKind::RayAabb => "rayAabb",
        _ => "raySphere",
    };
    let element = match f.node(p).ty.dtype.as_str() {
        "f64" | "f32" => "Real",
        d => return Err(nib(format!("a ray over dtype {d}"))),
    };
    let mut spelled = vec![];
    for (k, arg) in args.iter().enumerate() {
        spelled.push(if ranks[k] > 0 {
            linalg::library_operand(f, f.opp(p)[k], arg)?
        } else {
            f.record_read(f.opp(p)[k]);
            arg.clone()
        })
    }
    f.need(Need::Geometry);
    let held = f.hoist(format!(
        "aether::geometry::{function}<{element}>({})",
        spelled.join(", ")
    ));
    Ok(format!(
        "aether::Item<{element}, 4>{{{}}}",
        (0..4)
            .map(|k| format!("{held}.v[{k}]"))
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// Whether the value at `p` is an elementwise operation or select past the fold threshold, over operands that are scalars or
/// of its own shape, of rank 1 or 2: each of its elements is one scalar expression of its operands' elements.
fn is_wide_elementwise(f: &Frame, p: usize) -> bool {
    let n = f.node(p);
    let fits = matches!(n.rank(), 1 | 2) && rolls(f, p);
    if !fits || f.banded() || f.group_phase {
        return false;
    }
    let scalar = match (&n.class, n.kind) {
        // a splat is one scalar at every index
        (Class::Select, _) | (Class::Op, Some(OpKind::Splat)) => true,
        (Class::Op, Some(OpKind::Outer)) => return is_outer_of_vectors(f, p),
        (Class::Op, Some(OpKind::Transpose)) => return is_wide_transpose(f, p),
        (Class::Op, Some(kind)) => spell::vocabulary::row(
            kind,
            n.ops.len(),
            spell::vocabulary::ValueClass::of(&n.ty.dtype),
        )
        .is_some(),
        _ => false,
    };
    scalar
        && f.opp(p).iter().all(|&q| {
            let operand = &f.node(q).ty.shape;
            operand.is_empty() || *operand == n.ty.shape
        })
}

/// Whether the value at `p` is the transpose of a matrix past the thread's limit: element `k` of it is the operand's element at
/// the swapped index. A smaller transpose keeps the forms it had.
/// The limit is the plan's placement (a matrix past it is held or a view), not the rolling rule, so it is not `roll_above`.
fn is_wide_transpose(f: &Frame, p: usize) -> bool {
    if f.node(p).kind != Some(OpKind::Transpose) {
        return false;
    }
    let shape = &f.node(p).ty.shape;
    let operand = &f.node(f.opp(p)[0]).ty.shape;
    shape.len() == 2
        && f.node(p).numel() > f.thread_elements_max
        && operand[..] == [shape[1], shape[0]]
}

/// Whether the value at `p` is the outer product of two vectors, whose lengths are its two extents.
fn is_outer_of_vectors(f: &Frame, p: usize) -> bool {
    let lengths: Vec<Vec<usize>> = f
        .opp(p)
        .iter()
        .map(|&q| f.node(q).ty.shape.clone())
        .collect();
    lengths.len() == 2
        && lengths.iter().all(|l| l.len() == 1)
        && [lengths[0][0], lengths[1][0]] == f.node(p).ty.shape[..]
}

/// Whether every element of the operand at `q` can be read by a loop over its elements: a scalar, a vector or a value of at
/// most `thread_elements_max` elements (an item of the thread), a plane leaf other than a mutable one, a team read, a held value, a
/// matrix of entries, a product or a library result, or an elementwise value whose operands all can.
fn reads_by_element(f: &Frame, q: usize) -> bool {
    let n = f.node(q);
    if n.rank() == 0
        || matches!(n.class, Class::TeamRead)
        || n.kind == Some(OpKind::Resident)
        || is_thread_item(f, q)
    {
        return true;
    }
    // a carry the held plan keeps in a plane is read in its slice
    if n.class == Class::LoopCarry {
        return linalg::lies_in_plane(f, f.text(q)).is_ok_and(|lies| lies);
    }
    if n.class == Class::Leaf {
        // a mutable plane is read by element where it is read at its value when the launch starts: an elementwise loop reads
        // each element before any store of that element
        let at_start = text_field(f.ctx(), n.h, "kind").is_ok_and(|kind| kind == "prior_read");
        return text_field(f.ctx(), n.h, "role").is_ok_and(|role| match role.as_str() {
            "mutable" => at_start,
            "uniform" | "nsamples" => false,
            _ => true,
        });
    }
    // a matrix of entries past the threshold is an item of its own: a table of constants, or the item its entries are
    // stored into; a vector of constants is its table too
    let assembled = n.kind == Some(OpKind::Vec) && (n.rank() == 2 || is_constant_table(f, q));
    if assembled || is_rolled_product(f, q) || n.kind.is_some_and(linalg::is_item_result) {
        return true;
    }
    is_wide_elementwise(f, q) && f.opp(q).iter().all(|&o| reads_by_element(f, o))
}

/// Whether the thread keeps the value at `q` as an item of its own: a vector of any length, which the held plan leaves to the
/// thread, or a value of at most `thread_elements_max` elements.
pub(super) fn is_thread_item(f: &Frame, q: usize) -> bool {
    f.node(q).rank() == 1 || f.node(q).numel() <= f.thread_elements_max
}

/// The elements above which an element loop over the value at `p` is rolled, the one rule every site asks. A value the thread
/// keeps (the plan puts it in no plane) is written flat, one statement per element, up to `thread_elements_max`; a value that
/// lies in a plane (an input, a team read, a resident, a carry), that the plan holds, or that reads an operand of more than
/// `thread_elements_max` elements rolls from `rolled_fold_min`. How far a value the thread keeps is written flat is the wing's
/// fact `flat_loop_elements`; a wing that states 0 rolls from `rolled_fold_min` alone.
pub(super) fn roll_above(f: &Frame, p: usize) -> usize {
    let fold_min = f.unit.build.form.rolled_fold_min as usize;
    let in_plane = matches!(
        f.node(p).class,
        Class::Leaf | Class::LoopCarry | Class::TeamRead
    ) || f.node(p).kind == Some(OpKind::Resident);
    // an operation reading an operand past the thread's limit loops over what it reads, a product of a small value included
    let reads_wide = f
        .opp(p)
        .iter()
        .any(|&q| f.node(q).numel() > f.thread_elements_max);
    if in_plane || reads_wide || tied_to_held(f, p) {
        fold_min
    } else {
        fold_min.max(usize::try_from(f.wing().facts.flat_loop_elements).unwrap_or(0))
    }
}

/// Whether the plan holds the value at `p`, or it reads a held value (a `resident` of a plane) through any chain of operands: a
/// loop over it reads the plane by element, so it rolls whatever its size. A refusal of the door is the next honest question's to
/// report, as `held_resident` leaves it. The answer is the graph's, so it is kept by node, for a loop scope's slot too: asked
/// afresh at every read, a body whose values each read the one before twice costs two to the power of its depth.
fn tied_to_held(f: &Frame, p: usize) -> bool {
    let node = f.node(p).h;
    if let Some(&known) = f.settled.tied.borrow().get(&node) {
        return known;
    }
    let held = linalg::held_resident_of(f, p).ok().flatten().is_some();
    let tied = held
        || f.opp(p)
            .iter()
            .any(|&q| f.node(q).kind == Some(OpKind::Resident) || tied_to_held(f, q));
    f.settled.tied.borrow_mut().insert(node, tied);
    tied
}

/// Whether an element loop over the value at `p` is rolled (see `roll_above`).
pub(super) fn rolls(f: &Frame, p: usize) -> bool {
    f.node(p).numel() > roll_above(f, p)
}

/// Where the held plan has the value at `p` live. A matrix of at most `thread_elements_max` elements, or a value of rank below
/// two, is the writer's own to place (`Lives::Thread`); a larger one is the plan's, asked of the door once.
pub(super) fn lives(f: &Frame, p: usize) -> Result<Lives, Refusal> {
    let n = f.node(p);
    // a loop's own carry or index is no node of the sinks' graph; every value its body computes is, and the plan places it
    let loop_own =
        f.slot.contains_key(&n.h) && matches!(n.class, Class::LoopCarry | Class::LoopIndex);
    if n.rank() < 2 || n.numel() <= f.thread_elements_max || loop_own {
        return Ok(Lives::Thread);
    }
    if let Some(&found) = f.lives.borrow().get(&n.h) {
        return Ok(found);
    }
    let found = held_class(f.ctx(), f.sinks(), &f.held_stage(), n.h)?;
    f.lives.borrow_mut().insert(n.h, found);
    Ok(found)
}

/// Whether the store at `u` is a store or copy of a whole value into a team plane, which writes each element it reads.
fn is_team_store(f: &Frame, u: usize) -> bool {
    matches!(f.node(u).class, Class::TeamStore | Class::TeamCopy)
}

/// Whether the only reader of the value at `p` is a team store of it whole.
fn is_stored_into_team(f: &Frame, p: usize) -> bool {
    f.users(p).len() == 1
        && f.fanout(p) == 1
        && f.users(p)
            .iter()
            .all(|&(u, slot)| slot == 0 && is_team_store(f, u))
}

/// The answers of `is_written_straight` and `is_fused` for the nodes of the walk. Both ask the same question again down the
/// readers to the sink for every node, so a chain would cost the square of its depth. Nothing they read changes during a
/// render: the walk's rows, the plan, the unit and the wing's facts are fixed, a frame's group phase is set once before the first
/// line, and the open loop scopes and the texts written so far are not read for a node of the walk: the operands and the readers
/// of a walk node are walk nodes, a loop's carries and indices are slots of a scope and never one of them, and a product's
/// text is read only for a matrix product of more than 64 elements that no held plane places (a frame value and a guarded
/// store's product have none), which the render refuses by name
/// at that node. A slot of a loop scope is not kept: its position is the next scope's.
#[derive(Default)]
pub(crate) struct Settled {
    /// `is_fused` by position of the walk.
    fused: std::cell::RefCell<Vec<Option<bool>>>,
    /// `is_written_straight` by position of the walk.
    straight: std::cell::RefCell<Vec<Option<bool>>>,
    /// `tied_to_held` by node, of the walk and of every loop scope.
    tied: std::cell::RefCell<std::collections::HashMap<u32, bool>>,
}

impl Settled {
    /// No answer yet for any of the `walk_nodes` nodes of the walk.
    pub(crate) fn new(walk_nodes: usize) -> Self {
        Settled {
            fused: std::cell::RefCell::new(vec![None; walk_nodes]),
            straight: std::cell::RefCell::new(vec![None; walk_nodes]),
            tied: std::cell::RefCell::default(),
        }
    }
}

/// The answer of `ask` for the node `p`, kept for a node of the walk (see `Settled`).
fn settled(
    f: &Frame,
    p: usize,
    answers: fn(&Settled) -> &std::cell::RefCell<Vec<Option<bool>>>,
    ask: fn(&Frame, usize) -> Result<bool, Refusal>,
) -> Result<bool, Refusal> {
    let answers = answers(&f.settled);
    if let Some(Some(known)) = answers.borrow().get(p) {
        return Ok(*known);
    }
    let answer = ask(f, p)?;
    if let Some(slot) = answers.borrow_mut().get_mut(p) {
        *slot = Some(answer);
    }
    Ok(answer)
}

/// Whether the elementwise value at `p` is written straight into the plane of its only reader, a store of the whole value:
/// one rolled loop over its elements, its elementwise operands computed inside that loop. A matrix past the thread's limit is
/// so when the plan says STRAIGHT, a smaller one when its operands all read by element.
fn is_written_straight(f: &Frame, p: usize) -> Result<bool, Refusal> {
    settled(f, p, |s| &s.straight, written_straight_now)
}

/// Whether the elementwise value at `p` is computed inside the loop of the value it feeds: every reader is written by
/// element (straight into a store, or itself computed in such a loop). A matrix past the thread's limit is so when the plan
/// says AT_READER, a smaller one when it reads by element itself.
fn is_fused(f: &Frame, p: usize) -> Result<bool, Refusal> {
    settled(f, p, |s| &s.fused, fused_now)
}

/// `is_written_straight` worked out afresh.
fn written_straight_now(f: &Frame, p: usize) -> Result<bool, Refusal> {
    let (planned, team) = match lives(f, p)? {
        Lives::Thread => (
            by_element_in_the_thread(f, p)?
                && is_wide_elementwise(f, p)
                && f.opp(p).iter().all(|&q| reads_by_element(f, q)),
            false,
        ),
        Lives::Straight => (is_wide_elementwise(f, p), is_stored_into_team(f, p)),
        // a value in the body's frame is written as the slice of the plane the plan would hold it in is: an elementwise value by
        // one rolled loop into its array, any other by the library call or the copy that fills it
        Lives::Frame => (
            is_wide_elementwise(f, p) && f.opp(p).iter().all(|&q| reads_by_element(f, q)),
            false,
        ),
        Lives::Memory
        | Lives::AtReader
        | Lives::View
        | Lives::Held
        | Lives::Factor
        | Lives::SelectStore => (false, false),
    };
    Ok(planned
        && (team
            || lives(f, p)? == Lives::Frame
            || is_written_into_factor(f, p)?
            || linalg::held_leaf(f, p)?.is_some()
            || linalg::direct_target(f, p)?.is_some()))
}

/// The factorisation whose matrix storage the elementwise value at `p` is written into: the plan says STRAIGHT and the only
/// reader is an `lu` or `cholesky` of it, which factors the matrix where its loop wrote it.
pub(super) fn is_written_into_factor(f: &Frame, p: usize) -> Result<bool, Refusal> {
    Ok(lives(f, p)? == Lives::Straight
        && is_wide_elementwise(f, p)
        && f.fanout(p) == 1
        && matches!(f.users(p)[..], [(u, 0)] if matches!(f.node(u).kind, Some(OpKind::Lu | OpKind::Chol))))
}

/// Placement, not rolling (`roll_above` says where such a loop rolls): whether a value the thread keeps is written by element at all: a vector, a matrix past the thread's limit (a loop body's
/// own) or one the plan holds in a slice. A matrix of the thread stored whole into a plane is the library's one fused
/// expression, which keeps its elements in registers.
fn by_element_in_the_thread(f: &Frame, p: usize) -> Result<bool, Refusal> {
    let n = f.node(p);
    Ok(n.rank() < 2 || n.numel() > f.thread_elements_max || linalg::held_leaf(f, p)?.is_some())
}

/// `is_fused` worked out afresh.
fn fused_now(f: &Frame, p: usize) -> Result<bool, Refusal> {
    let (planned, planned_by_plan) = match lives(f, p)? {
        Lives::Thread => (is_wide_elementwise(f, p) && reads_by_element(f, p), false),
        Lives::AtReader => (is_wide_elementwise(f, p), true),
        Lives::Memory
        | Lives::Straight
        | Lives::View
        | Lives::Held
        | Lives::Factor
        | Lives::Frame
        | Lives::SelectStore => (false, false),
    };
    if !planned || f.users(p).len() != f.fanout(p) {
        return Ok(false);
    }
    for &(u, _) in f.users(p) {
        let stored = planned_by_plan && is_team_store(f, u);
        if !(stored || is_written_straight(f, u)? || is_fused(f, u)?) {
            return Ok(false);
        }
    }
    Ok(!f.users(p).is_empty())
}

/// Whether the value at `p` is written by the team store that reads it: the store's loop holds its elements.
pub(super) fn is_spelt_by_store(f: &Frame, p: usize) -> Result<bool, Refusal> {
    Ok(is_fused(f, p)? || (is_stored_into_team(f, p) && is_written_straight(f, p)?))
}

/// Whether the value (by handle) is read in place by element: a fold over a matrix past the threshold, or an elementwise
/// value written by a loop over its elements.
pub(super) fn reads_operands_in_place(f: &Frame, h: u32) -> bool {
    let Some(p) = safe::walk_position(f.ctx(), f.walk(), h)
        .ok()
        .map(|u| u as usize)
    else {
        return false;
    };
    if f.node(p).kind == Some(OpKind::Sum) && is_wide_matrix(f, f.opp(p)[0]) {
        return true;
    }
    is_written_straight(f, p).unwrap_or(false) || is_fused(f, p).unwrap_or(false)
}

/// Whether the value at `q` is a matrix of more elements than the fold threshold.
fn is_wide_matrix(f: &Frame, q: usize) -> bool {
    f.node(q).rank() == 2 && rolls(f, q)
}

/// An elementwise value written straight by one rolled loop into its store's plane or into its slice of the held plane, or none
/// when it is not one.
pub(super) fn element_loop(f: &mut Frame, p: usize) -> Result<Option<Out>, Refusal> {
    if is_fused(f, p)? {
        f.set_text(p, String::new());
        return Ok(Some(Out::Bound));
    }
    if !is_written_straight(f, p)? {
        return Ok(None);
    }
    // the factorisation's own loop writes it into the factor's storage
    if is_written_into_factor(f, p)? {
        f.set_text(p, String::new());
        return Ok(Some(Out::Bound));
    }
    // the team store's own loop writes it
    if is_stored_into_team(f, p) {
        f.set_text(p, String::new());
        return Ok(Some(Out::Bound));
    }
    let shape = f.node(p).ty.shape.clone();
    let (target, held) = match linalg::held_resident_of(f, p)? {
        Some(resident) => (
            super::layout::held_bind(f, p, resident)?,
            super::team::Held::Item,
        ),
        None if lives(f, p)? == Lives::Frame => {
            let name = f.names.fresh_item();
            (
                super::layout::frame_item(f, p, name)?,
                super::team::Held::Item,
            )
        }
        None => (
            linalg::direct_target(f, p)?.ok_or_else(|| nib("a straight write with no store"))?,
            super::team::Held::Proxy,
        ),
    };
    let slot_of = target.clone();
    emit_element_loop(f, &shape, true, |f, at| {
        let slot = super::team::element(f, &slot_of, &shape, held, at);
        let element = element_value(f, p, at)?;
        Ok(format!("{slot} = {element};"))
    })?;
    f.set_text(p, target);
    Ok(Some(Out::Bound))
}

/// The position of an element of a value written by element: its flat row-major index, and for a matrix its row and column.
/// A loop over a matrix is written over row and column when the text of any element asks for either (`row`, `column`), so
/// that no element is found by dividing its flat index; a text that uses the flat index alone keeps one loop over it.
#[derive(Clone)]
pub(super) struct Index {
    /// The text of the flat row-major index.
    flat: String,
    /// The text of the row.
    row: String,
    /// The text of the column.
    column: String,
    /// Whether any text asked for the row or the column, shared by every index derived from this one.
    asked: std::rc::Rc<std::cell::Cell<bool>>,
    /// The scalars a loop body names ahead of its statement, shared by every index derived from this one;
    /// none for an index no loop body is written around, whose texts spell every value where it is read.
    named: Option<Named>,
}

/// The scalars of one loop body, in the order they are declared: the value, the flat index it is at, its name, its declaration.
type Named = std::rc::Rc<std::cell::RefCell<Vec<(usize, String, String, String)>>>;

impl Index {
    /// The element `flat` of a matrix of `columns` columns, whose row and column are found by dividing.
    pub(super) fn flat_of(flat: &str, columns: usize) -> Index {
        Index {
            flat: flat.to_string(),
            row: format!("{} / {columns}", grouped(flat)),
            column: format!("{} % {columns}", grouped(flat)),
            asked: Default::default(),
            named: None,
        }
    }

    /// The element at `position` of a vector.
    fn of_vector(position: &str) -> Index {
        Index::flat_of(position, 1)
    }

    /// The element at the loop's own row and column, its flat index derived from them.
    fn nested() -> Index {
        Index {
            flat: "hawk_lk".into(),
            row: "hawk_lr".into(),
            column: "hawk_lc".into(),
            asked: Default::default(),
            named: None,
        }
    }

    /// The flat row-major index.
    pub(super) fn flat(&self) -> &str {
        &self.flat
    }

    /// The row.
    pub(super) fn row(&self) -> &str {
        self.asked.set(true);
        &self.row
    }

    /// The column.
    pub(super) fn column(&self) -> &str {
        self.asked.set(true);
        &self.column
    }

    /// The index in the operand of a transpose of `rows` x `columns` elements: the operand has this row as its column.
    fn swapped(&self, rows: usize) -> Index {
        let (row, column) = (self.column().to_string(), self.row().to_string());
        Index {
            flat: format!("{} * {rows} + {column}", grouped(&row)),
            row,
            column,
            asked: self.asked.clone(),
            named: self.named.clone(),
        }
    }

    /// The element at `position` of a vector operand of the value this index is for, its body's scalars the same.
    fn vector_at(&self, position: &str) -> Index {
        Index {
            named: self.named.clone(),
            ..Index::of_vector(position)
        }
    }
}

/// The statement `statement` written for every element of a value of `shape`, which builds it from the element's `Index`. A
/// matrix whose element texts ask for a row or a column is written over rows and columns, the flat index declared in the body
/// by one multiply-add; any other is one loop over the flat index. A loop is kept rolled (`AETHER_NO_UNROLL`): unrolling a loop
/// with a constant trip count puts back the registers its rolled form exists to save, and unrolling the outer of two multiplies
/// the inner; the device's nested loop is marked on its outer loop alone. `rolled_on_host` says whether the host's text keeps
/// the loops so too; the device's text always does.
pub(super) fn emit_element_loop(
    f: &mut Frame,
    shape: &[usize],
    rolled_on_host: bool,
    statement: impl FnOnce(&mut Frame, &Index) -> Result<String, Refusal>,
) -> Result<(), Refusal> {
    let counter = spell::counter_type();
    let numel: usize = shape.iter().product();
    let marker = rolled_on_host || f.wing().facts.sample_per_thread;
    let mut at = if shape.len() == 2 {
        Index::nested()
    } else {
        Index::flat_of("hawk_lk", 1)
    };
    at.named = Some(Default::default());
    let statement_text = statement(f, &at)?;
    let named = at.named.take().unwrap_or_default();
    let declared: String = named
        .borrow()
        .iter()
        .map(|(_, _, _, d)| format!("{d} "))
        .collect();
    // a value several readers share is computed once per element, ahead of the statement that reads it
    let body = if declared.is_empty() || shape.len() == 2 {
        format!("{declared}{statement_text}")
    } else {
        format!("{{ {declared}{statement_text} }}")
    };
    if !at.asked.get() {
        if marker {
            f.emit_bare("AETHER_NO_UNROLL()".into());
        }
        f.emit(format!(
            "for ({counter} hawk_lk = 0; hawk_lk < {numel}; ++hawk_lk) {body}"
        ));
        return Ok(());
    }
    let columns = shape[1];
    if marker {
        f.emit_bare("AETHER_NO_UNROLL()".into());
    }
    f.emit_bare(format!(
        "for ({counter} hawk_lr = 0; hawk_lr < {}; ++hawk_lr)",
        shape[0]
    ));
    // the device's inner loop is left to its compiler: marked, it cost a stage 21% on a card, and the outer marker keeps the
    // rows from being unrolled over it
    if marker && !f.wing().facts.sample_per_thread {
        f.emit_bare("AETHER_NO_UNROLL()".into());
    }
    let flat = format!("const {counter} hawk_lk = hawk_lr * {columns} + hawk_lc;");
    let derived = if body.contains("hawk_lk") {
        flat
    } else {
        String::new()
    };
    f.emit(format!(
        "for ({counter} hawk_lc = 0; hawk_lc < {columns}; ++hawk_lc) {{ {derived} {body} }}"
    ));
    Ok(())
}

/// The text of the element `at` of the value at `p`, which a store's loop writes.
pub(super) fn element_value(f: &mut Frame, p: usize, at: &Index) -> Result<String, Refusal> {
    let element = element_text(f, p, at)?;
    super::placed::cast(&element, &f.node(p).ty.dtype)
}

/// The element `at` of the elementwise value at `p`: its scalar operation over the elements of its operands; an outer product
/// multiplies the element of its first operand at the row by the element of its second at the column; a transpose is its
/// operand's element at the swapped position.
fn element_text(f: &mut Frame, p: usize, at: &Index) -> Result<String, Refusal> {
    // a transpose is its operand at the swapped position
    if f.node(p).kind == Some(OpKind::Transpose) {
        return operand_element(f, f.opp(p)[0], &at.swapped(f.node(p).ty.shape[0]));
    }
    let outer = f.node(p).kind == Some(OpKind::Outer);
    let mut args = vec![];
    for (k, q) in f.opp(p).clone().into_iter().enumerate() {
        let here = match (outer, k) {
            (false, _) => at.clone(),
            (true, 0) => at.vector_at(at.row()),
            (true, _) => at.vector_at(at.column()),
        };
        args.push(operand_element(f, q, &here)?);
    }
    if f.node(p).class == Class::Select {
        return Ok(format!("({} ? {} : {})", args[0], args[1], args[2]));
    }
    if f.node(p).kind == Some(OpKind::Splat) {
        return Ok(args.swap_remove(0));
    }
    let kind = if outer { OpKind::Mul } else { f.op_kind(p)? };
    let dtype = f.node(p).ty.dtype.clone();
    let mut used = vec![];
    let text = spell::scalar_op(kind, &args, &dtype, &mut used)?;
    f.need_spelled(&used);
    Ok(text)
}

/// An index text as an operand of `/` or `%`: in parentheses unless it is one name.
fn grouped(index: &str) -> String {
    if index.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        index.to_string()
    } else {
        format!("({index})")
    }
}

/// The element `at` of an operand of an elementwise value written by element: a scalar as it is, a value computed in the same
/// loop by its own operation, a plane read through its proxy, any other value an item read through `data()`.
pub(super) fn operand_element(f: &mut Frame, q: usize, at: &Index) -> Result<String, Refusal> {
    // a splat is its one scalar at every index
    if f.node(q).kind == Some(OpKind::Splat) {
        return operand_element(f, f.opp(q)[0], at);
    }
    // a transpose is its operand's element at the swapped position, whatever else its other readers made of it
    if is_wide_transpose(f, q) {
        return element_text(f, q, at);
    }
    if f.node(q).rank() > 0 && is_fused(f, q)? {
        return match &at.named {
            Some(named) if f.fanout(q) > 1 => named_element(f, q, at, named),
            _ => element_text(f, q, at),
        };
    }
    f.record_read(q);
    let text = f.text(q).clone();
    if let Some(element) = super::layout::held_element(f, &text, at.flat()) {
        return Ok(element);
    }
    if is_truth_table(f, q)? {
        return Ok(format!("{text}[{}]", at.flat()));
    }
    let shape = f.node(q).ty.shape.clone();
    let proxy = f.is_lazy(q) || f.proxies.iter().any(|x| x.name == text);
    // an item of the thread is named once ahead of the loop when its text is an expression
    let text = if !proxy && !shape.is_empty() && is_thread_item(f, q) {
        linalg::held_item(f, q, &text)?
    } else {
        text
    };
    Ok(match (shape.len(), proxy) {
        (0, _) => text,
        (_, false) => format!("{text}.data()[{}]", at.flat()),
        (1, true) => format!("{text}.at({})", at.flat()),
        (_, true) => format!("{text}.at({}, {})", at.row(), at.column()),
    })
}

/// The element `at` of the fused value at `q`, which several readers read: a scalar of the loop body, declared the first time
/// it is read and read by its name after, so that a chain of such values is as long as its depth and no longer.
fn named_element(f: &mut Frame, q: usize, at: &Index, named: &Named) -> Result<String, Refusal> {
    let known = named
        .borrow()
        .iter()
        .find(|(p, flat, _, _)| *p == q && flat == at.flat())
        .map(|(_, _, name, _)| name.clone());
    if let Some(name) = known {
        return Ok(name);
    }
    // the operands are named first, so the declarations come in the order they are read
    let value = element_value(f, q, at)?;
    let name = format!("hawk_e{}", named.borrow().len());
    let declaration = format!(
        "const {} {name} = {value};",
        spell::element_type(&f.node(q).ty.dtype)?
    );
    named
        .borrow_mut()
        .push((q, at.flat().to_string(), name.clone(), declaration));
    Ok(name)
}

/// A value the held plan placed in the held plane at `leaf`: the item in the sample's slice, which a library result, a product
/// or an elementwise loop already wrote; any other value is copied into the slice by element.
fn held(f: &mut Frame, p: usize, leaf: usize) -> Result<Out, Refusal> {
    let value = f.opp(p)[0];
    // a value read where it lies, copied for the products that walk it down its columns: its one element loop fills the copy
    if f.node(value).rank() == 2 && lives(f, value)? == Lives::Memory {
        let shape = f.node(value).ty.shape.clone();
        let slice = super::layout::held_bind(f, p, p)?;
        let target = slice.clone();
        emit_element_loop(f, &shape, true, |f, at| {
            let slot = super::team::element(f, &target, &shape, super::team::Held::Item, at);
            let element = operand_element(f, value, at)?;
            Ok(format!("{slot} = {element};"))
        })?;
        f.set_text(p, slice);
        return Ok(Out::Bound);
    }
    let text = f.text(value).clone();
    if linalg::is_fresh(f, &text) && linalg::held_leaf(f, value)? == Some(leaf) {
        f.set_text(p, text);
        return Ok(Out::Bound);
    }
    // a store that wrote one element of a held carry in place is that carry: the next value already lies in the carry's
    // plane, which the loop reads at the next trip
    if linalg::is_held_carry(f, &text)? {
        f.set_text(p, text);
        return Ok(Out::Bound);
    }
    // a factorisation is its work struct, in the thread already: no item of the factor's size is made to copy it
    if f.node(value).kind.is_some_and(linalg::is_factorisation) {
        f.set_text(p, text);
        return Ok(Out::Bound);
    }
    if text.is_empty() && f.placed && !is_absorbed(f, value)? {
        // a placed walk reads the value by element where it is used: its elements are written into the slice
        let slice = super::layout::held_bind(f, p, p)?;
        super::placed::store_by_element(f, value, &slice)?;
        f.set_text(p, slice);
        return Ok(Out::Bound);
    }
    let operand = product_operand(f, value)?;
    let slice = super::layout::held_bind(f, p, p)?;
    f.need(Need::Rt);
    f.emit(format!("aether::rt::store({slice}, {operand});"));
    f.set_text(p, slice);
    Ok(Out::Bound)
}
