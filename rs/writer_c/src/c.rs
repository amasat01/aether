//! The plain-C writer: a unit of float64 or float32 elementwise nodes as a freestanding C99 translation unit, its header and its report.
//!
//! The text has no heap, no loop carried across samples and no call but libm; every value is a local named by its place in the
//! walk, written in the evaluation order the numerics contract fixes (folds are right-nested, a vector divided by a scalar
//! multiplies by one reciprocal), so the result is the host build's under the host's exact profile. A node the writer has no
//! spelling for is refused by name, never written approximately.
//!
//! Typing rule: every value of the text has the C type of its IR node's dtype. A real is the unit's real (`hawk_real_t`), a
//! truth value is an `int`, and an integer of row R is R's C type as `integer_type(Text::C, ..)` spells it from the row
//! (`int32_t`, `int64_t`, `uint32_t`); no integer is ever held as a real. On an integer row, `+ - *` and negation are
//! computed in the unsigned type of the row's bits and converted back, so they wrap modulo 2^bits; `/ // %` give 0 for a zero
//! divisor and, on a signed row, the wrapped negation and 0 for a divisor of -1; a shift by a count outside `0..bits` gives 0,
//! or -1 for a negative value shifted right. An operand whose dtype differs from the node's own (an index integer promoted
//! by rank: to a wider integer, or to a real) is converted to the node's C type where the node reads it, as C++ converts it
//! in the unit text; a comparison converts both operands to the type they promote to. A real becomes an integer only by an
//! explicit conversion, the library's `integer::fromReal`: toward zero, saturating at the row's least and greatest value,
//! NaN to 0, so every real gives the value the unit text gives. The argument struct is the same for every unit: a plane or a
//! by-value integer is declared by its row's type, and is read and stored in it.
use aether_contract::names::binding_name;
use aether_contract::names::FINISHED_PLANE;
use aether_contract::refuse::{nib, Refusal};
use aether_contract::types::{Dtype, Form, Guard, Role, Scalar, SinkPolicy, Slot, Unit};
use aether_writers::ir::refused;
use aether_writers::ir::runtime_names::mix_plane;
use aether_writers::kind::OpKind;
use aether_writers::spell::integers::{self, integer_type, unsigned_type, Text, COUNTER};
use aether_writers::spell::nesting::{nesting, MAX_NESTING_C};
use aether_writers::spell::real_literal;
use aether_writers::unit::sums::{is_position, refuse_unwritten_contract};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::collections::{BTreeSet, HashMap};

mod eigh;
mod factors;
mod fold;
mod position;
mod tape;

/// The `generator` stamp of every report this writer starts.
pub const GENERATOR: &str = "aerie_c/1";

/// The libm functions of one argument the writer calls by their own names, from the op kind's word.
const LIBM_UNARY: [&str; 26] = [
    "sqrt", "exp", "log", "sin", "cos", "tan", "tanh", "asin", "acos", "atan", "floor", "ceil",
    "trunc", "round", "rint", "exp2", "expm1", "log2", "log10", "log1p", "cbrt", "sinh", "cosh",
    "asinh", "acosh", "atanh",
];

/// One, spelled in the unit's real type so no expression is promoted.
const ONE: &str = "((hawk_real_t)1.0)";

/// The operations defined on part of the reals only: a value outside the domain gives NaN or an infinity.
const DOMAIN_KINDS: [&str; 11] = [
    "sqrt", "rsqrt", "log", "log2", "log10", "log1p", "div", "asin", "acos", "acosh", "atanh",
];

/// The report's `unsupported_checked`: what the C target refuses by name, so a consumer sees which promises are not yet kept.
pub const REFUSED: [&str; 0] = [];

/// The keys of the `budgets.ops` row, in the old report's order.
const OPS_KEYS: [&str; 11] = [
    "arith32",
    "arith64",
    "special32",
    "special64",
    "loads",
    "gathers",
    "chain32",
    "chain64",
    "chainSpecial32",
    "chainSpecial64",
    "stores",
];

/// The libm functions of two arguments, from the op kind's word and the C name.
const LIBM_BINARY: [(&str, &str); 7] = [
    ("pow", "pow"),
    ("min", "fmin"),
    ("max", "fmax"),
    ("atan2", "atan2"),
    ("hypot", "hypot"),
    ("copysign", "copysign"),
    ("fmod", "fmod"),
];

/// What the writer made of a unit.
pub struct CUnit {
    /// The `.c` text.
    pub source: String,
    /// The `.h` text.
    pub header: String,
    /// What the writer knows for the report; the library's build adds the audit and the compiler's check.
    pub report: CReport,
}

/// The facts of a unit the report states, before they are spelled as the report's document.
pub struct CReport {
    /// The kernel's name.
    pub kernel: String,
    /// The digest of the walk the text is written for.
    pub walk_digest: String,
    /// The width of the unit's reals in bits: 32 or 64.
    pub float_bits: u32,
    /// The arguments, in the interface's order.
    pub interface: Vec<ArgumentRecord>,
    /// The trips of each loop, in the order the loops were written.
    pub loop_trips: Vec<i64>,
    /// The operation counts by name, in the order the report lists them.
    pub ops: Vec<(&'static str, i64)>,
    /// The floating-point operations done in 64 bits.
    pub fp64_ops: i64,
    /// The bytes of the values the loops carry.
    pub carried_bytes: i64,
    /// The bytes of the temporaries the text declares.
    pub temporary_bytes: i64,
    /// The indexed reads of a plane.
    pub index_sites: Vec<IndexSite>,
    /// The operations defined on part of the reals only.
    pub domain_sites: Vec<DomainSite>,
    /// The walk positions that compare reals for exact equality.
    pub equality_sites: Vec<i64>,
    /// The libm functions the text calls.
    pub libm: Vec<String>,
}

/// One argument of the unit's C function.
pub struct ArgumentRecord {
    /// The member of the argument struct.
    pub field: String,
    /// The role's name, as the walk spells it.
    pub role: &'static str,
    /// The direction: `in`, `out` or `inout`.
    pub dir: &'static str,
    /// The element type's name, as the walk spells it.
    pub dtype: String,
    /// The extents of the argument.
    pub shape: Vec<i64>,
    /// The member that holds the argument's length, when it has one.
    pub length: Option<String>,
}

/// One indexed read of a plane.
pub struct IndexSite {
    /// The walk position of the read.
    pub node: i64,
    /// Whether every index is a literal inside the plane's stated axes.
    pub proven: bool,
}

/// One operation defined on part of the reals only.
pub struct DomainSite {
    /// The walk position of the operation.
    pub node: i64,
    /// The operation's word.
    pub op: &'static str,
    /// Whether its operand is proven inside the domain.
    pub safe: bool,
    /// Why it is or is not proven.
    pub reason: String,
}

/// One value of the walk: the C expression of each component, row-major, and its C type: a truth value, an integer of a dtype,
/// or else the unit's real.
#[derive(Clone)]
struct Value {
    /// The expression of each component; a scalar has one.
    parts: Vec<String>,
    /// Whether the value is a truth value (spelled as a C `int`).
    truth: bool,
    /// The integer dtype of an integer value, whose components are of its row's C type; none for a real or a truth value.
    integer: Option<String>,
}

/// Where a node is written: how its locals are named and which walk position its report rows name.
struct Place {
    /// The name every local of the node starts with.
    stem: String,
    /// The walk position the report names for the node: its own, or the loop's it is inside.
    site: i64,
}

/// The state of one write.
#[derive(Default)]
struct Writer {
    /// The statements of the sample loop's body.
    body: Vec<String>,
    /// The walk the text is written for.
    walk: u32,
    /// The node written at each walk position, so a duplicate finds its representative's value.
    represented: HashMap<usize, u32>,
    /// The values of the nodes written so far, by handle.
    values: HashMap<u32, Value>,
    /// The libm names the text calls.
    libm: BTreeSet<String>,
    /// Whether the unit is the float32 mode: libm names take their `f` suffix.
    single: bool,
    /// The indexed reads: the walk position of each and whether its indices are literals inside the plane's stated axes.
    indexed: Vec<(i64, bool)>,
    /// The walk positions that compare reals for exact equality.
    equality: Vec<i64>,
    /// The walk positions whose operation is defined on part of the reals only (sqrt, logs, a division, an inverse trig), with the
    /// operation's word: the unit does not prove their operand in the domain.
    domain: Vec<(i64, &'static str, bool, String)>,
    /// The sign each node is proven to have (0 unknown, 1 not negative, 2 positive) wherever it is a number, by handle.
    signs: HashMap<u32, u8>,
    /// How many reals and how many truth values the body keeps as locals.
    locals: [i64; 2],
    /// The bytes of the integer locals the body keeps.
    integer_bytes: i64,
    /// The real and integer locals in the order they are declared, each with its C type and, for an integer, its bytes, and
    /// which of them are loads of a plane component the counts took in: a local nothing reads is not declared, since the
    /// compiler's unused-variable check is an error for the text.
    declared: Vec<(String, String, Option<i64>)>,
    /// The locals that are loads of a plane component at the walk level, counted as one plane read each.
    counted_loads: BTreeSet<String>,
    /// How deep in loops the text being written is: the indent of its lines is twelve spaces and four more per level.
    depth: usize,
    /// The carried values of each loop written, by the loop's handle, one per carried slot.
    loops: HashMap<u32, Vec<Value>>,
    /// The tape arrays of each loop written with any, by the loop's handle.
    tapes: HashMap<u32, tape::Tapes>,
    /// The loops written: their walk position and their trips, counting those nested in them as the old report did.
    trips: Vec<(i64, i64)>,
    /// The bytes of the carried variables of every loop.
    carried: i64,
    /// How many plane components are read, plane components are written, additions-class operations, libm calls and indexed reads run per sample.
    counts: [i64; 5],
    /// The plane the unit's compensated sink policy keeps corrections in: every add into another plane is compensated.
    correction: Option<String>,
    /// Whether the text draws random numbers, so the generator's functions are written.
    draws: [bool; 2],
    /// Whether the text takes a maximum or a minimum that keeps a missing value, so `hawk_maximum` or `hawk_minimum` is written.
    extrema: [bool; 2],
    /// The columns of the sums over samples: their operation, the field of the row plane and that of its compensation plane.
    sums: Vec<(String, String, Option<String>)>,
    /// The counted planes of the walk.
    counters: Counters,
    /// The fields of the planes the unit writes and also reads, which the caller must initialise.
    prior: BTreeSet<String>,
    /// The stores of the sample's results: written after every read, so a plane read and written by the unit is read as it was.
    stores: Vec<String>,
    /// The finish statements: they are the last text of the guarded scope, after every store.
    epilogue: Vec<String>,
    /// How many partial values of long chains have been written to locals, which names the next.
    spills: usize,
}

/// The C text of a real constant: the writer's one literal spelling, cast to the unit's real type.
fn literal(value: f64) -> Result<String, Refusal> {
    if value.is_finite() {
        Ok(format!("((hawk_real_t){})", real_literal(value)))
    } else {
        Err(nib("the C target writes a constant that is not finite"))
    }
}

/// Whether `line` names the identifier `name` as a whole word.
fn mentions(line: &str, name: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.match_indices(name).any(|(at, _)| {
        !line[..at].chars().next_back().is_some_and(word)
            && !line[at + name.len()..].chars().next().is_some_and(word)
    })
}

/// The most components one value of the walk may have: the C text writes a statement for each, so a value past this is refused before
/// any text is made.
const MAX_COMPONENTS: i64 = 1 << 16;

/// The product of the extents of a shape: how many components a value has. A shape `check_shape` accepts has a product that fits.
fn width(shape: &[i64]) -> usize {
    shape.iter().product::<i64>().max(1) as usize
}

/// Refuses a shape with a negative extent or more than `MAX_COMPONENTS` components, the product taken with overflow checked.
fn check_shape(shape: &[i64]) -> Result<(), Refusal> {
    let count = shape.iter().try_fold(1i64, |count, &extent| {
        (extent >= 0).then(|| count.checked_mul(extent)).flatten()
    });
    match count {
        Some(count) if count <= MAX_COMPONENTS => Ok(()),
        _ => Err(nib(format!(
            "the C target writes a value of up to {MAX_COMPONENTS} components, not one of shape {shape:?}"
        ))),
    }
}

/// The ABI name of a slot's field in the args struct, as the host text binds the same slot.
fn field_of(slot: &Slot) -> Result<String, Refusal> {
    binding_name(slot.role.name(), slot.shape.len(), &slot.name)
}

/// The C element type of an integer plane, which every use of one takes: its declaration in the args struct, the type it is read
/// in, and the type a store converts to. Every integer dtype is spelled from its row; a plane of `bool` is the
/// The include lines every source the C wing writes starts with, ahead of the unit's own header.
pub const UNIT_INCLUDES: &str = "#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n";

/// terminated mask, not an integer plane.
pub(crate) fn integer_element(dtype: &Dtype) -> Option<String> {
    integer_type(Text::C, dtype.name())
}

/// A seed or counter of a draw as the 64-bit word of its stream, by one stated conversion: an integer of any row converts to
/// `uint64_t` by its value modulo 2^64, a real first to the 64-bit signed integer it holds.
fn stream_word(value: &Value) -> String {
    match value.integer {
        Some(_) => format!("((uint64_t){})", value.parts[0]),
        None => format!("((uint64_t)(int64_t){})", value.parts[0]),
    }
}

/// The C spelling of the integer dtype `dtype`, for the text that names one dtype outright.
fn c_integer(dtype: &str) -> String {
    integer_type(Text::C, dtype).expect("the C text holds every integer dtype of the IR")
}

/// Whether a slot is read by the unit (an input) rather than written.
fn reads(role: Role) -> bool {
    matches!(role, Role::PlaneIn | Role::Uniform)
}

/// Refuses what the unit's own record says the writer does not build.
fn check_unit(unit: &Unit) -> Result<(), Refusal> {
    if unit.scalar == Scalar::Emulated {
        return Err(nib("the C target does not write the banded mode"));
    }
    if !matches!(unit.form, Form::Plain | Form::Once) {
        return Err(nib("the C target writes a plain loop over samples only"));
    }
    if unit.thread_box.is_some()
        || unit.active.is_some()
        || unit.segment.is_some()
        || unit.one_step.is_some()
    {
        return Err(nib("the C target writes the unit whole, not a launch of it by box, active set, segment or step"));
    }
    let walk = unit
        .walk
        .as_ref()
        .ok_or_else(|| nib("a unit without a walk"))?;
    for slot in &walk.slots {
        match slot.role {
            Role::PlaneIn | Role::Uniform | Role::Mutable | Role::PlaneOut | Role::Out
                if matches!(slot.dtype, Dtype::F64 | Dtype::F32) => {}
            Role::Terminated if slot.dtype == Dtype::Bool && slot.shape.is_empty() => {}
            // an integer plane or by-value integer is read and written in its row's type, in either real mode
            Role::Lookup | Role::PlaneIn | Role::Mutable | Role::PlaneOut | Role::Uniform
                if integer_element(&slot.dtype).is_some() => {}
            Role::Lookup if matches!(slot.dtype, Dtype::F64 | Dtype::F32) => {}
            role => {
                return Err(nib(format!(
                    "the C target has no argument of role {} and element {}",
                    role.name(),
                    slot.dtype.name()
                )))
            }
        }
        if slot.role == Role::Uniform && !slot.shape.is_empty() {
            return Err(nib("the C target reads a uniform that is a scalar only"));
        }
    }
    Ok(())
}

impl Writer {
    /// The value of an operand: the one an earlier node of the walk wrote, or, for a constant (which the walk order does not list),
    /// the literal itself.
    fn operand(&self, ctx: RxCtxPtr, node: u32) -> Result<Value, Refusal> {
        if let Some(written) = self.values.get(&node) {
            return Ok(written.clone());
        }
        if safe::class_is(ctx, node, "Const").map_err(refused)?
            || safe::class_is(ctx, node, "RoleConst").map_err(refused)?
        {
            return self.constant(ctx, node);
        }
        // a duplicate of a node the walk wrote answers the value of its representative
        if let Some(written) = safe::walk_position(ctx, self.walk, node)
            .ok()
            .and_then(|at| self.represented.get(&(at as usize)))
            .and_then(|rep| self.values.get(rep))
        {
            return Ok(written.clone());
        }
        Err(nib(format!(
            "the {} operand the C target did not write",
            safe::class(ctx, node).map_err(refused)?
        )))
    }

    /// The value of a constant node (a constant, or a role constant such as the index of a cell read): its literal, as a real, a
    /// truth value or an integer of its dtype.
    fn constant(&self, ctx: RxCtxPtr, h: u32) -> Result<Value, Refusal> {
        let value = constant_number(ctx, h)?.ok_or_else(|| nib("a constant of no value"))?;
        let dtype = safe::ttype_of(ctx, h).map_err(refused)?.dtype;
        if is_whole(&dtype) {
            let whole = safe::field_int(ctx, h, "literal").map_err(refused)?;
            return Ok(Value {
                parts: vec![integer_literal(&dtype, whole, value)?],
                truth: false,
                integer: Some(dtype),
            });
        }
        Ok(Value {
            parts: vec![literal_of(&dtype, value)?],
            truth: dtype == "bool",
            integer: None,
        })
    }

    /// The values of the operands of `h`, in order.
    fn operands(&self, ctx: RxCtxPtr, h: u32) -> Result<Vec<Value>, Refusal> {
        safe::operands(ctx, h)
            .map_err(refused)?
            .into_iter()
            .map(|node| self.operand(ctx, node))
            .collect()
    }

    /// Whether a node is a clip between literals inside [-1, 1].
    fn unit_clip(&self, ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
        if !safe::class_is(ctx, node, "Op").map_err(refused)?
            || OpKind::of(ctx, node)? != OpKind::Clip
        {
            return Ok(false);
        }
        let bounds = safe::operands(ctx, node).map_err(refused)?;
        let mut inside = true;
        for bound in bounds.iter().skip(1).take(2) {
            let literal = if safe::class_is(ctx, *bound, "Const").map_err(refused)? {
                safe::field_real(ctx, *bound, "literal").map_err(refused)?
            } else {
                None
            };
            inside &= literal.is_some_and(|v| (-1.0..=1.0).contains(&v));
        }
        Ok(inside)
    }

    /// The sign a node is proven to have wherever it is a number (a NaN passes through every form alike): 2 positive, 1 not
    /// negative, 0 unknown. A sum of squares is not negative, one plus a not negative value is positive, an exponential is not
    /// negative (it may underflow to zero), a product, a sum, a quotient by a positive, a maximum, a minimum, a clip and a choice
    /// take the signs of their operands.
    fn sign(&mut self, ctx: RxCtxPtr, node: u32) -> Result<u8, Refusal> {
        if let Some(known) = self.signs.get(&node) {
            return Ok(*known);
        }
        let class = safe::class(ctx, node).map_err(refused)?;
        let kids = safe::operands(ctx, node).map_err(refused)?;
        let (kind, from_kids) = match class.as_str() {
            "Const" => {
                let literal = constant_number(ctx, node)?;
                let held = match literal {
                    Some(v) if v > 0.0 => 2,
                    Some(0.0) => 1,
                    _ => 0,
                };
                self.signs.insert(node, held);
                return Ok(held);
            }
            "Select" => (None, kids.iter().skip(1).copied().collect::<Vec<_>>()),
            "Op" => {
                let kind = OpKind::of(ctx, node)?;
                let reads = matches!(
                    kind,
                    OpKind::Add
                        | OpKind::Mul
                        | OpKind::Div
                        | OpKind::Max
                        | OpKind::Min
                        | OpKind::Clip
                        | OpKind::Splat
                        | OpKind::Sqrt
                );
                (Some(kind), if reads { kids.clone() } else { vec![] })
            }
            _ => (None, vec![]),
        };
        let mut known = vec![];
        for kid in &from_kids {
            known.push(self.sign(ctx, *kid)?);
        }
        let least = known.iter().copied().min().unwrap_or(0);
        let same = kids.len() == 2
            && (kids[0] == kids[1]
                || safe::walk_position(ctx, self.walk, kids[0]).ok()
                    == safe::walk_position(ctx, self.walk, kids[1]).ok()
                    && safe::walk_position(ctx, self.walk, kids[0]).is_ok());
        let held = match kind {
            None if class == "Select" => known.iter().copied().min().unwrap_or(0),
            Some(OpKind::Exp | OpKind::Exp2 | OpKind::Norm | OpKind::Abs) => 1,
            Some(OpKind::Dot) if same => 1,
            Some(OpKind::Sqrt) => known[0],
            Some(OpKind::Mul) if same => {
                if known[0] == 2 {
                    2
                } else {
                    1
                }
            }
            Some(OpKind::Mul | OpKind::Min | OpKind::Splat) => least,
            Some(OpKind::Add) => {
                if least == 0 {
                    0
                } else if known.contains(&2) {
                    2
                } else {
                    1
                }
            }
            Some(OpKind::Div) => {
                if known[1] == 2 {
                    known[0]
                } else {
                    0
                }
            }
            Some(OpKind::Max) => known.iter().copied().max().unwrap_or(0),
            Some(OpKind::Clip) => known[1],
            _ => 0,
        };
        self.signs.insert(node, held);
        Ok(held)
    }

    /// The libm function `name` of the unit's real width, recorded as called, and its C name.
    fn call(&mut self, name: &str) -> String {
        let full = if self.single {
            format!("{name}f")
        } else {
            name.to_string()
        };
        self.libm.insert(full.clone());
        full
    }

    /// `expr` as it stands, or written to a fresh local and replaced by its name when its parentheses nest to the limit of a C text.
    /// The local holds the value the expression had, so a chain extended step by step is evaluated in the order it states.
    fn bounded(&mut self, expr: String, truth: bool) -> String {
        let like = Value {
            parts: vec![],
            truth,
            integer: None,
        };
        self.bounded_like(expr, &like)
    }

    /// `expr`, a component of a value of the kind of `like`, as `bounded` writes it: in a local of that kind's C type.
    fn bounded_like(&mut self, expr: String, like: &Value) -> String {
        if nesting(&expr) < MAX_NESTING_C {
            return expr;
        }
        self.spills += 1;
        self.local_like(format!("hawk_chain{}", self.spills), &expr, like)
    }

    /// Right-nested sum of `terms`, highest index outermost and no seed: `e2 + (e1 + e0)`; cut into locals where it nests too deep.
    fn fold(&mut self, terms: &[String]) -> String {
        let Some((first, rest)) = terms.split_first() else {
            return "0.0".into();
        };
        let mut sum = first.clone();
        for term in rest {
            sum = self.bounded(format!("({term} + {sum})"), false);
        }
        sum
    }

    /// The position the loop of the unit is at, the run's 64-bit position `i`, as a value of the node's dtype `dtype`: the
    /// integer of its row, or the unit's real.
    fn sample_index(&mut self, dtype: &str) -> Value {
        let integer = is_whole(dtype).then(|| dtype.to_string());
        let ctype = integer_type(Text::C, dtype).unwrap_or_else(|| "hawk_real_t".into());
        Value {
            parts: vec![format!("(({ctype})i)")],
            truth: false,
            integer,
        }
    }

    /// The indent of the line being written.
    fn pad(&self) -> String {
        " ".repeat(12 + 4 * self.depth)
    }

    /// Writes the local `name` holding `expr`, a real or a truth value, and returns the name.
    fn local(&mut self, name: String, expr: &str, truth: bool) -> String {
        let ctype = if truth { "int" } else { "hawk_real_t" };
        self.locals[usize::from(truth)] += 1;
        if !truth {
            self.declared.push((name.clone(), ctype.into(), None));
        }
        let pad = self.pad();
        self.body
            .push(format!("{pad}const {ctype} {name} = {expr};"));
        name
    }

    /// Writes the local `name` holding `expr`, an integer of dtype `dtype`, in its row's C type, and returns the name.
    fn integer_local(&mut self, name: String, expr: &str, dtype: &str) -> String {
        let (ctype, bytes) = (c_integer(dtype), integers::integer_bytes(dtype));
        self.integer_bytes += bytes.unwrap_or_default();
        self.declared.push((name.clone(), ctype.clone(), bytes));
        let pad = self.pad();
        self.body
            .push(format!("{pad}const {ctype} {name} = {expr};"));
        name
    }

    /// Writes the local `name` holding `expr`, a component of a value of the kind of `like`, in that kind's C type.
    fn local_like(&mut self, name: String, expr: &str, like: &Value) -> String {
        match &like.integer {
            Some(dtype) => self.integer_local(name, expr, dtype),
            None => self.local(name, expr, like.truth),
        }
    }

    /// Writes one node: its components as locals, named by the node's position.
    fn node(
        &mut self,
        ctx: RxCtxPtr,
        walk: u32,
        unit: &Unit,
        h: u32,
        within: Option<&Place>,
    ) -> Result<(), Refusal> {
        let class = safe::class(ctx, h).map_err(refused)?;
        let ty = safe::ttype_of(ctx, h).map_err(refused)?;
        if matches!(class.as_str(), "LoopIndex" | "LoopCarry") && self.values.contains_key(&h) {
            return Ok(());
        }
        let planes = is_whole(&ty.dtype);
        if !planes && !matches!(ty.dtype.as_str(), "f64" | "f32" | "bool") {
            return Err(nib(format!(
                "the C target writes no {class} node of element {}",
                ty.dtype
            )));
        }
        let shape = ty.shape;
        check_shape(&shape)?;
        let place = match within {
            // a node of a loop body has no place in the walk: it is named by its handle, and reports the loop's place
            Some(outer) => Place {
                stem: format!("b{h}"),
                site: outer.site,
            },
            None => {
                let position = safe::walk_position(ctx, walk, h).map_err(refused)? as usize;
                self.represented.entry(position).or_insert(h);
                Place {
                    stem: format!("v{position}"),
                    site: position as i64,
                }
            }
        };
        let slots = &unit
            .walk
            .as_ref()
            .map(|w| w.slots.as_slice())
            .unwrap_or_default();
        let value = match class.as_str() {
            "Leaf" => self.leaf(ctx, h, &place, &shape, slots)?,
            "Const" | "RoleConst" => self.constant(ctx, h)?,
            // the position the loop of the unit is at: the sample, or the key for a unit that ranges over keys
            "SampleIndex" => self.sample_index(&ty.dtype),
            "Op" => self.op(ctx, h, &place, &shape)?,
            "Select" => self.select(ctx, h, &place, &shape)?,
            "At" => self.at(ctx, h, &place, &shape, slots)?,
            "Assign" if within.is_none() => return self.assign(ctx, h, &shape, slots),
            "Finish" if within.is_none() => return self.finish(ctx, h),
            "Update" if within.is_none() => return self.update(ctx, walk, h, slots),
            "Update" => return self.update_in_loop(ctx, walk, h, slots),
            "Assign" => return self.assign_in_loop(ctx, h, slots),
            "TapeWrite" if within.is_none() => return self.tape_write(ctx, h, slots),
            "SampleSum" if within.is_none() => {
                return self.sample_sum(ctx, walk, &unit.name, h, slots)
            }
            "Loop" => return self.lp(ctx, walk, unit, h, &place),
            "Dispatch" | "PredicatedDispatch" | "AutoDispatch" | "SegmentedDispatch" => {
                self.dispatch(ctx, walk, h, &place, &shape)?
            }
            "LoopValue" => self.loop_value(ctx, h)?,
            "TapeRead" => self.tape_read(ctx, h, &place.stem)?,
            other => {
                return Err(nib(format!(
                    "the C target does not write the node class {other}"
                )))
            }
        };
        self.values.insert(h, value);
        Ok(())
    }

    /// An input: a plane component loaded at the sample, or a uniform read from the args.
    fn leaf(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        place: &Place,
        shape: &[i64],
        slots: &[Slot],
    ) -> Result<Value, Refusal> {
        let name = safe::text_field(ctx, h, "name").map_err(refused)?;
        let role = aether_writers::ir::spelled_role(ctx, h)?;
        let slot = slots
            .iter()
            .find(|s| s.name == name && s.role.name() == role)
            .filter(|s| {
                reads(s.role) || matches!(s.role, Role::Terminated | Role::Mutable | Role::Lookup)
            })
            .ok_or_else(|| {
                nib(format!(
                    "an input {name} of role {role} the C target has no argument for"
                ))
            })?;
        let field = field_of(slot)?;
        if slot.role == Role::Lookup {
            // a table is read only at an index, by the node that names it
            return Ok(Value {
                parts: vec![],
                truth: false,
                integer: None,
            });
        }
        if slot.role == Role::Terminated {
            self.counts[0] += 1;
            let read = format!("(args->{field}[i] != 0)");
            let part = self.local(format!("{}_0", place.stem), &read, true);
            return Ok(Value {
                parts: vec![part],
                truth: true,
                integer: None,
            });
        }
        if slot.role == Role::Mutable {
            self.prior.insert(field.clone());
        }
        // an integer plane is read in its row's type, as the argument struct declares it
        let integer = integer_element(&slot.dtype).map(|_| slot.dtype.name().to_string());
        let like = Value {
            parts: vec![],
            truth: false,
            integer,
        };
        let mut parts = vec![];
        for c in 0..width(shape) {
            let load = if slot.role == Role::Uniform {
                format!("args->{field}")
            } else {
                self.counts[0] += 1;
                format!("args->{field}[({c} * n_samples) + i]")
            };
            let part = self.local_like(format!("{}_{c}", place.stem), &load, &like);
            // a load inside a loop body (its stem is the node's handle, not a walk position) is counted once per trip, which the
            // count taken back below does not know
            if slot.role != Role::Uniform && place.stem.starts_with('v') {
                self.counted_loads.insert(part.clone());
            }
            parts.push(part);
        }
        Ok(Value { parts, ..like })
    }

    /// Takes out the declarations of the real locals no statement reads (the unread part of a vector or matrix input, the unread part
    /// of a product that only a triangle of is used), and takes them out of the counts of locals and plane reads. A local is read only
    /// by what comes after it, so one pass from the last declaration to the first leaves none unread.
    fn drop_unread_locals(&mut self) {
        for (name, ctype, bytes) in std::mem::take(&mut self.declared).into_iter().rev() {
            let declaration = format!("const {ctype} {name} = ");
            let read = self
                .body
                .iter()
                .any(|line| !line.contains(&declaration) && mentions(line, &name));
            if read {
                continue;
            }
            self.body.retain(|line| !line.contains(&declaration));
            match bytes {
                Some(bytes) => self.integer_bytes -= bytes,
                None => self.locals[0] -= 1,
            }
            self.counts[0] -= i64::from(self.counted_loads.contains(&name));
        }
    }

    /// An operation node: its kind's spelling over the components of its operands.
    fn op(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        place: &Place,
        shape: &[i64],
    ) -> Result<Value, Refusal> {
        let kind = OpKind::of(ctx, h)?;
        let dtype = safe::ttype_of(ctx, h).map_err(refused)?.dtype;
        let args = promoted(kind, self.operands(ctx, h)?, &dtype);
        let refs: Vec<&Value> = args.iter().collect();
        if matches!(
            kind,
            OpKind::Lu
                | OpKind::LuInfo
                | OpKind::LuSolve
                | OpKind::Chol
                | OpKind::CholInfo
                | OpKind::ChoSolve
                | OpKind::LuDet
                | OpKind::CholFactor
        ) || factors::writes(kind)
            || eigh::writes(kind)
        {
            let side = if kind == OpKind::LuInfo || kind == OpKind::CholInfo {
                vec![]
            } else {
                safe::operands(ctx, h)
                    .map_err(refused)?
                    .into_iter()
                    .map(|o| safe::ttype_of(ctx, o).map(|t| t.shape))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(refused)?
            };
            return self.factor_op(kind, &refs, &side, place, &dtype);
        }
        let parts = if is_whole(&dtype) && kind != OpKind::Cast {
            self.whole_op(kind, &refs, &dtype)?
        } else if kind == OpKind::Cast {
            // to a real from a real, an integer or a truth value; to an integer from a real or another integer
            let from = safe::operands(ctx, h)
                .map_err(refused)?
                .first()
                .map(|o| safe::ttype_of(ctx, *o))
                .transpose()
                .map_err(refused)?
                .map(|t| t.dtype)
                .unwrap_or_default();
            let to = dtype.clone();
            let [a] = refs.as_slice() else {
                return Err(nib("a conversion of other than one value"));
            };
            if is_whole(&to) && matches!(from.as_str(), "f64" | "f32") {
                a.parts.iter().map(|p| from_real(p, &to)).collect()
            } else if is_whole(&to) && is_whole(&from) {
                // between integer elements the value is kept where the target's row holds every value of the source's, else
                // wrapped to the target's bits through its unsigned type
                let (source, target) = (integers::row(&from), integers::row(&to));
                let holds = matches!((source, target), (Some(s), Some(t))
                    if (s.signed == t.signed && t.bits >= s.bits) || (t.signed && t.bits > s.bits));
                let (signed, unsigned) = (c_integer(&to), unsigned_type(&to).unwrap_or_default());
                a.parts
                    .iter()
                    .map(|p| {
                        if holds {
                            format!("(({signed}){p})")
                        } else {
                            format!("(({signed})(({unsigned}){p}))")
                        }
                    })
                    .collect()
            } else {
                if !matches!(to.as_str(), "f64" | "f32")
                    || !(matches!(from.as_str(), "f64" | "f32" | "bool") || is_whole(&from))
                {
                    return Err(nib(format!(
                        "the C target converts to a real from a real, an integer or a truth value, a real to an integer, or an integer to another, not {from} to {to}"
                    )));
                }
                a.parts
                    .iter()
                    .map(|p| {
                        if a.truth || a.integer.is_some() {
                            format!("((hawk_real_t)({p}))")
                        } else {
                            p.clone()
                        }
                    })
                    .collect()
            }
        } else if matches!(
            kind,
            OpKind::Mv | OpKind::Mm | OpKind::Transpose | OpKind::Outer
        ) {
            let shapes = safe::operands(ctx, h)
                .map_err(refused)?
                .into_iter()
                .map(|o| safe::ttype_of(ctx, o).map(|t| t.shape))
                .collect::<Result<Vec<_>, _>>()
                .map_err(refused)?;
            self.matrix(kind, &refs, &shapes)?
        } else if kind == OpKind::Component {
            let [vector] = refs.as_slice() else {
                return Err(nib("a component of other than one vector"));
            };
            let source = safe::operands(ctx, h)
                .map_err(refused)?
                .first()
                .copied()
                .ok_or_else(|| nib("a component of no operand"))?;
            let at = flat_place(
                &aether_writers::body::component_index(ctx, h)?,
                &safe::ttype_of(ctx, source).map_err(refused)?.shape,
            )?;
            vec![vector
                .parts
                .get(at)
                .cloned()
                .ok_or_else(|| nib("a component past the vector's end"))?]
        } else if matches!(
            kind,
            OpKind::ComponentAt | OpKind::SetComponentAt | OpKind::AddAt
        ) {
            self.element_at(ctx, h, kind, &refs, place)?
        } else {
            self.spell(kind, &refs, width(shape))?
        };
        // a vector built of truth values is one: its components are held as `int`, as a condition reads them
        let truth = (kind == OpKind::Vec && refs.iter().all(|r| r.truth))
            || matches!(
                kind,
                OpKind::Lt
                    | OpKind::Le
                    | OpKind::Gt
                    | OpKind::Ge
                    | OpKind::Eq
                    | OpKind::Ne
                    | OpKind::Land
                    | OpKind::Lor
                    | OpKind::Lnot
                    | OpKind::Isnan
                    | OpKind::Isinf
                    | OpKind::Isfinite
            );
        if let Some(word) = DOMAIN_KINDS.iter().find(|w| **w == kind.name()) {
            // a division by a literal other than zero is proven; any other operand is not
            let literal_divisor = kind == OpKind::Div
                && safe::operands(ctx, h)
                    .map_err(refused)?
                    .get(1)
                    .map(|d| safe::class_is(ctx, *d, "Const"))
                    .transpose()
                    .map_err(refused)?
                    .unwrap_or(false)
                && safe::operands(ctx, h)
                    .map_err(refused)?
                    .get(1)
                    .map(|d| safe::field_real(ctx, *d, "literal"))
                    .transpose()
                    .map_err(refused)?
                    .flatten()
                    .is_some_and(|d| literal(d).ok().as_deref() != Some("((hawk_real_t)0.0)"));
            if !literal_divisor {
                let (checked, need) = match kind {
                    OpKind::Div => (1, 2),
                    OpKind::Sqrt => (0, 1),
                    OpKind::Rsqrt | OpKind::Log | OpKind::Log2 | OpKind::Log10 | OpKind::Log1p => {
                        (0, 2)
                    }
                    _ => (0, 3),
                };
                let operand = safe::operands(ctx, h)
                    .map_err(refused)?
                    .get(checked)
                    .copied();
                let (safe, why) = match (operand, need) {
                    // the inverse trigonometric kinds need an operand clipped to [-1, 1]
                    (Some(o), 3) if kind != OpKind::Acosh && kind != OpKind::Atanh => (
                        self.unit_clip(ctx, o)?,
                        "the operand is clipped to [-1, 1]".to_string(),
                    ),
                    (Some(o), 1 | 2) => {
                        let sign = self.sign(ctx, o)?;
                        let held = ["unknown", "not negative", "positive"][usize::from(sign)];
                        (sign >= need, format!("the operand is {held}"))
                    }
                    _ => (false, String::new()),
                };
                let why = if safe {
                    why
                } else {
                    format!("{word} is defined on part of the reals; its operand is not proven in the domain")
                };
                self.domain.push((place.site, word, safe, why));
            }
        }
        if matches!(kind, OpKind::Eq | OpKind::Ne) {
            self.equality.push(place.site);
        }
        let like = Value {
            parts: vec![],
            truth,
            integer: (is_whole(&dtype) && !truth).then(|| dtype.clone()),
        };
        let names = parts
            .iter()
            .enumerate()
            .map(|(c, expr)| self.local_like(format!("{}_{c}", place.stem), expr, &like))
            .collect();
        Ok(Value {
            parts: names,
            ..like
        })
    }

    /// A factorisation of a square matrix, the status of one, or a solve against one, in the order of operations of the numerics
    /// library's routines. A factor is held in arrays named by the node's stem: the value of the factor node is that stem, which
    /// its consumers read the arrays through. Every loop variable and temporary carries the stem, so nothing shadows.
    fn factor_op(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        shapes: &[Vec<i64>],
        place: &Place,
        dtype: &str,
    ) -> Result<Value, Refusal> {
        if factors::writes(kind) {
            return self.factor_more(kind, args, shapes, place);
        }
        if eigh::writes(kind) {
            return self.eigh_op(kind, args, shapes, place);
        }
        let stem = place.stem.clone();
        let real = "hawk_real_t";
        let narrow = c_integer("int32");
        let (zero, one, half) = (
            "((hawk_real_t)0.0)",
            "((hawk_real_t)1.0)",
            "((hawk_real_t)0.5)",
        );
        let mut code: Vec<String> = vec![];
        let value = match kind {
            OpKind::LuInfo | OpKind::CholInfo => {
                let [factor] = args else {
                    return Err(nib("a status of other than one factor"));
                };
                // the status is of the node's dtype: an integer of its row, or the unit's real
                let info = format!("{}_info", factor.parts[0]);
                let integer = is_whole(dtype).then(|| dtype.to_string());
                let name = match &integer {
                    Some(whole) => self.integer_local(
                        format!("{stem}_0"),
                        &format!("(({}){info})", c_integer(whole)),
                        whole,
                    ),
                    None => self.local(
                        format!("{stem}_0"),
                        &format!("((hawk_real_t){info})"),
                        false,
                    ),
                };
                return Ok(Value {
                    parts: vec![name],
                    truth: false,
                    integer,
                });
            }
            OpKind::LuDet | OpKind::CholFactor => {
                let [factor] = args else {
                    return Err(nib("a read of other than one factor"));
                };
                let base = factor.parts[0].clone();
                if kind == OpKind::LuDet {
                    // the product of the diagonal, negated once per row exchange; zero when the factorisation failed
                    let n = shapes
                        .first()
                        .and_then(|s| s.first())
                        .copied()
                        .ok_or_else(|| nib("a determinant of no factor"))?;
                    code.push(format!("{real} {stem}_d = {zero};"));
                    code.push(format!("if ({base}_info == 0) {{"));
                    code.push(format!("    {stem}_d = {one};"));
                    code.push(format!(
                        "    for (int64_t {stem}_k = 0; {stem}_k < {n}; {stem}_k++) {{"
                    ));
                    code.push(format!(
                        "        {stem}_d *= {base}_a[{stem}_k * {n} + {stem}_k];"
                    ));
                    code.push(format!(
                        "        if ((int64_t){base}_piv[{stem}_k] != {stem}_k) {{"
                    ));
                    code.push(format!("            {stem}_d = -{stem}_d;"));
                    code.push("        }".into());
                    code.push("    }".into());
                    code.push("}".into());
                    self.counts[2] += n;
                    self.body_extend(code);
                    let name = self.local(format!("{stem}_0"), &format!("{stem}_d"), false);
                    return Ok(Value {
                        parts: vec![name],
                        truth: false,
                        integer: None,
                    });
                }
                let cells = shapes
                    .first()
                    .map(|s| s.iter().product::<i64>())
                    .ok_or_else(|| nib("a factor of no shape"))?;
                code.push(format!("{real} {stem}_f[{cells}];"));
                code.push(format!(
                    "for (int64_t {stem}_t = 0; {stem}_t < {cells}; {stem}_t++) {{"
                ));
                code.push(format!(
                    "    {stem}_f[{stem}_t] = ({base}_info == 0) ? {base}_l[{stem}_t] : {zero};"
                ));
                code.push("}".into());
                Value {
                    parts: (0..cells).map(|t| format!("{stem}_f[{t}]")).collect(),
                    truth: false,
                    integer: None,
                }
            }
            OpKind::Lu | OpKind::Chol => {
                let n = shapes
                    .first()
                    .and_then(|s| s.first())
                    .copied()
                    .ok_or_else(|| nib("a factorisation of no matrix"))?;
                let [matrix] = args else {
                    return Err(nib("a factorisation of other than one matrix"));
                };
                let cells = n * n;
                if kind == OpKind::Lu {
                    code.push(format!("{real} {stem}_a[{cells}];"));
                    code.push(format!("{narrow} {stem}_piv[{n}];"));
                    for (t, part) in matrix.parts.iter().enumerate() {
                        code.push(format!("{stem}_a[{t}] = {part};"));
                    }
                    code.push(format!("{narrow} {stem}_info = 0;"));
                    let fabs = self.call("fabs");
                    code.push(format!(
                        "for (int64_t {stem}_j = 0; {stem}_j < {n}; {stem}_j++) {{"
                    ));
                    code.push(format!(
                        "    for (int64_t {stem}_i = 0; {stem}_i < {n}; {stem}_i++) {{"
                    ));
                    code.push(format!("        const int64_t {stem}_m = {stem}_i < {stem}_j ? {stem}_i : {stem}_j;"));
                    code.push(format!("        {real} {stem}_acc = {zero};"));
                    code.push(format!(
                        "        for (int64_t {stem}_k = 0; {stem}_k < {stem}_m; {stem}_k++) {{"
                    ));
                    code.push(format!("            {stem}_acc += {stem}_a[{stem}_i * {n} + {stem}_k] * {stem}_a[{stem}_k * {n} + {stem}_j];"));
                    code.push("        }".into());
                    code.push(format!(
                        "        {stem}_a[{stem}_i * {n} + {stem}_j] -= {stem}_acc;"
                    ));
                    code.push("    }".into());
                    code.push(format!("    int64_t {stem}_p = {stem}_j;"));
                    code.push(format!(
                        "    {real} {stem}_big = {fabs}({stem}_a[{stem}_j * {n} + {stem}_j]);"
                    ));
                    code.push(format!(
                        "    for (int64_t {stem}_i = {stem}_j + 1; {stem}_i < {n}; {stem}_i++) {{"
                    ));
                    code.push(format!("        const {real} {stem}_v = {fabs}({stem}_a[{stem}_i * {n} + {stem}_j]);"));
                    code.push(format!("        if ({stem}_v > {stem}_big) {{ {stem}_big = {stem}_v; {stem}_p = {stem}_i; }}"));
                    code.push("    }".into());
                    code.push(format!("    {stem}_piv[{stem}_j] = ({narrow}){stem}_p;"));
                    code.push(format!(
                        "    if ({stem}_a[{stem}_p * {n} + {stem}_j] != {zero}) {{"
                    ));
                    code.push(format!("        if ({stem}_p != {stem}_j) {{"));
                    code.push(format!(
                        "            for (int64_t {stem}_c = 0; {stem}_c < {n}; {stem}_c++) {{"
                    ));
                    code.push(format!("                const {real} {stem}_t = {stem}_a[{stem}_j * {n} + {stem}_c];"));
                    code.push(format!("                {stem}_a[{stem}_j * {n} + {stem}_c] = {stem}_a[{stem}_p * {n} + {stem}_c];"));
                    code.push(format!(
                        "                {stem}_a[{stem}_p * {n} + {stem}_c] = {stem}_t;"
                    ));
                    code.push("            }".into());
                    code.push("        }".into());
                    code.push(format!("        const {real} {stem}_r = {one} / {stem}_a[{stem}_j * {n} + {stem}_j];"));
                    code.push(format!("        for (int64_t {stem}_i = {stem}_j + 1; {stem}_i < {n}; {stem}_i++) {{"));
                    code.push(format!(
                        "            {stem}_a[{stem}_i * {n} + {stem}_j] *= {stem}_r;"
                    ));
                    code.push("        }".into());
                    code.push(format!("    }} else if ({stem}_info == 0) {{ {stem}_info = ({narrow})({stem}_j + 1); }}"));
                    code.push("}".into());
                    self.equality.push(place.site);
                    self.domain.push((place.site, "div", false, format!("{} is defined on part of the reals; its operand is not proven in the domain", "div")));
                } else {
                    // the factor takes the symmetric part of the matrix, so the matrix is staged and read at both triangles
                    let sqrt = self.call("sqrt");
                    code.push(format!("{real} {stem}_src[{cells}];"));
                    code.push(format!("{real} {stem}_l[{cells}];"));
                    for (t, part) in matrix.parts.iter().enumerate() {
                        code.push(format!("{stem}_src[{t}] = {part};"));
                    }
                    code.push(format!(
                        "for (int64_t {stem}_t = 0; {stem}_t < {cells}; {stem}_t++) {{"
                    ));
                    code.push(format!("    {stem}_l[{stem}_t] = {zero};"));
                    code.push("}".into());
                    code.push(format!("{narrow} {stem}_info = 0;"));
                    code.push(format!(
                        "for (int64_t {stem}_j = 0; {stem}_j < {n}; {stem}_j++) {{"
                    ));
                    code.push(format!("    if ({stem}_info == 0) {{"));
                    code.push(format!("        {real} {stem}_d = {half} * {stem}_src[{stem}_j * {n} + {stem}_j] + {half} * {stem}_src[{stem}_j * {n} + {stem}_j];"));
                    code.push(format!(
                        "        for (int64_t {stem}_k = 0; {stem}_k < {stem}_j; {stem}_k++) {{"
                    ));
                    code.push(format!("            {stem}_d -= {stem}_l[{stem}_j * {n} + {stem}_k] * {stem}_l[{stem}_j * {n} + {stem}_k];"));
                    code.push("        }".into());
                    code.push(format!("        if ({stem}_d > {zero}) {{"));
                    code.push(format!(
                        "            const {real} {stem}_ljj = {sqrt}({stem}_d);"
                    ));
                    code.push(format!(
                        "            {stem}_l[{stem}_j * {n} + {stem}_j] = {stem}_ljj;"
                    ));
                    code.push(format!("            for (int64_t {stem}_i = {stem}_j + 1; {stem}_i < {n}; {stem}_i++) {{"));
                    code.push(format!("                {real} {stem}_s = {half} * {stem}_src[{stem}_i * {n} + {stem}_j] + {half} * {stem}_src[{stem}_j * {n} + {stem}_i];"));
                    code.push(format!("                for (int64_t {stem}_k = 0; {stem}_k < {stem}_j; {stem}_k++) {{"));
                    code.push(format!("                    {stem}_s -= {stem}_l[{stem}_i * {n} + {stem}_k] * {stem}_l[{stem}_j * {n} + {stem}_k];"));
                    code.push("                }".into());
                    code.push(format!("                {stem}_l[{stem}_i * {n} + {stem}_j] = {stem}_s / {stem}_ljj;"));
                    code.push("            }".into());
                    code.push(format!(
                        "        }} else {{ {stem}_info = ({narrow})({stem}_j + 1); }}"
                    ));
                    code.push("    }".into());
                    code.push("}".into());
                    self.domain.push((place.site, "sqrt", false, format!("{} is defined on part of the reals; its operand is not proven in the domain", "sqrt")));
                    self.domain.push((place.site, "div", false, format!("{} is defined on part of the reals; its operand is not proven in the domain", "div")));
                }
                self.counts[2] += n * n * n;
                Value {
                    parts: vec![stem.clone()],
                    truth: false,
                    integer: None,
                }
            }
            _ => {
                // a solve: the right-hand side's n rows of k columns are copied into the result, which each column solves in place
                let [factor, rhs] = args else {
                    return Err(nib("a solve of other than a factor and a right-hand side"));
                };
                let shape = shapes
                    .get(1)
                    .ok_or_else(|| nib("a solve of no right-hand side"))?;
                let n = shape[0];
                let k = shape.get(1).copied().unwrap_or(1);
                let base = factor.parts[0].clone();
                let x = format!("{stem}_x");
                let at = |i: &str, c: &str| format!("{x}[({i}) * {k} + {c}]");
                code.push(format!("{real} {x}[{}];", n * k));
                for (t, part) in rhs.parts.iter().enumerate() {
                    code.push(format!("{x}[{t}] = {part};"));
                }
                code.push(format!("if ({base}_info == 0) {{"));
                code.push(format!(
                    "    for (int64_t {stem}_c = 0; {stem}_c < {k}; {stem}_c++) {{"
                ));
                let c = format!("{stem}_c");
                let (i, j, p, r, v) = (
                    format!("{stem}_i"),
                    format!("{stem}_j"),
                    format!("{stem}_p"),
                    format!("{stem}_r"),
                    format!("{stem}_s"),
                );
                let l = if kind == OpKind::LuSolve {
                    format!("{base}_a")
                } else {
                    format!("{base}_l")
                };
                if kind == OpKind::LuSolve {
                    // the row exchanges in order, then the unit lower triangle forward, then the upper triangle backward
                    code.push(format!(
                        "        for (int64_t {stem}_q = 0; {stem}_q < {n}; {stem}_q++) {{"
                    ));
                    code.push(format!(
                        "            const int64_t {p} = (int64_t){base}_piv[{stem}_q];"
                    ));
                    code.push(format!("            if ({p} != {stem}_q && {p} < {n}) {{"));
                    code.push(format!(
                        "                const {real} {stem}_t = {};",
                        at(&format!("{stem}_q"), &c)
                    ));
                    code.push(format!(
                        "                {} = {};",
                        at(&format!("{stem}_q"), &c),
                        at(&p, &c)
                    ));
                    code.push(format!("                {} = {stem}_t;", at(&p, &c)));
                    code.push("            }".into());
                    code.push("        }".into());
                }
                code.push(format!(
                    "        for (int64_t {i} = 0; {i} < {n}; {i}++) {{"
                ));
                code.push(format!("            {real} {v} = {};", at(&i, &c)));
                code.push(format!(
                    "            for (int64_t {j} = 0; {j} < {i}; {j}++) {{"
                ));
                code.push(format!(
                    "                {v} -= {l}[{i} * {n} + {j}] * {};",
                    at(&j, &c)
                ));
                code.push("            }".into());
                if kind == OpKind::LuSolve {
                    code.push(format!("            {} = {v};", at(&i, &c)));
                } else {
                    code.push(format!(
                        "            {} = {v} / {l}[{i} * {n} + {i}];",
                        at(&i, &c)
                    ));
                }
                code.push("        }".into());
                code.push(format!(
                    "        for (int64_t {r} = 0; {r} < {n}; {r}++) {{"
                ));
                code.push(format!("            const int64_t {i} = {n} - 1 - {r};"));
                code.push(format!("            {real} {v} = {};", at(&i, &c)));
                code.push(format!(
                    "            for (int64_t {j} = {i} + 1; {j} < {n}; {j}++) {{"
                ));
                if kind == OpKind::LuSolve {
                    code.push(format!(
                        "                {v} -= {l}[{i} * {n} + {j}] * {};",
                        at(&j, &c)
                    ));
                } else {
                    code.push(format!(
                        "                {v} -= {l}[{j} * {n} + {i}] * {};",
                        at(&j, &c)
                    ));
                }
                code.push("            }".into());
                code.push(format!(
                    "            {} = {v} / {l}[{i} * {n} + {i}];",
                    at(&i, &c)
                ));
                code.push("        }".into());
                code.push("    }".into());
                code.push("} else {".into());
                code.push(format!(
                    "    for (int64_t {stem}_t = 0; {stem}_t < {}; {stem}_t++) {{",
                    n * k
                ));
                code.push(format!("        {x}[{stem}_t] = {zero};"));
                code.push("    }".into());
                code.push("}".into());
                self.domain.push((place.site, "div", false, format!("{} is defined on part of the reals; its operand is not proven in the domain", "div")));
                self.counts[2] += n * n * k;
                Value {
                    parts: (0..n * k).map(|t| format!("{x}[{t}]")).collect(),
                    truth: false,
                    integer: None,
                }
            }
        };
        self.body_extend(code);
        Ok(value)
    }

    /// Writes lines of statements at the indent of the line being written.
    fn body_extend(&mut self, code: Vec<String>) {
        let pad = self.pad();
        self.body
            .extend(code.into_iter().map(|line| format!("{pad}{line}")));
    }

    /// The expressions of the components of `kind` over `args`, `width` of them.
    fn spell(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        width: usize,
    ) -> Result<Vec<String>, Refusal> {
        let part = |v: &Value, c: usize| {
            if v.parts.len() == 1 {
                v.parts[0].clone()
            } else {
                v.parts[c].clone()
            }
        };
        let each = |f: &dyn Fn(usize) -> String| (0..width).map(f).collect::<Vec<_>>();
        let word = kind.name();
        let wrong_arity = || {
            nib(format!(
                "the C target writes {word} over its own operand count only"
            ))
        };
        Ok(match (kind, args) {
            (OpKind::Add | OpKind::Sub | OpKind::Mul, [a, b]) => {
                let op = match kind {
                    OpKind::Add => '+',
                    OpKind::Sub => '-',
                    _ => '*',
                };
                self.counts[2] += width as i64;
                each(&|c| format!("({} {op} {})", part(a, c), part(b, c)))
            }
            (OpKind::Div, [a, b]) if b.parts.len() == 1 && width > 1 => {
                // a vector over a scalar multiplies by one reciprocal, as the host's expression does
                self.counts[2] += width as i64 + 1;
                let reciprocal = format!("({ONE} / {})", b.parts[0]);
                each(&|c| format!("({reciprocal} * {})", part(a, c)))
            }
            (OpKind::Div, [a, b]) => {
                self.counts[2] += width as i64;
                each(&|c| format!("({} / {})", part(a, c), part(b, c)))
            }
            (OpKind::Neg, [a]) => {
                self.counts[2] += width as i64;
                each(&|c| format!("({} * (hawk_real_t)-1.0)", part(a, c)))
            }
            (OpKind::Abs, [a]) => self.libm("fabs", a, width),
            (
                OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge | OpKind::Eq | OpKind::Ne,
                [a, b],
            ) => {
                let op = match kind {
                    OpKind::Lt => "<",
                    OpKind::Le => "<=",
                    OpKind::Gt => ">",
                    OpKind::Ge => ">=",
                    OpKind::Eq => "==",
                    _ => "!=",
                };
                each(&|c| format!("({} {op} {})", part(a, c), part(b, c)))
            }
            (OpKind::Land | OpKind::Lor, [a, b]) => {
                let op = if kind == OpKind::Land { "&&" } else { "||" };
                each(&|c| format!("({} {op} {})", part(a, c), part(b, c)))
            }
            (OpKind::Lnot, [a]) => each(&|c| format!("(!{})", part(a, c))),
            (OpKind::Dot, [a, b]) => {
                let terms: Vec<String> = (0..a.parts.len())
                    .map(|c| format!("({} * {})", a.parts[c], b.parts[c]))
                    .collect();
                self.counts[2] += 2 * a.parts.len() as i64 - 1;
                vec![self.fold(&terms)]
            }
            (OpKind::Norm, [a]) => {
                let terms: Vec<String> = a.parts.iter().map(|p| format!("({p} * {p})")).collect();
                self.counts[2] += 2 * a.parts.len() as i64 - 1;
                self.counts[3] += 1;
                let sqrt = self.call("sqrt");
                let sum = self.fold(&terms);
                vec![format!("{sqrt}({sum})")]
            }
            (OpKind::Sum, [a]) => {
                self.counts[2] += a.parts.len() as i64 - 1;
                vec![self.fold(&a.parts)]
            }
            (OpKind::Vec, parts) => parts.iter().map(|p| p.parts[0].clone()).collect(),
            (OpKind::Splat, [a]) if a.parts.len() == 1 => vec![a.parts[0].clone(); width],
            (OpKind::Rsqrt, [a]) => {
                let sqrt = self.call("sqrt");
                self.counts[2] += width as i64;
                self.counts[3] += width as i64;
                each(&|c| format!("({ONE} / {sqrt}({}))", part(a, c)))
            }
            (OpKind::Sign, [a]) => each(&|c| {
                let x = part(a, c);
                // a NaN stays itself, as the host's text gives it
                format!("(({x} > (hawk_real_t)0.0) ? {ONE} : (({x} < (hawk_real_t)0.0) ? (hawk_real_t)-1.0 : (({x} == {x}) ? (hawk_real_t)0.0 : {x})))")
            }),
            (OpKind::Cross, [a, b]) if a.parts.len() == 3 && b.parts.len() == 3 => {
                self.counts[2] += 9;
                (0..3)
                    .map(|k| {
                        let (j, l) = ((k + 1) % 3, (k + 2) % 3);
                        format!(
                            "(({} * {}) - ({} * {}))",
                            a.parts[j], b.parts[l], a.parts[l], b.parts[j]
                        )
                    })
                    .collect()
            }
            (OpKind::QuatMul, [a, b]) if a.parts.len() == 4 && b.parts.len() == 4 => {
                // (l_i * r_j) terms per output component, in aether's left-to-right order
                const PAIRS: [[(usize, usize); 4]; 4] = [
                    [(0, 0), (1, 1), (2, 2), (3, 3)],
                    [(0, 1), (1, 0), (2, 3), (3, 2)],
                    [(0, 2), (1, 3), (2, 0), (3, 1)],
                    [(0, 3), (1, 2), (2, 1), (3, 0)],
                ];
                const SIGNS: [[char; 3]; 4] = [
                    ['-', '-', '-'],
                    ['+', '+', '-'],
                    ['-', '+', '+'],
                    ['+', '-', '+'],
                ];
                self.counts[2] += 28;
                (0..4)
                    .map(|k| {
                        let term =
                            |(i, j): (usize, usize)| format!("({} * {})", a.parts[i], b.parts[j]);
                        let mut e = term(PAIRS[k][0]);
                        for (pair, sign) in PAIRS[k][1..].iter().zip(SIGNS[k]) {
                            e = format!("({e} {sign} {})", term(*pair));
                        }
                        e
                    })
                    .collect()
            }
            (OpKind::QuatConj, [q]) if q.parts.len() == 4 => {
                self.counts[2] += 3;
                let flip = |k: usize| format!("({} * (hawk_real_t)-1.0)", q.parts[k]);
                vec![q.parts[0].clone(), flip(1), flip(2), flip(3)]
            }
            (OpKind::QuatRecip, [q]) if q.parts.len() == 4 => {
                self.counts[2] += 12;
                let squares: Vec<String> = q.parts.iter().map(|p| format!("({p} * {p})")).collect();
                let sum = self.fold(&squares);
                let r = format!("({ONE} / {sum})");
                let flip = |k: usize| format!("({} * (hawk_real_t)-1.0)", q.parts[k]);
                vec![
                    format!("({r} * {})", q.parts[0]),
                    format!("({r} * {})", flip(1)),
                    format!("({r} * {})", flip(2)),
                    format!("({r} * {})", flip(3)),
                ]
            }
            (OpKind::QuatRotate, [q, v]) if q.parts.len() == 4 && v.parts.len() == 3 => {
                self.counts[2] += 27;
                // t = 2 (u x v); the rotated component i is v_i + w t_i + (u_j t_k - u_k t_j)
                let t = |i: usize| {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    format!(
                        "((hawk_real_t)2.0 * (({} * {}) - ({} * {})))",
                        q.parts[j + 1],
                        v.parts[k],
                        q.parts[k + 1],
                        v.parts[j]
                    )
                };
                (0..3)
                    .map(|i| {
                        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                        format!(
                            "(({} + ({} * {})) + (({} * {}) - ({} * {})))",
                            v.parts[i],
                            q.parts[0],
                            t(i),
                            q.parts[j + 1],
                            t(k),
                            q.parts[k + 1],
                            t(j)
                        )
                    })
                    .collect()
            }
            (OpKind::RandomUniform | OpKind::RandomNormal, [seed, counter]) => {
                self.draws[usize::from(kind == OpKind::RandomNormal)] = true;
                self.counts[3] += 1;
                // the stream of a draw is its seed, salted by the distribution, its sample and its counter
                let (name, salt) = if kind == OpKind::RandomUniform {
                    ("hawk_uniform01", "UINT64_C(0x243F6A8885A308D3)")
                } else {
                    ("hawk_standard_normal", "UINT64_C(0x13198A2E03707344)")
                };
                if kind == OpKind::RandomNormal {
                    for libm in ["sqrt", "log", "sin"] {
                        self.call(libm);
                    }
                }
                vec![format!(
                    "{name}({} ^ {salt}, i, {})",
                    stream_word(seed),
                    stream_word(counter)
                )]
            }
            (OpKind::Fma, [a, b, c]) => {
                let fma = self.call("fma");
                self.counts[3] += width as i64;
                each(&|k| format!("{fma}({}, {}, {})", part(a, k), part(b, k), part(c, k)))
            }
            (OpKind::Isnan | OpKind::Isinf | OpKind::Isfinite, [a]) => {
                each(&|c| format!("{}({})", word, part(a, c)))
            }
            (kind, [a]) if LIBM_UNARY.contains(&kind.name()) => {
                let name = LIBM_UNARY
                    .iter()
                    .find(|n| **n == kind.name())
                    .copied()
                    .unwrap_or_default();
                self.libm(name, a, width)
            }
            (OpKind::Maximum | OpKind::Minimum, [a, b]) => {
                self.extrema[usize::from(kind == OpKind::Minimum)] = true;
                self.counts[2] += width as i64;
                each(&|c| format!("hawk_{word}({}, {})", part(a, c), part(b, c)))
            }
            (kind, [a, b]) if LIBM_BINARY.iter().any(|(k, _)| *k == kind.name()) => {
                let name = LIBM_BINARY
                    .iter()
                    .find(|(k, _)| *k == kind.name())
                    .map_or("", |(_, n)| *n);
                let name = self.call(name);
                self.counts[3] += width as i64;
                each(&|c| format!("{name}({}, {})", part(a, c), part(b, c)))
            }
            (
                OpKind::Add
                | OpKind::Sub
                | OpKind::Mul
                | OpKind::Div
                | OpKind::Neg
                | OpKind::Abs
                | OpKind::Dot
                | OpKind::Norm
                | OpKind::Sum
                | OpKind::Fma
                | OpKind::Lnot
                | OpKind::Land
                | OpKind::Lor,
                _,
            ) => return Err(wrong_arity()),
            _ => {
                return Err(nib(format!(
                    "the C target does not write the op kind {word}"
                )))
            }
        })
    }

    /// One element of a value read, replaced or increased at an index known only at run time (`component_at`, `set_component_at`,
    /// `add_at`). The value is held as one expression per component, so each component is selected by comparing the index with its
    /// own position: a read picks the component whose position the index names (an index past the end reads the last one), and a
    /// replacement or an increase rewrites that component and keeps the others. No array is declared and no access can leave the
    /// value, which keeps the unit free of run-time bounds to check.
    fn element_at(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        kind: OpKind,
        args: &[&Value],
        place: &Place,
    ) -> Result<Vec<String>, Refusal> {
        let source = safe::operands(ctx, h)
            .map_err(refused)?
            .first()
            .copied()
            .ok_or_else(|| nib("an element access of no value"))?;
        let shape = safe::ttype_of(ctx, source).map_err(refused)?.shape;
        let extra = usize::from(kind != OpKind::ComponentAt);
        let ([held, rest @ ..], true) = (args, args.len() == 1 + shape.len() + extra) else {
            return Err(nib(
                "an element access at a run-time index that does not give one index per axis of the value",
            ));
        };
        if held.truth || rest.iter().any(|v| v.truth || v.parts.len() != 1) {
            return Err(nib(
                "an element access at a run-time index of a truth value or of an index that is not one number",
            ));
        }
        // each index is held in its own type and compared with a coordinate in it; the new value is a real
        let indices: Vec<(String, bool)> = rest[..shape.len()]
            .iter()
            .enumerate()
            .map(|(k, index)| {
                let name = self.local_like(format!("{}_i{k}", place.stem), &index.parts[0], index);
                (name, index.integer.is_some())
            })
            .collect();
        let new = rest.get(shape.len()).map(|value| {
            let value = value.as_dtype("f64");
            self.local(format!("{}_v", place.stem), &value.parts[0], false)
        });
        // the component at flat position `at` is the one the indices name when each index equals its coordinate there
        let named = |at: usize| {
            let mut left = at;
            let mut tests = vec![];
            for ((index, whole), &extent) in indices.iter().zip(&shape).rev() {
                let extent = extent as usize;
                if *whole {
                    tests.push(format!("({index} == {})", left % extent));
                } else {
                    tests.push(format!("({index} == (hawk_real_t){})", left % extent));
                }
                left /= extent;
            }
            tests.reverse();
            tests.join(" && ")
        };
        let parts = &held.parts;
        let Some(new) = new else {
            self.counts[4] += 1;
            let (last, others) = parts
                .split_last()
                .ok_or_else(|| nib("an element of no value"))?;
            let mut chain = last.clone();
            for (at, part) in others.iter().enumerate().rev() {
                chain = self.bounded(format!("({} ? {part} : {chain})", named(at)), false);
            }
            return Ok(vec![chain]);
        };
        if kind == OpKind::AddAt {
            self.counts[2] += parts.len() as i64;
        }
        Ok(parts
            .iter()
            .enumerate()
            .map(|(at, part)| {
                let result = if kind == OpKind::AddAt {
                    format!("({part} + {new})")
                } else {
                    new.clone()
                };
                format!("({} ? {result} : {part})", named(at))
            })
            .collect())
    }

    /// An operation of integer elements, its operands already of the result's dtype, done in the integer of that dtype as its row
    /// states it: `+ - *` and negation through the unsigned type of the same bits (they wrap at the row's width), the quotients and
    /// remainders with the numerics contract's edges (a zero divisor gives zero, and on a signed dtype a divisor of -1 gives the
    /// wrapped negation and a remainder of zero, so the minimum divided by -1 is never computed), and a shift by the row's width
    /// or more, or by a negative count, gives zero (or -1 for a negative value shifted right).
    fn whole_op(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        dtype: &str,
    ) -> Result<Vec<String>, Refusal> {
        let word = kind.name();
        let integer = integers::row(dtype).ok_or_else(|| {
            nib(format!(
                "the C target writes {word} of the integer dtype {dtype} only with its row"
            ))
        })?;
        let bits = integer.bits;
        let int = |v: &Value| v.parts[0].clone();
        self.counts[2] += 1;
        let text = match (kind, args) {
            (OpKind::Add | OpKind::Sub | OpKind::Mul, [a, b]) => {
                let op = match kind {
                    OpKind::Add => "+",
                    OpKind::Sub => "-",
                    _ => "*",
                };
                wrapped(&int(a), op, &int(b), dtype)
            }
            (OpKind::Neg, [a]) => wrapped("0", "-", &int(a), dtype),
            // a sign test is written for a signed row only: an unsigned value is never below zero
            (OpKind::Abs, [a]) if !integer.signed => int(a),
            (OpKind::Abs, [a]) => {
                let x = int(a);
                let negated = wrapped("0", "-", &x, dtype);
                format!("(({x} < 0) ? {negated} : {x})")
            }
            (OpKind::Min | OpKind::Max, [a, b]) => {
                let (x, y) = (int(a), int(b));
                let op = if kind == OpKind::Min { "<" } else { ">" };
                format!("(({y} {op} {x}) ? {y} : {x})")
            }
            (OpKind::Div | OpKind::Floordiv | OpKind::Mod, [a, b]) => {
                let (x, y) = (int(a), int(b));
                // an unsigned row's floor division is its division, and its remainder the remainder
                let quotient = match kind {
                    OpKind::Div => format!("({x} / {y})"),
                    OpKind::Floordiv if !integer.signed => format!("({x} / {y})"),
                    OpKind::Mod if !integer.signed => format!("({x} % {y})"),
                    OpKind::Floordiv => format!(
                        "(({x} / {y}) - ((({x} % {y}) != 0) && (({x} < 0) != ({y} < 0)) ? 1 : 0))"
                    ),
                    _ => format!(
                        "(({x} % {y}) + ((({x} % {y}) != 0) && ((({x} % {y}) < 0) != ({y} < 0)) ? {y} : 0))"
                    ),
                };
                let by_minus_one = match kind {
                    OpKind::Mod => "0".to_string(),
                    _ => wrapped("0", "-", &x, dtype),
                };
                if integer.signed {
                    format!("(({y} == 0) ? 0 : (({y} == -1) ? {by_minus_one} : {quotient}))")
                } else {
                    format!("(({y} == 0) ? 0 : {quotient})")
                }
            }
            (OpKind::Band | OpKind::Bor | OpKind::Bxor, [a, b]) => {
                let op = match kind {
                    OpKind::Band => '&',
                    OpKind::Bor => '|',
                    _ => '^',
                };
                format!("({} {op} {})", int(a), int(b))
            }
            (OpKind::Invert, [a]) => format!("(~{})", int(a)),
            (OpKind::Shl | OpKind::Shr, [a, b]) => {
                let (x, y) = (int(a), int(b));
                let (moved, far) = if kind == OpKind::Shl {
                    (wrapped(&x, "<<", &y, dtype), "0".to_string())
                } else {
                    // past the width, the sign of a signed value fills it, an unsigned one empties; each operand of the
                    // choice is of the operation's own row
                    let row_type = c_integer(dtype);
                    let far = if integer.signed {
                        format!("(({x} < 0) ? ({row_type})-1 : ({row_type})0)")
                    } else {
                        format!("({row_type})0")
                    };
                    (format!("({x} >> {y})"), far)
                };
                format!("(((uint64_t){y} < {bits}U) ? {moved} : {far})")
            }
            (OpKind::ClampIndex, [k, n]) => {
                let (k, n) = (int(k), int(n));
                let last = wrapped(&n, "-", "1", dtype);
                let above = format!("(({k} >= {n}) ? {last} : {k})");
                if integer.signed {
                    format!("(({k} < 0) ? 0 : {above})")
                } else {
                    above
                }
            }
            _ => {
                return Err(nib(format!(
                    "the C target writes {word} of integer elements over its own operands only"
                )))
            }
        };
        Ok(vec![text])
    }

    /// `name` (a libm function of one argument) applied to each component of `a`.
    fn libm(&mut self, name: &str, a: &Value, width: usize) -> Vec<String> {
        let name = self.call(name);
        self.counts[3] += width as i64;
        (0..width)
            .map(|c| {
                format!(
                    "{name}({})",
                    if a.parts.len() == 1 {
                        &a.parts[0]
                    } else {
                        &a.parts[c]
                    }
                )
            })
            .collect()
    }

    /// The value of a carried slot after its loop: the carried variables, which hold the last trip's result.
    fn loop_value(&self, ctx: RxCtxPtr, h: u32) -> Result<Value, Refusal> {
        let slot = safe::field_int(ctx, h, "literal")
            .map_err(refused)?
            .and_then(|k| usize::try_from(k).ok())
            .ok_or_else(|| nib("a loop value of no slot"))?;
        let lp = *safe::operands(ctx, h)
            .map_err(refused)?
            .first()
            .ok_or_else(|| nib("a loop value of no loop"))?;
        self.loops
            .get(&lp)
            .and_then(|slots| slots.get(slot))
            .cloned()
            .ok_or_else(|| nib("a loop value read before its loop was written"))
    }

    /// A loop of at most `trip` trips: the carried values are variables set to their initial values, the body is written once inside
    /// a `for`, and the next values of a trip are all computed before any carried variable is set. A loop the author bounded by a
    /// run-time count runs that many trips clamped into `[0, trip]` (the last ones for a counted tail); one a sample can leave
    /// early tests its break where the loop says it sits, as the host's text does.
    fn lp(
        &mut self,
        ctx: RxCtxPtr,
        walk: u32,
        unit: &Unit,
        h: u32,
        place: &Place,
    ) -> Result<(), Refusal> {
        let refs = |name: &str| safe::field_node_list(ctx, h, name).map(Option::unwrap_or_default);
        let (carries, nexts, exit_values) = (
            refs("carries").map_err(refused)?,
            refs("nexts").map_err(refused)?,
            refs("exit_values").map_err(refused)?,
        );
        let exit_cond = safe::field_nodes(ctx, h, "exit_cond")
            .map_err(refused)?
            .and_then(|c| c.first().copied());
        let count = safe::field_nodes(ctx, h, "count")
            .map_err(refused)?
            .and_then(|c| c.first().copied());
        let dynamic = aether_writers::ir::spelled_text(ctx, h, "dynamic")?;
        if dynamic.as_deref() == Some("open") {
            return Err(nib(
                "the C target writes no loop without a stated maximum trip count",
            ));
        }
        let int = |name: &str| {
            safe::field_int(ctx, h, name)
                .map_err(refused)?
                .ok_or_else(|| nib(format!("a loop of no {name}")))
        };
        let (start, step, trip) = (int("start")?, int("step")?, int("trip")?);
        let inits: Vec<u32> = safe::operands(ctx, h)
            .map_err(refused)?
            .into_iter()
            .take(carries.len())
            .collect();
        let mut slots = vec![];
        for (j, (&carry, &init)) in carries.iter().zip(&inits).enumerate() {
            let ty = safe::ttype_of(ctx, carry).map_err(refused)?;
            // a carry is of its own dtype: the unit's real, or an integer of its row
            if !matches!(ty.dtype.as_str(), "f64" | "f32") && !is_whole(&ty.dtype) {
                return Err(nib(format!(
                    "the C target carries reals and integers through a loop, not {}",
                    ty.dtype
                )));
            }
            let from = self.operand(ctx, init)?.as_dtype(&ty.dtype);
            let integer = is_whole(&ty.dtype).then(|| ty.dtype.clone());
            let (ctype, bytes) = match &integer {
                Some(whole) => (
                    c_integer(whole),
                    integers::integer_bytes(whole).unwrap_or_default(),
                ),
                None => ("hawk_real_t".to_string(), if self.single { 4 } else { 8 }),
            };
            let pad = self.pad();
            let names: Vec<String> = (0..width(&ty.shape))
                .map(|c| {
                    let name = format!("{}c{j}_{c}", place.stem);
                    let value = if from.parts.len() == 1 {
                        &from.parts[0]
                    } else {
                        &from.parts[c]
                    };
                    self.body.push(format!("{pad}{ctype} {name} = {value};"));
                    name
                })
                .collect();
            self.carried += names.len() as i64 * bytes;
            let value = Value {
                parts: names,
                truth: false,
                integer,
            };
            self.values.insert(carry, value.clone());
            slots.push(value);
        }
        let counter = format!("{}t", place.stem);
        let index = safe::field_nodes(ctx, h, "index")
            .map_err(refused)?
            .and_then(|r| r.first().copied())
            .ok_or_else(|| nib("a loop of no index"))?;
        let index_dtype = safe::ttype_of(ctx, index).map_err(refused)?.dtype;
        self.values.insert(
            index,
            Value {
                parts: vec![loop_index(start, step, &counter, &index_dtype)],
                truth: false,
                integer: Some(index_dtype.clone()),
            },
        );
        // the trip counter counts one sample's trips, which the loop's stated maximum bounds
        let counter_type = c_integer(integers::counter_for(trip));
        let (first, past) = match count {
            None => ("0".to_string(), trip.to_string()),
            Some(n) => {
                let count = self.operand(ctx, n)?;
                let n = &count.parts[0];
                let trips = format!("{}n", place.stem);
                let pad = self.pad();
                // a NaN count runs no trip; a count past the stated maximum runs the maximum
                let clamped = if count.integer.is_some() {
                    format!("({n} > 0) ? (({n} < {trip}) ? ({counter_type}){n} : {trip}) : 0")
                } else {
                    format!("({n} > (hawk_real_t)0.0) ? (({n} < (hawk_real_t){trip}.0) ? ({counter_type}){n} : {trip}) : 0")
                };
                self.body
                    .push(format!("{pad}const {counter_type} {trips} = {clamped};"));
                if safe::field_flag(ctx, h, "count_tail")
                    .map_err(refused)?
                    .unwrap_or(false)
                {
                    (format!("{trip} - {trips}"), trip.to_string())
                } else {
                    ("0".to_string(), trips)
                }
            }
        };
        let tapes = self.declare_tapes(ctx, walk, h, &place.stem, trip, &carries)?;
        let pad = self.pad();
        self.body.push(format!(
            "{pad}for ({counter_type} {counter} = {first}; {counter} < {past}; {counter}++) {{"
        ));
        self.depth += 1;
        self.record_tapes(&tapes, &slots, &counter);
        let before = self.counts;
        let listed = self.trips.len();
        let body = safe::body_nodes(ctx, h).map_err(refused)?;
        let form = match exit_cond {
            None => "",
            Some(_) if exit_values == carries => "head",
            Some(_) if exit_values == nexts => "tail",
            Some(_) => "middle",
        };
        let before_break = match (form, exit_cond) {
            ("head" | "middle", Some(cond)) => self.needed(
                ctx,
                &body,
                std::iter::once(cond).chain(exit_values.iter().copied()),
            )?,
            _ => vec![],
        };
        for &inner in body.iter().filter(|n| before_break.contains(n)) {
            self.node(ctx, walk, unit, inner, Some(place))?;
        }
        if let (Some(cond), "head" | "middle") = (exit_cond, form) {
            self.leave(ctx, place, cond, &carries, &slots, &exit_values)?;
        }
        for &inner in body.iter().filter(|n| !before_break.contains(n)) {
            self.node(ctx, walk, unit, inner, Some(place))?;
        }
        // the writes the loop makes in each trip come after the values they store, and before the carried values move
        for sink in refs("body_sinks").map_err(refused)? {
            self.node(ctx, walk, unit, sink, Some(place))?;
        }
        let pad = self.pad();
        let mut updates = vec![];
        for (j, (&next, slot)) in nexts.iter().zip(&slots).enumerate() {
            let value = self.operand(ctx, next)?.as_value_of(slot);
            let ctype = slot.c_type();
            for (c, carried) in slot.parts.iter().enumerate() {
                let name = format!("{}n{j}_{c}", place.stem);
                let part = if value.parts.len() == 1 {
                    &value.parts[0]
                } else {
                    &value.parts[c]
                };
                self.body
                    .push(format!("{pad}const {ctype} {name} = {part};"));
                updates.push(format!("{pad}{carried} = {name};"));
            }
        }
        let flag = match (exit_cond, form) {
            (Some(cond), "tail") => {
                let held = self.operand(ctx, cond)?.parts.remove(0);
                Some(self.local(format!("{}x", place.stem), &held, true))
            }
            _ => None,
        };
        self.body.extend(updates);
        if let Some(flag) = flag {
            let pad = self.pad();
            self.body.push(format!("{pad}if ({flag}) {{"));
            self.body.push(format!("{pad}    break;"));
            self.body.push(format!("{pad}}}"));
        }
        self.depth -= 1;
        let pad = self.pad();
        self.body.push(format!("{pad}}}"));

        for (now, was) in self.counts.iter_mut().zip(before) {
            *now += (*now - was) * (trip - 1);
        }
        let inner: i64 = self.trips.drain(listed..).map(|(_, t)| t).sum();
        self.trips.push((place.site, trip * (1 + inner)));
        self.loops.insert(h, slots);
        Ok(())
    }

    /// The nodes of `body` the `roots` read, directly or through other body nodes: what a break needs written before it.
    fn needed(
        &self,
        ctx: RxCtxPtr,
        body: &[u32],
        roots: impl Iterator<Item = u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let (mut need, mut stack): (Vec<u32>, Vec<u32>) = (vec![], roots.collect());
        while let Some(h) = stack.pop() {
            if !body.contains(&h) || need.contains(&h) {
                continue;
            }
            need.push(h);
            stack.extend(safe::operands(ctx, h).map_err(refused)?);
        }
        Ok(need)
    }

    /// The break of a head or middle exit: when the condition holds, the carried slots whose value at the break differs from the
    /// one they hold are set (every new value is read before any is set) and the loop is left.
    fn leave(
        &mut self,
        ctx: RxCtxPtr,
        place: &Place,
        cond: u32,
        carries: &[u32],
        slots: &[Value],
        exit_values: &[u32],
    ) -> Result<(), Refusal> {
        let test = self.operand(ctx, cond)?.parts.remove(0);
        let pad = self.pad();
        self.body.push(format!("{pad}if ({test}) {{"));
        self.depth += 1;
        let pad = self.pad();
        let mut sets = vec![];
        for (j, (&carry, &exit)) in carries.iter().zip(exit_values).enumerate() {
            if exit == carry {
                continue;
            }
            let value = self.operand(ctx, exit)?.as_value_of(&slots[j]);
            let ctype = slots[j].c_type();
            for (c, carried) in slots[j].parts.iter().enumerate() {
                let name = format!("{}x{j}_{c}", place.stem);
                let part = &value.parts[if value.parts.len() == 1 { 0 } else { c }];
                self.body
                    .push(format!("{pad}const {ctype} {name} = {part};"));
                sets.push(format!("{pad}{carried} = {name};"));
            }
        }
        self.body.extend(sets);
        self.body.push(format!("{pad}break;"));
        self.depth -= 1;
        let pad = self.pad();
        self.body.push(format!("{pad}}}"));
        Ok(())
    }

    /// The components of a matrix product, a transpose or an outer product over operands of the given shapes: matrices are row-major
    /// and each dot of a product folds right-nested, as the numerics contract fixes.
    fn matrix(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        shapes: &[Vec<i64>],
    ) -> Result<Vec<String>, Refusal> {
        let dims = |s: &Vec<i64>, rank: usize| -> Result<Vec<usize>, Refusal> {
            if s.len() == rank {
                Ok(s.iter().map(|d| *d as usize).collect())
            } else {
                Err(nib(format!(
                    "the C target writes {} over operands of rank {rank} only",
                    kind.name()
                )))
            }
        };
        let arith = &mut 0i64;
        let parts = match (kind, args, shapes) {
            (OpKind::Mv, [m, v], [ms, _]) => {
                let (rows, cols) = (dims(ms, 2)?[0], dims(ms, 2)?[1]);
                let mut parts = vec![];
                for r in 0..rows {
                    *arith += 2 * cols as i64 - 1;
                    let terms: Vec<String> = (0..cols)
                        .map(|c| format!("({} * {})", m.parts[r * cols + c], v.parts[c]))
                        .collect();
                    parts.push(self.fold(&terms));
                }
                parts
            }
            (OpKind::Mm, [l, r], [ls, rs]) => {
                let (rows, inner) = (dims(ls, 2)?[0], dims(ls, 2)?[1]);
                let cols = dims(rs, 2)?[1];
                let mut parts = vec![];
                for at in 0..rows * cols {
                    let (i, j) = (at / cols, at % cols);
                    *arith += 2 * inner as i64 - 1;
                    let terms: Vec<String> = (0..inner)
                        .map(|k| {
                            format!("({} * {})", l.parts[i * inner + k], r.parts[k * cols + j])
                        })
                        .collect();
                    parts.push(self.fold(&terms));
                }
                parts
            }
            (OpKind::Transpose, [m], [ms]) => {
                let (rows, cols) = (dims(ms, 2)?[0], dims(ms, 2)?[1]);
                (0..rows * cols)
                    .map(|at| m.parts[(at % rows) * cols + at / rows].clone())
                    .collect()
            }
            (OpKind::Outer, [u, v], _) => {
                *arith += (u.parts.len() * v.parts.len()) as i64;
                u.parts
                    .iter()
                    .flat_map(|a| v.parts.iter().map(move |b| format!("({a} * {b})")))
                    .collect()
            }
            _ => {
                return Err(nib(format!(
                    "the C target writes {} over its own operand count only",
                    kind.name()
                )))
            }
        };
        self.counts[2] += *arith;
        Ok(parts)
    }

    /// A choice among branches by a selector clamped to them: every branch is computed, as the predicated form of the host does, and
    /// the chain picks the one the clamped selector names, the last for any beyond it.
    fn dispatch(
        &mut self,
        ctx: RxCtxPtr,
        walk: u32,
        h: u32,
        place: &Place,
        shape: &[i64],
    ) -> Result<Value, Refusal> {
        let ops = self.operands(ctx, h)?;
        let [selector, branches @ ..] = ops.as_slice() else {
            return Err(nib("a dispatch of no selector"));
        };
        let [first, ..] = branches else {
            return Err(nib("a dispatch of no branch"));
        };
        let k = branches.len();
        // the selector is clamped in its own type, and each branch's position is compared with it in that type
        let branch = |j: usize| match selector.integer {
            Some(_) => j.to_string(),
            None => format!("(hawk_real_t){j}.0"),
        };
        let (s, last) = (&selector.parts[0], branch(k - 1));
        let clamped = format!(
            "(({s} < {zero}) ? {zero} : (({s} > {last}) ? {last} : {s}))",
            zero = branch(0)
        );
        let chosen = match &selector.integer {
            Some(whole) => self.integer_local(format!("{}_k", place.stem), &clamped, whole),
            None => self.local(format!("{}_k", place.stem), &clamped, false),
        };
        if safe::class_is(ctx, h, "AutoDispatch").map_err(refused)? {
            // an automatic dispatch counts the branch it takes, for the caller to read
            let at = safe::dispatch_nodes(ctx, walk)
                .map_err(refused)?
                .iter()
                .position(|&d| d == h)
                .ok_or_else(|| nib("an automatic dispatch the walk does not list"))?;
            let mix = binding_name("lookup", 0, &mix_plane(&format!("dispatch{at}")))?;
            let pad = self.pad();
            self.body.push(format!(
                "{pad}args->{mix}[(int64_t){chosen}] = args->{mix}[(int64_t){chosen}] + 1U;"
            ));
        }
        let dtype = safe::ttype_of(ctx, h).map_err(refused)?.dtype;
        let branches: Vec<Value> = branches.iter().map(|b| b.as_dtype(&dtype)).collect();
        let like = Value {
            parts: vec![],
            truth: first.truth,
            integer: branches[0].integer.clone(),
        };
        let pick = |v: &Value, c: usize| v.parts[if v.parts.len() == 1 { 0 } else { c }].clone();
        let parts: Vec<String> = (0..width(shape))
            .map(|c| {
                let mut chain = pick(&branches[k - 1], c);
                for j in (0..k - 1).rev() {
                    let link = format!(
                        "(({chosen} == {}) ? {} : {chain})",
                        branch(j),
                        pick(&branches[j], c)
                    );
                    chain = self.bounded_like(link, &like);
                }
                self.local_like(format!("{}_{c}", place.stem), &chain, &like)
            })
            .collect();
        Ok(Value { parts, ..like })
    }

    /// An indexed read of a plane at another sample or cell: one index per axis, under the node's edge rule. A table with stated axes
    /// is row-major with those extents; a plane without axes has one run-time axis, whose extent is the sample count for a plane
    /// of samples and the `_len` field for a table.
    fn at(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        place: &Place,
        shape: &[i64],
        slots: &[Slot],
    ) -> Result<Value, Refusal> {
        let operands = safe::operands(ctx, h).map_err(refused)?;
        let [plane, ..] = operands.as_slice() else {
            return Err(nib("an indexed read of no plane"));
        };
        let (name, role) = (
            safe::text_field(ctx, *plane, "name").map_err(refused)?,
            aether_writers::ir::spelled_role(ctx, *plane)?,
        );
        let slot = slots
            .iter()
            .find(|s| s.name == name && s.role.name() == role)
            .ok_or_else(|| {
                nib(format!(
                    "an indexed read of {name} of role {role} the C target has no argument for"
                ))
            })?;
        if matches!(slot.role, Role::Terminated | Role::Uniform) {
            return Err(nib(format!("an indexed read of {name} of role {role}")));
        }
        let field = field_of(slot)?;
        let edge = safe::text_field(ctx, h, "edge").map_err(refused)?;
        let indices: Vec<String> = self
            .operands(ctx, h)?
            .iter()
            .skip(1)
            .map(index_of)
            .collect::<Result<_, Refusal>>()?;
        let (position, inside, stride) = element_place(
            slot,
            has_length(slot, &self.counters),
            &name,
            &field,
            &indices,
            &edge,
        )?;
        // an index is proven when every one is a literal inside the stated extent of its axis
        let proven = match &slot.axes {
            Some(axes) if axes.len() + 1 == operands.len() => {
                let mut all = true;
                for (index, axis) in operands.iter().skip(1).zip(axes) {
                    let literal = if safe::class_is(ctx, *index, "Const").map_err(refused)? {
                        safe::field_real(ctx, *index, "literal").map_err(refused)?
                    } else {
                        None
                    };
                    all &= literal
                        .zip(axis.extent)
                        .is_some_and(|(at, extent)| at >= 0.0 && at < extent as f64);
                }
                all
            }
            _ => false,
        };
        self.indexed.push((place.site, proven));
        // an element of an integer plane is read in its row's type
        let like = Value {
            parts: vec![],
            truth: false,
            integer: integer_element(&slot.dtype).map(|_| slot.dtype.name().to_string()),
        };
        let outside = if like.integer.is_some() {
            "0"
        } else {
            "(hawk_real_t)0.0"
        };
        let components = width(shape);
        let mut parts = vec![];
        for c in 0..components {
            // a row of a plane: its components, one run of the axes apart
            let at = if components == 1 {
                position.clone()
            } else {
                format!("({c} * {stride}) + {position}")
            };
            let element = format!("args->{field}[{at}]");
            let read = if inside.is_empty() {
                element
            } else {
                format!("(({}) ? {element} : {outside})", inside.join(" && "))
            };
            self.counts[4] += 1;
            parts.push(self.local_like(format!("{}_{c}", place.stem), &read, &like));
        }
        Ok(Value { parts, ..like })
    }

    /// A choice between two values by a condition, component by component.
    fn select(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        place: &Place,
        shape: &[i64],
    ) -> Result<Value, Refusal> {
        let ops = self.operands(ctx, h)?;
        let [cond, yes, no] = ops.as_slice() else {
            return Err(nib(
                "a choice that does not have a condition and two values",
            ));
        };
        let dtype = safe::ttype_of(ctx, h).map_err(refused)?.dtype;
        let (yes, no) = (&yes.as_dtype(&dtype), &no.as_dtype(&dtype));
        let pick = |v: &Value, c: usize| {
            if v.parts.len() == 1 {
                v.parts[0].clone()
            } else {
                v.parts[c].clone()
            }
        };
        let exprs: Vec<String> = (0..width(shape))
            .map(|c| format!("({} ? {} : {})", pick(cond, c), pick(yes, c), pick(no, c)))
            .collect();
        // a choice between truth values is a truth value, one between integers of a dtype an integer of it
        let like = Value {
            parts: vec![],
            truth: yes.truth && no.truth,
            integer: yes.integer.clone().filter(|_| no.integer == yes.integer),
        };
        let parts = exprs
            .iter()
            .enumerate()
            .map(|(c, e)| self.local_like(format!("{}_{c}", place.stem), e, &like))
            .collect();
        Ok(Value { parts, ..like })
    }

    /// A store of the sample's components into the plane the node names.
    fn assign(
        &mut self,
        ctx: RxCtxPtr,
        h: u32,
        shape: &[i64],
        slots: &[Slot],
    ) -> Result<(), Refusal> {
        let name = safe::text_field(ctx, h, "name").map_err(refused)?;
        let role = aether_writers::ir::spelled_role(ctx, h)?;
        let slot = slots
            .iter()
            .find(|s| s.name == name && s.role.name() == role && !reads(s.role))
            .ok_or_else(|| {
                nib(format!(
                    "a store into {name} of role {role} the C target has no argument for"
                ))
            })?;
        let field = field_of(slot)?;
        let source = self.operands(ctx, h)?;
        let value = source.first().ok_or_else(|| nib("a store of no value"))?;
        if value.truth || value.parts.len() != width(shape) {
            return Err(nib(format!(
                "a store into {name} of a value that is not its {} real components",
                width(shape)
            )));
        }
        let pad = self.pad();
        let lines: Vec<String> = value
            .stored_as(&slot.dtype)
            .parts
            .iter()
            .enumerate()
            .map(|(c, part)| format!("{pad}args->{field}[({c} * n_samples) + i] = {part};"))
            .collect();
        self.counts[1] += lines.len() as i64;
        self.stores.extend(lines);
        Ok(())
    }

    /// A row of a tape: the values, flattened component by component, stored at the row's place in the sample's tape plane when the
    /// switch is not zero. The tape plane holds `rows * width` components per sample, so component `row * width + k` of sample `i` is at
    /// `(row * width + k) * n_samples + i`, the place every plane component has.
    fn tape_write(&mut self, ctx: RxCtxPtr, h: u32, slots: &[Slot]) -> Result<(), Refusal> {
        let name = safe::text_field(ctx, h, "name").map_err(refused)?;
        let slot = slots
            .iter()
            .find(|s| s.name == name && !reads(s.role))
            .filter(|s| matches!(s.dtype, Dtype::F64 | Dtype::F32))
            .ok_or_else(|| {
                nib(format!(
                    "a tape write into {name} the C target has no argument for"
                ))
            })?;
        let width = safe::field_int(ctx, h, "width")
            .map_err(refused)?
            .ok_or_else(|| nib("a tape write holds no width"))?;
        let field = field_of(slot)?;
        let operands = self.operands(ctx, h)?;
        let [row, on, values @ ..] = operands.as_slice() else {
            return Err(nib("a tape write of no row and switch"));
        };
        let ([row], [on], false) = (
            row.parts.as_slice(),
            on.parts.as_slice(),
            row.truth || on.truth,
        ) else {
            return Err(nib("a tape write whose row or switch is not one number"));
        };
        let zero = if operands[1].integer.is_some() {
            "0"
        } else {
            "(hawk_real_t)0.0"
        };
        let pad = self.pad();
        let mut lines = vec![format!("{pad}if ({on} != {zero}) {{")];
        let mut offset = 0;
        let values: Vec<Value> = values.iter().map(|v| v.as_dtype("f64")).collect();
        for part in values.iter().flat_map(|value| &value.parts) {
            lines.push(format!(
                "{pad}    args->{field}[((((hawk_int_t){row}) * {width} + {offset}) * n_samples) + i] = {part};"
            ));
            offset += 1;
        }
        lines.push(format!("{pad}}}"));
        self.counts[1] += offset;
        self.stores.extend(lines);
        Ok(())
    }

    /// A store into a plane inside a loop body: the one form a body commits, an add of each trip's elements into the plane at the
    /// element their key names (`plane[key] += element`, the reverse of a read at the loop's index). A key outside the plane adds
    /// nothing. Any other store in a loop body is refused by name.
    fn assign_in_loop(&mut self, ctx: RxCtxPtr, h: u32, slots: &[Slot]) -> Result<(), Refusal> {
        let (name, role) = (
            safe::text_field(ctx, h, "name").map_err(refused)?,
            aether_writers::ir::spelled_role(ctx, h)?,
        );
        let slot = slots
            .iter()
            .find(|s| s.name == name && s.role.name() == role && !reads(s.role))
            .filter(|s| matches!(s.dtype, Dtype::F64 | Dtype::F32))
            .ok_or_else(|| {
                nib(format!(
                    "a store into {name} of role {role} the C target has no argument for"
                ))
            })?;
        let links = aether_writers::body::stores::storeplan::accumulate_links(ctx, h)?.ok_or_else(|| {
            nib(format!(
                "a store into {name} inside a loop body that does not add each trip's elements at their keys"
            ))
        })?;
        let (field, extent) = (
            field_of(slot)?,
            width(&safe::ttype_of(ctx, h).map_err(refused)?.shape),
        );
        for (link, (key, element)) in links.into_iter().enumerate() {
            let (key, element) = (self.operand(ctx, key)?, self.operand(ctx, element)?);
            let element = element.as_dtype("f64");
            let ([part], [element], false) = (
                key.parts.as_slice(),
                element.parts.as_slice(),
                key.truth || element.truth,
            ) else {
                return Err(nib(format!(
                    "an add into {name} of a key or an element that is not one number"
                )));
            };
            // the key is compared with the plane's extent in its own type
            let held = self.local_like(format!("a{h}k{link}"), part, &key);
            let inside = match key.integer {
                Some(_) => format!("({held} >= 0) && ({held} < {extent})"),
                None => {
                    format!("({held} >= (hawk_real_t)0.0) && ({held} < (hawk_real_t){extent}.0)")
                }
            };
            let pad = self.pad();
            self.body.push(format!(
                "{pad}if ({inside}) {{ args->{field}[(((hawk_int_t){held}) * n_samples) + i] += {element}; }}"
            ));
            self.counts[1] += 1;
        }
        Ok(())
    }

    /// A scattered write: the sample's value stored at, or added in sample order to, the element of a plane its index names, under the
    /// node's edge rule. A store, an add, and the folds (minimum, maximum, bit-or) are written; the update that returns the old value and
    /// the add in sample order are refused by name.
    fn update(&mut self, ctx: RxCtxPtr, walk: u32, h: u32, slots: &[Slot]) -> Result<(), Refusal> {
        let op = safe::text_field(ctx, h, "op").map_err(refused)?;
        let store = op == "store";
        let folds = fold::is_fold(&op);
        // A C unit runs its samples one after another in sample order, which is the sample order of the ordered contract: an
        // accumulate in sample order is written as the plain one, a left fold in sample order.
        if !(store || folds || op == "add") {
            return Err(nib(format!(
                "the C target writes a store, an add and the folds min, max and or only, not {op}"
            )));
        }
        let (name, role) = (
            safe::text_field(ctx, h, "name").map_err(refused)?,
            aether_writers::ir::spelled_role(ctx, h)?,
        );
        let slot = slots
            .iter()
            .find(|s| {
                s.name == name
                    && matches!(s.role, Role::PlaneOut | Role::Mutable)
                    && (op == "or" || s.zeroed != (store || folds))
            })
            .filter(|s| {
                matches!(s.dtype, Dtype::F64 | Dtype::F32)
                    || ((folds || store) && integer_element(&s.dtype).is_some())
            })
            .ok_or_else(|| {
                nib(format!(
                    "an accumulate into {name} of role {role} the C target has no argument for"
                ))
            })?;
        let operands = self.operands(ctx, h)?;
        let [value, keys @ ..] = operands.as_slice() else {
            return Err(nib("an accumulate of no value"));
        };
        if keys.is_empty() {
            return if store {
                self.store_own_column(&name, slot, value)
            } else {
                Err(nib(format!(
                    "an {op} into {name} with no key: only a store has a column of its own to go to"
                )))
            };
        }
        // only a store takes the components of a value of rank above zero, each one run of the plane's axes apart
        if value.truth || (value.parts.len() != 1 && !store) {
            return Err(nib(format!(
                "an accumulate into {name} of a value that is not one real"
            )));
        }
        let field = field_of(slot)?;
        let indices: Vec<String> = keys.iter().map(index_of).collect::<Result<_, _>>()?;
        let edge = safe::text_field(ctx, h, "edge").map_err(refused)?;
        let (position, inside, stride) = element_place(
            slot,
            has_length(slot, &self.counters),
            &name,
            &field,
            &indices,
            &edge,
        )?;
        let pad = self.pad();
        let place = format!("args->{field}[{position}]");
        let comp_name = if safe::compensates(ctx, h).map_err(refused)? {
            // the walk states which plane keeps the correction of each compensated accumulate
            let stated =
                aether_writers::ir::companion_pairs(safe::walk_accum_companions(ctx, walk))?;
            Some(aether_writers::ir::analysis::correction_plane(
                &stated, &name,
            )?)
        } else {
            self.correction.clone().filter(|plane| *plane != name)
        };
        let element = value.stored_as(&slot.dtype);
        let add = if store {
            element
                .parts
                .iter()
                .enumerate()
                .map(|(c, part)| {
                    let at = if c == 0 {
                        position.clone()
                    } else {
                        format!("({c} * {stride}) + {position}")
                    };
                    format!("args->{field}[{at}] = {part};")
                })
                .collect::<Vec<_>>()
                .join(" ")
        } else if folds {
            fold::statement(&op, &place, &element.parts[0], &slot.dtype)?
        } else if let Some(comp_name) = comp_name {
            // Neumaier: the exact rounding error of old + term goes to the same element of the correction plane
            let corr = slots
                .iter()
                .find(|s| s.name == comp_name && s.zeroed)
                .ok_or_else(|| {
                    nib(format!(
                        "a compensated accumulate into {name} with no correction plane {comp_name}"
                    ))
                })?;
            let corr = format!("args->{}[{position}]", field_of(corr)?);
            format!(
                "{{ const hawk_real_t old = {place}; const hawk_real_t t = {}; const hawk_real_t s = old + t; const hawk_real_t bb = s - old; \
                 const hawk_real_t e = (old - (s - bb)) + (t - bb); {place} = s; \
                 {corr} = {corr} + (isfinite(s) ? ((e == (hawk_real_t)0.0) ? (hawk_real_t)0.0 : e) : (s - s)); }}",
                element.parts[0]
            )
        } else {
            format!("{place} = {place} + {};", element.parts[0])
        };
        let line = if inside.is_empty() {
            format!("{pad}{add}")
        } else {
            format!("{pad}if ({}) {{ {add} }}", inside.join(" && "))
        };
        self.stores.push(line);
        self.counts[1] += value.parts.len() as i64;
        Ok(())
    }

    /// A scattered write made inside a loop body: written at its place in the trip, not collected for the end of the sample.
    fn update_in_loop(
        &mut self,
        ctx: RxCtxPtr,
        walk: u32,
        h: u32,
        slots: &[Slot],
    ) -> Result<(), Refusal> {
        let before = self.stores.len();
        self.update(ctx, walk, h, slots)?;
        let written = self.stores.split_off(before);
        self.body.extend(written);
        Ok(())
    }

    /// A store with no key into an output plane: the sample's components go to the sample's own column, `(component, sample)`, whatever
    /// the number of components (a wide output).
    fn store_own_column(&mut self, name: &str, slot: &Slot, value: &Value) -> Result<(), Refusal> {
        if value.truth {
            return Err(nib(format!("a store into {name} of a truth value")));
        }
        let field = field_of(slot)?;
        let pad = self.pad();
        for (c, part) in value.stored_as(&slot.dtype).parts.iter().enumerate() {
            self.stores.push(format!(
                "{pad}args->{field}[({c} * n_samples) + i] = {part};"
            ));
        }
        self.counts[1] += value.parts.len() as i64;
        Ok(())
    }

    /// A sum, maximum or minimum over samples: the sample's value goes to its column of the row of 32 samples, which the sample loop
    /// folds pairwise and stores as one cell of the sink's plane (and of its compensation plane for a sum), for the caller to fold.
    /// A sum that states the `ordered` contract is refused: the rows are not added one after another.
    fn sample_sum(
        &mut self,
        ctx: RxCtxPtr,
        walk: u32,
        kernel: &str,
        h: u32,
        slots: &[Slot],
    ) -> Result<(), Refusal> {
        refuse_unwritten_contract(ctx, kernel, &[h], "the embedded C text")?;
        let (op, name) = (
            safe::text_field(ctx, h, "op").map_err(refused)?,
            safe::text_field(ctx, h, "name").map_err(refused)?,
        );
        if !matches!(op.as_str(), "sum" | "max" | "min" | "argmax" | "argmin") {
            return Err(nib(format!("the C target writes no {op} over samples")));
        }
        let find = |wanted: &str| {
            slots
                .iter()
                .find(|s| s.name == wanted && matches!(s.role, Role::PlaneOut | Role::Out))
        };
        let plane = find(&name)
            .filter(|s| matches!(s.dtype, Dtype::F64 | Dtype::F32))
            .ok_or_else(|| {
                nib(format!(
                    "a sum over samples into {name} the C target has no argument for"
                ))
            })?;
        // the companion plane holds the compensation of a sum and the lane of a position; the IR states which sample sums have one
        let named = aether_writers::ir::companion_pairs(safe::walk_companions(ctx, walk))?
            .into_iter()
            .find(|(sum, _)| *sum == name)
            .map(|(_, companion)| companion);
        let comp = match (op.as_str(), named) {
            (_, Some(companion)) => {
                let slot = find(&companion).ok_or_else(|| {
                    nib(format!(
                        "a sum over samples into {name} whose companion plane {companion} the C target has no argument for"
                    ))
                })?;
                Some(field_of(slot)?)
            }
            ("sum", None) => {
                return Err(nib(format!(
                    "a sum over samples into {name} with no compensation plane"
                )))
            }
            _ => None,
        };
        let operands = self.operands(ctx, h)?;
        let value = match operands.as_slice() {
            [v] if !v.truth && v.parts.len() == 1 => v.as_dtype("f64").parts[0].clone(),
            _ => {
                return Err(nib(format!(
                    "a sum over samples into {name} of a value that is not one real"
                )))
            }
        };
        let pad = self.pad();
        self.stores
            .push(format!("{pad}hawk_ss[{}] = {value};", self.sums.len()));
        self.sums.push((op, field_of(plane)?, comp));
        self.counts[2] += 1;
        Ok(())
    }

    /// The finish of a sample: an unfinished sample whose condition holds sets its mask and adds one to the counter cell. The text is
    /// kept for the end of the guarded scope.
    fn finish(&mut self, ctx: RxCtxPtr, h: u32) -> Result<(), Refusal> {
        let name = safe::text_field(ctx, h, "name").map_err(refused)?;
        let mask = binding_name("terminated", 0, &name)?;
        let counter = binding_name("lookup", 0, FINISHED_PLANE)?;
        let cond = self
            .operands(ctx, h)?
            .first()
            .and_then(|v| v.parts.first().cloned())
            .ok_or_else(|| nib("a finish of no condition"))?;
        let pad = self.pad();
        self.epilogue.extend([
            format!("{pad}if ((args->{mask}[i] == 0) && {cond}) {{"),
            format!("{pad}    args->{mask}[i] = 1;"),
            format!("{pad}    args->{counter}[0] = args->{counter}[0] + 1U;"),
            format!("{pad}}}"),
        ]);
        Ok(())
    }
}

/// The flat element a list of indices names in a plane, under an edge rule, and the range tests a `zero` edge adds. A plane with
/// stated axes is row-major with those extents; a plane without axes has one run-time axis, whose extent is the `_len` field of a
/// table or an accumulate target and the sample count for a plane of samples. `indices` are integer expressions.
fn element_place(
    slot: &Slot,
    runtime_length: bool,
    name: &str,
    field: &str,
    indices: &[String],
    edge: &str,
) -> Result<(String, Vec<String>, String), Refusal> {
    let extents: Vec<String> = match &slot.axes {
        Some(axes) => axes
            .iter()
            .map(|a| {
                a.extent.map(|e| e.to_string()).ok_or_else(|| {
                    nib(format!(
                        "an indexed read of {name} along an axis of run-time extent"
                    ))
                })
            })
            .collect::<Result<_, _>>()?,
        None if runtime_length => vec![format!("args->{field}_len")],
        None => vec!["n_samples".to_string()],
    };
    if extents.len() != indices.len() {
        return Err(nib(format!(
            "an indexed read of {name} with {} indices of a plane of {} axes",
            indices.len(),
            extents.len()
        )));
    }
    let mut position = String::new();
    let mut inside = vec![];
    for (k, (index, extent)) in indices.iter().zip(&extents).enumerate() {
        let at = index.clone();
        let one = match edge {
            "clamp" => {
                format!("(({at} < 0) ? 0 : (({at} > ({extent} - 1)) ? ({extent} - 1) : {at}))")
            }
            "wrap" => format!("((({at} % {extent}) + {extent}) % {extent})"),
            "unchecked" => at,
            "zero" => {
                inside.push(format!("(({at} >= 0) && ({at} < {extent}))"));
                at
            }
            other => return Err(nib(format!("the edge rule {other:?}"))),
        };
        position = if k == 0 {
            one
        } else {
            format!("(({position} * {extent}) + {one})")
        };
    }
    // the components of a value of rank above zero lie one run of the plane's axes apart
    let stride = format!("({})", extents.join(" * "));
    Ok((position, inside, stride))
}

/// The sample loop of a unit: its opening lines, its closing lines and the helper functions it calls. A unit with sums over samples
/// walks whole rows of 32 samples (the first row starting at or after the partition's start, the last cut at the sample count), keeps
/// the values of the row in `hawk_ss_rows`, and at the end of each row folds its slots pairwise, slot `l` with slot `l + off` for
/// `off` = 16 down to 1, as the host's row sum does, and stores the row's cell.
fn sample_loop(
    sums: &[(String, String, Option<String>)],
) -> Result<(String, String, String), Refusal> {
    let Some((op, ..)) = sums.first() else {
        return Ok((
            "        for (i = base; i < (base + count); i++) {".into(),
            "        }".into(),
            String::new(),
        ));
    };
    let ops: Vec<&str> = sums.iter().map(|(op, ..)| op.as_str()).collect();
    if !position::compatible(&ops) {
        return Err(nib(format!(
            "the C target writes the columns of a unit over samples with one operation, or with minima, maxima and positions only, not {}",
            ops.join(", ")
        )));
    }
    if ops.iter().any(|op| is_position(op)) {
        let planes: Vec<&str> = sums.iter().map(|(_, plane, _)| plane.as_str()).collect();
        let lanes = sums
            .iter()
            .map(|(_, plane, comp)| {
                comp.as_deref().ok_or_else(|| {
                    nib(format!(
                        "a position over samples with no lane plane beside {plane}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(position::pair_loop(&ops, &planes, &lanes));
    }
    let width = sums.len();
    let identity = match op.as_str() {
        "max" => "-HUGE_VAL".to_string(),
        "min" => "HUGE_VAL".to_string(),
        _ => "(hawk_real_t)0.0".to_string(),
    };
    let helper = format!(
        "/* The combination of two partials (s, c) and (s2, c2): the compensated sum of a sum, the extreme that ignores a NaN otherwise. */
static void hawk_ss_pair(hawk_real_t* s, hawk_real_t* c, hawk_real_t s2, hawk_real_t c2)
{{
    {}
}}
",
        match op.as_str() {
            "sum" => "const hawk_real_t t = *s + s2;
    const hawk_real_t bb = t - *s;
    const hawk_real_t err = (*s - (t - bb)) + (s2 - bb);
    *c = isfinite(t) ? ((*c + c2) + ((err == (hawk_real_t)0.0) ? (hawk_real_t)0.0 : err)) : (hawk_real_t)0.0;
    *s = t;".to_string(),
            other => format!(
                "(void)c;
    (void)c2;
    if (*s != *s) {{
        *s = s2;
    }} else if (s2 == s2) {{
        *s = (s2 {} *s) ? s2 : *s;
    }}",
                if other == "max" { ">" } else { "<" }
            ),
        }
    );
    let stores: Vec<String> = sums
        .iter()
        .enumerate()
        .flat_map(|(k, (_, plane, comp))| {
            let mut lines = vec![format!(
                "                    args->{plane}[i >> 5] = hawk_ss_rows[{k}];"
            )];
            if let Some(comp) = comp {
                lines.push(format!(
                    "                    args->{comp}[i >> 5] = hawk_ss_comp[{k}];"
                ));
            }
            lines
        })
        .collect();
    let open = format!(
        "        const int64_t hawk_lo = ((base + 31) / 32) * 32;
        int64_t hawk_hi = ((base + count + 31) / 32) * 32;
        hawk_real_t hawk_ss_rows[32 * {width}];
        int hawk_slot;
        if (hawk_hi > n_samples) {{
            hawk_hi = n_samples;
        }}
        for (hawk_slot = 0; hawk_slot < (32 * {width}); hawk_slot++) {{
            hawk_ss_rows[hawk_slot] = {identity};
        }}
        for (i = hawk_lo; i < hawk_hi; i++) {{
            hawk_real_t* const hawk_ss = hawk_ss_rows + ((i & 31) * {width});"
    );
    let close = format!(
        "            if (((i & 31) == 31) || ((i + 1) == hawk_hi)) {{
                hawk_real_t hawk_ss_comp[32 * {width}];
                int hawk_off;
                int hawk_l;
                int hawk_k;
                for (hawk_slot = 0; hawk_slot < (32 * {width}); hawk_slot++) {{
                    hawk_ss_comp[hawk_slot] = (hawk_real_t)0.0;
                }}
                for (hawk_off = 16; hawk_off >= 1; hawk_off >>= 1) {{
                    for (hawk_l = 0; hawk_l < hawk_off; hawk_l++) {{
                        for (hawk_k = 0; hawk_k < {width}; hawk_k++) {{
                            hawk_ss_pair(&hawk_ss_rows[(hawk_l * {width}) + hawk_k], &hawk_ss_comp[(hawk_l * {width}) + hawk_k],
                                         hawk_ss_rows[((hawk_l + hawk_off) * {width}) + hawk_k],
                                         hawk_ss_comp[((hawk_l + hawk_off) * {width}) + hawk_k]);
                        }}
                    }}
                }}
{}
                for (hawk_slot = 0; hawk_slot < (32 * {width}); hawk_slot++) {{
                    hawk_ss_rows[hawk_slot] = {identity};
                }}
            }}
        }}",
        stores.join("\n")
    );
    Ok((open, close, helper))
}

/// The counter-based generator of the numerics library as C functions: Philox 4x32 with 10 rounds keyed by the stream's seed over the
/// counter block (counter, sample), then the uniform and the Box-Muller normal that the library derives from the block's words.
fn generator(single: bool, draws: [bool; 2]) -> String {
    let (uniform, normal) = if single {
        (
            "    return (hawk_real_t)((float)(((w[0] >> 9) << 1) | 1u) * 5.9604645e-8f);",
            "    const float k = 2.3283064e-10f * 6.2831855f;
    const float u = (float)(((w[0] >> 9) << 1) | 1u) * 5.9604645e-8f;
    const float v = ((float)w[1] * k) + (k / 2.0f);
    return sqrtf(-2.0f * logf(u)) * sinf(v);",
        )
    } else {
        (
            "    return ((double)w[0] * 2.3283064365386963e-10) + (2.3283064365386963e-10 / 2.0);",
            "    const double k = 1.1102230246251565e-16;
    const double u = (double)((uint64_t)w[0] ^ ((uint64_t)w[1] << 21)) * k + (k / 2.0);
    const double v = (double)((uint64_t)w[2] ^ ((uint64_t)w[3] << 21)) * (k * 2.0) + k;
    return sqrt(-2.0 * log(u)) * sin(v * 3.1415926535897932);",
        )
    };
    format!(
        "/* Philox 4x32 with 10 rounds: the block of four words of a stream's seed at a sample and a counter. */
static void hawk_philox(uint64_t seed, int64_t sample, uint64_t counter, uint32_t w[4])
{{
    uint32_t key_x = (uint32_t)seed;
    uint32_t key_y = (uint32_t)(seed >> 32);
    uint32_t c0 = (uint32_t)counter;
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = (uint32_t)((uint64_t)sample);
    uint32_t c3 = (uint32_t)(((uint64_t)sample) >> 32);
    int round;
    for (round = 0; round < 10; round++) {{
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t n0 = ((uint32_t)(p1 >> 32)) ^ c1 ^ key_x;
        const uint32_t n1 = (uint32_t)p1;
        const uint32_t n2 = ((uint32_t)(p0 >> 32)) ^ c3 ^ key_y;
        const uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        key_x += 0x9E3779B9u;
        key_y += 0xBB67AE85u;
    }}
    w[0] = c0;
    w[1] = c1;
    w[2] = c2;
    w[3] = c3;
}}

{}{}"
        ,
        if draws[0] { format!("
static hawk_real_t hawk_uniform01(uint64_t seed, int64_t sample, uint64_t counter)
{{
    uint32_t w[4];
    hawk_philox(seed, sample, counter, w);
{uniform}
}}
") } else { String::new() },
        if draws[1] { format!("
static hawk_real_t hawk_standard_normal(uint64_t seed, int64_t sample, uint64_t counter)
{{
    uint32_t w[4];
    hawk_philox(seed, sample, counter, w);
{normal}
}}
") } else { String::new() }
    )
}

/// The functions of the maximum and the minimum that keep a missing value the text takes (`[maximum, minimum]`): each is not a
/// number when either operand is, else the larger or the smaller; of a +0 and a -0 either may be the answer.
fn extrema(taken: [bool; 2]) -> String {
    let mut text = String::new();
    for (name, op, written) in [("maximum", "<", taken[0]), ("minimum", ">", taken[1])] {
        if written {
            text += &format!(
                "/* The {name} of a and b, or the NaN when either is one. */
static inline hawk_real_t hawk_{name}(hawk_real_t a, hawk_real_t b)
{{
    return ((!(a {op} b)) && (b == b)) ? a : b;
}}

"
            );
        }
    }
    text
}

/// The place of the element at `index` among the parts of a value of `shape`, which are held row by row: one integer per axis.
fn flat_place(index: &[i64], shape: &[i64]) -> Result<usize, Refusal> {
    if index.len() != shape.len() {
        return Err(nib("a component whose index and value differ in rank"));
    }
    let place = index
        .iter()
        .zip(shape)
        .try_fold(0i64, |place, (&at, &extent)| {
            (0..extent).contains(&at).then_some(place * extent + at)
        });
    place
        .and_then(|place| usize::try_from(place).ok())
        .ok_or_else(|| nib("a component past the value's end"))
}

/// Whether an element type is an integer one.
fn is_whole(dtype: &str) -> bool {
    integers::row(dtype).is_some()
}

/// `x op y` of the integer dtype `dtype`, done in the unsigned type of the same bits and converted back, so that it wraps at the
/// row's width with no undefined behaviour on any text.
fn wrapped(x: &str, op: &str, y: &str, dtype: &str) -> String {
    let (signed, unsigned) = (c_integer(dtype), unsigned_type(dtype).unwrap_or_default());
    format!("(({signed})(({unsigned}){x} {op} ({unsigned}){y}))")
}

/// The index of a loop at the trip `counter`: `start + counter * step`, computed in the index's own dtype `dtype` through its
/// unsigned type, so that it neither overflows the counter's width nor differs from the index the IR states.
fn loop_index(start: i64, step: i64, counter: &str, dtype: &str) -> String {
    let product = wrapped(counter, "*", &c_literal(step), dtype);
    wrapped(&c_literal(start), "+", &product, dtype)
}

/// The C literal of the integer `v`: the 64-bit minimum, which is no literal of C, as an expression.
fn c_literal(v: i64) -> String {
    if v == i64::MIN {
        format!("({} - 1)", i64::MIN + 1)
    } else {
        v.to_string()
    }
}

/// The least and the greatest value of the integer dtype `dtype`, from its row.
fn bounds(dtype: &str) -> Option<(i128, i128)> {
    let integer = integers::row(dtype)?;
    Some(if integer.signed {
        (
            -(1i128 << (integer.bits - 1)),
            (1i128 << (integer.bits - 1)) - 1,
        )
    } else {
        (0, (1i128 << integer.bits) - 1)
    })
}

/// The real `x` (of the unit's real type) as the integer of dtype `dtype`, by the rule of the library's
/// `integer::fromReal` that the unit text calls: NaN gives 0, a real at or below the least value of the row gives the least, one
/// at or above the greatest gives the greatest (each bound compared as the real it converts to), and any other real its
/// integer toward zero, which the row holds, so the conversion is always defined.
fn from_real(x: &str, dtype: &str) -> String {
    let ctype = c_integer(dtype);
    let (least, most) = bounds(dtype).unwrap_or_default();
    let (least, most) = (c_literal(least as i64), most.to_string());
    format!(
        "(({x} != {x}) ? (({ctype})0) : (({x} <= (hawk_real_t){least}) ? (({ctype}){least}) : (({x} >= (hawk_real_t){most}) ? (({ctype}){most}) : (({ctype}){x}))))"
    )
}

/// The C text of an integer constant of dtype `dtype`: its literal in the row's type. `whole` is the literal as an integer when
/// the IR states one, `value` the literal as a real; a value the row does not hold, or that is not a whole number, is refused.
fn integer_literal(dtype: &str, whole: Option<i64>, value: f64) -> Result<String, Refusal> {
    let held = match whole {
        Some(v) => Some(i128::from(v)),
        // a whole real in [-2^63, 2^63) is exactly the integer it converts to
        None if value.fract() == 0.0 && (-(2f64.powi(63))..2f64.powi(63)).contains(&value) => {
            Some(value as i128)
        }
        None => None,
    };
    let (least, most) = bounds(dtype).unwrap_or_default();
    match held {
        Some(v) if (least..=most).contains(&v) => {
            Ok(format!("(({}){})", c_integer(dtype), c_literal(v as i64)))
        }
        _ => Err(nib(format!(
            "the C target writes a constant of {dtype} that its row holds, not {value}"
        ))),
    }
}

/// The integer expression of an index operand of a read or a scattered write: an integer in its own type. An index that is not
/// an integer is refused by name.
fn index_of(index: &Value) -> Result<String, Refusal> {
    match (&index.integer, index.parts.as_slice()) {
        (Some(_), [part]) => Ok(part.clone()),
        _ => Err(nib(
            "an index of a plane that is not one integer of an integer dtype",
        )),
    }
}

/// The dtype two compared values promote to, which a comparison converts them to: the wider of two integers, else the unit's
/// real when either is a real; none when either is a truth value, which compares as it is.
fn compared(args: &[Value]) -> Option<String> {
    if args.iter().any(|a| a.truth) {
        return None;
    }
    let wholes: Option<Vec<&String>> = args.iter().map(|a| a.integer.as_ref()).collect();
    match wholes {
        Some(wholes) => wholes
            .into_iter()
            .max_by_key(|d| integers::row(d).map_or(0, |r| r.bits))
            .cloned(),
        None => Some("f64".into()),
    }
}

/// The operands of an operation of kind `kind` and dtype `dtype` in the C type it computes in (the typing rule of the module):
/// an integer operand of another dtype is converted to the node's dtype, a comparison's operands to the dtype they promote to.
/// A conversion reads its operand as it is, a draw its seed and counter, and an element access at a run-time index its
/// indices (it converts its new value itself).
fn promoted(kind: OpKind, args: Vec<Value>, dtype: &str) -> Vec<Value> {
    let to = match kind {
        OpKind::Cast
        | OpKind::RandomUniform
        | OpKind::RandomNormal
        | OpKind::ComponentAt
        | OpKind::SetComponentAt
        | OpKind::AddAt => return args,
        OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge | OpKind::Eq | OpKind::Ne => {
            match compared(&args) {
                Some(to) => to,
                None => return args,
            }
        }
        _ => dtype.to_string(),
    };
    args.iter().map(|a| a.as_dtype(&to)).collect()
}

impl Value {
    /// The C type of the value's components.
    fn c_type(&self) -> String {
        match (&self.integer, self.truth) {
            (Some(dtype), _) => c_integer(dtype),
            (None, true) => "int".into(),
            (None, false) => "hawk_real_t".into(),
        }
    }

    /// The value as one of dtype `dtype`, the type a node reading it computes in: an integer of another dtype converted to an
    /// integer of `dtype` (a promotion holds every value) or to the unit's real when `dtype` is a real; a real or a truth value,
    /// or a value already of `dtype`, as it is.
    fn as_dtype(&self, dtype: &str) -> Value {
        let Some(from) = &self.integer else {
            return self.clone();
        };
        let (ctype, integer) = match integer_type(Text::C, dtype) {
            _ if from == dtype => return self.clone(),
            Some(ctype) => (ctype, Some(dtype.to_string())),
            None if matches!(dtype, "f64" | "f32") => ("hawk_real_t".to_string(), None),
            None => return self.clone(),
        };
        Value {
            parts: self
                .parts
                .iter()
                .map(|p| format!("(({ctype}){p})"))
                .collect(),
            truth: false,
            integer,
        }
    }

    /// The value as one of the kind of `slot` (a loop's carried value): of its integer dtype, or the unit's real.
    fn as_value_of(&self, slot: &Value) -> Value {
        self.as_dtype(slot.integer.as_deref().unwrap_or("f64"))
    }

    /// The value as an element of a plane of element `dtype` stores it: an integer of another dtype converted to the plane's, a
    /// real to an integer plane by `from_real`, an integer to a real plane as the unit's real; else as it is.
    fn stored_as(&self, dtype: &Dtype) -> Value {
        match (&self.integer, integer_element(dtype)) {
            (None, Some(_)) if !self.truth => Value {
                parts: self
                    .parts
                    .iter()
                    .map(|p| from_real(p, dtype.name()))
                    .collect(),
                truth: false,
                integer: Some(dtype.name().to_string()),
            },
            (Some(_), Some(_)) => self.as_dtype(dtype.name()),
            (Some(_), None) => self.as_dtype("f64"),
            _ => self.clone(),
        }
    }
}

/// The literal of a constant node as a number: a truth value as 1 or 0, any other as the door reads it as a real; none when it
/// has no literal.
fn constant_number(ctx: RxCtxPtr, h: u32) -> Result<Option<f64>, Refusal> {
    if let safe::Scalar::Flag(truth) = safe::field_scalar(ctx, h, "literal").map_err(refused)? {
        return Ok(Some(if truth { 1.0 } else { 0.0 }));
    }
    safe::field_real(ctx, h, "literal").map_err(refused)
}

/// The text of a constant of element type `dtype`: reals and truth values only (an integer constant is `integer_literal`'s).
fn literal_of(dtype: &str, value: f64) -> Result<String, Refusal> {
    match dtype {
        "f64" | "f32" => literal(value),
        "bool" => Ok(if value == 0.0 { "0" } else { "1" }.into()),
        other => Err(nib(format!(
            "the C target writes a constant of element {other} as real or truth only"
        ))),
    }
}

/// The fields of the masks that skip a sample's commit: each mask the unit's guard names counts only if the unit binds it.
fn guard_masks(unit: &Unit, slots: &[Slot]) -> Result<Vec<String>, Refusal> {
    let names = match &unit.kind.guard {
        Guard::Default => vec!["terminated".to_string()],
        Guard::DataOnly => vec![],
        Guard::Masks(masks) => masks.clone(),
    };
    slots
        .iter()
        .filter(|s| s.role == Role::Terminated && names.contains(&s.name))
        .map(field_of)
        .collect()
}

/// The interface row of a slot, as the report states it: a mask the unit finishes samples through and the counter it adds to are read and
/// written.
fn row(
    slot: &Slot,
    finish: Option<&str>,
    inout: bool,
    counters: &Counters,
) -> Result<ArgumentRecord, Refusal> {
    let direction = match slot.role {
        Role::Terminated if finish == Some(slot.name.as_str()) => "inout",
        Role::Lookup if counters.holds(slot) => "inout",
        Role::Lookup => "in",
        Role::PlaneOut if slot.zeroed => "inout",
        Role::Mutable | Role::PlaneOut if inout => "inout",
        role if reads(role) || role == Role::Terminated => "in",
        _ => "out",
    };
    let cells = counters.cells(slot).map(|c| vec![c]);
    let shape = cells.as_ref().unwrap_or(&slot.shape).clone();
    Ok(ArgumentRecord {
        field: field_of(slot)?,
        role: slot.role.name(),
        dir: direction,
        dtype: slot.dtype.name().to_string(),
        shape,
        length: has_length(slot, counters)
            .then(|| length_field(slot))
            .transpose()?,
    })
}

/// The planes the unit counts into and the caller zeroes, by name with their cells: the finished count is one cell, the branch mix of
/// an auto dispatch has one cell per branch.
#[derive(Default)]
struct Counters(Vec<(String, i64)>);

impl Counters {
    /// Whether the slot is one of the counted planes.
    fn holds(&self, slot: &Slot) -> bool {
        self.0.iter().any(|(name, _)| *name == slot.name)
    }

    /// How many cells the slot holds when it is a counted plane.
    fn cells(&self, slot: &Slot) -> Option<i64> {
        self.0
            .iter()
            .find(|(name, _)| *name == slot.name)
            .map(|c| c.1)
    }
}

/// The counted planes of the walk.
fn counter_planes(ctx: RxCtxPtr, walk: u32) -> Result<Counters, Refusal> {
    let mut found = vec![(FINISHED_PLANE.to_string(), 1)];
    for (index, &node) in safe::dispatch_nodes(ctx, walk)
        .map_err(refused)?
        .iter()
        .enumerate()
    {
        if safe::is_a(ctx, node, "auto_dispatch").map_err(refused)? {
            let cells = safe::operands(ctx, node).map_err(refused)?.len() as i64 - 1;
            found.push((mix_plane(&format!("dispatch{index}")), cells));
        }
    }
    Ok(Counters(found))
}

/// Whether a slot is a table of one run-time axis, whose length the caller states in a field of its own.
fn has_length(slot: &Slot, counters: &Counters) -> bool {
    (slot.role == Role::Lookup && !counters.holds(slot)
        || slot.role == Role::PlaneOut && slot.zeroed)
        && slot.axes.is_none()
}

/// The field that holds the length of a table of one run-time axis.
fn length_field(slot: &Slot) -> Result<String, Refusal> {
    Ok(format!("{}_len", field_of(slot)?))
}

/// The header guard of a unit: its name in capitals, with every character a macro name cannot hold turned into `_`.
fn guard(name: &str) -> String {
    let word: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("HAWK_{word}_H")
}

/// The element of a counted plane: the count of finished samples is of its slot's row, an unsigned plane integer (the unit's
/// address type); a mix plane counts in 32 bits.
fn counter_element(slot: &Slot) -> Result<String, Refusal> {
    if slot.name != FINISHED_PLANE {
        return Ok("uint32_t".into());
    }
    match integers::row(slot.dtype.name()) {
        Some(found) if found.counts() => integer_element(&slot.dtype).ok_or_else(|| {
            nib(format!(
                "a count of finished samples of dtype {}",
                slot.dtype.name()
            ))
        }),
        _ => Err(nib(format!(
            "a count of finished samples of dtype {}, which is not an unsigned plane integer",
            slot.dtype.name()
        ))),
    }
}

/// The args struct fields and the interface comment of the header, one per slot.
fn args_struct(
    slots: &[Slot],
    finish: Option<&str>,
    counters: &Counters,
) -> Result<(Vec<String>, Vec<String>), Refusal> {
    let (mut fields, mut notes) = (vec![], vec![]);
    for slot in slots {
        let field = field_of(slot)?;
        let rank = if slot.shape.is_empty() {
            "Scalar".to_string()
        } else {
            format!("{:?}", slot.shape)
        };
        // the pointer type of a plane: one declaration for every element, an integer plane by its own element type
        let declared = |constant: bool| {
            let element = integer_element(&slot.dtype).unwrap_or_else(|| "hawk_real_t".into());
            format!(
                "{:<19}",
                format!("{}{element}*", if constant { "const " } else { "" })
            )
        };
        let (decl, how) = match slot.role {
            // a by-value integer is of its own dtype
            Role::Uniform if integer_element(&slot.dtype).is_some() => (
                format!(
                    "{:<19}{field};",
                    integer_element(&slot.dtype).unwrap_or_default()
                ),
                "by value",
            ),
            Role::Uniform => (format!("hawk_real_t        {field};"), "by value"),
            Role::Terminated if finish == Some(slot.name.as_str()) => (
                format!("uint8_t*           {field};"),
                "mask, one byte per sample, set by the finish",
            ),
            Role::Terminated => (
                format!("const uint8_t*     {field};"),
                "mask, one byte per sample",
            ),
            Role::Lookup if counters.holds(slot) => (
                format!("{:<19}{field};", format!("{}*", counter_element(slot)?)),
                "counter, the caller zeroes it",
            ),
            Role::Lookup => (
                format!("{}{field};", declared(true)),
                "table, read at an index",
            ),
            Role::Mutable | Role::PlaneOut => (
                format!("{}{field};", declared(false)),
                "SoA, pitch n_samples",
            ),
            Role::PlaneIn => (
                format!("{}{field};", declared(true)),
                "SoA, pitch n_samples",
            ),
            _ => (
                format!("hawk_real_t*       {field};"),
                "SoA, pitch n_samples",
            ),
        };
        fields.push(format!(
            "    {decl} /* {} {rank}, {how} */",
            slot.role.name()
        ));
        if has_length(slot, counters) {
            fields.push(format!(
                "    int64_t            {}; /* length of {field}, in elements */",
                length_field(slot)?
            ));
        }
        notes.push(format!(" *   {field}  {}  {}", slot.role.name(), rank));
    }
    Ok((fields, notes))
}

/// The declaration of a unit's entry. A unit that runs once per run has no samples: it takes the arguments alone.
fn entry_signature(name: &str, once: bool) -> String {
    if once {
        format!("hawk_status_t {name}_c(const {name}_args_t* args)")
    } else {
        format!("hawk_status_t {name}_c(const {name}_args_t* args, int64_t base, int64_t count, int64_t n_samples)")
    }
}

/// The header's lines on what the entry validates. The planes of a unit that runs once per run hold one cell each.
fn entry_contract(name: &str, once: bool) -> String {
    if once {
        format!(" *   {name}_c() runs once per run, after the cells of the unit before it are folded into cell 0 of their planes;\n *   every plane it reads or writes holds one cell. It validates args and every plane pointer, and returns HAWK_E_NULL touching nothing.")
    } else {
        format!(" *   {name}_c() validates args, every plane pointer, 0 <= base <= n_samples and\n *   0 <= count <= n_samples - base, and returns HAWK_E_NULL or HAWK_E_RANGE touching nothing.")
    }
}

/// The locals of the entry: the sample index of a loop, or, for a unit that runs once, the one sample and the one-cell pitch its
/// body reads and writes with.
fn entry_locals(once: bool) -> String {
    if once {
        "    const int64_t i = 0;\n    const int64_t n_samples = 1;".to_string()
    } else {
        "    int64_t i;".to_string()
    }
}

/// The range branch of the entry's validation: a unit that runs once has no range, so it has none.
fn entry_range_check(once: bool) -> String {
    if once {
        "        /* no range: the unit runs once */".to_string()
    } else {
        "    } else if ((base < 0) || (base > n_samples) || (count < 0) || (count > (n_samples - base))) {\n        status = HAWK_E_RANGE;".to_string()
    }
}

/// The frame of a unit that runs once: its body in a block, run once with the sample index and pitch of a one-cell plane.
fn once_frame() -> (String, String, String) {
    (
        "        (void)i;\n        (void)n_samples;\n        {".into(),
        "        }".into(),
        String::new(),
    )
}

/// The unit `unit` over the walk `walk`, written as C source, header and report.
///
/// # Errors
/// Refuses, by name, the unit and the node the C target does not write.
pub fn write(ctx: RxCtxPtr, walk: u32, unit: &Unit) -> Result<CUnit, Refusal> {
    check_unit(unit)?;
    let slots = &unit
        .walk
        .as_ref()
        .ok_or_else(|| nib("a unit without a walk"))?
        .slots;
    let mut writer = Writer {
        body: vec![],
        walk,
        represented: HashMap::new(),
        values: HashMap::new(),
        libm: BTreeSet::new(),
        single: unit.scalar == Scalar::Float32,
        indexed: vec![],
        equality: vec![],
        domain: vec![],
        signs: HashMap::new(),
        locals: [0; 2],
        integer_bytes: 0,
        depth: 0,
        loops: HashMap::new(),
        tapes: HashMap::new(),
        trips: vec![],
        carried: 0,
        counts: [0; 5],
        declared: vec![],
        counted_loads: BTreeSet::new(),
        draws: [false; 2],
        extrema: [false; 2],
        correction: match &unit.kind.sink {
            SinkPolicy::Compensated { plane, .. } => Some(plane.clone()),
            SinkPolicy::Plain => None,
        },
        sums: vec![],
        counters: counter_planes(ctx, walk)?,
        prior: BTreeSet::new(),
        stores: vec![],
        epilogue: vec![],
        spills: 0,
    };
    let guards = guard_masks(unit, slots)?;
    if !guards.is_empty() {
        // everything of the sample is inside one `if`, as the host's text guards a masked sample's commit
        writer.depth = 1;
    }
    for h in safe::walk_order(ctx, walk).map_err(refused)? {
        writer.node(ctx, walk, unit, h, None)?;
    }
    let (stores, epilogue) = (
        std::mem::take(&mut writer.stores),
        std::mem::take(&mut writer.epilogue),
    );
    writer.body.extend(stores);
    writer.body.extend(epilogue);
    writer.drop_unread_locals();
    if !guards.is_empty() {
        let skip = guards
            .iter()
            .map(|f| format!("(args->{f}[i] != 0)"))
            .collect::<Vec<_>>()
            .join(" || ");
        writer
            .body
            .insert(0, format!("            if (!({skip})) {{"));
        writer.body.push("            }".to_string());
    }
    let finish = unit.walk.as_ref().and_then(|w| w.finish.as_deref());
    let counters = counter_planes(ctx, walk)?;
    let (bits, ctype) = if writer.single {
        (32, "float")
    } else {
        (64, "double")
    };
    let name = &unit.name;
    let once = matches!(unit.form, Form::Once);
    let guard = guard(name);
    let (fields, notes) = args_struct(slots, finish, &counters)?;
    let checks: Vec<String> = slots
        .iter()
        .filter(|s| s.role != Role::Uniform)
        .map(field_of)
        .collect::<Result<_, _>>()?;
    let missing = if checks.is_empty() {
        "0".to_string()
    } else {
        checks
            .iter()
            .map(|f| format!("(args->{f} == NULL)"))
            .collect::<Vec<_>>()
            .join(" || ")
    };
    let digest = safe::digest(ctx, walk).map_err(refused)?;
    let header = [
        format!("/* {name}.h -- generated by {GENERATOR}; do not edit."),
        format!(" * walk digest  {digest}"),
        " * target       c, C99, serial, freestanding".to_string(),
        " * INTERFACE CONTRACT: planes are SoA; component c of sample i of a rank-1 plane is".to_string(),
        " *   base[(c * n_samples) + i], a rank-0 plane's is base[i]; the pitch is n_samples also for a".to_string(),
        " *   partition [base, base + count).".to_string(),
        " *   field  role  shape".to_string(),
        notes.join("\n"),
        entry_contract(name, once),
        " *   Re-entrant, allocation-free. */".to_string(),
        format!("#ifndef {guard}"),
        format!("#define {guard}"),
        "#include <stdint.h>".to_string(),
        "#include <stddef.h>".to_string(),
        "#ifndef HAWK_EMBEDDED_TYPES".to_string(),
        format!("#define HAWK_EMBEDDED_TYPES {bits}"),
        format!("typedef {ctype} hawk_real_t;"),
        format!("typedef {} hawk_int_t;", c_integer(COUNTER)),
        "typedef enum { HAWK_OK = 0, HAWK_E_NULL = 1, HAWK_E_RANGE = 2 } hawk_status_t;".to_string(),
        format!("#elif HAWK_EMBEDDED_TYPES != {bits}"),
        format!("#error \"{name}.h: float{bits} unit; another header of this build defined hawk_real_t at a different width\""),
        "#endif".to_string(),
        "typedef struct {".to_string(),
        fields.join("\n"),
        format!("}} {name}_args_t;"),
        format!("{};", entry_signature(name, once)),
        "#endif".to_string(),
    ]
    .join("\n")
        + "\n";
    let (loop_open, loop_close, mut helpers) = if once {
        once_frame()
    } else {
        sample_loop(&writer.sums)?
    };
    if writer.draws != [false; 2] {
        helpers = format!("{}\n{helpers}", generator(writer.single, writer.draws));
    }
    helpers = format!("{}{helpers}", extrema(writer.extrema));
    let source = [
        format!("/* {name}.c -- generated by {GENERATOR}; do not edit. See {name}.h. */"),
        UNIT_INCLUDES.trim_end().to_string(),
        format!("#include \"{name}.h\""),
        String::new(),
        helpers,
        entry_signature(name, once),
        "{".to_string(),
        "    hawk_status_t status = HAWK_OK;".to_string(),
        entry_locals(once),
        format!("    if ((args == NULL) || {missing}) {{"),
        "        status = HAWK_E_NULL;".to_string(),
        entry_range_check(once),
        "    } else {".to_string(),
        loop_open,
        writer.body.join("\n"),
        loop_close,
        "    }".to_string(),
        "    return status;".to_string(),
        "}".to_string(),
    ]
    .join("\n")
        + "\n";
    let [loads, stores, arith, special, gathers] = writer.counts;
    let size = if writer.single { 4 } else { 8 };
    let ops = OPS_KEYS
        .iter()
        .map(|key| {
            let count = match *key {
                "loads" => loads,
                "gathers" => gathers,
                "stores" => stores,
                k if k == format!("arith{bits}") => arith,
                k if k == format!("special{bits}") => special,
                _ => 0,
            };
            (*key, count)
        })
        .collect();
    let interface = slots
        .iter()
        .map(|s| {
            let kept =
                !guards.is_empty() || writer.prior.contains(&field_of(s).unwrap_or_default());
            row(s, finish, kept, &counters)
        })
        .collect::<Result<_, _>>()?;
    let report = CReport {
        kernel: name.clone(),
        walk_digest: digest,
        float_bits: bits,
        interface,
        loop_trips: writer.trips.iter().map(|(_, t)| *t).collect(),
        ops,
        fp64_ops: if writer.single { 0 } else { arith + special },
        carried_bytes: writer.carried,
        temporary_bytes: writer.locals[0] * size + writer.locals[1] * 4 + writer.integer_bytes,
        index_sites: writer
            .indexed
            .iter()
            .map(|&(node, proven)| IndexSite { node, proven })
            .collect(),
        domain_sites: writer
            .domain
            .iter()
            .map(|(node, op, safe, reason)| DomainSite {
                node: *node,
                op,
                safe: *safe,
                reason: reason.clone(),
            })
            .collect(),
        equality_sites: writer.equality.clone(),
        libm: writer.libm.iter().cloned().collect(),
    };
    Ok(CUnit {
        source,
        header,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot of the role and element, named `name`.
    fn slot(role: Role, name: &str, dtype: Dtype) -> Slot {
        Slot {
            role,
            name: name.to_string(),
            dtype,
            shape: vec![],
            index: 0,
            axes: None,
            zeroed: false,
        }
    }

    /// The fields of the args struct of `slots`, with the interface comments dropped.
    fn declared(slots: &[Slot]) -> Vec<String> {
        let (fields, _) = args_struct(slots, None, &Counters(vec![])).unwrap();
        fields
            .iter()
            .map(|f| {
                f.split("/*")
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect()
    }

    #[test]
    fn a_written_integer_plane_is_declared_beside_the_float_planes_by_the_one_description() {
        let slots = [
            slot(Role::Mutable, "x", Dtype::F64),
            slot(Role::Mutable, "count", Dtype::integer("i32")),
            slot(Role::PlaneOut, "narrow", Dtype::integer("int32")),
            slot(Role::PlaneOut, "unsigned", Dtype::integer("uint32")),
            slot(Role::PlaneIn, "seen", Dtype::integer("i64")),
            slot(Role::Uniform, "on", Dtype::integer("i32")),
            slot(Role::Uniform, "dt", Dtype::F64),
        ];
        assert_eq!(
            declared(&slots),
            [
                "hawk_real_t* mut_x;",
                "int32_t* mut_count;",
                "int32_t* wout_narrow;",
                "uint32_t* wout_unsigned;",
                "const int64_t* psc_seen;",
                "int32_t uni_on;",
                "hawk_real_t uni_dt;",
            ]
        );
    }

    /// Compiles the C program `source` with the C compiler of the environment (`CC`, else `cc`), runs it and returns what it printed.
    fn run_c(name: &str, source: &str) -> String {
        let dir = std::env::temp_dir().join(format!("aether_c_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (file, exe) = (dir.join("fold.c"), dir.join("fold"));
        std::fs::write(&file, source).unwrap();
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let built = std::process::Command::new(cc)
            .args(["-std=c99", "-pedantic", "-O0", "-ffp-contract=off", "-o"])
            .arg(&exe)
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
        let ran = std::process::Command::new(&exe).output().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        String::from_utf8(ran.stdout).unwrap()
    }

    /// Oracle: the sequential sum `((x0 + x1) ...)` is the right-nested fold `x4999 + (... + (x1 + x0))` term by term: the same adds in
    /// the same order. A fold of 5,000 terms stays inside the nesting of C99 (63 levels), compiles as strict C99 and equals the loop.
    #[test]
    fn a_fold_of_five_thousand_terms_nests_within_c99_and_adds_in_the_order_it_states() {
        const TERMS: usize = 5000;
        let value = |k: usize| (k as f64 * 0.7).sin() * 10f64.powi((k % 9) as i32 - 4);
        let terms: Vec<String> = (0..TERMS).map(|k| format!("x[{k}]")).collect();
        let mut writer = Writer::default();
        let sum = writer.fold(&terms);
        assert!(nesting(&sum) < MAX_NESTING_C, "{}", nesting(&sum));
        assert!(writer.body.iter().all(|line| nesting(line) < 63));
        let mut reference = value(0);
        for k in 1..TERMS {
            reference += value(k);
        }
        let table: Vec<String> = (0..TERMS).map(|k| format!("{:e}", value(k))).collect();
        let source = format!(
            "#include <stdio.h>\ntypedef double hawk_real_t;\nint main(void) {{\n    static const double x[{TERMS}] = {{{}}};\n{}\n    printf(\"%.17e\\n\", {sum});\n    return 0;\n}}\n",
            table.join(", "),
            writer.body.join("\n")
        );
        let printed: f64 = run_c("fold", &source).trim().parse().unwrap();
        assert_eq!(printed, reference);
    }

    /// Oracle: the integer 16,777,217 (2^24 + 1), which a 32-bit float cannot hold. A sample index used as the index of a read of a
    /// plane is the position `i` itself in the float32 mode, not the index rounded through `hawk_real_t`.
    #[test]
    fn a_sample_index_past_two_to_the_24_names_its_own_element_in_the_float32_mode() {
        let mut writer = Writer::default();
        let index = writer.sample_index("i32");
        let slot = slot(Role::PlaneIn, "x", Dtype::F32);
        let indices = [index_of(&index).unwrap()];
        let (position, _, _) =
            element_place(&slot, false, "x", "psc_x", &indices, "unchecked").unwrap();
        let source = format!(
            "#include <stdint.h>\n#include <stdio.h>\ntypedef float hawk_real_t;\nint main(void) {{\n    const int64_t i = 16777217;\n    printf(\"%lld\\n\", (long long)({position}));\n    return 0;\n}}\n"
        );
        assert_eq!(run_c("index", &source).trim(), "16777217");
    }

    /// Oracle: by hand, 2^20 * 2^20 components is 2^40, past the cap; 2^32 * 2^32 * 2 wraps an `i64` to zero in a release build and must
    /// be refused all the same; a negative extent is no shape.
    #[test]
    fn a_shape_with_too_many_components_or_a_product_that_wraps_is_refused() {
        for shape in [
            vec![1 << 20, 1 << 20],
            vec![1 << 32, 1 << 32, 2],
            vec![-1, 4],
        ] {
            assert!(check_shape(&shape).is_err(), "{shape:?}");
        }
        for shape in [vec![], vec![3], vec![50, 50], vec![256, 256]] {
            assert!(check_shape(&shape).is_ok(), "{shape:?}");
        }
    }

    /// Oracle: by hand, `range(2147483000, 2147484000)` holds 2147483999 at its last trip, which a 32-bit counter times a step
    /// cannot reach without passing 2^31 - 1 (it does at trip 648); an index of a 32-bit dtype that passes its maximum wraps:
    /// 2147483647 + 1 is -2147483648. A trip counter over a stated maximum past 2^31 - 1 is 64-bit.
    #[test]
    fn a_loop_index_is_computed_in_its_own_dtype_whatever_the_counter_s_width() {
        let program = |dtype: &str, start: i64, last: i64| {
            let counter = c_integer(integers::counter_for(last));
            format!(
                "#include <stdint.h>\n#include <stdio.h>\ntypedef double hawk_real_t;\nint main(void) {{\n    for ({counter} t = 0; t <= {last}; t++) {{\n        const hawk_real_t v = {};\n        if (t == {last}) printf(\"%.17g %d\\n\", (double)v, (int)sizeof t);\n    }}\n    return 0;\n}}\n",
                loop_index(start, 1, "t", dtype)
            )
        };
        assert_eq!(
            run_c("loop_i64", &program("i64", 2147483000, 999)).trim(),
            "2147483999 4"
        );
        assert_eq!(
            run_c("loop_i32", &program("i32", 2147483647, 1)).trim(),
            "-2147483648 4"
        );
        assert_eq!(c_integer(integers::counter_for(2147483648)), "int64_t");
    }

    #[test]
    fn the_integer_planes_are_the_ones_the_wire_binds_and_a_truth_plane_is_not_one() {
        assert_eq!(
            integer_element(&Dtype::integer("i32")).as_deref(),
            Some("int32_t")
        );
        assert_eq!(
            integer_element(&Dtype::integer("i64")).as_deref(),
            Some("int64_t")
        );
        assert_eq!(
            integer_element(&Dtype::integer("int32")).as_deref(),
            Some("int32_t")
        );
        assert_eq!(
            integer_element(&Dtype::integer("uint32")).as_deref(),
            Some("uint32_t")
        );
        assert_eq!(integer_element(&Dtype::Bool), None);
        assert_eq!(integer_element(&Dtype::F32), None);
    }
}
