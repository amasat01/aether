//! The expressions of an author-form kernel: each node becomes the text an author writes, and a
//! node read more than once becomes one named local, declared where the loop it varies with
//! begins.
use super::graph::Graph;
use super::params::{scalar_type, Form, Params};
use super::sample;
use crate::ir::refused;
use crate::kind::{GroupOrder, OpKind};
use crate::spell::nesting::{nesting, MAX_NESTING};
use crate::spell::real_literal;
use crate::spell::vocabulary::{author_row, Spelling, ValueClass};
use crate::spell::Helper;
use aether_contract::refuse::{fault, Refusal};
use raptor_door::safe;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Writes the text of one kernel while the statements around it are collected.
pub(super) struct Emitter<'g> {
    /// The kernel.
    pub g: &'g Graph<'g>,
    /// Its parameters.
    pub params: &'g Params,
    /// Every name in use: parameters, locals, carried variables, indices.
    taken: HashSet<String>,
    /// The next number of each local's name stem.
    counters: HashMap<&'static str, usize>,
    /// The locals a factorisation or a solve declared itself, which no further local re-holds.
    held: HashSet<String>,
    /// The text of each node already written.
    pub memo: HashMap<u32, String>,
    /// The loop depth each node varies with.
    variance: HashMap<u32, usize>,
    /// The open blocks of statements: the kernel body, then one per open loop.
    pub blocks: Vec<Vec<String>>,
    /// The headers the text needs.
    pub includes: BTreeSet<&'static str>,
    /// Whether the text names the wide integer unqualified, which needs its using-declaration.
    pub wide_int: bool,
    /// The name of the sample index parameter, once the text reads a view at the sample.
    pub sample_index: Option<String>,
    /// The name of the group variable, once the group is declared.
    pub group: Option<String>,
    /// The variable of each scratch plane of the group.
    pub scratches: HashMap<u32, String>,
    /// The variables a loop's carried values live in, by loop node.
    pub loops: HashMap<u32, Vec<String>>,
}

/// Whether a type tag marks a factor of the library's own factor types.
fn is_factor(tag: Option<&str>) -> bool {
    matches!(tag, Some("lu_factor" | "chol_factor" | "eigh_factor"))
}

/// Removes the parentheses that wrap the whole of `text`.
pub(super) fn unparen(text: &str) -> &str {
    let Some(inner) = text.strip_prefix('(').and_then(|t| t.strip_suffix(')')) else {
        return text;
    };
    let mut depth = 0usize;
    for c in inner.chars() {
        match c {
            '(' => depth += 1,
            ')' if depth == 0 => return text,
            ')' => depth -= 1,
            _ => {}
        }
    }
    inner
}

impl<'g> Emitter<'g> {
    /// An emitter for the kernel `g` with its parameters.
    pub fn new(g: &'g Graph<'g>, params: &'g Params) -> Self {
        Emitter {
            g,
            params,
            taken: params.0.iter().map(|p| p.name.clone()).collect(),
            counters: HashMap::new(),
            held: HashSet::new(),
            memo: HashMap::new(),
            variance: HashMap::new(),
            blocks: vec![Vec::new()],
            includes: BTreeSet::from(["aether/raise/real.h"]),
            wide_int: false,
            sample_index: None,
            group: None,
            scratches: HashMap::new(),
            loops: HashMap::new(),
        }
    }

    /// A name that is free, built from `stem` and a number that counts up per stem.
    pub fn fresh(&mut self, stem: &'static str) -> String {
        loop {
            let n = self.counters.entry(stem).or_insert(0);
            let name = format!("{stem}{n}");
            *n += 1;
            if self.taken.insert(name.clone()) {
                return name;
            }
        }
    }

    /// The name itself when it is free, else a numbered one: the name a variable of the source
    /// keeps when it can.
    pub fn claim(&mut self, wanted: &str) -> String {
        let mut name = wanted.to_string();
        let mut n = 1;
        while !self.taken.insert(name.clone()) {
            name = format!("{wanted}{n}");
            n += 1;
        }
        name
    }

    /// The sample index parameter's name, claimed on first use.
    pub fn index(&mut self) -> String {
        if let Some(name) = &self.sample_index {
            return name.clone();
        }
        let wanted = ["i", "sample", "s"]
            .into_iter()
            .find(|n| !self.taken.contains(*n))
            .unwrap_or("sample");
        let name = self.claim(wanted);
        self.sample_index = Some(name.clone());
        name
    }

    /// The group variable.
    pub fn group_name(&self) -> Result<String, Refusal> {
        self.group.clone().ok_or_else(|| {
            fault(format!(
                "kernel {}: a group value outside a group",
                self.g.name
            ))
        })
    }

    /// Adds a statement to the block at `depth`.
    pub fn push(&mut self, depth: usize, line: String) -> Result<(), Refusal> {
        match self.blocks.get_mut(depth) {
            Some(block) => {
                block.push(line);
                Ok(())
            }
            None => Err(fault(format!(
                "kernel {}: a value of loop depth {depth} read outside its loop",
                self.g.name
            ))),
        }
    }

    /// The loop depth a node varies with.
    pub fn variance(&mut self, node: u32) -> Result<usize, Refusal> {
        self.g.variance(node, &mut self.variance)
    }

    /// The type an author declares a local of the node's type with.
    pub fn scalar(&self, node: u32) -> Result<String, Refusal> {
        scalar_type(
            self.g,
            &safe::ttype_of(self.g.ctx, node).map_err(refused)?.dtype,
        )
    }

    /// The library's vector or matrix value of the given shape, whose header the text then needs.
    pub fn item_type(&mut self, shape: &[i64], dtype: &str) -> Result<String, Refusal> {
        if dtype != "f64" || shape.len() > 2 {
            return Err(self
                .g
                .refuse(format!("a value of shape {shape:?} and type {dtype}")));
        }
        self.includes.insert("aether/view/Item.h");
        self.includes.insert("aether/expr/Operations.h");
        let extents: Vec<String> = shape.iter().map(ToString::to_string).collect();
        Ok(format!(
            "aether::Item<aether::Real, {}>",
            extents.join(", ")
        ))
    }

    /// The text of a node: its expression, or the name of the local that holds it.
    pub fn expr(&mut self, node: u32) -> Result<String, Refusal> {
        if let Some(text) = self.memo.get(&node) {
            return Ok(text.clone());
        }
        let text = self.build(node)?;
        let text = self.local_if_shared(node, text)?;
        self.memo.insert(node, text.clone());
        Ok(text)
    }

    /// The text of an operand: a constant is written bare when `bare` holds, as the author writes
    /// a literal beside a value.
    pub fn operand(&mut self, node: u32, bare: bool) -> Result<String, Refusal> {
        if bare && self.g.class(node)? == "Const" {
            return self.constant(node, true);
        }
        self.expr(node)
    }

    /// Names a value that is read more than once, so that the text raises to one node, not one per read,
    /// and a value whose text nests parentheses deeper than `MAX_NESTING`.
    /// A boolean has no type an author declares: it is held by `auto`, which is a `bool` in a normal
    /// build and the traced condition in a raise.
    fn local_if_shared(&mut self, node: u32, text: String) -> Result<String, Refusal> {
        if self.held.contains(&text) {
            return Ok(text);
        }
        let class = self.g.class(node)?;
        let ty = safe::ttype_of(self.g.ctx, node).map_err(refused)?;
        // A factor, and the four values of a ray intersection, are values of the library's own
        // types, held by a local of that type.
        let ray = class == "Op"
            && matches!(
                OpKind::of(self.g.ctx, node)?,
                OpKind::RayTri | OpKind::RayAabb | OpKind::RaySphere
            );
        if class == "Op" && (is_factor(ty.tag.as_deref()) || ray) {
            let name = self.fresh(if ray { "ray" } else { "factor" });
            let depth = self.variance(node)?;
            self.push(depth, format!("auto {name} = {};", unparen(&text)))?;
            return Ok(name);
        }
        // A vector or matrix computed by an operation, or chosen between by a condition, is always
        // held by a local: the library's vector arithmetic is lazy, and only a value held in an
        // `Item` can be read by component or be one side of a choice.
        // A vector read from group scratch is held the same way: the scratch hands back an `Item`.
        let from_scratch = class == "At" && self.g.class(self.g.operands(node)?[0])? == "Scratch";
        let vector = (matches!(class, "Op" | "Select") || from_scratch) && !ty.shape.is_empty();
        let cheap = matches!(
            class,
            "Leaf"
                | "Const"
                | "LoopIndex"
                | "LoopCarry"
                | "LoopValue"
                | "Update"
                | "GroupRank"
                | "GroupSize"
                | "SampleIndex"
                | "SamplePosition"
        );
        if !vector && (cheap || (self.g.uses(node) < 2 && nesting(&text) < MAX_NESTING)) {
            return Ok(text);
        }
        let declared = if vector && ty.dtype == "bool" {
            "auto".to_string()
        } else if vector {
            self.item_type(&ty.shape, &ty.dtype)?
        } else if ty.dtype == "bool" {
            "auto".to_string()
        } else {
            self.scalar(node)?.to_string()
        };
        let name = self.fresh("value");
        let depth = self.variance(node)?;
        self.push(depth, format!("{declared} {name} = {};", unparen(&text)))?;
        Ok(name)
    }

    /// The text of a node that is not a local.
    fn build(&mut self, node: u32) -> Result<String, Refusal> {
        let class = self.g.class(node)?.to_string();
        match class.as_str() {
            "Leaf" => self.leaf(node),
            "Const" => self.constant(node, false),
            "Op" | "At" => match sample::recognize(self.g, node)? {
                Some(sampled) => self.sampled(&sampled),
                None if class == "Op" => self.op(node),
                None => self.at(node),
            },
            "Select" => self.select(node),
            "AxisExtent" => self.axis_extent(node),
            "SampleIndex" => self.small("sampleIndex"),
            "SamplePosition" => self.small("samplePosition"),
            "GroupRank" => Ok(format!("{}.rank()", self.group_name()?)),
            "GroupSize" => Ok(format!("{}.size()", self.group_name()?)),
            "GroupReduce" => self.group_reduce(node),
            "GroupScan" => self.group_scan(node),
            "ReduceSamples" => self.reduce_samples(node),
            "BlockSum" => {
                self.includes.insert("aether/accum/SampleReduce.h");
                let contract = self.g.text(node, "contract")?;
                self.sum_over_axes(node, "sum", &contract)
            }
            "LoopValue" => self.loop_value(node),
            "Update" => self.update_value(node),
            "LoopIndex" | "LoopCarry" => Err(fault(format!(
                "kernel {}: node {node} of class {class} is read outside its loop",
                self.g.name
            ))),
            other => Err(self.g.refuse(format!("the {other} node"))),
        }
    }

    /// A value of the launch: the call that reads it.
    fn small(&mut self, function: &str) -> Result<String, Refusal> {
        self.includes.insert("aether/index/Sample.h");
        Ok(format!("aether::{function}()"))
    }

    /// A leaf read as a value: a scalar plane, an axis-free uniform, or the sample count.
    fn leaf(&mut self, node: u32) -> Result<String, Refusal> {
        let kind = self.g.text(node, "kind")?;
        if kind == "nsamples" {
            return self.small("sampleCount");
        }
        let name = self.g.text(node, "name")?;
        match self.params.find(&name).map(|p| &p.form) {
            Some(Form::PerSample(_) | Form::Uniform(_)) => Ok(name),
            Some(Form::ElementView(_, false)) => {
                self.includes.insert("aether/view/Item.h");
                Ok(format!("{name}[{}].get()", self.index()))
            }
            _ => Err(self
                .g
                .refuse(format!("the plane {name} read as a whole value"))),
        }
    }

    /// A number: wrapped in its scalar type, or bare as a literal beside a value.
    pub fn constant(&self, node: u32, bare: bool) -> Result<String, Refusal> {
        let dtype = safe::ttype_of(self.g.ctx, node).map_err(refused)?.dtype;
        let literal = match safe::field_scalar(self.g.ctx, node, "literal").map_err(refused)? {
            safe::Scalar::Real(v) => (dtype == "f64").then(|| real_literal(v)),
            safe::Scalar::Int(v) => match dtype.as_str() {
                "f64" => Some(real_literal(v as f64)),
                "i32" | "int32" => Some(v.to_string()),
                _ => None,
            },
            _ => None,
        };
        let Some(literal) = literal else {
            return Err(self.g.refuse(format!("a constant of type {dtype}")));
        };
        Ok(if bare {
            literal
        } else {
            format!("{}({literal})", scalar_type(self.g, &dtype)?)
        })
    }

    /// An operation of the vocabulary table, or one of the few that need a view.
    fn op(&mut self, node: u32) -> Result<String, Refusal> {
        let kind = OpKind::of(self.g.ctx, node)?;
        let operands = self.g.operands(node)?;
        match kind {
            OpKind::Cast => self.cast(node, operands[0]),
            OpKind::Component => self.component(node, operands[0]),
            OpKind::ComponentAt => {
                let place = self.operand(operands[1], true)?;
                let at = format!("at({})", unparen(&place));
                self.vector_element(operands[0], &at)
            }
            OpKind::Vec => self.vec(node, &operands),
            OpKind::Splat => self.splat(node, operands[0]),
            OpKind::Dot | OpKind::Cross | OpKind::Norm | OpKind::Outer => {
                self.vector_product(kind, &operands)
            }
            OpKind::Sum if safe::ttype_of(self.g.ctx, operands[0]).map_err(refused)?.shape.len() == 1 => {
                self.vector_product(kind, &operands)
            }
            OpKind::Lu | OpKind::Chol | OpKind::Eigh => self.factorisation(node, kind, &operands),
            OpKind::RayTri | OpKind::RayAabb | OpKind::RaySphere => Err(self.g.refuse(format!(
                "the operation {kind} read as a whole value; the library's intersection is read by element"
            ))),
            OpKind::QuatMul
            | OpKind::QuatConj
            | OpKind::QuatRecip
            | OpKind::QuatRotate
            | OpKind::AsPure
            | OpKind::AsVec3 => self.quaternion(kind, &operands),
            OpKind::LuInfo | OpKind::CholInfo | OpKind::EighInfo => {
                Ok(format!("aether::linalg::info({})", self.expr(operands[0])?))
            }
            OpKind::EighW | OpKind::EighV => Err(self.g.refuse(format!(
                "the operation {kind} read as a whole value; the library's decomposition is read by element"
            ))),
            OpKind::CholFrom => self.factor_from(node, &operands),
            OpKind::LuSolve
            | OpKind::LuSolveT
            | OpKind::ChoSolve
            | OpKind::TriLower
            | OpKind::TriUpperT
            | OpKind::CholFactor => {
                self.solve(node, kind, &operands)
            }
            OpKind::LuDet => {
                let factor = self.expr(operands[0])?;
                self.includes.insert("aether/linalg/linalg.h");
                Ok(format!("aether::linalg::luDet({factor})"))
            }
            OpKind::Mv | OpKind::Mm | OpKind::Transpose => self.matrix_product(kind, &operands),
            OpKind::Mul if self.of_matrices(&operands)? => {
                let (first, other) = (self.expr(operands[0])?, self.expr(operands[1])?);
                Ok(format!("{first}.cwiseMul({other})"))
            }
            OpKind::SetComponentAt => Err(self
                .g
                .refuse("a vector value outside a store of its components")),
            _ => self.scalar_op(kind, &operands),
        }
    }

    /// The call that returns the four values of a ray intersection. The library hands them back in
    /// an array read by element, so a whole read of them has no spelling.
    fn ray(&mut self, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        let call = match kind {
            OpKind::RayTri => "rayTriangle",
            OpKind::RayAabb => "rayAabb",
            _ => "raySphere",
        };
        let mut arguments = Vec::new();
        for &operand in operands {
            arguments.push(self.expr(operand)?);
        }
        self.includes.insert("aether/geometry/geometry.h");
        Ok(format!(
            "aether::geometry::{call}<aether::Real>({})",
            arguments.join(", ")
        ))
    }

    /// The local that holds the four values of a ray intersection, made at the first read.
    fn held_ray(&mut self, node: u32, kind: OpKind) -> Result<String, Refusal> {
        if let Some(name) = self.memo.get(&node) {
            return Ok(name.clone());
        }
        let operands = self.g.operands(node)?;
        let call = self.ray(kind, &operands)?;
        let name = self.local_if_shared(node, call)?;
        self.memo.insert(node, name.clone());
        Ok(name)
    }

    /// A quaternion operation: the member call of the library's vector on its first operand.
    fn quaternion(&mut self, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        let receiver = self.expr(operands[0])?;
        let call = match kind {
            OpKind::QuatMul => "quatMul",
            OpKind::QuatConj => "quatConj",
            OpKind::QuatRecip => "quatReciprocal",
            OpKind::QuatRotate => "quatRotate",
            OpKind::AsPure => "asPureQuaternion",
            _ => "asBack3DVector",
        };
        let arguments = match operands.get(1) {
            Some(&other) => self.expr(other)?,
            None => String::new(),
        };
        self.includes.insert("aether/expr/nodes/Quaternion.h");
        // the vector part is a segment of the quaternion
        if kind == OpKind::AsVec3 {
            self.includes.insert("aether/expr/nodes/Structural.h");
        }
        Ok(format!("{receiver}.{call}({arguments})"))
    }

    /// The factorisation of a square matrix: the call that returns the factor.
    fn factorisation(
        &mut self,
        node: u32,
        kind: OpKind,
        operands: &[u32],
    ) -> Result<String, Refusal> {
        let order = safe::ttype_of(self.g.ctx, node).map_err(refused)?.shape[0];
        let matrix = self.expr(operands[0])?;
        self.includes.insert("aether/linalg/linalg.h");
        let name = match kind {
            OpKind::Lu => "lu",
            OpKind::Chol => "cholesky",
            _ => "eigh",
        };
        Ok(format!("aether::linalg::{name}<{order}>({matrix})"))
    }

    /// The Cholesky factor of a lower triangle the kernel built: the library fills a declared
    /// factor in place, so the factor is declared here and named.
    fn factor_from(&mut self, node: u32, operands: &[u32]) -> Result<String, Refusal> {
        let order = safe::ttype_of(self.g.ctx, node).map_err(refused)?.shape[0];
        let lower = self.expr(operands[0])?;
        self.includes.insert("aether/linalg/linalg.h");
        let name = self.fresh("factor");
        let depth = self.variance(node)?;
        self.push(
            depth,
            format!("aether::linalg::Cholesky<aether::Real, {order}> {name};"),
        )?;
        self.push(
            depth,
            format!("aether::linalg::choleskyFrom<{order}>({name}, {lower});"),
        )?;
        self.held.insert(name.clone());
        Ok(name)
    }

    /// A solve against a factor, or the triangle of a Cholesky factor: the library writes the
    /// result into an item declared ahead of the call.
    fn solve(&mut self, node: u32, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        let ty = safe::ttype_of(self.g.ctx, node).map_err(refused)?;
        let declared = self.item_type(&ty.shape, &ty.dtype)?;
        let mut factor = self.expr(operands[0])?;
        let columns = match ty.shape.as_slice() {
            [_, columns] => Some(*columns),
            _ => None,
        };
        let call = match kind {
            OpKind::CholFactor => "choleskyFactor".to_string(),
            // the library solves against the lower triangle alone, which the factor holds as `l`
            OpKind::TriLower | OpKind::TriUpperT => {
                factor = format!("{factor}.l");
                let name = if kind == OpKind::TriLower {
                    "triLower"
                } else {
                    "triUpperT"
                };
                let order = ty.shape[0];
                match columns {
                    Some(columns) => format!("{name}<{order}, {columns}>"),
                    None => format!("{name}<{order}>"),
                }
            }
            _ => {
                let name = match kind {
                    OpKind::LuSolve => "luSolve",
                    OpKind::LuSolveT => "luSolveT",
                    _ => "choSolve",
                };
                match columns {
                    Some(columns) => format!("{name}<{columns}>"),
                    None => name.to_string(),
                }
            }
        };
        let mut arguments = vec![factor];
        for &operand in &operands[1..] {
            arguments.push(self.expr(operand)?);
        }
        self.includes.insert("aether/linalg/linalg.h");
        let name = self.fresh("value");
        let depth = self.variance(node)?;
        self.push(depth, format!("{declared} {name};"))?;
        arguments.push(name.clone());
        self.push(
            depth,
            format!("aether::linalg::{call}({});", arguments.join(", ")),
        )?;
        self.held.insert(name.clone());
        Ok(name)
    }

    /// Whether both operands of a product are matrices, whose component-wise product is not `*`.
    fn of_matrices(&self, operands: &[u32]) -> Result<bool, Refusal> {
        let mut matrices = operands.len() == 2;
        for &operand in operands {
            matrices &= safe::ttype_of(self.g.ctx, operand)
                .map_err(refused)?
                .shape
                .len()
                == 2;
        }
        Ok(matrices)
    }

    /// The product of a matrix with a vector or a matrix, or the transpose of a matrix.
    fn matrix_product(&mut self, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        let first = self.expr(operands[0])?;
        self.includes.insert(if kind == OpKind::Transpose {
            "aether/expr/nodes/Structural.h"
        } else {
            "aether/expr/nodes/Product.h"
        });
        Ok(match operands.get(1) {
            Some(&node) => format!("{first} * {}", self.expr(node)?),
            None if kind == OpKind::Transpose => format!("{first}.transpose()"),
            None => return Err(fault("a matrix product without its second operand")),
        })
    }

    /// A component of a vector or a matrix: a read of the plane at the sample when the vector is
    /// a plane's, else of the local that holds it.
    fn component(&mut self, node: u32, vector: u32) -> Result<String, Refusal> {
        // a vector's position is one integer, a matrix's a tuple
        let at = if safe::ttype_of(self.g.ctx, vector)
            .map_err(refused)?
            .shape
            .len()
            == 1
        {
            vec![self.g.int(node, "literal")?]
        } else {
            safe::field_ints(self.g.ctx, node, "literal")
                .map_err(refused)?
                .unwrap_or_default()
        };
        let at: Vec<String> = at.iter().map(ToString::to_string).collect();
        if self.g.class(vector)? == "Leaf" {
            return self.vector_element(vector, &format!("eval<{}>()", at.join(", ")));
        }
        // the library's decomposition holds its eigenvalues and eigenvectors in arrays read by element
        if let Some(part @ (OpKind::EighW | OpKind::EighV)) = OpKind::of_op(self.g.ctx, vector)? {
            let decomposition = self.g.operands(vector)?[0];
            let held = self.expr(decomposition)?;
            return Ok(match part {
                OpKind::EighW => format!("{held}.w[{}]", at[0]),
                _ => {
                    let order = safe::ttype_of(self.g.ctx, vector).map_err(refused)?.shape[0];
                    format!("{held}.v[{} * {order} + {}]", at[0], at[1])
                }
            });
        }
        if let Some(kind @ (OpKind::RayTri | OpKind::RayAabb | OpKind::RaySphere)) =
            OpKind::of_op(self.g.ctx, vector)?
        {
            let held = self.held_ray(vector, kind)?;
            return Ok(format!("{held}.v[{}]", at[0]));
        }
        let held = self.expr(vector)?;
        Ok(format!("{held}.get<{}>()", at.join(", ")))
    }

    /// A vector built from its components.
    fn vec(&mut self, node: u32, parts: &[u32]) -> Result<String, Refusal> {
        let ty = safe::ttype_of(self.g.ctx, node).map_err(refused)?;
        let declared = self.item_type(&ty.shape, &ty.dtype)?;
        let mut texts = Vec::new();
        for &part in parts {
            texts.push(unparen(&self.operand(part, true)?).to_string());
        }
        Ok(format!("{declared}{{{}}}", texts.join(", ")))
    }

    /// A vector or a matrix whose components are all one scalar: the item's factory for it.
    fn splat(&mut self, node: u32, value: u32) -> Result<String, Refusal> {
        let ty = safe::ttype_of(self.g.ctx, node).map_err(refused)?;
        let declared = self.item_type(&ty.shape, &ty.dtype)?;
        let text = self.operand(value, true)?;
        Ok(format!("{declared}::filled({})", unparen(&text)))
    }

    /// The dot, cross or outer product of two vectors, or the length or component sum of one.
    fn vector_product(&mut self, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        let first = self.expr(operands[0])?;
        let second = match operands.get(1) {
            Some(&node) => Some(self.expr(node)?),
            None => None,
        };
        self.includes.insert("aether/expr/Operations.h");
        Ok(match (kind, second) {
            (OpKind::Dot, Some(other)) => format!("{first}.dot({other})"),
            (OpKind::Norm, None) => format!("{first}.norm()"),
            (OpKind::Sum, None) => format!("{first}.sum()"),
            (OpKind::Cross, Some(other)) => {
                self.includes.insert("aether/expr/nodes/Geometric.h");
                format!("{first}.cross({other})")
            }
            (_, Some(other)) => {
                self.includes.insert("aether/expr/nodes/Product.h");
                format!("aether::outer({first}, {other})")
            }
            (_, None) => return Err(fault("a product of vectors without its second operand")),
        })
    }

    /// A component of a vector plane at the sample: `plane[i].<access>`.
    fn vector_element(&mut self, leaf: u32, access: &str) -> Result<String, Refusal> {
        if self.g.class(leaf)? != "Leaf" {
            return Err(self.g.refuse("a component of a vector expression"));
        }
        let name = self.g.text(leaf, "name")?;
        if !matches!(
            self.params.find(&name).map(|p| &p.form),
            Some(Form::ElementView(..))
        ) {
            return Err(self.g.refuse(format!("a component of the plane {name}")));
        }
        Ok(format!("{name}[{}].{access}", self.index()))
    }

    /// A conversion: an index read from a view is the element read of the view.
    fn cast(&mut self, node: u32, operand: u32) -> Result<String, Refusal> {
        let target = self.g.text(node, "literal")?;
        let leaf = self.g.class(operand)? == "Leaf";
        if target == "i32" && leaf && self.g.text(operand, "kind")? == "vocab_read" {
            let name = self.g.text(operand, "name")?;
            if matches!(
                self.params.find(&name).map(|p| &p.form),
                Some(Form::IndexView)
            ) {
                return Ok(format!("{name}[{}].eval<>()", self.index()));
            }
        }
        // an integer read as a real is spelled as the library's conversion
        if target == "f64" && safe::ttype_of(self.g.ctx, operand).map_err(refused)?.dtype == "i32" {
            let value = self.operand(operand, false)?;
            return Ok(format!("aether::Real({})", unparen(&value)));
        }
        // a real to a whole index: the library's own conversion, truncating toward zero
        if target == "i32" && safe::ttype_of(self.g.ctx, operand).map_err(refused)?.dtype == "f64" {
            let value = self.operand(operand, false)?;
            return Ok(format!("aether::Int({})", unparen(&value)));
        }
        // an integer table's element is read as an integer already: the conversion is the library's own
        if target == "i32" && self.g.class(operand)? == "At" {
            let table = self.g.operands(operand)?[0];
            let name = self.g.text(table, "name")?;
            if matches!(
                self.params.find(&name).map(|p| &p.form),
                Some(Form::IndexTable)
            ) {
                return self.at(operand);
            }
        }
        Err(self.g.refuse(format!("a conversion to {target}")))
    }

    /// A comparison with a tensor operand: the library's component-wise function, a tensor of booleans. A scalar
    /// operand is the bound of the other one: on the left it moves to the right, with the comparison mirrored.
    fn tensor_comparison(
        &mut self,
        kind: OpKind,
        operands: &[u32],
    ) -> Result<Option<String>, Refusal> {
        let (direct, mirrored) = match kind {
            OpKind::Eq => ("cwiseEq", "cwiseEq"),
            OpKind::Ne => ("cwiseNe", "cwiseNe"),
            OpKind::Lt => ("cwiseLt", "cwiseGt"),
            OpKind::Le => ("cwiseLe", "cwiseGe"),
            OpKind::Gt => ("cwiseGt", "cwiseLt"),
            OpKind::Ge => ("cwiseGe", "cwiseLe"),
            _ => return Ok(None),
        };
        let left_is_scalar = safe::ttype_of(self.g.ctx, operands[0])
            .map_err(refused)?
            .shape
            .is_empty();
        let right_is_scalar = safe::ttype_of(self.g.ctx, operands[1])
            .map_err(refused)?
            .shape
            .is_empty();
        if left_is_scalar && right_is_scalar {
            return Ok(None);
        }
        self.includes.insert("aether/expr/nodes/Elementwise.h");
        let left = self.operand(operands[0], false)?;
        let right = self.operand(operands[1], false)?;
        let (left, right) = (unparen(&left), unparen(&right));
        Ok(Some(if left_is_scalar && !right_is_scalar {
            format!("aether::{mirrored}({right}, {left})")
        } else {
            format!("aether::{direct}({left}, {right})")
        }))
    }

    /// An operation spelled by a row of the vocabulary table.
    fn scalar_op(&mut self, kind: OpKind, operands: &[u32]) -> Result<String, Refusal> {
        if let Some(text) = self.tensor_comparison(kind, operands)? {
            return Ok(text);
        }
        let dtype = safe::ttype_of(self.g.ctx, operands[0])
            .map_err(refused)?
            .dtype;
        let Some(found) = author_row(kind, operands.len(), ValueClass::of(&dtype)) else {
            return Err(self.g.refuse(format!("the operation {kind}")));
        };
        let mut bare = false;
        match found.spelling {
            Spelling::Infix(_) | Spelling::Prefix(_) | Spelling::Call(_) => {
                bare = true;
                if matches!(found.spelling, Spelling::Call(_)) {
                    self.includes.insert("aether/math/math.h");
                }
            }
            Spelling::Helper(_) if found.helper == Some(Helper::Integers) => {
                self.includes.insert("aether/integer/integer.h");
            }
            Spelling::Typed(_) => {
                self.includes.insert("aether/integer/integer.h");
                // an index helper is instantiated at the library's `Int`, which the text brings into scope
                self.wide_int = true;
            }
            _ => return Err(self.g.refuse(format!("the operation {kind}"))),
        }
        // a literal needs a value beside it to be read as one
        let mut all_const = true;
        for &operand in operands {
            all_const &= self.g.class(operand)? == "Const";
        }
        let mut args = Vec::new();
        for &operand in operands {
            args.push(self.operand(operand, bare && !all_const)?);
        }
        if matches!(
            found.spelling,
            Spelling::Call(_) | Spelling::Helper(_) | Spelling::Typed(_)
        ) {
            args = args.iter().map(|a| unparen(a).to_string()).collect();
        }
        found.apply(&args, "Int")
    }

    /// A choice between two values by a condition.
    fn select(&mut self, node: u32) -> Result<String, Refusal> {
        let operands = self.g.operands(node)?;
        let condition = self.expr(operands[0])?;
        let then = self.expr(operands[1])?;
        let otherwise = self.expr(operands[2])?;
        // a condition per component is the library's select; one condition is a ternary
        if !safe::ttype_of(self.g.ctx, operands[0])
            .map_err(refused)?
            .shape
            .is_empty()
        {
            self.includes.insert("aether/expr/nodes/Elementwise.h");
            return Ok(format!(
                "aether::select({}, {then}, {otherwise})",
                unparen(&condition)
            ));
        }
        // `?:` binds more loosely than every other operator the text writes, so the condition's own parentheses are
        // dropped unless it is itself a choice, which would otherwise take this choice's first value into its own
        let condition = if self.g.class(operands[0])? == "Select" {
            condition.as_str()
        } else {
            unparen(&condition)
        };
        Ok(format!("({condition} ? {then} : {otherwise})"))
    }

    /// A read of a lookup plane or a scratch plane at a computed index under an edge rule.
    fn at(&mut self, node: u32) -> Result<String, Refusal> {
        let operands = self.g.operands(node)?;
        let edge = self.g.text(node, "edge")?;
        let place = self.operand(operands[1], true)?;
        let place = unparen(&place).to_string();
        let source = if self.g.class(operands[0])? == "Scratch" {
            let variable = self.scratches.get(&operands[0]).cloned();
            variable.ok_or_else(|| fault("a scratch plane read before its declaration"))?
        } else {
            self.g.text(operands[0], "name")?
        };
        let scratch = self.scratches.contains_key(&operands[0]);
        match (edge.as_str(), scratch) {
            ("unchecked", true) => Ok(format!("{source}[{place}]")),
            ("unchecked", false) => Ok(format!("{source}({place})")),
            ("clamp" | "wrap" | "zero", _) => {
                self.includes.insert("aether/view/Edge.h");
                Ok(format!("{source}.at({place}, aether::edge::{edge})"))
            }
            _ => Err(self.g.refuse(format!("the edge rule {edge}"))),
        }
    }

    /// A read of a one-axis lookup plane at a real coordinate: the plane's `sample` member.
    fn sampled(&mut self, read: &sample::Sampled) -> Result<String, Refusal> {
        let name = self.g.text(read.plane, "name")?;
        let coordinate = self.expr(read.coordinate)?;
        self.includes.insert("aether/view/Edge.h");
        self.includes.insert("aether/view/Filter.h");
        Ok(format!(
            "{name}.sample({}, aether::filter::{}, aether::edge::{})",
            unparen(&coordinate),
            read.filter,
            read.edge
        ))
    }

    /// The extent of a lookup plane.
    fn axis_extent(&mut self, node: u32) -> Result<String, Refusal> {
        let operands = self.g.operands(node)?;
        let name = self.g.text(operands[0], "name")?;
        Ok(format!("{name}.extent({})", self.g.int(node, "axis")?))
    }

    /// A reduction over the lanes of the group.
    fn group_reduce(&mut self, node: u32) -> Result<String, Refusal> {
        let (op, order) = (self.g.text(node, "op")?, self.g.text(node, "order")?);
        let operand = self.expr(self.g.operands(node)?[0])?;
        let group = self.group_name()?;
        match (op.as_str(), GroupOrder::read(&order)?) {
            ("sum", GroupOrder::Sample) => Ok(format!(
                "{group}.sum({}, aether::order::sample)",
                unparen(&operand)
            )),
            ("sum" | "min" | "max" | "any" | "all", GroupOrder::Tree) => {
                Ok(format!("{group}.{op}({})", unparen(&operand)))
            }
            // the author library spells no other pair: a reduction in any order, and an ordered one other than the sum
            (_, GroupOrder::Sample | GroupOrder::Tree | GroupOrder::Any) => Err(self
                .g
                .refuse(format!("the group reduction {op} in {order} order"))),
        }
    }

    /// A running sum over the lanes of the group.
    fn group_scan(&mut self, node: u32) -> Result<String, Refusal> {
        let operand = self.expr(self.g.operands(node)?[0])?;
        let group = self.group_name()?;
        let inclusive = safe::field_flag(self.g.ctx, node, "inclusive")
            .map_err(refused)?
            .unwrap_or(true);
        if self.g.text(node, "op")? != "sum" {
            return Err(self.g.refuse("a group scan that is not a sum"));
        }
        Ok(if inclusive {
            format!("{group}.scan({})", unparen(&operand))
        } else {
            format!("{group}.scan({}, aether::exclusive)", unparen(&operand))
        })
    }

    /// A reduction over all the samples under a contract; the mean is the sum of each value over
    /// the count. A keyed one is over the launch axes the node's `grid` states and its `kept` does not.
    fn reduce_samples(&mut self, node: u32) -> Result<String, Refusal> {
        self.includes.insert("aether/accum/SampleReduce.h");
        let (op, contract) = (self.g.text(node, "op")?, self.g.text(node, "contract")?);
        let keyed = safe::field_nodes(self.g.ctx, node, "key")
            .map_err(refused)?
            .is_some_and(|key| !key.is_empty());
        if keyed
            || !safe::field_axes(self.g.ctx, node, "kept")
                .map_err(refused)?
                .unwrap_or_default()
                .is_empty()
        {
            return self.sum_over_axes(node, &op, &contract);
        }
        let value = self.g.operands(node)?[0];
        if let Some(mean_of) = self.mean_operand(value, &op, &contract)? {
            return Ok(format!("aether::mean({})", unparen(&self.expr(mean_of)?)));
        }
        let text = self.expr(value)?;
        let text = unparen(&text);
        match (op.as_str(), contract.as_str()) {
            ("sum", "auto") | ("min" | "max" | "argmin" | "argmax", "auto") => {
                Ok(format!("aether::{op}({text})"))
            }
            ("sum", "ordered" | "compensated") => {
                Ok(format!("aether::sum({text}, aether::contract::{contract})"))
            }
            _ => Err(self
                .g
                .refuse(format!("the {op} over the samples under {contract}"))),
        }
    }

    /// A sum over the launch axes the node's `grid` states and its `kept` does not: `aether::sum` or
    /// `aether::mean` of the value over those axes, which the kernel declares as parameters.
    fn sum_over_axes(&mut self, node: u32, op: &str, contract: &str) -> Result<String, Refusal> {
        let grid = safe::field_axes(self.g.ctx, node, "grid")
            .map_err(refused)?
            .unwrap_or_default();
        let kept = safe::field_axes(self.g.ctx, node, "kept")
            .map_err(refused)?
            .unwrap_or_default();
        if grid.is_empty() {
            return Err(self
                .g
                .refuse("a reduction over the samples by key whose node states no launch grid"));
        }
        let summed: Vec<(String, Option<i64>)> = grid
            .into_iter()
            .filter(|(label, _)| !kept.iter().any(|(k, _)| k == label))
            .collect();
        if op != "sum" || summed.is_empty() {
            return Err(self.g.refuse(format!(
                "the {op} over the samples by key over {} launch axes",
                summed.len()
            )));
        }
        let labels: Vec<&str> = summed.iter().map(|(label, _)| label.as_str()).collect();
        let over = format!("aether::over({})", labels.join(", "));
        let value = self.g.operands(node)?[0];
        if contract == "auto" {
            if let Some(mean_of) = self.mean_over_operand(value, &summed)? {
                let text = self.expr(mean_of)?;
                return Ok(format!("aether::mean({}, {over})", unparen(&text)));
            }
        }
        let text = self.expr(value)?;
        let text = unparen(&text);
        match contract {
            "auto" => Ok(format!("aether::sum({text}, {over})")),
            "ordered" | "compensated" => Ok(format!(
                "aether::sum({text}, {over}, aether::contract::{contract})"
            )),
            _ => Err(self
                .g
                .refuse(format!("the sum over the samples by key under {contract}"))),
        }
    }

    /// The value whose mean over the `summed` launch axes a keyed sum is: the sum of that value over
    /// a literal count equal to the number of those samples (a count known only at run time is not read
    /// back as a mean).
    fn mean_over_operand(
        &self,
        value: u32,
        summed: &[(String, Option<i64>)],
    ) -> Result<Option<u32>, Refusal> {
        if OpKind::of_op(self.g.ctx, value)? != Some(OpKind::Div) {
            return Ok(None);
        }
        let Some(lanes) = summed
            .iter()
            .map(|(_, extent)| *extent)
            .try_fold(1_i64, |product, extent| extent.map(|e| product * e))
        else {
            return Ok(None);
        };
        let parts = self.g.operands(value)?;
        let counted = self.g.class(parts[1])? == "Const"
            && safe::field_scalar(self.g.ctx, parts[1], "literal")
                .map_err(refused)?
                .same_value(&safe::Scalar::Real(lanes as f64));
        Ok(counted.then_some(parts[0]))
    }

    /// The value whose mean a sum over the samples is: the sum of that value over the count.
    fn mean_operand(&self, value: u32, op: &str, contract: &str) -> Result<Option<u32>, Refusal> {
        if op != "sum"
            || contract != "auto"
            || OpKind::of_op(self.g.ctx, value)? != Some(OpKind::Div)
        {
            return Ok(None);
        }
        let parts = self.g.operands(value)?;
        let count = parts[1];
        let converted = OpKind::of_op(self.g.ctx, count)? == Some(OpKind::Cast)
            && self.g.text(count, "literal")? == "f64";
        let of_count = converted && {
            let inner = self.g.operands(count)?[0];
            self.g.class(inner)? == "Leaf" && self.g.text(inner, "kind")? == "nsamples"
        };
        Ok(of_count.then_some(parts[0]))
    }
}
