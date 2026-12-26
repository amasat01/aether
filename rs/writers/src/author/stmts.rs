//! The statements of an author-form kernel: stores to the planes, updates, the mask, the group
//! and its body, loops, and the stores of a vector's components.
use crate::ir::refused;
use std::collections::HashSet;

use super::emit::{unparen, Emitter};
use super::params::Form;
use crate::kind::{OpKind, UpdateOrder};
use aether_contract::refuse::{fault, Refusal};
use raptor_door::safe::{self, Scalar};

/// The lines of a nested block, indented one level.
fn indented(lines: Vec<String>) -> Vec<String> {
    lines.into_iter().map(|l| format!("    {l}")).collect()
}

/// Whether an add with this summation and order has a scatter spelling, which can carry an edge rule.
fn scatters(summation: &str, order: UpdateOrder) -> bool {
    matches!(
        (summation, order),
        ("compensated", UpdateOrder::Any) | ("auto", UpdateOrder::Sample | UpdateOrder::Any)
    )
}

/// The element of a scatter into `name` at `place`: the contract is named only when it is not the
/// default, the edge rule only when the key is checked.
fn scatter_slot(name: &str, contract: Option<&str>, place: &str, edge: &str) -> String {
    let target = match contract {
        Some(word) => format!("aether::scatter({name}, aether::contract::{word})"),
        None => format!("aether::scatter({name})"),
    };
    if edge == "unchecked" {
        format!("{target}[{place}]")
    } else {
        format!("{target}.at({place}, aether::edge::{edge})")
    }
}

impl Emitter<'_> {
    /// Writes the statements of the roots, in the order the kernel states them.
    pub fn roots(&mut self, roots: &[u32]) -> Result<(), Refusal> {
        for &root in roots {
            if self.g.companions.contains(&root) {
                continue;
            }
            if self.g.class(root)? == "Group" && roots.len() > 1 {
                return Err(self.g.refuse("a statement beside a group"));
            }
            self.statement(root)?;
        }
        Ok(())
    }

    /// One statement of the kernel body, written into the open block.
    fn statement(&mut self, node: u32) -> Result<(), Refusal> {
        let depth = self.blocks.len() - 1;
        let class = self.g.class(node)?.to_string();
        let lines = match class.as_str() {
            "Assign" => self.assign(node)?,
            "SampleSum" => self.sample_sum(node)?,
            "Update" if self.g.text(node, "role")? == "scratch" => self.scratch_store(node)?,
            "Update" => self.update_statement(node)?,
            "Finish" => {
                let condition = self.expr(self.g.operands(node)?[0])?;
                vec![format!(
                    "{} = {};",
                    self.g.text(node, "name")?,
                    unparen(&condition)
                )]
            }
            "Barrier" => vec![format!("{}.barrier();", self.group_name()?)],
            "Group" => return self.group(node),
            other => return Err(self.g.refuse(format!("the {other} statement"))),
        };
        for line in lines {
            self.push(depth, line)?;
        }
        Ok(())
    }

    /// A reduction over all the samples written straight to a plane: `aether::sum`, `min`, `max`, `argmin` or `argmax`
    /// of the value, the plane being a cell holding the one value. A sum states its contract as the spelling
    /// `aether::sum(x, aether::contract::ordered)` or `compensated`, as the reduction read back in an expression does; the
    /// `auto` contract is the bare call. The other operations take no contract word, so they are refused under one.
    fn sample_sum(&mut self, node: u32) -> Result<Vec<String>, Refusal> {
        let (name, op) = (self.g.text(node, "name")?, self.g.text(node, "op")?);
        let contract =
            crate::ir::spelled_text(self.g.ctx, node, "contract")?.unwrap_or_else(|| "auto".into());
        self.includes.insert("aether/accum/SampleReduce.h");
        let value = self.expr(self.g.operands(node)?[0])?;
        let value = unparen(&value);
        let call = match (op.as_str(), contract.as_str()) {
            ("sum" | "min" | "max" | "argmin" | "argmax", "auto") => {
                format!("aether::{op}({value})")
            }
            ("sum", "ordered" | "compensated") => {
                format!("aether::sum({value}, aether::contract::{contract})")
            }
            ("sum" | "min" | "max" | "argmin" | "argmax", _) => {
                return Err(self.g.refuse(format!(
                    "the sample sum with the operation {op} under {contract}"
                )))
            }
            _ => {
                return Err(self
                    .g
                    .refuse(format!("the sample sum with the operation {op}")))
            }
        };
        Ok(vec![format!("{name} = {call};")])
    }

    /// A store of a value into a written plane at the sample.
    fn assign(&mut self, node: u32) -> Result<Vec<String>, Refusal> {
        let name = self.g.text(node, "name")?;
        let value = self.g.operands(node)?[0];
        if matches!(
            self.params.find(&name).map(|p| &p.form),
            Some(Form::ElementView(..))
        ) {
            return self.vector_stores(&name, value);
        }
        if let Some(updates) = self.accumulation(&name, value)? {
            return Ok(updates.iter().map(|u| format!("{name} {u};")).collect());
        }
        let text = self.expr(value)?;
        Ok(vec![format!("{name} = {};", unparen(&text))])
    }

    /// The compound assignments (`+= x`, `-= x`) a value written to the plane `name` stands for
    /// when it is the plane's earlier contents with values added or taken off in turn, first to
    /// last; none when the value is anything else.
    fn accumulation(&mut self, name: &str, value: u32) -> Result<Option<Vec<String>>, Refusal> {
        let mut steps = Vec::new();
        let mut at = value;
        while !self.is_prior(at, name)? {
            let sign = match OpKind::of_op(self.g.ctx, at)? {
                Some(OpKind::Add) => "+=",
                Some(OpKind::Sub) => "-=",
                _ => return Ok(None),
            };
            let parts = self.g.operands(at)?;
            steps.push((sign, parts[1]));
            at = parts[0];
        }
        let mut updates = Vec::new();
        for (sign, part) in steps.into_iter().rev() {
            let text = self.expr(part)?;
            updates.push(format!("{sign} {}", unparen(&text)));
        }
        Ok((!updates.is_empty()).then_some(updates))
    }

    /// The stores of a vector plane's components, under the branch that guards them if any. A
    /// choice between two vectors is stored whole, as the choice of its two values.
    fn vector_stores(&mut self, name: &str, value: u32) -> Result<Vec<String>, Refusal> {
        if self.g.class(value)? != "Select" {
            return self.component_stores(name, value);
        }
        let parts = self.g.operands(value)?;
        if !self.is_prior(parts[2], name)? {
            return self.component_stores(name, value);
        }
        let condition = self.expr(parts[0])?;
        let stores = self.component_stores(name, parts[1])?;
        let mut lines = vec![format!("if ({}) {{", unparen(&condition))];
        lines.extend(indented(stores));
        lines.push("}".into());
        Ok(lines)
    }

    /// Whether the node reads the earlier contents of the plane `name`.
    fn is_prior(&self, node: u32, name: &str) -> Result<bool, Refusal> {
        Ok(self.g.class(node)? == "Leaf"
            && self.g.text(node, "kind")? == "prior_read"
            && self.g.text(node, "name")? == name)
    }

    /// One store per component set in the chain of `set_component_at` over a zero vector or the
    /// plane's earlier contents; any other vector value is stored whole.
    fn component_stores(&mut self, name: &str, value: u32) -> Result<Vec<String>, Refusal> {
        let mut sets = Vec::new();
        let mut at = value;
        while OpKind::of_op(self.g.ctx, at)? == Some(OpKind::SetComponentAt) {
            let parts = self.g.operands(at)?;
            sets.push((parts[1], parts[2]));
            at = parts[0];
        }
        if sets.is_empty() {
            if let Some(updates) = self.accumulation(name, value)? {
                let place = format!("{name}[{}]", self.index());
                return Ok(updates.iter().map(|u| format!("{place} {u};")).collect());
            }
            // a vector value that is not built by component: the whole element is stored at once
            let text = self.expr(value)?;
            return Ok(vec![format!(
                "{name}[{}] = {};",
                self.index(),
                unparen(&text)
            )]);
        }
        if !(self.is_prior(at, name)? || self.is_zero_vector(at)?) {
            return Err(self
                .g
                .refuse(format!("a vector value for the plane {name}")));
        }
        let mut lines = Vec::new();
        for (place, value) in sets.into_iter().rev() {
            let place = self.operand(place, true)?;
            let text = self.expr(value)?;
            lines.push(format!(
                "{name}[{}].at({place}) = {};",
                self.index(),
                unparen(&text)
            ));
        }
        Ok(lines)
    }

    /// Whether the node is the vector of zeros a written plane starts from.
    fn is_zero_vector(&self, node: u32) -> Result<bool, Refusal> {
        if OpKind::of_op(self.g.ctx, node)? != Some(OpKind::Vec) {
            return Ok(false);
        }
        for part in self.g.operands(node)? {
            let zero = self.g.class(part)? == "Const"
                && safe::field_scalar(self.g.ctx, part, "literal")
                    .map_err(refused)?
                    .same_value(&Scalar::Real(0.0));
            if !zero {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The value an update's operand carries: the conversion to the plane's element type that the
    /// library adds itself is not written.
    fn update_value_text(&mut self, node: u32, plane_type: &str) -> Result<String, Refusal> {
        let converted = OpKind::of_op(self.g.ctx, node)? == Some(OpKind::Cast)
            && self.g.text(node, "literal")? == plane_type;
        let inner = if converted {
            self.g.operands(node)?[0]
        } else {
            node
        };
        self.operand(inner, true)
    }

    /// The call or assignment of an update of a plane, without its closing semicolon.
    fn update_text(&mut self, node: u32) -> Result<String, Refusal> {
        let name = self.g.text(node, "name")?;
        let (op, summation) = (self.g.text(node, "op")?, self.g.text(node, "summation")?);
        let word = self.g.text(node, "order")?;
        let order = UpdateOrder::read(&word)?;
        let returns_old = safe::field_flag(self.g.ctx, node, "returns_old")
            .map_err(refused)?
            .unwrap_or(false);
        let edge = self.g.text(node, "edge")?;
        let unusual = self.g.text(node, "conflict")? != "unique"
            || safe::field_scalar(self.g.ctx, node, "reduced").map_err(refused)? != Scalar::Absent
            || (edge != "unchecked"
                && !(op == "add" && !returns_old && scatters(&summation, order)));
        if unusual {
            return Err(self.g.refuse(format!(
                "the update of {name} with a conflict, edge or reduction rule"
            )));
        }
        let stored = safe::ttype_of(self.g.ctx, node).map_err(refused)?;
        if !stored.shape.is_empty() {
            return Err(self.g.refuse(format!(
                "the update of {name} stores a value of rank above zero, which the author text has no spelling for"
            )));
        }
        let plane_type = stored.dtype;
        let operands = self.g.operands(node)?;
        let (place, values) = operands
            .split_last()
            .ok_or_else(|| fault("an update without a place"))?;
        let place = self.operand(*place, true)?;
        let place = unparen(&place).to_string();
        let mut texts = Vec::new();
        for &value in values {
            texts.push(self.update_value_text(value, &plane_type)?);
        }
        let slot = format!("{name}({place})");
        let atomic = |function: &str| format!("aether::accum::atomic::{function}({slot}, ");
        Ok(
            match (op.as_str(), summation.as_str(), order, returns_old) {
                ("store", "auto", UpdateOrder::Any, false) => format!("{slot} = {}", texts[0]),
                ("add", "plain", UpdateOrder::Any, false) => format!("{slot} += {}", texts[0]),
                ("add", "compensated", UpdateOrder::Any, false) => {
                    self.includes.insert("aether/accum/Scatter.h");
                    format!(
                        "{} += {}",
                        scatter_slot(&name, None, &place, &edge),
                        texts[0]
                    )
                }
                ("add", "auto", UpdateOrder::Sample, false) => {
                    self.includes.insert("aether/accum/Scatter.h");
                    let contract = Some("ordered");
                    format!(
                        "{} += {}",
                        scatter_slot(&name, contract, &place, &edge),
                        texts[0]
                    )
                }
                ("add", "auto", UpdateOrder::Any, false) => {
                    self.includes.insert("aether/accum/Scatter.h");
                    let contract = Some("automatic");
                    format!(
                        "{} += {}",
                        scatter_slot(&name, contract, &place, &edge),
                        texts[0]
                    )
                }
                ("min" | "max", "auto", UpdateOrder::Sample, false) => {
                    self.includes.insert("aether/accum/Scatter.h");
                    let element = scatter_slot(&name, Some("ordered"), &place, &edge);
                    format!("{element}.{op}({})", texts[0])
                }
                ("add", "plain", UpdateOrder::Any, true) => {
                    self.atomic_call(&atomic("fetchAddAt"), &texts)
                }
                ("min", "auto", UpdateOrder::Any, false) => {
                    self.atomic_call(&atomic("minAt"), &texts)
                }
                ("max", "auto", UpdateOrder::Any, false) => {
                    self.atomic_call(&atomic("maxAt"), &texts)
                }
                ("and", "auto", UpdateOrder::Any, false) => {
                    self.atomic_call(&atomic("andAt"), &texts)
                }
                ("or", "auto", UpdateOrder::Any, false) => {
                    self.atomic_call(&atomic("orAt"), &texts)
                }
                ("xor", "auto", UpdateOrder::Any, false) => {
                    self.atomic_call(&atomic("xorAt"), &texts)
                }
                ("exchange", "auto", UpdateOrder::Any, true) => {
                    self.atomic_call(&atomic("exchangeAt"), &texts)
                }
                ("compare_exchange", "auto", UpdateOrder::Any, true) => {
                    // the library records the desired value first and the expected value second
                    let swapped = [texts[1].clone(), texts[0].clone()];
                    self.atomic_call(&atomic("compareExchangeAt"), &swapped)
                }
                _ => {
                    return Err(self.g.refuse(format!(
                        "the update {op} of {name} ({summation} sums, {word} order)"
                    )))
                }
            },
        )
    }

    /// An atomic call over the slot with the operand texts, noting its header.
    fn atomic_call(&mut self, head: &str, texts: &[String]) -> String {
        self.includes.insert("aether/accum/ElementAtomic.h");
        format!("{head}{})", texts.join(", "))
    }

    /// An update that stands as a statement.
    fn update_statement(&mut self, node: u32) -> Result<Vec<String>, Refusal> {
        if safe::field_flag(self.g.ctx, node, "returns_old").map_err(refused)? == Some(true) {
            self.expr(node)?;
            return Ok(Vec::new());
        }
        Ok(vec![format!("{};", self.update_text(node)?)])
    }

    /// An update whose old value is read: one local, written where the update happens.
    pub fn update_value(&mut self, node: u32) -> Result<String, Refusal> {
        let text = self.update_text(node)?;
        let ty = self.scalar(node)?;
        let name = self.fresh("old");
        let depth = self.blocks.len() - 1;
        self.push(depth, format!("{ty} {name} = {text};"))?;
        Ok(name)
    }

    /// A store into a scratch plane of the group at a place.
    fn scratch_store(&mut self, node: u32) -> Result<Vec<String>, Refusal> {
        let parts = self.g.operands(node)?;
        let name = self.g.text(node, "name")?;
        let variable = self.scratch_variable(&name)?;
        let place = self.operand(parts[1], true)?;
        let value = self.expr(parts[0])?;
        Ok(vec![format!(
            "{variable}[{}] = {};",
            unparen(&place),
            unparen(&value)
        )])
    }

    /// The variable of the scratch plane named `name`.
    fn scratch_variable(&self, name: &str) -> Result<String, Refusal> {
        for (&node, variable) in &self.scratches {
            if self.g.text(node, "name")? == name {
                return Ok(variable.clone());
            }
        }
        Err(fault(format!(
            "kernel {}: the scratch plane {name} is not declared",
            self.g.name
        )))
    }

    /// The group: its declaration first, then its scratch planes, then its body.
    fn group(&mut self, node: u32) -> Result<(), Refusal> {
        self.includes.insert("aether/group/Group.h");
        let variable = self.claim("g");
        self.group = Some(variable.clone());
        let membership = self.membership(node)?;
        self.push(
            0,
            format!("aether::Group {variable} = aether::group({membership});"),
        )?;
        for scratch in safe::field_node_list(self.g.ctx, node, "scratch")
            .map_err(refused)?
            .unwrap_or_default()
        {
            let name = self.g.text(scratch, "name")?;
            let held = safe::ttype_of(self.g.ctx, scratch).map_err(refused)?;
            // a scratch plane holds the type of its elements: a scalar, or the library's vector or matrix
            let ty = if held.shape.is_empty() {
                self.scalar(scratch)?.to_string()
            } else {
                self.item_type(&held.shape, &held.dtype)?
            };
            let local = self.claim(&name);
            self.scratches.insert(scratch, local.clone());
            self.push(
                0,
                format!("auto {local} = {variable}.scratch<{ty}>(\"{name}\");"),
            )?;
        }
        for sink in safe::field_node_list(self.g.ctx, node, "body_sinks")
            .map_err(refused)?
            .unwrap_or_default()
        {
            self.statement(sink)?;
        }
        Ok(())
    }

    /// The membership of a group as the call that names it.
    fn membership(&mut self, node: u32) -> Result<String, Refusal> {
        match self.g.text(node, "membership")?.as_str() {
            "count" => Ok(format!("aether::lanes({})", self.g.int(node, "count")?)),
            "axes" => {
                let axes = safe::field_names(self.g.ctx, node, "axes")
                    .map_err(refused)?
                    .unwrap_or_default();
                Ok(format!("aether::over({})", axes.join(", ")))
            }
            "key" => {
                let key = self.g.operands(node)?[0];
                let plane = self.g.operands(key)?.first().copied().filter(|&p| {
                    OpKind::of_op(self.g.ctx, key).is_ok_and(|k| k == Some(OpKind::Cast))
                        && self.g.class(p).is_ok_and(|c| c == "Leaf")
                });
                let Some(plane) = plane else {
                    return Err(self
                        .g
                        .refuse("a group keyed by a value that is not an index plane"));
                };
                let mut text = format!(
                    "aether::key({}, {})",
                    self.g.text(plane, "name")?,
                    self.g.int(node, "keys")?
                );
                if let Some(size) =
                    safe::field_int(self.g.ctx, node, "max_size").map_err(refused)?
                {
                    text = format!("{text}, aether::maxSize({size})");
                }
                Ok(text)
            }
            other => Err(self.g.refuse(format!("the group membership {other}"))),
        }
    }

    /// The values a loop carries, as variables: the loop is written where its values are first
    /// read, as the loop and its variables.
    pub fn loop_value(&mut self, node: u32) -> Result<String, Refusal> {
        let lp = self.g.operands(node)?[0];
        let slot = usize::try_from(self.g.int(node, "literal")?).map_err(fault)?;
        if !self.loops.contains_key(&lp) {
            self.write_loop(lp)?;
        }
        Ok(self.loops[&lp][slot].clone())
    }

    /// Writes a loop as a `for` over its trips, or as a `while` bounded by its trips when it
    /// exits on a condition, with its carried values as variables declared before it.
    fn write_loop(&mut self, lp: u32) -> Result<(), Refusal> {
        let (carries, nexts) = (
            safe::field_node_list(self.g.ctx, lp, "carries")
                .map_err(refused)?
                .unwrap_or_default(),
            safe::field_node_list(self.g.ctx, lp, "nexts")
                .map_err(refused)?
                .unwrap_or_default(),
        );
        let stored = safe::field_node_list(self.g.ctx, lp, "body_sinks")
            .map_err(refused)?
            .unwrap_or_default();
        let dynamic = safe::field_scalar(self.g.ctx, lp, "dynamic").map_err(refused)?
            != Scalar::Absent
            || safe::field_scalar(self.g.ctx, lp, "count").map_err(refused)? != Scalar::Absent;
        if !stored.is_empty() || dynamic {
            return Err(self
                .g
                .refuse("a loop that stores or runs a count known at run time"));
        }
        let depth = self.variance(lp)?;
        let inits = self.g.operands(lp)?;
        let mut names = Vec::new();
        for (k, &carry) in carries.iter().enumerate() {
            let name = self.claim(&self.g.text(carry, "name")?);
            let init = self.expr(inits[k])?;
            self.push(
                depth,
                format!("{} {name} = {};", self.scalar(carry)?, unparen(&init)),
            )?;
            self.memo.insert(carry, name.clone());
            names.push(name);
        }
        self.loops.insert(lp, names.clone());
        self.blocks.push(Vec::new());
        let (header, assigned) = self.loop_header(lp, &carries, &nexts)?;
        let coupled = nexts.iter().enumerate().any(|(k, &next)| {
            carries[..k]
                .iter()
                .zip(&nexts)
                .any(|(&carry, &earlier)| earlier != carry && self.g.depends_on(next, carry))
        });
        let inner = self.blocks.len() - 1;
        let mut steps = Vec::new();
        for (k, &next) in nexts.iter().enumerate() {
            if next == carries[k] || assigned.contains(&k) {
                continue;
            }
            let text = self.expr(next)?;
            // Carried values that read each other move together: every new value is complete
            // before any carried variable takes it.
            let value = if coupled {
                let staged = self.fresh("next");
                self.push(
                    inner,
                    format!("{} {staged} = {};", self.scalar(next)?, unparen(&text)),
                )?;
                staged
            } else {
                unparen(&text).to_string()
            };
            steps.push((k, value));
        }
        for (k, value) in steps {
            self.push(inner, format!("{} = {value};", names[k]))?;
        }
        let body = self.blocks.pop().unwrap_or_default();
        self.push(depth, header)?;
        for line in indented(body) {
            self.push(depth, line)?;
        }
        self.push(depth, "}".into())
    }

    /// The head of the loop's statement, and the carried values its early exit has already set (the
    /// slots whose exit value is also their next value). A loop that never exits early is a plain
    /// counted `for`; one that tests its condition first on every carried value is the bounded
    /// `while`; any other exit is a counted `for` with `if (condition) break;` written into
    /// its body at the turn's exit point.
    fn loop_header(
        &mut self,
        lp: u32,
        carries: &[u32],
        nexts: &[u32],
    ) -> Result<(String, Vec<usize>), Refusal> {
        let exit = safe::field_nodes(self.g.ctx, lp, "exit_cond")
            .map_err(refused)?
            .unwrap_or_default();
        let index = safe::field_nodes(self.g.ctx, lp, "index")
            .map_err(refused)?
            .unwrap_or_default();
        let Some(&exit) = exit.first() else {
            return Ok((self.counted_for(lp, index[0])?, Vec::new()));
        };
        let held = safe::field_node_list(self.g.ctx, lp, "exit_values")
            .map_err(refused)?
            .unwrap_or_default();
        let stop = self.g.int(lp, "stop")?;
        let counted = self.g.int(lp, "start")? == 0
            && self.g.int(lp, "step")? == 1
            && stop == self.g.int(lp, "trip")?;
        let bounded = counted
            && held == carries
            && self.g.uses(index[0]) == 0
            && OpKind::of_op(self.g.ctx, exit)? == Some(OpKind::Lnot);
        if !bounded {
            let header = self.counted_for(lp, index[0])?;
            let assigned = self.exit_statement(exit, &held, carries, nexts)?;
            return Ok((header, assigned));
        }
        let condition = self.expr(self.g.operands(exit)?[0])?;
        if !self.blocks.last().is_some_and(Vec::is_empty) {
            return Err(self.g.refuse("a loop condition that needs a named local"));
        }
        Ok((
            format!(
                "while (aether::bounded({}, {stop})) {{",
                unparen(&condition)
            ),
            Vec::new(),
        ))
    }

    /// `for (int n = start; n < stop; ++n) {`, the index named and readable in the body. A body that
    /// reads the index reads a traced integer declared from the counter (`aether::Int n = turn;`),
    /// whatever it does with it, beside a real or in a comparison: a counter read as a plain integer
    /// would run the loop once per turn.
    fn counted_for(&mut self, lp: u32, index: u32) -> Result<String, Refusal> {
        let (start, stop, step) = (
            self.g.int(lp, "start")?,
            self.g.int(lp, "stop")?,
            self.g.int(lp, "step")?,
        );
        let wanted = self.g.text(index, "name")?;
        let read = self.g.uses(index) > 0;
        let counter = if read {
            self.fresh("turn")
        } else {
            self.claim(&wanted)
        };
        if read {
            let name = self.claim(&wanted);
            let inner = self.blocks.len() - 1;
            self.push(inner, format!("aether::Int {name} = {counter};"))?;
            self.memo.insert(index, name);
        } else {
            self.memo.insert(index, counter.clone());
        }
        let advance = match step {
            1 => format!("++{counter}"),
            -1 => format!("--{counter}"),
            s if s > 0 => format!("{counter} += {s}"),
            s => format!("{counter} -= {}", -s),
        };
        // a loop that counts down runs while the counter is above its stop
        let test = if step > 0 { "<" } else { ">" };
        Ok(format!(
            "for (int {counter} = {start}; {counter} {test} {stop}; {advance}) {{"
        ))
    }

    /// Writes the exit of a loop into the open body as `if (condition) break;`. A
    /// carried variable that the turn has replaced by the exit point holds the exit value from there
    /// on: each such value is computed first into a local (the carried variables still hold the
    /// turn's first values), the variables take them, and the exit follows. Returns the slots of the
    /// variables set, which need no second assignment when their next value is that exit value.
    fn exit_statement(
        &mut self,
        exit: u32,
        held: &[u32],
        carries: &[u32],
        nexts: &[u32],
    ) -> Result<Vec<usize>, Refusal> {
        if held.len() != carries.len() {
            return Err(fault(format!(
                "kernel {}: a loop with {} carried values holds {} exit values",
                self.g.name,
                carries.len(),
                held.len()
            )));
        }
        let inner = self.blocks.len() - 1;
        let replaced: Vec<usize> = (0..carries.len())
            .filter(|&k| held[k] != carries[k])
            .collect();
        let mut staged = Vec::new();
        for &k in &replaced {
            let value = self.expr(held[k])?;
            // a value already held in a local of its own needs no second name, unless that
            // local is a carried variable, which the assignments below overwrite
            let named = value.chars().all(|c| c.is_alphanumeric() || c == '_')
                && !value.starts_with(|c: char| c.is_ascii_digit())
                && !carries.iter().any(|c| self.memo.get(c) == Some(&value));
            let local = if named {
                value
            } else {
                let local = self.fresh("exit");
                self.push(
                    inner,
                    format!("{} {local} = {};", self.scalar(held[k])?, unparen(&value)),
                )?;
                local
            };
            self.memo.insert(held[k], local.clone());
            staged.push((k, local));
        }
        let replaced_carries: Vec<u32> = replaced.iter().map(|&k| carries[k]).collect();
        let staged_nodes: Vec<u32> = replaced.iter().map(|&k| held[k]).collect();
        let mut roots = vec![exit];
        roots.extend(nexts);
        if roots
            .iter()
            .any(|&root| self.reads_replaced(root, &replaced_carries, &staged_nodes))
        {
            return Err(self
                .g
                .refuse("a loop that reads a carried value after the exit point has replaced it"));
        }
        let condition = self.expr(exit)?;
        for (k, local) in &staged {
            self.push(inner, format!("{} = {local};", self.memo[&carries[*k]]))?;
        }
        self.push(inner, format!("if ({}) break;", unparen(&condition)))?;
        Ok(replaced
            .into_iter()
            .filter(|&k| held[k] == nexts[k])
            .collect())
    }

    /// Whether `node` reads one of the `replaced` carried values other than through a node already
    /// held in a local (`staged`).
    fn reads_replaced(&self, node: u32, replaced: &[u32], staged: &[u32]) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![node];
        while let Some(at) = stack.pop() {
            if replaced.contains(&at) {
                return true;
            }
            if !staged.contains(&at) && seen.insert(at) {
                stack.extend_from_slice(self.g.reads(at));
            }
        }
        false
    }
}
