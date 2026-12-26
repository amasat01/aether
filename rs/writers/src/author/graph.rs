//! The shape of the kernel the author writer reads: every node reachable from the roots with its
//! class, the nodes it reads, how many nodes read it, and the loop it varies with. The facts are
//! read once from the IR core so the emitter asks plain data.
use crate::ir::analysis::correction_plane;
use crate::ir::refused;
use aether_contract::refuse::{fault, not_written, Refusal};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;

/// The kernel as the writer sees it.
pub(super) struct Graph<'a> {
    /// The IR core context the nodes live in.
    pub ctx: RxCtxPtr,
    /// The kernel's name, for the refusals.
    pub name: &'a str,
    /// The class of each node.
    class: HashMap<u32, String>,
    /// The nodes each node reads, in the order a reader sees them.
    reads: HashMap<u32, Vec<u32>>,
    /// How many reads of each node there are (one per reading node and operand place).
    uses: HashMap<u32, usize>,
    /// The nodes in the order they were first reached from the roots.
    pub order: Vec<u32>,
    /// The updates among the roots that only correct a compensated accumulate: the accumulate's
    /// contract states them, so they have no text of their own.
    pub companions: HashSet<u32>,
}

impl<'a> Graph<'a> {
    /// Reads every node reachable from `roots`.
    ///
    /// `stated` are the correction planes the kernel declares, each with the plane it corrects.
    pub fn scan(
        ctx: RxCtxPtr,
        roots: &[u32],
        name: &'a str,
        stated: &[(String, String)],
    ) -> Result<Self, Refusal> {
        let mut graph = Graph {
            ctx,
            name,
            class: HashMap::new(),
            reads: HashMap::new(),
            uses: HashMap::new(),
            order: Vec::new(),
            companions: HashSet::new(),
        };
        for &root in roots {
            graph.visit(root)?;
        }
        graph.companions = graph.companion_roots(roots, stated)?;
        Ok(graph)
    }

    /// The roots that commit to the correction planes the declaration states for the compensated accumulates among the roots; a
    /// compensated accumulate whose plane has no stated correction plane is refused.
    fn companion_roots(
        &self,
        roots: &[u32],
        stated: &[(String, String)],
    ) -> Result<HashSet<u32>, Refusal> {
        let updates: Vec<u32> = roots
            .iter()
            .copied()
            .filter(|&r| self.class.get(&r).is_some_and(|c| c == "Update"))
            .collect();
        let mut corrected = HashSet::new();
        for &update in &updates {
            if self.text(update, "summation")? == "compensated" {
                corrected.insert(correction_plane(stated, &self.text(update, "name")?)?);
            }
        }
        let mut found = HashSet::new();
        for &update in &updates {
            if corrected.contains(&self.text(update, "name")?) {
                found.insert(update);
            }
        }
        Ok(found)
    }

    /// Reaches `node` and everything it reads, the first time only.
    fn visit(&mut self, node: u32) -> Result<(), Refusal> {
        if self.class.contains_key(&node) {
            return Ok(());
        }
        let class = safe::class(self.ctx, node).map_err(refused)?;
        let reads = reads_of(self.ctx, node, &class)?;
        self.class.insert(node, class);
        self.order.push(node);
        self.reads.insert(node, reads.clone());
        for read in reads {
            *self.uses.entry(read).or_insert(0) += 1;
            self.visit(read)?;
        }
        Ok(())
    }

    /// The refusal of a construct the writer has no author spelling for, naming the kernel.
    pub fn refuse(&self, construct: impl Display) -> Refusal {
        not_written(format!(
            "kernel {}: {construct} has no author spelling in this build",
            self.name
        ))
    }

    /// The class of a node reached from the roots.
    pub fn class(&self, node: u32) -> Result<&str, Refusal> {
        self.class.get(&node).map(String::as_str).ok_or_else(|| {
            fault(format!(
                "kernel {}: node {node} is not in the kernel",
                self.name
            ))
        })
    }

    /// The nodes `node` reads.
    pub fn reads(&self, node: u32) -> &[u32] {
        self.reads.get(&node).map_or(&[], Vec::as_slice)
    }

    /// How many reads of `node` the kernel holds.
    pub fn uses(&self, node: u32) -> usize {
        self.uses.get(&node).copied().unwrap_or(0)
    }

    /// The operands of a node.
    pub fn operands(&self, node: u32) -> Result<Vec<u32>, Refusal> {
        safe::operands(self.ctx, node).map_err(refused)
    }

    /// A text field of a node.
    pub fn text(&self, node: u32, field: &str) -> Result<String, Refusal> {
        crate::ir::spelled_text(self.ctx, node, field)?
            .ok_or_else(|| fault(format!("node {node} has no {field}")))
    }

    /// An integer field of a node that must hold one.
    pub fn int(&self, node: u32, field: &str) -> Result<i64, Refusal> {
        safe::field_int(self.ctx, node, field)
            .map_err(refused)?
            .ok_or_else(|| fault(format!("kernel {}: node {node} has no {field}", self.name)))
    }

    /// The loop depth a node varies with: 0 for a value the kernel body computes once, `d + 1`
    /// for a value that reads the index or a carried value of the loop at depth `d`.
    pub fn variance(&self, node: u32, seen: &mut HashMap<u32, usize>) -> Result<usize, Refusal> {
        if let Some(&known) = seen.get(&node) {
            return Ok(known);
        }
        let own = match self.class(node)? {
            "LoopIndex" | "LoopCarry" => {
                usize::try_from(self.int(node, "depth")?).map_err(fault)? + 1
            }
            _ => 0,
        };
        let operands = match self.class(node)? {
            "Group" => Vec::new(),
            _ => self.operands(node)?,
        };
        let mut deepest = own;
        for operand in operands {
            deepest = deepest.max(self.variance(operand, seen)?);
        }
        seen.insert(node, deepest);
        Ok(deepest)
    }

    /// Whether `node` reads `target`, through any chain of reads.
    pub fn depends_on(&self, node: u32, target: u32) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![node];
        while let Some(at) = stack.pop() {
            if at == target {
                return true;
            }
            if seen.insert(at) {
                stack.extend_from_slice(self.reads(at));
            }
        }
        false
    }
}

/// The nodes `node` reads: its operands, and for a group its body, for a loop the values it
/// carries on and the condition it exits on.
fn reads_of(ctx: RxCtxPtr, node: u32, class: &str) -> Result<Vec<u32>, Refusal> {
    let mut reads = safe::operands(ctx, node).map_err(refused)?;
    match class {
        "Group" => {
            let body = safe::field_node_list(ctx, node, "body_sinks")
                .map_err(refused)?
                .unwrap_or_default();
            reads = body.into_iter().chain(reads).collect();
        }
        "Loop" => {
            reads.extend(
                safe::field_node_list(ctx, node, "nexts")
                    .map_err(refused)?
                    .unwrap_or_default(),
            );
            reads.extend(
                safe::field_nodes(ctx, node, "exit_cond")
                    .map_err(refused)?
                    .unwrap_or_default(),
            );
        }
        _ => {}
    }
    Ok(reads)
}
