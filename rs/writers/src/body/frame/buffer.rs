//! The buffer a frame emits into: the lines written so far, the indent of the next one and the
//! declarations those lines hold. The declaration table lives with its buffer and is never
//! truncated when a loop or case scope closes (the lines of a closed scope stay in the buffer and
//! so do their declarations); a buffer scope puts both aside together.
use super::namer::Name;
use crate::body::{Class, Frame};
use crate::ir::refused;
use crate::spell;
use aether_contract::refuse::Refusal;
use aether_contract::types::Scalar;
use raptor_door::safe;
use std::collections::BTreeSet;

/// One declaration the frame wrote: what it named, its C++ type, where it sits and what it holds.
#[derive(Clone)]
pub struct Decl {
    /// The declared name and its kind.
    pub name: Name,
    /// The C++ type as written (`auto`, or an `aether::Item<..>`).
    pub cty: String,
    /// The index of the declaration's line in the buffer.
    pub line: usize,
    /// The text the name was initialised with; none for an unset declaration.
    pub value: Option<String>,
    /// Whether the declaration is a single line.
    pub one_line: bool,
    /// Whether the declaration is a constant (`const ...`), not a variable.
    pub constant: bool,
}

/// A line of a buffer the writer marked for a later reader.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mark {
    /// The line that counts a finished sample.
    FinishCount,
}

/// The lines of one render, the indent of the next line and the declarations written.
#[derive(Default, Clone)]
pub struct Buffer {
    /// The lines written, each led by the indent it was written at.
    pub lines: Vec<String>,
    /// The declared names each line was built from, one set per line.
    pub reads: Vec<BTreeSet<String>>,
    /// The indent of the next line.
    pub indent: String,
    /// The declarations the lines hold, in order.
    pub decls: Vec<Decl>,
    /// The lines the writer marked, with their index.
    pub marks: Vec<(Mark, usize)>,
}

impl Buffer {
    /// A buffer with the given lines and indent and no declarations.
    pub fn new(lines: Vec<String>, indent: String) -> Buffer {
        Buffer {
            reads: vec![BTreeSet::new(); lines.len()],
            lines,
            indent,
            decls: vec![],
            marks: vec![],
        }
    }

    /// The lines joined by newlines.
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Whether the buffer has no lines.
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// The lines from `start` to `end` as a buffer of their own, with the declarations and marks
    /// they hold (their line indexes counted from `start`).
    pub fn slice(&self, start: usize, end: usize) -> Buffer {
        let inside = |line: usize| line >= start && line < end;
        Buffer {
            lines: self.lines[start..end].to_vec(),
            reads: self.reads[start..end].to_vec(),
            indent: self.indent.clone(),
            decls: self
                .decls
                .iter()
                .filter(|d| inside(d.line))
                .map(|d| Decl {
                    line: d.line - start,
                    ..d.clone()
                })
                .collect(),
            marks: self
                .marks
                .iter()
                .filter(|m| inside(m.1))
                .map(|m| (m.0, m.1 - start))
                .collect(),
        }
    }

    /// The names of the constants the buffer declares with a value.
    pub fn declared(&self) -> BTreeSet<String> {
        self.decls
            .iter()
            .filter(|d| d.constant && d.value.is_some())
            .map(|d| d.name.text.clone())
            .collect()
    }

    /// The names of every declaration of the buffer, set or unset.
    pub fn declared_all(&self) -> BTreeSet<String> {
        self.decls.iter().map(|d| d.name.text.clone()).collect()
    }

    /// The first declaration of a name that has a value.
    pub fn decl_of(&self, name: &str) -> Option<&Decl> {
        self.decls
            .iter()
            .find(|d| d.name.text == name && d.constant && d.value.is_some())
    }

    /// Which of `names` the lines read, from the records of what each line was built from.
    pub fn reads_of(&self, names: &BTreeSet<String>) -> BTreeSet<String> {
        self.reads
            .iter()
            .flatten()
            .filter(|name| names.contains(*name))
            .cloned()
            .collect()
    }

    /// The declarations, in the buffer's order, of `names` and of every value declared in the
    /// buffer that their values read: empty when one of them is missing or not a single line.
    pub fn one_line_chain(&self, names: &[String]) -> Vec<&Decl> {
        let (mut want, mut stack) = (BTreeSet::new(), names.to_vec());
        while let Some(name) = stack.pop() {
            let Some(decl) = self.decl_of(&name) else {
                return vec![];
            };
            if !decl.one_line {
                return vec![];
            }
            if want.insert(name) {
                let value = decl.value.as_deref().unwrap_or("");
                stack.extend(
                    tokens(value)
                        .filter(|w| self.decl_of(w).is_some())
                        .map(String::from),
                );
            }
        }
        self.decls
            .iter()
            .filter(|d| d.constant && d.value.is_some() && want.contains(&d.name.text))
            .collect()
    }

    /// The text with the marked finish-count line rewritten: `from` becomes `to` on that line.
    pub fn with_finish_counted(&self, to: &str, from: &str) -> String {
        let lines: Vec<String> = self
            .lines
            .iter()
            .enumerate()
            .map(|(at, line)| {
                if self.marks.contains(&(Mark::FinishCount, at)) {
                    line.replace(from, to)
                } else {
                    line.clone()
                }
            })
            .collect();
        lines.join("\n")
    }

    /// The text without the lines at the given indexes.
    pub fn text_without(&self, lines: &[usize]) -> String {
        let kept: Vec<&str> = (0..self.lines.len())
            .filter(|at| !lines.contains(at))
            .map(|at| self.lines[at].as_str())
            .collect();
        kept.join("\n")
    }
}

/// The words of a text.
pub fn tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

use crate::spell::slot::{Init, Slot};

impl Frame<'_> {
    /// Whether the unit's scalar mode is the banded one.
    pub(crate) fn banded(&self) -> bool {
        self.unit.scalar == Scalar::Emulated
    }

    /// Whether a banded local of the node at `p` flows on unnormalised: a computed value whose every reader is an operation that
    /// takes a raw band (a plane element is decoded once, and a sink, carry or exit reads limbs in order).
    pub(crate) fn flows_raw(&self, p: usize, held: &[u32]) -> bool {
        let n = self.node(p);
        self.banded()
            && !matches!(n.class, Class::Leaf | Class::At)
            && !held.contains(&n.h)
            && !self.users(p).is_empty()
            && self
                .users(p)
                .iter()
                .all(|&(u, _)| self.node(u).kind.is_some_and(spell::reads_raw))
    }

    /// The handles of the values the walk's sinks commit (a sink reads limbs in order).
    pub(crate) fn sink_values(&self) -> Result<Vec<u32>, Refusal> {
        let mut out = vec![];
        for &s in self.sinks() {
            out.extend(safe::operands(self.ctx(), s).map_err(refused)?);
        }
        Ok(out)
    }

    /// Declares a typed local through `spell::declare` and records it in the buffer.
    pub(crate) fn declare(
        &mut self,
        name: Name,
        dtype: &str,
        shape: &[usize],
        value: &str,
        held: bool,
        raw: bool,
    ) -> Result<(), Refusal> {
        let mode = if self.banded() && !raw {
            spell::Mode::Banded
        } else {
            spell::Mode::Plain
        };
        let line = spell::declare(&name.text, dtype, shape, value, held, mode)?;
        let cty = spell::declared_type(dtype, shape, held, mode)?;
        if self.place_wide(&name, &cty, Some(value), false) {
            return Ok(());
        }
        // a value of the IR type wider than the wing keeps on the stack is built in a slot the IR type sizes; the compiler holds the
        // value's own type to it
        let limit = self.wing().facts.stack_value_bytes;
        let bytes = shape.iter().product::<usize>() * spell::group::element_bytes(dtype);
        if limit > 0 && !shape.is_empty() && mode == spell::Mode::Plain && bytes as i64 > limit {
            self.place_modelled(name, value, bytes, (&cty, true));
            return Ok(());
        }
        self.record(name, cty, Some(value.to_string()), line, true);
        Ok(())
    }

    /// Declares a local of inferred type and records it.
    pub(crate) fn declare_auto(&mut self, name: Name, value: &str) {
        self.declare_as(name, "auto".to_string(), Some(value));
    }

    /// Declares a local of the given C++ type (unset when `value` is none) and records it: a constant when it is set, a
    /// variable a later line fills when it is not.
    pub(crate) fn declare_as(&mut self, name: Name, cty: String, value: Option<&str>) {
        if self.place_wide(&name, &cty, value, false) {
            return;
        }
        let line = match value {
            Some(value) => format!("const {cty} {} = {value};", name.text),
            None => format!("{cty} {};", name.text),
        };
        self.record(name, cty, value.map(str::to_string), line, value.is_some());
    }

    /// Declares the table of constants `name`: a static array of `entries` of the C++ type `element`, recorded as a constant
    /// declaration of one line, so that a reader of the head binds it again with what reads it.
    pub(crate) fn declare_table(&mut self, name: Name, element: &str, entries: &[String]) {
        let value = format!("{{{}}}", entries.join(", "));
        let line = format!(
            "static const {element} {}[{}] = {value};",
            name.text,
            entries.len()
        );
        let cty = format!("{element}[{}]", entries.len());
        self.record(name, cty, Some(value), line, true);
    }

    /// Declares an object the host keeps in the thread's scratch: its line is a slot line the host writer lays out.
    pub(crate) fn declare_slot(&mut self, name: Name, slot: &crate::spell::slot::Slot) {
        let value = match &slot.init {
            crate::spell::slot::Init::From(value) => Some(value.clone()),
            _ => None,
        };
        let constant = value.is_some();
        self.record(name, slot.ty.clone(), value, slot.line(), constant);
    }

    /// `declare_slot` for a value other code reads by the type `cty` it was declared with: the slot's type is the one the value's
    /// text has (`decl_type`), and `constant` says whether a later line may rebind it.
    fn declare_slot_as(
        &mut self,
        name: Name,
        slot: &crate::spell::slot::Slot,
        (cty, constant): (&str, bool),
    ) {
        let value = match &slot.init {
            crate::spell::slot::Init::From(value) | crate::spell::slot::Init::Var(value) => {
                Some(value.clone())
            }
            _ => None,
        };
        self.record(name, cty.to_string(), value, slot.line(), constant);
    }

    /// The bytes of the matrix item the C++ type `cty` spells, when it is one the thread would keep by value; none for any other
    /// type (a reference, a pointer, a scalar, a table).
    fn item_bytes(&self, cty: &str) -> Option<usize> {
        let args = cty.strip_prefix("aether::Item<")?.strip_suffix('>')?;
        let mut parts = args.split(',').map(str::trim);
        let element = match parts.next()? {
            "Real" => {
                if self.unit.scalar == aether_contract::types::Scalar::Float32 {
                    4
                } else {
                    8
                }
            }
            "float" | "std::int32_t" => 4,
            "bool" => 1,
            _ => 8,
        };
        let mut count = 1usize;
        for dim in parts {
            count *= dim.parse::<usize>().ok()?;
        }
        Some(element * count)
    }

    /// Declares the value of the text `value`, which the IR types as `bytes` wide, in a slot those bytes size; the compiler holds the
    /// type the text really has to the slot.
    pub(crate) fn place_modelled(
        &mut self,
        name: Name,
        value: &str,
        bytes: usize,
        decl: (&str, bool),
    ) {
        // an expression stays lazy while its object fits the bytes the slot was sized for, and is evaluated into the matrix item the IR
        // sizes once it would not (a node holds the operands it is built over by value, so its object can be wider than its item)
        let built = if is_made_item(value) {
            value.to_string()
        } else {
            format!("hawk_abi::bounded<{bytes}>({value})")
        };
        let slot = Slot {
            array: false,
            ty: format!("std::remove_cvref_t<decltype({built})>"),
            name: name.text.clone(),
            count: bytes.to_string(),
            init: Init::From(built),
        };
        self.declare_slot_as(name, &slot, decl);
    }

    /// Declares the value as a slot when the wing keeps wide values off the stack and the value is a matrix item wider than that;
    /// whether it did.
    fn place_wide(&mut self, name: &Name, cty: &str, value: Option<&str>, variable: bool) -> bool {
        let limit = self.wing().facts.stack_value_bytes;
        if limit <= 0 || cty.contains('&') {
            return false;
        }
        let Some(bytes) = self.item_bytes(cty).filter(|b| *b as i64 > limit) else {
            return false;
        };
        let slot = Slot {
            array: false,
            ty: cty.to_string(),
            name: name.text.clone(),
            count: bytes.to_string(),
            init: value.map_or(Init::None, |v| {
                if variable {
                    Init::Var(v.to_string())
                } else {
                    Init::From(v.to_string())
                }
            }),
        };
        self.declare_slot_as(name.clone(), &slot, (cty, value.is_some()));
        true
    }

    /// Declares a variable (not a constant) of the given C++ type, set from `value` when there is
    /// one.
    pub(crate) fn declare_var(&mut self, name: Name, cty: String, value: Option<&str>) {
        if self.place_wide(&name, &cty, value, true) {
            return;
        }
        let line = match value {
            Some(value) => format!("{cty} {} = {value};", name.text),
            None => format!("{cty} {};", name.text),
        };
        self.record(name, cty, value.map(str::to_string), line, false);
    }

    /// Marks the line just emitted for a later reader.
    pub(crate) fn mark_last(&mut self, mark: Mark) {
        let at = self.buf.lines.len() - 1;
        self.buf.marks.push((mark, at));
    }

    /// Whether the single line `line` declares a constant of inferred type from the expression `value`: its object may be a lazy
    /// expression, whatever form the expression has (a copy of another local, a node of the graph, an operator over locals, a
    /// call's result) but an item itself.
    fn is_inferred_constant(cty: &str, line: &str, value: &str) -> bool {
        cty == "auto"
            && line.starts_with("const auto ")
            && !line.contains('\n')
            && !is_made_item(value)
            && line.ends_with(&format!("= {value};"))
    }

    /// Writes the declaration line and notes it in the buffer's table.
    fn record(
        &mut self,
        name: Name,
        cty: String,
        value: Option<String>,
        line: String,
        constant: bool,
    ) {
        let limit = self.wing().facts.stack_value_bytes;
        // a value that stays on the stack is checked against the wing's bound by the compiler: a wide one the writer did not place
        // is a compile error naming it
        // a local of inferred type built over earlier ones is a lazy expression that holds them by value: its object grows with
        // every term, whatever the matrix's own bytes, so the library's helper keeps the expression while it is within the bound
        // and evaluates it into the matrix item once it is past it
        let line = match &value {
            Some(v) if limit > 0 && Self::is_inferred_constant(&cty, &line, v) => {
                let wrapped = line.replacen(
                    &format!("= {v};"),
                    &format!("= hawk_abi::bounded<{limit}>({v});"),
                    1,
                );
                debug_assert_ne!(wrapped, line);
                wrapped
            }
            _ => line,
        };
        let line = if limit > 0 && owns_stack(&cty, &line) {
            format!(
                "{line} static_assert(sizeof({0}) <= {limit}, \"host stack: {0} is wide\");",
                name.text
            )
        } else {
            line
        };
        let decl = Decl {
            name,
            cty,
            line: self.buf.lines.len(),
            value,
            one_line: !line.contains('\n'),
            constant,
        };
        let own = decl.name.text.clone();
        self.table.note_declared(&own);
        self.emit(line);
        if let Some(last) = self.buf.reads.last_mut() {
            last.insert(own);
        }
        self.buf.decls.push(decl);
    }
}

/// Whether the text `value` reads an item or makes one in place (a read's `.get()`, a plane's element, a brace list or a constant): it is an item, never
/// a lazy expression, and a call over it would keep a temporary past its line.
fn is_made_item(value: &str) -> bool {
    value.contains(".get()")
        || value.contains(".eval()")
        || (value.ends_with(']') && !value.contains('('))
        || ["aether::Item<", "aether::constant<", "view_item<"]
            .iter()
            .any(|made| value.contains(made))
}

/// Whether the declaration `line` of type `cty` holds a value of a type the writer cannot size by its spelling (`auto`) or a
/// matrix item, in the function's own frame: not a reference, a pointer, a static table or a slot.
fn owns_stack(cty: &str, line: &str) -> bool {
    (cty == "auto" || cty.starts_with("aether::Item<"))
        && !(cty.contains('&') || line.starts_with("static ") || line.starts_with("#pragma "))
}
