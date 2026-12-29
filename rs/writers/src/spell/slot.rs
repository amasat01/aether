//! The slot lines: how the text of a host function names an object it keeps in the thread's scratch rather than on its stack.
//! A body writes one line per object (its type, name and the bytes the writer models for it); the host writer lays the slots
//! of one function out and replaces each line by its declaration, so the compiler checks every size the writer modelled.

/// The word that opens a slot line.
const PREFIX: &str = "#pragma hawk_slot ";

/// One object a function keeps in scratch.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// Whether the object is an array of `ty` (the name binds a pointer to its first element) or one object of type `ty`.
    pub array: bool,
    /// The element type of an array, or the type of the object.
    pub ty: String,
    /// The name the object is read by.
    pub name: String,
    /// The element count of an array, as a C++ constant expression (`hawk_tile` and `hawk_w` stand for the loop's tile and chunk), or
    /// the bytes the writer models for an object.
    pub count: String,
    /// What the object starts as: an array is zero-filled with `zero`; an object is built from an initialiser (`init`) or left
    /// unset.
    pub init: Init,
}

/// What an object holds at its declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum Init {
    /// Unset: a library call fills it.
    None,
    /// Zero-filled (an array) or value-initialised.
    Zero,
    /// Built from the expression, in place; the name is a constant reference.
    From(String),
    /// Built from the expression, in place; the name is a variable a later line assigns.
    Var(String),
    /// A value read from a row of lanes: a value of the function's own when it is no wider than the wing's stack bound, a slot
    /// built from the expression otherwise.
    Load(String),
    /// A value put into the lane row `row` (the row, then the expression): put as the value the expression makes when it is no
    /// wider than the wing's stack bound, built in a slot first otherwise.
    Put(String, String),
}

impl Slot {
    /// The line that declares the slot.
    #[must_use]
    pub fn line(&self) -> String {
        let (kind, init) = match &self.init {
            Init::None => ("none", String::new()),
            Init::Zero => ("zero", String::new()),
            Init::From(e) => ("from", e.clone()),
            Init::Var(e) => ("var", e.clone()),
            Init::Load(e) => ("load", e.clone()),
            Init::Put(row, e) => ("put", format!("{row}|{e}")),
        };
        format!(
            "{PREFIX}{}|{kind}|{}|{}|{}|{init}",
            if self.array { "array" } else { "object" },
            self.ty,
            self.name,
            self.count
        )
    }

    /// The slot a line declares, or none when it is another line.
    #[must_use]
    pub fn of_line(line: &str) -> Option<Slot> {
        let rest = line.trim_start().strip_prefix(PREFIX)?;
        let mut parts = rest.splitn(6, '|');
        let array = parts.next()? == "array";
        let kind = parts.next()?;
        let (ty, name, count, init) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        let init = match kind {
            "zero" => Init::Zero,
            "from" => Init::From(init.to_string()),
            "var" => Init::Var(init.to_string()),
            "load" => Init::Load(init.to_string()),
            "put" => {
                let (row, value) = init.split_once('|')?;
                Init::Put(row.to_string(), value.to_string())
            }
            _ => Init::None,
        };
        Some(Slot {
            array,
            ty: ty.to_string(),
            name: name.to_string(),
            count: count.to_string(),
            init,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: a line reads back as the slot it was written from, whatever its initialiser holds.
    #[test]
    fn a_slot_line_reads_back_as_its_slot() {
        for slot in [
            Slot {
                array: true,
                ty: "Real".into(),
                name: "hawk_on".into(),
                count: "hawk_tile".into(),
                init: Init::Zero,
            },
            Slot {
                array: false,
                ty: "aether::Item<Real, 9, 9>".into(),
                name: "t3".into(),
                count: "648".into(),
                init: Init::From("a || b".into()),
            },
        ] {
            assert_eq!(Slot::of_line(&format!("    {}", slot.line())), Some(slot));
        }
        assert_eq!(Slot::of_line("    Real x[4];"), None);
    }
}
