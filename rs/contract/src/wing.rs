//! What a wing states about itself: properties true by the wing's own code, each one a fact a second wing can share. A card
//! could only lie about them, so each wing crate holds its record as a constant, and the lowering reads it back from the door's
//! answer with `WingFacts::from_json`.
use crate::json::Contract;
use crate::refuse::Refusal;
use crate::wire::{fields, Wire};
use std::borrow::Cow;

/// The facts of the emulated precision a consumer may branch on, true of every unit aether writes in it: the widths of what
/// planes store and how sums are carried and routed. No member names how the precision is emulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Emulated {
    /// The bytes of one emulated real as a plane stores it (`aether::emulated::cell_bytes`).
    pub cell_bytes: u32,
    /// The bytes of one partial sum as a scratch plane stores it (`aether::emulated::partial_bytes`).
    pub partial_bytes: u32,
    /// A partial carries its own compensation, so no residual plane goes beside it (`aether::emulated::partial_compensated`).
    pub partial_compensated: bool,
    /// A sum in the precision takes the ordered route: its partials are joined in a fixed order.
    pub sums_ordered: bool,
}

/// The emulated precision aether writes. The widths and the compensation are the facade header's; a writers test compiles the
/// header and holds every wing's record to it.
pub const EMULATED: Emulated = Emulated {
    cell_bytes: 8,
    partial_bytes: 16,
    partial_compensated: true,
    sums_ordered: true,
};

/// The stated properties of one wing. The truth values are independent facts the wire object names one by one, so no
/// state of them stands for another. The words are borrowed in a wing's constant and owned when read from the wire.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WingFacts {
    /// The word of refusals ("... is not written on the host yet").
    pub name: Cow<'static, str>,
    /// The `target` word of the facts JSON a rendered unit answers with.
    pub meta_word: Cow<'static, str>,
    /// One sample per thread (device) rather than a loop over the samples.
    pub sample_per_thread: bool,
    /// The wing writes units in the emulated precision.
    pub writes_emulated: bool,
    /// The facts of the emulated precision, written as members of the record beside `writes_emulated`.
    pub emulated: Emulated,
    /// The wing writes a team per lane (warp form).
    pub writes_warp_form: bool,
    /// The most lanes one thread of a thread box may serve in the text this wing writes; a box of fewer than two lanes is no
    /// box, and a wing that writes no box states 0. A card's box entry beyond this number is a card the wing cannot honour.
    pub box_lanes_max: i64,
    /// The elements up to which a value the thread keeps is written flat, one statement per element, whatever the rolling
    /// threshold of the build says; 0 when the wing writes such values by the threshold alone.
    pub flat_loop_elements: i64,
    /// Each unit is a loadable module of its own and keeps its exports block.
    pub unit_image: bool,
    /// The include lines every unit the wing writes starts with, as the unit's text carries them.
    pub unit_includes: Cow<'static, str>,
    /// The most bytes one value of a function the wing writes may keep on the thread's stack: a wider value is built in the
    /// thread's scratch, and every value that stays is checked against this number by the compiler. 0: the wing keeps no such
    /// rule and its text states no check.
    pub stack_value_bytes: i64,
}

impl WingFacts {
    /// The record as one JSON object with the thirteen members, in the order the fields are declared (`emulated` as its four).
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"name\":{},\"meta_word\":{},\"sample_per_thread\":{},\"writes_emulated\":{},\"cell_bytes\":{},\"partial_bytes\":{},\"partial_compensated\":{},\"sums_ordered\":{},\"writes_warp_form\":{},\"box_lanes_max\":{},\"flat_loop_elements\":{},\"unit_image\":{},\"unit_includes\":{},\"stack_value_bytes\":{}}}",
            quoted(&self.name),
            quoted(&self.meta_word),
            self.sample_per_thread,
            self.writes_emulated,
            self.emulated.cell_bytes,
            self.emulated.partial_bytes,
            self.emulated.partial_compensated,
            self.emulated.sums_ordered,
            self.writes_warp_form,
            self.box_lanes_max,
            self.flat_loop_elements,
            self.unit_image,
            quoted(&self.unit_includes),
            self.stack_value_bytes
        )
    }
}

impl WingFacts {
    /// The record the JSON text `text` states: one object of exactly the thirteen members `to_json` writes.
    ///
    /// # Errors
    /// Text that is not one JSON object, a member that is missing or of the wrong kind, and a member the record does not hold
    /// are refused by name.
    pub fn from_json(text: &str) -> Result<WingFacts, Refusal> {
        let parsed = Contract::parse(text)?;
        let mut f = fields(&parsed.0, "wing facts")?;
        let facts = WingFacts {
            name: Cow::Owned(String::get(&mut f, "name")?),
            meta_word: Cow::Owned(String::get(&mut f, "meta_word")?),
            sample_per_thread: bool::get(&mut f, "sample_per_thread")?,
            writes_emulated: bool::get(&mut f, "writes_emulated")?,
            emulated: Emulated {
                cell_bytes: u32::get(&mut f, "cell_bytes")?,
                partial_bytes: u32::get(&mut f, "partial_bytes")?,
                partial_compensated: bool::get(&mut f, "partial_compensated")?,
                sums_ordered: bool::get(&mut f, "sums_ordered")?,
            },
            writes_warp_form: bool::get(&mut f, "writes_warp_form")?,
            box_lanes_max: i64::get(&mut f, "box_lanes_max")?,
            flat_loop_elements: i64::get(&mut f, "flat_loop_elements")?,
            unit_image: bool::get(&mut f, "unit_image")?,
            unit_includes: Cow::Owned(String::get(&mut f, "unit_includes")?),
            stack_value_bytes: i64::get(&mut f, "stack_value_bytes")?,
        };
        f.done()?;
        Ok(facts)
    }
}

/// The text as a JSON string literal.
fn quoted(text: &str) -> String {
    crate::json::Json::Str(text.to_string()).to_text()
}

#[cfg(test)]
mod tests {
    //! The wire form of a wing's record.
    use super::{WingFacts, EMULATED};
    use crate::refuse::unknown;
    use std::borrow::Cow;

    /// Oracle: the object written out by hand, read back by the crate's own reader member by member.
    #[test]
    fn a_wing_record_is_one_object_with_its_twelve_members() {
        let facts = WingFacts {
            name: Cow::Borrowed("host"),
            meta_word: Cow::Borrowed("host"),
            sample_per_thread: false,
            writes_emulated: true,
            emulated: EMULATED,
            writes_warp_form: false,
            box_lanes_max: 16,
            flat_loop_elements: 64,
            unit_image: false,
            unit_includes: Cow::Borrowed("#include <a.h>\n#include \"b.h\"\n"),
            stack_value_bytes: 256,
        };
        assert_eq!(
            facts.to_json(),
            r##"{"name":"host","meta_word":"host","sample_per_thread":false,"writes_emulated":true,"cell_bytes":8,"partial_bytes":16,"partial_compensated":true,"sums_ordered":true,"writes_warp_form":false,"box_lanes_max":16,"flat_loop_elements":64,"unit_image":false,"unit_includes":"#include <a.h>\n#include \"b.h\"\n","stack_value_bytes":256}"##
        );
        assert_eq!(WingFacts::from_json(&facts.to_json()), Ok(facts));
    }

    /// Oracle: the reader's refusals name the member: one the record does not hold, one that is missing, one of the wrong kind.
    #[test]
    fn a_wing_record_with_an_unknown_a_missing_or_a_mistyped_member_is_refused_by_name() {
        let good = r#"{"name":"c","meta_word":"host","sample_per_thread":false,"writes_emulated":false,"cell_bytes":8,"partial_bytes":16,"partial_compensated":true,"sums_ordered":true,"writes_warp_form":false,"box_lanes_max":0,"flat_loop_elements":0,"unit_image":true,"unit_includes":"","stack_value_bytes":0}"#;
        assert!(WingFacts::from_json(good).is_ok());
        let extra = good.replacen('{', r#"{"lanes":4,"#, 1);
        assert_eq!(
            WingFacts::from_json(&extra),
            Err(unknown("contract key lanes"))
        );
        let missing = good.replacen(r#""unit_image":true"#, r#""unit_imag":true"#, 1);
        assert_eq!(
            WingFacts::from_json(&missing),
            Err(unknown("contract key unit_image missing in wing facts"))
        );
        let mistyped = good.replacen(r#""writes_emulated":false"#, r#""writes_emulated":0"#, 1);
        assert_eq!(
            WingFacts::from_json(&mistyped),
            Err(unknown("contract key writes_emulated: not a flag"))
        );
        // each of the precision's five facts is a member of its own: a record without it is refused naming it
        for (member, value) in [
            ("writes_emulated", "false"),
            ("cell_bytes", "8"),
            ("partial_bytes", "16"),
            ("partial_compensated", "true"),
            ("sums_ordered", "true"),
        ] {
            let without = good.replacen(&format!(r#""{member}":{value},"#), "", 1);
            assert_eq!(
                WingFacts::from_json(&without),
                Err(unknown(format!(
                    "contract key {member} missing in wing facts"
                ))),
                "{member}"
            );
        }
        assert!(WingFacts::from_json("[]").is_err());
    }
}
