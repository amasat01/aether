//! What a wing states about itself: properties true by the wing's own code, each one a fact a second wing can share. A card
//! could only lie about them, so each wing crate holds its record as a constant, and the lowering reads it back from the door's
//! answer with `WingFacts::from_json`.
use crate::json::Contract;
use crate::refuse::Refusal;
use crate::wire::{fields, Wire};
use std::borrow::Cow;

/// The stated properties of one wing. The four truth values are independent facts the wire object names one by one, so no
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
    /// The wing writes the banded scalar mode.
    pub writes_banded: bool,
    /// The wing writes a team per lane (warp form).
    pub writes_warp_form: bool,
    /// Each unit is a loadable module of its own and keeps its exports block.
    pub unit_image: bool,
    /// The include lines every unit the wing writes starts with, as the unit's text carries them.
    pub unit_includes: Cow<'static, str>,
}

impl WingFacts {
    /// The record as one JSON object with the seven members, in the order the fields are declared.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"name\":{},\"meta_word\":{},\"sample_per_thread\":{},\"writes_banded\":{},\"writes_warp_form\":{},\"unit_image\":{},\"unit_includes\":{}}}",
            quoted(&self.name),
            quoted(&self.meta_word),
            self.sample_per_thread,
            self.writes_banded,
            self.writes_warp_form,
            self.unit_image,
            quoted(&self.unit_includes)
        )
    }
}

impl WingFacts {
    /// The record the JSON text `text` states: one object of exactly the seven members `to_json` writes.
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
            writes_banded: bool::get(&mut f, "writes_banded")?,
            writes_warp_form: bool::get(&mut f, "writes_warp_form")?,
            unit_image: bool::get(&mut f, "unit_image")?,
            unit_includes: Cow::Owned(String::get(&mut f, "unit_includes")?),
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
    use super::WingFacts;
    use crate::refuse::unknown;
    use std::borrow::Cow;

    /// Oracle: the object written out by hand, read back by the crate's own reader member by member.
    #[test]
    fn a_wing_record_is_one_object_with_its_seven_members() {
        let facts = WingFacts {
            name: Cow::Borrowed("host"),
            meta_word: Cow::Borrowed("host"),
            sample_per_thread: false,
            writes_banded: true,
            writes_warp_form: false,
            unit_image: false,
            unit_includes: Cow::Borrowed("#include <a.h>\n#include \"b.h\"\n"),
        };
        assert_eq!(
            facts.to_json(),
            r##"{"name":"host","meta_word":"host","sample_per_thread":false,"writes_banded":true,"writes_warp_form":false,"unit_image":false,"unit_includes":"#include <a.h>\n#include \"b.h\"\n"}"##
        );
        assert_eq!(WingFacts::from_json(&facts.to_json()), Ok(facts));
    }

    /// Oracle: the reader's refusals name the member: one the record does not hold, one that is missing, one of the wrong kind.
    #[test]
    fn a_wing_record_with_an_unknown_a_missing_or_a_mistyped_member_is_refused_by_name() {
        let good = r#"{"name":"c","meta_word":"host","sample_per_thread":false,"writes_banded":false,"writes_warp_form":false,"unit_image":true,"unit_includes":""}"#;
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
        let mistyped = good.replacen(r#""writes_banded":false"#, r#""writes_banded":0"#, 1);
        assert_eq!(
            WingFacts::from_json(&mistyped),
            Err(unknown("contract key writes_banded: not a flag"))
        );
        assert!(WingFacts::from_json("[]").is_err());
    }
}
