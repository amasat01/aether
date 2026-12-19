//! What an arm states about itself: properties true by the arm's own code, each one a fact a second arm can share. A card
//! could only lie about them, so each arm crate holds its record as a constant.

/// The stated properties of one arm. The four truth values are independent facts the wire object names one by one, so no
/// state of them stands for another.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmFacts {
    /// The word of refusals ("... is not written on the host yet").
    pub name: &'static str,
    /// The `target` word of the facts JSON a rendered unit answers with.
    pub meta_word: &'static str,
    /// One sample per thread (device) rather than a loop over the samples.
    pub sample_per_thread: bool,
    /// The arm writes the banded scalar mode.
    pub writes_banded: bool,
    /// The arm writes a team per lane (warp form).
    pub writes_warp_form: bool,
    /// Each unit is a loadable module of its own and keeps its exports block.
    pub unit_image: bool,
}

impl ArmFacts {
    /// The record as one JSON object with the six members, in the order the fields are declared.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"name\":{},\"meta_word\":{},\"sample_per_thread\":{},\"writes_banded\":{},\"writes_warp_form\":{},\"unit_image\":{}}}",
            quoted(self.name),
            quoted(self.meta_word),
            self.sample_per_thread,
            self.writes_banded,
            self.writes_warp_form,
            self.unit_image
        )
    }
}

/// The text as a JSON string literal.
fn quoted(text: &str) -> String {
    crate::json::Json::Str(text.to_string()).to_text()
}

#[cfg(test)]
mod tests {
    //! The wire form of an arm's record.
    use super::ArmFacts;
    use crate::json::Contract;

    /// Oracle: the object written out by hand, read back by the crate's own reader member by member.
    #[test]
    fn an_arm_record_is_one_object_with_its_six_members() {
        let facts = ArmFacts {
            name: "host",
            meta_word: "host",
            sample_per_thread: false,
            writes_banded: true,
            writes_warp_form: false,
            unit_image: false,
        };
        assert_eq!(
            facts.to_json(),
            r#"{"name":"host","meta_word":"host","sample_per_thread":false,"writes_banded":true,"writes_warp_form":false,"unit_image":false}"#
        );
        let parsed = Contract::parse(&facts.to_json()).unwrap();
        assert_eq!(
            parsed.0.get("name").and_then(crate::json::Json::str),
            Some("host")
        );
    }
}
