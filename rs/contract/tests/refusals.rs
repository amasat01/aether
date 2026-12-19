//! The refusals every writer answers with: each kind and the text it gives.
use aether_contract::refuse::{bad, fault, nib, not_written, unknown, RefusalKind};

/// Oracle: the texts written out by hand from the documented forms of each constructor.
#[test]
fn each_refusal_kind_gives_its_documented_text() {
    let cases = [
        (
            nib("a loop"),
            RefusalKind::NotWritten,
            "not in this build: a loop",
        ),
        (
            not_written("not on the host yet"),
            RefusalKind::NotWritten,
            "not on the host yet",
        ),
        (
            unknown("slot role x"),
            RefusalKind::BadRequest,
            "not in this build: slot role x",
        ),
        (
            bad("a member is missing"),
            RefusalKind::BadRequest,
            "a member is missing",
        ),
        (
            fault("the walk has no root"),
            RefusalKind::Fault,
            "the walk has no root",
        ),
    ];
    for (refusal, kind, reason) in cases {
        assert_eq!(refusal.kind, kind, "{reason}");
        assert_eq!(refusal.reason, reason);
        assert_eq!(refusal.to_string(), reason, "the display is the reason");
    }
}

/// Oracle: a text that is not a unit record is a malformed request, never a fault and never a default unit.
#[test]
fn text_that_is_not_a_unit_record_is_a_malformed_request() {
    for text in ["", "null", "[]", "{}", "{\"v\":1}", "{\"v\":1,\"v\":1}"] {
        let why = aether_contract::types::Unit::from_json(text).unwrap_err();
        assert_eq!(
            why.kind,
            RefusalKind::BadRequest,
            "{text:?}: {}",
            why.reason
        );
    }
}
