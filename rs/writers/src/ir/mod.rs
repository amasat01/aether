//! The writers' side of the IR core's door: the refusal a door error stands for, the one policy the writers hold over a
//! raw field read, and the wing analyses the writers ask.
pub mod analysis;
pub mod kind;
pub mod runtime_names;

use aether_contract::names::{self, written_role, CompanionPart};
use aether_contract::refuse::{fault, from_status, Refusal};
use raptor_door::safe::{self, DoorError, Part, RxCtxPtr};

/// The refusal a door error stands for: a construct the core refuses is not written, a bad argument is a bad request,
/// anything else is a fault. The reason is the door's.
#[must_use]
pub fn refused(error: DoorError) -> Refusal {
    from_status(error.status, error.reason)
}

/// A text field as the writers spell it: the IR's text, except that the role of a written plane is its spelling role,
/// which tells a plane the runtime zeroes from one it does not. `None` when the field holds nothing.
///
/// # Errors
/// The door's refusal of the read.
pub fn spelled_text(ctx: RxCtxPtr, node: u32, name: &str) -> Result<Option<String>, Refusal> {
    let held = safe::field_text(ctx, node, name).map_err(refused)?;
    if name == "role" && held.as_deref() == Some("plane_out") {
        let zeroed = safe::zeroes_plane(ctx, node).map_err(refused)?;
        return Ok(Some(written_role(zeroed).into()));
    }
    Ok(held)
}

/// The companion pairs a door answer holds, read by the contract's check (`names::companion_pairs`) from the door's parts.
///
/// # Errors
/// The door's refusal of the read, or the contract's fault for a pair that is not two texts.
pub fn companion_pairs(
    answer: Result<Vec<(Part, Part)>, DoorError>,
) -> Result<Vec<(String, String)>, Refusal> {
    let part = |p: Part| match p {
        Part::Absent => CompanionPart::Absent,
        Part::Number(n) => CompanionPart::Number(n),
        Part::Text(t) => CompanionPart::Text(t),
    };
    let parts = answer.map_err(refused)?;
    names::companion_pairs(parts.into_iter().map(|(a, b)| (part(a), part(b))).collect())
}

/// The role a node is spelled with (`spelled_text` of its role), which every plane and sink holds.
///
/// # Errors
/// The door's refusal of the read, or a fault for a node without a role.
pub fn spelled_role(ctx: RxCtxPtr, node: u32) -> Result<String, Refusal> {
    spelled_text(ctx, node, "role")?.ok_or_else(|| fault(format!("node {node} has no role")))
}

#[cfg(test)]
mod status_tests {
    //! The contract's numbering of the door's statuses against the IR core's own.
    use aether_contract::refuse::{from_status, RefusalKind};
    use raptor_door::decl::{RX_BADARG, RX_REFUSED};

    /// Oracle: the IR core's declarations of its statuses: the contract, which names no raptor crate, reads the same numbers.
    #[test]
    fn the_contract_reads_the_ir_core_s_status_numbers() {
        assert_eq!(from_status(RX_REFUSED, "r").kind, RefusalKind::NotWritten);
        assert_eq!(from_status(RX_BADARG, "r").kind, RefusalKind::BadRequest);
    }
}
