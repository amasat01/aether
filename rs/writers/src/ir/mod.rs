//! The writers' side of the IR core's door: the refusal a door error stands for, the one policy the writers hold over a
//! raw field read, and the wing analyses the writers ask.
pub mod analysis;
pub mod kind;
pub mod runtime_names;

use aether_contract::names::{self, written_role, CompanionPart};
use aether_contract::refuse::{fault, from_status, Refusal};
use raptor_door::safe::{self, DoorError, Part, RxCtxPtr};

/// The texts the core lists under `name` (one text for a fact that is a single value), read through the door.
///
/// # Errors
/// The door's refusal when the core lists nothing under `name`.
pub fn core_names(ctx: RxCtxPtr, name: &str) -> Result<Vec<String>, Refusal> {
    use raptor_door::decl::{rx_const_names, RX_OK, RX_TRUNC};
    let text = std::ffi::CString::new(name)
        .map_err(|_| fault(format!("the name {name:?} holds a NUL")))?;
    let (mut len, mut count) = (0usize, 0usize);
    // SAFETY: the context is live, the name outlives the call, no buffer is given and `len` and `count` take one write each.
    let status = unsafe {
        rx_const_names(
            ctx.raw(),
            text.as_ptr(),
            std::ptr::null_mut(),
            0,
            &mut len,
            &mut count,
        )
    };
    if status != RX_TRUNC && status != RX_OK {
        return Err(refused(safe::failed(ctx, status)));
    }
    let mut buf = vec![0u8; len + 1];
    // SAFETY: as above, `buf` is valid for `len + 1` bytes.
    let status = unsafe {
        rx_const_names(
            ctx.raw(),
            text.as_ptr(),
            buf.as_mut_ptr().cast(),
            len + 1,
            &mut len,
            &mut count,
        )
    };
    if status != RX_OK {
        return Err(refused(safe::failed(ctx, status)));
    }
    buf.truncate(len);
    let texts =
        String::from_utf8(buf).map_err(|_| fault(format!("the core's {name} is not UTF-8")))?;
    Ok(texts.split_terminator('\0').map(String::from).collect())
}

/// The elements of the largest matrix that stays in the thread, the core's `held.THREAD_ELEMENTS_MAX`: the held plan places every
/// matrix of more elements, and the writer holds nothing of more on a thread's stack.
///
/// # Errors
/// The door's refusal, or a fact that is not one count.
pub fn thread_elements_max(ctx: RxCtxPtr) -> Result<usize, Refusal> {
    let name = "held.THREAD_ELEMENTS_MAX";
    match core_names(ctx, name)?.as_slice() {
        [count] => count
            .parse()
            .map_err(|_| fault(format!("the core's {name} is {count:?}, not a count"))),
        other => Err(fault(format!(
            "the core's {name} is {} texts, not one count",
            other.len()
        ))),
    }
}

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
