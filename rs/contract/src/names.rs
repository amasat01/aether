//! The names a unit's slots and planes are bound under, and how a slot crosses the launch boundary. The writers spell them
//! into the text and the lowering reads them to name the slots the runtime makes, so one definition serves both.
use crate::refuse::{bad, fault, nib, Refusal};

/// The role of a written plane the runtime leaves as it is: the IR role `plane_out` for a plane a store writes.
pub const KEPT_PLANE: &str = "plane_out";

/// The most trips of a loop the host compiler fully unrolls: the writers and the lowering read the host's interchanged loops
/// under it.
pub const UNROLL_LIMIT: i64 = 16;

/// The name of the lookup plane a finishing unit counts its finished samples in.
pub const FINISHED_PLANE: &str = "finished_count";

/// The role of a written plane the runtime zeroes before the run: an accumulate target, which names its prefix
/// apart from the planes a store writes.
pub const ZEROED_PLANE: &str = "plane_out+zeroed";

/// The role of a written plane by whether the runtime zeroes it.
#[must_use]
pub fn written_role(zeroed: bool) -> &'static str {
    if zeroed {
        ZEROED_PLANE
    } else {
        KEPT_PLANE
    }
}

/// The prefix of the names a role's slots are bound under, none for a role that has no binding. A plane read per sample is
/// named by the rank of its value: scalar, vector, matrix, or a general plane.
#[must_use]
pub fn ident_prefix(role: &str, rank: usize) -> Option<&'static str> {
    Some(match role {
        "mutable" => "mut",
        "out" => "out",
        KEPT_PLANE => "wout",
        ZEROED_PLANE => "aout",
        "plane_in" => match rank {
            0 => "psc",
            1 => "vin",
            2 => "mtx",
            _ => "pin",
        },
        "wide_in" => "win",
        "lookup" => "lut",
        "terminated" => "trm",
        "uniform" => "uni",
        "nsamples" => "nsm",
        "extent" => "ext",
        _ => return None,
    })
}

/// The C++ name a slot of `role`, value rank `rank` and `name` is bound under.
///
/// # Errors
/// A role that has no binding is refused by name.
pub fn binding_name(role: &str, rank: usize, name: &str) -> Result<String, Refusal> {
    ident_prefix(role, rank)
        .map(|p| format!("{p}_{name}"))
        .ok_or_else(|| nib(format!("slot role {role}")))
}

/// The name of the slot that carries the runtime extent of one axis of a plane.
#[must_use]
pub fn extent_name(plane: &str, label: &str) -> String {
    format!("{plane}_{label}")
}

/// The name of the slot the runtime makes for the scratch plane `name` when the plane is held outside the unit's text.
#[must_use]
pub fn scratch_slot(name: &str) -> String {
    format!("group_scratch_{name}")
}

/// The name of the slot the runtime makes for the order of the lanes of a launch by their keys, for a group by key: the lane at
/// each place of the stable sort of the lanes by key (32-bit whole numbers).
#[must_use]
pub fn key_order_slot() -> String {
    "group_key_order".to_string()
}

/// The name of the slot the runtime makes for the first place of each key's run in the order, for a group by key: one more place
/// than the group has keys, the last being the number of lanes (32-bit whole numbers).
#[must_use]
pub fn key_starts_slot() -> String {
    "group_key_starts".to_string()
}

/// The array that holds the operand of the group-wide reduce or scan node `node`, one element per lane of the group. The name is
/// also the one of the work entry the unit's group record states for the array.
#[must_use]
pub fn work_array(node: u32) -> String {
    format!("hawk_work_{node}")
}

/// The roles whose slot is always the scalar handle, whatever its plane.
const HANDLE_ONLY: [&str; 5] = ["lookup", "terminated", "wide_in", KEPT_PLANE, ZEROED_PLANE];

/// The handle-only roles whose plane may hold values of any rank, the view's call form taking the components ahead of the axes.
const RANK_FREE: [&str; 3] = ["lookup", KEPT_PLANE, ZEROED_PLANE];

/// How a slot of the role crosses the launch boundary: the runtime's `GRefMirror` for a plane
/// read by reference, its `ScalarHandle`, or `value` for a by-value argument.
///
/// # Errors
/// A role that is a handle only but carries a plane of a rank, or an unknown role, is refused.
pub fn mirror_of(role: &str, rank: usize) -> Result<&'static str, Refusal> {
    if role == "mutable" || role == "plane_in" {
        return Ok(if rank > 0 {
            "GRefMirror"
        } else {
            "ScalarHandle"
        });
    }
    // a lookup plane and a written plane hold values of any rank and are addressed through their axes: their handle is rank-free
    if HANDLE_ONLY.contains(&role) && !RANK_FREE.contains(&role) && rank > 0 {
        return Err(bad(format!(
            "role {role:?} carries a rank-{rank} plane, but the map pins it to the scalar handle"
        )));
    }
    match role {
        "out" => Ok("GRefMirror"),
        "uniform" | "nsamples" | "extent" => Ok("value"),
        _ if HANDLE_ONLY.contains(&role) => Ok("ScalarHandle"),
        _ => Err(bad(format!("unknown role {role:?}"))),
    }
}

/// One part of a companion pair as the IR's door answers it: absent, a whole number or a text. A pair names its planes, so
/// only a text is a part a pair may hold; the other kinds are the door's and are refused by `companion_pairs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionPart {
    /// The part is absent.
    Absent,
    /// A whole number.
    Number(i64),
    /// A text: the name of a plane.
    Text(String),
}

/// The companion pairs `parts` holds, as (the correction plane, the plane it corrects), in their order.
///
/// # Errors
/// A fault naming the pair (by its position) and the part that is not a text.
pub fn companion_pairs(
    parts: Vec<(CompanionPart, CompanionPart)>,
) -> Result<Vec<(String, String)>, Refusal> {
    parts
        .into_iter()
        .enumerate()
        .map(|(k, pair)| match pair {
            (CompanionPart::Text(correction), CompanionPart::Text(corrected)) => {
                Ok((correction, corrected))
            }
            (CompanionPart::Text(_), _) => Err(fault(format!(
                "companion pair {k}: the plane it corrects is not a text"
            ))),
            _ => Err(fault(format!(
                "companion pair {k}: the correction plane is not a text"
            ))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    //! The names and the launch-boundary shape of a slot by its role and rank.
    use super::*;

    /// Oracle: the pairs as written: each pair of two texts is (correction plane, plane it corrects), in order; a pair with
    /// a part that is not a text is refused as a fault naming the pair and the part.
    #[test]
    fn companion_pairs_of_two_texts_are_read_and_any_other_part_is_refused_by_name() {
        let text = |t: &str| CompanionPart::Text(t.into());
        assert_eq!(
            companion_pairs(vec![(text("s_c"), text("s")), (text("t_c"), text("t"))]),
            Ok(vec![("s_c".into(), "s".into()), ("t_c".into(), "t".into())])
        );
        assert_eq!(companion_pairs(vec![]), Ok(vec![]));
        assert_eq!(
            companion_pairs(vec![
                (text("s_c"), text("s")),
                (CompanionPart::Absent, text("t"))
            ]),
            Err(crate::refuse::fault(
                "companion pair 1: the correction plane is not a text"
            ))
        );
        assert_eq!(
            companion_pairs(vec![(text("s_c"), CompanionPart::Number(3))]),
            Err(crate::refuse::fault(
                "companion pair 0: the plane it corrects is not a text"
            ))
        );
    }

    /// Oracle: the table above, read by hand: a role pinned to the scalar handle refuses a plane of a rank (a plane needs the larger
    /// mirror, which that role has no packing for) and takes a rank-0 slot; a role read by reference takes any rank.
    #[test]
    fn a_ranked_plane_in_a_handle_only_role_is_refused_and_its_neighbours_are_not() {
        for role in ["terminated", "wide_in"] {
            let why = mirror_of(role, 1).unwrap_err();
            assert_eq!(
                why.reason,
                format!("role {role:?} carries a rank-1 plane, but the map pins it to the scalar handle")
            );
            assert_eq!(mirror_of(role, 0).unwrap(), "ScalarHandle", "{role}");
        }
        for role in ["lookup", KEPT_PLANE, ZEROED_PLANE] {
            assert_eq!(mirror_of(role, 3).unwrap(), "ScalarHandle", "{role}");
        }
        assert_eq!(mirror_of("plane_in", 1).unwrap(), "GRefMirror");
        assert_eq!(mirror_of("plane_in", 3).unwrap(), "GRefMirror");
        assert_eq!(mirror_of("plane_in", 0).unwrap(), "ScalarHandle");
        assert_eq!(mirror_of("mutable", 2).unwrap(), "GRefMirror");
        assert_eq!(mirror_of("mutable", 0).unwrap(), "ScalarHandle");
    }

    /// Oracle: the prefixes listed by hand; a role with no binding is refused by the role's name.
    #[test]
    fn a_binding_is_its_roles_prefix_and_the_slots_name_and_an_unbound_role_is_refused() {
        assert_eq!(binding_name("plane_in", 2, "a").unwrap(), "mtx_a");
        assert_eq!(binding_name(KEPT_PLANE, 0, "s").unwrap(), "wout_s");
        assert_eq!(binding_name(written_role(true), 0, "s").unwrap(), "aout_s");
        let why = binding_name("sideways", 0, "s").unwrap_err();
        assert_eq!(why.reason, "not in this build: slot role sideways");
    }

    /// Oracle: the names the runtime and the unit text agree on, written out by hand.
    #[test]
    fn the_runtime_slots_and_the_work_arrays_are_named_as_the_text_reads_them() {
        assert_eq!(extent_name("p", "i"), "p_i");
        assert_eq!(scratch_slot("t"), "group_scratch_t");
        assert_eq!(key_order_slot(), "group_key_order");
        assert_eq!(key_starts_slot(), "group_key_starts");
        assert_eq!(work_array(7), "hawk_work_7");
    }
}
