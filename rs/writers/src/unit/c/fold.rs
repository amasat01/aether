//! The scattered folds of the C text: the minimum, the maximum and the bit-or of a sample's value into one element of a plane.
//!
//! The element ends as the fold of its initial value and every value offered, the result of the library's atomic helpers
//! (`minAt`, `maxAt`, `orAt`) taken in sample order. A NaN absorbs in the minimum and the maximum, as in `np.minimum`.
use crate::contract::types::Dtype;
use crate::refuse::{nib, Refusal};

/// Whether an update's operation is one of the folds this module writes.
pub(super) fn is_fold(op: &str) -> bool {
    matches!(op, "min" | "max" | "or")
}

/// The C statement that folds `value` (a real) into the element `place` of a plane of element `dtype`. An integer element takes
/// the value the real holds, wrapped to the element's 32 bits.
pub(super) fn statement(
    op: &str,
    place: &str,
    value: &str,
    dtype: Dtype,
) -> Result<String, Refusal> {
    let element = match dtype {
        Dtype::F64 | Dtype::F32 => "hawk_real_t",
        Dtype::Int32 => "int32_t",
        Dtype::Uint32 => "uint32_t",
        other => {
            return Err(nib(format!(
                "a fold into a plane of element {}",
                other.name()
            )))
        }
    };
    let offered = if element == "hawk_real_t" {
        value.to_string()
    } else {
        format!("({element})((uint32_t)((int64_t){value}))")
    };
    let wins = match (op, element) {
        ("or", "hawk_real_t") => return Err(nib("a bit-or into a plane of reals")),
        ("or", _) => return Ok(format!("{place} = {place} | {offered};")),
        ("min", "hawk_real_t") => "(fold_v < fold_cur) || (fold_v != fold_v)",
        ("max", "hawk_real_t") => "(fold_v > fold_cur) || (fold_v != fold_v)",
        ("min", _) => "fold_v < fold_cur",
        _ => "fold_v > fold_cur",
    };
    Ok(format!(
        "{{ const {element} fold_v = {offered}; const {element} fold_cur = {place}; {place} = ({wins}) ? fold_v : fold_cur; }}"
    ))
}
