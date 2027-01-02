//! The scattered folds of the C text: the minimum, the maximum and the bit-or of a sample's value into one element of a plane.
//!
//! The element ends as the fold of its initial value and every value offered, the result of the library's atomic helpers
//! (`minAt`, `maxAt`, `orAt`) taken in sample order. A NaN absorbs in the minimum and the maximum, as in `np.minimum`.
use aether_contract::refuse::{nib, Refusal};
use aether_contract::types::Dtype;
use aether_writers::spell::integers::{integer_type, row, Text};

/// Whether an update's operation is one of the folds this module writes.
pub(super) fn is_fold(op: &str) -> bool {
    matches!(op, "min" | "max" | "or")
}

/// The C statement that folds `value`, already of the element type, into the element `place` of a plane of element `dtype`.
pub(super) fn statement(
    op: &str,
    place: &str,
    value: &str,
    dtype: &Dtype,
) -> Result<String, Refusal> {
    // a plane integer of any row folds as its own C type; an index integer is never a plane's element
    let plane = row(dtype.name())
        .filter(|r| r.plane)
        .and_then(|_| integer_type(Text::C, dtype.name()));
    let element = match (dtype, plane) {
        (Dtype::F64 | Dtype::F32, _) => "hawk_real_t".to_string(),
        (_, Some(element)) => element,
        (other, None) => {
            return Err(nib(format!(
                "a fold into a plane of element {}",
                other.name()
            )))
        }
    };
    let wins = match (op, element.as_str()) {
        ("or", "hawk_real_t") => return Err(nib("a bit-or into a plane of reals")),
        ("or", _) => return Ok(format!("{place} = {place} | {value};")),
        ("min", "hawk_real_t") => "(fold_v < fold_cur) || (fold_v != fold_v)",
        ("max", "hawk_real_t") => "(fold_v > fold_cur) || (fold_v != fold_v)",
        ("min", _) => "fold_v < fold_cur",
        _ => "fold_v > fold_cur",
    };
    Ok(format!(
        "{{ const {element} fold_v = {value}; const {element} fold_cur = {place}; {place} = ({wins}) ? fold_v : fold_cur; }}"
    ))
}
