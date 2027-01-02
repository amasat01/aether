//! The one spelling of each IR integer dtype, per text a writer emits.
//!
//! The width, the sign and the arithmetic of every integer dtype are the IR contract's: the writers ask its C door
//! `rx_integer` for the row of a dtype and derive the spelling from it, so no width is written here and two texts cannot
//! disagree on one. A unit has no integer of its own: every integer it holds is spelled from the dtype of its slot or node.

use std::ffi::{c_char, c_int, CString};

extern "C" {
    /// The IR contract's row of the integer dtype `dtype` (`raptor_integers.h`): 0 with `row` filled as bits, is_signed,
    /// is_plane; 1 for any other dtype name, a null name or a null row, with `row` untouched.
    fn rx_integer(dtype: *const c_char, row: *mut [u32; 3]) -> c_int;
}

/// The dtype of a counter a writer adds of its own over a range the IR states as an index (a lane of a warp or a group, a trip
/// of a sample loop, an element of a fixed extent): the IR's index integer, whose row gives its width.
pub const COUNTER: &str = "i32";

/// The dtype of a sample position and of a count the writer adds of its own across the samples of a run (the trips of every
/// sample one lane has run): the run door's positions are signed 64-bit, so no sum across samples can pass them.
pub const POSITION: &str = "i64";

/// The dtype of a counter the writer adds of its own over `0..=bound`, a bound the IR states (a loop's stated trip count, an
/// extent): `COUNTER` when its row holds the bound, else `POSITION`.
pub fn counter_for(bound: i64) -> &'static str {
    let holds =
        row(COUNTER).is_some_and(|r| i128::from(bound) < 1i128 << (r.bits - u32::from(r.signed)));
    if holds {
        COUNTER
    } else {
        POSITION
    }
}

/// The text a writer emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Text {
    /// The unit text of the host and device backends: C++ fixed-width types.
    Unit,
    /// The author text: C++ against the library's own integer names, the form the reader reads back.
    Author,
    /// The text of the embedded-C target: C99 fixed-width types.
    C,
}

/// One integer dtype as the contract states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// The width in bits: 32 or 64.
    pub bits: u32,
    /// Whether the values are signed (two's complement).
    pub signed: bool,
    /// Whether the dtype is a plane integer, which never mixes with another type without a cast; otherwise it is an index
    /// integer, which promotes by rank.
    pub plane: bool,
}

impl Row {
    /// Whether the dtype holds a count of samples: an unsigned plane integer, the unit's address type.
    pub fn counts(&self) -> bool {
        self.plane && !self.signed
    }
}

/// The contract's row of `dtype`; none when `dtype` is not an integer dtype.
pub fn row(dtype: &str) -> Option<Row> {
    let name = CString::new(dtype).ok()?;
    let mut fields = [0u32; 3];
    // SAFETY: `name` is NUL-terminated and lives across the call; `fields` is valid for the one write the door makes.
    let found = unsafe { rx_integer(name.as_ptr(), &mut fields) };
    (found == 0).then_some(Row {
        bits: fields[0],
        signed: fields[1] != 0,
        plane: fields[2] != 0,
    })
}

/// The spelling of the integer dtype `dtype` in `text`; none for a dtype that is not an integer, or one the text has no form
/// for (the author text holds only the 32-bit signed integers).
pub fn integer_type(text: Text, dtype: &str) -> Option<String> {
    let Row {
        bits,
        signed,
        plane,
    } = row(dtype)?;
    let unsigned = if signed { "" } else { "u" };
    match text {
        Text::Unit => Some(format!("std::{unsigned}int{bits}_t")),
        Text::C => Some(format!("{unsigned}int{bits}_t")),
        Text::Author => match (signed, bits, plane) {
            (true, 32, false) => Some("aether::Int".into()),
            (true, 32, true) => Some("aether::Int32".into()),
            _ => None,
        },
    }
}

/// The C spelling of the unsigned integer of the same bits as `dtype`, through which signed `+ - *` are written so that they
/// wrap with no undefined behaviour; none when `dtype` is not an integer.
pub fn unsigned_type(dtype: &str) -> Option<String> {
    row(dtype).map(|r| format!("uint{}_t", r.bits))
}

/// The bytes one element of the integer dtype `dtype` stores as; none when it is not an integer.
pub fn integer_bytes(dtype: &str) -> Option<i64> {
    row(dtype).map(|r| i64::from(r.bits / 8))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: the integer table of the contract (`core.json`, block `integers`) and the rule of each text: `{u}int{bits}_t`,
    /// with the `std::` prefix in the unit text, and the library's names for the 32-bit signed integers in the author text.
    #[test]
    fn each_text_spells_every_integer_dtype_from_its_row() {
        let table = [
            ("i32", "std::int32_t", "int32_t", Some("aether::Int"), 4),
            ("i64", "std::int64_t", "int64_t", None, 8),
            ("int32", "std::int32_t", "int32_t", Some("aether::Int32"), 4),
            ("uint32", "std::uint32_t", "uint32_t", None, 4),
        ];
        for (dtype, unit, c, author, bytes) in table {
            assert_eq!(
                integer_type(Text::Unit, dtype).as_deref(),
                Some(unit),
                "{dtype}"
            );
            assert_eq!(integer_type(Text::C, dtype).as_deref(), Some(c), "{dtype}");
            assert_eq!(
                integer_type(Text::Author, dtype).as_deref(),
                author,
                "{dtype}"
            );
            assert_eq!(integer_bytes(dtype), Some(bytes), "{dtype}");
        }
        for other in ["f64", "f32", "bool", "", "i16", "i32\0"] {
            assert_eq!(row(other), None, "{other:?}");
            assert_eq!(integer_type(Text::Unit, other), None, "{other:?}");
            assert_eq!(integer_bytes(other), None, "{other:?}");
        }
    }

    /// Oracle: the counter's row, 32 bits signed: 2147483647 is its greatest value and 2147483648 the first one past it.
    #[test]
    fn a_counter_past_the_range_of_the_index_integer_is_a_position() {
        assert_eq!(counter_for(0), COUNTER);
        assert_eq!(counter_for(2147483647), COUNTER);
        assert_eq!(counter_for(2147483648), POSITION);
        assert_eq!(counter_for(i64::MAX), POSITION);
    }
}
