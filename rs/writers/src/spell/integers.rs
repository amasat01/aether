//! The one description of each IR integer type, per text a writer emits.
//!
//! The IR has four integer dtypes. `i32` and `i64` are the index integer of a kernel: the unit's `Int`, which the wire binds as a
//! 64-bit value (a unit that narrows it, see `unit::narrows_int`, has no integer slot of the wide kind and so no integer value
//! of its own). `int32` and `uint32` are the narrow planes: exactly 32 bits, wrapping. Every writer of a text asks this table for the
//! spelling and the size of a dtype; none keeps a list of its own.
//!
//! The author text is written against the library's `aether::Int`, whose width the library states (`int` in a native build, the
//! traced integer under tracing): the author writer cannot widen it, so the table spells the library's name there and the width of
//! a key above 2^31 is the library's.

/// The text a writer emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Text {
    /// The unit text of the host and device backends: C++ over the unit's `Int` alias.
    Unit,
    /// The author text: C++ against the library's own integer names, the form the reader reads back.
    Author,
    /// The text of the embedded-C target: C99 fixed-width types.
    C,
}

/// The spelling of the index integer `dtype` (`i32`, `i64`) in `text`; none for any other dtype or one the text does not hold.
pub fn index_type(text: Text, dtype: &str) -> Option<&'static str> {
    match (text, dtype) {
        (Text::Unit, "i32" | "i64") => Some("Int"),
        (Text::Author, "i32") => Some("aether::Int"),
        (Text::C, "i32" | "i64") => Some("int64_t"),
        _ => None,
    }
}

/// The spelling of the narrow plane dtype `dtype` (`int32`, `uint32`) in `text`; none for any other dtype or one the text does not
/// hold.
pub fn plane_type(text: Text, dtype: &str) -> Option<&'static str> {
    match (text, dtype) {
        (Text::Unit, "int32") => Some("std::int32_t"),
        (Text::Unit, "uint32") => Some("std::uint32_t"),
        (Text::Author, "int32") => Some("aether::Int32"),
        (Text::C, "int32") => Some("int32_t"),
        (Text::C, "uint32") => Some("uint32_t"),
        _ => None,
    }
}

/// The spelling of the integer dtype `dtype` in `text`, an index integer or a narrow plane.
pub fn integer_type(text: Text, dtype: &str) -> Option<&'static str> {
    index_type(text, dtype).or_else(|| plane_type(text, dtype))
}

/// The bytes one element of the integer dtype `dtype` stores as in the unit text; none when it is not an integer.
pub fn integer_bytes(dtype: &str) -> Option<i64> {
    match dtype {
        "i32" | "i64" => Some(8),
        "int32" | "uint32" => Some(4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `i32` and `i64` are one type in a text, the narrow planes are 32 bits, and a text spells a dtype it does not hold as none.
    #[test]
    fn each_text_spells_one_type_per_dtype() {
        for text in [Text::Unit, Text::C] {
            assert_eq!(integer_type(text, "i32"), integer_type(text, "i64"));
        }
        assert_eq!(integer_type(Text::C, "i32"), Some("int64_t"));
        assert_eq!(integer_type(Text::Unit, "i32"), Some("Int"));
        assert_eq!(integer_type(Text::Unit, "uint32"), Some("std::uint32_t"));
        assert_eq!(integer_type(Text::Author, "uint32"), None);
        assert_eq!(integer_type(Text::Unit, "f64"), None);
        assert_eq!(integer_bytes("i32"), Some(8));
        assert_eq!(integer_bytes("uint32"), Some(4));
    }
}
