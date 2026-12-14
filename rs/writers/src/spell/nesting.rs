//! How deep an expression a writer lets one line hold. A compiler reads parentheses by recursion, so a long chain written as one
//! nested expression exhausts its stack (clang failed at 2,100 levels) and breaks the limit a strict toolchain promises (C99 guarantees
//! 63). Every writer that chains an unbounded number of terms asks here whether the text it holds has grown to the limit of its
//! text, and if it has writes it to a local and goes on from the local's name: the expression stays in the order the IR states, it is
//! only cut into statements.

/// The deepest nesting of parentheses a C++ text holds on one line.
pub const MAX_NESTING: usize = 64;

/// The deepest nesting of parentheses a C text holds on one line: half of the 63 levels C99 guarantees, so the terms a chain adds
/// to a text at the limit stay inside it.
pub const MAX_NESTING_C: usize = 32;

/// The deepest nesting of parentheses in `text`.
pub fn nesting(text: &str) -> usize {
    let (mut depth, mut deepest) = (0usize, 0usize);
    for c in text.chars() {
        match c {
            '(' => {
                depth += 1;
                deepest = deepest.max(depth);
            }
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    deepest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: counted by hand.
    #[test]
    fn nesting_is_the_deepest_open_parenthesis() {
        assert_eq!(nesting("a + b"), 0);
        assert_eq!(nesting("(a + (b * c)) + (d)"), 2);
        assert_eq!(nesting("f(g(h(x)), y)"), 3);
    }
}
