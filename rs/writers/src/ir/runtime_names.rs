//! What the host runtime and the emitted text fix, which the wing analyses must not know: the C++
//! type names of an argument slot and the spelling of the branch-mix plane's name.
/// The name of the branch-mix plane of the dispatch of that name.
pub fn mix_plane(dispatch_name: &str) -> String {
    format!("{dispatch_name}_mix")
}
