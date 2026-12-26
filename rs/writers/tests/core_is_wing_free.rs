//! The core is wing-free: no source of the writer core spells a word only one wing's target means, or names a wing's writer.
//! The words are those of the writer door's specification; an identifier is matched as a whole word, so a longer name that
//! only contains one (a `CompensatedTarget`) is not a hit, nor is the language's own `Deref::Target` (`type Target = ..`).
// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

use std::path::{Path, PathBuf};

/// Words a target's compiler alone reads; matched anywhere in a line.
const TARGET_WORDS: [&str; 6] = [
    "__device__",
    "__shared__",
    "__shfl",
    "__global__",
    "blockIdx",
    "threadIdx",
];

/// Names of a per-wing choice or writer; matched as whole identifiers.
const WING_NAMES: [&str; 4] = ["Target", "host_render", "cuda_render", "c_render"];

/// Every Rust source under `dir`.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a source folder") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Whether `name` stands in `line` as a whole identifier.
fn names(line: &str, name: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.match_indices(name).any(|(at, _)| {
        let before = line[..at].chars().next_back();
        let after = line[at + name.len()..].chars().next();
        !before.is_some_and(ident) && !after.is_some_and(ident)
    })
}

#[test]
fn the_core_is_wing_free() {
    let mut files = vec![];
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    assert!(files.len() > 10, "the core's sources were not found");
    let mut hits = vec![];
    for file in &files {
        let text = std::fs::read_to_string(file).expect("a source");
        for (n, line) in text.lines().enumerate() {
            let words = TARGET_WORDS.iter().filter(|w| line.contains(*w));
            let deref = line.trim_start().starts_with("type Target = ");
            let idents = WING_NAMES.iter().filter(|w| !deref && names(line, w));
            for word in words.chain(idents) {
                hits.push(format!("{}:{}: {word}", file.display(), n + 1));
            }
        }
    }
    assert!(hits.is_empty(), "{}", hits.join("\n"));
}

/// Oracle: the word rule by hand on three lines.
#[test]
fn a_name_is_matched_only_as_a_whole_identifier() {
    assert!(names("let t: Target = x;", "Target"));
    assert!(!names("CompensatedTarget", "Target"));
    assert!(!names("Targets", "Target"));
}
