//! One word for one of the N independent inputs: the order and scope words the IR states are read whole, the retired word for
//! the sample order is met nowhere but where it is refused, and the retired C++ tag stops a build naming the new one.
//!
//! The order words are read from the IR's own table (`raptor_ir::consts`), not from a list written here, so a reader left with a
//! word the IR no longer states fails here. The C++ row needs `CXX` and `RAPTOR_IR` (as `integers.rs`).
//!
//! The static rows read every file of `rs/`, the headers under `aether/` and the host files under `tests/`, but the device
//! compiler's own files (`DEVICE_ONLY`): an identifier that holds the old word is on `slot_names.txt` with its class, a phrase
//! that names a sample by the old word is met nowhere, and a bare use of the old word as a code identifier is in a file on
//! `slot_files.txt`.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_wings as _;

use aether_contract::types::{Dtype, Role};
use aether_writers::kind::{GroupOrder, UpdateOrder};
use aether_writers::unit::wing::render_with;
use common::{context, fixture, leaf, make, slot};
use std::path::{Path, PathBuf};
use writer_host::Host;

// this binary uses only the fixture helpers of the module
#[allow(dead_code)]
mod common;

/// The aether tree, from this crate's folder.
fn aether_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The words of the list `name` among the IR's constants.
fn core_words(name: &str) -> Vec<String> {
    let words =
        raptor_ir::consts::names(name).unwrap_or_else(|| panic!("the IR states no list {name}"));
    words.into_iter().map(str::to_string).collect()
}

/// Oracle: the IR's table. Every update order it states is read, each to an order of its own, and the order of the samples is
/// one of them.
#[test]
fn every_update_order_the_ir_states_is_read_to_an_order_of_its_own() {
    let words = core_words("UPDATE_ORDERS");
    let orders: Vec<UpdateOrder> = words
        .iter()
        .map(|w| UpdateOrder::read(w).unwrap_or_else(|why| panic!("{w}: {why:?}")))
        .collect();
    for (k, order) in orders.iter().enumerate() {
        assert!(!orders[..k].contains(order), "{words:?}");
    }
    assert!(orders.contains(&UpdateOrder::Sample), "{words:?}");
}

/// Oracle: the IR's table. Every group reduction order it states is read, each to an order of its own, and the order of the
/// samples is one of them.
#[test]
fn every_group_order_the_ir_states_is_read_to_an_order_of_its_own() {
    let words = core_words("GROUP_REDUCE_ORDERS");
    let orders: Vec<GroupOrder> = words
        .iter()
        .map(|w| GroupOrder::read(w).unwrap_or_else(|why| panic!("{w}: {why:?}")))
        .collect();
    for (k, order) in orders.iter().enumerate() {
        assert!(!orders[..k].contains(order), "{words:?}");
    }
    assert!(orders.contains(&GroupOrder::Sample), "{words:?}");
}

/// The text the host writes for a count group of 8 members that stores `y`, the sum of `x` over the group in `order`.
fn group_sum_text(order: &str) -> String {
    let c = context();
    let x = leaf(c, "plane_in", "x", "f64", 1);
    let total = make(
        c,
        "GroupReduce",
        "f64",
        &[x],
        &format!("(('op', 'sum'), ('order', '{order}'))"),
    );
    let store = make(
        c,
        "Assign",
        "f64",
        &[total],
        "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))",
    );
    let group = make(
        c,
        "Group",
        "bool",
        &[],
        &format!(
            "(('membership', 'count'), ('count', 8), ('grid', ()), ('axes', ()), ('max_size', None), ('scratch', ()), ('body_sinks', (#{store},)))"
        ),
    );
    let slots = vec![
        slot(Role::Mutable, "y", Dtype::F64, 0),
        slot(Role::PlaneIn, "x", Dtype::F64, 1),
    ];
    let f = fixture(c, vec![group], "Float64", slots);
    let unit = f.unit.to_json();
    render_with::<Host>(f.ctx, f.walk, unit.as_bytes())
        .unwrap_or_else(|why| panic!("order {order}: {why}"))
        .text
}

/// Oracle: the order's definition, by hand. The sample order of a group sum is one serial loop over the members in rank
/// order; the runtime's tree and `any` (which a group of 8 sends to the tree) add by halving, with no serial loop.
#[test]
fn a_group_sum_is_written_in_the_order_each_word_the_ir_states_names() {
    let serial = "for (std::int64_t hawk_k = 1; hawk_k < hawk_size; ++hawk_k) hawk_acc = hawk_acc + hawk_work_";
    let halving = "hawk_t + 4]";
    for word in core_words("GROUP_REDUCE_ORDERS") {
        let text = group_sum_text(&word);
        let in_sample_order = word == "sample";
        assert_eq!(
            text.contains(serial),
            in_sample_order,
            "order {word}: {text}"
        );
        assert_eq!(
            text.contains(halving),
            !in_sample_order,
            "order {word}: {text}"
        );
    }
}

/// The files of the tree under `dir`, without build output, documents and history.
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if path.is_dir() {
            if !matches!(name.as_str(), "target" | "docs" | ".git" | "out" | "build") {
                files(&path, out);
            }
        } else {
            out.push(path);
        }
    }
}

/// Oracle: the retired word, in every string form: no file of the tree quotes it or names the retired tag, but the tag's own
/// header and the two overloads that refuse it.
#[test]
fn the_retired_order_word_is_met_only_where_it_is_refused() {
    let (quote, apostrophe) = ('"', '\'');
    let needles = [
        format!("{quote}lane{quote}"),
        format!("{apostrophe}lane{apostrophe}"),
        format!("order::{}ane", 'l'),
        format!("order::{}ane", 'L'),
    ];
    let allowed = [
        "aether/group/Tags.h",
        "aether/group/Group.h",
        "aether/raise/group.h",
    ];
    let root = aether_root().canonicalize().unwrap();
    let mut all = vec![];
    files(&root, &mut all);
    let mut met = vec![];
    for path in all {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let relative = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .to_string();
        if allowed.contains(&relative.as_str()) {
            continue;
        }
        for (n, line) in text.lines().enumerate() {
            if needles.iter().any(|needle| line.contains(needle.as_str())) {
                met.push(format!("{relative}:{}: {line}", n + 1));
            }
        }
    }
    assert!(met.is_empty(), "{}", met.join("\n"));
}

/// Builds `source` with the C++ compiler against the library, syntax only; the compiler's messages when it fails.
fn syntax(name: &str, source: &str) -> Result<(), String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("sample_words_{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("k.cpp");
    std::fs::write(&file, source).unwrap();
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler");
    let raptor = std::env::var("RAPTOR_IR").expect("RAPTOR_IR names the raptor checkout");
    let built = std::process::Command::new(cxx)
        .args(["-std=c++20", "-fsyntax-only"])
        .arg(format!("-I{}", aether_root().display()))
        .arg(format!("-I{raptor}/rs/core/include"))
        .arg(&file)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    if built.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&built.stderr).into_owned())
    }
}

/// Oracle: the library's own message. A group sum in sample order builds; the same sum given the retired tag does not, and the
/// error names the tag to write.
#[test]
fn a_sum_given_the_retired_order_tag_does_not_build_and_names_the_new_one() {
    let source = |tag: &str| {
        format!(
            "#include \"aether/group/Launch.h\"\ndouble total(double x) {{ return aether::group(aether::lanes(8)).sum(x, \
             aether::order::{tag}); }}\n"
        )
    };
    syntax("sample", &source("sample")).unwrap();
    let why = syntax("retired", &source(&format!("{}ane", 'l'))).unwrap_err();
    let message = format!("aether::order::{}ane is now aether::order::sample", 'l');
    assert!(why.contains(&message), "{why}");
}

/// Files only the device compiler reads, listed by name with the reason: their lines belong to the device part of the move, so
/// the static rows leave them out. A translation unit of the device compiler (`.cu`, `.cuh`) is such a file by its kind.
const DEVICE_ONLY: [&str; 1] = ["aether/group/DeviceLaunch.h"];

/// Whether the static rows leave `relative` out: a device-only file, or a file of the rows' own sources.
fn left_out(relative: &str) -> bool {
    let name = relative.rsplit('/').next().unwrap_or(relative);
    let device_unit = relative.ends_with(".cu") || relative.ends_with(".cuh");
    device_unit
        || DEVICE_ONLY.contains(&relative)
        || matches!(
            name,
            "sample_words.rs" | "slot_names.txt" | "slot_files.txt"
        )
}

/// The text files the static rows read, with their path from the aether root: every file of `rs/` and `tests/`, and the headers
/// of `aether/`, but build output, documents, history and what `left_out` names.
fn tree_files() -> Vec<(String, String)> {
    let root = aether_root().canonicalize().unwrap();
    let mut all = vec![];
    for folder in ["rs", "tests", "aether"] {
        files(&root.join(folder), &mut all);
    }
    let mut texts = vec![];
    for path in all {
        let relative = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .to_string();
        if relative.starts_with("aether/") && !relative.ends_with(".h") {
            continue;
        }
        if left_out(&relative) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        texts.push((relative, text));
    }
    texts.sort();
    texts
}

/// The lines of a list file beside this test, without comment lines.
fn list_rows(name: &str) -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// The old word, spelled in two pieces so that this file is not a use of it.
const OLD_WORD: &str = concat!("l", "ane");

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The words of `text`: maximal runs of letters, digits and underscores.
fn words(text: &str) -> Vec<&str> {
    text.split(|c: char| !is_word_char(c))
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whether `word` holds the old word not as the tail of the word for a flat sheet (the letter before it is not a `p`).
fn holds_old_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    lower
        .match_indices(OLD_WORD)
        .any(|(at, _)| at == 0 || bytes[at - 1] != b'p')
}

/// Whether `word` is the bare old word, singular or plural, in any case.
fn is_bare(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    lower == OLD_WORD || lower.strip_suffix('s') == Some(OLD_WORD)
}

/// The text of `source` outside comments, string literals and character literals, the removed parts left as blanks.
fn code_only(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < chars.len() {
        let rest = |from: usize, s: &str| {
            chars[from..]
                .iter()
                .take(s.chars().count())
                .collect::<String>()
                == s
        };
        if rest(i, "//") {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if rest(i, "/*") {
            i += 2;
            while i < chars.len() && !rest(i, "*/") {
                i += 1;
            }
            i += 2;
        } else if chars[i] == 'r'
            && (i == 0 || !is_word_char(chars[i - 1]))
            && raw_string_end(&chars, i).is_some()
        {
            i = raw_string_end(&chars, i).unwrap();
            out.push(' ');
        } else if chars[i] == '"' {
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                i += if chars[i] == '\\' { 2 } else { 1 };
            }
            i += 1;
            out.push(' ');
        } else if chars[i] == '\'' {
            // a character literal is closed within a few characters; a lifetime is not
            let close = (i + 2..(i + 4).min(chars.len())).find(|&k| chars[k] == '\'');
            match close {
                Some(k) if chars[i + 1] != '\'' && (chars[i + 1] == '\\' || k == i + 2) => {
                    i = k + 1
                }
                _ => {
                    out.push('\'');
                    i += 1;
                }
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// The text of C++ `source` outside comments, string literals and character literals, the removed parts left as blanks.
fn code_only_cpp(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < chars.len() {
        let next = chars.get(i + 1).copied();
        if chars[i] == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if chars[i] == '/' && next == Some('*') {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2;
        } else if chars[i] == '"'
            || (chars[i] == '\'' && i > 0 && !chars[i - 1].is_ascii_alphanumeric())
        {
            // a quote after a letter or digit is a digit separator, not the opening of a literal
            let quote = chars[i];
            i += 1;
            while i < chars.len() && chars[i] != quote && chars[i] != '\n' {
                i += if chars[i] == '\\' { 2 } else { 1 };
            }
            i += 1;
            out.push(' ');
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// The code of `source`, the file's comments and literals removed, by the language its name says; `None` for a file that is not
/// code (a script, a list, a build text).
fn code_of(file: &str, source: &str) -> Option<String> {
    if file.ends_with(".rs") {
        Some(code_only(source))
    } else if file.ends_with(".h") || file.ends_with(".cpp") {
        Some(code_only_cpp(source))
    } else {
        None
    }
}

/// The index after the raw string literal that opens at `at` (`r"`, `r#"`, ...), or `None` when none opens there.
fn raw_string_end(chars: &[char], at: usize) -> Option<usize> {
    let mut k = at + 1;
    while k < chars.len() && chars[k] == '#' {
        k += 1;
    }
    if k >= chars.len() || chars[k] != '"' {
        return None;
    }
    let hashes = k - at - 1;
    let close: String = std::iter::once('"')
        .chain(std::iter::repeat_n('#', hashes))
        .collect();
    let body: String = chars[k + 1..].iter().collect();
    body.find(&close)
        .map(|found| k + 1 + body[..found].chars().count() + close.chars().count())
}

/// Oracle: the list of identifiers. Every identifier of the tree that holds the old word, but the bare word itself, is a row of
/// `slot_names.txt` with a class, because it names an execution slot, a group or a third thing.
#[test]
fn every_identifier_holding_the_old_word_is_a_listed_slot_group_or_third_name() {
    let rows = list_rows("slot_names.txt");
    let mut listed = std::collections::BTreeMap::new();
    for row in &rows {
        let parts: Vec<&str> = row.splitn(3, '\t').collect();
        assert!(
            parts.len() == 3 && !parts[2].is_empty(),
            "a row is `name<TAB>class<TAB>meaning`: {row}"
        );
        assert!(
            matches!(parts[1], "slot" | "group" | "third"),
            "the class of {} is slot, group or third",
            parts[0]
        );
        assert!(
            listed.insert(parts[0].to_string(), parts[1]).is_none(),
            "{} is listed twice",
            parts[0]
        );
    }
    let mut unlisted = std::collections::BTreeSet::new();
    for (file, text) in tree_files() {
        for word in words(&text) {
            if holds_old_word(word) && !is_bare(word) && !listed.contains_key(word) {
                unlisted.insert(format!("{word} ({file})"));
            }
        }
    }
    assert!(
        unlisted.is_empty(),
        "name them for what they are, or list them:\n{}",
        unlisted.into_iter().collect::<Vec<_>>().join("\n")
    );
}

/// Oracle: the retired phrases. A phrase that names one of the N inputs by the old word is met nowhere, in code, comments or
/// strings.
#[test]
fn no_phrase_names_a_sample_by_the_old_word() {
    let after = [
        "axis", "axes", "space", "set", "order", "index", "indices", "label", "extent",
    ];
    let mut met = vec![];
    for (file, text) in tree_files() {
        for (n, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            let hit = |phrase: &str, boundary_after: bool| {
                lower.match_indices(phrase).any(|(at, _)| {
                    let before_ok = at == 0 || !(is_word_char(lower.as_bytes()[at - 1] as char));
                    let end = at + phrase.len();
                    let after_ok = !boundary_after
                        || end >= lower.len()
                        || !is_word_char(lower.as_bytes()[end] as char);
                    before_ok && after_ok
                })
            };
            let phrases = after
                .iter()
                .map(|w| format!("lane {w}"))
                .chain(
                    [
                        "flat lane",
                        "winning lane",
                        "lowest lane",
                        "lane trips",
                        "lane chunks",
                    ]
                    .map(String::from),
                )
                .chain(["input", "output", "read"].map(|w| format!("per-lane {w}")));
            if phrases.into_iter().any(|p| hit(&p, true)) {
                met.push(format!("{file}:{}: {}", n + 1, line.trim()));
            }
        }
    }
    assert!(met.is_empty(), "{}", met.join("\n"));
}

/// Oracle: the list of files. The bare old word is a code identifier only in a file of `slot_files.txt`, where every remaining
/// use is a slot or a group.
#[test]
fn the_bare_old_word_is_a_code_identifier_only_in_the_listed_files() {
    let listed = list_rows("slot_files.txt");
    let mut found = vec![];
    for (file, text) in tree_files() {
        if listed.contains(&file) {
            continue;
        }
        let Some(code) = code_of(&file, &text) else {
            continue;
        };
        if words(&code).into_iter().any(is_bare) {
            found.push(file);
        }
    }
    assert!(
        found.is_empty(),
        "a file whose code says lane for a sample, or one to list:\n{}",
        found.join("\n")
    );
}
