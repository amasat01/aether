//! One word for one of the N independent inputs: the order and scope words the IR states are read whole, the retired word for
//! the sample order is met nowhere but where it is refused, and the retired C++ tag stops a build naming the new one.
//!
//! The order words are read from the IR's own table (raptor's `core.json`), not from a list written here, so a reader left with a
//! word the IR no longer states fails here. The C++ row needs `CXX` and `RAPTOR_IR` (as `integers.rs`).

use aether_contract::json::{Contract, Json};
use aether_writers::kind::{GroupOrder, UpdateOrder};
use std::path::{Path, PathBuf};

/// The aether tree, from this crate's folder.
fn aether_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The words of the list `name` among the constants of raptor's `core.json`.
fn core_words(name: &str) -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../raptor/rs/core/data/core.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let Json::Obj(members) = Contract::parse(&text).unwrap().0 else {
        panic!("core.json is not an object")
    };
    let Some((_, Json::Obj(consts))) = members.into_iter().find(|(k, _)| k == "consts") else {
        panic!("core.json states no consts")
    };
    let Some((_, Json::Arr(words))) = consts.into_iter().find(|(k, _)| k == name) else {
        panic!("core.json states no list {name}")
    };
    words
        .into_iter()
        .map(|w| match w {
            Json::Str(word) => word,
            other => panic!("{name} holds {other:?}"),
        })
        .collect()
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
