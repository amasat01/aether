//! Step 1: the closure, the files the translation unit includes, from the dependency list the caller gives.

use std::fs;
use std::path::PathBuf;

/// The files a translation unit includes.
#[derive(Debug)]
pub struct Closure {
    /// Every file, entry first.
    pub all: Vec<PathBuf>,
    /// The files under a root: the ones that are rewritten.
    pub project: Vec<PathBuf>,
}

/// The prerequisites of a make rule as the compiler's dependency listing writes it: lines joined
/// at a trailing backslash, the target before the first unescaped `:` dropped, `\ ` meaning a
/// space inside a name and `$$` a dollar.
#[must_use]
pub fn parse_make_rule(text: &str) -> Vec<String> {
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut names = Vec::new();
    let mut current = String::new();
    let mut in_target = true;
    let mut chars = joined.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if matches!(chars.peek(), Some(' ' | '#' | '\\')) => {
                current.push(chars.next().unwrap_or(' '));
            }
            '$' if chars.peek() == Some(&'$') => {
                chars.next();
                current.push('$');
            }
            ':' if in_target && matches!(chars.peek(), Some(' ' | '\n') | None) => {
                in_target = false;
                current.clear();
            }
            c if c.is_whitespace() => {
                if !current.is_empty() && !in_target {
                    names.push(std::mem::take(&mut current));
                }
                current.clear();
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() && !in_target {
        names.push(current);
    }
    names
}

/// The closure of a dependency list its caller hands over: each named file once, in the order named
/// (the entry first), and those under a root as the project files.
#[must_use]
pub fn closure(roots: &[PathBuf], dependencies: &[String]) -> Closure {
    let mut all: Vec<PathBuf> = Vec::new();
    for name in dependencies {
        let path = fs::canonicalize(name).unwrap_or_else(|_| PathBuf::from(name));
        if !all.contains(&path) {
            all.push(path);
        }
    }
    let project = all
        .iter()
        .filter(|f| roots.iter().any(|r| f.starts_with(r)))
        .cloned()
        .collect();
    Closure { all, project }
}
