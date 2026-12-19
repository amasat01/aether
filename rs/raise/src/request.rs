//! The request: the command line, in which `@FILE` stands for the arguments of a response file
//! (one per line), exactly as compilers read them, so that `CMake` can write the request.

use std::fs;
use std::path::{Path, PathBuf};

use crate::{RaiseError, Res};

/// Everything the driver is asked for. Paths are absolute and exist (except `out`, which is made).
#[derive(Debug, PartialEq, Eq)]
pub struct Request {
    /// The translation unit that includes the kernels.
    pub entry: PathBuf,
    /// Qualified names of the kernels to raise.
    pub kernels: Vec<String>,
    /// Only files under a root are project files and are rewritten.
    pub roots: Vec<PathBuf>,
    /// Include directories, in the order the author's build gives them.
    pub includes: Vec<PathBuf>,
    /// Definitions, `NAME` or `NAME=VALUE`.
    pub defines: Vec<String>,
    /// The C++ compiler.
    pub cxx: PathBuf,
    /// The language standard, such as `c++20`.
    pub std: String,
    /// The folder that holds the library's `aether/` headers, the trace arm among them.
    pub trace_include: PathBuf,
    /// A raptor checkout with `rs/ir/include`, `rs/wings/include` and the built `libraptor_ir.a` and `libraptor_wings.a` in `target/release`.
    pub ir: PathBuf,
    /// Extra arguments of the link of the raise program, such as `-lpthread`.
    pub link: Vec<String>,
    /// Where to write the make-style dependency file: the first output, then every project file
    /// of the closure.
    pub depfile: Option<PathBuf>,
    /// Where the IR, the plane lists and the left-over list are written.
    pub out: PathBuf,
    /// Keep the shadow tree and the generated main after a green run.
    pub keep: bool,
}

/// Replaces each `@FILE` by the lines of that file, in place; blank lines and lines that start
/// with `#` are dropped.
///
/// # Errors
/// A response file that cannot be read.
pub fn expand_response(args: &[String]) -> Res<Vec<String>> {
    let mut out = Vec::new();
    for arg in args {
        let Some(file) = arg.strip_prefix('@') else {
            out.push(arg.clone());
            continue;
        };
        let text = fs::read_to_string(file).map_err(|e| {
            RaiseError::new(
                "request",
                format!("response file {file}: {e}; check the path after `@`"),
            )
        })?;
        let lines: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect();
        out.extend(expand_response(&lines)?);
    }
    Ok(out)
}

/// The author's build as stated members: what a build system states beside (or instead of) its response files.
#[derive(Debug, Clone, Default)]
pub struct Author {
    /// The translation unit that includes the kernels; a stated entry takes the place of one in the files.
    pub entry: Option<PathBuf>,
    /// Only files under a root are project files and are rewritten; after the files' roots.
    pub roots: Vec<PathBuf>,
    /// Include directories, in the order the author's build gives them; after the files' folders.
    pub includes: Vec<PathBuf>,
    /// Definitions, `NAME` or `NAME=VALUE`; after the files' definitions.
    pub defines: Vec<String>,
    /// The language standard, such as `c++20`; a stated standard takes the place of one in the files.
    pub std: Option<String>,
}

/// What the library supplies itself: never read from a response file.
#[derive(Debug, Clone)]
pub struct Library {
    /// Qualified names of the kernels to raise, taken as names whatever they read like.
    pub kernels: Vec<String>,
    /// The C++ compiler.
    pub cxx: PathBuf,
    /// The folder that holds the library's `aether/` headers, the trace arm among them.
    pub trace_include: PathBuf,
    /// A raptor checkout with the IR headers and its built archives in `target/release`.
    pub ir: PathBuf,
    /// Extra arguments of the link of the raise program, such as `-lpthread`.
    pub link: Vec<String>,
    /// Where to write the make-style dependency file, if one is wanted.
    pub depfile: Option<PathBuf>,
    /// Where the IR, the plane lists and the left-over list are written.
    pub out: PathBuf,
    /// Keep the shadow tree and the generated main after a green run.
    pub keep: bool,
}

/// The flags of the members the library supplies (`Library`), which a response file may not state.
const LIBRARY_FLAGS: [&str; 8] = [
    "--kernel",
    "--cxx",
    "--trace-include",
    "--ir",
    "--link",
    "--depfile",
    "--out",
    "--keep",
];

/// The request of the author's build, read from the response files `files` (each as `@FILE` is) and the stated members
/// `author`, with the library's own half `library`. A stated `entry` or `std` takes the place of the files'; stated roots,
/// include folders and definitions follow the files'.
///
/// # Errors
/// A response file that cannot be read or that states a flag of the library's half (named with the file), and whatever
/// the one parser refuses.
pub fn from_build(files: &[PathBuf], author: &Author, library: Library) -> Res<Request> {
    let mut values = Vec::new();
    for file in files {
        let lines = expand_response(&[format!("@{}", file.display())])?;
        let (read, keep) = read_flags(&lines)?;
        let named = read
            .iter()
            .map(|(flag, _)| flag.as_str())
            .chain(keep.then_some("--keep"))
            .find(|flag| LIBRARY_FLAGS.contains(flag));
        if let Some(flag) = named {
            return Err(RaiseError::new(
                "request",
                format!(
                    "response file {}: {flag} is supplied by the library; drop it from the response file",
                    file.display()
                ),
            ));
        }
        values.extend(read);
    }
    let shown = |path: &PathBuf| path.display().to_string();
    let mut stated = |flag: &str, value: String| values.push((flag.to_string(), value));
    author
        .entry
        .iter()
        .for_each(|e| stated("--entry", shown(e)));
    author.roots.iter().for_each(|r| stated("--root", shown(r)));
    author.includes.iter().for_each(|d| stated("-I", shown(d)));
    author.defines.iter().for_each(|d| stated("-D", d.clone()));
    author.std.iter().for_each(|s| stated("--std", s.clone()));
    library
        .kernels
        .into_iter()
        .for_each(|k| stated("--kernel", k));
    stated("--cxx", shown(&library.cxx));
    stated("--trace-include", shown(&library.trace_include));
    stated("--ir", shown(&library.ir));
    library.link.into_iter().for_each(|l| stated("--link", l));
    library
        .depfile
        .iter()
        .for_each(|d| stated("--depfile", shown(d)));
    stated("--out", shown(&library.out));
    build(&values, library.keep)
}

/// The flags that take one or more values.
const MULTI: [&str; 3] = ["--kernel", "--root", "--entry"];

/// Reads a request from expanded arguments.
///
/// # Errors
/// An unknown flag, a missing value or required flag, or a path that does not exist.
pub fn parse(args: &[String]) -> Res<Request> {
    let (values, keep) = read_flags(args)?;
    build(&values, keep)
}

/// The flags of `args` with their values, in order, and whether `--keep` is among them.
fn read_flags(args: &[String]) -> Res<(Vec<(String, String)>, bool)> {
    let mut values: Vec<(String, String)> = Vec::new();
    let mut keep = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--keep" {
            keep = true;
        } else if let Some(value) = attached(arg) {
            values.push((arg[..2].to_string(), value.to_string()));
        } else if matches!(arg, "-I" | "-D") || arg.starts_with("--") {
            let known = [
                "-I",
                "-D",
                "--entry",
                "--kernel",
                "--root",
                "--cxx",
                "--std",
                "--trace-include",
                "--ir",
                "--link",
                "--depfile",
                "--out",
            ];
            if !known.contains(&arg) {
                return Err(RaiseError::new(
                    "request",
                    format!("unknown argument {arg}; see the interface"),
                ));
            }
            let take = if MULTI.contains(&arg) { usize::MAX } else { 1 };
            let mut taken = 0;
            while taken < take && i < args.len() && !is_flag(&args[i]) {
                values.push((arg.to_string(), args[i].clone()));
                i += 1;
                taken += 1;
            }
            if taken == 0 {
                return Err(RaiseError::new("request", format!("{arg} needs a value")));
            }
        } else {
            return Err(RaiseError::new(
                "request",
                format!("unexpected argument {arg}"),
            ));
        }
    }
    Ok((values, keep))
}

/// `-IDIR` and `-DNAME` carry their value in the same argument.
fn attached(arg: &str) -> Option<&str> {
    let rest = arg.strip_prefix("-I").or_else(|| arg.strip_prefix("-D"))?;
    (!rest.is_empty()).then_some(rest)
}

fn is_flag(arg: &str) -> bool {
    arg.starts_with("--") || matches!(arg, "-I" | "-D") || attached(arg).is_some()
}

fn build(values: &[(String, String)], keep: bool) -> Res<Request> {
    let all = |flag: &str| -> Vec<&str> {
        values
            .iter()
            .filter(|(f, _)| f == flag)
            .map(|(_, v)| v.as_str())
            .collect()
    };
    let one = |flag: &str| -> Res<&str> {
        all(flag).last().copied().ok_or_else(|| {
            RaiseError::new(
                "request",
                format!("{flag} is required; add it to the request"),
            )
        })
    };
    let kernels: Vec<String> = all("--kernel").into_iter().map(str::to_string).collect();
    if kernels.is_empty() {
        return Err(RaiseError::new(
            "request",
            "--kernel is required; name at least one kernel",
        ));
    }
    let exists = |flag: &str, path: &str| -> Res<PathBuf> {
        fs::canonicalize(path)
            .map_err(|e| RaiseError::new("request", format!("{flag} {path}: {e}; check the path")))
    };
    let out = Path::new(one("--out")?);
    fs::create_dir_all(out)
        .map_err(|e| RaiseError::new("request", format!("--out {}: {e}", out.display())))?;
    Ok(Request {
        entry: exists("--entry", one("--entry")?)?,
        kernels,
        roots: all("--root")
            .iter()
            .map(|r| exists("--root", r))
            .collect::<Res<_>>()?,
        includes: all("-I")
            .iter()
            .map(|d| exists("-I", d))
            .collect::<Res<_>>()?,
        defines: all("-D").into_iter().map(str::to_string).collect(),
        cxx: PathBuf::from(one("--cxx")?),
        std: all("--std").last().map_or("c++20", |s| *s).to_string(),
        trace_include: exists("--trace-include", one("--trace-include")?)?,
        ir: exists("--ir", one("--ir")?)?,
        link: all("--link").into_iter().map(str::to_string).collect(),
        depfile: all("--depfile")
            .last()
            .map(|d| std::path::absolute(d).unwrap_or_else(|_| PathBuf::from(d))),
        out: exists("--out", one("--out")?)?,
        keep,
    })
}
