//! The steps of a raise, in order: closure, rewrite, parameters, generated main, syntax gate,
//! build and run. Each step is one function; each failure is one `RaiseError`.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::closure::{closure, parse_make_rule, Closure};
use crate::mirror::Mirror;
use crate::request::Request;
use crate::{RaiseError, Res};

/// What a green run did.
#[derive(Debug)]
pub struct Summary {
    /// Files in the closure.
    pub closure: usize,
    /// Project files in the closure.
    pub project: usize,
    /// The files the translation unit read under the roots and the include directories of the request, absolute and
    /// sorted: the files a build must watch to know the raised kernels are still current. The library's own headers and the compiler's are not among them.
    pub project_files: Vec<PathBuf>,
    /// Statements the reader left untouched.
    pub left: usize,
    /// Kernels raised.
    pub kernels: usize,
    /// What the raise program printed, one line per kernel.
    pub output: String,
    /// The IR and the plane report of each kernel, in the order the kernels were asked for.
    pub documents: Vec<Document>,
}

/// What the raise wrote for one kernel, read back from the output folder.
#[derive(Debug)]
pub struct Document {
    /// Qualified name of the kernel.
    pub kernel: String,
    /// The IR in its canonical dump text (`<name>.ir`).
    pub ir: String,
    /// The plane report (`<name>.planes`).
    pub planes: String,
}

/// A statement the reader left as written, with the file it is in.
#[derive(Debug)]
pub struct Left {
    /// The author's file.
    pub file: PathBuf,
    /// What was left, where, in which function, and the way out.
    pub report: aether_reader::Report,
}

/// A kernel with the parameter names read from its definition.
#[derive(Debug, PartialEq, Eq)]
pub struct Kernel {
    /// Qualified name.
    pub name: String,
    /// Name and role of each parameter, in order.
    pub params: Vec<(String, &'static str)>,
}

/// The first line of a compiler's diagnostics that names an error, or its first line.
#[must_use]
pub fn first_error(stderr: &str) -> String {
    stderr
        .lines()
        .find(|l| l.contains("error:"))
        .or_else(|| stderr.lines().find(|l| !l.trim().is_empty()))
        .unwrap_or("the compiler failed without a message")
        .trim()
        .to_string()
}

/// Runs the whole pipeline and returns what it wrote for each kernel; it prints nothing.
///
/// # Errors
/// The first step that fails.
pub fn run(req: &Request) -> Res<Summary> {
    let shadow = req.out.join("shadow");
    let mirror = Mirror::new(&req.includes, &req.roots);
    let mut flags = base_flags(req);
    flags.extend(arm_includes(req));
    flags.extend(req.includes.iter().map(|d| format!("-I{}", d.display())));
    let files = closure(&req.roots, &compiler_dependencies(req, &flags)?);
    write_depfile(req, &files)?;
    let left = rewrite_project(req, &files, &mirror, &shadow)?;
    refuse_misplaced_groups(&left)?;
    check_quotes(req, &files, &mirror)?;
    let kernels = find_kernels(req, &files)?;
    let main = generate(req, &mirror, &shadow, &kernels)?;
    let mut build_flags = base_flags(req);
    build_flags.extend(arm_includes(req));
    build_flags.extend(mirror.include_flags(&shadow));
    syntax_gate(req, &build_flags, &main, &left)?;
    let output = build_and_run(req, &build_flags, &main)?;
    let documents = kernels
        .iter()
        .map(|k| read_document(req, &k.name))
        .collect::<Res<Vec<_>>>()?;
    if !req.keep {
        cleanup(req);
    }
    Ok(Summary {
        closure: files.all.len(),
        project: files.project.len(),
        project_files: watched(req, &files),
        left: left.len(),
        kernels: kernels.len(),
        output,
        documents,
    })
}

/// Asks the compiler for the files the entry includes, under the flags of the request and the trace arm (so that
/// includes reached only there are listed).
///
/// # Errors
/// The compiler cannot be run or fails; its first error line is given.
fn compiler_dependencies(req: &Request, flags: &[String]) -> Res<Vec<String>> {
    let output = Command::new(&req.cxx)
        .args(flags)
        .arg("-MM")
        .arg(&req.entry)
        .output()
        .map_err(|e| {
            RaiseError::new(
                "closure",
                format!(
                    "cannot run {}: {e}; pass --cxx a compiler",
                    req.cxx.display()
                ),
            )
        })?;
    if !output.status.success() {
        let first = first_error(&String::from_utf8_lossy(&output.stderr));
        return Err(RaiseError::new(
            "closure",
            format!("{first}; fix the include path or definitions"),
        ));
    }
    Ok(parse_make_rule(&String::from_utf8_lossy(&output.stdout)))
}

/// The files a build must watch, in path order: every file of the closure under a root or under an include directory of
/// the request. The roots alone decide which files are rewritten (`files.project`); the include directories only add to
/// this list, so a header kept in an include directory is watched without being rewritten.
fn watched(req: &Request, files: &Closure) -> Vec<PathBuf> {
    let mut listed: Vec<PathBuf> = files
        .all
        .iter()
        .filter(|f| {
            req.roots
                .iter()
                .chain(&req.includes)
                .any(|d| f.starts_with(d))
        })
        .cloned()
        .collect();
    listed.sort();
    listed
}

/// The IR and the plane report the raise program wrote for `kernel`.
fn read_document(req: &Request, kernel: &str) -> Res<Document> {
    let read = |ext: &str| {
        let file = req.out.join(format!("{}.{ext}", kernel.replace("::", "_")));
        fs::read_to_string(&file).map_err(|e| {
            RaiseError::new(
                "run",
                format!("{}: {e}; the kernel run ended early", file.display()),
            )
        })
    };
    Ok(Document {
        kernel: kernel.to_string(),
        ir: read("ir")?,
        planes: read("planes")?,
    })
}

/// Standard, trace arm and definitions: the same for every compile of the driver.
fn base_flags(req: &Request) -> Vec<String> {
    let mut flags = vec![format!("-std={}", req.std), "-DAETHER_TRACE".to_string()];
    flags.extend(req.defines.iter().map(|d| format!("-D{d}")));
    flags
}

/// The trace arm's headers (its stand-ins for the library's view headers ahead of the library's
/// own) and the IR library's headers, its integer header among them. They come before the author's include directories: the library's
/// vocabulary is the one it embeds, so an author directory that holds a copy of its headers is not
/// searched for them (a second copy would define each type twice).
fn arm_includes(req: &Request) -> Vec<String> {
    vec![
        format!("-I{}", req.trace_include.join("aether/raise/arm").display()),
        format!("-I{}", req.trace_include.display()),
        format!("-I{}", req.ir.join("rs/ir/include").display()),
        format!("-I{}", req.ir.join("rs/wings/include").display()),
        format!("-I{}", req.ir.join("rs/core/include").display()),
    ]
}

/// A name as a make dependency file spells it: a space is `\\ ` and a dollar `$$`.
#[must_use]
pub fn depfile_name(path: &Path) -> String {
    path.display()
        .to_string()
        .replace(' ', "\\ ")
        .replace('$', "$$")
}

/// The text of a make-style dependency file: `target: file file ...`.
#[must_use]
pub fn depfile_text(target: &Path, files: &[PathBuf]) -> String {
    let names: Vec<String> = files.iter().map(|f| depfile_name(f)).collect();
    format!("{}: {}\n", depfile_name(target), names.join(" "))
}

/// Writes the dependency file when the request asks for one, so that a build system reruns the
/// raise when any project file of the closure changes.
fn write_depfile(req: &Request, files: &Closure) -> Res<()> {
    let Some(depfile) = &req.depfile else {
        return Ok(());
    };
    let first = req
        .kernels
        .first()
        .map_or("raise", |k| k.as_str())
        .replace("::", "_");
    let target = req.out.join(format!("{first}.ir"));
    write_file(depfile, &depfile_text(&target, &files.project), "closure")
}

/// Step 2: writes every project file of the closure, rewritten, into the shadow tree, and the
/// statements the reader left into `left.txt`. Returns how many were left.
///
/// # Errors
/// A file that cannot be read or written.
pub fn rewrite_project(
    req: &Request,
    files: &Closure,
    mirror: &Mirror,
    shadow: &Path,
) -> Res<Vec<Left>> {
    // A shadow tree of an earlier run could hold a different file under the same index.
    let _ = fs::remove_dir_all(shadow);
    let mut texts = Vec::new();
    for file in &files.project {
        let text = fs::read_to_string(file).map_err(|e| {
            RaiseError::new(
                "rewrite",
                format!("{}: {e}; the file must be UTF-8 text", file.display()),
            )
        })?;
        texts.push((file, text));
    }
    let unraised = unraised_kernels(req, &texts);
    let mut left = Vec::new();
    for (index, (file, text)) in texts.iter().enumerate() {
        let text = emptied(text, &unraised, index);
        let analysis = aether_reader::analyse(&text);
        // The directive makes the compiler name the author's file in every diagnostic.
        let body = format!(
            "#line 1 \"{}\"\n{}",
            cpp_escape(&file.display().to_string()),
            analysis.output
        );
        let placements = mirror.placements(file);
        if placements.is_empty() {
            return Err(RaiseError::new(
                "rewrite",
                format!("{} is under no root or include directory", file.display()),
            ));
        }
        for placement in &placements {
            let target = Mirror::shadow_path(shadow, placement);
            write_file(&target, &body, "rewrite")?;
        }
        left.extend(analysis.reports.into_iter().map(|report| Left {
            file: (*file).clone(),
            report,
        }));
    }
    let lines: Vec<String> = left.iter().map(describe).collect();
    let listing = lines
        .iter()
        .fold(String::new(), |all, line| all + line + "\n");
    write_file(&req.out.join("left.txt"), &listing, "rewrite")?;
    Ok(left)
}

/// How many times `text` holds `word` as a whole identifier.
fn identifier_count(text: &str, word: &str) -> usize {
    let part = |c: char| c.is_alphanumeric() || c == '_';
    text.match_indices(word)
        .filter(|(at, _)| {
            let before = text[..*at].chars().next_back();
            let after = text[at + word.len()..].chars().next();
            !before.is_some_and(part) && !after.is_some_and(part)
        })
        .count()
}

/// The bodies, as byte spans, of the kernels the request does not name and that nothing else in
/// the project mentions. A kernel is a function returning `void` whose parameters spell a role.
/// Such a body is never called by the raise, so a construct the reader or the trace arm cannot
/// read in it must not stop the kernels that are named.
fn unraised_kernels(req: &Request, texts: &[(&PathBuf, String)]) -> Vec<(usize, (usize, usize))> {
    let mut unraised = Vec::new();
    for (index, (_, text)) in texts.iter().enumerate() {
        for sig in aether_reader::signatures(text) {
            let kernel = sig.returns_void && sig.params.iter().any(|p| p.role.is_some());
            let simple = sig.name.rsplit("::").next().unwrap_or(&sig.name);
            if !kernel || req.kernels.contains(&sig.name) {
                continue;
            }
            // one mention is the definition's own name; a prototype or a call adds another
            let mentions: usize = texts.iter().map(|(_, t)| identifier_count(t, simple)).sum();
            let definitions: usize = texts
                .iter()
                .map(|(_, t)| {
                    aether_reader::signatures(t)
                        .iter()
                        .filter(|s| s.name == sig.name)
                        .count()
                })
                .sum();
            if mentions == definitions {
                unraised.push((index, sig.body));
            }
        }
    }
    unraised
}

/// `text` with the bodies of the kernels that are not raised emptied: the braces and the line
/// breaks stay, so that every line number of the file is the author's.
fn emptied(text: &str, unraised: &[(usize, (usize, usize))], index: usize) -> String {
    let mut out = text.to_string();
    for &(_, (start, end)) in unraised.iter().filter(|(i, _)| *i == index).rev() {
        let inside: String = text[start + 1..end - 1]
            .chars()
            .map(|c| if c == '\n' { '\n' } else { ' ' })
            .collect();
        out.replace_range(start + 1..end - 1, &inside);
    }
    out
}

/// Step 2b: a group declared anywhere but as the first statement of a body, or twice, has no
/// meaning in the IR, so the raise stops at the first one, naming its file and line.
///
/// # Errors
/// The first misplaced group declaration.
pub fn refuse_misplaced_groups(left: &[Left]) -> Res<()> {
    match left.iter().find(|l| l.report.kind.starts_with("group-")) {
        Some(l) => Err(RaiseError::new("group", describe(l))),
        None => Ok(()),
    }
}

/// One line about a left statement: where, what, in which function, and the way out.
fn describe(left: &Left) -> String {
    let r = &left.report;
    let place = format!("{}:{}", left.file.display(), r.line);
    let function = if r.function.is_empty() {
        String::new()
    } else {
        format!(" in {}", r.function)
    };
    format!("{place}: {}{function}: {}", r.kind, r.way_out())
}

/// The file and line of a compiler diagnostic `path:line:column: error: ...`.
fn error_location(line: &str) -> Option<(&str, usize)> {
    let head = &line[..line.find(": error:")?];
    let mut parts = head.rsplitn(3, ':');
    let _column = parts.next()?;
    let number = parts.next()?.parse().ok()?;
    Some((parts.next()?, number))
}

fn write_file(path: &Path, text: &str, step: &'static str) -> Res<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)
            .map_err(|e| RaiseError::new(step, format!("{}: {e}", dir.display())))?;
    }
    fs::write(path, text).map_err(|e| RaiseError::new(step, format!("{}: {e}", path.display())))
}

fn cpp_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

/// The quoted includes of a source: `#include "name"`.
#[must_use]
pub fn quoted_includes(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            let rest = line
                .trim_start()
                .strip_prefix('#')?
                .trim_start()
                .strip_prefix("include")?;
            let rest = rest.trim_start().strip_prefix('"')?;
            Some(rest[..rest.find('"')?].to_string())
        })
        .collect()
}

/// `a/./b/../c` as `a/c`, without touching the file system.
#[must_use]
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// A quoted include is looked up first beside the including file. In the shadow tree that works
/// only for files mirrored at the same relative place; any other target must be found through an
/// include directory. Anything else would silently read an unrewritten file, so it stops here.
///
/// # Errors
/// A quoted include that the shadow tree would not resolve to the same file.
pub fn check_quotes(req: &Request, files: &Closure, mirror: &Mirror) -> Res<()> {
    for file in &files.project {
        let Ok(text) = fs::read_to_string(file) else {
            continue;
        };
        for quoted in quoted_includes(&text) {
            let Some(dir) = file.parent() else { continue };
            let Ok(target) = fs::canonicalize(dir.join(&quoted)) else {
                continue;
            };
            if !files.all.contains(&target) {
                continue; // a branch the build does not take
            }
            let by_include = req
                .includes
                .iter()
                .any(|x| fs::canonicalize(x.join(&quoted)).is_ok_and(|p| p == target));
            if by_include {
                continue;
            }
            let there = mirror.placements(&target);
            let consistent = files.project.contains(&target)
                && mirror.placements(file).iter().all(|(i, rel)| {
                    let wanted = normalize(&rel.parent().unwrap_or(Path::new("")).join(&quoted));
                    there.iter().any(|(j, r)| j == i && *r == wanted)
                });
            if !consistent {
                return Err(RaiseError::new(
                    "mirror",
                    format!(
                        "{}: #include \"{quoted}\" reaches {} beside the including file, where the shadow tree has no matching copy; add its folder as -I (or put both files under one -I directory)",
                        file.display(),
                        target.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Step 3: the parameter names of each requested kernel, from its one definition in the closure.
///
/// # Errors
/// A kernel found no time, or more than once, or with an unnamed parameter.
pub fn find_kernels(req: &Request, files: &Closure) -> Res<Vec<Kernel>> {
    let mut found: Vec<(PathBuf, aether_reader::Signature)> = Vec::new();
    for file in &files.project {
        let text = fs::read_to_string(file).unwrap_or_default();
        for sig in aether_reader::signatures(&text) {
            if req.kernels.contains(&sig.name) {
                found.push((file.clone(), sig));
            }
        }
    }
    let mut kernels = Vec::new();
    for name in &req.kernels {
        let hits: Vec<_> = found.iter().filter(|(_, s)| &s.name == name).collect();
        match hits.as_slice() {
            [] => {
                return Err(RaiseError::new(
                    "kernels",
                    format!("kernel {name} is not defined in a project file of the closure; check the qualified name, --root and --entry"),
                ))
            }
            [(file, sig)] => {
                let params = kernel_params(file, name, sig)?;
                kernels.push(Kernel { name: name.clone(), params });
            }
            many => {
                let places: Vec<String> =
                    many.iter().map(|(f, s)| format!("{}:{}", f.display(), s.line)).collect();
                return Err(RaiseError::new(
                    "kernels",
                    format!("kernel {name} is defined {} times ({}); raise one definition", many.len(), places.join(", ")),
                ));
            }
        }
    }
    Ok(kernels)
}

/// The name and role of each parameter of a kernel definition.
fn kernel_params(
    file: &Path,
    kernel: &str,
    sig: &aether_reader::Signature,
) -> Res<Vec<(String, &'static str)>> {
    let mut params = Vec::new();
    for p in &sig.params {
        let place = format!("{}:{}", file.display(), p.line);
        if p.name.is_empty() {
            return Err(RaiseError::new(
                "kernels",
                format!("{place}: kernel {kernel} has an unnamed parameter of type {}; name every parameter", p.type_text),
            ));
        }
        let Some(role) = p.role else {
            return Err(RaiseError::new(
                "kernels",
                format!("{place}: kernel {kernel} parameter {} has type `{}`, which spells no role; spell the role type in the declaration: aether::PerSample<T>, aether::Uniform<T> or aether::Mutable<T>", p.name, p.type_text),
            ));
        };
        params.push((p.name.clone(), role));
    }
    Ok(params)
}

/// Step 4: writes `raise_main.cpp`, which includes the entry (its rewritten
/// copy when it is a project file) and raises each kernel. Returns the main's path.
///
/// # Errors
/// A file that cannot be written.
pub fn generate(req: &Request, mirror: &Mirror, shadow: &Path, kernels: &[Kernel]) -> Res<PathBuf> {
    let entry = mirror
        .placements(&req.entry)
        .first()
        .map_or_else(|| req.entry.clone(), |p| Mirror::shadow_path(shadow, p));
    let mut text = format!(
        "// Generated by the raise driver.\n#include \"{}\"\n#include \"aether/raise/raise.h\"\n\nint main() {{\n",
        cpp_escape(&entry.display().to_string())
    );
    for k in kernels {
        let names: Vec<String> = k
            .params
            .iter()
            .map(|(name, role)| format!("{{\"{name}\", \"{role}\"}}"))
            .collect();
        let call = format!(
            "    aether::trace::raise(\"{0}\", &{0}, {{{{{1}}}}}, \"{2}\");\n",
            k.name,
            names.join(", "),
            cpp_escape(&req.out.display().to_string())
        );
        text.push_str(&call);
    }
    text.push_str("    return 0;\n}\n");
    let main = req.out.join("raise_main.cpp");
    write_file(&main, &text, "generate")?;
    Ok(main)
}

fn compiler(req: &Request, flags: &[String], more: &[&str]) -> Res<std::process::Output> {
    Command::new(&req.cxx)
        .args(flags)
        .args(more)
        .output()
        .map_err(|e| {
            RaiseError::new(
                "build",
                format!(
                    "cannot run {}: {e}; pass --cxx a compiler",
                    req.cxx.display()
                ),
            )
        })
}

/// The refusal of a call that hands a traced value to code the trace arm has no overload for, or `None` when the
/// compiler's first error is another one. The arm overloads the functions of `aether::math` and `aether::integer`;
/// a helper written for plain numbers, or a standard function without an overload, cannot take a traced value,
/// and the compiler says so as a failed conversion (a lone candidate) or a failed match (several), naming a trace
/// type in the lines of that one error. The message quotes the author's source line, which holds the callee.
fn foreign_call(stderr: &str) -> Option<String> {
    let mut lines = stderr.lines();
    let first = lines.by_ref().find(|l| l.contains("error:"))?;
    let notes = lines.take_while(|l| !l.contains("error:"));
    let refused = [
        "no viable conversion",
        "cannot convert",
        "no matching function",
    ];
    let traced = std::iter::once(first)
        .chain(notes)
        .any(|l| l.contains("trace::"));
    if !traced || !refused.iter().any(|kind| first.contains(kind)) {
        return None;
    }
    let (file, line) = error_location(first)?;
    let source = fs::read_to_string(file).ok()?;
    let text = source.lines().nth(line.checked_sub(1)?)?.trim();
    if text.starts_with("for") {
        return Some(format!(
            "{file}:{line}: `{text}` has a limit or a step that is a traced value; a loop's trip count must be known when the kernel is read; bound it with a constant and leave early with a break"
        ));
    }
    Some(format!(
        "{file}:{line}: `{text}` passes a traced value to code that is not written in this library's vocabulary; \
         only code written in this library's vocabulary can be raised; write the call in it or keep it outside the kernel"
    ))
}

/// The refusal of a read of the launch's finished mask, or `None` when the compiler's first error is another one.
/// A kernel sets the mask (`finished = condition`); the compiler only says the mask is no valid operand, so the
/// message quotes the author's line and names the way out.
fn terminated_read(stderr: &str) -> Option<String> {
    let first = stderr.lines().find(|l| l.contains("error:"))?;
    if !first.contains("aether::Terminated") {
        return None;
    }
    let (file, line) = error_location(first)?;
    let source = fs::read_to_string(file).ok()?;
    let text = source.lines().nth(line.checked_sub(1)?)?.trim();
    Some(format!(
        "{file}:{line}: `{text}` reads the launch's finished mask; a finished sample is not run, so a kernel never sees the \
         mask set; the launch skips finished samples itself; a kernel only sets it (`finished = condition`)"
    ))
}

/// Step 5: the generated main must compile against the shadow tree.
///
/// # Errors
/// The compiler's first error line. When it lies in code the reader left as written, the error
/// names that construct, its function and the way out; failing that, when it is a call into code outside the
/// library's vocabulary, the error names the call; otherwise it points at `left.txt`.
pub fn syntax_gate(req: &Request, flags: &[String], main: &Path, left: &[Left]) -> Res<()> {
    let output = compiler(req, flags, &["-fsyntax-only", &main.display().to_string()])?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first = first_error(&stderr);
    let culprit = error_location(&first).and_then(|(file, line)| {
        left.iter().find(|l| {
            l.file.display().to_string() == file
                && (l.report.span.0..=l.report.span.1).contains(&line)
        })
    });
    if culprit.is_none() {
        if let Some(refusal) = terminated_read(&stderr).or_else(|| foreign_call(&stderr)) {
            return Err(RaiseError::new("syntax gate", refusal));
        }
    }
    // a construct the reader left is named first: the author reads what it is and the way out before
    // the compiler's own line
    let message = match culprit {
        Some(l) => format!(
            "while raising {}, the reader left a construct as written: {}; the compiler's first error: {first}",
            req.kernels.join(", "),
            describe(l)
        ),
        None => format!(
            "{first}; the file named is the author's source as rewritten (statements the reader left are in {}/left.txt); rewrite that construct in a form the reader knows",
            req.out.display()
        ),
    };
    Err(RaiseError::new("syntax gate", message))
}

/// Step 6: builds the main against the IR library and runs it; returns what the program printed.
///
/// # Errors
/// The compiler's or the program's failure.
pub fn build_and_run(req: &Request, flags: &[String], main: &Path) -> Res<String> {
    let binary = req.out.join("raise_bin");
    let lib = req.ir.join("target/release/libraptor_ir.a");
    let wings = req.ir.join("target/release/libraptor_wings.a");
    let (main, lib, wings, binary_text) = (
        main.display().to_string(),
        lib.display().to_string(),
        wings.display().to_string(),
        binary.display().to_string(),
    );
    // The wings archive declares the kinds the trace arm records; it calls the IR archive, which follows it.
    let mut arguments = vec!["-O1", main.as_str(), wings.as_str(), lib.as_str()];
    arguments.extend(req.link.iter().map(String::as_str));
    arguments.extend(["-o", binary_text.as_str()]);
    let output = compiler(req, flags, &arguments)?;
    if !output.status.success() {
        let first = first_error(&String::from_utf8_lossy(&output.stderr));
        return Err(RaiseError::new(
            "build",
            format!("{first}; the IR libraries at {lib} and {wings} must be built"),
        ));
    }
    let run = Command::new(&binary)
        .output()
        .map_err(|e| RaiseError::new("run", format!("{}: {e}", binary.display())))?;
    if !run.status.success() {
        let first = first_error(&String::from_utf8_lossy(&run.stderr));
        // the program raises the kernels in the order asked and stops at the first it refuses
        let printed = String::from_utf8_lossy(&run.stdout);
        let refused = req
            .kernels
            .iter()
            .find(|k| !printed.contains(&format!("raised {k}:")));
        return Err(RaiseError::new(
            "run",
            match refused {
                Some(kernel) => format!("kernel {kernel}: {first}; the trace arm refused it"),
                None => format!("{first}; a kernel was refused by the trace arm"),
            },
        ));
    }
    Ok(String::from_utf8_lossy(&run.stdout).into_owned())
}

/// Removes the shadow tree and the generated build products after a green run.
fn cleanup(req: &Request) {
    let _ = fs::remove_dir_all(req.out.join("shadow"));
    for file in ["raise_main.cpp", "raise_bin"] {
        let _ = fs::remove_file(req.out.join(file));
    }
}
