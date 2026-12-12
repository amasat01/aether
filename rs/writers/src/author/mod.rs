//! The author writer: a kernel of the IR written as the C++ an author would write, in aether's
//! own vocabulary (role types, views, groups, the library's math and atomic calls), so that
//! raising the text gives back the same IR.
//!
//! A construct with no author spelling is refused by name, with the kernel's name and no text.
mod emit;
mod graph;
mod params;
mod sample;
mod stmts;

use crate::ir::door::CtxPtr;
use crate::refuse::Refusal;
use emit::Emitter;
use graph::Graph;
use params::{Form, Params};

/// The widest a line of the text may be before it wraps.
const COLUMN_LIMIT: usize = 80;

/// What precedes a kernel's name: the device annotation an author puts on a kernel meant for a
/// device, and the function's linkage and return type.
const SIGNATURE_HEAD: &str = "AETHER_DEVICEHOST() inline void ";

/// The width of one level of indentation.
const INDENT: usize = 4;

/// The author-form function `name` for the kernel whose statements are `roots`: the includes it
/// needs and one annotated `inline void` function. `companions` are the correction planes the
/// kernel declares, each with the plane it corrects; the text leaves their commits out, as the
/// contract of the accumulate they belong to states them.
///
/// # Errors
/// A refusal naming the kernel and the construct that has no author spelling, or the compensated
/// accumulate whose correction plane is not declared.
pub fn kernel_text(
    ctx: impl Into<CtxPtr>,
    roots: &[u32],
    name: &str,
    companions: &[(String, String)],
) -> Result<String, Refusal> {
    let graph = Graph::scan(ctx.into(), roots, name, companions)?;
    let params = Params::collect(&graph)?;
    let mut emitter = Emitter::new(&graph, &params);
    emitter.roots(roots)?;
    Ok(assemble(name, &params, emitter))
}

/// The includes, the signature and the body of the finished kernel.
fn assemble(name: &str, params: &Params, mut emitter: Emitter<'_>) -> String {
    let mut declarations: Vec<String> = params.0.iter().map(params::Param::declaration).collect();
    if let Some(index) = &emitter.sample_index {
        declarations.push(format!("aether::SampleIndex {index}"));
        emitter.includes.insert("aether/index/SampleIndex.h");
    }
    for param in &params.0 {
        match param.form {
            Form::Terminated => {
                emitter.includes.insert("aether/expr/Terminated.h");
            }
            Form::Axis(_) | Form::Mutable(_) | Form::PerSample(_) | Form::Uniform(_) => {}
            _ => {
                emitter.includes.insert("aether/view/View.h");
                emitter.includes.insert("aether/expr/Assign.h");
            }
        }
    }
    // every kernel is callable from a device, so the text always names the annotation's header
    emitter.includes.insert("aether/macros.h");
    let mut text = String::new();
    if declarations.iter().any(|d| d.contains("std::int32_t")) {
        text.push_str("#include <cstdint>\n\n");
    }
    for include in &emitter.includes {
        text.push_str(&format!("#include \"{include}\"\n"));
    }
    if emitter.wide_int {
        text.push_str("\nusing aether::Int;\n");
    }
    text.push_str(&format!("\n{SIGNATURE_HEAD}{name}("));
    text.push_str(&wrapped(name, &declarations));
    text.push_str(")\n{\n");
    for line in emitter.blocks.swap_remove(0) {
        text.push_str(&format!("    {line}\n"));
    }
    text.push_str("}\n");
    text
}

/// The parameter list: on the signature's line when it fits the column limit, else broken after
/// the parenthesis and packed into lines of at most the limit, indented one level.
fn wrapped(name: &str, declarations: &[String]) -> String {
    let joined = declarations.join(", ");
    if SIGNATURE_HEAD.len() + name.len() + 1 + joined.len() + 2 <= COLUMN_LIMIT {
        return joined;
    }
    let mut text = String::from("\n    ");
    let mut column = INDENT;
    for (n, declaration) in declarations.iter().enumerate() {
        // the comma or the closing parenthesis follows the declaration
        let width = declaration.len() + 1;
        if n > 0 && column + 1 + width > COLUMN_LIMIT {
            text.push_str("\n    ");
            column = INDENT;
        } else if n > 0 {
            text.push(' ');
            column += 1;
        }
        text.push_str(declaration);
        if n + 1 < declarations.len() {
            text.push(',');
        }
        column += width;
    }
    text
}
