//! The writer door (`include/aether_writer.h`): the C entries every wing shares. A wing crate defines its `aw_wing_<id>` over
//! an `aw_wing`; `aw_render` writes a unit through the wing it is handed and answers the texts as raw buffers and the facts as
//! one JSON object, and a refusal as the record `{"kind","reason"}` with its kind as the status. Three calls need no wing: the
//! planes of a unit's group, the exports block of a library set and the author text of a kernel.
#![allow(non_camel_case_types)]
use crate::ir::refused;
use crate::unit::entry::Written;
use crate::unit::{exports, group, LIBRARY_SIZES};
use aether_contract::answer::render_facts_text;
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, Refusal, RefusalKind};
use aether_contract::types::Exports;
use aether_contract::wing::WingFacts;
use raptor_door::decl::rx_ctx;
use raptor_door::safe::{self, RxCtxPtr};
use std::ffi::{c_char, c_int, CStr};

/// A text the writers own, as the header declares it.
#[repr(C)]
pub struct aw_text {
    /// The bytes of the text; null for an empty text.
    pub bytes: *mut c_char,
    /// The number of bytes.
    pub len: usize,
}

/// A written unit, as the header declares it.
#[repr(C)]
pub struct aw_written {
    /// The size of this record, for a caller built against another version of the header.
    pub struct_size: u32,
    /// The unit's whole text.
    pub text: aw_text,
    /// The body inside the text.
    pub body: aw_text,
    /// The entry function's name.
    pub entry: aw_text,
    /// The unit's facts as one JSON object, or the refusal record.
    pub facts: aw_text,
}

/// One wing as the door reaches it: its facts and the writer of its units.
pub struct aw_wing {
    /// The wing's stated properties.
    pub facts: &'static WingFacts,
    /// The unit the JSON text describes, written by the wing over a walk of the context.
    pub render: fn(RxCtxPtr, u32, &[u8]) -> Result<Written, Refusal>,
}

/// An empty text.
const EMPTY: aw_text = aw_text {
    bytes: std::ptr::null_mut(),
    len: 0,
};

/// The text handed to the caller, who releases it with `aw_text_free`.
fn owned(text: String) -> aw_text {
    if text.is_empty() {
        return EMPTY;
    }
    let bytes: Box<[u8]> = text.into_bytes().into_boxed_slice();
    let len = bytes.len();
    aw_text {
        bytes: Box::into_raw(bytes).cast::<c_char>(),
        len,
    }
}

/// The status of a refusal: its kind, as the header numbers it.
fn status(refusal: &Refusal) -> c_int {
    match refusal.kind {
        RefusalKind::NotWritten => 1,
        RefusalKind::BadRequest => 2,
        RefusalKind::Fault => 3,
    }
}

/// The refusal as the record `{"kind","reason"}`.
fn record(refusal: &Refusal) -> String {
    let kind = match refusal.kind {
        RefusalKind::NotWritten => "not_written",
        RefusalKind::BadRequest => "bad_request",
        RefusalKind::Fault => "fault",
    };
    Json::Obj(vec![
        ("kind".into(), Json::Str(kind.into())),
        ("reason".into(), Json::Str(refusal.reason.clone())),
    ])
    .to_text()
}

/// The wing's facts record into `out`.
///
/// # Safety
/// `wing` is null or a wing an `aw_wing_<id>` answered; `out` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn aw_wing_facts(wing: *const aw_wing, out: *mut aw_text) -> c_int {
    // SAFETY: the caller states `out` is null or valid for one write.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 2;
    };
    // SAFETY: the caller states `wing` is null or one of the static wings.
    let Some(wing) = (unsafe { wing.as_ref() }) else {
        let why = bad("aw_wing_facts was handed no wing");
        *out = owned(record(&why));
        return status(&why);
    };
    *out = owned(wing.facts.to_json());
    0
}

/// The unit the JSON text `unit` describes, written by `wing` over the walk `walk` of `ctx`, into `out`.
///
/// # Safety
/// `wing` is null or a wing an `aw_wing_<id>` answered; `ctx` is a live context or null; `unit` is null or valid for `unit_len`
/// bytes; `out` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn aw_render(
    wing: *const aw_wing,
    ctx: *mut rx_ctx,
    walk: u32,
    unit: *const c_char,
    unit_len: usize,
    out: *mut aw_written,
) -> c_int {
    // SAFETY: the caller states `out` is null or valid for one write.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 2;
    };
    let answer = |out: &mut aw_written, written: Result<Written, Refusal>| {
        let size = u32::try_from(std::mem::size_of::<aw_written>()).unwrap_or(u32::MAX);
        match written {
            Ok(w) => {
                let facts = owned(render_facts_text(&w.meta, &w.facts));
                *out = aw_written {
                    struct_size: size,
                    text: owned(w.text),
                    body: owned(w.body),
                    entry: owned(w.entry),
                    facts,
                };
                0
            }
            Err(why) => {
                *out = aw_written {
                    struct_size: size,
                    text: EMPTY,
                    body: EMPTY,
                    entry: EMPTY,
                    facts: owned(record(&why)),
                };
                status(&why)
            }
        }
    };
    // SAFETY: the caller states `wing` is null or one of the static wings.
    let Some(wing) = (unsafe { wing.as_ref() }) else {
        return answer(out, Err(bad("aw_render was handed no wing")));
    };
    if unit.is_null() || ctx.is_null() {
        return answer(
            out,
            Err(bad("aw_render was handed no unit text or no context")),
        );
    }
    // SAFETY: the caller states `unit` is valid for `unit_len` bytes.
    let text = unsafe { std::slice::from_raw_parts(unit.cast::<u8>(), unit_len) };
    // SAFETY: the caller states `ctx` is a live context.
    let ctx = unsafe { RxCtxPtr::new(ctx) };
    answer(out, (wing.render)(ctx, walk, text))
}

/// Releases a text the writers answered; a null or empty text is left as it is.
///
/// # Safety
/// `text` is null or a text the door answered and not released since.
#[no_mangle]
pub unsafe extern "C" fn aw_text_free(text: *mut aw_text) {
    // SAFETY: the caller states `text` is null or valid.
    let Some(text) = (unsafe { text.as_mut() }) else {
        return;
    };
    if !text.bytes.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(text.bytes.cast::<u8>(), text.len);
        // SAFETY: the bytes were boxed by `owned` with this length and are released once.
        drop(unsafe { Box::from_raw(slice) });
    }
    *text = EMPTY;
}

/// Releases the texts of a written unit.
///
/// # Safety
/// `written` is null or a record `aw_render` filled and not released since.
#[no_mangle]
pub unsafe extern "C" fn aw_written_free(written: *mut aw_written) {
    // SAFETY: the caller states `written` is null or valid.
    let Some(w) = (unsafe { written.as_mut() }) else {
        return;
    };
    for text in [&mut w.text, &mut w.body, &mut w.entry, &mut w.facts] {
        // SAFETY: each text was answered by the door and is released once.
        unsafe { aw_text_free(text) };
    }
}

/// Writes `answer` into `out` as the header states: the text and 0, or the refusal record and its kind.
fn reply(out: &mut aw_text, answer: Result<String, Refusal>) -> c_int {
    match answer {
        Ok(text) => {
            *out = owned(text);
            0
        }
        Err(why) => {
            *out = owned(record(&why));
            status(&why)
        }
    }
}

/// The `len` bytes at `bytes` as UTF-8 text; null with no bytes is the empty text.
///
/// # Safety
/// `bytes` is null or valid for `len` bytes.
unsafe fn text_of<'a>(bytes: *const c_char, len: usize, what: &str) -> Result<&'a str, Refusal> {
    if bytes.is_null() {
        return if len == 0 {
            Ok("")
        } else {
            Err(bad(format!("{what}: no bytes for a length of {len}")))
        };
    }
    // SAFETY: the caller states `bytes` is valid for `len` bytes.
    let slice = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) };
    std::str::from_utf8(slice).map_err(|_| bad(format!("{what}: not UTF-8 text")))
}

/// The nodes the JSON text `sinks` states: a list of node numbers of `ctx`, each a node the context holds.
fn stated_sinks(ctx: RxCtxPtr, sinks: &str) -> Result<Vec<u32>, Refusal> {
    let wrong = || bad("sinks: a list of node numbers of the context");
    let parsed = Contract::parse(sinks)?;
    let Json::Arr(items) = &parsed.0 else {
        return Err(wrong());
    };
    items
        .iter()
        .map(|item| {
            let node = item
                .int()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(wrong)?;
            held(ctx, node, "sink")
        })
        .collect()
}

/// `node` when the context holds it; else refused by name as `what`.
fn held(ctx: RxCtxPtr, node: u32, what: &str) -> Result<u32, Refusal> {
    let count = safe::node_count(ctx).map_err(refused)?;
    if (node as usize) < count {
        Ok(node)
    } else {
        Err(bad(format!(
            "{what} {node} is not a node of the context, which holds {count}"
        )))
    }
}

/// The planes of the group `group` of a unit whose sinks are `sinks`, before the unit is written, as one JSON object: `group`
/// (its node), `work_arrays` (each `{node, dtype, lanes}`) and `hoisted_planes` (each `{role, name, rank, written}`).
fn group_planes(ctx: RxCtxPtr, sinks: &[u32], group: u32) -> Result<String, Refusal> {
    let group = held(ctx, group, "group")?;
    if !safe::class_is(ctx, group, "Group").map_err(refused)? {
        return Err(bad(format!("group {group} is not a Group node")));
    }
    let number = |n: String| Json::Num(n);
    let work = group::work_arrays(ctx, group)?
        .into_iter()
        .map(|w| {
            Json::Obj(vec![
                ("node".into(), number(w.node.to_string())),
                ("dtype".into(), Json::Str(w.dtype)),
                ("lanes".into(), number(w.lanes.to_string())),
            ])
        })
        .collect();
    let hoisted = group::hoisted_planes(ctx, sinks, group)?
        .into_iter()
        .map(|h| {
            Json::Obj(vec![
                ("role".into(), Json::Str(h.role)),
                ("name".into(), Json::Str(h.name)),
                ("rank".into(), number(h.rank.to_string())),
                ("written".into(), Json::Bool(h.written)),
            ])
        })
        .collect();
    Ok(Json::Obj(vec![
        ("group".into(), number(group.to_string())),
        ("work_arrays".into(), Json::Arr(work)),
        ("hoisted_planes".into(), Json::Arr(hoisted)),
    ])
    .to_text())
}

/// The planes of the group node `group` of `ctx`, for a unit whose sinks the JSON text `sinks` states (see `stated_sinks`),
/// into `out` (see `group_planes`).
///
/// # Safety
/// `ctx` is a live context or null; `sinks` is null or valid for `sinks_len` bytes; `out` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn aw_group_planes(
    ctx: *mut rx_ctx,
    sinks: *const c_char,
    sinks_len: usize,
    group: u32,
    out: *mut aw_text,
) -> c_int {
    // SAFETY: the caller states `out` is null or valid for one write.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 2;
    };
    if ctx.is_null() {
        return reply(out, Err(bad("aw_group_planes was handed no context")));
    }
    // SAFETY: the caller states `ctx` is a live context.
    let ctx = unsafe { RxCtxPtr::new(ctx) };
    // SAFETY: the caller states `sinks` is null or valid for `sinks_len` bytes.
    let answer = unsafe { text_of(sinks, sinks_len, "sinks") }
        .and_then(|sinks| stated_sinks(ctx, sinks))
        .and_then(|sinks| group_planes(ctx, &sinks, group));
    reply(out, answer)
}

/// The layout sizes the JSON text `sizes` states: none for the empty text (the build's own), else exactly five whole numbers
/// of at least 0.
fn stated_sizes(sizes: &str) -> Result<Exports, Refusal> {
    if sizes.is_empty() {
        return Ok(Exports::Derived);
    }
    let wrong =
        || bad("sizes: a list of five whole numbers of at least 0, or no text for the build's own");
    let parsed = Contract::parse(sizes)?;
    let items = parsed.0.arr();
    let mut five = [0u64; 5];
    if items.len() != five.len() {
        return Err(wrong());
    }
    for (slot, item) in five.iter_mut().zip(items) {
        *slot = item
            .int()
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(wrong)?;
    }
    Ok(Exports::Sizes(five))
}

/// The include the exports block needs: the library's layout header, which declares what the block's sizes measure.
const LAYOUT_INCLUDE: &str = "#include \"plugin/gref_layout.h\"\n";

/// The exports block of a library set over the layout sizes the JSON text `sizes` states (see `stated_sizes`), into `out`: the
/// include line the block needs, then the block.
///
/// # Safety
/// `sizes` is null or valid for `sizes_len` bytes; `out` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn aw_exports_block(
    sizes: *const c_char,
    sizes_len: usize,
    out: *mut aw_text,
) -> c_int {
    // SAFETY: the caller states `out` is null or valid for one write.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 2;
    };
    // SAFETY: the caller states `sizes` is null or valid for `sizes_len` bytes.
    let answer = unsafe { text_of(sizes, sizes_len, "sizes") }
        .and_then(stated_sizes)
        .and_then(|sizes| exports(&sizes, LIBRARY_SIZES))
        .map(|block| format!("{LAYOUT_INCLUDE}{block}"));
    reply(out, answer)
}

/// The companions the JSON text states: a list of pairs `[correction plane, plane it corrects]`; the empty text is none.
fn correction_pairs(text: &str) -> Result<Vec<(String, String)>, Refusal> {
    if text.is_empty() {
        return Ok(vec![]);
    }
    let pair = |item: &Json| match item.arr() {
        [correction, corrected] => correction
            .str()
            .zip(corrected.str())
            .map(|(a, b)| (a.to_string(), b.to_string())),
        _ => None,
    };
    Contract::parse(text)?
        .0
        .arr()
        .iter()
        .map(|item| {
            pair(item).ok_or_else(|| {
                bad("companions: a pair of two texts, [correction plane, plane it corrects]")
            })
        })
        .collect()
}

/// The author-form text of the kernel `name` whose statements are the `n` nodes at `nodes` of `ctx`, with the companions the
/// JSON text states (see `correction_pairs`), into `out`.
///
/// # Safety
/// `ctx` is a live context or null; `nodes` is null or valid for `n` nodes; `name` is null or NUL-terminated; `companions` is
/// null or valid for `companions_len` bytes; `out` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn aw_author_text(
    ctx: *mut rx_ctx,
    nodes: *const u32,
    n: usize,
    name: *const c_char,
    companions: *const c_char,
    companions_len: usize,
    out: *mut aw_text,
) -> c_int {
    // SAFETY: the caller states `out` is null or valid for one write.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 2;
    };
    if ctx.is_null() || name.is_null() || (nodes.is_null() && n > 0) {
        return reply(
            out,
            Err(bad(
                "aw_author_text was handed no context, no name or no nodes for a count of nodes",
            )),
        );
    }
    let roots: &[u32] = if n == 0 {
        &[]
    } else {
        // SAFETY: the caller states `nodes` is valid for `n` nodes.
        unsafe { std::slice::from_raw_parts(nodes, n) }
    };
    // SAFETY: the caller states `name` is NUL-terminated.
    let name = unsafe { CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| bad("name: not UTF-8 text"));
    // SAFETY: the caller states `companions` is null or valid for `companions_len` bytes.
    let pairs =
        unsafe { text_of(companions, companions_len, "companions") }.and_then(correction_pairs);
    let answer = name.and_then(|name| {
        // SAFETY: the caller states `ctx` is a live context.
        let ctx = unsafe { RxCtxPtr::new(ctx) };
        crate::author::kernel_text(ctx, roots, name, &pairs?)
    });
    reply(out, answer)
}
