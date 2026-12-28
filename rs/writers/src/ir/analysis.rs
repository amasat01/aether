//! Questions about the IR that the host wing asks. Each is a C function of the wings library,
//! declared here and resolved
//! when the final binary is linked; the wing ports none of them. Handles are those of the walk's
//! context.
use crate::ir::refused;
use aether_contract::refuse::{fault, nib, Refusal, RefusalKind};
use aether_contract::types::{Form, FormSettings, SinkPolicy};
use aether_contract::wing::WingFacts;
use raptor_door::decl::{rw_held_stage, rx_ctx};
use raptor_door::decl::{RW_HELD_CONTIGUOUS, RW_HELD_ELEMENT_MAJOR, RW_HELD_ONCE, RW_HELD_SAMPLE};
use raptor_door::decl::{RW_HELD_STORES_PLAIN, RW_HELD_STORES_SLICED};
use raptor_door::decl::{RX_OK, RX_TRUNC};
use raptor_door::safe::{self, RxCtxPtr};
use std::ffi::{c_char, c_int, CString};

pub use super::runtime_names;

/// One placed plane, as the wings answer it: the leaf that names it, its layout and width.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PlaneRow {
    /// The plane the target writes.
    plane: u32,
    /// The layout class of the target.
    layout: c_int,
    /// The width of the target in values.
    width: i64,
}

/// The key run of a sink, as the wings answer it (`found` 0: none).
#[repr(C)]
#[derive(Default)]
pub struct KeyRun {
    /// Whether a target was found.
    found: c_int,
    /// The form of the run.
    form: c_int,
    /// The width of the run.
    width: i64,
    /// Whether the run is blocked.
    block: c_int,
}

/// The name a node carries, as plain text.
fn name_of(ctx: RxCtxPtr, node: u32) -> Result<String, Refusal> {
    let name = crate::ir::spelled_text(ctx, node, "name")?;
    name.ok_or_else(|| fault(format!("node {node} has no name")))
}

extern "C" {
    /// Whether the lanes of a tile may run side by side over the walk (`*out` is 0 or 1).
    pub fn rw_cpu_lane_form_access(ctx: *mut rx_ctx, walk: u32, out: *mut c_int) -> c_int;
    /// The top-level loops the host runs interchanged, in walk order.
    pub fn rw_cpu_interchanged_loops(
        ctx: *mut rx_ctx,
        walk: u32,
        unroll_limit: i64,
        buf: *mut u32,
        cap: usize,
        n: *mut usize,
    ) -> c_int;
    /// Whether the node is a call of a library function (`*out` is 0 or 1).
    pub fn rw_cost_is_library_call(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether the node is a linear-algebra node of any kind (`*out` is 0 or 1); which kinds branch
    /// per sample is the writer's.
    pub fn rw_linalg_is_linalg(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether a dispatch node renders as a switch (`*out` is 0 or 1).
    pub fn rw_dispatch_switch_form(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether the walk promotes the lookup plane of that name to a parameter cell (`*out` is 0 or
    /// 1).
    pub fn rw_ir_param_plane(
        ctx: *mut rx_ctx,
        walk: u32,
        name: *const c_char,
        out: *mut c_int,
    ) -> c_int;
    /// The walk's companions as lines `companion=target`, in the walk's order, by the caller-buffer
    /// protocol.
    /// The key run of one keyed sink of the kernel with the given sinks: "none" or "<form> <width>
    /// <block 0|1>".
    fn rw_key_run_in_kernel(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        nsinks: usize,
        sink: u32,
        run_max: i64,
        block_run: i64,
        out: *mut KeyRun,
    ) -> c_int;
    /// Whether one trip of the loop is safe to run and discard for a stopped sample (`*out` is 0 or
    /// 1).
    pub fn rw_loops_speculative_step(ctx: *mut rx_ctx, lp: u32, out: *mut c_int) -> c_int;
    /// Whether the node places a value in a plane (`*out` is 0 or 1).
    pub fn rw_wide_is_resident(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether the node names a scratch plane the runtime made (`*out` is 0 or 1).
    pub fn rw_wide_is_tiled(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether the node names a plane a placement writes (`*out` is 0 or 1).
    pub fn rw_wide_is_scratch(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// Whether the node is the launch-start value of a vector mutable (`*out` is 0 or 1).
    pub fn rw_wide_is_prior(ctx: *mut rx_ctx, node: u32, out: *mut c_int) -> c_int;
    /// How element k of a rank-1 node is read: "proxy", "input", "parts", "splat", "elementwise" or
    /// "none".
    pub fn rw_wide_element_kind(ctx: *mut rx_ctx, node: u32, kind: *mut c_int) -> c_int;
    /// Whether a vector is reads of one plane at lead.., base + start + k * step (`found` is 0 or 1).
    pub fn rw_wide_gather(ctx: *mut rx_ctx, node: u32, out: *mut GatherAnswer) -> c_int;
    /// The placements of the given nodes (loop bodies included) as lines `plane resident layout
    /// width`, by plane name.
    pub fn rw_wide_record(
        ctx: *mut rx_ctx,
        order: *const u32,
        n: usize,
        rows: *mut PlaneRow,
        cap: usize,
        count: *mut usize,
    ) -> c_int;
    /// Whether each node is proven equal over every aligned run of `warp` lanes (`flags` holds one
    /// int per node).
    pub fn rw_lanes_warp_uniform(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        nsinks: usize,
        warp: *const i64,
        nodes: *const u32,
        nnodes: usize,
        flags: *mut c_int,
    ) -> c_int;
    /// Whether the node is spelled as its runtime twin; `form` is "auto", "rolled" or "static"
    /// (`*out` is 0 or 1).
    pub fn rw_fold_rolled(
        ctx: *mut rx_ctx,
        node: u32,
        fold_min: *const i64,
        form: *const c_char,
        out: *mut c_int,
    ) -> c_int;
    /// The class the held plan gives the node under the sinks (`*class`, the `RW_HELD_CLASS_*` codes of `raptor_wings.h`).
    fn rw_held_class(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        nsinks: usize,
        stage: *const rw_held_stage,
        node: u32,
        class: *mut i32,
    ) -> c_int;
    /// The nodes and everything inside their loop bodies, in order.
    pub fn rw_loops_flat(
        ctx: *mut rx_ctx,
        nodes: *const u32,
        n: usize,
        buf: *mut u32,
        cap: usize,
        count: *mut usize,
    ) -> c_int;
    /// The target of a compensated sink: a struct (found, own column) and its name by the caller-
    /// buffer protocol.
    fn rw_split_compensated_target(
        ctx: *mut rx_ctx,
        sink_id: *const c_char,
        compensation: *const c_char,
        returned_slot: *const c_char,
        output_names: *const c_char,
        sinks: *const u32,
        nsinks: usize,
        out: *mut CompensatedTarget,
        name_buf: *mut c_char,
        cap: usize,
        len: *mut usize,
    ) -> c_int;
    /// The branch-mix plane of a dispatch, "<dispatch_name>_mix", by the caller-buffer protocol.

    /// The sinks of a boxed entry: each sink once per lane of the box, as copies made in the
    /// context (which must declare
    /// the box_store kind). `buf` holds `nsinks * lanes` nodes.
    fn rw_box_boxed_sinks(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        nsinks: usize,
        axis: usize,
        lanes: usize,
        stride: i64,
        buf: *mut u32,
        cap: usize,
        count: *mut usize,
    ) -> c_int;
    /// The sinks with every least-squares node lowered to a factorisation and its solve (`buf`
    /// holds `nsinks` nodes;
    /// `*changed` is 0 when the sinks come back as given). `max_dim` is null when the target states
    /// none.
    fn rw_lstsq_lowered(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        nsinks: usize,
        max_dim: *const i64,
        buf: *mut u32,
        cap: usize,
        count: *mut usize,
        changed: *mut c_int,
    ) -> c_int;
}

/// The refusal a non-OK status stands for: the reason is the text the context holds.
fn refusal(ctx: RxCtxPtr, what: &str, st: c_int) -> Refusal {
    let mut refused = refused(safe::failed(ctx, st));
    refused.reason = format!("analysis {what} refused ({st}): {}", refused.reason);
    refused
}

/// How a slot of this role crosses the launch boundary: "GRefMirror", "ScalarHandle" or "value".
pub fn mirror_of(role: &str, _dtype: &str, rank: usize) -> Result<String, Refusal> {
    aether_contract::names::mirror_of(role, rank).map(String::from)
}

/// The layout of `rw_compensated_target` in raptor_wings.h.
#[repr(C)]
struct CompensatedTarget {
    /// Whether a compensated target was found.
    found: c_int,
    /// Whether the target is the kind's own column.
    own_column: c_int,
}

/// The text a two-call text export answers (the length first, then the text), or the refusal.
fn text(
    ctx: RxCtxPtr,
    what: &str,
    call: impl Fn(*mut c_char, usize, *mut usize) -> c_int,
) -> Result<String, Refusal> {
    let mut len = 0usize;
    let st = call(std::ptr::null_mut(), 0, &mut len);
    if st == RX_OK {
        return Ok(String::new());
    }
    if st != RX_TRUNC {
        return Err(refusal(ctx, what, st));
    }
    let mut buf = vec![0u8; len + 1];
    let st = call(buf.as_mut_ptr() as *mut c_char, len + 1, &mut len);
    if st != RX_OK {
        return Err(refusal(ctx, what, st));
    }
    buf.truncate(len);
    String::from_utf8(buf).map_err(fault)
}

/// A yes-or-no answer of the analyses, or the refusal.
fn flag(ctx: RxCtxPtr, what: &str, f: impl Fn(*mut c_int) -> c_int) -> Result<bool, Refusal> {
    let mut out: c_int = 0;
    let st = f(&mut out);
    if st == RX_OK {
        Ok(out != 0)
    } else {
        Err(refusal(ctx, what, st))
    }
}

/// A list answer of the analyses, or the refusal.
fn list<T: Copy + Default>(
    ctx: RxCtxPtr,
    what: &str,
    f: impl Fn(*mut T, usize, *mut usize) -> c_int,
) -> Result<Vec<T>, Refusal> {
    let mut n = 0usize;
    let st = f(std::ptr::null_mut(), 0, &mut n);
    if st == RX_OK {
        return Ok(vec![]);
    }
    if st != RX_TRUNC {
        return Err(refusal(ctx, what, st));
    }
    let mut buf = vec![T::default(); n];
    let st = f(buf.as_mut_ptr(), n, &mut n);
    if st != RX_OK {
        return Err(refusal(ctx, what, st));
    }
    buf.truncate(n);
    Ok(buf)
}

/// Whether the walk is written in lane form.
pub fn lane_form_access(ctx: RxCtxPtr, walk: u32) -> Result<bool, Refusal> {
    flag(ctx, "lane_form_access", |o| unsafe {
        rw_cpu_lane_form_access(ctx.raw(), walk, o)
    })
}
/// The top-level loops the host runs interchanged.
pub fn interchanged_loops(ctx: RxCtxPtr, walk: u32) -> Result<Vec<u32>, Refusal> {
    list(ctx, "interchanged_loops", |b, c, n| unsafe {
        rw_cpu_interchanged_loops(
            ctx.raw(),
            walk,
            aether_contract::names::UNROLL_LIMIT,
            b,
            c,
            n,
        )
    })
}
/// The whole kernel's nodes and everything inside their loop bodies, in order.
pub fn kernel_nodes(ctx: RxCtxPtr, walk: u32) -> Result<Vec<u32>, Refusal> {
    loops_flat(ctx, &safe::walk_order(ctx, walk).map_err(refused)?)
}
/// Whether the node is a call into the math library.
pub fn is_library_call(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_library_call", |o| unsafe {
        rw_cost_is_library_call(ctx.raw(), node, o)
    })
}
/// Whether the loop's step is speculative.
pub fn speculative_step(ctx: RxCtxPtr, lp: u32) -> Result<bool, Refusal> {
    flag(ctx, "speculative_step", |o| unsafe {
        rw_loops_speculative_step(ctx.raw(), lp, o)
    })
}
/// Whether the node's value stays resident.
pub fn is_resident(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_resident", |o| unsafe {
        rw_wide_is_resident(ctx.raw(), node, o)
    })
}
/// Whether the node is tiled.
pub fn is_tiled(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_tiled", |o| unsafe {
        rw_wide_is_tiled(ctx.raw(), node, o)
    })
}
/// Whether the node is a scratch plane.
pub fn is_scratch(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_scratch", |o| unsafe {
        rw_wide_is_scratch(ctx.raw(), node, o)
    })
}
/// Whether the node is a prior read.
pub fn is_prior(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_prior", |o| unsafe {
        rw_wide_is_prior(ctx.raw(), node, o)
    })
}
/// How element k of a rank-1 node is read: "proxy", "input", "parts", "splat", "elementwise" or
/// "none".
pub fn element_kind(ctx: RxCtxPtr, node: u32) -> Result<String, Refusal> {
    let mut kind: c_int = 0;
    let st = unsafe { rw_wide_element_kind(ctx.raw(), node, &mut kind) };
    if st != RX_OK {
        return Err(refusal(ctx, "element_kind", st));
    }
    let words = ["none", "proxy", "input", "parts", "splat", "elementwise"];
    Ok(words.get(kind as usize).unwrap_or(&"none").to_string())
}
/// The width of each plane the placements of the given nodes (loop bodies included) write, by plane
/// name.
pub fn plane_widths(ctx: RxCtxPtr, nodes: &[u32]) -> Result<Vec<(String, usize)>, Refusal> {
    let rows: Vec<PlaneRow> = list(ctx, "plane_widths", |b, c, n| unsafe {
        rw_wide_record(ctx.raw(), nodes.as_ptr(), nodes.len(), b, c, n)
    })?;
    rows.iter()
        .map(|row| Ok((name_of(ctx, row.plane)?, row.width as usize)))
        .collect()
}

/// Whether each of the nodes is proven equal over every aligned run of `warp` lanes of the kernel
/// with these sinks.
pub fn warp_uniform(
    ctx: RxCtxPtr,
    sinks: &[u32],
    warp: Option<i64>,
    nodes: &[u32],
) -> Result<Vec<bool>, Refusal> {
    let mut flags = vec![0 as c_int; nodes.len()];
    let run = warp.unwrap_or(0);
    let st = unsafe {
        rw_lanes_warp_uniform(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            if warp.is_some() {
                &run
            } else {
                std::ptr::null()
            },
            nodes.as_ptr(),
            nodes.len(),
            flags.as_mut_ptr(),
        )
    };
    if st != RX_OK {
        return Err(refusal(ctx, "warp_uniform", st));
    }
    Ok(flags.into_iter().map(|x| x != 0).collect())
}

/// Whether a fold or product is spelled as its runtime twin under the form setting and the fold
/// threshold.
pub fn fold_rolled(ctx: RxCtxPtr, node: u32, fold_min: i64, form: &str) -> Result<bool, Refusal> {
    let form = CString::new(form).map_err(fault)?;
    flag(ctx, "fold_rolled", |o| unsafe {
        rw_fold_rolled(ctx.raw(), node, &fold_min, form.as_ptr(), o)
    })
}

/// Where the held plan has a matrix above the thread's limit live, as the wings name it under the sinks a writer writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lives {
    /// A value the plan does not decide: of rank below two, or of at most the thread's limit of elements.
    Thread,
    /// Read where it lies: an input or team plane, a placed vector or a table.
    Memory,
    /// Written into the plane of its one reader.
    Straight,
    /// Computed at each reader's index inside that reader's element loop.
    AtReader,
    /// A transpose a product reads, passed to the product as its view of the operand.
    View,
    /// In the sample's slice of a held plane, or in need of one.
    Held,
    /// A factorisation the thread keeps.
    Factor,
    /// In an array of the host body's own frame, with no resident, leaf or plane.
    Frame,
    /// A product whose one use is an arm of a per-sample select against a constant stored whole into an output (or that select):
    /// it has no plane, and is written into the store's slice when the condition picks it.
    SelectStore,
}

/// How a unit's lanes are grouped, as far as the frame of its body is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grouping {
    /// No group: one iteration of the body is one sample's.
    None,
    /// A group of a count or of axes of lanes: a per-sample value made in one phase is read in another lane loop.
    Lanes,
    /// A group over the lanes of a key: one serial iteration per key holds the key's whole run.
    Key,
}

/// The stage a unit's held values are planned and classed for, the one record both door calls take: a stage that runs once
/// ranges over the run, every other over the samples; its held planes are element-major exactly when the wing runs one sample
/// per thread and the unit is not a team stage. The frame the body gives the stage is the build's `held_frame_bytes` for a
/// whole unit over the samples with no group, that less the group's local scratch for a unit over keys, and none for any
/// other form, for a wing that runs one sample per thread and for a build that states none.
pub fn held_stage(
    facts: &WingFacts,
    form: &Form,
    settings: &FormSettings,
    (grouping, sink): (Grouping, &SinkPolicy),
) -> rw_held_stage {
    let element_major = facts.sample_per_thread && !matches!(form, Form::TeamStage(_));
    let budget = settings.held_frame_bytes.unwrap_or(0);
    let frame_bytes = match (form, grouping) {
        _ if facts.sample_per_thread => 0,
        (Form::Plain, Grouping::None) => budget,
        (Form::Plain, Grouping::Key) => {
            (budget - settings.group_local_scratch_bytes.unwrap_or(0)).max(0)
        }
        _ => 0,
    };
    rw_held_stage {
        unit: if matches!(form, Form::Once) {
            RW_HELD_ONCE
        } else {
            RW_HELD_SAMPLE
        },
        layout: if element_major {
            RW_HELD_ELEMENT_MAJOR
        } else {
            RW_HELD_CONTIGUOUS
        },
        frame_bytes,
        stores: if stores_are_plain(form, grouping, sink) {
            RW_HELD_STORES_PLAIN
        } else {
            RW_HELD_STORES_SLICED
        },
    }
}

/// Whether every whole store of a stage is spelled `target[i]`, the sample's slice of its plane. The own-column store
/// (`body/stores/sinks.rs` `store`) writes that form alone in a plain unit with no group and no compensated policy; a team stage,
/// fused lanes, a warp stage and a stage that runs once write their stores another way, a group's pointer outputs are written
/// through the lane pointer, and a compensated policy stores through its correction plane. The held plan is told the same fact.
pub fn stores_are_plain(form: &Form, grouping: Grouping, sink: &SinkPolicy) -> bool {
    matches!(form, Form::Plain)
        && grouping == Grouping::None
        && !matches!(sink, SinkPolicy::Compensated { .. })
}

/// The guard of a product or select of class `SelectStore`: the select, the store of its value, and the arm the product is.
#[derive(Clone, Copy, Debug)]
pub struct Guard {
    /// The select, a node of the sinks.
    pub select: u32,
    /// The store of the select's whole value.
    pub store: u32,
    /// Whether the product is the select's value on a true condition (1) or on a false one (2).
    pub arm: i32,
}

/// The guard the held plan gives `node`, a product or select of class `SelectStore` under `sinks`, planned for `stage`.
///
/// # Errors
/// The wings' refusal: the node has another class.
pub fn held_guard(
    ctx: RxCtxPtr,
    sinks: &[u32],
    stage: &rw_held_stage,
    node: u32,
) -> Result<Guard, Refusal> {
    let mut guard = raptor_door::decl::rw_held_guard {
        select: 0,
        store: 0,
        arm: 0,
    };
    // SAFETY: the context is live, `sinks` is valid for its length, `stage` for one read and `guard` for one write.
    let status = unsafe {
        raptor_door::decl::rw_held_guard_of(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            stage,
            node,
            &mut guard,
        )
    };
    if status != RX_OK {
        return Err(refusal(ctx, "held_guard", status));
    }
    Ok(Guard {
        select: guard.select,
        store: guard.store,
        arm: guard.arm,
    })
}

/// The `Group` node among the unit's sinks, if there is one. A unit with no walk (`walk` is `u32::MAX`) has none: its sinks are
/// not nodes of this context, and the render refuses it by name.
///
/// # Errors
/// The wings' refusal.
pub fn group_sink(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &aether_contract::types::Unit,
) -> Result<Option<u32>, Refusal> {
    if walk == u32::MAX {
        return Ok(None);
    }
    for &sink in &unit.sinks {
        if safe::class_is(ctx, sink, "Group").map_err(refused)? {
            return Ok(Some(sink));
        }
    }
    Ok(None)
}

/// The grouping of the unit: that of the group among its sinks, if it has one.
///
/// # Errors
/// A group of a membership no writer knows.
pub fn grouping_of(
    ctx: RxCtxPtr,
    walk: u32,
    unit: &aether_contract::types::Unit,
) -> Result<Grouping, Refusal> {
    let Some(group) = group_sink(ctx, walk, unit)? else {
        return Ok(Grouping::None);
    };
    Ok(
        match safe::text_field(ctx, group, "membership")
            .map_err(refused)?
            .as_str()
        {
            "key" => Grouping::Key,
            _ => Grouping::Lanes,
        },
    )
}

/// The class the held plan gives `node` under `sinks`, planned for `stage`.
///
/// # Errors
/// The wings' refusal, or a class this build does not know.
pub fn held_class(
    ctx: RxCtxPtr,
    sinks: &[u32],
    stage: &rw_held_stage,
    node: u32,
) -> Result<Lives, Refusal> {
    let mut class = -1;
    // SAFETY: the context is live, `sinks` is valid for its length, `stage` for one read and `class` for one write.
    let status = unsafe {
        rw_held_class(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            stage,
            node,
            &mut class,
        )
    };
    if status != RX_OK {
        return Err(refusal(ctx, "held_class", status));
    }
    match class {
        0 => Ok(Lives::Thread),
        1 => Ok(Lives::Memory),
        2 => Ok(Lives::Straight),
        3 => Ok(Lives::AtReader),
        4 => Ok(Lives::View),
        5 => Ok(Lives::Held),
        6 => Ok(Lives::Factor),
        7 => Ok(Lives::Frame),
        8 => Ok(Lives::SelectStore),
        other => Err(fault(format!(
            "the held plan gave node {node} the unknown class {other}"
        ))),
    }
}

/// The gather the wings answer (`found` 0: none), as `raptor_wings_front.h` states it.
#[repr(C)]
#[derive(Default)]
pub struct GatherAnswer {
    /// Whether the vector is a run of reads.
    found: c_int,
    /// The plane the run is over.
    plane: u32,
    /// The base of the running index, `u32::MAX` when it has none.
    base: u32,
    /// The first running index.
    start: i64,
    /// The distance between running indexes.
    step: i64,
    /// Whether the run is clamped.
    clamped: c_int,
    /// How many lead nodes `lead` holds.
    nlead: usize,
    /// The index nodes ahead of the running index.
    lead: [u32; 8],
}

/// A vector that is the reads of one plane at `lead.., base + start + k * step`: the running index is the last one.
pub struct Gather {
    /// The plane the run is over.
    pub plane: u32,
    /// The index nodes ahead of the running index, shared by every read of the run (none for a plane read at one index).
    pub lead: Vec<u32>,
    /// The base of the running index, when it has one.
    pub base: Option<u32>,
    /// The first running index.
    pub start: i64,
    /// The distance between running indexes.
    pub step: i64,
    /// Whether the run is clamped to the plane.
    pub clamped: bool,
}
/// The run of reads a vector is, when it is one.
pub fn gather(ctx: RxCtxPtr, node: u32) -> Result<Option<Gather>, Refusal> {
    let mut answer = GatherAnswer::default();
    let st = unsafe { rw_wide_gather(ctx.raw(), node, &mut answer) };
    if st != RX_OK {
        return Err(refusal(ctx, "gather", st));
    }
    Ok((answer.found != 0).then(|| Gather {
        plane: answer.plane,
        lead: answer.lead[..answer.nlead].to_vec(),
        base: (answer.base != u32::MAX).then_some(answer.base),
        start: answer.start,
        step: answer.step,
        clamped: answer.clamped != 0,
    }))
}
/// The nodes and everything inside their loop bodies, in order.
pub fn loops_flat(ctx: RxCtxPtr, nodes: &[u32]) -> Result<Vec<u32>, Refusal> {
    list(ctx, "loops_flat", |b, c, n| unsafe {
        rw_loops_flat(ctx.raw(), nodes.as_ptr(), nodes.len(), b, c, n)
    })
}
/// Whether the node is a linear-algebra call.
pub fn is_linalg(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "is_linalg", |o| unsafe {
        rw_linalg_is_linalg(ctx.raw(), node, o)
    })
}
/// Whether the node's switch is written as a switch.
pub fn switch_form(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    flag(ctx, "switch_form", |o| unsafe {
        rw_dispatch_switch_form(ctx.raw(), node, o)
    })
}
/// Whether the walk has a parameter plane of that name.
pub fn param_plane(ctx: RxCtxPtr, walk: u32, name: &str) -> Result<bool, Refusal> {
    let n = CString::new(name).map_err(fault)?;
    flag(ctx, "param_plane", |o| unsafe {
        rw_ir_param_plane(ctx.raw(), walk, n.as_ptr(), o)
    })
}
/// The companion pairs of the walk: (the correction plane, the plane it corrects), as the IR states them.
pub fn companions(ctx: RxCtxPtr, walk: u32) -> Result<Vec<(String, String)>, Refusal> {
    super::companion_pairs(safe::walk_accum_companions(ctx, walk))
}

/// The correction plane of the compensated accumulate into `plane`, among the `pairs` the walk states: the plane the declaration
/// names, whatever it is called. A plane the pairs do not hold is refused by name.
pub fn correction_plane(pairs: &[(String, String)], plane: &str) -> Result<String, Refusal> {
    pairs
        .iter()
        .find(|(_, corrected)| corrected == plane)
        .map(|(correction, _)| correction.clone())
        .ok_or_else(|| {
            nib(format!(
                "a compensated accumulate into {plane} whose correction plane the walk does not state"
            ))
        })
}

/// The key run of a sink: its form, or none when keys are not proven to run.
pub fn key_run(
    ctx: RxCtxPtr,
    sinks: &[u32],
    sink: u32,
    run_max: i64,
    block_run: i64,
) -> Result<Option<(String, u32, bool)>, Refusal> {
    let mut run = KeyRun::default();
    let st = unsafe {
        rw_key_run_in_kernel(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            sink,
            run_max,
            block_run,
            &mut run,
        )
    };
    if st != RX_OK {
        return Err(aether_contract::refuse::nib("needs analysis key_run"));
    }
    let form = ["none", "proven", "sorted", "tested"]
        .get(run.form as usize)
        .copied();
    Ok((run.found != 0).then(|| {
        (
            form.unwrap_or("none").to_string(),
            run.width as u32,
            run.block != 0,
        )
    }))
}

/// The compensated target of a kernel's sinks: its name and whether it is the sample's own column;
/// `None` when there is
/// none. Refuses (the door's message) when the outputs do not name exactly one target.
pub fn compensated_target(
    ctx: RxCtxPtr,
    compensation: &str,
    slot: Option<&str>,
    names: &[String],
    sinks: &[u32],
) -> Result<Option<(String, bool)>, Refusal> {
    let (id, comp) = (
        CString::new("compensated").map_err(fault)?,
        CString::new(compensation).map_err(fault)?,
    );
    let slot_c = slot.map(CString::new).transpose().map_err(fault)?;
    let names_c = CString::new(names.join("\n")).map_err(fault)?;
    let raw = std::cell::Cell::new(CompensatedTarget {
        found: 0,
        own_column: 0,
    });
    let name = text(ctx, "compensated_target", |b, c, n| unsafe {
        rw_split_compensated_target(
            ctx.raw(),
            id.as_ptr(),
            comp.as_ptr(),
            slot_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            names_c.as_ptr(),
            sinks.as_ptr(),
            sinks.len(),
            raw.as_ptr(),
            b,
            c,
            n,
        )
    })?;
    let target = raw.into_inner();
    Ok((target.found != 0).then_some((name, target.own_column != 0)))
}

/// The sinks of a boxed entry for a box of `lanes` lanes along sample axis `axis`, `stride` flat
/// samples apart.
pub fn boxed_sinks(
    ctx: RxCtxPtr,
    sinks: &[u32],
    axis: usize,
    lanes: usize,
    stride: i64,
) -> Result<Vec<u32>, Refusal> {
    let mut buf = vec![0u32; sinks.len() * lanes];
    let mut count = 0usize;
    let st = unsafe {
        rw_box_boxed_sinks(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            axis,
            lanes,
            stride,
            buf.as_mut_ptr(),
            buf.len(),
            &mut count,
        )
    };
    if st != RX_OK {
        return Err(refused(safe::failed(ctx, st)));
    }
    buf.truncate(count);
    Ok(buf)
}

/// The kernel's sinks with the least-squares nodes lowered, or `None` when there is nothing to
/// lower. `max_dim` is the
/// target's largest dimension one sample factors alone.
pub fn lowered_sinks(
    ctx: RxCtxPtr,
    sinks: &[u32],
    max_dim: Option<i64>,
) -> Result<Option<Vec<u32>>, Refusal> {
    let mut buf = vec![0u32; sinks.len()];
    let (mut count, mut changed) = (0usize, 0 as c_int);
    let limit = max_dim.unwrap_or(0);
    let st = unsafe {
        rw_lstsq_lowered(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            if max_dim.is_some() {
                &limit
            } else {
                std::ptr::null()
            },
            buf.as_mut_ptr(),
            buf.len(),
            &mut count,
            &mut changed,
        )
    };
    if st != RX_OK {
        let reason = format!("least squares ({})", safe::last_error(ctx));
        return Err(match refused(safe::failed(ctx, st)).kind {
            RefusalKind::NotWritten => aether_contract::refuse::nib(reason),
            kind => Refusal { kind, reason },
        });
    }
    buf.truncate(count);
    Ok((changed != 0).then_some(buf))
}
