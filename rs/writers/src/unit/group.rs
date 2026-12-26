//! A group of lanes as every wing reads it: the group among a unit's sinks, its lanes (`Lanes`), its plan of phases, scratch
//! planes and combines (`Plan`), the planes its loops hoist and the work arrays of its reduces and scans. Each wing writes the
//! group's body from these.
use crate::body::scratch::{place_of, Place};
use crate::ir::refused;
use crate::kind::GroupOrder;
use crate::spell::group::{
    reduce_bind, reduce_fold, scan_lines, Association, KEY_ORDER, KEY_STARTS, TREE_LANES,
};
use crate::unit::wing::WingView;
use aether_contract::names::binding_name;
use aether_contract::names::work_array;
use aether_contract::refuse::{fault, not_written, Refusal};
use aether_contract::types::Unit;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The indent of the statements of the group loop.
pub const GROUP_INDENT: &str = "        ";
/// The indent of the statements inside a phase loop: the lane's binding and the phase's body.
pub const LOOP_INDENT: &str = "            ";

/// The `Group` node among the unit's sinks, if there is one. A unit with no walk (`walk` is `u32::MAX`) has none: its sinks are
/// not nodes of this context, and the render refuses it by name.
pub fn of(ctx: RxCtxPtr, walk: u32, unit: &Unit) -> Result<Option<u32>, Refusal> {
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

/// One sample axis of the launch: its extent, its stride (samples between two neighbours along it) and whether it spans a group.
pub struct Axis {
    /// The text of the extent.
    extent: String,
    /// The text of the stride.
    stride: String,
    /// Whether the axis is one of those that span a group.
    spanned: bool,
}

/// How the lanes of a group are found.
pub enum Lanes {
    /// `N` consecutive lanes from `group * N`.
    Count(i64),
    /// The lanes along the spanned axes of the grid.
    Axes(Vec<Axis>),
    /// The lanes of one key, found through the runtime's order of the lanes by key; the largest run the group states, if any.
    Key(Option<i64>),
}

/// Why a unit's group is not written for its backend.
fn unwritten(wing: WingView, unit: &Unit, what: &str) -> Refusal {
    let backend = &wing.facts.name;
    not_written(format!(
        "{:?}: {what} is not written on the {backend} yet",
        unit.name
    ))
}

/// The product of the texts of `factors`, `1` for none.
fn product(factors: &[&str]) -> String {
    if factors.is_empty() {
        "1".to_string()
    } else {
        factors.join(" * ")
    }
}

/// The sample axes of an `axes` group, from the group's grid: the extents (a run-time extent is the launch's samples over the others)
/// and strides in sample order, and which axes span a group.
fn grid_axes(
    ctx: RxCtxPtr,
    group: u32,
    unit: &Unit,
    wing: WingView,
) -> Result<(Vec<Axis>, String), Refusal> {
    let grid = safe::field_axes(ctx, group, "grid")
        .map_err(refused)?
        .unwrap_or_default();
    let named = safe::field_names(ctx, group, "axes")
        .map_err(refused)?
        .unwrap_or_default();
    let fixed: i64 = grid.iter().filter_map(|(_, e)| *e).product();
    if grid.iter().filter(|(_, e)| e.is_none()).count() > 1 {
        return Err(unwritten(
            wing,
            unit,
            "a group over a launch with two run-time sample axes",
        ));
    }
    let extents: Vec<String> = grid
        .iter()
        .map(|(_, e)| e.map_or_else(|| format!("(nSamples / {fixed})"), |e| e.to_string()))
        .collect();
    let axes: Vec<Axis> = grid
        .iter()
        .enumerate()
        .map(|(k, (label, _))| {
            let later: Vec<&str> = extents[k + 1..].iter().map(String::as_str).collect();
            Axis {
                extent: extents[k].clone(),
                stride: product(&later),
                spanned: named.contains(label),
            }
        })
        .collect();
    let size = {
        let spanned: Vec<&str> = axes
            .iter()
            .filter(|a| a.spanned)
            .map(|a| a.extent.as_str())
            .collect();
        product(&spanned)
    };
    Ok((axes, size))
}

/// The statements that set `hawk_base` (the first place of the key's run in the order) and `hawk_size` for the group `hawk_g` of
/// a group by key.
pub fn key_run_lines() -> Vec<String> {
    vec![
        format!("{GROUP_INDENT}const std::int64_t hawk_base = {KEY_STARTS}[hawk_g];"),
        format!(
            "{GROUP_INDENT}const std::int64_t hawk_size = {KEY_STARTS}[hawk_g + 1] - hawk_base;"
        ),
    ]
}

/// The statements that set `hawk_base` (the lane of rank 0) and `hawk_size` for the group `hawk_g` of an `axes` group.
pub fn axes_group_lines(axes: &[Axis], size: &str) -> Vec<String> {
    let others: Vec<&Axis> = axes.iter().filter(|a| !a.spanned).collect();
    let mut terms = vec![];
    for (j, axis) in others.iter().enumerate() {
        let inner: Vec<&str> = others[j + 1..].iter().map(|a| a.extent.as_str()).collect();
        let divided = if inner.is_empty() {
            "hawk_g".to_string()
        } else {
            format!("hawk_g / ({})", product(&inner))
        };
        let coordinate = if j == 0 {
            divided
        } else {
            format!("({divided}) % {}", axis.extent)
        };
        terms.push(format!("({coordinate}) * {}", axis.stride));
    }
    let base = if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    };
    vec![
        format!("{GROUP_INDENT}const std::int64_t hawk_base = {base};"),
        format!("{GROUP_INDENT}const std::int64_t hawk_size = {size};"),
    ]
}

/// The lane of place `hawk_rank` of the group: the group's first lane (`hawk_base`) and the offset of the place from it, or for a
/// key group the lane the order holds at that place of the key's run (`hawk_base` is then the first place of the run).
pub fn lane_expression(lanes: &Lanes) -> String {
    match lanes {
        Lanes::Key(_) => format!("{KEY_ORDER}[hawk_base + hawk_rank]"),
        _ => format!("hawk_base + {}", lane_offset(lanes)),
    }
}

/// The offset of the lane of place `hawk_rank` from the group's first lane: the rank itself for consecutive lanes, else the
/// rank split over the runs of spanned axes that are neighbours in the grid.
fn lane_offset(lanes: &Lanes) -> String {
    let Lanes::Axes(axes) = lanes else {
        return "hawk_rank".to_string();
    };
    let spanned: Vec<(usize, &Axis)> = axes.iter().enumerate().filter(|(_, a)| a.spanned).collect();
    // runs of spanned axes that are neighbours in the grid: (extents of the run, stride of its innermost axis)
    let mut runs: Vec<(Vec<&str>, &str)> = vec![];
    let mut previous: Option<usize> = None;
    for (k, axis) in &spanned {
        match runs.last_mut() {
            Some(run) if previous.is_some_and(|j| j + 1 == *k) => {
                run.0.push(&axis.extent);
                run.1 = &axis.stride;
            }
            _ => runs.push((vec![&axis.extent], &axis.stride)),
        }
        previous = Some(*k);
    }
    let sizes: Vec<String> = runs
        .iter()
        .map(|(extents, _)| format!("({})", product(extents)))
        .collect();
    let terms: Vec<String> = runs
        .iter()
        .enumerate()
        .map(|(r, (_, stride))| {
            let inner: Vec<&str> = sizes[r + 1..].iter().map(String::as_str).collect();
            let divided = if inner.is_empty() {
                "hawk_rank".to_string()
            } else {
                format!("hawk_rank / ({})", product(&inner))
            };
            let coordinate = if r == 0 {
                divided
            } else {
                format!("({divided}) % {}", sizes[r])
            };
            if *stride == "1" {
                coordinate
            } else {
                format!("({coordinate}) * {stride}")
            }
        })
        .collect();
    terms.join(" + ")
}

/// Whether `node` is a group-wide reduce or scan.
fn is_combine(ctx: RxCtxPtr, node: u32) -> Result<bool, Refusal> {
    Ok(safe::class_is(ctx, node, "GroupReduce").map_err(refused)?
        || safe::class_is(ctx, node, "GroupScan").map_err(refused)?)
}

/// Every node the roots reach through their operands, the roots included. A reduce or scan that is not itself a root is a value
/// its readers take from the phase that evaluated it: it is reached, and its operand is only when `through` is set (the planes
/// and sinks of the whole group) and not for the loops of one phase.
fn reachable(ctx: RxCtxPtr, roots: &[u32], through: bool) -> Result<Vec<u32>, Refusal> {
    let (mut seen, mut stack) = (vec![], roots.to_vec());
    while let Some(node) = stack.pop() {
        if !seen.contains(&node) {
            seen.push(node);
            if through || roots.contains(&node) || !is_combine(ctx, node)? {
                stack.extend(safe::operands(ctx, node).map_err(refused)?);
            }
        }
    }
    Ok(seen)
}

/// A plane the phase loops of a group reach through a pointer hoisted before the group (and a component pitch when its value has
/// components): what the host text declares, and what the unit's record states as the planes the unit assumes are distinct.
pub struct HoistedPlane {
    /// The plane's role as the walk spells it (`plane_in` for an input, the sink's role for an output).
    pub role: String,
    /// The plane's name.
    pub name: String,
    /// The rank of one value of the plane (0 for a scalar).
    pub rank: usize,
    /// Whether the unit writes the plane (the pointer is then to writable memory).
    pub written: bool,
}

impl HoistedPlane {
    /// The name the plane's view is bound under in the entry.
    pub fn binding(&self) -> Result<String, Refusal> {
        binding_name(&self.role, self.rank, &self.name)
    }
}

/// The lanes of one group of an `axes` group: the product of the extents of the spanned axes, `None` when one is known only at run
/// time.
fn spanned_lanes(ctx: RxCtxPtr, group: u32) -> Result<Option<i64>, Refusal> {
    let grid = safe::field_axes(ctx, group, "grid")
        .map_err(refused)?
        .unwrap_or_default();
    let named = safe::field_names(ctx, group, "axes")
        .map_err(refused)?
        .unwrap_or_default();
    Ok(grid
        .iter()
        .filter(|(label, _)| named.contains(label))
        .map(|(_, extent)| *extent)
        .product())
}

/// Every sink of the group's unit that runs with the group: the group's body sinks and the sinks beside the group.
fn group_sinks(ctx: RxCtxPtr, unit_sinks: &[u32], group: u32) -> Result<Vec<u32>, Refusal> {
    let body = safe::field_nodes(ctx, group, "body_sinks")
        .map_err(refused)?
        .unwrap_or_default();
    Ok(body
        .into_iter()
        .chain(unit_sinks.iter().copied().filter(|&s| s != group))
        .collect())
}

/// A work array of a group, as the group's record states it.
pub struct WorkArray {
    /// The group-wide reduce or scan whose operand the array holds.
    pub node: u32,
    /// The element type of the operand.
    pub dtype: String,
    /// The lanes of the group: the length of the array.
    pub lanes: i64,
}

/// The work arrays of `group`, one per group-wide reduce or scan its body reads, in the order of the IR's `combines`. A group with
/// no static size states none: its reduces are refused by name when the unit is written.
pub fn work_arrays(ctx: RxCtxPtr, group: u32) -> Result<Vec<WorkArray>, Refusal> {
    let lanes = match safe::text_field(ctx, group, "membership")
        .map_err(refused)?
        .as_str()
    {
        "count" => safe::field_int(ctx, group, "count").map_err(refused)?,
        "axes" => spanned_lanes(ctx, group)?,
        "key" => safe::field_int(ctx, group, "max_size").map_err(refused)?,
        _ => None,
    };
    let Some(lanes) = lanes else {
        return Ok(vec![]);
    };
    safe::field_node_list(ctx, group, "combines")
        .map_err(refused)?
        .unwrap_or_default()
        .into_iter()
        .map(|node| {
            Ok(WorkArray {
                node,
                dtype: crate::body::ty_of(ctx, node)?.dtype,
                lanes,
            })
        })
        .collect()
}

/// The planes the phase loops of `group` reach through hoisted `__restrict` pointers: the single place that decides it. The
/// pointer is a promise that the planes are distinct memory, so a launch that binds one array to two of them is refused at bind
/// (the unit's record lists them). `unit_sinks` are the unit's sinks, the group among them.
pub fn hoisted_planes(
    ctx: RxCtxPtr,
    unit_sinks: &[u32],
    group: u32,
) -> Result<Vec<HoistedPlane>, Refusal> {
    let everything = group_sinks(ctx, unit_sinks, group)?;
    let mut planes = input_planes(ctx, &everything)?;
    planes.extend(output_planes(ctx, &everything)?);
    Ok(planes)
}

/// The input planes the sinks read at the lane's own element: the planes a phase loop reads through a
/// pointer (and, for a vector or matrix plane, a component pitch) hoisted before the group loop (`body::values::is_lane_pointer_plane`
/// states the same rule for the read). Only an input plane qualifies: a pointer is `__restrict`, a promise that nothing else in
/// the loop stores through the plane's memory, which holds for a plane the unit never writes. A plane the body also writes, a
/// plane with named axes (read through an index) and a uniform (loop-invariant already) keep their own reads.
fn input_planes(ctx: RxCtxPtr, sinks: &[u32]) -> Result<Vec<HoistedPlane>, Refusal> {
    let mut planes: Vec<HoistedPlane> = vec![];
    for node in reachable(ctx, sinks, true)? {
        if safe::class_is(ctx, node, "Leaf").map_err(refused)?
            && crate::ir::spelled_role(ctx, node)? == "plane_in"
            && safe::axes_declared(ctx, node).map_err(refused)? == 0
        {
            let rank = crate::body::ty_of(ctx, node)?.shape.len();
            let name = safe::text_field(ctx, node, "name").map_err(refused)?;
            if !planes.iter().any(|known| known.name == name) {
                planes.push(HoistedPlane {
                    role: "plane_in".to_string(),
                    name,
                    rank,
                    written: false,
                });
            }
        }
    }
    Ok(planes)
}

/// The output planes a phase loop writes through a pointer hoisted before the group loop (the store form
/// `body::stores::sinks::store` and the commit plan spell for them). A written plane gets the `__restrict` pointer only when the
/// unit's own facts keep the promise that nothing else reaches its memory inside the loops: (1) no node of the unit reads the
/// plane, in the body or beside the group, (2) every sink that names it is a plain own-element store (`Assign`) without named
/// axes: a keyed add, an append or any other write is at another lane or through a key, and (3) a vector or matrix plane has one
/// such store, so its whole row is written in one form. Any other written plane keeps its view store.
fn output_planes(ctx: RxCtxPtr, sinks: &[u32]) -> Result<Vec<HoistedPlane>, Refusal> {
    let read = touched(ctx, sinks)?.read;
    // (name, role, rank) of each own-element store, and the names any other sink writes
    let (mut own, mut elsewhere): (Vec<(String, String, usize)>, Vec<String>) = (vec![], vec![]);
    for &sink in sinks {
        // a barrier is no sink and names no plane; every sink class carries the plane's name
        if !safe::is_a(ctx, sink, "sink").map_err(refused)? {
            continue;
        }
        let name = safe::text_field(ctx, sink, "name").map_err(refused)?;
        if safe::class_is(ctx, sink, "Assign").map_err(refused)?
            && safe::axes_declared(ctx, sink).map_err(refused)? == 0
        {
            let rank = crate::body::ty_of(ctx, safe::operands(ctx, sink).map_err(refused)?[0])?
                .shape
                .len();
            own.push((name, crate::ir::spelled_role(ctx, sink)?, rank));
        } else {
            elsewhere.push(name);
        }
    }
    let mut planes: Vec<HoistedPlane> = vec![];
    for (name, role, rank) in &own {
        let stores = own.iter().filter(|(other, _, _)| other == name).count();
        let known = planes.iter().any(|known| known.name == *name);
        if !read.contains(name)
            && !elsewhere.contains(name)
            && !known
            && (*rank == 0 || stores == 1)
        {
            planes.push(HoistedPlane {
                role: role.clone(),
                name: name.clone(),
                rank: *rank,
                written: true,
            });
        }
    }
    Ok(planes)
}

/// What one run of sinks does to the planes: the planes it writes (and whether each write accumulates), the planes its values read,
/// and those it reads through an index (at another lane of the launch).
struct Touch {
    /// The planes the sinks write, each with whether the write is an accumulate.
    written: Vec<(String, bool)>,
    /// The planes the sinks' values read.
    read: Vec<String>,
    /// The planes the sinks' values read through an index.
    read_elsewhere: Vec<String>,
}

/// What `sinks` do to the planes.
fn touched(ctx: RxCtxPtr, sinks: &[u32]) -> Result<Touch, Refusal> {
    let mut written = vec![];
    for &sink in sinks {
        let assigns = safe::class_is(ctx, sink, "Assign").map_err(refused)?;
        if (assigns || safe::class_is(ctx, sink, "Update").map_err(refused)?)
            && crate::ir::spelled_role(ctx, sink)? != "scratch"
        {
            let accumulates =
                !assigns && safe::text_field(ctx, sink, "op").map_err(refused)? != "store";
            written.push((
                safe::text_field(ctx, sink, "name").map_err(refused)?,
                accumulates,
            ));
        }
    }
    let (mut read, mut read_elsewhere) = (vec![], vec![]);
    for node in reachable(ctx, sinks, true)? {
        if safe::class_is(ctx, node, "Leaf").map_err(refused)? {
            read.push(safe::text_field(ctx, node, "name").map_err(refused)?);
        }
        if !safe::class_is(ctx, node, "At").map_err(refused)? {
            continue;
        }
        let ops = safe::operands(ctx, node).map_err(refused)?;
        // a read of a uniform's cell (an `At` with a role constant) is no read at another lane
        if ops.len() >= 2
            && safe::class_is(ctx, ops[0], "Leaf").map_err(refused)?
            && !safe::class_is(ctx, ops[1], "RoleConst").map_err(refused)?
        {
            read_elsewhere.push(safe::text_field(ctx, ops[0], "name").map_err(refused)?);
        }
    }
    Ok(Touch {
        written,
        read,
        read_elsewhere,
    })
}

/// Whether the sinks beside the group run after the group's phases (else before them), refusing a pair that no order serves.
///
/// Every read of a plane sees its launch-start value, so a read must run before the write of the same lane's cell: the sinks
/// beside the group run BEFORE the group's first phase when they read a plane the body writes, and AFTER its last phase when
/// they write a plane the body reads (before, when neither). Both at once is a cycle, and is refused. Across the lanes of
/// different groups the call has no order to give: a plane one run writes may be read by the other only at the lane's own
/// element, and written by the other only by accumulating (adds commute).
fn outside_runs_after(
    ctx: RxCtxPtr,
    unit: &Unit,
    wing: WingView,
    body: &[u32],
    outside: &[u32],
) -> Result<bool, Refusal> {
    let (inside, beside) = (touched(ctx, body)?, touched(ctx, outside)?);
    for (writer, reader, who) in [
        (&inside, &beside, "the sinks beside the group"),
        (&beside, &inside, "the group body"),
    ] {
        for (plane, accumulates) in &writer.written {
            let rewritten = reader
                .written
                .iter()
                .any(|(other, adds)| other == plane && !(*adds && *accumulates));
            if rewritten || reader.read_elsewhere.contains(plane) {
                return Err(unwritten(wing,
                    unit,
                    &format!("the plane '{plane}' written on one side of the group and rewritten or read at another lane by {who}"),));
            }
        }
    }
    let reads_body_writes = inside.written.iter().any(|(p, _)| beside.read.contains(p));
    let writes_body_reads = beside.written.iter().any(|(p, _)| inside.read.contains(p));
    if reads_body_writes && writes_body_reads {
        return Err(unwritten(wing,
            unit,
            "sinks beside a group that read a plane the body writes and write a plane the body reads",));
    }
    Ok(writes_body_reads)
}

/// The scratch reads among `nodes`: each read's place node and the plane's name.
fn scratch_reads(ctx: RxCtxPtr, nodes: &[u32]) -> Result<Vec<(u32, String)>, Refusal> {
    let mut reads = vec![];
    for &node in nodes {
        if !safe::class_is(ctx, node, "At").map_err(refused)? {
            continue;
        }
        let ops = safe::operands(ctx, node).map_err(refused)?;
        if let [plane, index] = ops.as_slice() {
            if safe::class_is(ctx, *plane, "Scratch").map_err(refused)? {
                reads.push((
                    *index,
                    safe::text_field(ctx, *plane, "name").map_err(refused)?,
                ));
            }
        }
    }
    Ok(reads)
}

/// The scratch plane a sink stores, if it stores one.
fn scratch_stored(ctx: RxCtxPtr, sink: u32) -> Result<Option<String>, Refusal> {
    let is_store = safe::class_is(ctx, sink, "Update").map_err(refused)?
        && crate::ir::spelled_role(ctx, sink)? == "scratch";
    Ok(if is_store {
        Some(safe::text_field(ctx, sink, "name").map_err(refused)?)
    } else {
        None
    })
}

/// One loop's worth of sinks: sinks of one phase none of which reads a scratch plane an earlier one of the chunk stores (a value
/// read before such a store would be bound ahead of it, so a read that must see the store starts a new loop).
fn chunks(ctx: RxCtxPtr, sinks: &[u32]) -> Result<Vec<Vec<u32>>, Refusal> {
    let mut out: Vec<Vec<u32>> = vec![];
    let mut stored: Vec<String> = vec![];
    for &sink in sinks {
        let reads = scratch_reads(ctx, &reachable(ctx, &[sink], false)?)?;
        if reads.iter().any(|(_, name)| stored.contains(name)) {
            stored.clear();
            out.push(vec![]);
        } else if out.is_empty() {
            out.push(vec![]);
        }
        if let Some(chunk) = out.last_mut() {
            chunk.push(sink);
        }
        stored.extend(scratch_stored(ctx, sink)?);
    }
    Ok(out)
}

/// How far a chunk reads before and after the lane's own place: the largest negative and positive move of any scratch read.
pub fn reach(ctx: RxCtxPtr, sinks: &[u32], kernel: &str) -> Result<(i64, i64), Refusal> {
    let (mut before, mut after) = (0i64, 0i64);
    for (index, _) in scratch_reads(ctx, &reachable(ctx, sinks, false)?)? {
        if let Place::Moved(c) = place_of(ctx, index, kernel)? {
            before = before.max(-c);
            after = after.max(c);
        }
    }
    Ok((before, after))
}

/// The lines that bind the lane of the loop's `hawk_rank`, `lane` being its expression (`lane_expression`).
pub fn lane_binding(lane: &str) -> String {
    format!(
        "{LOOP_INDENT}const std::int64_t hawk_i = {lane};\n{LOOP_INDENT}const aether::SampleIndex i =\n{LOOP_INDENT}    aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));\n{LOOP_INDENT}(void)hawk_i;\n{LOOP_INDENT}(void)nSamples;"
    )
}

/// A scratch plane of a group: its name, the value it holds one of for each lane, and the lanes a group of it holds at most.
pub struct ScratchPlane {
    /// The declared name.
    pub name: String,
    /// The element type of one scalar of the value.
    pub dtype: String,
    /// The extents of one value, empty for a scalar.
    pub shape: Vec<usize>,
    /// The size bound of a group, in lanes.
    pub bound: i64,
}

/// A group-wide reduce or scan of the group: its operand is stored by the lanes of one loop into a work array of the group, and the
/// statements after that loop reduce or scan the array.
pub struct Combine {
    /// The node.
    pub node: u32,
    /// The operation (`sum`, `min`, `max`, `any` or `all`; a scan is a `sum`).
    pub op: String,
    /// The element type of the operand.
    pub dtype: String,
    /// Whether the node is a scan (else a reduce).
    pub scan: bool,
    /// Whether a scan leaves each lane's own operand out of its sum.
    pub exclusive: bool,
    /// How a reduce adds its terms.
    pub association: Association,
    /// The size bound of a group, in lanes: the length of the work array.
    pub bound: i64,
    /// The phase the group's loop that stores the operand ends: the IR's evaluation phase of the node.
    pub phase: usize,
    /// Whether the runtime holds the work array (the unit's `planed_scratch` names it) instead of the unit's own text.
    pub planed: bool,
}

impl Combine {
    /// The statements that reduce or scan the work array in place, after the loop that stored the operands: in a team of threads
    /// that share the array, one thread runs them.
    pub fn fold(&self) -> Result<Vec<String>, Refusal> {
        if self.scan {
            Ok(scan_lines(self.node, self.exclusive))
        } else {
            reduce_fold(
                self.node,
                (&self.op, &self.dtype),
                self.association,
                self.bound,
            )
        }
    }

    /// The binding of a reduce's value, which every later lane reads; none for a scan, whose lanes read the work array.
    pub fn binding(&self) -> Result<Option<String>, Refusal> {
        (!self.scan)
            .then(|| reduce_bind(self.node, &self.dtype))
            .transpose()
    }

    /// The statements after the loop that stored the operands, where one thread serves the whole group.
    pub fn lines(&self) -> Result<Vec<String>, Refusal> {
        let mut lines = self.fold()?;
        lines.extend(self.binding()?);
        Ok(lines)
    }
}

/// One loop of lanes of a group: the sinks that run together in a phase, between the barriers that bound them.
pub struct Run {
    /// What the loop is, for the comment that heads it.
    pub label: String,
    /// The phase the loop belongs to; the sinks beside the group come after the last phase.
    pub phase: usize,
    /// The sinks the loop writes.
    pub sinks: Vec<u32>,
}

/// What a group is, read once from the IR for either backend: how its lanes are found, its scratch, the planes its loops reach
/// through hoisted pointers, and its loops in the order they run.
pub struct Plan {
    /// How the lanes of a group are found.
    pub lanes: Lanes,
    /// The text of the group's lane count.
    pub size: String,
    /// The scratch planes the group declares.
    pub scratch: Vec<ScratchPlane>,
    /// The group-wide reduces and scans of the group's body.
    pub combines: Vec<Combine>,
    /// The planes the loops reach through hoisted pointers.
    pub hoisted: Vec<HoistedPlane>,
    /// The loops, in the order they run.
    pub runs: Vec<Run>,
}

/// The group-wide reduces and scans of the group's body with the phase the IR evaluates each in, each with how its text is written,
/// refusing by name a reduce no group size serves: a group with no static size has no work array to declare, and a float sum over
/// more lanes than the runtime's in-leaf tree holds would continue with its pairwise levels, which no writer states (`order` any
/// then adds in rank order).
fn combines_of(
    ctx: RxCtxPtr,
    group: u32,
    unit: &Unit,
    wing: WingView,
    bound: Option<i64>,
) -> Result<Vec<Combine>, Refusal> {
    let nodes = safe::field_node_list(ctx, group, "combines")
        .map_err(refused)?
        .unwrap_or_default();
    let phases = safe::field_ints(ctx, group, "combine_phases")
        .map_err(refused)?
        .unwrap_or_default();
    let mut combines = vec![];
    for (node, phase) in nodes.into_iter().zip(phases) {
        let scan = safe::class_is(ctx, node, "GroupScan").map_err(refused)?;
        let what = if scan {
            "a group scan"
        } else {
            "a group reduce"
        };
        let bound = bound.ok_or_else(|| {
            unwritten(
                wing,
                unit,
                &format!("{what} over a group with no static size"),
            )
        })?;
        let (op, dtype) = (
            safe::text_field(ctx, node, "op").map_err(refused)?,
            crate::body::ty_of(ctx, node)?.dtype,
        );
        let tree_holds = bound <= TREE_LANES || !matches!(dtype.as_str(), "f64" | "f32");
        // a scan has no order: it runs through the members in rank order
        let association = if scan {
            Association::Tree
        } else {
            match GroupOrder::read(&safe::text_field(ctx, node, "order").map_err(refused)?)? {
                GroupOrder::Sample => Association::Sample,
                GroupOrder::Any if tree_holds => Association::Tree,
                GroupOrder::Any => Association::Sample,
                GroupOrder::Tree if op == "sum" && !tree_holds => {
                    return Err(unwritten(
                        wing,
                        unit,
                        &format!("a group sum in the tree order over more than {TREE_LANES} lanes"),
                    ))
                }
                GroupOrder::Tree => Association::Tree,
            }
        };
        let exclusive = scan
            && !safe::field_flag(ctx, node, "inclusive")
                .map_err(refused)?
                .unwrap_or(true);
        combines.push(Combine {
            node,
            op,
            dtype,
            scan,
            exclusive,
            association,
            bound,
            phase: usize::try_from(phase).map_err(|_| fault("a negative evaluation phase"))?,
            planed: unit.planed_scratch.contains(&work_array(node)),
        });
    }
    Ok(combines)
}

impl Plan {
    /// Reads the group `group` of the unit, refusing by name what no backend writes: a scratch plane or a reduce in a group
    /// with no static size, and sinks beside the group that no order serves.
    pub fn read(ctx: RxCtxPtr, unit: &Unit, group: u32, wing: WingView) -> Result<Self, Refusal> {
        let membership = safe::text_field(ctx, group, "membership").map_err(refused)?;
        let (lanes, size, bound) = match membership.as_str() {
            "count" => {
                let n = safe::field_int(ctx, group, "count")
                    .map_err(refused)?
                    .ok_or_else(|| fault("a count group without its lanes"))?;
                (Lanes::Count(n), n.to_string(), Some(n))
            }
            "axes" => {
                let (axes, size) = grid_axes(ctx, group, unit, wing)?;
                (Lanes::Axes(axes), size, spanned_lanes(ctx, group)?)
            }
            "key" => {
                let max = safe::field_int(ctx, group, "max_size").map_err(refused)?;
                (Lanes::Key(max), "hawk_size".to_string(), max)
            }
            other => return Err(fault(format!("a group of membership {other}"))),
        };
        let body = safe::field_nodes(ctx, group, "body_sinks")
            .map_err(refused)?
            .unwrap_or_default();
        let phases = safe::field_ints(ctx, group, "phases")
            .map_err(refused)?
            .unwrap_or_default();
        let mut scratch = vec![];
        for plane in safe::field_nodes(ctx, group, "scratch")
            .map_err(refused)?
            .unwrap_or_default()
        {
            let ty = crate::body::ty_of(ctx, plane)?;
            let bound =
                bound.ok_or_else(|| fault("a scratch plane in a group with no static size"))?;
            scratch.push(ScratchPlane {
                name: safe::text_field(ctx, plane, "name").map_err(refused)?,
                dtype: ty.dtype,
                shape: ty.shape,
                bound,
            });
        }
        let combines = combines_of(ctx, group, unit, wing, bound)?;
        let hoisted = hoisted_planes(ctx, &unit.sinks, group)?;
        let outside: Vec<u32> = unit.sinks.iter().copied().filter(|&s| s != group).collect();
        let after = outside_runs_after(ctx, unit, wing, &body, &outside)?;
        let phase_count = phases.iter().max().map_or(0, |m| *m as usize + 1);
        let mut runs: Vec<Run> = vec![];
        if !outside.is_empty() && !after {
            runs.push(Run {
                label: "sinks beside the group, before its phases".to_string(),
                phase: phase_count,
                sinks: outside.clone(),
            });
        }
        for phase in 0..phase_count {
            let mut sinks = vec![];
            for (&sink, &of) in body.iter().zip(&phases) {
                if of as usize == phase && !safe::class_is(ctx, sink, "Barrier").map_err(refused)? {
                    sinks.push(sink);
                }
            }
            for chunk in chunks(ctx, &sinks)? {
                runs.push(Run {
                    label: format!("phase {phase}"),
                    phase,
                    sinks: chunk,
                });
            }
            // a reduce or scan ends the phase that evaluates it: its operands are stored after every sink of the phase
            let evaluated: Vec<u32> = combines
                .iter()
                .filter(|c| c.phase == phase)
                .map(|c| c.node)
                .collect();
            if !evaluated.is_empty() {
                runs.push(Run {
                    label: format!("phase {phase}: the group reduces and scans it ends"),
                    phase,
                    sinks: evaluated,
                });
            }
        }
        if !outside.is_empty() && after {
            runs.push(Run {
                label: "sinks beside the group, after its phases".to_string(),
                phase: phase_count,
                sinks: outside,
            });
        }
        Ok(Self {
            lanes,
            size,
            scratch,
            combines,
            hoisted,
            runs,
        })
    }

    /// The bindings of the output planes the loops write through a hoisted pointer.
    pub fn pointer_outputs(&self) -> Result<Vec<String>, Refusal> {
        self.hoisted
            .iter()
            .filter(|plane| plane.written)
            .map(HoistedPlane::binding)
            .collect()
    }
}
