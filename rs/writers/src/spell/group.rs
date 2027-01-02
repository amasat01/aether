//! The spelling of what only a group has: the lane's place and size, and the scratch arrays with their elements. A scratch
//! plane is local to one group; a value of rank above zero is held one array per component (structure of arrays), so the
//! loop over the lanes of a phase reads and writes unit-stride arrays.
use super::{edged, element, ext, guarded, index_integer, vocabulary};
use crate::kind::OpKind;
use aether_contract::names::{
    binding_name, key_order_slot, key_starts_slot, scratch_slot, work_array,
};
use aether_contract::refuse::{nib, Refusal};

/// The lane's place in its group, as a value of the index dtype `dtype`.
pub fn group_rank(dtype: &str) -> Result<String, Refusal> {
    Ok(format!("static_cast<{}>(hawk_rank)", index_integer(dtype)?))
}

/// The number of lanes of the lane's group, as a value of the index dtype `dtype`.
pub fn group_size(dtype: &str) -> Result<String, Refusal> {
    Ok(format!("static_cast<{}>(hawk_size)", index_integer(dtype)?))
}

/// The extent a scratch array is indexed against: the lanes of this group.
pub const GROUP_EXTENT: &str = "static_cast<std::size_t>(hawk_size)";

/// The name of the pointer a group hoists for the plane bound as `binding`, and the lane read or written through it: the plane's data
/// as a typed `__restrict` pointer, so the compiler sees an affine base in the phase loop and no alias with the scratch arrays.
pub fn lane_pointer(binding: &str) -> String {
    format!("hawk_p_{binding}")
}

/// The name of the component pitch a group hoists beside the pointer of a vector or matrix input plane: the distance, in
/// elements, between the same lane's neighbouring components in the plane's structure-of-arrays storage.
pub fn lane_pitch(binding: &str) -> String {
    format!("hawk_pitch_{binding}")
}

/// The declarations of the pointer of `lane_pointer` over the view bound as `binding`, and for a value of rank above zero (`rank`)
/// the pitch of `lane_pitch`, which is the view's last extent. The pointer is to const for a plane the unit reads and to
/// writable memory for one it `written`. The promise `__restrict` makes is stated by the callers' rules (`unit::group::input_planes`
/// and `unit::group::output_planes`): nothing else of the unit touches the plane's memory through another name in the loops.
pub fn lane_pointer_declarations(binding: &str, rank: usize, written: bool) -> Vec<String> {
    let constness = if written { "" } else { "const " };
    let mut lines = vec![format!(
        "{constness}auto* __restrict {} = {binding}.data();",
        lane_pointer(binding)
    )];
    if rank > 0 {
        lines.push(format!(
            "const std::int64_t {} = static_cast<std::int64_t>({binding}.extent({rank}));",
            lane_pitch(binding)
        ));
    }
    lines
}

/// Component `k` (row-major) of the lane `hawk_i` of the vector or matrix plane bound as `binding`, through its hoisted pointer and
/// pitch: `k` pitches after the lane's own place.
pub fn lane_component(binding: &str, k: usize) -> String {
    format!(
        "{}[{k} * {} + hawk_i]",
        lane_pointer(binding),
        lane_pitch(binding)
    )
}

/// The row of a vector or matrix input plane at the lane `hawk_i`, as an item of its components, read through the hoisted pointer
/// and pitch: component `k` (row-major) of the lane is `k` pitches after the lane's own place.
pub fn lane_row(binding: &str, value: (&str, &[usize])) -> Result<String, Refusal> {
    let (dtype, shape) = value;
    let cells: Vec<String> = (0..shape.iter().product::<usize>())
        .map(|k| lane_component(binding, k))
        .collect();
    Ok(format!(
        "aether::Item<{}, {}>{{{}}}",
        element(dtype)?,
        ext(shape),
        cells.join(", ")
    ))
}

/// The opening of the function that is the body of one group of a `count` group: its base lane and its size are its arguments.
/// The text holds the phases once and calls the function twice (`group_calls`), so the function is forced inline (the attribute
/// after the parameters is the spelling clang and gcc both accept on a lambda): each call site is then compiled with its own size.
pub fn group_function_open() -> String {
    "    const auto hawk_group = [&](const std::int64_t hawk_base, const std::int64_t hawk_size) __attribute__((always_inline)) {"
        .to_string()
}

/// The calls of `hawk_group` for the groups `[base, base + count)` of `n` lanes, after the function's definition: the whole groups
/// get the literal `n` as their size, so every phase loop has a known trip count, and only the last group of the launch (the one
/// with fewer than `n` lanes left, if there is one) gets its size at run time. `hawk_split` is the first group that is not whole,
/// held to the call's range, so a launch tiled over several calls is right whether or not a call holds the short group.
pub fn group_calls(n: i64) -> Vec<String> {
    vec![
        format!("    const std::int64_t hawk_whole = nSamples / {n};"),
        "    const std::int64_t hawk_end = base + count;".to_string(),
        "    const std::int64_t hawk_split = hawk_whole < base ? base : hawk_whole < hawk_end ? hawk_whole : hawk_end;".to_string(),
        format!("    for (std::int64_t hawk_g = base; hawk_g < hawk_split; ++hawk_g) hawk_group(hawk_g * {n}, {n});"),
        format!("    for (std::int64_t hawk_g = hawk_split; hawk_g < hawk_end; ++hawk_g) hawk_group(hawk_g * {n}, nSamples - hawk_g * {n});"),
    ]
}

/// The array that holds component `component` of the scratch plane `name`; a scalar plane has the one array of its name.
pub fn scratch_array(name: &str, component: Option<usize>) -> String {
    match component {
        None => format!("scr_{name}"),
        Some(k) => format!("scr_{name}_{k}"),
    }
}

/// The C++ element type of a scratch scalar.
pub fn scratch_type(dtype: &str) -> Result<String, Refusal> {
    match dtype {
        "f64" | "f32" => Ok("Real".into()),
        "bool" => Ok("bool".into()),
        other => {
            index_integer(other).map_err(|_| nib(format!("a scratch of element type {other}")))
        }
    }
}

/// The slot lines of the arrays of the scratch plane `name` for a group of at most `bound` lanes: one per component of a value.
/// The host keeps them in the thread's scratch.
pub fn scratch_declare(
    name: &str,
    dtype: &str,
    shape: &[usize],
    bound: i64,
) -> Result<Vec<String>, Refusal> {
    let element = scratch_type(dtype)?;
    let components: usize = shape.iter().product();
    Ok((0..components)
        .map(|k| {
            let array = scratch_array(name, (!shape.is_empty()).then_some(k));
            slot_array(&element, &array, bound)
        })
        .collect())
}

/// The pointer a group by key reads the order of the lanes through.
pub const KEY_ORDER: &str = "hawk_key_order";

/// The pointer a group by key reads the first place of each key's run through.
pub const KEY_STARTS: &str = "hawk_key_starts";

/// The declarations of the two pointers a group by key reads its runs through, before the loop over its groups.
pub fn key_runs_declarations() -> Result<Vec<String>, Refusal> {
    let pointer = |name: &str, slot: &str| -> Result<String, Refusal> {
        let plane = binding_name("lookup", 0, slot)?;
        Ok(format!(
            "    const std::int32_t* __restrict {name} = reinterpret_cast<const std::int32_t*>({plane}.data());"
        ))
    };
    Ok(vec![
        pointer(KEY_ORDER, &key_order_slot())?,
        pointer(KEY_STARTS, &key_starts_slot())?,
    ])
}

/// The declaration of the pointer `array` to `element`s held by the runtime in the plane bound as `plane`: group `group` (an index
/// expression) starts `stride` elements in and the array `first` elements after that. `__restrict` states what the arrays are:
/// disjoint ranges, so the compiler vectorises the loops over them as it does over local arrays. The plane's view has the walk's
/// element type (`Int` for a whole number) and the plane its own width, so the pointer is taken from the view's address as the
/// element type of the array.
fn plane_slice(array: &str, element: &str, plane: &str, offset: (&str, i64, i64)) -> String {
    let (group, stride, first) = offset;
    format!(
        "{element}* __restrict {array} = reinterpret_cast<{element}*>({plane}.data()) + {group} * {stride} + {first};"
    )
}

/// The declarations of the arrays of the scratch plane `name` held by the runtime, for a group of at most `bound` lanes: one
/// per component of a value, each the same name and element type as the local array of `scratch_declare`, so the phases address
/// both alike. The plane holds the arrays of group `group` (an index expression) one after another, `bound` elements each,
/// `bound` times the components apart from the next group's.
pub fn scratch_slice(
    name: &str,
    dtype: &str,
    shape: &[usize],
    (bound, group): (i64, &str),
) -> Result<Vec<String>, Refusal> {
    let element = scratch_type(dtype)?;
    let components: usize = shape.iter().product();
    let plane = binding_name("lookup", 0, &scratch_slot(name))?;
    let stride = components as i64 * bound;
    Ok((0..components)
        .map(|k| {
            let array = scratch_array(name, (!shape.is_empty()).then_some(k));
            plane_slice(&array, &element, &plane, (group, stride, k as i64 * bound))
        })
        .collect())
}

/// The cell of component `component` of the scratch plane `name` at the lane `index`.
pub fn scratch_cell(name: &str, component: Option<usize>, index: &str) -> String {
    format!("{}[{index}]", scratch_array(name, component))
}

/// The slots of the runtime's in-leaf reduction tree (`eagle/reduce/canonical.h`): the terms of a lane count above this fold into
/// slot `lane % SLOTS` in sample order before the halving tree runs.
pub const TREE_SLOTS: i64 = 256;

/// The most lanes one in-leaf tree holds (`slots * terms` of the runtime): a group sum over more lanes would continue with the
/// runtime's pairwise levels, which the host text does not write.
pub const TREE_LANES: i64 = 4096;

/// How the terms of a group-wide sum are added.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Association {
    /// The runtime's fixed tree: the two halves of the slots are added, the width halving down to one.
    Tree,
    /// One by one in rank order.
    Sample,
}

/// The name the value of the group-wide reduce `node` is read under, after the reduction.
pub fn reduce_value(node: u32) -> String {
    format!("hawk_total_{node}")
}

/// The name the value of the group-wide scan `node` is read under: the lane's own prefix, in the lane's loop.
pub fn scan_value(node: u32) -> String {
    format!("{}[hawk_rank]", work_array(node))
}

/// The declaration of the work array of `node` for a group of at most `bound` lanes.
pub fn work_declare(node: u32, dtype: &str, bound: i64) -> Result<String, Refusal> {
    Ok(slot_array(&scratch_type(dtype)?, &work_array(node), bound))
}

/// The slot line of an array of `bound` elements of `element`, unset.
fn slot_array(element: &str, name: &str, bound: i64) -> String {
    use super::slot::{Init, Slot};
    Slot {
        array: true,
        ty: element.to_string(),
        name: name.to_string(),
        count: bound.to_string(),
        init: Init::None,
    }
    .line()
}

/// The declaration of the work array of `node` held by the runtime, for a group of at most `bound` lanes: the same name and
/// element type as the local array of `work_declare`, so the reduction and the scan address both alike. The slot is the one the
/// record's work entry of the array names (`work_array`), and group `group` (an index expression) starts `bound` elements after the
/// previous one.
pub fn work_slice(node: u32, dtype: &str, (bound, group): (i64, &str)) -> Result<String, Refusal> {
    let plane = binding_name("lookup", 0, &scratch_slot(&work_array(node)))?;
    Ok(plane_slice(
        &work_array(node),
        &scratch_type(dtype)?,
        &plane,
        (group, bound, 0),
    ))
}

/// The store of a lane's operand into its place of the work array of `node`.
pub fn work_store(node: u32, value: &str) -> String {
    format!("{}[hawk_rank] = {value};", work_array(node))
}

/// `a` and `b` combined by the reduce `op` over values of `dtype`. A real minimum or maximum ignores a NaN term and is NaN only
/// when every term is (the rule of `numpy.nanmin`, which is what the library's other minima over a column follow).
fn fold(op: &str, dtype: &str, a: &str, b: &str) -> Result<String, Refusal> {
    let real = matches!(dtype, "f64" | "f32");
    Ok(match (op, real) {
        ("sum", _) => format!("{a} + {b}"),
        ("min" | "max", true) => {
            let kind = if op == "min" {
                OpKind::Min
            } else {
                OpKind::Max
            };
            let row = vocabulary::row(kind, 2, vocabulary::ValueClass::Any)
                .ok_or_else(|| nib(format!("a group reduce {op}")))?;
            row.apply(&[a.to_string(), b.to_string()], "")?
        }
        ("min", false) => format!("{a} < {b} ? {a} : {b}"),
        ("max", false) => format!("{a} > {b} ? {a} : {b}"),
        ("any", _) => format!("{a} || {b}"),
        ("all", _) => format!("{a} && {b}"),
        _ => return Err(nib(format!("a group reduce {op}"))),
    })
}

/// The statements that reduce the work array of `node` over the `hawk_size` lanes of the group and bind the result as
/// `reduce_value`: `reduce_fold`, then `reduce_bind`.
pub fn reduce_lines(
    node: u32,
    (op, dtype): (&str, &str),
    association: Association,
    bound: i64,
) -> Result<Vec<String>, Refusal> {
    let mut lines = reduce_fold(node, (op, dtype), association, bound)?;
    lines.push(reduce_bind(node, dtype)?);
    Ok(lines)
}

/// The statement that binds the first element of the work array of `node`, which `reduce_fold` leaves the result in, as
/// `reduce_value`.
pub fn reduce_bind(node: u32, dtype: &str) -> Result<String, Refusal> {
    Ok(format!(
        "const {} {} = {}[0];",
        scratch_type(dtype)?,
        reduce_value(node),
        work_array(node)
    ))
}

/// The block that reduces the work array of `node` to its first element over the `hawk_size` lanes of the group (a group of at
/// most `bound` lanes). `Association::Tree` is the association of the runtime's in-leaf
/// tree: lane `l` of a count above `TREE_SLOTS` folds into slot `l % TREE_SLOTS` in sample order, then for the width halving from
/// half the slots to one, slot `t < width` takes slot `t + width` when that one is present. A width is a literal, so the compiler
/// sees a fixed distance between the two halves and vectorises the loop.
pub fn reduce_fold(
    node: u32,
    (op, dtype): (&str, &str),
    association: Association,
    bound: i64,
) -> Result<Vec<String>, Refusal> {
    let work = work_array(node);
    let held = scratch_type(dtype)?;
    let mut steps = vec![];
    match association {
        Association::Sample => {
            let step = fold(op, dtype, "hawk_acc", &format!("{work}[hawk_k]"))?;
            steps.push(format!("{held} hawk_acc = {work}[0];"));
            steps.push(format!(
                "for (std::int64_t hawk_k = 1; hawk_k < hawk_size; ++hawk_k) hawk_acc = {step};"
            ));
            steps.push(format!("{work}[0] = hawk_acc;"));
        }
        Association::Tree => {
            if bound > TREE_SLOTS {
                let step = fold(
                    op,
                    dtype,
                    &format!("{work}[hawk_t]"),
                    &format!("{work}[hawk_k + hawk_t]"),
                )?;
                steps.push(format!("for (std::int64_t hawk_k = {TREE_SLOTS}; hawk_k < hawk_size; hawk_k += {TREE_SLOTS}) {{"));
                steps.push(format!("    const std::int64_t hawk_m = hawk_size - hawk_k < {TREE_SLOTS} ? hawk_size - hawk_k : {TREE_SLOTS};"));
                steps.push(format!(
                    "    for (std::int64_t hawk_t = 0; hawk_t < hawk_m; ++hawk_t) {work}[hawk_t] = {step};"
                ));
                steps.push("}".to_string());
            }
            let mut width = TREE_SLOTS / 2;
            while width >= 1 {
                if width < bound {
                    let step = fold(
                        op,
                        dtype,
                        &format!("{work}[hawk_t]"),
                        &format!("{work}[hawk_t + {width}]"),
                    )?;
                    steps.push(format!("const std::int64_t hawk_m{width} = hawk_size - {width} < {width} ? hawk_size - {width} : {width};"));
                    steps.push(format!(
                        "for (std::int64_t hawk_t = 0; hawk_t < hawk_m{width}; ++hawk_t) {work}[hawk_t] = {step};"
                    ));
                }
                width /= 2;
            }
        }
    }
    // the steps name their own counters: one block each, so several reduces of a group do not share a scope
    let mut lines = vec!["{".to_string()];
    lines.extend(steps.into_iter().map(|step| format!("    {step}")));
    lines.push("}".to_string());
    Ok(lines)
}

/// The statements that replace the work array of `node` by its running sum in rank order: lane `l` then holds the first
/// `l + 1` operands added one by one, as `numpy.cumsum` adds them, or with `exclusive` the first `l` operands (zero for lane 0),
/// which is the same sum of the operands moved up by one lane.
pub fn scan_lines(node: u32, exclusive: bool) -> Vec<String> {
    let work = work_array(node);
    let mut lines = vec![];
    if exclusive {
        lines.push(format!(
            "for (std::int64_t hawk_k = hawk_size - 1; hawk_k > 0; --hawk_k) {work}[hawk_k] = {work}[hawk_k - 1];"
        ));
        lines.push(format!("{work}[0] = 0;"));
    }
    lines.push(format!(
        "for (std::int64_t hawk_k = 1; hawk_k < hawk_size; ++hawk_k) {work}[hawk_k] = {work}[hawk_k - 1] + {work}[hawk_k];"
    ));
    lines
}

/// How a scratch index is held to the plane.
#[derive(Clone, Copy)]
pub enum Fold<'a> {
    /// The index is in the plane by construction (an interior lane): it is used as it is.
    Plain,
    /// The index may be outside the plane and the edge rule (`clamp`, `wrap` or `zero`) says what it means.
    Edge(&'a str),
}

/// The element of the scratch plane `name` at `index` held to the plane by `fold`, against `extent` lanes: a scalar is the cell,
/// a value of rank above zero an item of its components' cells; a `zero` edge reads zero outside the plane.
pub fn scratch_read(
    name: &str,
    value: (&str, &[usize]),
    index: &str,
    fold: Fold,
    extent: &str,
) -> Result<String, Refusal> {
    let (dtype, shape) = value;
    let (position, test) = match fold {
        Fold::Plain => (index.to_string(), None),
        Fold::Edge(rule) => edged(rule, index, extent)?,
    };
    let cells: Vec<String> = (0..shape.iter().product::<usize>())
        .map(|k| {
            let array = scratch_array(name, (!shape.is_empty()).then_some(k));
            format!("{array}[{position}]")
        })
        .collect();
    let read = if shape.is_empty() {
        cells.into_iter().next().unwrap_or_default()
    } else {
        format!(
            "aether::Item<{}, {}>{{{}}}",
            element(dtype)?,
            ext(shape),
            cells.join(", ")
        )
    };
    guarded(read, test, dtype, shape)
}

/// The bytes one element of a value of the dtype takes in an array of the host's stack.
pub fn element_bytes(dtype: &str) -> usize {
    match dtype {
        "f32" | "i32" | "int32" | "uint32" => 4,
        "bool" | "i8" | "int8" | "uint8" => 1,
        "i16" | "int16" | "uint16" => 2,
        _ => 8,
    }
}

/// The bytes of the work struct `aether::linalg::<structure><element, n>` held in the stack, every field and the padding to its
/// alignment: the parts of reals, then the 32-bit status words. None for a name that is not a work struct.
pub fn factor_struct_bytes(structure: &str, n: usize, element: usize) -> Option<usize> {
    let (reals, ints) = match structure {
        "Lu" => (n * n, n + 1),
        "Cholesky" => (n * n, 1),
        "Eigh" => (n + n * n, 1),
        "EighValues" => (n, 1),
        _ => return None,
    };
    Some((reals * element + ints * 4).div_ceil(element) * element)
}

#[cfg(test)]
mod tests {
    //! The two realisations of a scratch plane: the array of the text, and the slice of the plane the runtime holds.
    use super::*;

    #[test]
    fn a_work_struct_is_its_parts_and_status_words_padded_to_its_element() {
        assert_eq!(factor_struct_bytes("Eigh", 32, 8), Some(8456));
        assert_eq!(factor_struct_bytes("EighValues", 3, 4), Some(16));
        assert_eq!(factor_struct_bytes("Qr", 3, 4), None);
    }

    /// Oracle: the declarations written by hand. A scalar plane is one array of `bound` elements named for the plane; a vector of
    /// three is three arrays, one per component, so both realisations are addressed by the same `scr_<name>[_k][lane]`.
    #[test]
    fn a_local_scratch_is_one_array_per_component_of_the_bound() {
        assert_eq!(
            scratch_declare("t", "f64", &[], 8).unwrap(),
            vec!["#pragma hawk_slot array|none|Real|scr_t|8|"]
        );
        assert_eq!(
            scratch_declare("v", "i32", &[3], 8).unwrap(),
            vec![
                "#pragma hawk_slot array|none|std::int32_t|scr_v_0|8|",
                "#pragma hawk_slot array|none|std::int32_t|scr_v_1|8|",
                "#pragma hawk_slot array|none|std::int32_t|scr_v_2|8|"
            ]
        );
    }

    /// Oracle: the view the runtime binds a scratch plane through. A scratch the runtime holds is read through a pointer into a
    /// view of the plane, so its element type is the view's element type, the one spelling of its dtype.
    #[test]
    fn a_scratch_element_is_the_element_of_the_view_that_holds_it() {
        for dtype in ["f64", "f32", "i32", "i64", "bool"] {
            assert_eq!(
                scratch_type(dtype).unwrap(),
                element(dtype).unwrap(),
                "{dtype}"
            );
        }
    }

    /// Oracle: the declarations by hand. A work array of 8 lanes is `hawk_work_5` in both realisations: a local array, or the slice
    /// of group `g` in the runtime's plane, which starts `g * 8` elements in; the loops that reduce and scan it name it alike.
    #[test]
    fn a_planed_work_array_is_the_same_array_at_the_slice_of_its_group() {
        assert_eq!(
            work_declare(5, "f64", 8).unwrap(),
            "#pragma hawk_slot array|none|Real|hawk_work_5|8|"
        );
        assert_eq!(
            work_slice(5, "f64", (8, "hawk_g")).unwrap(),
            "Real* __restrict hawk_work_5 = reinterpret_cast<Real*>(lut_group_scratch_hawk_work_5.data()) + hawk_g * 8 + 0;"
        );
        assert_eq!(
            work_slice(2, "bool", (4, "(hawk_base / 4)")).unwrap(),
            "bool* __restrict hawk_work_2 = reinterpret_cast<bool*>(lut_group_scratch_hawk_work_2.data()) + (hawk_base / 4) * 4 + 0;"
        );
    }

    /// Oracle: the offsets by hand. Group `g` of a plane of 3 components over groups of 8 lanes starts at `g * 24`, and component
    /// `k` of it `k * 8` further: the arrays are the local ones, laid in the plane.
    #[test]
    fn a_planed_scratch_is_the_same_arrays_at_the_slice_of_its_group() {
        assert_eq!(
            scratch_slice("t", "f64", &[], (8, "hawk_g")).unwrap(),
            vec!["Real* __restrict scr_t = reinterpret_cast<Real*>(lut_group_scratch_t.data()) + hawk_g * 8 + 0;"]
        );
        let planed = scratch_slice("v", "i32", &[3], (8, "(hawk_base / 8)")).unwrap();
        assert_eq!(planed.len(), 3);
        assert_eq!(
            planed[2],
            "std::int32_t* __restrict scr_v_2 = reinterpret_cast<std::int32_t*>(lut_group_scratch_v.data()) + (hawk_base / 8) * 24 + 16;"
        );
    }

    /// Oracle: the declarations by hand. A group by key reads the order of the lanes and the first place of each key's run through
    /// two const 32-bit pointers over the planes the runtime makes, bound under the names of the two slots.
    #[test]
    fn a_group_by_key_reads_its_runs_through_two_pointers_over_the_made_planes() {
        assert_eq!(
            key_runs_declarations().unwrap(),
            vec![
                "    const std::int32_t* __restrict hawk_key_order = reinterpret_cast<const std::int32_t*>(lut_group_key_order.data());",
                "    const std::int32_t* __restrict hawk_key_starts = reinterpret_cast<const std::int32_t*>(lut_group_key_starts.data());"
            ]
        );
    }

    /// Oracle: the declared word. A scratch of a type no scratch holds is refused by name in both realisations.
    #[test]
    fn a_scratch_of_an_unwritten_type_is_refused_in_both_realisations() {
        assert!(scratch_declare("t", "u8", &[], 8).is_err());
        assert!(scratch_slice("t", "u8", &[], (8, "hawk_g")).is_err());
    }

    /// Oracle: the lines written by hand from the in-leaf tree's definition. A group of at most 8 lanes has the widths 4, 2 and 1
    /// (the widths below the bound), each a literal distance between the halves and each limited to the slots whose partner is
    /// present; there is no slot walk below 257 lanes.
    #[test]
    fn a_tree_sum_of_eight_lanes_adds_the_two_halves_at_the_widths_four_two_and_one() {
        let lines = reduce_lines(5, ("sum", "f64"), Association::Tree, 8).unwrap();
        assert_eq!(
            lines,
            vec![
                "{",
                "    const std::int64_t hawk_m4 = hawk_size - 4 < 4 ? hawk_size - 4 : 4;",
                "    for (std::int64_t hawk_t = 0; hawk_t < hawk_m4; ++hawk_t) hawk_work_5[hawk_t] = hawk_work_5[hawk_t] + hawk_work_5[hawk_t + 4];",
                "    const std::int64_t hawk_m2 = hawk_size - 2 < 2 ? hawk_size - 2 : 2;",
                "    for (std::int64_t hawk_t = 0; hawk_t < hawk_m2; ++hawk_t) hawk_work_5[hawk_t] = hawk_work_5[hawk_t] + hawk_work_5[hawk_t + 2];",
                "    const std::int64_t hawk_m1 = hawk_size - 1 < 1 ? hawk_size - 1 : 1;",
                "    for (std::int64_t hawk_t = 0; hawk_t < hawk_m1; ++hawk_t) hawk_work_5[hawk_t] = hawk_work_5[hawk_t] + hawk_work_5[hawk_t + 1];",
                "}",
                "const Real hawk_total_5 = hawk_work_5[0];",
            ]
        );
    }

    /// Oracle: a group of one lane has no partner at any width, so its sum is its first element.
    #[test]
    fn a_tree_sum_of_one_lane_is_its_first_element() {
        let lines = reduce_lines(2, ("sum", "f64"), Association::Tree, 1).unwrap();
        assert_eq!(
            lines,
            vec!["{", "}", "const Real hawk_total_2 = hawk_work_2[0];"]
        );
    }

    /// Oracle: lanes above the slot count fold into slot `lane % 256` in sample order, in blocks of 256, before the tree starts at
    /// width 128.
    #[test]
    fn a_tree_sum_above_the_slot_count_folds_the_extra_lanes_into_the_slots_first() {
        let lines = reduce_lines(1, ("sum", "f32"), Association::Tree, 1000).unwrap();
        assert_eq!(
            lines[1],
            "    for (std::int64_t hawk_k = 256; hawk_k < hawk_size; hawk_k += 256) {"
        );
        assert!(lines[3]
            .contains("hawk_work_1[hawk_t] = hawk_work_1[hawk_t] + hawk_work_1[hawk_k + hawk_t];"));
        assert!(lines.iter().any(|l| l.contains("hawk_t + 128];")));
    }

    /// Oracle: the serial order is one loop from the first lane to the last, whatever the bound.
    #[test]
    fn a_sample_order_sum_is_one_serial_loop_in_rank_order() {
        let lines = reduce_lines(3, ("sum", "f64"), Association::Sample, 8).unwrap();
        assert_eq!(
            lines,
            vec![
                "{",
                "    Real hawk_acc = hawk_work_3[0];",
                "    for (std::int64_t hawk_k = 1; hawk_k < hawk_size; ++hawk_k) hawk_acc = hawk_acc + hawk_work_3[hawk_k];",
                "    hawk_work_3[0] = hawk_acc;",
                "}",
                "const Real hawk_total_3 = hawk_work_3[0];",
            ]
        );
    }

    /// Oracle: a real minimum or maximum is the library's `fmin` / `fmax` (a NaN term ignored, as `numpy.nanmin` and `nanmax`), a whole
    /// number's is the comparison, and any and all are the logical operators on a bool.
    #[test]
    fn the_order_free_reduces_fold_by_their_own_operator() {
        let fold_of =
            |op, dtype| reduce_lines(7, (op, dtype), Association::Sample, 4).unwrap()[2].clone();
        assert!(fold_of("min", "f64")
            .contains("hawk_acc = aether::math::fmin(hawk_acc, hawk_work_7[hawk_k]);"));
        assert!(fold_of("max", "f32")
            .contains("hawk_acc = aether::math::fmax(hawk_acc, hawk_work_7[hawk_k]);"));
        assert!(fold_of("min", "i32").contains(
            "hawk_acc = hawk_acc < hawk_work_7[hawk_k] ? hawk_acc : hawk_work_7[hawk_k];"
        ));
        assert!(fold_of("any", "bool").contains("hawk_acc = hawk_acc || hawk_work_7[hawk_k];"));
        assert!(fold_of("all", "bool").contains("hawk_acc = hawk_acc && hawk_work_7[hawk_k];"));
    }

    /// Oracle: the scan adds each lane's operand to the running sum of the lane before, in rank order, and a lane reads its own
    /// prefix at its place.
    #[test]
    fn a_scan_is_the_serial_running_sum_read_at_the_lanes_place() {
        assert_eq!(
            scan_lines(4, false),
            vec!["for (std::int64_t hawk_k = 1; hawk_k < hawk_size; ++hawk_k) hawk_work_4[hawk_k] = hawk_work_4[hawk_k - 1] + hawk_work_4[hawk_k];"]
        );
        assert_eq!(scan_value(4), "hawk_work_4[hawk_rank]");
    }

    /// Oracle: the exclusive scan is the inclusive scan of the operands moved up by one lane, zero first, so the shift runs
    /// from the last lane down before the running sum.
    #[test]
    fn an_exclusive_scan_shifts_the_operands_up_by_one_lane_before_the_running_sum() {
        let lines = scan_lines(4, true);
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines[0],
            "for (std::int64_t hawk_k = hawk_size - 1; hawk_k > 0; --hawk_k) hawk_work_4[hawk_k] = hawk_work_4[hawk_k - 1];"
        );
        assert_eq!(lines[1], "hawk_work_4[0] = 0;");
        assert_eq!(lines[2], scan_lines(4, false)[0]);
    }
}
