//! The body of a team stage: one scope per collective call of the stage's steps, on the lane's
//! slice of the scratch planes.
//! A team stage's walk only names those planes, so its body does not come from the walk: it comes
//! from the stage record.
use crate::body::frame::needs::{Need, Needs, Rendered};
use crate::unit::wing::{BandedSteps, WingSpelling, WingView};
use aether_contract::names::binding_name;
use aether_contract::names::KEPT_PLANE;
use aether_contract::refuse::{fault, nib, unknown, Refusal};
use aether_contract::types::{KeyAxis, Scalar, TeamStage, Unit};
use raptor_door::safe::RxCtxPtr;

/// The namespace of the collective calls.
const TEAM: &str = "aether::linalg::team::";
/// Virtual lanes one block of an ordered plain sum adds, and the blocks per key.
const FOLD_LANES: usize = 1024;

/// One collective call of the stage: its operation, sizes and the (role, plane) pairs it works on.
struct Step {
    /// The operation's name.
    op: String,
    /// The first size of the operation.
    n: i64,
    /// The second size of the operation.
    k: i64,
    /// The third size of the operation.
    m: i64,
    /// The most chunks the operation is cut into.
    max_chunks: i64,
    /// The (role, plane) pairs the step works on.
    planes: Vec<(String, String)>,
    /// The sample axes of a sum whose keys' samples are not contiguous, none when each key owns `key * rows ..`.
    key_axes: Option<Vec<KeyAxis>>,
}

impl Step {
    /// The step as the contract describes it, copied by value.
    fn from_typed(step: &aether_contract::types::Step) -> Step {
        Step {
            op: step.op.name().to_string(),
            n: step.n,
            k: step.k,
            m: step.m,
            max_chunks: step.max_chunks,
            planes: step.planes.clone(),
            key_axes: step.key_axes.clone(),
        }
    }
    /// The scratch plane the step holds in `role`.
    fn plane(&self, role: &str) -> Result<&str, Refusal> {
        self.planes
            .iter()
            .find(|p| p.0 == role)
            .map(|p| p.1.as_str())
            .ok_or_else(|| unknown(format!("a team step without plane {role}")))
    }
    /// Whether the step holds a plane in `role`.
    fn has(&self, role: &str) -> bool {
        self.planes.iter().any(|p| p.0 == role)
    }
}

/// The binding of a scratch plane.
fn scratch(name: &str) -> String {
    binding_name(KEPT_PLANE, 0, name).unwrap_or_default()
}

/// The binding of the plane a stage reads in place when it is one of its inputs, else its scratch.
fn input(name: &str, reads: &[String]) -> String {
    if reads.iter().any(|r| r == name) {
        binding_name("plane_in", 0, name).unwrap_or_default()
    } else {
        scratch(name)
    }
}

/// The pointer to the lane's own slice of a plane, `sizes` elements wide.
fn pointer(name: &str, role: &str, sizes: i64) -> String {
    let ctype = if role == "info" || role == "piv" {
        "std::int32_t"
    } else {
        "Real"
    };
    format!(
        "{ctype}* const hawk_{role} = {}.data() + static_cast<std::size_t>(hawk_lane) * {sizes};",
        scratch(name)
    )
}

/// The factor's view over the step's planes, as one expression.
fn factor_view(step: &Step) -> Result<String, Refusal> {
    let kind = match step.op.as_str() {
        "lu" | "lu_solve" | "lu_solve_t" | "lu_inverse" | "lu_det" => "lu",
        "chol" | "chol_from" | "cho_solve" | "tri_lower" | "tri_upper_t" => "chol",
        "eigh" => "eigh",
        "qr" | "qr_solve" | "qr_gram_solve" => "qr",
        other => return Err(nib(format!("team step {other}"))),
    };
    let (name, fields) = match kind {
        "lu" => ("TeamLu", "hawk_a, hawk_piv, hawk_info"),
        "eigh" => ("TeamEigh", "hawk_w, hawk_v, hawk_work, hawk_info"),
        "qr" => ("TeamQr", "hawk_a, hawk_tau, hawk_work, hawk_info"),
        _ => ("TeamCholesky", "hawk_a, hawk_info"),
    };
    Ok(format!("{TEAM}{name}<Real, {}>{{{fields}}}", step.n))
}

/// The collective call of a factorisation, a solve or a determinant step.
fn call(step: &Step) -> Result<String, Refusal> {
    let (n, k, m) = (step.n, step.k, step.m);
    Ok(match step.op.as_str() {
        "qr" => format!("{TEAM}qr<{n}>(hawk_tm, hawk_f, hawk_a, {m});"),
        "qr_solve" => format!("{TEAM}qrSolve<{n}>(hawk_tm, hawk_f, {m}, hawk_r, hawk_x, {k});"),
        "qr_gram_solve" => format!("{TEAM}qrGramSolve<{n}>(hawk_tm, hawk_f, hawk_x, hawk_x, {k});"),
        "lu" => format!("{TEAM}lu<{n}>(hawk_tm, hawk_f, hawk_a);"),
        "chol" => format!("{TEAM}cholesky<{n}>(hawk_tm, hawk_f, hawk_a);"),
        "chol_from" => format!("{TEAM}choleskyFrom<{n}>(hawk_tm, hawk_f, hawk_a);"),
        "eigh" => format!("{TEAM}eigh<{n}>(hawk_tm, hawk_f, hawk_a);"),
        "lu_inverse" => format!("{TEAM}luInverse<{n}>(hawk_tm, hawk_f, hawk_x);"),
        "lu_det" => format!("if (hawk_tm.rank() == 0) *hawk_x = {TEAM}luDet<{n}>(hawk_f);"),
        "lu_solve" | "lu_solve_t" | "cho_solve" | "tri_lower" | "tri_upper_t" => {
            let name = match step.op.as_str() {
                "lu_solve" => "luSolve",
                "lu_solve_t" => "luSolveT",
                "cho_solve" => "choSolve",
                "tri_lower" => "triLower",
                _ => "triUpperT",
            };
            format!("{TEAM}{name}<{n}>(hawk_tm, hawk_f, hawk_x, hawk_x, {k});")
        }
        other => return Err(nib(format!("team step {other}"))),
    })
}

/// The owned form of a list of lines.
fn strs(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|l| l.to_string()).collect()
}

/// The halving tree over `hawk_sh`, `width` cells, ending with the barrier.
fn halving_tree(width: usize) -> Vec<String> {
    strs(&[&format!("for (std::size_t hawk_w = {}; hawk_w > 0; hawk_w >>= 1) {{", width / 2),
        "    for (std::size_t hawk_i = static_cast<std::size_t>(hawk_tm.rank()); hawk_i < hawk_w; hawk_i += static_cast<std::size_t>(hawk_tm.size()))",
        "        hawk_sh[hawk_i] += hawk_sh[hawk_i + hawk_w];", "    hawk_tm.barrier();", "}"])
}

/// What a stage's steps read of the wing they are written for: whether the team is spread over threads, the wing's spelling and,
/// in the banded mode, the wing's banded steps.
struct Forms<'a> {
    /// Whether the team's lanes are threads (one sample per thread) rather than one thread.
    device: bool,
    /// The wing's words for the forms the stage writes.
    spelling: &'a WingSpelling,
    /// The wing's banded steps, in the banded mode.
    band: Option<&'a BandedSteps>,
}

/// The declaration of a team's scratch of `width` partial sums: shared by the team's threads.
fn partials_decl(width: usize, forms: &Forms) -> String {
    format!("{}Real hawk_sh[{width}];", forms.spelling.shared_qualifier)
}

/// The groups a team stage's scratch is split into: the width of the step's partials plane, which the plan that made the stage
/// states. The halving tree needs a power of two.
fn groups_of(step: &Step, sizes: &[(String, i64)]) -> Result<usize, Refusal> {
    let name = step.plane("gp")?;
    let width = sizes
        .iter()
        .find(|plane| plane.0 == name)
        .map(|plane| plane.1)
        .ok_or_else(|| unknown("a team plane without width"))?;
    match usize::try_from(width) {
        Ok(groups) if groups.is_power_of_two() => Ok(groups),
        _ => Err(nib(format!(
            "a block sum split into {width} groups (a power of two is needed)"
        ))),
    }
}

/// The call of a block sum: the team of key `hawk_lane` sums that key's rows into its block, then
/// copies the block to the output plane when the sum is stored. A key reads its own rows and never
/// a caller's index map: under a map the factors sit at each listed sample's own row of a scratch
/// the run starts zeroed, so a row no listed sample wrote adds an exact zero, any order of the map
/// sums the same, and a word outside the samples (skipped and claimed by the stage that stores the
/// factors) drops only its own share.
fn block_sum(step: &Step, sizes: &[(String, i64)], forms: &Forms) -> Result<Vec<String>, Refusal> {
    let (p, q, per) = (step.n, step.k, step.m.max(1));
    let mut lines = strs(&[
        "const std::size_t hawk_key = static_cast<std::size_t>(hawk_lane);",
        "const std::size_t hawk_keys = static_cast<std::size_t>(count);",
        "const std::size_t hawk_rows = static_cast<std::size_t>(nSamples) / hawk_keys;",
    ]);
    let stride_v = factor_pointers(step, q, forms, &mut lines)?;
    // the rows of a key that are not one contiguous range are named by their lanes
    let by_sample = step.key_axes.is_some();
    if by_sample {
        let (first, row) = key_samples(step)?;
        lines.push(format!(
            "const auto hawk_row = [&](std::size_t hawk_r) {{ return {first} + {row}; }};"
        ));
    }
    let call_head = format!(
        "{TEAM}blockSum{}<{p}, {q}>(hawk_tm, ",
        if by_sample { "Rows" } else { "" }
    );
    if step.has("gp") {
        lines.extend(grouped_store(step, groups_of(step, sizes)?, forms)?);
        return Ok(lines);
    }
    if forms.band.is_some() {
        return Err(nib(
            "a team step block_sum without partial groups in a banded scalar mode",
        ));
    }
    let first = "hawk_key * hawk_rows";
    if !step.has("g") {
        lines.push(format!(
            "Real* const hawk_out = {}.data();",
            scratch(step.plane("out")?)
        ));
        let out_strides = format!("{q} * hawk_keys, hawk_keys");
        lines.push(if by_sample {
            format!("{call_head}hawk_out + hawk_key, hawk_u, hawk_v, hawk_rows, hawk_row, {p}, {stride_v}, {out_strides}, {per});")
        } else {
            format!("{call_head}hawk_out + hawk_key, hawk_u, hawk_v, {first}, hawk_rows, {p}, {stride_v}, nullptr, {out_strides}, {per});")
        });
        return Ok(lines);
    }
    let g = step.plane("g")?;
    let width = sizes
        .iter()
        .find(|x| x.0 == g)
        .map(|x| x.1)
        .ok_or_else(|| unknown("a team plane without width"))?;
    lines.push(pointer(g, "g", width));
    lines.push(if by_sample {
        format!("{call_head}hawk_g, hawk_u, hawk_v, hawk_rows, hawk_row, {p}, {stride_v}, 0, 0, {per});")
    } else {
        format!("{call_head}hawk_g, hawk_u, hawk_v, {first}, hawk_rows, {p}, {stride_v}, nullptr, 0, 0, {per});")
    });
    if step.has("out") {
        lines.push(format!(
            "Real* const hawk_out = {}.data();",
            scratch(step.plane("out")?)
        ));
        lines.extend(strs(&[&format!("for (std::size_t hawk_e = static_cast<std::size_t>(hawk_tm.rank()); hawk_e < {}; hawk_e += static_cast<std::size_t>(hawk_tm.size()))", p * q),
            "    hawk_out[hawk_key + hawk_e * hawk_keys] = hawk_g[hawk_e];"]));
    }
    Ok(lines)
}

/// The pointers to the factors a block sum reads (`u`, `v`); returns the stride of `v`, zero when
/// it is the single one.
fn factor_pointers(
    step: &Step,
    q: i64,
    forms: &Forms,
    lines: &mut Vec<String>,
) -> Result<String, Refusal> {
    if step.has("u") {
        lines.push(format!(
            "const Real* const hawk_u = {}.data();",
            scratch(step.plane("u")?)
        ))
    }
    Ok(if step.has("v") {
        lines.push(format!(
            "const Real* const hawk_v = {}.data();",
            scratch(step.plane("v")?)
        ));
        q.to_string()
    } else {
        let one = forms.band.map_or("Real(1)", |band| band.one);
        lines.extend(strs(&[
            &format!("const Real hawk_one = {one};"),
            "const Real* const hawk_v = &hawk_one;",
        ]));
        "0".to_string()
    })
}

/// The statements of a block sum whose partial groups are stored: each group's value is read,
/// folded by the halving tree and
/// the result written to the output plane.
fn grouped_store(step: &Step, groups: usize, forms: &Forms) -> Result<Vec<String>, Refusal> {
    if let Some(band) = forms.band {
        return Ok((band.block_groups)(
            &scratch(step.plane("gp")?),
            &scratch(step.plane("out")?),
            groups,
        ));
    }
    let mut lines = vec![];
    lines.push(partials_decl(groups, forms));
    lines.extend(strs(&[&format!("for (std::size_t hawk_i = static_cast<std::size_t>(hawk_tm.rank()); hawk_i < {groups}; hawk_i += static_cast<std::size_t>(hawk_tm.size()))"),
        &format!("    hawk_sh[hawk_i] = {}.data()[hawk_key * {groups} + hawk_i];", scratch(step.plane("gp")?)), "hawk_tm.barrier();"]));
    lines.extend(halving_tree(groups));
    lines.extend(strs(&[
        &format!(
            "if (hawk_tm.rank() == 0) {}.data()[hawk_key] = hawk_sh[0];",
            scratch(step.plane("out")?)
        ),
        "hawk_tm.barrier();",
    ]));
    Ok(lines)
}

/// The fold of a block part on the host: one thread adds the rows of every virtual lane in order.
fn host_fold(term: &str, groups: usize) -> Vec<String> {
    let virtual_lanes = FOLD_LANES * groups;
    strs(&[&format!("for (std::size_t hawk_t = 0; hawk_t < {FOLD_LANES}; ++hawk_t) hawk_sh[hawk_t] = Real(0);"),
        &format!("for (std::size_t hawk_b = hawk_grp * {FOLD_LANES}; hawk_b < hawk_rows; hawk_b += {virtual_lanes}) {{"),
        &format!("    const std::size_t hawk_m = hawk_rows - hawk_b < {FOLD_LANES} ? hawk_rows - hawk_b : {FOLD_LANES};"),
        "    for (std::size_t hawk_t = 0; hawk_t < hawk_m; ++hawk_t) {", "        const std::size_t hawk_r = hawk_b + hawk_t;",
        &format!("        hawk_sh[hawk_t] += {term};"), "    }", "}"])
}

/// The fold of a block part on the device: each thread of the team adds the rows of its own virtual lanes in order.
fn device_fold(term: &str, groups: usize) -> Vec<String> {
    let virtual_lanes = FOLD_LANES * groups;
    strs(&[&format!("for (std::size_t hawk_t = static_cast<std::size_t>(hawk_tm.rank()); hawk_t < {FOLD_LANES}; hawk_t += static_cast<std::size_t>(hawk_tm.size())) {{"),
        "    Real hawk_s = Real(0);",
        &format!("    for (std::size_t hawk_r = hawk_grp * {FOLD_LANES} + hawk_t; hawk_r < hawk_rows; hawk_r += {virtual_lanes})"),
        &format!("        hawk_s += {term};"), "    hawk_sh[hawk_t] = hawk_s;", "}"])
}

/// The flat sample of coordinate-list position `index` over `axes` (slowest first): the index decomposed in the mixed radix of the axes'
/// extents, each coordinate times its axis's stride. The run-time first axis needs no extent: it takes what the others leave.
fn sample_of(axes: &[&KeyAxis], index: &str) -> Result<String, Refusal> {
    let mut terms = vec![];
    for (at, axis) in axes.iter().enumerate() {
        let inner: i64 = axes[at + 1..]
            .iter()
            .map(|a| {
                a.extent
                    .ok_or_else(|| unknown("a run-time sample axis inside another"))
            })
            .product::<Result<i64, Refusal>>()?;
        let quotient = if inner == 1 {
            index.to_string()
        } else {
            format!("{index} / {inner}")
        };
        let coordinate = match (at, axis.extent) {
            (0, _) | (_, None) => quotient,
            (_, Some(extent)) => format!("({quotient}) % {extent}"),
        };
        terms.push(format!("({coordinate}) * {}", axis.stride));
    }
    Ok(terms.join(" + "))
}

/// How a block part finds the lanes of its key: the offset of the key's first lane and the lane of row `hawk_r` from it. A key that
/// owns the lanes `key * rows ..` is the plain pair; otherwise both follow from the strides of the kept and the summed axes, the
/// summed ones in sample order, which is the order the ordered contract adds in.
fn key_samples(step: &Step) -> Result<(String, String), Refusal> {
    let Some(axes) = &step.key_axes else {
        return Ok(("hawk_key * hawk_rows".to_string(), "hawk_r".to_string()));
    };
    let (kept, summed): (Vec<&KeyAxis>, Vec<&KeyAxis>) = axes.iter().partition(|a| a.kept);
    Ok((sample_of(&kept, "hawk_key")?, sample_of(&summed, "hawk_r")?))
}

/// The first stage of a plain ordered sum: block `hawk_lane` folds its group of virtual lanes by
/// the halving tree and writes
/// the group's value to its cell of the partials plane.
fn block_part(
    step: &Step,
    sizes: &[(String, i64)],
    reads: &[String],
    forms: &Forms,
) -> Result<Vec<String>, Refusal> {
    let groups = groups_of(step, sizes)?;
    let (first, row) = key_samples(step)?;
    let mut lines = strs(&[
        &format!("const std::size_t hawk_key = static_cast<std::size_t>(hawk_lane) / {groups};"),
        &format!("const std::size_t hawk_grp = static_cast<std::size_t>(hawk_lane) % {groups};"),
        &format!("const std::size_t hawk_keys = static_cast<std::size_t>(count) / {groups};"),
        "const std::size_t hawk_rows = static_cast<std::size_t>(nSamples) / hawk_keys;",
        &format!(
            "const Real* const hawk_u = {}.data() + {first};",
            input(step.plane("u")?, reads)
        ),
    ]);
    let term = if step.has("v") {
        lines.push(format!(
            "const Real* const hawk_v = {}.data() + {first};",
            input(step.plane("v")?, reads)
        ));
        format!("hawk_u[{row}] * hawk_v[{row}]")
    } else {
        format!("hawk_u[{row}]")
    };
    let term = term.as_str();
    if let Some(band) = forms.band {
        lines.extend((band.block_fold)(
            &scratch(step.plane("gp")?),
            step.has("v"),
            groups,
            &row,
        ));
        return Ok(lines);
    }
    lines.push(partials_decl(FOLD_LANES, forms));
    lines.extend(if forms.device {
        device_fold(term, groups)
    } else {
        host_fold(term, groups)
    });
    lines.push("hawk_tm.barrier();".to_string());
    lines.extend(halving_tree(FOLD_LANES));
    lines.extend(strs(&[
        &format!(
            "if (hawk_tm.rank() == 0) {}.data()[hawk_key * {groups} + hawk_grp] = hawk_sh[0];",
            scratch(step.plane("gp")?)
        ),
        "hawk_tm.barrier();",
    ]));
    Ok(lines)
}

/// The call of an ordered fold: the team of key `hawk_lane` adds the key's contributions to each of
/// the `n` slots in sample order.
fn ordered_fold(step: &Step, forms: &Forms) -> Result<Vec<String>, Refusal> {
    let n = step.n;
    if let Some(band) = forms.band {
        return Ok((band.ordered_fold)(
            n,
            &scratch(step.plane("v")?),
            &scratch(step.plane("i")?),
            &scratch(step.plane("out")?),
        ));
    }
    Ok(strs(&["const std::size_t hawk_key = static_cast<std::size_t>(hawk_lane);",
        "const std::size_t hawk_rows = static_cast<std::size_t>(nSamples) / static_cast<std::size_t>(count);",
        &format!("const Real* const hawk_v = {}.data();", scratch(step.plane("v")?)),
        &format!("const Real* const hawk_c = {}.data();", scratch(step.plane("i")?)),
        &format!("Real* const hawk_out = {}.data();", scratch(step.plane("out")?)),
        &format!("for (std::size_t hawk_e = static_cast<std::size_t>(hawk_tm.rank()); hawk_e < {n}; hawk_e += static_cast<std::size_t>(hawk_tm.size())) {{"),
        "    Real hawk_s = Real(0);", "    for (std::size_t hawk_r = 0; hawk_r < hawk_rows; ++hawk_r)",
        &format!("        hawk_s += hawk_v[(hawk_key * hawk_rows + hawk_r) * {n} + hawk_e];"),
        &format!("    hawk_out[static_cast<std::size_t>(hawk_c[hawk_key * {n} + hawk_e])] = hawk_s;"), "}", "hawk_tm.barrier();"]))
}

/// The chunks of an ordered scatter: `min(max_chunks, max(1, nSamples / cells))`.
fn chunk_count(step: &Step) -> Result<Vec<String>, Refusal> {
    if step.max_chunks == 0 {
        return Err(unknown("an ordered scatter step without max_chunks"));
    }
    let m = step.max_chunks;
    Ok(strs(&[
        "const std::size_t hawk_cells = static_cast<std::size_t>(count);",
        "const std::size_t hawk_fit = static_cast<std::size_t>(nSamples) / hawk_cells;",
        &format!(
            "const std::size_t hawk_chunks = hawk_fit < 1 ? 1 : (hawk_fit > {m} ? {m} : hawk_fit);"
        ),
    ]))
}

/// An ordered scatter's first stage: block `hawk_lane` zeroes its cell's partial sums; block 0
/// writes the cell count.
fn scatter_zero(step: &Step, forms: &Forms) -> Result<Vec<String>, Refusal> {
    let mut lines = chunk_count(step)?;
    let (pointer, zero) = if let Some(band) = forms.band {
        (band.scatter_zero)(&scratch(step.plane("part")?))
    } else {
        (
            format!("Real* const hawk_p = {}.data() + static_cast<std::size_t>(hawk_lane) * hawk_chunks;", scratch(step.plane("part")?)),
            "Real(0)".to_string(),
        )
    };
    lines.extend(strs(&[&pointer,
        &format!("std::int32_t* const hawk_m = const_cast<std::int32_t*>({}.data());", scratch(step.plane("status")?)),
        "if (hawk_tm.rank() == 0) {", &format!("    for (std::size_t hawk_b = 0; hawk_b < hawk_chunks; ++hawk_b) hawk_p[hawk_b] = {zero};"),
        "    if (hawk_lane == 0) hawk_m[0] = static_cast<std::int32_t>(hawk_cells);", "}", "hawk_tm.barrier();"]));
    Ok(lines)
}

/// An ordered scatter's middle stage: block `hawk_lane` adds the slots of its lane chunk, serially,
/// into its own partial sums.
fn scatter_chunks(step: &Step, forms: &Forms) -> Result<Vec<String>, Refusal> {
    let n = step.n;
    let part = if let Some(band) = forms.band {
        (band.scatter_part)(&scratch(step.plane("part")?))
    } else {
        format!(
            "Real* const hawk_p = {}.data();",
            scratch(step.plane("part")?)
        )
    };
    let mut lines = strs(&["const std::size_t hawk_chunks = static_cast<std::size_t>(count);",
        "const std::size_t hawk_span = (static_cast<std::size_t>(nSamples) + hawk_chunks - 1) / hawk_chunks;",
        "const std::size_t hawk_lo = static_cast<std::size_t>(hawk_lane) * hawk_span;",
        "const std::size_t hawk_hi = hawk_lo + hawk_span < static_cast<std::size_t>(nSamples) ? hawk_lo + hawk_span : static_cast<std::size_t>(nSamples);",
        &format!("std::int32_t* const hawk_k = const_cast<std::int32_t*>({}.data());", scratch(step.plane("k")?)),
        &format!("const Real* const hawk_v = {}.data();", scratch(step.plane("v")?)),
        &part,
        &format!("std::int32_t* const hawk_m = const_cast<std::int32_t*>({}.data());", scratch(step.plane("status")?)),
        "const std::int64_t hawk_cells = hawk_m[0];"]);
    lines.extend(if forms.device {
        device_walk(n, forms)?
    } else {
        serial_walk(n, forms)
    });
    Ok(lines)
}

/// The slots of a chunk added serially by one thread of the team, in order.
fn serial_walk(n: i64, forms: &Forms) -> Vec<String> {
    let add = if let Some(band) = forms.band {
        (band.slot_add)()
    } else {
        "            hawk_p[static_cast<std::size_t>(hawk_key) * hawk_chunks + static_cast<std::size_t>(hawk_lane)] += hawk_v[hawk_r];".to_string()
    };
    strs(&[
        "if (hawk_tm.rank() == 0)",
        &format!(
            "    for (std::size_t hawk_r = hawk_lo * {n}; hawk_r < hawk_hi * {n}; ++hawk_r) {{"
        ),
        "        const std::int32_t hawk_key = hawk_k[hawk_r];",
        "        if (hawk_key == -1) continue;",
        "        if (hawk_key >= 0 && hawk_key < hawk_cells)",
        &add,
        "        else",
        "            hawk_m[1 + hawk_lane] = 1;",
        "        hawk_k[hawk_r] = -1;",
        "    }",
        "hawk_tm.barrier();",
    ])
}

/// The slots of a chunk on the device: up to 1024 cells, a warp takes 32 rows at a time into a shared bin, each thread owning the
/// cells of its residue modulo 32 and adding them in row order, so every cell's sum has the order of the serial walk; a larger
/// target walks serially.
fn device_walk(n: i64, forms: &Forms) -> Result<Vec<String>, Refusal> {
    let shuffle = forms
        .spelling
        .lane_shuffle
        .ok_or_else(|| nib("a team walk over a chunk's slots on a wing that shuffles no lane"))?;
    let bins = forms.band.map(|band| (band.bin_forms)());
    let decl = bins.as_ref().map_or(
        format!("{}Real hawk_bin[1024];", forms.spelling.shared_qualifier),
        |b| b.decl.clone(),
    );
    let zero = bins
        .as_ref()
        .map_or("Real(0)".to_string(), |b| b.zero.clone());
    let shuffled = bins.as_ref().map_or(
        vec![format!(
            "                const Real hawk_x = {};",
            shuffle("hawk_mv", "hawk_src")
        )],
        |b| b.shuffled.clone(),
    );
    let add = bins.as_ref().map_or(
        "                    hawk_bin[hawk_key] += hawk_x;".to_string(),
        |b| b.add.clone(),
    );
    let combine = bins.as_ref().map_or(
        "        hawk_p[hawk_j * hawk_chunks + static_cast<std::size_t>(hawk_lane)] += hawk_bin[hawk_j];".to_string(),
        |b| b.combine.clone(),
    );
    let mut lines = strs(&[
        &decl,
        "if (hawk_cells <= 1024) {",
        &format!("    for (std::size_t hawk_j = static_cast<std::size_t>(hawk_tm.rank()); hawk_j < static_cast<std::size_t>(hawk_cells); hawk_j += static_cast<std::size_t>(hawk_tm.size())) hawk_bin[hawk_j] = {zero};"),
        "    hawk_tm.barrier();",
        "    if (hawk_tm.rank() < 32) {",
        "        const unsigned hawk_ln = static_cast<unsigned>(hawk_tm.rank());",
        &format!("        const std::size_t hawk_end = hawk_hi * {n};"),
        &format!("        for (std::size_t hawk_b = hawk_lo * {n}; hawk_b < hawk_end; hawk_b += 32) {{"),
        "            const std::size_t hawk_r = hawk_b + hawk_ln;",
        "            const bool hawk_in = hawk_r < hawk_end;",
        "            const std::int32_t hawk_mk = hawk_in ? hawk_k[hawk_r] : -1;",
        "            const Real hawk_mv = hawk_in ? hawk_v[hawk_r] : Real{};",
        "            unsigned hawk_mine = 0u, hawk_bad = 0u;",
        "            for (unsigned hawk_i = 0; hawk_i < 32; ++hawk_i) {",
        &format!(
            "                const std::int32_t hawk_key = {};",
            shuffle("hawk_mk", "hawk_i")
        ),
        "                if (hawk_key == -1) continue;",
        "                if (hawk_key >= 0 && hawk_key < hawk_cells) {",
        "                    if ((static_cast<unsigned>(hawk_key) & 31u) == hawk_ln) hawk_mine |= 1u << hawk_i;",
        "                } else hawk_bad = 1u;",
        "            }",
        "            if (hawk_bad && hawk_ln == 0) hawk_m[1 + hawk_lane] = 1;",
        "            while (__any_sync(0xffffffffu, hawk_mine != 0u)) {",
        "                const unsigned hawk_src = hawk_mine != 0u ? static_cast<unsigned>(__ffs(hawk_mine) - 1) : 0u;",
    ]);
    lines.extend(shuffled);
    lines.extend(strs(&[
        &format!(
            "                const std::int32_t hawk_key = {};",
            shuffle("hawk_mk", "hawk_src")
        ),
        "                if (hawk_mine != 0u) {",
        &add,
        "                    hawk_mine &= hawk_mine - 1u;",
        "                }",
        "            }",
        "            if (hawk_in && hawk_mk != -1) hawk_k[hawk_r] = -1;",
        "        }",
        "    }",
        "    hawk_tm.barrier();",
        "    for (std::size_t hawk_j = static_cast<std::size_t>(hawk_tm.rank()); hawk_j < static_cast<std::size_t>(hawk_cells); hawk_j += static_cast<std::size_t>(hawk_tm.size()))",
        &combine,
        "} else {",
    ]));
    lines.extend(serial_walk(n, forms));
    lines.push("}".to_string());
    Ok(lines)
}

/// An ordered scatter's last stage: one thread adds the cell's partial sums in chunk order and the
/// total to the cell.
fn scatter_cells(step: &Step, forms: &Forms) -> Result<Vec<String>, Refusal> {
    let mut lines = chunk_count(step)?;
    if let Some(band) = forms.band {
        return Ok((band.scatter_cells)(
            lines,
            &scratch(step.plane("part")?),
            &scratch(step.plane("out")?),
        ));
    }
    lines.extend(strs(&[&format!("const Real* const hawk_p = {}.data() + static_cast<std::size_t>(hawk_lane) * hawk_chunks;", scratch(step.plane("part")?)),
        &format!("Real* const hawk_out = {}.data();", scratch(step.plane("out")?)), "if (hawk_tm.rank() == 0) {", "    Real hawk_s = Real(0);",
        "    for (std::size_t hawk_b = 0; hawk_b < hawk_chunks; ++hawk_b) hawk_s += hawk_p[hawk_b];",
        "    hawk_out[hawk_lane] += hawk_s;", "}", "hawk_tm.barrier();"]));
    Ok(lines)
}

/// The statements of one step, before indentation: pointers to the planes, the factor view and the
/// call, or the step's own form.
fn step_lines(
    step: &Step,
    sizes: &[(String, i64)],
    reads: &[String],
    forms: &Forms,
) -> Result<Vec<String>, Refusal> {
    match step.op.as_str() {
        "ordered_fold" => return ordered_fold(step, forms),
        "scatter_zero" => return scatter_zero(step, forms),
        "scatter_chunks" => return scatter_chunks(step, forms),
        "scatter_cells" => return scatter_cells(step, forms),
        "block_part" => return block_part(step, sizes, reads, forms),
        "block_sum" => return block_sum(step, sizes, forms),
        _ => {}
    }
    if forms.band.is_some() {
        return Err(nib(format!(
            "team step {} in a banded scalar mode",
            step.op
        )));
    }
    let mut lines = vec![];
    for (role, name) in &step.planes {
        let width = sizes
            .iter()
            .find(|x| &x.0 == name)
            .map(|x| x.1)
            .ok_or_else(|| unknown("a team plane without width"))?;
        lines.push(pointer(name, role, width));
    }
    if step.op == "eigh_warp" {
        lines.extend(eigh_warp(step, forms.spelling)?);
        return Ok(lines);
    }
    lines.push(format!("const auto hawk_f = {};", factor_view(step)?));
    lines.push(call(step)?);
    Ok(lines)
}

/// The eigenvalues of an order-32 matrix, worked by one warp on the device (lane `l` of the team keeps the `l`-th smallest) and by
/// the one-thread routine on the host, whose team is one thread. A preprocessor line starts at the left margin (`stage_body` does
/// not indent it); the routine's own barrier is not the team's, so the stage ends with the team's.
fn eigh_warp(step: &Step, spelling: &WingSpelling) -> Result<Vec<String>, Refusal> {
    // the routines are written for exactly this order
    if step.n != 32 {
        return Err(nib(format!("a warp eigh of order {}", step.n)));
    }
    let scratch = format!(
        "{}aether::linalg::warp::EighValuesScratch<Real> hawk_scratch;",
        spelling.device_shared
    );
    Ok(strs(&[
        "#if defined(__CUDA_ARCH__)",
        &scratch,
        "if (hawk_tm.rank() < 32) {",
        "    const auto hawk_r = aether::linalg::warp::eighValues<32>(hawk_scratch, static_cast<const Real*>(hawk_a));",
        "    hawk_w[hawk_tm.rank()] = hawk_r.w;",
        "    if (hawk_tm.rank() == 0) *hawk_info = hawk_r.info;",
        "}",
        "#else       // the host's team of one: the one-thread form, same bits",
        "aether::linalg::EighValues<Real, 32> hawk_r;",
        "aether::linalg::eighValues<32>(hawk_r, static_cast<const Real*>(hawk_a));",
        "for (int hawk_k = 0; hawk_k < 32; ++hawk_k) hawk_w[hawk_k] = hawk_r.w[hawk_k];",
        "*hawk_info = aether::linalg::info(hawk_r);",
        "#endif",
        "hawk_tm.barrier();",
    ]))
}

/// The body of a team stage: the team and lane bindings, then each step in a scope of its own.
/// Written for a float stage on either target; a banded stage is written on the device, for the ordered sums and scatters. A
/// stage reads no index map: under a sample set its inputs are the scratch the stage before it stored at each listed sample's
/// own row, so a stage that would read an input plane in place, every sample of it, is refused by name.
pub fn stage_body(
    ctx: RxCtxPtr,
    unit: &Unit,
    stage: &TeamStage,
    wing: WingView,
) -> Result<Rendered, Refusal> {
    if stage.active.is_some() && !stage.reads.is_empty() {
        return Err(nib(
            "a team stage over a sample set that reads an input plane in place",
        ));
    }
    // only a wing that writes the banded mode writes the banded forms of the ordered sums and scatters
    let banded = unit.scalar == Scalar::Emulated;
    if banded && !wing.facts.writes_emulated {
        return Err(nib(format!(
            "a team stage in a banded scalar mode on the {}",
            wing.facts.name
        )));
    }
    let forms = Forms {
        device: wing.facts.sample_per_thread,
        spelling: &wing.spelling,
        band: if banded {
            Some(wing.banded.as_ref().ok_or_else(|| {
                fault(format!(
                    "the {} states the banded mode and no banded steps",
                    wing.facts.name
                ))
            })?)
        } else {
            None
        },
    };
    let sizes = stage.planes.clone();
    let mut reads = vec![];
    for &node in &stage.reads {
        // a team kernel reads its input as one contiguous slice per sample, which a held plane's layout need not be; team stages
        // hold nothing, so only a stage made by hand reaches this
        if crate::body::is_held_plane(ctx, node)? {
            return Err(nib("a held plane read by a team stage"));
        }
        reads.push(crate::ir::spelled_text(ctx, node, "name")?.unwrap_or_default());
    }
    // every stage binds the team through the collective namespace
    let mut needs = Needs::default();
    needs.record(Need::Linalg);
    needs.record(Need::Team);
    let mut lines = vec![
        format!("        const {TEAM}Team hawk_tm = {TEAM}Team::here();"),
        "        const long long hawk_lane = hawk_i;".to_string(),
    ];
    for typed in &stage.steps {
        let step = Step::from_typed(typed);
        lines.push(format!("        {{  // {}, n = {}", step.op, step.n));
        lines.extend(
            step_lines(&step, &sizes, &reads, &forms)?
                .into_iter()
                .map(|l| match l.starts_with('#') {
                    true => l,
                    false => format!("            {l}"),
                }),
        );
        lines.push("        }".to_string());
    }
    Ok(Rendered {
        text: lines.join("\n"),
        needs,
    })
}

#[cfg(test)]
mod tests {
    //! The groups of a block sum are read from the partials plane's width, not baked in.
    use super::*;

    /// The spelling of the steps these tests write, none of which spells a qualifier or a shuffle.
    const PLAIN: WingSpelling = WingSpelling {
        helper_qualifier: "",
        shared_qualifier: "",
        device_shared: "SHARED ",
        register_index_loop: "",
        lane_shuffle: None,
    };

    /// The plain forms, with the team spread over threads (`device`) or not.
    fn forms(device: bool) -> Forms<'static> {
        Forms {
            device,
            spelling: &PLAIN,
            band: None,
        }
    }

    /// A step that holds a partials plane named `gp`.
    fn step() -> Step {
        Step {
            op: "block_part".into(),
            n: 1,
            k: 1,
            m: 1,
            max_chunks: 0,
            planes: vec![("gp".into(), "parts".into())],
            key_axes: None,
        }
    }

    /// A warp eigh step over the planes `a`, `info` and `w` of order `n`.
    fn warp_step(n: i64) -> Step {
        Step {
            op: "eigh_warp".into(),
            n,
            k: 1,
            m: 0,
            max_chunks: 0,
            planes: ["a", "info", "w"]
                .map(|role| (role.to_string(), format!("tm0_{role}")))
                .to_vec(),
            key_axes: None,
        }
    }

    /// Oracle: the text of the eigenvalue stage the previous emitter wrote for a warp eigh, line by line (its device branch calling the
    /// warp routine with a shared scratch, its host branch the one-thread routine, one barrier of the team after both).
    #[test]
    fn a_warp_eigh_step_is_the_previous_emitters_lines() {
        let sizes = [
            ("tm0_a".to_string(), 1024),
            ("tm0_info".to_string(), 1),
            ("tm0_w".to_string(), 32),
        ];
        let lines = step_lines(&warp_step(32), &sizes, &[], &forms(true)).unwrap();
        let (pointers, text) = lines.split_at(3);
        assert!(
            pointers[0].starts_with("Real* const hawk_a = "),
            "{}",
            pointers[0]
        );
        assert!(
            pointers[1].starts_with("std::int32_t* const hawk_info = "),
            "{}",
            pointers[1]
        );
        assert!(
            pointers[2].starts_with("Real* const hawk_w = "),
            "{}",
            pointers[2]
        );
        assert_eq!(
            text.join("\n"),
            [
                "#if defined(__CUDA_ARCH__)",
                "SHARED aether::linalg::warp::EighValuesScratch<Real> hawk_scratch;",
                "if (hawk_tm.rank() < 32) {",
                "    const auto hawk_r = aether::linalg::warp::eighValues<32>(hawk_scratch, static_cast<const Real*>(hawk_a));",
                "    hawk_w[hawk_tm.rank()] = hawk_r.w;",
                "    if (hawk_tm.rank() == 0) *hawk_info = hawk_r.info;",
                "}",
                "#else       // the host's team of one: the one-thread form, same bits",
                "aether::linalg::EighValues<Real, 32> hawk_r;",
                "aether::linalg::eighValues<32>(hawk_r, static_cast<const Real*>(hawk_a));",
                "for (int hawk_k = 0; hawk_k < 32; ++hawk_k) hawk_w[hawk_k] = hawk_r.w[hawk_k];",
                "*hawk_info = aether::linalg::info(hawk_r);",
                "#endif",
                "hawk_tm.barrier();",
            ]
            .join("\n")
        );
    }

    #[test]
    fn a_warp_eigh_of_another_order_is_not_written() {
        let sizes = [
            ("tm0_a".to_string(), 256),
            ("tm0_info".to_string(), 1),
            ("tm0_w".to_string(), 16),
        ];
        let why = step_lines(&warp_step(16), &sizes, &[], &forms(true)).unwrap_err();
        assert!(
            why.reason.contains("a warp eigh of order 16"),
            "{}",
            why.reason
        );
    }

    #[test]
    fn the_groups_are_the_width_of_the_partials_plane() {
        let planes = |width| vec![("parts".to_string(), width)];
        assert_eq!(groups_of(&step(), &planes(64)), Ok(64));
        assert_eq!(groups_of(&step(), &planes(32)), Ok(32));
        let why = groups_of(&step(), &planes(48)).unwrap_err();
        assert!(why.reason.contains("48 groups"), "{}", why.reason);
        assert!(groups_of(&step(), &[]).is_err());
    }

    /// The lanes of a (2 summed-leading, 3 kept) grid: axis `a` of 3 runs along the stride 4, `b` of 4 is the fastest.
    fn leading_axis_sum() -> Step {
        let axis = |extent, stride, kept| KeyAxis {
            extent,
            stride,
            kept,
        };
        part_step(Some(vec![axis(None, 4, false), axis(Some(4), 1, true)]))
    }

    /// The first stage of a plain sum of the plane `x` over the lanes `key_axes` states.
    fn part_step(key_axes: Option<Vec<KeyAxis>>) -> Step {
        Step {
            key_axes,
            planes: vec![("gp".into(), "parts".into()), ("u".into(), "x".into())],
            ..step()
        }
    }

    fn part_text(step: &Step) -> String {
        let sizes = [("parts".to_string(), 64)];
        let lines = step_lines(step, &sizes, &["x".to_string()], &forms(false)).unwrap();
        lines.join("\n")
    }

    /// A key that owns a contiguous range reads its rows from `key * rows`; a key of a leading summed axis finds its first lane
    /// from its coordinate along the kept axis and each row's lane from the stride of the summed axis.
    #[test]
    fn a_leading_axis_sum_indexes_its_samples_by_stride_and_a_trailing_one_keeps_the_contiguous_text(
    ) {
        let trailing = part_text(&part_step(None));
        assert!(
            trailing.contains(".data() + hawk_key * hawk_rows;"),
            "{trailing}"
        );
        assert!(
            trailing.contains("hawk_sh[hawk_t] += hawk_u[hawk_r];"),
            "{trailing}"
        );
        let leading = part_text(&leading_axis_sum());
        assert!(leading.contains(".data() + (hawk_key) * 1;"), "{leading}");
        assert!(
            leading.contains("hawk_sh[hawk_t] += hawk_u[(hawk_r) * 4];"),
            "{leading}"
        );
    }

    /// A summed axis between two kept ones is addressed by its own stride, and the kept coordinates follow the mixed radix.
    #[test]
    fn a_summed_middle_axis_is_decomposed_in_the_mixed_radix_of_the_kept_axes() {
        let axis = |extent, stride, kept| KeyAxis {
            extent,
            stride,
            kept,
        };
        let step = part_step(Some(vec![
            axis(None, 12, true),
            axis(Some(3), 4, false),
            axis(Some(4), 1, true),
        ]));
        let text = part_text(&step);
        assert!(
            text.contains(".data() + (hawk_key / 4) * 12 + ((hawk_key) % 4) * 1;"),
            "{text}"
        );
        assert!(text.contains("hawk_u[(hawk_r) * 4]"), "{text}");
    }

    /// A block sum of a wide term over lanes that are not a key's contiguous range reads its rows through a lane walk, and the
    /// contiguous text is the one it always was.
    #[test]
    fn a_wide_block_sum_over_a_leading_or_a_middle_axis_walks_the_samples_of_its_rows() {
        let sum = |key_axes| Step {
            op: "block_sum".into(),
            n: 2,
            k: 3,
            key_axes,
            planes: vec![
                ("u".into(), "x".into()),
                ("v".into(), "y".into()),
                ("out".into(), "o".into()),
            ],
            ..step()
        };
        let text = |step: &Step| {
            let lines = step_lines(step, &[], &[], &forms(false)).unwrap();
            lines.join("\n")
        };
        let trailing = text(&sum(None));
        assert!(!trailing.contains("hawk_row ="), "{trailing}");
        assert!(
            trailing.contains("blockSum<2, 3>(hawk_tm, hawk_out + hawk_key, hawk_u, hawk_v, hawk_key * hawk_rows, hawk_rows, 2, 3, nullptr, 3 * hawk_keys, hawk_keys, 1);"),
            "{trailing}"
        );
        let axis = |extent, stride, kept| KeyAxis {
            extent,
            stride,
            kept,
        };
        let leading = text(&sum(leading_axis_sum().key_axes));
        assert!(
            leading.contains("return (hawk_key) * 1 + (hawk_r) * 4; };"),
            "{leading}"
        );
        assert!(
            leading.contains("blockSumRows<2, 3>(hawk_tm, hawk_out + hawk_key, hawk_u, hawk_v, hawk_rows, hawk_row, 2, 3, 3 * hawk_keys, hawk_keys, 1);"),
            "{leading}"
        );
        let middle = text(&sum(Some(vec![
            axis(None, 12, true),
            axis(Some(3), 4, false),
            axis(Some(4), 1, true),
        ])));
        assert!(
            middle.contains("return (hawk_key / 4) * 12 + ((hawk_key) % 4) * 1 + (hawk_r) * 4; };"),
            "{middle}"
        );
    }

    /// Banded steps that write only the row a block part's fold is handed: the core's share of a banded step is that row.
    const ROW_ONLY: BandedSteps = BandedSteps {
        one: "",
        block_groups: |_, _, _| vec![],
        block_fold: |_, _, _, row| vec![format!("fold over row {row}")],
        ordered_fold: |_, _, _, _| vec![],
        scatter_zero: |_| (String::new(), String::new()),
        scatter_part: |_| String::new(),
        scatter_cells: |_, _, _| vec![],
        slot_add: String::new,
        bin_forms: || unreachable!("no test writes a bin"),
    };

    /// The banded first stage of a plain sum hands the banded fold the same lane rule as the plain one, after the same
    /// pointers.
    #[test]
    fn a_banded_ordered_sum_over_a_leading_axis_indexes_its_samples_by_stride() {
        let text = |step: &Step| {
            let sizes = [("parts".to_string(), 64)];
            let forms = Forms {
                device: true,
                spelling: &PLAIN,
                band: Some(&ROW_ONLY),
            };
            step_lines(step, &sizes, &["x".to_string()], &forms)
                .unwrap()
                .join("\n")
        };
        let trailing = text(&part_step(None));
        assert!(trailing.contains("fold over row hawk_r"), "{trailing}");
        let leading = text(&leading_axis_sum());
        assert!(leading.contains(".data() + (hawk_key) * 1;"), "{leading}");
        assert!(leading.contains("fold over row (hawk_r) * 4"), "{leading}");
    }
}
