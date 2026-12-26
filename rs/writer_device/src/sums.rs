//! The device's frame around the body of a kernel with sample-sum sinks: a warp per row sum, with
//! no early return, so a
//! lane past the launch's count still takes part in its warp's sum with zero terms.
use super::prologue::{index_prologue, Geometry};
use aether_contract::refuse::{bad, not_written, Refusal};
use aether_contract::types::{Active, Build, Segment};
use aether_writers::unit::sums::{identity_fill, op_code, store_lambda, SumSink};

/// The name of the lane's terms array, which the body writes its sums into.
const TERMS: &str = "hawk_ss";

/// The rows one warp folds in one batched sum, for sinks of `width` columns: the largest power of
/// two up to the wing's limit whose columns keep the warp under the residency line; the build's
/// forced value wins when set.
fn fold_rows(build: &Build, width: i64) -> Result<i64, Refusal> {
    if let Some(forced) = build.fold_k {
        return Ok(forced);
    }
    let fold = build
        .fold_limits
        .as_ref()
        .ok_or_else(|| bad("the device wing has no fold k_max"))?;
    let mut rows = fold.k_max;
    while rows > 1 && fold.regs_base + fold.regs_column * (rows * width - 1) > fold.residency_regs {
        rows /= 2;
    }
    Ok(rows)
}

/// The line that says whether the lane takes part: inside the launch's count, and inside the active
/// set's live count.
fn active_line(live_count: Option<&str>) -> String {
    match live_count {
        Some(count) => {
            let live = format!("static_cast<long long>({count})");
            format!("    const bool hawk_active = hawk_flat < count && base + hawk_flat < {live};")
        }
        None => "    const bool hawk_active = hawk_flat < count;".to_string(),
    }
}

/// The sink positions of each fold among `sinks`, as `(operation, positions)` in the order the
/// operations first appear.
fn folds(sinks: &[SumSink]) -> Vec<(&str, Vec<i64>)> {
    let mut folds: Vec<(&str, Vec<i64>)> = vec![];
    for (position, sink) in (0_i64..).zip(sinks) {
        match folds.iter_mut().find(|(op, _)| *op == sink.op) {
            Some((_, positions)) => positions.push(position),
            None => folds.push((&sink.op, vec![position])),
        }
    }
    folds
}

/// The lines that start every column of the `rows` rows in `array` from the identity of its own
/// sink's operation.
fn identities(sinks: &[SumSink], rows: i64, array: &str) -> Result<String, Refusal> {
    let (width, first) = (sinks.len() as i64, &sinks[0]);
    if sinks.iter().all(|sink| sink.op == first.op) {
        return identity_fill(&first.op, rows * width, array, &first.element);
    }
    let mut lines = String::new();
    for (position, sink) in (0_i64..).zip(sinks) {
        if sink.op == "sum" {
            continue; // the array is zeroed
        }
        let identity = format!(
            "hawk_abi::ssIdentity_<{}, {}>()",
            op_code(&sink.op)?,
            sink.element
        );
        lines.push_str(&format!(
            "    for (int hawk_q = 0; hawk_q < {rows}; ++hawk_q) {array}[hawk_q * {width} + {position}] = {identity};\n"
        ));
    }
    Ok(lines)
}

/// The warp sums that fold the columns of the `rows` rows in `array` and hand each to
/// `hawk_ss_store`. A warp sum takes one operation for all its columns, so sinks of different
/// folds ride one warp sum for each operation, over a copy of that operation's columns.
fn warp_sums(sinks: &[SumSink], rows: i64, array: &str) -> Result<Vec<String>, Refusal> {
    let width = sinks.len() as i64;
    let folds = folds(sinks);
    if let [(op, _)] = folds.as_slice() {
        let (columns, code) = (rows * width, op_code(op)?);
        return Ok(vec![format!(
            "    hawk_abi::sampleSumWarp_<{columns}, {code}>({array}, hawk_ss_store);"
        )]);
    }
    let element = &sinks[0].element;
    let mut lines = vec![];
    for (op, positions) in folds {
        let at: Vec<String> = (0..rows)
            .flat_map(|row| {
                positions
                    .iter()
                    .map(move |position| (row * width + position).to_string())
            })
            .collect();
        let (columns, code, at) = (at.len(), op_code(op)?, at.join(", "));
        lines.extend([
            "    {".to_string(),
            format!("    const int hawk_at[{columns}] = {{{at}}};"),
            format!("    {element} hawk_part[{columns}];"),
            "#pragma unroll".to_string(),
            format!("    for (int hawk_k = 0; hawk_k < {columns}; ++hawk_k) hawk_part[hawk_k] = {array}[hawk_at[hawk_k]];"),
            format!("    hawk_abi::sampleSumWarp_<{columns}, {code}>(hawk_part, [&](int hawk_c, auto hawk_s, auto hawk_e) {{ hawk_ss_store(hawk_at[hawk_c], hawk_s, hawk_e); }});"),
            "    }".to_string(),
        ]);
    }
    Ok(lines)
}

/// The frame for one row per warp: the prologue's early return becomes a skip of the body.
fn single_row_frame(
    sinks: &[SumSink],
    store: &str,
    live_count: Option<&str>,
) -> Result<(String, String), Refusal> {
    let (width, first) = (sinks.len() as i64, &sinks[0]);
    let exit_line = "    if (hawk_flat >= count) return;\n    {";
    let plain = index_prologue(&Geometry::default());
    let fill = identities(sinks, 1, TERMS)?;
    let replacement = [
        "    if ((hawk_flat & ~31LL) >= count) return;".to_string(),
        format!("    {} {TERMS}[{width}] = {{}};", first.element),
        format!("{fill}{}", active_line(live_count)),
        "    if (hawk_active) {".to_string(),
    ];
    let opened = plain.replace(exit_line, &replacement.join("\n"));
    let mut closed = vec![
        "    }".to_string(),
        "    const long long hawk_row = (base + hawk_flat) >> 5;".to_string(),
        store.to_string(),
    ];
    closed.extend(warp_sums(sinks, 1, TERMS)?);
    Ok((opened, closed.join("\n")))
}

/// The frame of a warp that serves `rows` consecutive rows: the folds ride one warp sum of `rows *
/// width` columns.
fn folded_rows_frame(
    sinks: &[SumSink],
    rows: i64,
    store: &str,
    live_count: Option<&str>,
) -> Result<(String, String), Refusal> {
    let (width, first) = (sinks.len() as i64, &sinks[0]);
    let (columns, element) = (rows * width, &first.element);
    let plain = index_prologue(&Geometry::default());
    // the prologue's own flat-index line: the thread
    let lane_line = plain.split("    if (hawk_flat").next().unwrap_or("");
    let fill = identities(sinks, rows, "hawk_terms")?;
    let opened = [
        lane_line.trim_end_matches('\n').to_string(),
        "    const long long hawk_gid = hawk_flat;".to_string(),
        format!("    const long long hawk_wbase = (hawk_gid & ~31LL) * {rows};"),
        "    if (hawk_wbase >= count) return;".to_string(),
        format!("    {element} hawk_terms[{columns}] = {{}};"),
        format!("{fill}#pragma unroll"),
        format!("    for (int hawk_r = 0; hawk_r < {rows}; ++hawk_r) {{"),
        format!("    {element}* const {TERMS} = hawk_terms + hawk_r * {width};"),
        "    const long long hawk_flat = hawk_wbase + 32 * hawk_r + (hawk_gid & 31);".to_string(),
        "    const long long hawk_i = base + hawk_flat;".to_string(),
        "    const aether::SampleIndex i =".to_string(),
        "        aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));".to_string(),
        "    (void)hawk_i;".to_string(),
        "    (void)nSamples;".to_string(),
        active_line(live_count),
        "    if (hawk_active) {".to_string(),
    ];
    let mut closed = vec![
        "    }\n    }".to_string(),
        "    const long long hawk_row0 = (base + hawk_wbase + (hawk_gid & 31)) >> 5;".to_string(),
        store.to_string(),
    ];
    closed.extend(warp_sums(sinks, rows, "hawk_terms")?);
    Ok((opened.join("\n"), closed.join("\n")))
}

/// The refusal of sinks of different folds in a banded mode: the band form, a sum's accumulator or a
/// bare band, is chosen once for all of them.
pub(super) fn refuse_banded_mixed_folds(name: &str, sinks: &[SumSink]) -> Result<(), Refusal> {
    if sinks.iter().any(|sink| sink.op != sinks[0].op) {
        return Err(not_written(format!(
            "{name}: sample reductions of different folds in one banded kernel are not written on the device yet"
        )));
    }
    Ok(())
}

/// The refusal of a sample sum whose unit does not run its samples by launch position: a mapped index set or a segment. The
/// warp rows here are written for a plain or a prefix launch only; a prefix index set runs lane `t` as sample `t` and stays.
pub(super) fn refuse_unwritten_sum_geometry(
    name: &str,
    active: Option<&Active>,
    segment: Option<&Segment>,
) -> Result<(), Refusal> {
    if active.is_some_and(|set| set.map_binding.is_some()) {
        return Err(not_written(format!(
            "{name}: a sum over samples with a mapped index set is not written on the device yet"
        )));
    }
    if segment.is_some() {
        return Err(not_written(format!(
            "{name}: a sum over samples in a segmented unit is not written on the device yet"
        )));
    }
    Ok(())
}

/// The frame the body of a kernel with the sample-sum `sinks` sits in, as its opening and its
/// close.
pub fn frame(
    build: &Build,
    sinks: &[SumSink],
    cells: bool,
    live_count: Option<&str>,
) -> Result<(String, String), Refusal> {
    let rows = fold_rows(build, sinks.len() as i64)?;
    let store = store_lambda(sinks, rows, build.cells_row, cells)?;
    if rows > 1 {
        folded_rows_frame(sinks, rows, &store, live_count)
    } else {
        single_row_frame(sinks, &store, live_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sink(op: &str) -> SumSink {
        SumSink {
            op: op.into(),
            role: "out".into(),
            name: op.into(),
            element: "double".into(),
            companion: None,
        }
    }

    #[test]
    fn each_fold_of_a_kernel_rides_a_warp_sum_of_its_own_over_its_columns_of_every_row() {
        let sinks = [sink("sum"), sink("max"), sink("sum")];
        let text = warp_sums(&sinks, 2, "terms").unwrap().join("\n");
        assert!(text.contains("const int hawk_at[4] = {0, 2, 3, 5};"));
        assert!(text.contains("sampleSumWarp_<4, 0>(hawk_part"));
        assert!(text.contains("const int hawk_at[2] = {1, 4};"));
        assert!(text.contains("sampleSumWarp_<2, 1>(hawk_part"));
        let fill = identities(&sinks, 2, "terms").unwrap();
        assert_eq!(fill.lines().count(), 1);
        assert!(fill.contains("terms[hawk_q * 3 + 1] = hawk_abi::ssIdentity_<1, double>();"));
    }

    #[test]
    fn sinks_of_one_fold_ride_one_warp_sum_over_the_terms_themselves() {
        let sinks = [sink("max"), sink("max")];
        assert_eq!(
            warp_sums(&sinks, 2, "terms").unwrap(),
            vec!["    hawk_abi::sampleSumWarp_<4, 1>(terms, hawk_ss_store);"]
        );
    }

    #[test]
    fn a_sum_and_a_maximum_are_refused_in_a_banded_mode_by_the_kernel_name() {
        let banded = |op: &str, element: &str| SumSink {
            element: element.into(),
            ..sink(op)
        };
        let sinks = [
            banded("sum", "aether::banded::BandAccum"),
            banded("max", "aether::banded::BandAccum"),
        ];
        let refusal = refuse_banded_mixed_folds("k", &sinks).expect_err("a refusal");
        assert_eq!(
            refusal.kind,
            aether_contract::refuse::RefusalKind::NotWritten
        );
        assert!(refusal.reason.contains(
            "k: sample reductions of different folds in one banded kernel are not written on the device yet"
        ));
        assert!(refuse_banded_mixed_folds("k", &sinks[..1]).is_ok());
    }

    #[test]
    fn a_sum_with_a_mapped_sample_set_or_a_segment_is_refused_by_name_as_not_written() {
        let set = |map: Option<&str>| Active {
            map_binding: map.map(str::to_string),
            count_binding: "count".into(),
            group: 1,
            map_bits: aether_contract::types::MapBits::B32,
            samples: true,
            fault: None,
        };
        let mapped = refuse_unwritten_sum_geometry("k", Some(&set(Some("map"))), None)
            .expect_err("a refusal");
        assert_eq!(
            mapped.kind,
            aether_contract::refuse::RefusalKind::NotWritten
        );
        assert!(mapped.reason.contains(
            "k: a sum over samples with a mapped index set is not written on the device yet"
        ));
        let run = Segment {
            offsets_binding: "offsets".into(),
            j: 0,
        };
        let segmented =
            refuse_unwritten_sum_geometry("k", None, Some(&run)).expect_err("a refusal");
        assert_eq!(
            segmented.kind,
            aether_contract::refuse::RefusalKind::NotWritten
        );
        assert!(segmented.reason.contains(
            "k: a sum over samples in a segmented unit is not written on the device yet"
        ));
        assert!(refuse_unwritten_sum_geometry("k", Some(&set(None)), None).is_ok());
        assert!(refuse_unwritten_sum_geometry("k", None, None).is_ok());
    }
}
