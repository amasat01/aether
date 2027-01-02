//! The frame of a device block that serves several lanes of a warp-form kernel: the vector outputs
//! of its warp stores go
//! through a shared tile, and the block's threads then store the tile into the planes, neighbouring
//! lanes together.
use aether_contract::answer::TeamAnswer;
use aether_contract::names::binding_name;
use aether_contract::refuse::{bad, nib, Refusal};
use aether_contract::types::{Build, Form, Scalar, Unit, WideCard};
use aether_contract::wing::EMULATED;
use aether_writers::ir::refused;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The lanes of a warp: the threads of a team count by it, and the shared tile is staged for it.
const WARP_SIZE: i64 = 32;

/// The rows a block of the warp form serves, from the largest the tile allows, halving from eight lanes a block: the ladder the
/// form's text is written for.
const TILE_ROWS: [i64; 3] = [8, 4, 2];

/// The card's rule for holding wide vectors sliced, of a build for a device.
fn wide_card(build: &Build) -> Result<&WideCard, Refusal> {
    build
        .wide_card
        .as_ref()
        .ok_or_else(|| bad("spec: no wide card"))
}

/// The narrowest vector held sliced on the device of the build: the card's default.
fn slice_min(build: &Build) -> Result<i64, Refusal> {
    wide_card(build)?
        .slice_min
        .ok_or_else(|| bad("spec: no SLICE_MIN"))
}

/// The rows a block serves: one for a unit over an active set or a set of samples and for outputs the tile cannot stage; else
/// the most of 8, 4 and 2 whose staged tiles fit the card's bytes (a unit with a one-step body declares them twice).
fn rows_of(ctx: RxCtxPtr, unit: &Unit, slice_min: i64, tile_bytes: i64) -> Result<i64, Refusal> {
    if unit.active.is_some() || unit.kind.samples {
        return Ok(1);
    }
    let mut widths = vec![];
    for &sink in &unit.sinks {
        if !safe::is_a(ctx, sink, "warp_store").map_err(refused)? {
            continue;
        }
        let shape = aether_writers::body::ty_of(ctx, sink)?.shape;
        if shape.first().is_some_and(|&n| n as i64 >= slice_min) {
            widths.push(shape);
        }
    }
    if widths.is_empty() || widths.iter().any(|shape| shape.len() != 1) {
        return Ok(1);
    }
    let total: i64 = widths.iter().map(|shape| shape[0] as i64).sum();
    let bodies = 1 + i64::from(unit.one_step.is_some());
    let real = match unit.scalar {
        Scalar::Float32 => 4,
        Scalar::Float64 => 8,
        Scalar::Emulated => i64::from(EMULATED.cell_bytes),
    };
    Ok(TILE_ROWS
        .into_iter()
        .find(|rows| bodies * total * (rows + 1) * real <= tile_bytes)
        .unwrap_or(1))
}

/// The launch of a unit written as a warp per lane: the rows a block serves and the team of that block; none for a unit of
/// another form. A card row of the unit's scalar or a forced wide setting is refused here, whatever the rows, and a card that
/// states no tile bytes serves no warp form.
///
/// # Errors
/// A refusal names the card's missing number or the setting this writer does not write.
pub fn team(ctx: RxCtxPtr, unit: &Unit) -> Result<Option<TeamAnswer>, Refusal> {
    if !matches!(unit.form, Form::WarpStage) {
        return Ok(None);
    }
    let card = wide_card(&unit.build)?;
    let scalar = match unit.scalar {
        Scalar::Float32 => "float32",
        Scalar::Float64 => "float64",
        Scalar::Emulated => "emulated",
    };
    if card.row_scalars.iter().any(|row| row == scalar) || card.forced {
        return Err(nib("staged rows over a card row or a forced wide setting"));
    }
    let tile_bytes = card.tile_bytes.ok_or_else(|| bad("spec: no tile bytes"))?;
    let rows = rows_of(ctx, unit, slice_min(&unit.build)?, tile_bytes)?;
    let warps = if rows == 1 { unit.build.warps } else { 1 };
    let threads = WARP_SIZE * rows;
    Ok(Some(TeamAnswer {
        block: threads * warps,
        threads,
        lanes: rows,
        warps,
    }))
}

/// The `(opened, closed)` frame of a block that serves `rows` lanes, one warp each, around the
/// body.
pub fn frame(
    ctx: RxCtxPtr,
    sinks: &[u32],
    rows: i64,
    build: &Build,
) -> Result<(String, String), Refusal> {
    let mut stages: Vec<(String, usize)> = vec![];
    for &sink in sinks {
        if !safe::is_a(ctx, sink, "warp_store").map_err(refused)? {
            continue;
        }
        let ty = aether_writers::body::ty_of(ctx, sink)?;
        let Some(&width) = ty.shape.first() else {
            continue;
        };
        if (width as i64) < slice_min(build)? {
            continue;
        }
        stages.push((
            binding_name(
                &aether_writers::ir::spelled_text(ctx, sink, "role")?.unwrap_or_default(),
                0,
                &aether_writers::ir::spelled_text(ctx, sink, "name")?.unwrap_or_default(),
            )?,
            width,
        ));
    }
    let pad = rows + 1;
    let mut opened: Vec<String> = stages
        .iter()
        .map(|(name, width)| {
            format!(
                "    __shared__ Real hawk_stg_{name}[{}];",
                *width as i64 * pad
            )
        })
        .collect();
    opened.extend([
        format!("    __shared__ int hawk_wrote[{rows}];"),
        "    const int hawk_wb = static_cast<int>(threadIdx.x >> 5);".into(),
        format!("    const {0} hawk_wl = static_cast<{0}>(threadIdx.x & 31);", aether_writers::spell::counter_type()),
        "    (void)hawk_wl;".into(),
        format!("    const long long hawk_flat = static_cast<long long>(blockIdx.x) * {rows} + hawk_wb;"),
        "    if (hawk_wl == 0) hawk_wrote[hawk_wb] = 0;".into(),
        "    if (hawk_flat < nSamples) {".into(),
        "        const long long hawk_i = base + hawk_flat;".into(),
        "        const aether::SampleIndex i =".into(),
        "            aether::SampleIndex::make(static_cast<std::size_t>(hawk_i));".into(),
        "        (void)hawk_i;".into(),
        "        (void)nSamples;".into(),
    ]);
    let mut closed: Vec<String> = vec!["    }".into(), "    __syncthreads();".into()];
    for (name, width) in &stages {
        closed.extend([
            format!("    for (int hawk_c = static_cast<int>(threadIdx.x); hawk_c < {}; hawk_c += {}) {{", *width as i64 * rows, 32 * rows),
            format!("        const int hawk_e = hawk_c / {rows}, hawk_s = hawk_c % {rows};"),
            format!("        if (hawk_wrote[hawk_s]) {name}[aether::SampleIndex::make(static_cast<std::size_t>(base + static_cast<long long>(blockIdx.x) * {rows} + hawk_s))].at(hawk_e) = hawk_stg_{name}[hawk_e * {pad} + hawk_s];"),
            "    }".into(),
        ]);
    }
    Ok((opened.join("\n"), closed.join("\n")))
}
