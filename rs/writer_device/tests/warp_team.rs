//! The device writer's own decisions at a unit's entry: the launch of a unit written as a warp per lane (the rows a block serves
//! from the unit and the card's tile bytes, a card row refused at the form's entry, the team answered), and the build setting
//! it does not write, blend, refused by name.

use aether_contract::refuse::{Refusal, RefusalKind};
use aether_contract::types::{Access, Form, OneStep, Role, Slot, Unit, Walk, WideCard};
use aether_writers::testing::checked_set;
use aether_writers::unit::wing::render_with;
use raptor_door::decl::{rx_canonical, rx_ctx_free, rx_ctx_new, rx_last_error, rx_make};
use raptor_door::safe::RxCtxPtr;
use raptor_ir::record::Ctx;
use std::ffi::{CStr, CString};
use writer_device::Device;

/// A unit of `Float64` over no sinks yet, as the contract writes it.
const UNIT: &str = r#"{"v":3,"name":"k","scalar":"Float64","kind":{"guard":{"Masks":[]},"samples":false,"sink":"Plain"},"form":"Plain","sinks":[],"segment":null,"thread_box":null,"planed_scratch":[],"rows":1,"team":null,"build":{"form":{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2},"fold_form":"Auto","lanes":{"run_max":8,"tile":[4,64]},"cells_row":0,"blend":false,"warps":1},"machine":{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{"l1d_bytes":65536,"l2_bytes":4194304},"select_weight":{"float64":1.5}},"exports":{"Sizes":[1,2,3,4,5]},"literal_table":false}"#;

/// The lanes of a warp, as the card of the device states them to the slicing.
const WARP: i64 = 32;

/// A node of the class over the operands, in the context `c`.
fn make(c: *mut Ctx, class: &str, shape: &[i64], ops: &[u32], fields: &str) -> u32 {
    let (class, dtype, fields) = (
        CString::new(class).unwrap(),
        CString::new("f64").unwrap(),
        CString::new(fields).unwrap(),
    );
    let mut out = 0;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.cast(),
            class.as_ptr(),
            dtype.as_ptr(),
            shape.as_ptr(),
            shape.len(),
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr(),
            fields.as_bytes().len(),
            &mut out,
        )
    };
    // SAFETY: the context is live; the error text is NUL-terminated and read before the next call.
    let why = || unsafe { CStr::from_ptr(rx_last_error(c.cast_const().cast())) }.to_string_lossy();
    assert_eq!(status, 0, "{}", why());
    out
}

/// A warp-form kernel: one output `y<i>` of each width, the square of a plane `x<i>` of that width, sliced across the warp.
struct Warp {
    /// The context holding the graph; freed on drop.
    ctx: RxCtxPtr,
    /// The unit as the lowering sends it: the warp form over the sliced sinks, one row, no team.
    unit: Unit,
}

impl Drop for Warp {
    fn drop(&mut self) {
        // SAFETY: the context was made by `warp_kernel` and nothing reads it after this.
        unsafe { rx_ctx_free(self.ctx.raw()) };
    }
}

/// The unit of the widths given over a card that holds vectors of 64 and more sliced and offers `tile_bytes` of shared tile.
fn warp_kernel(widths: &[i64], tile_bytes: Option<i64>) -> (Warp, u32) {
    // SAFETY: the context is made here and freed by the drop of the value it is handed to.
    let ctx = unsafe { RxCtxPtr::new(rx_ctx_new()) };
    let c = ctx.raw().cast::<Ctx>();
    // SAFETY: `c` is the context just made.
    assert_eq!(unsafe { raptor_wings::declare::rw_declare_kinds(c) }, 0);
    let (mut sinks, mut slots) = (vec![], vec![]);
    for (at, &width) in widths.iter().enumerate() {
        let (x, y) = (format!("x{at}"), format!("y{at}"));
        let leaf = make(
            c,
            "Leaf",
            &[width],
            &[],
            &format!("((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", {x:?}), (\"quantity\", None), (\"wire_index\", {}), (\"sorted\", False))", at + 1),
        );
        let square = make(
            c,
            "Op",
            &[width],
            &[leaf, leaf],
            "((\"kind\", \"mul\"), (\"literal\", None))",
        );
        sinks.push(make(
            c,
            "Assign",
            &[width],
            &[square],
            &format!("((\"kind\", \"assign\"), (\"name\", {y:?}), (\"role\", \"mutable\"))"),
        ));
        let slot = |role, name: String, index| Slot {
            role,
            name,
            dtype: aether_contract::types::Dtype::F64,
            shape: vec![width],
            index,
            axes: None,
            zeroed: false,
        };
        slots.push(slot(Role::Mutable, y, 2 * at as i64));
        slots.push(slot(Role::PlaneIn, x, 2 * at as i64 + 1));
    }
    let (mut sliced, mut count, mut found) = (vec![0u32; sinks.len()], 0usize, 0);
    // SAFETY: the sink list and the buffer hold `sinks.len()` handles each; `count` and `found` receive the answers.
    let status = unsafe {
        raptor_wings::lanes::slice::rw_lanes_slice_sinks(
            c,
            sinks.as_ptr(),
            sinks.len(),
            WARP,
            64,
            64,
            // the fold threshold of every backend's build
            16,
            1,
            sliced.as_mut_ptr(),
            sliced.len(),
            &mut count,
            &mut found,
        )
    };
    assert_eq!((status, found), (0, 1), "the kernel is sliced");
    let mut walk = u32::MAX;
    // SAFETY: the sink list holds live handles and `walk` receives the handle of the walk.
    let status = unsafe {
        rx_canonical(
            c.cast(),
            sliced.as_ptr(),
            sliced.len(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &mut walk,
        )
    };
    assert_eq!(status, 0);
    let mut unit = Unit::from_json(UNIT).expect("a unit");
    unit.form = Form::WarpStage;
    unit.sinks = sliced;
    unit.walk = Some(Walk {
        access: Access::SampleLocal,
        finish: None,
        slots,
    });
    unit.build.wide_card = Some(WideCard {
        row_scalars: vec![],
        slice_min: Some(64),
        forced: false,
        tile_bytes,
    });
    (Warp { ctx, unit }, walk)
}

/// The team the writer states for the kernel, as `(block, threads, lanes, warps)`.
fn team_of(kernel: &Warp) -> Result<Option<(i64, i64, i64, i64)>, Refusal> {
    writer_device::staged::team(kernel.ctx, &kernel.unit)
        .map(|team| team.map(|t| (t.block, t.threads, t.lanes, t.warps)))
}

/// Oracle: the rows the lowering chose before the rule moved to the writer, worked by hand from the ladder 8, 4, 2 against
/// `(1 + one_step) * total * (rows + 1) * 8 <= tile_bytes` for `f64` (a width of 128 stages 9216, 5120 and 3072 bytes at 8, 4
/// and 2 rows).
#[test]
fn the_rows_of_a_block_are_the_most_of_eight_four_and_two_whose_tile_fits() {
    for (tile, rows) in [
        (9216, 8),
        (9215, 4),
        (5120, 4),
        (5119, 2),
        (3072, 2),
        (3071, 1),
    ] {
        let (kernel, _) = warp_kernel(&[128], Some(tile));
        let threads = WARP * rows;
        assert_eq!(
            team_of(&kernel),
            Ok(Some((threads, threads, rows, 1))),
            "tile of {tile} bytes"
        );
    }
}

/// Oracle: three widths summed by hand (64 + 128 + 256 = 448 elements, 448 * 9 * 8 = 32256 bytes at eight rows); only sinks held
/// sliced count, and a width below the card's slice minimum is not staged.
#[test]
fn the_tile_is_the_sum_of_the_widths_of_every_sliced_output() {
    let (kernel, _) = warp_kernel(&[64, 128, 256], Some(32256));
    assert_eq!(team_of(&kernel), Ok(Some((256, 256, 8, 1))));
    let (kernel, _) = warp_kernel(&[64, 128, 256], Some(32255));
    assert_eq!(team_of(&kernel), Ok(Some((128, 128, 4, 1))));
}

/// Oracle: a unit with a one-step body declares its tile twice, so a width of 128 whose tile of 9216 bytes serves eight rows
/// serves two (2 * 128 * 3 * 8 = 6144 bytes; four rows would take 10240).
#[test]
fn a_unit_with_a_one_step_body_stages_its_tile_twice() {
    let (mut kernel, _) = warp_kernel(&[128], Some(9216));
    kernel.unit.one_step = Some(OneStep {
        sinks: vec![],
        walk: None,
    });
    assert_eq!(team_of(&kernel), Ok(Some((64, 64, 2, 1))));
}

/// Oracle: a unit over an active set or a set of samples is written one lane a block whatever the card offers, and its block holds
/// the build's warps.
#[test]
fn a_unit_over_a_sample_set_serves_one_row_with_the_warps_of_the_build() {
    let (mut kernel, _) = warp_kernel(&[128], Some(1 << 20));
    kernel.unit.build.warps = 3;
    kernel.unit.active = Some(checked_set(aether_contract::types::MapBits::B64, 2));
    assert_eq!(team_of(&kernel), Ok(Some((96, 32, 1, 3))));
    let (mut kernel, _) = warp_kernel(&[128], Some(1 << 20));
    kernel.unit.build.warps = 2;
    kernel.unit.kind.samples = true;
    assert_eq!(team_of(&kernel), Ok(Some((64, 32, 1, 2))));
}

/// Oracle: with more than one rows the block holds one warp per row; the warps the build asks for apply only to one row.
#[test]
fn a_block_of_several_rows_holds_one_warp_each() {
    let (mut kernel, _) = warp_kernel(&[128], Some(9216));
    kernel.unit.build.warps = 4;
    assert_eq!(team_of(&kernel), Ok(Some((256, 256, 8, 1))));
}

/// Oracle: the refusal the lowering made at the card row, now the writer's, at the form's entry and for every number of rows.
#[test]
fn a_card_row_or_a_forced_setting_is_refused_at_the_entry_whatever_the_rows() {
    for one_row in [false, true] {
        for (row_scalars, forced) in [(vec!["float64".to_string()], false), (vec![], true)] {
            let (mut kernel, _) = warp_kernel(&[128], Some(9216));
            kernel.unit.build.wide_card = Some(WideCard {
                row_scalars,
                slice_min: Some(64),
                forced,
                tile_bytes: Some(9216),
            });
            if one_row {
                kernel.unit.kind.samples = true;
            }
            let refusal = team_of(&kernel).expect_err("a card row is refused");
            assert!(
                format!("{refusal:?}")
                    .contains("staged rows over a card row or a forced wide setting"),
                "{refusal:?}"
            );
        }
    }
}

/// Oracle: a card that states no tile bytes cannot serve a warp form, by name; a unit of another form has no team.
#[test]
fn a_card_without_tile_bytes_is_refused_by_name_and_a_plain_unit_has_no_team() {
    let (kernel, _) = warp_kernel(&[128], None);
    let refusal = team_of(&kernel).expect_err("no tile bytes");
    assert!(
        format!("{refusal:?}").contains("spec: no tile bytes"),
        "{refusal:?}"
    );
    let (mut kernel, _) = warp_kernel(&[128], Some(9216));
    kernel.unit.form = Form::Plain;
    assert_eq!(team_of(&kernel), Ok(None));
}

/// Oracle: the answer of a render carries the team the text was written for, and a text of another form carries none.
#[test]
fn the_render_answers_the_team_it_wrote() {
    let (kernel, walk) = warp_kernel(&[128], Some(9216));
    let written = render_with::<Device>(kernel.ctx, walk, kernel.unit.to_json().as_bytes())
        .expect("the warp form is written");
    let team = written.facts.team.expect("a team");
    assert_eq!(
        (team.block, team.threads, team.lanes, team.warps),
        (256, 256, 8, 1)
    );
    assert!(
        written.text.contains("hawk_stg_mut_y0[1152]"),
        "{}",
        written.text
    );
}

/// Oracle: the sentence the refusal states; the same unit with the blend setting off is written.
#[test]
fn blend_on_the_device_is_refused_by_name() {
    let (mut kernel, walk) = warp_kernel(&[128], Some(9216));
    kernel.unit.build.blend = true;
    let refused = render_with::<Device>(kernel.ctx, walk, kernel.unit.to_json().as_bytes())
        .expect_err("a blend is not written on the device");
    assert_eq!(refused.kind, RefusalKind::NotWritten);
    assert!(
        format!("{refused:?}").contains("blend on the device"),
        "{refused:?}"
    );
    kernel.unit.build.blend = false;
    assert!(render_with::<Device>(kernel.ctx, walk, kernel.unit.to_json().as_bytes()).is_ok());
}
