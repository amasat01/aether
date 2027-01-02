//! The device wing of the writers: one sample per thread in a translation unit the device compiler builds into a module of
//! its own, written around the body the writer core renders. It holds the device's unit text, its group body, its fast
//! persistent entries, and states the wing's facts and spelling (`Device`).
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
// the IR core and the wing analyses the door declares resolve against these crates in the test binary
#[cfg(test)]
use raptor_ir as _;
#[cfg(test)]
use raptor_wings as _;

pub mod banded;
pub mod door;
pub mod group;
pub mod literals;
pub mod persist;
pub mod persist_text;
pub mod prologue;
pub mod render;
pub mod staged;
pub mod sums;
pub mod text;

use aether_contract::answer::TeamAnswer;
use aether_contract::refuse::Refusal;
use aether_contract::types::Unit;
use aether_contract::wing::WingFacts;
use aether_writers::body::frame::needs::Rendered;
use aether_writers::unit::entry::{Render, Written};
use aether_writers::unit::wing::{BandedSteps, BodyWing, Wing, WingSpelling};
use raptor_door::safe::RxCtxPtr;
use std::borrow::Cow;

/// The device wing: one sample per thread in a translation unit the device compiler builds into a module of its own.
pub struct Device;

impl Wing for Device {
    const FACTS: &'static WingFacts = &WingFacts {
        name: Cow::Borrowed("device"),
        meta_word: Cow::Borrowed("cuda"),
        sample_per_thread: true,
        writes_emulated: true,
        emulated: aether_contract::wing::EMULATED,
        writes_warp_form: true,
        box_lanes_max: 16,
        flat_loop_elements: 64,
        unit_image: true,
        unit_includes: Cow::Borrowed(aether_writers::unit::text::UNIT_INCLUDES),
        stack_value_bytes: 0,
    };
}

impl BodyWing for Device {
    const SPELLING: WingSpelling = WingSpelling {
        helper_qualifier: "__device__ __forceinline__",
        shared_qualifier: "__shared__ ",
        device_shared: "__shared__ ",
        register_index_loop: "#pragma unroll",
        lane_shuffle: Some(lane_shuffle),
    };
    fn group_body(ctx: RxCtxPtr, walk: u32, unit: &Unit, group: u32) -> Result<Rendered, Refusal> {
        group::group_body(ctx, walk, unit, group)
    }
    fn render(ctx: RxCtxPtr, walk: u32, input: &Render) -> Result<Written, Refusal> {
        render::render(ctx, walk, input)
    }
    fn team(ctx: RxCtxPtr, unit: &Unit) -> Result<Option<TeamAnswer>, Refusal> {
        staged::team(ctx, unit)
    }
    fn symbol(entry: &str) -> String {
        entry_symbol(entry)
    }
    fn fold_entry(entry: &str, target: &str) -> String {
        render::fold_entry(entry, target)
    }
    fn banded_steps() -> Option<BandedSteps> {
        Some(BandedSteps {
            one: banded::ONE,
            block_groups: banded::block_groups,
            block_fold: banded::block_fold,
            ordered_fold: banded::ordered_fold,
            scatter_zero: banded::scatter_zero,
            scatter_part: banded::scatter_part,
            scatter_cells: banded::scatter_cells,
            slot_add: banded::slot_add,
            bin_forms: banded::bin_forms,
        })
    }
}

/// The symbol the device text exports for the entry of the unit named `name`, as the host text's `_host` does: the one place that
/// names it, so no unit name can be a keyword or a function of the language the text is written in.
#[must_use]
pub fn entry_symbol(name: &str) -> String {
    format!("{name}_device")
}

/// The read of `var` from lane `src` of the warp, every lane taking part.
fn lane_shuffle(var: &str, src: &str) -> String {
    format!("__shfl_sync(0xffffffffu, {var}, {src})")
}
