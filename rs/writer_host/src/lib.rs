//! The host wing of the writers: a loop over the samples in a C++ translation unit the host compiler builds, written around
//! the body the writer core renders. It holds the host's unit text, its lane interchange and sample split, and states the
//! wing's facts and spelling (`Host`).
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
// the IR core and the wing analyses the door declares resolve against these crates in the test binary
#[cfg(test)]
use raptor_ir as _;
#[cfg(test)]
use raptor_wings as _;

pub mod door;
pub mod group;
pub mod interchange;
pub mod lane_text;
pub mod render;
pub mod scratch;
pub mod split;
pub mod text;

use aether_contract::refuse::Refusal;
use aether_contract::types::Unit;
use aether_contract::wing::WingFacts;
use aether_writers::body::frame::needs::Rendered;
use aether_writers::unit::entry::{Render, Written};
use aether_writers::unit::wing::{BandedSteps, BodyWing, Wing, WingSpelling};
use raptor_door::safe::RxCtxPtr;
use std::borrow::Cow;

/// The host wing: a loop over the samples in a C++ translation unit the host compiler builds.
pub struct Host;

impl Wing for Host {
    const FACTS: &'static WingFacts = &WingFacts {
        name: Cow::Borrowed("host"),
        meta_word: Cow::Borrowed("host"),
        sample_per_thread: false,
        writes_emulated: false,
        emulated: aether_contract::wing::EMULATED,
        writes_warp_form: false,
        box_lanes_max: 16,
        flat_loop_elements: 0,
        unit_image: false,
        unit_includes: Cow::Borrowed(aether_writers::unit::text::UNIT_INCLUDES),
        stack_value_bytes: 256,
    };
}

impl BodyWing for Host {
    const SPELLING: WingSpelling = WingSpelling {
        helper_qualifier: "static inline",
        shared_qualifier: "",
        device_shared: "__shared__ ",
        register_index_loop: "",
        lane_shuffle: None,
    };
    fn group_body(ctx: RxCtxPtr, walk: u32, unit: &Unit, group: u32) -> Result<Rendered, Refusal> {
        group::group_body(ctx, walk, unit, group)
    }
    fn render(ctx: RxCtxPtr, walk: u32, input: &Render) -> Result<Written, Refusal> {
        render::render(ctx, walk, input)
    }
    fn symbol(entry: &str) -> String {
        render::exported(entry)
    }
    fn fold_entry(entry: &str, target: &str) -> String {
        render::fold_entry(entry, target)
    }
    fn banded_steps() -> Option<BandedSteps> {
        None
    }
}
