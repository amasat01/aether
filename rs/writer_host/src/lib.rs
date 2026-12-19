//! The host arm of the writers: a loop over the samples in a C++ translation unit the host compiler builds, written around
//! the body the writer core renders. It holds the host's unit text, its lane interchange and lane split, and states the
//! arm's facts and spelling (`Host`).
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
pub mod door;
pub mod group;
pub mod interchange;
pub mod lane_text;
pub mod render;
pub mod split;
pub mod text;

use aether_contract::arm::ArmFacts;
use aether_contract::refuse::Refusal;
use aether_contract::types::Unit;
use aether_writers::body::frame::needs::Rendered;
use aether_writers::unit::arm::{Arm, ArmSpelling, BandedSteps, BodyArm};
use aether_writers::unit::entry::{Render, Written};
use raptor_door::safe::RxCtxPtr;

/// The host arm: a loop over the samples in a C++ translation unit the host compiler builds.
pub struct Host;

impl Arm for Host {
    const FACTS: ArmFacts = ArmFacts {
        name: "host",
        meta_word: "host",
        sample_per_thread: false,
        writes_banded: false,
        writes_warp_form: false,
        unit_image: false,
    };
}

impl BodyArm for Host {
    const SPELLING: ArmSpelling = ArmSpelling {
        helper_qualifier: "static inline",
        shared_qualifier: "",
        device_shared: "__shared__ ",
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
