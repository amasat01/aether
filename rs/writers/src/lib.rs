//! The writer core: the body of a numeric kernel written from a recorded node walk, and the pipeline every wing writes its
//! unit through (`unit::wing`). A wing crate writes the text around the body for its target.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
// the IR core and the wing analyses the door declares resolve against these crates in the test binary
#[cfg(test)]
use raptor_ir as _;
#[cfg(test)]
use raptor_wings as _;

pub mod author;
pub mod body;
pub mod door;
pub mod ir;
pub mod kind;
pub mod lanes;
pub mod spell;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod unit;

pub use body::render_body;
pub use lanes::{sample_segments, sample_split};
pub use unit::team_stage::stage_body;
