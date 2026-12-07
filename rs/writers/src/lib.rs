//! The writers: C++ source text for numeric kernels, written from a recorded node walk.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
pub mod author;
pub mod body;
pub mod contract;
pub mod ir;
pub mod kind;
pub mod lanes;
pub mod refuse;
pub mod spell;
pub mod unit;

pub use body::render_body;
pub use ir::door;
pub use ir::door::RxCtx;
pub use lanes::{lane_segments, lane_split};
pub use refuse::{Refusal, RefusalKind};
pub use unit::device as cuda;
pub use unit::entry::{c_render, cuda_render, host_render, HostSource};
pub use unit::team_stage::stage_body;
