//! What every arm fills: its stated facts (`Arm`, over `aether_contract::arm::ArmFacts`), and for an arm whose text is written
//! around the body the core renders (`BodyArm`) the words it spells its target's forms with (`ArmSpelling`), its banded
//! steps (`BandedSteps`) and the parts of a unit only it writes. The core writes a unit through
//! `render_with` for the arm given and reads the arm only through `ArmView` while it writes: it never names an arm.
use crate::body::frame::needs::Rendered;
use crate::unit::entry::{lowered, written, Render, Written};
use aether_contract::arm::ArmFacts;
use aether_contract::refuse::{unknown, Refusal};
use aether_contract::types::Unit;
use raptor_door::safe::RxCtxPtr;

/// The words an arm spells its target's forms with, where the core writes the form and only the word differs.
#[derive(Debug, Clone, Copy)]
pub struct ArmSpelling {
    /// The qualifier of a helper or function definition the unit writes (`static inline` on a loop over the samples).
    pub helper_qualifier: &'static str,
    /// The qualifier, with its trailing space, of the scratch a team of threads shares; empty where a team is one thread.
    pub shared_qualifier: &'static str,
    /// The qualifier, with its trailing space, of a team's shared scratch in a branch that only a device compile of the text
    /// reads (`#if defined(__CUDA_ARCH__)`): stated by every arm whose text holds such a branch, whatever its own team is.
    pub device_shared: &'static str,
    /// The read of `var` from lane `src` of the warp; none for an arm whose team is one thread, which shuffles no lane.
    pub lane_shuffle: Option<fn(var: &str, src: &str) -> String>,
}

/// The pieces of a team's walk over a chunk's slots that differ in the banded scalar mode: the shared bin's declaration, the
/// zero it starts at, the lines that bring a shuffled cell value `hawk_x` in, its add and its combine into the chunk's partial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinForms {
    /// The shared bin's declaration.
    pub decl: String,
    /// The value a bin cell starts at.
    pub zero: String,
    /// The lines that bring the shuffled cell value `hawk_x` in.
    pub shuffled: Vec<String>,
    /// The add of `hawk_x` into its bin cell.
    pub add: String,
    /// The line that combines a bin cell into the chunk's partial.
    pub combine: String,
}

/// The banded forms of a team stage's ordered sums and scatters, written by an arm that writes the banded scalar mode; the
/// core writes the stage and asks the arm for each banded step at the place the plain form would stand.
#[derive(Debug, Clone, Copy)]
pub struct BandedSteps {
    /// The banded one, the factor of a sum without a second operand.
    pub one: &'static str,
    /// The stored partial groups of a block sum folded into the output (`gp`, `out`, the number of groups).
    pub block_groups: fn(gp: &str, out: &str, groups: usize) -> Vec<String>,
    /// A block part's fold of the key's rows into its group (`gp`, whether a product, the number of groups, the row).
    pub block_fold: fn(gp: &str, product: bool, groups: usize, row: &str) -> Vec<String>,
    /// An ordered fold of `n` slots (`n`, the values, the cells, the output).
    pub ordered_fold: fn(n: i64, v: &str, cell: &str, out: &str) -> Vec<String>,
    /// A scatter's zeroing: the partials' pointer and the zero of a partial (`part`).
    pub scatter_zero: fn(part: &str) -> (String, String),
    /// A scatter chunk's pointer to its partials (`part`).
    pub scatter_part: fn(part: &str) -> String,
    /// A scatter's last stage over its chunks (`chunks`, `part`, `out`).
    pub scatter_cells: fn(chunks: Vec<String>, part: &str, out: &str) -> Vec<String>,
    /// The serial walk's add of a value into its slot.
    pub slot_add: fn() -> String,
    /// The pieces of the team walk over a chunk's slots.
    pub bin_forms: fn() -> BinForms,
}

/// What every arm states: its properties. The plain-C arm is an arm by this alone.
pub trait Arm {
    /// The arm's stated properties.
    const FACTS: ArmFacts;
}

/// An arm that writes its unit's text around the body the core renders: the core's pipeline (`render_with`) runs only for
/// such an arm.
pub trait BodyArm: Arm {
    /// The arm's words for the forms the core writes.
    const SPELLING: ArmSpelling;
    /// The body of a unit whose walk is one group (`group`, the group's node).
    ///
    /// # Errors
    /// A refusal names what the arm does not write.
    fn group_body(ctx: RxCtxPtr, walk: u32, unit: &Unit, group: u32) -> Result<Rendered, Refusal>;
    /// The unit's whole text around the body the core wrote.
    ///
    /// # Errors
    /// A refusal names what the arm does not write.
    fn render(ctx: RxCtxPtr, walk: u32, input: &Render) -> Result<Written, Refusal>;
    /// The symbol a unit's entry is exported under.
    fn symbol(entry: &str) -> String;
    /// The name of the entry that folds the companion plane of `target` into the unit's own.
    fn fold_entry(entry: &str, target: &str) -> String;
    /// The banded forms of a team stage's steps; none for an arm that writes no banded mode.
    fn banded_steps() -> Option<BandedSteps>;
}

/// What the core reads of the arm a unit is written for, while it writes: the arm's facts, its spelling and its banded steps.
#[derive(Debug, Clone, Copy)]
pub struct ArmView {
    /// The arm's stated properties.
    pub facts: ArmFacts,
    /// The arm's words for the forms the core writes.
    pub spelling: ArmSpelling,
    /// The arm's banded forms of a team stage's steps.
    pub banded: Option<BandedSteps>,
}

impl ArmView {
    /// The view of the arm `A`.
    #[must_use]
    pub fn of<A: BodyArm>() -> Self {
        Self {
            facts: A::FACTS,
            spelling: A::SPELLING,
            banded: A::banded_steps(),
        }
    }
}

/// The unit the JSON text `unit` describes, written by the arm `A` over the walk `walk` of `ctx`.
///
/// # Errors
/// A refusal when the text is not a unit or a part of it is not written by the arm.
pub fn render_with<A: BodyArm>(ctx: RxCtxPtr, walk: u32, unit: &[u8]) -> Result<Written, Refusal> {
    let text = std::str::from_utf8(unit).map_err(|_| unknown("a unit whose text is not UTF-8"))?;
    let prepared = lowered(ctx, walk, text)?;
    written::<A>(ctx, prepared)
}
