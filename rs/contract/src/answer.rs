//! What a writer states back about a unit it rendered: the symbol of its entry, the planes of its sample sums, its companion
//! planes, the step of a finishing unit that splits and the branch-mix planes of its dispatch groups. The writers fill the
//! record and the lowering reads it. A rendered unit's whole answer is one JSON object, its `Meta` members then its `Facts`
//! members: `render_facts_text` writes it and `read_render_facts` reads it back.

use crate::json::{Contract, Json};
use crate::refuse::{unknown, Refusal};
use crate::types::ThreadBox;
use crate::wire::{fields, Fields, Wire};

/// What a rendered unit states about its text: the word of the wing that wrote it, its precision, whether its lanes run side
/// by side and its thread box.
#[derive(Debug, Clone, PartialEq)]
pub struct Meta {
    /// The `target` word of the JSON: the `meta_word` of the wing that wrote the unit.
    pub target: String,
    /// The precision's word: `float64`, `float32` or `emulated`.
    pub precision: String,
    /// Whether the lane loop runs its lanes side by side; the device text never does.
    pub vectorised: bool,
    /// The thread box, when each thread serves several samples; the answer states only a box with an axis.
    pub thread_box: Option<ThreadBox>,
}

impl Meta {
    /// The members of the answer object: `target`, `precision`, `vectorised` and `box` (`{axis, T, stride}`, null when there is
    /// no box with an axis).
    #[must_use]
    pub fn members(&self) -> Vec<(String, Json)> {
        let number = |n: i64| Json::Num(n.to_string());
        let boxed = match &self.thread_box {
            Some(ThreadBox {
                axis: Some(axis),
                t,
                stride,
            }) => Json::Obj(vec![
                ("axis".into(), number(*axis)),
                ("T".into(), number(*t)),
                ("stride".into(), number(*stride)),
            ]),
            _ => Json::Null,
        };
        vec![
            ("target".into(), Json::Str(self.target.clone())),
            ("precision".into(), Json::Str(self.precision.clone())),
            ("vectorised".into(), Json::Bool(self.vectorised)),
            ("box".into(), boxed),
        ]
    }
}

/// The row plane of one sample-sum sink: the cell it fills and the plane's position among the entry's
/// arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct RowPlane {
    /// The name of the cell the sink fills.
    pub cell: String,
    /// The position of the plane in the argument list.
    pub slot: usize,
}

/// A companion plane of a compensated sum: its name, the plane it compensates and the symbol of the
/// host entry or device kernel that folds it into that plane.
#[derive(Debug, Clone, PartialEq)]
pub struct CompanionFact {
    /// The companion plane's name.
    pub plane: String,
    /// The name of the plane it compensates.
    pub target: String,
    /// The symbol of the host entry or device kernel that folds it.
    pub fold_entry: String,
}

/// The sample split of a finishing unit's step, as the caller prices it.
#[derive(Debug, Clone, PartialEq)]
pub struct StepFacts {
    /// The operations of one step.
    pub ops: i64,
    /// Whether the fast entries count the samples finished on entry (the body is guarded by its mask).
    pub entry_counts: bool,
}

/// The launch of a unit written as a warp per lane, as the writer decided it: the rows its block serves and the team of that
/// block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeamAnswer {
    /// The threads of one block, warps included.
    pub block: i64,
    /// The threads of one team: the warp size times the lanes a block serves.
    pub threads: i64,
    /// The lanes (rows of the staged tile) one block serves.
    pub lanes: i64,
    /// The warps of one team.
    pub warps: i64,
}

/// What the writer decided about a rendered unit that its caller states about it: the symbol the
/// text exports for its entry, the row planes of its sample sums, its companion planes and the
/// step of a finishing unit that splits, the branch-mix planes of its auto dispatch groups and the
/// launch of a unit written as a warp per lane.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facts {
    /// The symbol the text exports for its entry.
    pub symbol: String,
    /// The row plane of each sample-sum sink.
    pub row_planes: Vec<RowPlane>,
    /// The companion planes.
    pub companions: Vec<CompanionFact>,
    /// The step of a finishing unit whose body is a sample split; none for any other unit.
    pub step: Option<StepFacts>,
    /// The branch-mix plane of each auto dispatch group, as the group's name and the plane's name.
    pub mix_planes: Vec<(String, String)>,
    /// The persistent entry the device text holds; none when the unit has no fast entries.
    pub persist_function: Option<String>,
    /// The contiguous-range entry the device text holds (under the build's fast-entries macro); none when the unit has no
    /// fast entries.
    pub range_function: Option<String>,
    /// The macro the persistent entry is built under; none when the text always builds it or holds no fast entries.
    pub persist_gate: Option<String>,
    /// The macro the contiguous-range entry is built under; none when the text always builds it or holds no fast entries.
    pub range_gate: Option<String>,
    /// The map slot of the fault plane a unit that reads a caller's map range-checked claims a bad word in; none for a unit
    /// that reads no map range-checked.
    pub fault_slot: Option<i64>,
    /// The launch of a unit whose form is the warp stage; none for any other unit.
    pub team: Option<TeamAnswer>,
    /// The bytes of per-thread scratch every host function of the text needs at most (the text exports the same number as
    /// `<entry>_scratch_bytes`); none for a text that keeps nothing in scratch (a device or plain-C text).
    pub host_scratch_bytes: Option<i64>,
}

impl Facts {
    /// The facts as the members of the JSON object a written unit answers with: `symbol`, `row_planes` (each `{cell, slot}`),
    /// `companions` (each `{plane, target, fold_entry}`), `mix_planes` (each `{group, plane}`), `step` (`{ops, entry_counts}`
    /// or null), `persist_function`, `persist_gate`, `range_function`, `range_gate`, `fault_slot` (null when none), `team`
    /// (`{block, threads, lanes, warps}` or null), and for a host text `host_scratch_bytes`.
    #[must_use]
    pub fn members(&self) -> Vec<(String, Json)> {
        let text = |t: &Option<String>| t.clone().map_or(Json::Null, Json::Str);
        let rows = self
            .row_planes
            .iter()
            .map(|r| {
                Json::Obj(vec![
                    ("cell".into(), Json::Str(r.cell.clone())),
                    ("slot".into(), Json::Num(r.slot.to_string())),
                ])
            })
            .collect();
        let companions = self
            .companions
            .iter()
            .map(|c| {
                Json::Obj(vec![
                    ("plane".into(), Json::Str(c.plane.clone())),
                    ("target".into(), Json::Str(c.target.clone())),
                    ("fold_entry".into(), Json::Str(c.fold_entry.clone())),
                ])
            })
            .collect();
        let mixes = self
            .mix_planes
            .iter()
            .map(|(group, plane)| {
                Json::Obj(vec![
                    ("group".into(), Json::Str(group.clone())),
                    ("plane".into(), Json::Str(plane.clone())),
                ])
            })
            .collect();
        let step = self.step.as_ref().map_or(Json::Null, |s| {
            Json::Obj(vec![
                ("ops".into(), Json::Num(s.ops.to_string())),
                ("entry_counts".into(), Json::Bool(s.entry_counts)),
            ])
        });
        let team = self.team.map_or(Json::Null, |t| {
            Json::Obj(
                [
                    ("block", t.block),
                    ("threads", t.threads),
                    ("lanes", t.lanes),
                    ("warps", t.warps),
                ]
                .map(|(key, n)| (key.to_string(), Json::Num(n.to_string())))
                .to_vec(),
            )
        });
        let mut members = vec![
            ("symbol".into(), Json::Str(self.symbol.clone())),
            ("row_planes".into(), Json::Arr(rows)),
            ("companions".into(), Json::Arr(companions)),
            ("mix_planes".into(), Json::Arr(mixes)),
            ("step".into(), step),
            ("persist_function".into(), text(&self.persist_function)),
            ("persist_gate".into(), text(&self.persist_gate)),
            ("range_function".into(), text(&self.range_function)),
            ("range_gate".into(), text(&self.range_gate)),
            (
                "fault_slot".into(),
                self.fault_slot
                    .map_or(Json::Null, |n| Json::Num(n.to_string())),
            ),
            ("team".into(), team),
        ];
        // only a host text keeps scratch: a text of another writer states no such member
        if let Some(bytes) = self.host_scratch_bytes {
            members.push(("host_scratch_bytes".into(), Json::Num(bytes.to_string())));
        }
        members
    }
}

/// The answer of a rendered unit as one JSON object: the members of `meta`, then those of `facts`.
#[must_use]
pub fn render_facts_text(meta: &Meta, facts: &Facts) -> String {
    let mut members = meta.members();
    members.extend(facts.members());
    Json::Obj(members).to_text()
}

/// The `Meta` and `Facts` the JSON text `text` states: exactly the object `render_facts_text` writes.
///
/// # Errors
/// Text that is not one JSON object, a member that is missing or of the wrong kind, and a member the answer does not hold (at
/// any depth) are refused by name.
pub fn read_render_facts(text: &str) -> Result<(Meta, Facts), Refusal> {
    let parsed = Contract::parse(text)?;
    let mut f = fields(&parsed.0, "render facts")?;
    if f.opt("mode").is_some() {
        return Err(unknown("contract key mode is now named precision"));
    }
    let meta = Meta {
        target: String::get(&mut f, "target")?,
        precision: String::get(&mut f, "precision")?,
        vectorised: bool::get(&mut f, "vectorised")?,
        thread_box: f.opt("box").map(read_box).transpose()?,
    };
    let facts = Facts {
        symbol: String::get(&mut f, "symbol")?,
        row_planes: items(f.req("row_planes")?, "row_planes", read_row_plane)?,
        companions: items(f.req("companions")?, "companions", read_companion)?,
        mix_planes: items(f.req("mix_planes")?, "mix_planes", read_mix_plane)?,
        step: f.opt("step").map(read_step).transpose()?,
        persist_function: Option::get(&mut f, "persist_function")?,
        persist_gate: Option::get(&mut f, "persist_gate")?,
        range_function: Option::get(&mut f, "range_function")?,
        range_gate: Option::get(&mut f, "range_gate")?,
        fault_slot: Option::get(&mut f, "fault_slot")?,
        team: f.opt("team").map(read_team).transpose()?,
        host_scratch_bytes: Option::get(&mut f, "host_scratch_bytes")?,
    };
    f.done()?;
    Ok((meta, facts))
}

/// The items of the list `j` under `key`, each read by `read`; a value that is not a list is refused by name.
fn items<T>(j: &Json, key: &str, read: fn(&Json) -> Result<T, Refusal>) -> Result<Vec<T>, Refusal> {
    match j {
        Json::Arr(list) => list.iter().map(read).collect(),
        _ => Err(unknown(format!("contract key {key}: not a list"))),
    }
}

/// Reads one object of `scope` with `read`, refusing a member `read` did not ask for.
fn object<T>(
    j: &Json,
    scope: &'static str,
    read: impl FnOnce(&mut Fields) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    let mut f = fields(j, scope)?;
    let value = read(&mut f)?;
    f.done()?;
    Ok(value)
}

/// A thread box `{axis, T, stride}`.
fn read_box(j: &Json) -> Result<ThreadBox, Refusal> {
    object(j, "box", |f| {
        Ok(ThreadBox {
            axis: Some(i64::get(f, "axis")?),
            t: i64::get(f, "T")?,
            stride: i64::get(f, "stride")?,
        })
    })
}

/// A row plane `{cell, slot}`.
fn read_row_plane(j: &Json) -> Result<RowPlane, Refusal> {
    object(j, "row plane", |f| {
        let slot = i64::get(f, "slot")?;
        Ok(RowPlane {
            cell: String::get(f, "cell")?,
            slot: usize::try_from(slot)
                .map_err(|_| unknown("contract key slot: not a position"))?,
        })
    })
}

/// A companion `{plane, target, fold_entry}`.
fn read_companion(j: &Json) -> Result<CompanionFact, Refusal> {
    object(j, "companion", |f| {
        Ok(CompanionFact {
            plane: String::get(f, "plane")?,
            target: String::get(f, "target")?,
            fold_entry: String::get(f, "fold_entry")?,
        })
    })
}

/// A branch-mix plane `{group, plane}`.
fn read_mix_plane(j: &Json) -> Result<(String, String), Refusal> {
    object(j, "mix plane", |f| {
        Ok((String::get(f, "group")?, String::get(f, "plane")?))
    })
}

/// A step `{ops, entry_counts}`.
fn read_step(j: &Json) -> Result<StepFacts, Refusal> {
    object(j, "step", |f| {
        Ok(StepFacts {
            ops: i64::get(f, "ops")?,
            entry_counts: bool::get(f, "entry_counts")?,
        })
    })
}

/// A team `{block, threads, lanes, warps}`.
fn read_team(j: &Json) -> Result<TeamAnswer, Refusal> {
    object(j, "team", |f| {
        Ok(TeamAnswer {
            block: i64::get(f, "block")?,
            threads: i64::get(f, "threads")?,
            lanes: i64::get(f, "lanes")?,
            warps: i64::get(f, "warps")?,
        })
    })
}

#[cfg(test)]
mod tests {
    //! The answer of a rendered unit, written and read back.
    use super::{
        read_render_facts, render_facts_text, CompanionFact, Facts, Meta, RowPlane, StepFacts,
        TeamAnswer,
    };
    use crate::refuse::unknown;
    use crate::types::ThreadBox;

    /// An answer with every member stated.
    fn full() -> (Meta, Facts) {
        let meta = Meta {
            target: "cuda".into(),
            precision: "float32".into(),
            vectorised: false,
            thread_box: Some(ThreadBox {
                axis: Some(1),
                t: 4,
                stride: 64,
            }),
        };
        let facts = Facts {
            symbol: "k_entry".into(),
            row_planes: vec![RowPlane {
                cell: "total".into(),
                slot: 3,
            }],
            companions: vec![CompanionFact {
                plane: "total_c".into(),
                target: "total".into(),
                fold_entry: "k_fold".into(),
            }],
            step: Some(StepFacts {
                ops: 12,
                entry_counts: true,
            }),
            mix_planes: vec![("dispatch0".into(), "mix_dispatch0".into())],
            persist_function: Some("k_persist".into()),
            range_function: Some("k_range".into()),
            persist_gate: Some("FAST".into()),
            range_gate: None,
            fault_slot: Some(2),
            team: Some(TeamAnswer {
                block: 64,
                threads: 64,
                lanes: 2,
                warps: 1,
            }),
            host_scratch_bytes: Some(2_599_072),
        };
        (meta, facts)
    }

    /// Oracle: the values written, member by member: the reader is the writer's inverse with every member stated and with
    /// every optional member absent.
    #[test]
    fn a_render_answer_read_back_is_the_answer_written() {
        let (meta, facts) = full();
        assert_eq!(
            read_render_facts(&render_facts_text(&meta, &facts)),
            Ok((meta.clone(), facts))
        );
        let bare = Meta {
            thread_box: None,
            ..meta
        };
        assert_eq!(
            read_render_facts(&render_facts_text(&bare, &Facts::default())),
            Ok((bare, Facts::default()))
        );
    }

    /// Oracle: the precision of the unit is the member `precision`; an answer naming the retired member `mode` is refused by
    /// name.
    #[test]
    fn a_render_answer_states_its_precision_and_the_retired_member_mode_is_refused() {
        let (meta, facts) = full();
        let text = render_facts_text(&meta, &facts);
        assert!(text.contains(r#""precision":"float32""#), "{text}");
        let retired = text.replacen(r#""precision":"#, r#""mode":"#, 1);
        assert_eq!(
            read_render_facts(&retired),
            Err(unknown("contract key mode is now named precision"))
        );
    }

    /// Oracle: the reader's refusals name the member: one the answer does not hold (at the top and inside an item), one that is
    /// missing, one of the wrong kind.
    #[test]
    fn a_render_answer_with_an_unknown_a_missing_or_a_mistyped_member_is_refused_by_name() {
        let (meta, facts) = full();
        let good = render_facts_text(&meta, &facts);
        let extra = good.replacen('{', r#"{"lanes":4,"#, 1);
        assert_eq!(
            read_render_facts(&extra),
            Err(unknown("contract key lanes"))
        );
        let inner = good.replacen(r#""cell":"total""#, r#""cell":"total","row":0"#, 1);
        assert_eq!(read_render_facts(&inner), Err(unknown("contract key row")));
        let missing = good.replacen(r#""symbol":"k_entry","#, "", 1);
        assert_eq!(
            read_render_facts(&missing),
            Err(unknown("contract key symbol missing in render facts"))
        );
        let mistyped = good
            .replacen(r#""row_planes":["#, r#""row_planes":{"x":["#, 1)
            .replacen(r#"}],"companions""#, r#"}]},"companions""#, 1);
        assert_eq!(
            read_render_facts(&mistyped),
            Err(unknown("contract key row_planes: not a list"))
        );
    }
}
