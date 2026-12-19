//! What a writer states back about a unit it rendered: the symbol of its entry, the planes of its sample sums, its companion
//! planes, the step of a finishing unit that splits and the branch-mix planes of its dispatch groups. The writers fill the
//! record and the lowering reads it.

use crate::json::Json;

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

/// The lane split of a finishing unit's step, as the caller prices it.
#[derive(Debug, Clone, PartialEq)]
pub struct StepFacts {
    /// The operations of one step.
    pub ops: i64,
    /// Whether the fast entries count the samples finished on entry (the body is guarded by its mask).
    pub entry_counts: bool,
}

/// What the writer decided about a rendered unit that its caller states about it: the symbol the
/// text exports for its entry, the row planes of its sample sums, its companion planes and the
/// step of a finishing unit that splits, and the branch-mix planes of its auto dispatch groups.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facts {
    /// The symbol the text exports for its entry.
    pub symbol: String,
    /// The row plane of each sample-sum sink.
    pub row_planes: Vec<RowPlane>,
    /// The companion planes.
    pub companions: Vec<CompanionFact>,
    /// The step of a finishing unit whose body is a lane split; none for any other unit.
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
}

impl Facts {
    /// The facts as the members of the JSON object a written unit answers with: `symbol`, `row_planes` (each `{cell, slot}`),
    /// `companions` (each `{plane, target, fold_entry}`), `mix_planes` (each `{group, plane}`), `step` (`{ops, entry_counts}`
    /// or null), and `persist_function`, `persist_gate`, `range_function`, `range_gate`, `fault_slot` (null when none).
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
        vec![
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
        ]
    }
}
