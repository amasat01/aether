//! Statements for sinks: own-column stores, sample sums and scattered accumulates.
use crate::body::frame::needs::Need;
use crate::body::values::text_field;
use crate::body::Class;
use crate::body::{CompensatedPlan, CompensatedTarget, Frame, Name, NameKind};
use crate::ir::refused;
use crate::kind::UpdateOrder;
use crate::spell::{self, component_at, element_at};
use aether_contract::names::binding_name;
use aether_contract::names::ZEROED_PLANE;
use aether_contract::refuse::{fault, nib, Refusal};
use raptor_door::safe;

/// The text of a value stored into a plane element: a banded unit's plane element is a `Real`
/// built from the band.
fn plane_value(f: &Frame, text: &str) -> String {
    if f.banded() {
        format!("Real({text})")
    } else {
        text.to_string()
    }
}

/// One own-column store (early, right after the value, or at the end).
pub(crate) fn store(f: &mut Frame, sink: u32) -> Result<(), Refusal> {
    let p = f.at(sink)?;
    let v = f.opp(p)[0];
    let h = f.node(p).h;
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    if let Some(CompensatedPlan {
        plane,
        target: Some(CompensatedTarget {
            name,
            own_column: true,
        }),
    }) = f.compensated.clone()
    {
        if name == text_field(f.ctx(), h, "name")? {
            let comp = binding_name("mutable", 0, &plane)?;
            f.need(Need::StoreCompensated);
            f.emit(format!(
                "hawk_abi::store_compensated({target}, {comp}, i, {});",
                f.text(v)
            ));
            return Ok(());
        }
    }
    if *f.text(v) == format!("{target}[i]") {
        return Ok(());
    }
    // a value that lives in another plane is copied element by element
    if f.proxies.iter().any(|x| x.name == *f.text(v)) {
        f.need(Need::Rt);
        f.emit(format!("aether::rt::store({target}[i], {});", f.text(v)));
        return Ok(());
    }
    // a fresh item past the fold threshold is copied by a loop: an unrolled assignment holds a
    // register per element
    if crate::body::linalg::is_fresh(f, f.text(v))
        && f.node(v).numel() > f.unit.build.form.rolled_fold_min as usize
    {
        f.need(Need::Rt);
        f.emit(format!("aether::rt::store({target}[i], {});", f.text(v)))
    } else {
        let value = f.text(v).clone();
        if !f.pointer_outputs.contains(&target) {
            f.emit(format!("{target}[i] = {};", plane_value(f, &value)));
        } else if f.node(v).ty.shape.is_empty() {
            let place = format!("{}[hawk_i]", spell::group::lane_pointer(&target));
            f.emit(format!("{place} = {};", plane_value(f, &value)));
        } else {
            for (k, component) in flat_indices(&f.node(v).ty.shape).iter().enumerate() {
                let part = plane_value(f, &component_of(value.clone(), component));
                f.emit(format!(
                    "{} = {part};",
                    spell::group::lane_component(&target, k)
                ));
            }
        }
    }
    Ok(())
}

/// An indexed store: the value into the plane element the index list names, under the write's edge rule (a scalar value
/// only). A `zero` edge drops a write outside the plane. A store under the conflict rule `any` is an atomic exchange.
pub(crate) fn indexed_store(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    if text_field(f.ctx(), f.node(p).h, "role")? == "scratch" {
        return crate::body::scratch::store(f, p);
    }
    // samples that may share a key: the store is one atomic exchange, so some sample's value wins and none is torn
    if text_field(f.ctx(), f.node(p).h, "conflict")? == "any" {
        let h = f.node(p).h;
        return element_update(f, h, "exchangeAt");
    }
    let shape = f.node(f.opp(p)[0]).ty.shape.clone();
    let h = f.node(p).h;
    let axes = safe::axes_declared(f.ctx(), h).map_err(refused)? > 0;
    // a plane with axes states the elements of its components; a plane without (one runtime axis) takes the whole value at the
    // sample index, as an own-column store does
    if !shape.is_empty() && axes {
        return component_store(f, p, &shape);
    }
    let value = f.text(f.opp(p)[0]).clone();
    let indices: Vec<String> = f.opp(p)[1..].iter().map(|&q| f.text(q).clone()).collect();
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    let (element, test) = element_at(&target, &indices, &text_field(f.ctx(), h, "edge")?, axes)?;
    if element.contains("aether::edge::") {
        f.need(Need::Edge);
    }
    let store = format!("{element} = {};", plane_value(f, &value));
    f.emit(match test {
        Some(test) => format!("if ({test}) {store}"),
        None => store,
    });
    Ok(())
}

/// An indexed store of a value of rank above zero: each component into its own component of the element the index list names,
/// under the write's edge rule.
fn component_store(f: &mut Frame, p: usize, shape: &[usize]) -> Result<(), Refusal> {
    let value = f.text(f.opp(p)[0]).clone();
    let indices: Vec<String> = f.opp(p)[1..].iter().map(|&q| f.text(q).clone()).collect();
    let h = f.node(p).h;
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    let edge = text_field(f.ctx(), h, "edge")?;
    for component in flat_indices(shape) {
        let (element, test) = component_at(
            &target,
            &component,
            &indices,
            &edge,
            safe::axes_declared(f.ctx(), h).map_err(refused)? > 0,
        )?;
        if element.contains("aether::edge::") {
            f.need(Need::Edge);
        }
        let store = format!(
            "{element} = {};",
            plane_value(f, &component_of(value.clone(), &component))
        );
        f.emit(match test {
            Some(test) => format!("if ({test}) {store}"),
            None => store,
        });
    }
    Ok(())
}

/// A thread box lane's own-column store, made only for a lane the thread owns.
pub(crate) fn box_store(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    let (value, lane) = (f.text(f.opp(p)[0]).clone(), f.text(f.opp(p)[1]).clone());
    let target = binding_name(
        &text_field(f.ctx(), f.node(p).h, "role")?,
        0,
        &text_field(f.ctx(), f.node(p).h, "name")?,
    )?;
    f.emit(format!("if ({lane} >= hawk_box_own) {target}[aether::SampleIndex::make(static_cast<std::size_t>({lane}))] = {value};"));
    Ok(())
}

/// The lane's slice of a wide value into the elements `j * 32 + lane` of the plane. A block that serves several lanes puts a
/// vector output through the shared tile its frame holds, which the block then copies out; otherwise the lane stores into the plane
/// itself (every sample holds a value of the output's own shape: sample 0 stores it).
pub(crate) fn warp_store(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    let value = f.opp(p)[0];
    let h = f.node(p).h;
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    let (width, held) = (f.node(p).ty.shape.clone(), f.node(value).ty.shape.clone());
    let text = f.text(value).clone();
    let rows = f.unit.rows;
    let sliced = width.first().is_some_and(|&n| {
        n as i64
            >= f.unit
                .build
                .wide_card
                .as_ref()
                .and_then(|card| card.slice_min)
                .unwrap_or(i64::MAX)
    });
    if rows > 1 && sliced {
        let (n, tile) = (held[0], format!("hawk_stg_{target}"));
        f.emit("{".into());
        f.emit(format!("const aether::Item<Real, {n}> hawk_ws = {text};"));
        if n == width[0] {
            f.emit(format!("if (hawk_wl == 0) {{ for ({} hawk_lk = 0; hawk_lk < {n}; ++hawk_lk) {tile}[hawk_lk * {} + hawk_wb] = hawk_ws.data()[hawk_lk]; }}", crate::spell::counter_type(), rows + 1));
        } else {
            f.emit("#pragma unroll".into());
            f.emit(format!("for ({} hawk_lk = 0; hawk_lk < {n}; ++hawk_lk) {tile}[(hawk_lk * 32 + hawk_wl) * {} + hawk_wb] = hawk_ws.data()[hawk_lk];", crate::spell::counter_type(), rows + 1));
        }
        f.emit("if (hawk_wl == 0) hawk_wrote[hawk_wb] = 1;".into());
        f.emit("}".into());
        return Ok(());
    }
    if held == width {
        f.emit(format!(
            "if (hawk_wl == 0) {target}[i] = {};",
            plane_value(f, &text)
        ));
        return Ok(());
    }
    let n = held[0];
    f.emit("{".into());
    f.emit(format!("const aether::Item<Real, {n}> hawk_ws = {text};"));
    f.emit("#pragma unroll".into());
    f.emit(format!("for ({} hawk_lk = 0; hawk_lk < {n}; ++hawk_lk) {target}[i].at(hawk_lk * 32 + hawk_wl) = hawk_ws.data()[hawk_lk];", crate::spell::counter_type()));
    f.emit("}".into());
    Ok(())
}

/// The column of an earlier sample-sum sink over the same term as `sink` (at position `p`), in a unit that asks for a position.
fn same_term_column(f: &mut Frame, sink: u32, p: usize) -> Result<Option<usize>, Refusal> {
    let mut columns = vec![];
    let mut asks = false;
    for &q in &f.sinks().to_vec() {
        let at = f.at(q)?;
        if f.node(at).class == Class::SampleSum {
            let op = text_field(f.ctx(), f.node(at).h, "op")?;
            asks = asks || op.starts_with("arg");
            columns.push((q, f.opp(at)[0]));
        }
    }
    let term = f.opp(p)[0];
    let here = columns.iter().position(|(q, _)| *q == sink);
    Ok(here
        .and_then(|k| columns[..k].iter().position(|(_, t)| *t == term))
        .filter(|_| asks))
}

/// The sample's term into its column of the row the wrapper sums.
pub(crate) fn sample_sum(f: &mut Frame, sink: u32, p: usize) -> Result<(), Refusal> {
    let mut column = 0;
    let mut seen = 0;
    for &q in &f.sinks().to_vec() {
        if f.node(f.at(q).unwrap_or(0)).class == Class::SampleSum {
            if q == sink {
                column = seen
            }
            seen += 1
        }
    }
    let value = f.text(f.opp(p)[0]).clone();
    if !f.banded() {
        // where a position is asked for, the minimum and its position are folded from one value per sample: a column over the same
        // term as an earlier one copies it, so the two cannot round differently
        if let Some(earlier) = same_term_column(f, sink, p)? {
            f.emit(format!("hawk_ss[{column}] = hawk_ss[{earlier}];"));
        } else {
            f.emit(format!("hawk_ss[{column}] = {value};"));
        }
        return Ok(());
    }
    // a banded sum adds the term to the column's accumulator; the other ops take the term as it is
    let term = format!("aether::banded::Band({value})");
    let sink_h = f.node(f.at(sink)?).h;
    if text_field(f.ctx(), sink_h, "op")? == "sum" {
        f.emit(format!("hawk_ss[{column}].addTerm({term});"));
    } else {
        f.emit(format!("hawk_ss[{column}] = {term};"));
    }
    Ok(())
}

/// A scattered accumulate: the target's atomic add, or once per run of lanes when the key moves in
/// runs.
pub(crate) fn accum(f: &mut Frame, sink: u32, _p: usize) -> Result<(), Refusal> {
    accum_of(f, sink)
}

/// The name the accumulate spells its form by: `or` for a bit-or, `compensated` or `plain` for an add by its summation, `auto`
/// otherwise. An add in sample order is lowered by the wings before the writer, so it is refused here.
fn accumulate_contract(f: &mut Frame, h: u32) -> Result<String, Refusal> {
    if UpdateOrder::read(&text_field(f.ctx(), h, "order")?)? == UpdateOrder::Sample {
        return Err(nib("accumulate under contract ordered"));
    }
    if text_field(f.ctx(), h, "op")? == "or" {
        return Ok("or".into());
    }
    text_field(f.ctx(), h, "summation")
}

/// The library helper that commits one atomic update of the sink `h` at an element, `None` for the updates the other forms of
/// this file spell (the store, the or, the add that returns nothing).
pub(crate) fn element_helper(f: &Frame, h: u32) -> Result<Option<&'static str>, Refusal> {
    let returns_old = safe::field_flag(f.ctx(), h, "returns_old")
        .map_err(refused)?
        .unwrap_or(false);
    Ok(
        match (text_field(f.ctx(), h, "op")?.as_str(), returns_old) {
            ("min", _) => Some("minAt"),
            ("max", _) => Some("maxAt"),
            ("and", _) => Some("andAt"),
            ("xor", _) => Some("xorAt"),
            ("exchange", _) => Some("exchangeAt"),
            ("compare_exchange", _) => Some("compareExchangeAt"),
            ("add", true) => Some("fetchAddAt"),
            _ => None,
        },
    )
}

/// Whether the update `h` returns the value its element held, so that it is a value other nodes read as well as a sink.
pub(crate) fn returns_old(f: &Frame, h: u32) -> Result<bool, Refusal> {
    Ok(safe::field_flag(f.ctx(), h, "returns_old")
        .map_err(refused)?
        .unwrap_or(false))
}

/// The call of the library helper `helper` on the element the update `h` addresses, and the range test of its edge rule. The
/// element is the plane's cell at the index list (the sample's own cell when there is none); a compare-exchange passes its expected
/// value before the new one, as the helper takes them.
fn element_call(
    f: &mut Frame,
    h: u32,
    helper: &str,
    component: &[usize],
) -> Result<(String, Option<String>), Refusal> {
    // the value of a minimum or maximum does not depend on the order samples arrive in, so the sample order changes nothing
    // here: it fixes the winner, which a later launch records
    let op = text_field(f.ctx(), h, "op")?;
    let order = UpdateOrder::read(&text_field(f.ctx(), h, "order")?)?;
    if order == UpdateOrder::Sample && op != "min" && op != "max" {
        return Err(nib("an atomic update in sample order"));
    }
    let operands = safe::operands(f.ctx(), h).map_err(refused)?;
    let compare = text_field(f.ctx(), h, "op")? == "compare_exchange";
    let held = if compare { 2 } else { 1 };
    let mut values = vec![component_of(f.arg(operands[0])?, component)];
    if compare {
        values.insert(0, f.arg(operands[1])?);
    }
    let mut indices = vec![];
    for &operand in &operands[held..] {
        indices.push(f.arg(operand)?);
    }
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    // the view's call form, never its `[]`: that answers a proxy, and the helper takes the element itself
    let edge = text_field(f.ctx(), h, "edge")?;
    let (element, test) = if !component.is_empty() {
        component_at(
            &target,
            component,
            &indices,
            &edge,
            safe::axes_declared(f.ctx(), h).map_err(refused)? > 0,
        )?
    } else if indices.is_empty() {
        (format!("{target}(i.global())"), None)
    } else {
        element_at(&target, &indices, &edge, true)?
    };
    if element.contains("aether::edge::") {
        f.need(Need::Edge);
    }
    f.need(Need::ElementAtomic);
    Ok((
        format!(
            "aether::accum::atomic::{helper}({element}, {})",
            values.join(", ")
        ),
        test,
    ))
}

/// The text of component `component` of the value `text` (the value itself when it has no components).
pub(crate) fn component_of(text: String, component: &[usize]) -> String {
    if component.is_empty() {
        return text;
    }
    let ks: Vec<String> = component.iter().map(usize::to_string).collect();
    format!("{text}.eval<{}>(i)", ks.join(", "))
}

/// An atomic update of the element the update `h` addresses by the library helper `helper`, as statements: one per component
/// of a value of rank above zero, each acting on its own component of the element. A `zero` edge drops an update outside the
/// plane. The update's old value is read by nobody here (see `old_value`).
fn element_update(f: &mut Frame, h: u32, helper: &str) -> Result<(), Refusal> {
    let operands = safe::operands(f.ctx(), h).map_err(refused)?;
    let shape = crate::body::ty_of(f.ctx(), operands[0])?.shape;
    for component in flat_indices(&shape) {
        let (call, test) = element_call(f, h, helper, &component)?;
        f.emit(match test {
            Some(test) => format!("if ({test}) {call};"),
            None => format!("{call};"),
        });
    }
    Ok(())
}

/// The update `p` that returns the old value its element held, as a value: the helper is called once, here, in program order,
/// and its result is bound to a local that every reader of the value reads. A sample that reaches the update runs it (a store by
/// key may not sit inside a branch, so no lane runs it conditionally); an edge rule that drops an update has no old value to
/// give, so it is refused.
pub(crate) fn old_value(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    let h = f.node(p).h;
    let helper = element_helper(f, h)?.ok_or_else(|| {
        nib("an update that returns the old value, of an operation with no helper")
    })?;
    if !crate::body::ty_of(f.ctx(), h)?.shape.is_empty() {
        return Err(nib(
            "an update that returns the old value of a rank > 0 value",
        ));
    }
    let (call, test) = element_call(f, h, helper, &[])?;
    if test.is_some() {
        return Err(nib(
            "an update that returns the old value under an edge rule that drops it",
        ));
    }
    let name = format!("hawk_old_{p}");
    f.declare_as(
        Name::new(name.clone(), NameKind::Local),
        "auto".into(),
        Some(&call),
    );
    f.set_text(p, name);
    Ok(())
}

/// The run the wings find for the keyed sink `sink` along the sample axes: its form, width and whether it holds over a block; none for
/// a kernel run over a sample map (its sample facts read a dense sample id) and for a sink with no run.
fn key_run_of(f: &mut Frame, sink: u32) -> Result<Option<(String, u32, bool)>, Refusal> {
    if f.unit.kind.samples {
        return Ok(None);
    }
    let lane_settings = &f.unit.build.lanes;
    let (run_max, block_run) = lane_settings
        .run_max
        .zip(lane_settings.block_run)
        .ok_or_else(|| nib("a key run without the target's lane numbers"))?;
    crate::ir::analysis::key_run(f.ctx(), f.sinks(), sink, run_max, block_run)
}

/// A scattered accumulate by the sink's handle (a loop body's sink has no slot of its own).
pub(super) fn accum_of(f: &mut Frame, sink: u32) -> Result<(), Refusal> {
    let h = sink;
    if let Some(helper) = element_helper(f, h)? {
        return element_update(f, h, helper);
    }
    let operands = safe::operands(f.ctx(), h).map_err(refused)?;
    let contract = accumulate_contract(f, h)?;
    let shape = crate::body::ty_of(f.ctx(), operands[0])?.shape;
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    let value = f.arg(operands[0])?;
    let mut comp = if safe::compensates(f.ctx(), h).map_err(refused)? {
        let stated = crate::ir::analysis::companions(f.ctx(), f.walk())?;
        let plane = text_field(f.ctx(), h, "name")?;
        Some(binding_name(
            ZEROED_PLANE,
            0,
            &crate::ir::analysis::correction_plane(&stated, &plane)?,
        )?)
    } else {
        None
    };
    // under the compensated kind the kind's target commits against the kind's correction plane
    if let Some(CompensatedPlan {
        plane,
        target: Some(CompensatedTarget {
            name,
            own_column: false,
        }),
    }) = f.compensated.clone()
    {
        if name == text_field(f.ctx(), h, "name")? {
            comp = Some(binding_name(ZEROED_PLANE, 0, &plane)?)
        }
    }
    // One index under no edge rule, under `clamp` or under `zero` is the flat keyed form (runs, compensation) whatever the plane
    // declares: a view with one axis takes the key as its element; a clamped key keeps its runs, being a monotone function of
    // it; a dropped key leaves its lane out of the commit, as a masked lane is, and the lanes of a run share one key, so a run
    // is dropped whole. `wrap` moves a key, which a run cannot follow, and a value of rank above zero is added component by
    // component at the elements of a plane with axes.
    let edge = text_field(f.ctx(), h, "edge")?;
    // A plane that states no axes has no stated extent along the key, so its elements of a vector or matrix cannot be placed.
    if !shape.is_empty() && safe::axes_declared(f.ctx(), h).map_err(refused)? == 0 {
        return Err(nib(
            "a scattered accumulate of a rank > 0 value into a plane that states no axes",
        ));
    }
    let flat_edge = matches!(edge.as_str(), "unchecked" | "clamp" | "zero");
    if operands.len() > 2 || !shape.is_empty() || !flat_edge {
        // a value added at several indices, or a vector or matrix added at one, under no wrap: the wings prove a run along the
        // sample axes every index is invariant along, and the samples of such a run add into one element (each component of a value
        // is its own element, with its own run state); a dropped index drops the whole run, its samples sharing the index
        let several = (operands.len() > 2 || !shape.is_empty()) && flat_edge;
        let run = match several {
            true => key_run_of(f, sink)?
                .filter(|(form, ..)| form == "proven")
                .map(|(_, width, _)| width),
            false => None,
        };
        let at = Addend {
            contract: &contract,
            target: &target,
            comp: comp.as_deref(),
            value: &value,
            shape: &shape,
            run,
        };
        return accum_at(f, h, &operands, &at);
    }
    let key = f.arg(operands[1])?;
    let (position, inside) = match edge.as_str() {
        "clamp" => {
            f.need(Need::Edge);
            (
                format!("aether::edge::clamp({key}, {target}.extent(0))"),
                None,
            )
        }
        "zero" => {
            f.need(Need::Edge);
            let test = format!("aether::edge::inside({key}, {target}.extent(0))");
            (key, Some(test))
        }
        _ => (key, None),
    };
    // a key outside the plane writes nothing
    let kept = |line: String| match &inside {
        Some(test) => format!("if ({test}) {{ {line} }}"),
        None => line,
    };
    let index = format!("aether::SampleIndex::make(static_cast<std::size_t>({position}))");
    if contract == "or" {
        f.need(Need::AccumOr);
        f.emit(kept(format!(
            "hawk_abi::accum_or({target}, {index}, {value});"
        )));
        return Ok(());
    }
    let c = if comp.is_some() { "Compensated" } else { "" };
    let run = match key_run_of(f, sink)? {
        Some(run) => f.run_state(&target, &index).map(|state| (run, state)),
        None => None,
    };
    let line = match (run, &comp) {
        (None, None) => format!("hawk_abi::accum_add({target}, {index}, {value});"),
        (None, Some(cm)) => {
            f.need(Need::AccumCompensated);
            format!("hawk_abi::accum_add_compensated({target}, {cm}, {index}, {value});")
        }
        (Some(((form, width, block), state)), _) => {
            let mut name = match form.as_str() {
                "proven" => format!("add{c}<{width}>"),
                "tested" => format!("addTested{c}"),
                "sorted" => format!("addSorted{c}"),
                fm => return Err(nib(format!("key run form {fm}"))),
            };
            let mut args: Vec<String> = vec![target.clone()];
            args.extend(comp.clone());
            args.push(index);
            args.push(value.clone());
            if form == "proven" {
                args.push("i".into())
            }
            if comp.is_some() && block && form == "proven" && f.block_fold {
                name = "addCompensatedBlock".into();
                args.push("aether::accum::run::blockFull(base, count)".into())
            }
            args.push(format!("hawk_run_{state}"));
            f.need(Need::AccumRun);
            if name.starts_with("add") && comp.is_some() {
                f.need(Need::CompensatedRun)
            }
            format!("aether::accum::run::{name}({});", args.join(", "))
        }
    };
    f.emit(kept(line));
    Ok(())
}

/// What a scattered accumulate into a plane with axes adds and where: the contract, the target and its companion plane, the
/// text of the value and the value's shape.
struct Addend<'a> {
    /// The summation or bit contract the add spells its form by.
    contract: &'a str,
    /// The binding of the plane written.
    target: &'a str,
    /// The binding of the plane that holds the compensation terms, for a compensated add.
    comp: Option<&'a str>,
    /// The text of the value added.
    value: &'a str,
    /// The shape of the value (empty for a scalar).
    shape: &'a [usize],
    /// The width of the aligned run the add commits through, when the wings proved one: every index is invariant along the run, so
    /// the run's samples add into one element and commit once.
    run: Option<u32>,
}

/// A scattered accumulate into a plane with axes: the term added at the element the index list names under the write's edge rule
/// (a `zero` edge drops a term outside the plane). A value of rank above zero is added component by component, each at its own
/// element (the components ahead of the axes). A compensated accumulate adds the term's rounding error at the same element of
/// the companion plane, which has the axes and the value shape of its target. A bit-or contract commits an or at the element.
fn accum_at(f: &mut Frame, h: u32, operands: &[u32], at: &Addend) -> Result<(), Refusal> {
    let mut indices = vec![];
    for &operand in &operands[1..] {
        indices.push(f.arg(operand)?);
    }
    let edge = text_field(f.ctx(), h, "edge")?;
    for component in flat_indices(at.shape) {
        let place = |binding: &str| {
            if component.is_empty() {
                element_at(binding, &indices, &edge, true)
            } else {
                component_at(binding, &component, &indices, &edge, true)
            }
        };
        let (element, test) = place(at.target)?;
        let value = component_of(at.value.to_string(), &component);
        // a run state per element: the sample's other commits to this target do not flush this one's run
        let state = match at.run {
            Some(_) if at.contract != "or" => f.run_state(at.target, &element),
            _ => None,
        };
        let run = at.run.filter(|_| state.is_some());
        let add = match (at.comp, run) {
            _ if at.contract == "or" => {
                f.need(Need::AccumOrAt);
                format!("hawk_abi::accum_or_at({element}, {value});")
            }
            (Some(comp), Some(width)) => {
                f.need(Need::AccumRun);
                f.need(Need::CompensatedRun);
                let (correction, _) = place(comp)?;
                format!(
                    "aether::accum::run::addCompensatedAt<{width}>({element}, {correction}, {value}, i, hawk_run_{});",
                    state.unwrap_or_default()
                )
            }
            (None, Some(width)) => {
                f.need(Need::AccumRun);
                format!(
                    "aether::accum::run::addAt<{width}>({element}, {value}, i, hawk_run_{});",
                    state.unwrap_or_default()
                )
            }
            (Some(comp), None) => {
                f.need(Need::AccumCompensatedAt);
                let (correction, _) = place(comp)?;
                format!("hawk_abi::accum_add_compensated_at({element}, {correction}, {value});")
            }
            (None, None) => {
                f.need(Need::AccumAt);
                format!("hawk_abi::accum_add_at({element}, {value});")
            }
        };
        if element.contains("aether::edge::") {
            f.need(Need::Edge);
        }
        f.emit(match test {
            Some(test) => format!("if ({test}) {add}"),
            None => add,
        });
    }
    Ok(())
}

/// The finish epilogue, the last text of the guarded scope: an unfinished sample whose condition
/// holds sets its mask and adds one
/// to the reserved counter (`FINISHED_PLANE`, raptor wings cells.py).
pub(crate) fn finish(f: &mut Frame, sink: u32) -> Result<(), Refusal> {
    let p = f.at(sink)?;
    let name = text_field(f.ctx(), f.node(p).h, "name")?;
    let (mask, cond, counter) = (
        binding_name("terminated", 0, &name)?,
        f.text(f.opp(p)[0]).clone(),
        binding_name("lookup", 0, aether_contract::names::FINISHED_PLANE)?,
    );
    f.emit(format!("if (!{mask}[i].eval() && {cond}) {{ {mask}_w[i] = true; hawk_abi::finish_count({counter}); }}"));
    f.mark_last(crate::body::frame::buffer::Mark::FinishCount);
    Ok(())
}

/// The flattened component indices of a shape, row-major.
pub(crate) fn flat_indices(shape: &[usize]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![vec![]];
    for &extent in shape {
        out = out
            .iter()
            .flat_map(|at| {
                (0..extent).map(move |k| {
                    let mut v = at.clone();
                    v.push(k);
                    v
                })
            })
            .collect();
    }
    out
}

/// One tape row on the own column, under `if (on)`: component `row * width + c` of the sample's
/// plane gets the `c`-th
/// flattened component of the stored values, in order. Rendered where the sink stands.
pub(crate) fn tape_write(f: &mut Frame, p: usize) -> Result<(), Refusal> {
    let h = f.node(p).h;
    tape_write_of(f, h)
}

/// A tape row write by the sink's handle (a loop body's sink has no slot of its own): the row, the
/// switch, then the values.
pub(super) fn tape_write_of(f: &mut Frame, h: u32) -> Result<(), Refusal> {
    let target = binding_name(
        &text_field(f.ctx(), h, "role")?,
        0,
        &text_field(f.ctx(), h, "name")?,
    )?;
    let width = safe::field_int(f.ctx(), h, "width")
        .map_err(refused)?
        .ok_or_else(|| fault("a tape write holds no width"))?;
    let operands = safe::operands(f.ctx(), h).map_err(refused)?;
    let (row, on) = (f.arg(operands[0])?, f.arg(operands[1])?);
    let mut lines = vec![];
    let mut offset = 0;
    for &value in &operands[2..] {
        let text = f.arg(value)?;
        let shape = crate::body::ty_of(f.ctx(), value)?.shape;
        let parts: Vec<String> = if shape.is_empty() {
            vec![text]
        } else {
            flat_indices(&shape)
                .iter()
                .map(|at| {
                    format!(
                        "{text}.eval<{}>(i)",
                        at.iter()
                            .map(|k| k.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
                .collect()
        };
        for part in parts {
            lines.push(format!("{target}(static_cast<std::size_t>(hawk_tape_row * {width} + {offset}), i.global()) = {part};"));
            offset += 1;
        }
    }
    f.emit(format!("if ({on} != 0) {{"));
    f.buf.indent.push_str("    ");
    f.declare_as(
        Name::new("hawk_tape_row".to_string(), NameKind::Local),
        "std::int64_t".to_string(),
        Some(&row),
    );
    for line in lines {
        f.emit(line)
    }
    f.buf.indent.truncate(f.buf.indent.len() - 4);
    f.emit("}".into());
    Ok(())
}
