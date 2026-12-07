//! The tapes of the C text: the carried values of a forward loop recorded one per trip, for the reverse of the loop to read back.
//!
//! A tape is a local array per carried component, written at the top of each trip at the trip's ordinal and read by a `TapeRead` node
//! at the ordinal of an index of the loop. The arrays live in the sample's scope, so no argument carries them.
use super::{width, Value, Writer};
use crate::ir::door::{self, RxCtx};
use crate::refuse::{nib, Refusal};

/// The tape arrays of one loop: for each carried slot a tape is read for, the names of its component arrays.
pub(super) type Tapes = Vec<(usize, Vec<String>)>;

/// The carried slots of the loop `lp` that some `TapeRead` of the unit reads, ascending. The reads are looked for in the walk and in
/// the bodies of the loops it holds, at any depth.
fn slots_read(ctx: *mut RxCtx, walk: u32, lp: u32) -> Result<Vec<usize>, Refusal> {
    let mut slots = vec![];
    let mut pending = door::walk_order(ctx, walk)?;
    while let Some(h) = pending.pop() {
        if door::class_is(ctx, h, "Loop")? {
            pending.extend(door::body_nodes(ctx, h)?);
        } else if door::class_is(ctx, h, "TapeRead")?
            && door::operands(ctx, h)?.first() == Some(&lp)
        {
            let slot =
                door::field_int(ctx, h, "slot")?.ok_or_else(|| nib("a tape read of no slot"))?;
            slots.push(slot as usize);
        }
    }
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

impl Writer {
    /// Declares the tape arrays of the loop `lp` (`trip` trips at most, carrying `slots`) ahead of its `for`, and remembers them for the
    /// reads. A loop no `TapeRead` reads declares none.
    pub(super) fn declare_tapes(
        &mut self,
        ctx: *mut RxCtx,
        walk: u32,
        lp: u32,
        stem: &str,
        trip: i64,
        carried: &[u32],
    ) -> Result<Tapes, Refusal> {
        let mut tapes = vec![];
        for slot in slots_read(ctx, walk, lp)? {
            let carry = carried
                .get(slot)
                .ok_or_else(|| nib("a tape read of a slot the loop does not carry"))?;
            let components = width(&door::ttype_of(ctx, *carry)?.shape);
            let names: Vec<String> = (0..components)
                .map(|c| format!("{stem}tp{slot}_{c}"))
                .collect();
            for name in &names {
                let pad = self.pad();
                self.body.push(format!("{pad}hawk_real_t {name}[{trip}];"));
            }
            tapes.push((slot, names));
        }
        self.tapes.insert(lp, tapes.clone());
        Ok(tapes)
    }

    /// The first lines of a trip: each taped slot's carried components stored at the trip's ordinal `counter`.
    pub(super) fn record_tapes(&mut self, tapes: &Tapes, slots: &[Value], counter: &str) {
        let pad = self.pad();
        for (slot, names) in tapes {
            for (name, carried) in names.iter().zip(&slots[*slot].parts) {
                self.body
                    .push(format!("{pad}{name}[{counter}] = {carried};"));
            }
        }
    }

    /// A `TapeRead`: the carried value the loop held at the top of the trip whose index is the node's second operand, one local per
    /// component. The ordinal is clamped into the tape, as a read of an index outside the loop reads its nearest trip.
    pub(super) fn tape_read(
        &mut self,
        ctx: *mut RxCtx,
        h: u32,
        stem: &str,
    ) -> Result<Value, Refusal> {
        let operands = door::operands(ctx, h)?;
        let [lp, index] = operands.as_slice() else {
            return Err(nib("a tape read that is not of a loop and an index"));
        };
        let slot = door::field_int(ctx, h, "slot")?.ok_or_else(|| nib("a tape read of no slot"))?;
        let names = self
            .tapes
            .get(lp)
            .and_then(|all| all.iter().find(|(s, _)| *s as i64 == slot))
            .map(|(_, names)| names.clone())
            .ok_or_else(|| nib("a tape read of a loop that was not written with a tape"))?;
        let (start, step) = (
            door::field_int(ctx, *lp, "start")?.ok_or_else(|| nib("a loop of no start"))?,
            door::field_int(ctx, *lp, "step")?.ok_or_else(|| nib("a loop of no step"))?,
        );
        let trip = door::field_int(ctx, *lp, "trip")?.ok_or_else(|| nib("a loop of no trip"))?;
        let at = self.operand(ctx, *index)?.parts.remove(0);
        let ordinal =
            format!("(hawk_int_t)((({at}) - (hawk_real_t){start}) / (hawk_real_t){step})");
        let held = format!("{stem}_o");
        let pad = self.pad();
        self.body.push(format!(
            "{pad}const hawk_int_t {held} = ({ordinal} < 0) ? 0 : (({ordinal} > ({trip} - 1)) ? ({trip} - 1) : {ordinal});"
        ));
        let parts = names
            .iter()
            .enumerate()
            .map(|(c, name)| self.local(format!("{stem}_{c}"), &format!("{name}[{held}]"), false))
            .collect();
        Ok(Value {
            parts,
            truth: false,
        })
    }
}
