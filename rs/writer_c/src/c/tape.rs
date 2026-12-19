//! The tapes of the C text: the carried values of a forward loop recorded one per trip, for the reverse of the loop to read back.
//!
//! A tape is a local array per carried component, written at the top of each trip at the trip's ordinal and read by a `TapeRead` node
//! at the ordinal of an index of the loop. The arrays live in the sample's scope, so no argument carries them.
use super::{c_literal, width, Value, Writer};
use aether_contract::refuse::{nib, Refusal};
use aether_writers::ir::refused;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

/// The tape arrays of one loop: for each carried slot a tape is read for, the names of its component arrays.
pub(super) type Tapes = Vec<(usize, Vec<String>)>;

/// The carried slots of the loop `lp` that some `TapeRead` of the unit reads, ascending. The reads are looked for in the walk and in
/// the bodies of the loops it holds, at any depth.
fn slots_read(ctx: RxCtxPtr, walk: u32, lp: u32) -> Result<Vec<usize>, Refusal> {
    let mut slots = vec![];
    let mut pending = safe::walk_order(ctx, walk).map_err(refused)?;
    while let Some(h) = pending.pop() {
        if safe::class_is(ctx, h, "Loop").map_err(refused)? {
            pending.extend(safe::body_nodes(ctx, h).map_err(refused)?);
        } else if safe::class_is(ctx, h, "TapeRead").map_err(refused)?
            && safe::operands(ctx, h).map_err(refused)?.first() == Some(&lp)
        {
            let slot = safe::field_int(ctx, h, "slot")
                .map_err(refused)?
                .ok_or_else(|| nib("a tape read of no slot"))?;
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
        ctx: RxCtxPtr,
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
            let components = width(&safe::ttype_of(ctx, *carry).map_err(refused)?.shape);
            let names: Vec<String> = (0..components)
                .map(|c| format!("{stem}tp{slot}_{c}"))
                .collect();
            // a tape holds its slot's components in the slot's own C type
            let ctype = self
                .values
                .get(carry)
                .map_or_else(|| "hawk_real_t".to_string(), Value::c_type);
            for name in &names {
                let pad = self.pad();
                self.body.push(format!("{pad}{ctype} {name}[{trip}];"));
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
        ctx: RxCtxPtr,
        h: u32,
        stem: &str,
    ) -> Result<Value, Refusal> {
        let operands = safe::operands(ctx, h).map_err(refused)?;
        let [lp, index] = operands.as_slice() else {
            return Err(nib("a tape read that is not of a loop and an index"));
        };
        let slot = safe::field_int(ctx, h, "slot")
            .map_err(refused)?
            .ok_or_else(|| nib("a tape read of no slot"))?;
        let names = self
            .tapes
            .get(lp)
            .and_then(|all| all.iter().find(|(s, _)| *s as i64 == slot))
            .map(|(_, names)| names.clone())
            .ok_or_else(|| nib("a tape read of a loop that was not written with a tape"))?;
        let (start, step) = (
            safe::field_int(ctx, *lp, "start")
                .map_err(refused)?
                .ok_or_else(|| nib("a loop of no start"))?,
            safe::field_int(ctx, *lp, "step")
                .map_err(refused)?
                .ok_or_else(|| nib("a loop of no step"))?,
        );
        let trip = safe::field_int(ctx, *lp, "trip")
            .map_err(refused)?
            .ok_or_else(|| nib("a loop of no trip"))?;
        let at = self.operand(ctx, *index)?;
        // an integer index gives its ordinal in 64 bits, where the difference from the start cannot overflow a 32-bit index
        let ordinal = match at.integer {
            Some(_) => format!(
                "((((int64_t){}) - {}) / {})",
                at.parts[0],
                c_literal(start),
                c_literal(step)
            ),
            None => format!(
                "(hawk_int_t)((({}) - (hawk_real_t){start}) / (hawk_real_t){step})",
                at.parts[0]
            ),
        };
        let held = format!("{stem}_o");
        let pad = self.pad();
        // the subscript is of the index type, and each operand of its choice is: the wide ordinal is converted only on the
        // branch where it lies in [0, trip - 1], a position of the tape
        self.body.push(format!(
            "{pad}const hawk_int_t {held} = ({ordinal} < 0) ? (hawk_int_t)0 : (({ordinal} > ({trip} - 1)) ? (hawk_int_t)({trip} - 1) : (hawk_int_t){ordinal});"
        ));
        // the read is of its slot's kind: the carried value's, which the loop wrote before any read of its tape
        let carry = safe::field_node_list(ctx, *lp, "carries")
            .map_err(refused)?
            .unwrap_or_default()
            .get(slot as usize)
            .copied()
            .ok_or_else(|| nib("a tape read of a slot the loop does not carry"))?;
        let like = self
            .values
            .get(&carry)
            .cloned()
            .ok_or_else(|| nib("a tape read of a loop that was not written"))?;
        let parts = names
            .iter()
            .enumerate()
            .map(|(c, name)| {
                self.local_like(format!("{stem}_{c}"), &format!("{name}[{held}]"), &like)
            })
            .collect();
        Ok(Value { parts, ..like })
    }
}
