//! The one-sink graphs `y = body` the writers' tests render over a list of slots.
use crate::common::{context, fixture, make, slot, Fixture};
use aether_contract::types::{Dtype, Role, Slot};
use raptor_door::safe::RxCtxPtr;

/// `y = body(c)` for the scalar given, `y` a real plane and the walk's first slot, then `slots`.
pub fn stored(scalar: &str, slots: Vec<Slot>, body: impl Fn(RxCtxPtr, &str) -> u32) -> Fixture {
    let (real, dtype) = if scalar == "Float32" {
        ("f32", Dtype::F32)
    } else {
        ("f64", Dtype::F64)
    };
    let c = context();
    let value = body(c, real);
    let y = make(c, "Assign", real, &[value], "(('name', 'y'),)");
    let mut all = vec![slot(Role::Mutable, "y", dtype, 0)];
    all.extend(slots);
    fixture(c, vec![y], scalar, all)
}
