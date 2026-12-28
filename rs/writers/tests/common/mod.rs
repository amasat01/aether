//! Built graphs the writers' tests render: a context, its walk and the unit written over it, made through the IR core's
//! door.
use aether_contract::types::{Access, Dtype, Role, Slot, Unit, Walk};
use raptor_door::decl::rx_ctx;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, CString};

pub mod scratch;
#[allow(unused_imports)]
pub use scratch::with_scratch;

extern "C" {
    fn rx_ctx_new() -> *mut rx_ctx;
    fn rx_ctx_free(ctx: *mut rx_ctx);
    fn rx_make(
        ctx: *mut rx_ctx,
        cls: *const c_char,
        dtype: *const c_char,
        shape: *const i64,
        rank: usize,
        tag: *const c_char,
        ops: *const u32,
        nops: usize,
        fields_kt: *const c_char,
        n: usize,
        out: *mut u32,
    ) -> i32;
    fn rx_canonical(
        ctx: *mut rx_ctx,
        sinks: *const u32,
        n: usize,
        declared_kt: *const c_char,
        force: *const c_char,
        exempt_kt: *const c_char,
        out: *mut u32,
    ) -> i32;
}

/// A unit as the contract writes it, of the scalar given (`Float64`, `Float32`).
pub fn unit_json(scalar: &str) -> String {
    format!(
        r#"{{"v":3,"name":"k","scalar":"{scalar}","kind":{{"guard":{{"Masks":[]}},"samples":false,"sink":"Plain"}},"form":"Plain","sinks":[],"segment":null,"thread_box":null,"planed_scratch":[],"rows":1,"team":null,"build":{{"form":{{"lazy_leaf_width":8,"rolled_fold_min":4,"uniform_run":2,}},"fold_form":"Auto","lanes":{{"run_max":8,"tile":[4,64]}},"cells_row":0,"blend":true,"warps":1}},"machine":{{"isa":"Arm64","vector_isa":"neon","exact_libm":true,"routed_pow":false,"caches":{{"l1d_bytes":65536,"l2_bytes":4194304}},"select_weight":{{"float64":1.5}}}},"exports":{{"Sizes":[1,2,3,4,5]}},"literal_table":false}}"#
    )
}

/// A scalar node of the class over the operands.
pub fn make(c: RxCtxPtr, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
    shaped(c, class, dtype, &[], ops, fields)
}

/// A node of the class and shape over the operands.
pub fn shaped(
    c: RxCtxPtr,
    class: &str,
    dtype: &str,
    shape: &[i64],
    ops: &[u32],
    fields: &str,
) -> u32 {
    tagged(c, (class, dtype, None), shape, ops, fields)
}

/// A node of the class, dtype and tag (a factorisation's kind of value, or none) and of the shape over the operands.
pub fn tagged(
    c: RxCtxPtr,
    (class, dtype, tag): (&str, &str, Option<&str>),
    shape: &[i64],
    ops: &[u32],
    fields: &str,
) -> u32 {
    let (class, dtype) = (CString::new(class).unwrap(), CString::new(dtype).unwrap());
    let tag = tag.map(|t| CString::new(t).unwrap());
    let mut out = u32::MAX;
    // SAFETY: `c` is a live context and every pointer is valid for the length given beside it.
    let status = unsafe {
        rx_make(
            c.raw(),
            class.as_ptr(),
            dtype.as_ptr(),
            shape.as_ptr(),
            shape.len(),
            tag.as_ref().map_or(std::ptr::null(), |t| t.as_ptr()),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr().cast(),
            fields.len(),
            &mut out,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    out
}

/// A leaf of the role, name and dtype, the slot `index` of the walk.
pub fn leaf(c: RxCtxPtr, role: &str, name: &str, dtype: &str, index: usize) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', {index}), ('sorted', False))"
    );
    make(c, "Leaf", dtype, &[], &fields)
}

/// A scalar operation of the kind over the operands. Not every test binary that shares this module makes one.
#[allow(dead_code)]
pub fn op(c: RxCtxPtr, kind: &str, dtype: &str, ops: &[u32]) -> u32 {
    make(
        c,
        "Op",
        dtype,
        ops,
        &format!("(('kind', '{kind}'), ('literal', None))"),
    )
}

/// A slot of the walk.
pub fn slot(role: Role, name: &str, dtype: Dtype, index: i64) -> Slot {
    Slot {
        role,
        name: name.into(),
        dtype,
        shape: vec![],
        index,
        axes: None,
        zeroed: false,
    }
}

/// A built graph: the context, its walk and the unit written over it.
pub struct Fixture {
    /// The context holding the graph.
    pub ctx: RxCtxPtr,
    /// The walk of the graph's one sink.
    pub walk: u32,
    /// The unit written over the walk, for the host.
    pub unit: Unit,
}

impl Fixture {
    /// The unit as the device writer reads it: the same unit with selects written as branches, the only form the device writes.
    /// Not every test binary that shares this module renders for the device.
    #[allow(dead_code)]
    pub fn device_json(&self) -> String {
        let mut unit = self.unit.clone();
        unit.build.blend = false;
        unit.to_json()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: the context was made by `stored` and nothing reads it after this.
        unsafe { rx_ctx_free(self.ctx.raw()) };
    }
}

/// A new context, to be handed to `fixture`, which frees it.
pub fn context() -> RxCtxPtr {
    // SAFETY: the context is made here and freed by the drop of the fixture it is handed to.
    unsafe { RxCtxPtr::new(rx_ctx_new()) }
}

/// The fixture of the graph of `sinks` in `c`: its walk, and the unit of the scalar given over it with the walk's `slots`.
pub fn fixture(c: RxCtxPtr, sinks: Vec<u32>, scalar: &str, slots: Vec<Slot>) -> Fixture {
    let mut walk = u32::MAX;
    // SAFETY: the sink list holds live handles and `walk` receives the handle of the walk.
    let status = unsafe {
        rx_canonical(
            c.raw(),
            sinks.as_ptr(),
            sinks.len(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &mut walk,
        )
    };
    assert_eq!(status, 0, "{}", safe::last_error(c));
    let mut unit = Unit::from_json(&unit_json(scalar)).expect("a unit");
    unit.sinks = sinks;
    unit.walk = Some(Walk {
        access: Access::SampleLocal,
        finish: None,
        slots,
    });
    Fixture { ctx: c, walk, unit }
}
