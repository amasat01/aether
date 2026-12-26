//! The reader of an operation node's kind: the `kind` text of the node, read into `OpKind`. A text
//! that names no kind is refused as a fault, naming the text.
use crate::ir::refused;
use crate::kind::OpKind;
use aether_contract::refuse::{fault, Refusal};
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;

impl OpKind {
    /// The kind of an operation node, read from its `kind` text. A node whose text names no kind
    /// is a fault naming the text.
    pub fn of(ctx: RxCtxPtr, node: u32) -> Result<OpKind, Refusal> {
        let text = safe::text_field(ctx, node, "kind").map_err(refused)?;
        OpKind::parse(&text)
            .ok_or_else(|| fault(format!("node {node} has the unknown op kind {text}")))
    }

    /// The kind of a node that may be of another class: none for a node that is not an operation.
    pub fn of_op(ctx: RxCtxPtr, node: u32) -> Result<Option<OpKind>, Refusal> {
        safe::class_is(ctx, node, "Op")
            .map_err(refused)?
            .then(|| OpKind::of(ctx, node))
            .transpose()
    }
}
