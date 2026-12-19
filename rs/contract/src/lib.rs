//! What a unit is, stated once for the writers that read it and the lowering that writes it: the typed unit record and its
//! wire form (`types`, `wire`, `json`), the refusals every writer answers with (`refuse`), the names a unit's slots and
//! planes are bound under (`names`), what a writer states back about a unit it rendered (`answer`) and what a wing states
//! about itself (`wing`). The crate holds no implementation of a writer and no foreign function.
#![deny(missing_docs)]
#![deny(clippy::missing_docs_in_private_items)]
#![deny(clippy::pedantic)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod answer;
pub mod json;
pub mod names;
pub mod refuse;
pub mod types;
pub mod wing;
pub mod wire;
