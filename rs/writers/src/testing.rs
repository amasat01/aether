//! Fixtures the tests of the writer core and of every wing share; built for the core's own tests and, through the `testing`
//! feature, for a wing's.
use aether_contract::types::{Active, MapBits, MapFault};

/// A caller's sample set over the map `lk_map` of `bits`-bit words in groups of `group`, range-checked
/// into the fault plane `lk_fault` under map slot 5.
pub fn checked_set(bits: MapBits, group: i64) -> Active {
    Active {
        map_binding: Some("lk_map".into()),
        count_binding: "lk_count".into(),
        group,
        map_bits: bits,
        samples: true,
        fault: Some(MapFault {
            binding: "lk_fault".into(),
            map_slot: 5,
        }),
    }
}
