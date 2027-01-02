//! The row fold of a unit that asks for the position of a minimum or maximum (`argmin`, `argmax`), as C text.
//!
//! Every column folds pairs (value, lane) through the same pairwise tree as the row sum: a NaN never wins, equal values go to the lower
//! lane, and a column with no winner has the lane `n_samples`. Each column stores its row winner's value in its plane and the lane in
//! its companion plane, which is the layout of the host build's row cells.
use aether_writers::unit::sums::is_position;

/// Whether the columns of operations `ops` can share a unit: all one operation, or, when any asks for a position, all minima, maxima
/// and positions, at most 64 of them (a sum has no lane to carry).
pub(super) fn compatible(ops: &[&str]) -> bool {
    if ops.iter().any(|op| is_position(op)) {
        // the directions of the columns are the bits of one 64-bit word
        ops.len() <= 64
            && ops
                .iter()
                .all(|op| matches!(op.trim_start_matches("arg"), "min" | "max"))
    } else {
        ops.windows(2).all(|pair| pair[0] == pair[1])
    }
}

/// The opening lines, closing lines and helpers of the sample loop of a unit with columns `ops` (each `min`, `max`, `argmin` or
/// `argmax`) whose value planes are `planes` and lane planes `lanes`, in column order.
pub(super) fn pair_loop(ops: &[&str], planes: &[&str], lanes: &[&str]) -> (String, String, String) {
    let width = ops.len();
    // the unit's columns are few and the audit allows no brace initialiser, so the directions are the bits of one word
    let maxima: u64 = ops
        .iter()
        .enumerate()
        .map(|(k, op)| u64::from(op.ends_with("max")) << k)
        .sum();
    let stores: Vec<String> = planes
        .iter()
        .zip(lanes)
        .enumerate()
        .flat_map(|(k, (plane, lane))| {
            [
                format!("                    args->{plane}[i >> 5] = hawk_ss_rows[{k}];"),
                format!("                    args->{lane}[i >> 5] = hawk_ss_lane[{k}];"),
            ]
        })
        .collect();
    let open = format!(
        "        const int64_t hawk_lo = ((base + 31) / 32) * 32;
        int64_t hawk_hi = ((base + count + 31) / 32) * 32;
        /* bit k is set when column k wins by being larger */
        const uint64_t hawk_ss_max = (uint64_t){maxima}u;
        hawk_real_t hawk_ss_rows[32 * {width}];
        hawk_real_t hawk_ss_lane[32 * {width}];
        int hawk_slot;
        if (hawk_hi > n_samples) {{
            hawk_hi = n_samples;
        }}
        /* a slot that holds no sample is a NaN, which never wins */
        for (hawk_slot = 0; hawk_slot < (32 * {width}); hawk_slot++) {{
            hawk_ss_rows[hawk_slot] = (hawk_real_t)NAN;
        }}
        for (i = hawk_lo; i < hawk_hi; i++) {{
            hawk_real_t* const hawk_ss = hawk_ss_rows + ((i & 31) * {width});"
    );
    let close = format!(
        "            if (((i & 31) == 31) || ((i + 1) == hawk_hi)) {{
                int hawk_off;
                int hawk_l;
                int hawk_k;
                for (hawk_l = 0; hawk_l < 32; hawk_l++) {{
                    for (hawk_k = 0; hawk_k < {width}; hawk_k++) {{
                        const hawk_real_t hawk_v = hawk_ss_rows[(hawk_l * {width}) + hawk_k];
                        hawk_ss_lane[(hawk_l * {width}) + hawk_k] =
                            (hawk_v != hawk_v) ? (hawk_real_t)n_samples : (hawk_real_t)((i - (i & 31)) + hawk_l);
                    }}
                }}
                for (hawk_off = 16; hawk_off >= 1; hawk_off >>= 1) {{
                    for (hawk_l = 0; hawk_l < hawk_off; hawk_l++) {{
                        for (hawk_k = 0; hawk_k < {width}; hawk_k++) {{
                            hawk_real_t* const hawk_a = &hawk_ss_rows[(hawk_l * {width}) + hawk_k];
                            hawk_real_t* const hawk_al = &hawk_ss_lane[(hawk_l * {width}) + hawk_k];
                            const hawk_real_t hawk_b = hawk_ss_rows[((hawk_l + hawk_off) * {width}) + hawk_k];
                            const hawk_real_t hawk_bl = hawk_ss_lane[((hawk_l + hawk_off) * {width}) + hawk_k];
                            const int hawk_beats = ((hawk_ss_max >> hawk_k) & 1u) ? (hawk_b > *hawk_a) : (hawk_b < *hawk_a);
                            const int hawk_take = (*hawk_a != *hawk_a)
                                ? (hawk_b == hawk_b)
                                : ((hawk_b == hawk_b) && (hawk_beats || ((hawk_b == *hawk_a) && (hawk_bl < *hawk_al))));
                            if (hawk_take) {{
                                *hawk_a = hawk_b;
                                *hawk_al = hawk_bl;
                            }}
                        }}
                    }}
                }}
{}
                for (hawk_slot = 0; hawk_slot < (32 * {width}); hawk_slot++) {{
                    hawk_ss_rows[hawk_slot] = (hawk_real_t)NAN;
                }}
            }}
        }}",
        stores.join("\n")
    );
    (open, close, String::new())
}
