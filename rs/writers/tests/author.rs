//! The author writer on small graphs built here: how it names the values a kernel reads more than
//! once, and that a construct without an author spelling is refused by name.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

use aether_contract::refuse::RefusalKind;
use aether_writers::author::kernel_text;
use raptor_door::decl::rx_ctx;
use raptor_door::safe;
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, CString};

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
}

/// A graph under construction in a context of its own.
struct Graph(RxCtxPtr);

impl Graph {
    /// An empty graph.
    fn new() -> Self {
        // SAFETY: the context is freed when the graph drops.
        Graph(unsafe { RxCtxPtr::new(rx_ctx_new()) })
    }

    /// A node of the class over the operands.
    fn make(&self, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
        self.make_shaped(class, dtype, &[], ops, fields)
    }

    /// A node of the class and shape over the operands.
    fn make_shaped(
        &self,
        class: &str,
        dtype: &str,
        shape: &[i64],
        ops: &[u32],
        fields: &str,
    ) -> u32 {
        let (class, dtype) = (CString::new(class).unwrap(), CString::new(dtype).unwrap());
        let mut out = u32::MAX;
        // SAFETY: the context is live and every pointer is valid for the length given beside it.
        let status = unsafe {
            rx_make(
                self.0.raw(),
                class.as_ptr(),
                dtype.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                std::ptr::null(),
                ops.as_ptr(),
                ops.len(),
                fields.as_ptr().cast(),
                fields.len(),
                &mut out,
            )
        };
        assert_eq!(status, 0, "{}", safe::last_error(self.0));
        out
    }

    /// A plane read per sample, of 64-bit floats.
    fn plane(&self, name: &str) -> u32 {
        self.make(
            "Leaf",
            "f64",
            &[],
            &format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))"),
        )
    }

    /// An operation of the kind over float operands.
    fn op(&self, kind: &str, ops: &[u32]) -> u32 {
        self.make(
            "Op",
            "f64",
            ops,
            &format!("(('kind', '{kind}'), ('literal', None))"),
        )
    }

    /// The store of a value into the written plane `y`.
    fn store(&self, value: u32) -> u32 {
        self.make(
            "Assign",
            "f64",
            &[value],
            "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: the context is live and nothing reads it afterwards.
        unsafe { rx_ctx_free(self.0.raw()) };
    }
}

/// `y = ((a * b) + (a * b)) squared`: two values each read twice.
fn squares_of_sums(names: (&str, &str)) -> (Graph, u32) {
    let g = Graph::new();
    let (a, b) = (g.plane(names.0), g.plane(names.1));
    let product = g.op("mul", &[a, b]);
    let twice = g.op("add", &[product, product]);
    let root = g.store(g.op("mul", &[twice, twice]));
    (g, root)
}

#[test]
fn a_value_read_twice_is_one_local_and_the_names_count_up_in_order() {
    let (g, root) = squares_of_sums(("a", "b"));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    let body = [
        "    aether::Real value0 = a * b;",
        "    aether::Real value1 = value0 + value0;",
        "    y = value1 * value1;",
    ];
    for line in body {
        assert!(text.contains(line), "{line}\n{text}");
    }
    assert_eq!(text, kernel_text(g.0, &[root], "k", &[]).unwrap());
}

/// The deepest nesting of parentheses on any line of `text`.
fn deepest_nesting(text: &str) -> usize {
    text.lines()
        .map(|line| {
            let mut depth = 0usize;
            let mut deepest = 0usize;
            for c in line.chars() {
                match c {
                    '(' => {
                        depth += 1;
                        deepest = deepest.max(depth);
                    }
                    ')' => depth -= 1,
                    _ => {}
                }
            }
            deepest
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn a_long_chain_of_single_use_terms_is_cut_into_locals_so_that_no_line_nests_deeply() {
    // y = (((a + b) * b + b) * b + b) ... 400 terms, every node read once: written whole it nests 800 deep, past what
    // a compiler's parser accepts.
    let g = Graph::new();
    let (a, b) = (g.plane("a"), g.plane("b"));
    let mut chain = a;
    for _ in 0..400 {
        let scaled = g.op("mul", &[chain, b]);
        chain = g.op("add", &[scaled, b]);
    }
    let root = g.store(chain);
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    assert!(deepest_nesting(&text) <= 66, "{}", deepest_nesting(&text));
    assert!(text.contains("aether::Real value1 ="), "{text}");
}

#[test]
fn a_local_never_takes_the_name_of_a_parameter() {
    let (g, root) = squares_of_sums(("value0", "b"));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    assert!(text.contains("aether::Real value1 = value0 * b;"), "{text}");
}

#[test]
fn a_construct_without_an_author_spelling_is_refused_by_the_kernel_and_the_construct() {
    let g = Graph::new();
    let root = g.store(g.op("sign", &[g.plane("a")]));
    let why = kernel_text(g.0, &[root], "k", &[]).unwrap_err();
    assert_eq!(why.kind, RefusalKind::NotWritten);
    assert!(
        why.reason.contains("kernel k") && why.reason.contains("sign"),
        "{}",
        why.reason
    );
}

#[test]
fn a_barrier_outside_a_group_is_refused_without_partial_text() {
    let g = Graph::new();
    let root = g.make("Barrier", "bool", &[], "()");
    let why = kernel_text(g.0, &[root], "k", &[]).unwrap_err();
    assert!(why.reason.contains("kernel k"), "{}", why.reason);
}

#[test]
fn a_vector_computed_by_an_operation_is_one_local_of_the_library_vector_type() {
    let g = Graph::new();
    let read = g.make_shaped(
        "Leaf",
        "f64",
        &[3],
        &[],
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))",
    );
    let gap = g.make_shaped(
        "Op",
        "f64",
        &[3],
        &[read, read],
        "(('kind', 'sub'), ('literal', None))",
    );
    let root = g.store(g.op("norm", &[gap]));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    for line in [
        "    aether::Item<aether::Real, 3> value0 = v[i].get() - v[i].get();",
        "    y = value0.norm();",
        "#include \"aether/view/Item.h\"",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
}

/// The refusal of a store of the operation `kind` over `operands` planes, of the given result shape.
fn refusal_of(kind: &str, shape: &[i64], operands: usize) -> aether_contract::refuse::Refusal {
    let g = Graph::new();
    let planes: Vec<u32> = ["a", "b"][..operands].iter().map(|n| g.plane(n)).collect();
    let value = g.make_shaped(
        "Op",
        "f64",
        shape,
        &planes,
        &format!("(('kind', '{kind}'), ('literal', None))"),
    );
    kernel_text(g.0, &[g.store(value)], "k", &[]).unwrap_err()
}

#[test]
fn a_least_squares_solve_has_no_author_spelling_and_is_refused_by_name() {
    // aether's linear algebra has no least-squares call: production lowers `lstsq` and `lstsq_info`
    // into the normal equations or a QR factor, which no author writes
    for (kind, shape, operands) in [("lstsq", &[3][..], 2), ("lstsq_info", &[][..], 1)] {
        let why = refusal_of(kind, shape, operands);
        assert_eq!(why.kind, RefusalKind::NotWritten, "{kind}");
        assert!(
            why.reason.contains("kernel k")
                && why.reason.contains(&format!("the operation {kind}")),
            "{}",
            why.reason
        );
    }
}

#[test]
fn the_eigenvalues_and_eigenvectors_read_as_a_whole_are_refused_by_name() {
    // the library's decomposition holds them in arrays read by element, so a whole read has no spelling
    for (kind, shape) in [("eigh_w", &[3][..]), ("eigh_v", &[3, 3][..])] {
        let why = refusal_of(kind, shape, 1);
        assert_eq!(why.kind, RefusalKind::NotWritten, "{kind}");
        assert!(
            why.reason
                .contains(&format!("the operation {kind} read as a whole value")),
            "{}",
            why.reason
        );
    }
}

#[test]
fn the_four_values_of_a_ray_intersection_read_as_a_whole_are_refused_by_name() {
    // the library hands them back in an array read by element, so a whole read has no spelling
    for (kind, operands) in [("ray_tri", 2), ("ray_aabb", 2), ("ray_sphere", 2)] {
        let why = refusal_of(kind, &[4], operands);
        assert_eq!(why.kind, RefusalKind::NotWritten, "{kind}");
        assert!(
            why.reason
                .contains(&format!("the operation {kind} read as a whole value")),
            "{}",
            why.reason
        );
    }
}

#[test]
fn a_qr_factor_and_its_solves_have_no_author_spelling_and_are_refused_by_name() {
    // aether's QR factorisation exists for a team of threads only, so a kernel that is written for one
    // sample has no call to name; a derivative that holds one of these operations is refused the same way
    for (kind, shape, operands) in [
        ("qr", &[3, 2][..], 1),
        ("qr_solve", &[2][..], 2),
        ("qr_gram_solve", &[2][..], 2),
        ("qr_info", &[][..], 1),
        ("lstsq_gram_solve", &[2][..], 2),
    ] {
        let why = refusal_of(kind, shape, operands);
        assert_eq!(why.kind, RefusalKind::NotWritten, "{kind}");
        assert!(
            why.reason.contains("kernel k")
                && why.reason.contains(&format!("the operation {kind}")),
            "{}",
            why.reason
        );
    }
}

#[test]
fn a_choice_between_a_vector_and_a_splat_is_written_with_the_items_factory_and_a_local() {
    let g = Graph::new();
    let read = g.make_shaped(
        "Leaf",
        "f64",
        &[3],
        &[],
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))",
    );
    let level = g.plane("a");
    let flat = g.make_shaped(
        "Op",
        "f64",
        &[3],
        &[level],
        "(('kind', 'splat'), ('literal', (3,)))",
    );
    let above = g.make(
        "Op",
        "bool",
        &[level, level],
        "(('kind', 'gt'), ('literal', None))",
    );
    let chosen = g.make_shaped("Select", "f64", &[3], &[above, read, flat], "()");
    let root = g.store(g.op("norm", &[chosen]));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    for line in [
        "    aether::Item<aether::Real, 3> value0 = aether::Item<aether::Real, 3>::filled(a);",
        "    aether::Item<aether::Real, 3> value1 = a > a ? v[i].get() : value0;",
        "    y = value1.norm();",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
}

/// `y = reduction`, the reduction over the samples of `a` keyed by `row` of a grid of `row` and a
/// four-wide `col`, with the value and the kept axes given.
fn keyed_sum_text(value_of: impl Fn(&Graph, u32) -> u32, contract: &str) -> String {
    let g = Graph::new();
    let key = g.make("Const", "i32", &[], "(('literal', 1),)");
    let count = g.make("Const", "i32", &[], "(('literal', 4),)");
    let value = value_of(&g, g.plane("a"));
    let sum = g.make(
        "ReduceSamples",
        "f64",
        &[value],
        &format!("(('op', 'sum'), ('key', #{key}), ('count', #{count}), ('contract', '{contract}'), ('kept', (('row', None),)), ('grid', (('row', None), ('col', 4))))"),
    );
    kernel_text(g.0, &[g.store(sum)], "k", &[]).unwrap()
}

#[test]
fn a_sum_over_the_samples_by_key_is_written_over_the_launch_axes_its_grid_states_and_its_kept_axes_do_not(
) {
    let text = keyed_sum_text(|_, a| a, "auto");
    for line in [
        "aether::Axis<aether::dyn> row",
        "aether::Axis<4> col",
        "    y = aether::sum(a, aether::over(col));",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
    let text = keyed_sum_text(|_, a| a, "compensated");
    assert!(
        text.contains("aether::sum(a, aether::over(col), aether::contract::compensated)"),
        "{text}"
    );
}

#[test]
fn a_keyed_sum_of_a_value_over_the_literal_count_of_the_summed_lanes_is_written_as_the_mean() {
    let text = keyed_sum_text(
        |g, a| {
            let lanes = g.make("Const", "f64", &[], "(('literal', 4.0),)");
            g.op("div", &[a, lanes])
        },
        "auto",
    );
    assert!(
        text.contains("    y = aether::mean(a, aether::over(col));"),
        "{text}"
    );
}

/// The text of a kernel that folds `a` into `bins` by the key 3 with the operation `op`, under the order.
fn fold_text(op: &str, order: &str) -> Result<String, aether_contract::refuse::Refusal> {
    let g = Graph::new();
    let key = g.make("Const", "i32", &[], "(('literal', 3),)");
    let fields = format!("(('kind', 'update'), ('role', 'plane_out'), ('name', 'bins'), ('op', '{op}'), ('conflict', 'unique'), ('summation', 'auto'), ('order', '{order}'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))");
    let fold = g.make("Update", "f64", &[g.plane("a"), key], &fields);
    kernel_text(g.0, &[fold], "k", &[])
}

#[test]
fn an_update_that_folds_a_minimum_or_a_maximum_in_sample_order_is_written_as_the_ordered_scatter_fold(
) {
    for op in ["min", "max"] {
        let text = fold_text(op, "sample").unwrap();
        let line = format!("aether::scatter(bins, aether::contract::ordered)[3].{op}(a);");
        assert!(text.contains(&line), "{line}\n{text}");
    }
}

#[test]
fn an_update_that_folds_a_minimum_in_no_order_keeps_the_atomic_spelling() {
    let text = fold_text("min", "any").unwrap();
    assert!(text.contains("aether::accum::atomic::minAt("), "{text}");
}

impl Graph {
    /// An operation of the kind and type over operands, with its literal text.
    fn typed_op(&self, (kind, dtype): (&str, &str), ops: &[u32], literal: &str) -> u32 {
        self.make(
            "Op",
            dtype,
            ops,
            &format!("(('kind', '{kind}'), ('literal', {literal}))"),
        )
    }

    /// A number of the type.
    fn number(&self, dtype: &str, literal: &str) -> u32 {
        self.make("Const", dtype, &[], &format!("(('literal', {literal}),)"))
    }

    /// The lookup plane `table` read at the whole index under the edge rule.
    fn table_read(&self, table: u32, index: u32, edge: &str) -> u32 {
        self.make(
            "At",
            "f64",
            &[table, index],
            &format!("(('kind', 'at'), ('literal', None), ('edge', '{edge}'))"),
        )
    }

    /// The lookup plane `table`, a one-axis table of reals.
    fn table(&self) -> u32 {
        self.make(
            "Leaf",
            "f64",
            &[],
            "(('kind', 'table_read'), ('role', 'lookup'), ('name', 'table'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))",
        )
    }

    /// The interpolation of `table` at the plane `x`, written as the reads and weights the IR core
    /// expands a linear sample to; `swapped` weighs the two reads the wrong way round.
    fn linear_expansion(&self, edge: &str, swapped: bool) -> u32 {
        let (table, x) = (self.table(), self.plane("x"));
        let floor = self.op("floor", &[x]);
        let low = self.typed_op(("cast", "i32"), &[floor], "'i32'");
        let high = self.typed_op(("add", "i32"), &[low, self.number("i32", "1")], "None");
        let fraction = self.op("sub", &[x, floor]);
        let complement = self.op("sub", &[self.number("f64", "1.0"), fraction]);
        let (first, second) = if swapped {
            (fraction, complement)
        } else {
            (complement, fraction)
        };
        let from_low = self.op("mul", &[first, self.table_read(table, low, edge)]);
        let from_high = self.op("mul", &[second, self.table_read(table, high, edge)]);
        self.op("add", &[from_low, from_high])
    }
}

#[test]
fn the_reads_and_weights_of_a_linear_sample_are_written_as_the_sample_member() {
    let g = Graph::new();
    let root = g.store(g.linear_expansion("wrap", false));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    assert!(
        text.contains("y = table.sample(x, aether::filter::linear, aether::edge::wrap);"),
        "{text}"
    );
}

#[test]
fn a_weighting_that_is_not_the_expansion_is_not_taken_for_a_sample() {
    let g = Graph::new();
    let root = g.store(g.linear_expansion("clamp", true));
    // not the expansion: it is written as the reads and the arithmetic it is, the whole index included
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    assert!(!text.contains(".sample("), "{text}");
    assert!(
        text.contains("aether::Int(value0)") && text.contains("table.at(value2 + 1,"),
        "{text}"
    );
}

#[test]
fn the_element_at_the_rounded_coordinate_is_written_as_the_nearest_sample() {
    let g = Graph::new();
    let (table, x) = (g.table(), g.plane("x"));
    let shifted = g.op("add", &[x, g.number("f64", "0.5")]);
    let whole = g.typed_op(("cast", "i32"), &[g.op("floor", &[shifted])], "'i32'");
    let root = g.store(g.table_read(table, whole, "zero"));
    let text = kernel_text(g.0, &[root], "k", &[]).unwrap();
    assert!(
        text.contains("y = table.sample(x, aether::filter::nearest, aether::edge::zero);"),
        "{text}"
    );
}

/// The text of a kernel that adds `a` into `total` under the compensated summation, commits a zero into `correction`, and writes
/// the plane `total_c` by a plain add; `stated` are the correction planes it declares.
fn compensated_text(
    correction: &str,
    stated: &[(String, String)],
) -> Result<String, aether_contract::refuse::Refusal> {
    let g = Graph::new();
    let key = g.make("Const", "i32", &[], "(('literal', 3),)");
    let zero = g.make("Const", "f64", &[], "(('literal', 0.0),)");
    let add = |plane: &str, value: u32, summation: &str| {
        let fields = format!("(('kind', 'update'), ('role', 'plane_out'), ('name', '{plane}'), ('op', 'add'), ('conflict', 'unique'), ('summation', '{summation}'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))");
        g.make("Update", "f64", &[value, key], &fields)
    };
    let roots = [
        add("total", g.plane("a"), "compensated"),
        add(correction, zero, "auto"),
        add("total_c", g.plane("a"), "auto"),
    ];
    kernel_text(g.0, &roots, "k", stated)
}

#[test]
fn the_commit_to_a_declared_correction_plane_is_left_out_whatever_the_plane_is_called() {
    let stated = [("rounding".to_string(), "total".to_string())];
    let text = compensated_text("rounding", &stated).unwrap();
    assert!(text.contains("aether::scatter(total)[3] += a;"), "{text}");
    assert!(!text.contains("rounding"), "{text}");
    // a plane that ends like the old correction names is written like any other plane
    assert!(text.contains("total_c"), "{text}");
}

#[test]
fn a_compensated_add_whose_correction_plane_is_not_declared_is_refused_by_name() {
    let why = compensated_text("total_c", &[]).unwrap_err();
    assert!(why.reason.contains("total"), "{}", why.reason);
    assert!(why.reason.contains("correction plane"), "{}", why.reason);
}

/// The text of a kernel whose one sink is the `op` over every sample of `a` stored to the cell `y`, under `contract`.
fn sample_sum_text(op: &str, contract: &str) -> Result<String, aether_contract::refuse::Refusal> {
    let g = Graph::new();
    let fields = format!("(('kind', 'sample_sum'), ('role', 'plane_out'), ('name', 'y'), ('op', '{op}'), ('cell', 'y'), ('columns', 1), ('contract', '{contract}'))");
    let sink = g.make("SampleSum", "f64", &[g.plane("a")], &fields);
    kernel_text(g.0, &[sink], "k", &[])
}

#[test]
fn a_sum_of_every_sample_stored_to_a_cell_is_written_with_the_contract_it_states() {
    let wanted = [
        ("auto", "    y = aether::sum(a);"),
        (
            "ordered",
            "    y = aether::sum(a, aether::contract::ordered);",
        ),
        (
            "compensated",
            "    y = aether::sum(a, aether::contract::compensated);",
        ),
    ];
    for (contract, line) in wanted {
        let text = sample_sum_text("sum", contract).unwrap();
        assert!(text.contains(line), "{contract}: {line}\n{text}");
    }
}

#[test]
fn a_minimum_or_maximum_of_every_sample_stating_a_contract_has_no_spelling_and_is_refused() {
    for op in ["min", "max"] {
        let text = sample_sum_text(op, "auto").unwrap();
        assert!(
            text.contains(&format!("    y = aether::{op}(a);")),
            "{text}"
        );
        let refused = sample_sum_text(op, "ordered").unwrap_err();
        assert!(
            refused.reason.contains(&format!(
                "the sample sum with the operation {op} under ordered"
            )),
            "{refused:?}"
        );
    }
}
