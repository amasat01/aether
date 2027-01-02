//! The factor kinds of the C text beyond `lu`, `chol` and their plain solves: the Cholesky factor taken from a given triangle, the
//! solve against an LU factor's transpose and the two triangular solves against a Cholesky factor.
//!
//! Each is the order of operations of the numerics library's routine of the same name (`choleskyFrom`, `luSolveT`, `triLower`,
//! `triUpperT`): every row is a forward-ordered dot product subtracted from the right-hand side and divided by the diagonal.
use super::{Place, Value, Writer};
use aether_contract::refuse::{nib, Refusal};
use aether_writers::kind::OpKind;

/// Whether `kind` is one this module writes.
pub(super) fn writes(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::CholFrom | OpKind::LuSolveT | OpKind::TriLower | OpKind::TriUpperT
    )
}

/// The factor taken from the triangle `src` (`n * n` reals, row-major): `l` keeps `src` on and below the diagonal and `info` is the
/// first column, 1-based, whose diagonal entry is not positive and finite; a failed factor is all zeros.
const FROM_TRIANGLE: &str = "hawk_real_t @S@_src[@CELLS@];
hawk_real_t @S@_l[@CELLS@];
int32_t @S@_info = 0;
for (int64_t @S@_j = 0; @S@_j < @N@; @S@_j++) {
    const hawk_real_t @S@_d = @S@_src[@S@_j * @N@ + @S@_j];
    if (@S@_info == 0 && !((@S@_d > ((hawk_real_t)0.0)) && isfinite(@S@_d))) {
        @S@_info = (int32_t)(@S@_j + 1);
    }
}
for (int64_t @S@_i = 0; @S@_i < @N@; @S@_i++) {
    for (int64_t @S@_j = 0; @S@_j < @N@; @S@_j++) {
        @S@_l[@S@_i * @N@ + @S@_j] = ((@S@_info == 0) && (@S@_j <= @S@_i)) ? @S@_src[@S@_i * @N@ + @S@_j] : ((hawk_real_t)0.0);
    }
}";

/// The forward substitution over the rows of column `c` of `@X@`: each row's dot product of the factor's row with the rows before it
/// is subtracted from it, and it is divided by the diagonal.
const FORWARD_ROWS: &str = "for (int64_t @S@_i = 0; @S@_i < @N@; @S@_i++) {
    hawk_real_t @S@_s = @X@[@S@_i * @K@ + @S@_c];
    for (int64_t @S@_j = 0; @S@_j < @S@_i; @S@_j++) {
        @S@_s -= @FORWARD@ * @X@[@S@_j * @K@ + @S@_c];
    }
    @X@[@S@_i * @K@ + @S@_c] = @S@_s / @DIAGONAL@;
}
";

/// The backward substitution over the rows of column `c` of `@X@`, last row first; `@DIVIDE@` is the division by the diagonal, empty
/// where the diagonal is one.
const BACKWARD_ROWS: &str = "for (int64_t @S@_r = 0; @S@_r < @N@; @S@_r++) {
    const int64_t @S@_i = @N@ - 1 - @S@_r;
    hawk_real_t @S@_s = @X@[@S@_i * @K@ + @S@_c];
    for (int64_t @S@_j = @S@_i + 1; @S@_j < @N@; @S@_j++) {
        @S@_s -= @BACKWARD@ * @X@[@S@_j * @K@ + @S@_c];
    }
    @X@[@S@_i * @K@ + @S@_c] = @S@_s@DIVIDE@;
}
";

/// The row exchanges of an LU factor undone on column `c` of `@X@`, last exchange first.
const UNDO_EXCHANGES: &str = "for (int64_t @S@_r = 0; @S@_r < @N@; @S@_r++) {
    const int64_t @S@_q = @N@ - 1 - @S@_r;
    const int64_t @S@_p = (int64_t)@BASE@_piv[@S@_q];
    if (@S@_p != @S@_q && @S@_p < @N@) {
        const hawk_real_t @S@_t = @X@[@S@_q * @K@ + @S@_c];
        @X@[@S@_q * @K@ + @S@_c] = @X@[@S@_p * @K@ + @S@_c];
        @X@[@S@_p * @K@ + @S@_c] = @S@_t;
    }
}
";

/// `template` with each `@NAME@` of `names` replaced by its text.
fn fill(template: &str, names: &[(&str, &str)]) -> String {
    names
        .iter()
        .fold(template.to_string(), |text, (name, with)| {
            text.replace(&format!("@{name}@"), with)
        })
}

/// The lines of `text`.
fn lines_of(text: &str) -> Vec<String> {
    text.lines().map(str::to_string).collect()
}

impl Writer {
    /// A node of one of the kinds `writes` names, over the values `args` whose shapes are `shapes`.
    pub(super) fn factor_more(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        shapes: &[Vec<i64>],
        place: &Place,
    ) -> Result<Value, Refusal> {
        if kind == OpKind::CholFrom {
            return self.cholesky_from(args, shapes, place);
        }
        let ([factor, rhs], Some(shape)) = (args, shapes.get(1)) else {
            return Err(nib("a solve of other than a factor and a right-hand side"));
        };
        let div = "div is defined on part of the reals; its operand is not proven in the domain";
        self.domain
            .push((place.site, "div", false, div.to_string()));
        let stem = place.stem.as_str();
        let (n, k) = (shape[0], shape.get(1).copied().unwrap_or(1));
        let (base, x) = (factor.parts[0].as_str(), format!("{stem}_x"));
        let (lower, upper) = (format!("{base}_l"), format!("{base}_a"));
        let (ns, ks) = (n.to_string(), k.to_string());
        let standard = [
            ("S", stem),
            ("N", ns.as_str()),
            ("K", ks.as_str()),
            ("X", x.as_str()),
            ("BASE", base),
        ];
        let step = |template: &str, extra: &[(&str, &str)]| {
            fill(template, &[&standard[..], extra].concat())
        };
        let at = |matrix: &str, row: &str, column: &str| {
            format!("{matrix}[{stem}_{row} * {n} + {stem}_{column}]")
        };
        let mut column = String::new();
        match kind {
            OpKind::TriLower => {
                column += &step(
                    FORWARD_ROWS,
                    &[
                        ("FORWARD", &at(&lower, "i", "j")),
                        ("DIAGONAL", &at(&lower, "i", "i")),
                    ],
                )
            }
            OpKind::TriUpperT => {
                let divide = format!(" / {}", at(&lower, "i", "i"));
                column += &step(
                    BACKWARD_ROWS,
                    &[("BACKWARD", &at(&lower, "j", "i")), ("DIVIDE", &divide)],
                );
            }
            _ => {
                column += &step(
                    FORWARD_ROWS,
                    &[
                        ("FORWARD", &at(&upper, "j", "i")),
                        ("DIAGONAL", &at(&upper, "i", "i")),
                    ],
                );
                column += &step(
                    BACKWARD_ROWS,
                    &[("BACKWARD", &at(&upper, "j", "i")), ("DIVIDE", "")],
                );
                column += &step(UNDO_EXCHANGES, &[]);
            }
        }
        let mut code = vec![format!("hawk_real_t {x}[{}];", n * k)];
        code.extend(
            rhs.parts
                .iter()
                .enumerate()
                .map(|(t, part)| format!("{x}[{t}] = {part};")),
        );
        // only the LU factor carries a status: a failed one solves to zeros, a triangle is solved as it stands
        let guard = (kind == OpKind::LuSolveT).then(|| format!("{base}_info == 0"));
        if let Some(guard) = &guard {
            code.push(format!("if ({guard}) {{"));
        }
        code.push(format!(
            "for (int64_t {stem}_c = 0; {stem}_c < {k}; {stem}_c++) {{"
        ));
        code.extend(lines_of(&column));
        code.push("}".to_string());
        if guard.is_some() {
            code.extend([
                "} else {".to_string(),
                format!(
                    "for (int64_t {stem}_t = 0; {stem}_t < {}; {stem}_t++) {{",
                    n * k
                ),
                format!("{x}[{stem}_t] = ((hawk_real_t)0.0);"),
                "}".to_string(),
                "}".to_string(),
            ]);
        }
        self.counts[2] += n * n * k;
        self.body_extend(code);
        Ok(Value {
            parts: (0..n * k).map(|t| format!("{x}[{t}]")).collect(),
            truth: false,
            integer: None,
        })
    }

    /// The Cholesky factor of a given triangle: arrays named by the node's stem, as `chol` leaves its factor.
    fn cholesky_from(
        &mut self,
        args: &[&Value],
        shapes: &[Vec<i64>],
        place: &Place,
    ) -> Result<Value, Refusal> {
        let ([triangle], Some(n)) = (args, shapes.first().and_then(|s| s.first())) else {
            return Err(nib("a factor of other than one triangle"));
        };
        let stem = place.stem.as_str();
        let (ns, cells) = (n.to_string(), (n * n).to_string());
        let mut code = lines_of(&fill(
            FROM_TRIANGLE,
            &[("S", stem), ("N", &ns), ("CELLS", &cells)],
        ));
        code.splice(
            3..3,
            triangle
                .parts
                .iter()
                .enumerate()
                .map(|(t, part)| format!("{stem}_src[{t}] = {part};")),
        );
        self.counts[2] += n * n;
        self.body_extend(code);
        Ok(Value {
            parts: vec![stem.to_string()],
            truth: false,
            integer: None,
        })
    }
}
