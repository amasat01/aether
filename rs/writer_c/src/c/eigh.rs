//! The symmetric eigenproblem (`eigh`) as C text: the eigenvalues, eigenvectors and status of the symmetric part of a matrix by cyclic
//! Jacobi, in the order of operations of the numerics library's `eigh`.
//!
//! The rotations run in a fixed order for a fixed number of sweeps with no early exit, so the control flow does not depend on the data.
//! The eigenvalues come back ascending, every eigenvector is signed so that its largest component is positive, and `info` is a bit
//! mask: 1 when the off-diagonal part is still above the tolerance, 2 when two neighbouring eigenvalues are too close to tell their
//! vectors apart. A factor is held in arrays named by the node's stem: `_w`, `_v` (row-major, column `j` the vector of `_w[j]`) and
//! `_info`.
use super::{Place, Value, Writer};
use aether_contract::refuse::{nib, Refusal};
use aether_writers::kind::OpKind;

/// Whether `kind` is one this module writes.
pub(super) fn writes(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Eigh | OpKind::EighW | OpKind::EighV | OpKind::EighInfo
    )
}

/// The Jacobi sweeps run for dimension `n`, as the library's `eighSweeps` counts them.
fn sweeps(n: i64) -> i64 {
    match n {
        ..=2 => 2,
        3..=4 => 6,
        5..=8 => 8,
        9..=16 => 12,
        _ => 15,
    }
}

/// The decomposition of the symmetric part of `@S@_src` (`@N@ x @N@`, at least 2 x 2) into `@S@_w`, `@S@_v` and `@S@_info`.
const JACOBI: &str = "hawk_real_t @S@_s[@CELLS@];
hawk_real_t @S@_v[@CELLS@];
hawk_real_t @S@_w[@N@];
int32_t @S@_info = 0;
hawk_real_t @S@_fro2 = ((hawk_real_t)0.0);
for (int64_t @S@_t = 0; @S@_t < @CELLS@; @S@_t++) {
    @S@_v[@S@_t] = ((hawk_real_t)0.0);
}
for (int64_t @S@_i = 0; @S@_i < @N@; @S@_i++) {
    @S@_w[@S@_i] = ((hawk_real_t)0.0);
    for (int64_t @S@_j = 0; @S@_j < @N@; @S@_j++) {
        @S@_s[@S@_i * @N@ + @S@_j] = (@S@_j >= @S@_i) ? ((((hawk_real_t)0.5) * @S@_src[@S@_i * @N@ + @S@_j]) + (((hawk_real_t)0.5) * @S@_src[@S@_j * @N@ + @S@_i])) : @S@_s[@S@_j * @N@ + @S@_i];
        @S@_fro2 += @S@_s[@S@_i * @N@ + @S@_j] * @S@_s[@S@_i * @N@ + @S@_j];
    }
    @S@_v[@S@_i * @N@ + @S@_i] = ((hawk_real_t)1.0);
}
for (int64_t @S@_sweep = 0; @S@_sweep < @SWEEPS@; @S@_sweep++) {
    for (int64_t @S@_p = 0; (@S@_p + 1) < @N@; @S@_p++) {
        for (int64_t @S@_q = @S@_p + 1; @S@_q < @N@; @S@_q++) {
            const hawk_real_t @S@_app = @S@_s[@S@_p * @N@ + @S@_p];
            const hawk_real_t @S@_aqq = @S@_s[@S@_q * @N@ + @S@_q];
            const hawk_real_t @S@_apq = @S@_s[@S@_p * @N@ + @S@_q];
            if (!(@FABS@(@S@_apq) <= (@EPS@ * @SQRT@(@FABS@(@S@_app * @S@_aqq))))) {
                const hawk_real_t @S@_theta = (@S@_aqq - @S@_app) / (((hawk_real_t)2.0) * @S@_apq);
                const hawk_real_t @S@_sg = (@S@_theta < ((hawk_real_t)0.0)) ? ((hawk_real_t)-1.0) : ((hawk_real_t)1.0);
                const hawk_real_t @S@_tan = @S@_sg / (@FABS@(@S@_theta) + @SQRT@((@S@_theta * @S@_theta) + ((hawk_real_t)1.0)));
                const hawk_real_t @S@_cos = ((hawk_real_t)1.0) / @SQRT@((@S@_tan * @S@_tan) + ((hawk_real_t)1.0));
                const hawk_real_t @S@_sin = @S@_tan * @S@_cos;
                @S@_s[@S@_p * @N@ + @S@_p] = @S@_app - (@S@_tan * @S@_apq);
                @S@_s[@S@_q * @N@ + @S@_q] = @S@_aqq + (@S@_tan * @S@_apq);
                @S@_s[@S@_p * @N@ + @S@_q] = ((hawk_real_t)0.0);
                @S@_s[@S@_q * @N@ + @S@_p] = ((hawk_real_t)0.0);
                for (int64_t @S@_k = 0; @S@_k < @N@; @S@_k++) {
                    if (@S@_k != @S@_p && @S@_k != @S@_q) {
                        const hawk_real_t @S@_akp = @S@_s[@S@_k * @N@ + @S@_p];
                        const hawk_real_t @S@_akq = @S@_s[@S@_k * @N@ + @S@_q];
                        const hawk_real_t @S@_np = (@S@_cos * @S@_akp) - (@S@_sin * @S@_akq);
                        const hawk_real_t @S@_nq = (@S@_sin * @S@_akp) + (@S@_cos * @S@_akq);
                        @S@_s[@S@_k * @N@ + @S@_p] = @S@_np;
                        @S@_s[@S@_p * @N@ + @S@_k] = @S@_np;
                        @S@_s[@S@_k * @N@ + @S@_q] = @S@_nq;
                        @S@_s[@S@_q * @N@ + @S@_k] = @S@_nq;
                    }
                    const hawk_real_t @S@_vp = @S@_v[@S@_k * @N@ + @S@_p];
                    const hawk_real_t @S@_vq = @S@_v[@S@_k * @N@ + @S@_q];
                    @S@_v[@S@_k * @N@ + @S@_p] = (@S@_cos * @S@_vp) - (@S@_sin * @S@_vq);
                    @S@_v[@S@_k * @N@ + @S@_q] = (@S@_sin * @S@_vp) + (@S@_cos * @S@_vq);
                }
            }
        }
    }
}
hawk_real_t @S@_off2 = ((hawk_real_t)0.0);
for (int64_t @S@_i = 0; @S@_i < @N@; @S@_i++) {
    @S@_w[@S@_i] = @S@_s[@S@_i * @N@ + @S@_i];
    for (int64_t @S@_j = 0; @S@_j < @N@; @S@_j++) {
        if (@S@_j != @S@_i) {
            @S@_off2 += @S@_s[@S@_i * @N@ + @S@_j] * @S@_s[@S@_i * @N@ + @S@_j];
        }
    }
}
const hawk_real_t @S@_tol = ((hawk_real_t)@N@) * @EPS@;
if (!(@S@_off2 <= ((@S@_tol * @S@_tol) * @S@_fro2))) {
    @S@_info |= 1;
}
for (int64_t @S@_i = 0; (@S@_i + 1) < @N@; @S@_i++) {
    int64_t @S@_m = @S@_i;
    for (int64_t @S@_j = @S@_i + 1; @S@_j < @N@; @S@_j++) {
        if (@S@_w[@S@_j] < @S@_w[@S@_m]) {
            @S@_m = @S@_j;
        }
    }
    if (@S@_m != @S@_i) {
        const hawk_real_t @S@_tw = @S@_w[@S@_i];
        @S@_w[@S@_i] = @S@_w[@S@_m];
        @S@_w[@S@_m] = @S@_tw;
        for (int64_t @S@_k = 0; @S@_k < @N@; @S@_k++) {
            const hawk_real_t @S@_tv = @S@_v[@S@_k * @N@ + @S@_i];
            @S@_v[@S@_k * @N@ + @S@_i] = @S@_v[@S@_k * @N@ + @S@_m];
            @S@_v[@S@_k * @N@ + @S@_m] = @S@_tv;
        }
    }
}
for (int64_t @S@_j = 0; @S@_j < @N@; @S@_j++) {
    int64_t @S@_big = 0;
    for (int64_t @S@_k = 1; @S@_k < @N@; @S@_k++) {
        if (@FABS@(@S@_v[@S@_k * @N@ + @S@_j]) > @FABS@(@S@_v[@S@_big * @N@ + @S@_j])) {
            @S@_big = @S@_k;
        }
    }
    if (@S@_v[@S@_big * @N@ + @S@_j] < ((hawk_real_t)0.0)) {
        for (int64_t @S@_k = 0; @S@_k < @N@; @S@_k++) {
            @S@_v[@S@_k * @N@ + @S@_j] = -@S@_v[@S@_k * @N@ + @S@_j];
        }
    }
}
const hawk_real_t @S@_gap = @S@_tol * @SQRT@(@S@_fro2);
for (int64_t @S@_i = 0; (@S@_i + 1) < @N@; @S@_i++) {
    if (!((@S@_w[@S@_i + 1] - @S@_w[@S@_i]) > @S@_gap)) {
        @S@_info |= 2;
    }
}";

/// The decomposition of a 1 x 1 matrix: its one value and the vector one.
const SCALAR: &str = "hawk_real_t @S@_w[1];
hawk_real_t @S@_v[1];
int32_t @S@_info = 0;
@S@_w[0] = @S@_src[0];
@S@_v[0] = ((hawk_real_t)1.0);";

impl Writer {
    /// A node of one of the kinds `writes` names, over the values `args` whose shapes are `shapes`.
    pub(super) fn eigh_op(
        &mut self,
        kind: OpKind,
        args: &[&Value],
        shapes: &[Vec<i64>],
        place: &Place,
    ) -> Result<Value, Refusal> {
        let ([operand], Some(n)) = (args, shapes.first().and_then(|s| s.first())) else {
            return Err(nib(
                "an eigendecomposition of other than one matrix or factor",
            ));
        };
        let stem = place.stem.as_str();
        let base = operand.parts[0].as_str();
        let whole = |count: i64, field: &str| Value {
            parts: (0..count).map(|t| format!("{base}_{field}[{t}]")).collect(),
            truth: false,
            integer: None,
        };
        match kind {
            OpKind::EighW => return Ok(whole(*n, "w")),
            OpKind::EighV => return Ok(whole(n * n, "v")),
            OpKind::EighInfo => {
                let name = self.local(
                    format!("{stem}_0"),
                    &format!("((hawk_real_t){base}_info)"),
                    false,
                );
                return Ok(Value {
                    parts: vec![name],
                    truth: false,
                    integer: None,
                });
            }
            _ => {}
        }
        let (fabs, sqrt) = (self.call("fabs"), self.call("sqrt"));
        let epsilon = if self.single {
            "((hawk_real_t)1.1920928955078125e-07)"
        } else {
            "((hawk_real_t)2.220446049250313e-16)"
        };
        let (ns, cells, rounds) = (n.to_string(), (n * n).to_string(), sweeps(*n).to_string());
        let names = [
            ("S", stem),
            ("N", ns.as_str()),
            ("CELLS", cells.as_str()),
            ("SWEEPS", rounds.as_str()),
            ("FABS", fabs.as_str()),
            ("SQRT", sqrt.as_str()),
            ("EPS", epsilon),
        ];
        let template = if *n == 1 { SCALAR } else { JACOBI };
        let text = names
            .iter()
            .fold(template.to_string(), |text, (name, with)| {
                text.replace(&format!("@{name}@"), with)
            });
        let mut code = vec![format!("hawk_real_t {stem}_src[{cells}];")];
        code.extend(
            operand
                .parts
                .iter()
                .enumerate()
                .map(|(t, part)| format!("{stem}_src[{t}] = {part};")),
        );
        code.extend(text.lines().map(str::to_string));
        self.counts[2] += n * n * n * sweeps(*n);
        self.body_extend(code);
        Ok(Value {
            parts: vec![stem.to_string()],
            truth: false,
            integer: None,
        })
    }
}
