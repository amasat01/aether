"""The factorisation kernels (the library's LU and Cholesky factors, their solves, the determinant and
the stored triangle), raised by the driver, against hawk. For each kernel: a hawk-authored twin and the
digest of both, and the built unit on random inputs against a NumPy reference stated here (the oracle:
NumPy's solve, det and cholesky)."""
import pathlib

import numpy as np

import hawk
from hawk import Matrix, Mutable, Param, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
import hawk.math as m

import ulp

out = pathlib.Path(__file__).parent / "out" / "factors_driver"
RNG = np.random.default_rng(20261209)
SIZE = 512


ORDERS = (2, 3, 4)


def lu_twin(n: int):
    """The hawk kernel of the LU solves and the determinant of an n x n matrix."""
    @hawk.kernel
    def luSolves(a: Matrix[n, n], b: Vector[n], c: Matrix[n, 2], x: Mutable[Vector[n]], xs: Mutable[Matrix[n, 2]],
                 det: Mutable[Scalar]):
        factor, _ = m.lu(a)
        x = m.lu_solve(factor, b)
        xs = m.lu_solve(factor, c)
        det = m.det(a)
    return luSolves


def cholesky_twin(n: int):
    """The hawk kernel of the Cholesky solve and the stored triangle of an n x n matrix."""
    @hawk.kernel
    def choleskySolves(a: Matrix[n, n], b: Vector[n], x: Mutable[Vector[n]], lower: Mutable[Matrix[n, n]]):
        factor, _ = m.cholesky(a)
        x = m.cho_solve(factor, b)
        lower = factor
    return choleskySolves


@hawk.kernel
def choleskyFromSolve(l: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]]):
    factor, _ = m.chol_from(l)
    x = m.cho_solve(factor, b)


TWINS = {"choleskyFromSolve": choleskyFromSolve}
for order in ORDERS:
    TWINS[f"luSolve{order}"] = lu_twin(order)
    TWINS[f"choleskySolve{order}"] = cholesky_twin(order)


def declaration(role: str, shape: str):
    """The hawk declaration of one plane of a raised factor kernel, from its report line."""
    dims = () if shape == "-" else tuple(int(d) for d in shape.split("x"))
    payload = Scalar if not dims else Vector[dims[0]] if len(dims) == 1 else Matrix[dims]
    if role == "uniform":
        return Param
    if role == "plane_in":
        return decl.Plane("in", payload)
    if role == "mutable":
        return Mutable[payload]
    raise SystemExit(f"no declaration for the role {role}")


def raised(name: str) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report."""
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes = {}
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, _, *rest = line.split()
        planes[plane] = declaration(role, rest[0] if rest else "-")
    return Kernel(f"{name}_raised", tuple(roots), planes)


EPS = np.finfo(np.float64).eps


def verdict(label: str, got, want, magnitude, conditioning, order: int) -> str:
    """One report line: the worst difference per sample against its bound. A factorisation that is
    backward stable with partial pivoting (no growth on the diagonally dominant matrices drawn here)
    returns a result within c n^2 eps cond |result| of the exact one, and NumPy's within as much, so
    the two differ by at most twice that; c = 2 and the factor 2 give 4 n^2 eps cond."""
    limit = 4.0 * order**2 * EPS * conditioning * magnitude
    worst = float(np.max(np.abs(got - want) / limit))
    return f"{label}: worst difference is {worst:.3g} of its bound: {'within' if worst <= 1.0 else 'OUTSIDE'} the bound"


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy. The matrices are diagonally dominant (the
    symmetric ones positive definite), so the conditioning is small and measured per sample."""
    def draw(*shape):
        return np.ascontiguousarray(RNG.uniform(-1.0, 1.0, (int(np.prod(shape)), SIZE)))

    def samples(plane, *shape):
        return plane.T.reshape((SIZE,) + shape)     # one leading index per sample, as NumPy's solve takes them

    lines = []
    for n in ORDERS:
        a, b, c = draw(n, n), draw(n), draw(n, 2)
        ta = samples(a, n, n) + n * np.eye(n)
        a = np.ascontiguousarray(ta.reshape(SIZE, n * n).T)
        tb, tc = samples(b, n), samples(c, n, 2)
        cond = np.linalg.cond(ta)
        x, xs, det = np.zeros((n, SIZE)), np.zeros((2 * n, SIZE)), np.zeros(SIZE)
        raised(f"luSolve{n}")(a=a, b=b, c=c, x=x, xs=xs, det=det)
        want = np.linalg.solve(ta, tb[..., None])[..., 0]
        lines.append(verdict(f"luSolve{n} vector solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                             cond[:, None], n))
        want = np.linalg.solve(ta, tc)
        lines.append(verdict(f"luSolve{n} matrix solve", samples(xs, n, 2), want, np.abs(want).max(axis=(1, 2))[:, None, None],
                             cond[:, None, None], n))
        lines.append(verdict(f"luSolve{n} determinant", det, np.linalg.det(ta), np.abs(np.linalg.det(ta)), cond, n))

        s = np.einsum("nij,nkj->nik", ta, ta) + n * np.eye(n)    # symmetric positive definite
        s = np.ascontiguousarray(s.reshape(SIZE, n * n).T)
        ts = samples(s, n, n)
        cond = np.linalg.cond(ts)
        x, lower = np.zeros((n, SIZE)), np.zeros((n * n, SIZE))
        raised(f"choleskySolve{n}")(a=s, b=b, x=x, lower=lower)
        want = np.linalg.solve(ts, tb[..., None])[..., 0]
        lines.append(verdict(f"choleskySolve{n} solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                             cond[:, None], n))
        want = np.linalg.cholesky(ts)
        lines.append(verdict(f"choleskySolve{n} triangle", samples(lower, n, n), want, np.abs(want).max(axis=(1, 2))[:, None, None],
                             cond[:, None, None], n))

    n = 3
    l, b = draw(n, n), draw(n)
    tl = np.tril(samples(l, n, n)) + 2.0 * np.eye(n)
    # the part above the diagonal is ignored: the plane keeps random values there
    plane = np.ascontiguousarray((tl + np.triu(samples(draw(n, n), n, n), 1)).reshape(SIZE, n * n).T)
    x = np.zeros((n, SIZE))
    raised("choleskyFromSolve")(l=plane, b=b, x=x)
    ts = tl @ tl.transpose(0, 2, 1)
    want = np.linalg.solve(ts, samples(b, n)[..., None])[..., 0]
    lines.append(verdict("choleskyFromSolve solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                         np.linalg.cond(ts)[:, None], n))
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(values_checks()))
