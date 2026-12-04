"""The reverse derivative of a kernel that solves with LU, written back as C++ by the author writer.

hawk differentiates the raised LU solve kernel; the derivative's IR holds the solve against the transposed
factor, which the library spells `luSolveT`. The written text is built natively as a normal build of the
library and its values are checked against hawk's own run of the same derivative and against the derivative
NumPy computes in closed form (the oracle). The derivative of the Cholesky solve kernel holds constructs with
no author spelling (a vector splat, a choice between vectors): its refusal is pinned by name.

usage  derivative_check.py <author_text binary> <work folder> <aether folder> <facts folder>
       with CXX set; the raised kernels are the ones run.sh leaves under out/factors_driver
"""
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

from hawk import _ir
from hawk.diff import vjp
from hawk.trace.kernel import Kernel

import factor_check

WRITER, WORK, AETHER, FACTS = (pathlib.Path(arg) for arg in sys.argv[1:5])
ORDER, SIZE, RNG = 3, factor_check.SIZE, factor_check.RNG
EPS = factor_check.EPS


def write(derived, name: str) -> tuple[int, str]:
    """The author text of the derivative `derived` under `name`: the writer's exit code and its text or reason."""
    WORK.mkdir(parents=True, exist_ok=True)
    dump = WORK / f"{name}.dump"
    dump.write_text(_ir.dump_text(tuple(derived)))
    done = subprocess.run([WRITER, WORK, name, dump], capture_output=True, text=True, check=False)
    text = (WORK / f"{name}.h").read_text() if done.returncode == 0 else done.stdout.strip()
    return done.returncode, text


def split_parameters(signature: str) -> list[str]:
    """The parameters of a signature, cut at the commas outside angle brackets."""
    pieces, depth, start = [], 0, 0
    for at, char in enumerate(signature):
        depth += (char == "<") - (char == ">")
        if char == "," and depth == 0:
            pieces.append(signature[start:at])
            start = at + 1
    return [*pieces, signature[start:]]


def run_native(text: str, name: str, planes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build `text` as a normal build of the library, run kernel `name` on every sample, and return the planes
    it wrote. `planes` maps each parameter to its array: a view plane has its components first, a per-sample
    scalar one value per sample; a view the kernel writes (not `const`) is returned."""
    signature = re.search(rf"void {name}\((.*?)\)\s*\{{", text, re.S).group(1)
    declarations, arguments, printing = [], [], []
    for parameter in split_parameters(signature):
        words = parameter.split()
        kind, plane = " ".join(words[:-1]), words[-1]
        if kind == "aether::SampleIndex":
            arguments.append("aether::SampleIndex::make(lane)")
        elif "View<" in kind:
            values = planes[plane]
            writes = not kind.startswith("const ")
            kind = kind.removeprefix("const ")
            declarations.append(f"std::vector<double> {plane}Data = {{{', '.join(f'{v:.17g}' for v in values.ravel())}}};")
            declarations.append(
                f"const {kind} {plane}(&{plane}Data[0], {kind}::mapping_type({kind}::extents_type({values.shape[-1]})), "
                "aether::Device{});")
            arguments.append(plane)
            if writes:
                printing.append(f'print("{plane}", {plane}Data);')
        else:
            declarations.append(f"const std::vector<double> {plane} = {{{', '.join(f'{v:.17g}' for v in planes[plane])}}};")
            arguments.append(f"{plane}[lane]")
    main = "\n".join([
        "#include <cstdint>", "#include <cstdio>", "#include <vector>", '#include "written.h"',
        "static void print(const char* name, const std::vector<double>& values) {",
        '    std::printf("%s", name);', '    for (double v : values) std::printf(" %.17g", v);', '    std::printf("\\n");', "}",
        "int main() {", *declarations,
        f"for (std::size_t lane = 0; lane < {SIZE}; ++lane) {{ {name}({', '.join(arguments)}); }}",
        *printing, "}"])
    (WORK / "written.h").write_text(text)
    (WORK / "main.cpp").write_text(main)
    built = subprocess.run(
        [os.environ["CXX"], "-std=c++20", "-O1", "-DAETHER_CPP_MODE", "-include", "raptor_facts.h", f"-I{FACTS}", f"-I{AETHER}",
         f"-I{WORK}", WORK / "main.cpp", "-o", WORK / "native"], capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([WORK / "native"], capture_output=True, text=True, check=True)
    printed = {line.split()[0]: np.array([float(v) for v in line.split()[1:]]) for line in ran.stdout.splitlines()}
    return {plane: values.reshape(planes[plane].shape) for plane, values in printed.items()}


def lu_reverse_lines() -> list[str]:
    """The written reverse derivative of the LU solve kernel, run natively against hawk's run and NumPy's."""
    derived = vjp(factor_check.raised(f"luSolve{ORDER}"), wrt=("a", "b"))
    code, text = write(derived, "luSolve3_reverse")
    assert code == 0, text
    assert "aether::linalg::luSolveT" in text, "the derivative holds the solve against the transposed factor"

    def draw(*shape):
        return RNG.uniform(-1.0, 1.0, (int(np.prod(shape)), SIZE))

    def samples(plane, *shape):
        return plane.T.reshape((SIZE,) + shape)

    n = ORDER
    a, b, c = draw(n, n), draw(n), draw(n, 2)
    ta = samples(a, n, n) + n * np.eye(n)    # diagonally dominant, so well conditioned
    a = np.ascontiguousarray(ta.reshape(SIZE, n * n).T)
    bar_x, bar_xs, bar_det = draw(n), draw(n, 2), RNG.uniform(-1.0, 1.0, SIZE)
    inputs = {"a": a, "b": b, "c": c, "bar_x": bar_x, "bar_xs": bar_xs, "bar_det": bar_det}
    native = run_native(text, "luSolve3_reverse", {**inputs, "bar_a": np.zeros((n * n, SIZE)), "bar_b": np.zeros((n, SIZE))})
    hawk_run = Kernel("luSolve3_reverse", derived)(**inputs)

    # The oracle: x = A^-1 b, xs = A^-1 c, det A, so with the solve against A^T (a linear map) of a cotangent
    # bar_b = A^-T bar_x and  bar_A = -bar_b x^T - (A^-T bar_xs) xs^T + bar_det det(A) A^-T.
    inverse_t = np.linalg.inv(ta).transpose(0, 2, 1)
    x = np.linalg.solve(ta, samples(b, n)[..., None])[..., 0]
    xs = np.linalg.solve(ta, samples(c, n, 2))
    want_b = np.einsum("nij,nj->ni", inverse_t, samples(bar_x, n))
    terms = (-np.einsum("ni,nj->nij", want_b, x), -np.einsum("nik,njk->nij", inverse_t @ samples(bar_xs, n, 2), xs),
             (bar_det * np.linalg.det(ta))[:, None, None] * inverse_t)
    want_a = sum(terms)
    # Each term is a product of at most two solves, each within c n^2 eps cond of its exact value (backward
    # stability of LU on these matrices), and the reference is within as much: 4 n^2 eps cond times the sum of the
    # magnitudes of the terms bounds the difference, per element.
    cond = np.linalg.cond(ta)[:, None, None]
    limit_a = 4.0 * n**2 * EPS * cond * sum(np.abs(term) for term in terms)
    limit_b = 4.0 * n**2 * EPS * cond[:, :, 0] * (np.abs(inverse_t) @ np.abs(samples(bar_x, n))[..., None])[..., 0]
    lines = []
    for label, got, want, limit in (
        ("bar_a", samples(native["bar_a"], n, n), want_a, limit_a),
        ("bar_b", samples(native["bar_b"], n), want_b, limit_b),
    ):
        worst = float(np.max(np.abs(got - want) / limit))
        lines.append(f"luSolve3_reverse {label}: native against NumPy, worst difference is {worst:.3g} of its bound: "
                     f"{'within' if worst <= 1.0 else 'OUTSIDE'} the bound")
    for label, shape, key, limit in (("bar_a", (n, n), "bar_a", limit_a), ("bar_b", (n,), "bar_b", limit_b)):
        got, ran = samples(native[key], *shape), samples(np.asarray(hawk_run[key]).reshape(-1, SIZE), *shape)
        worst = float(np.max(np.abs(got - ran) / limit))
        lines.append(f"luSolve3_reverse {label}: native against hawk's run, worst difference is {worst:.3g} of its bound: "
                     f"{'within' if worst <= 1.0 else 'OUTSIDE'} the bound")
    return lines


def cholesky_refusal_lines() -> list[str]:
    """The reverse derivative of the Cholesky solve kernel is refused, naming the construct that has no spelling."""
    derived = vjp(factor_check.raised(f"choleskySolve{ORDER}"), wrt=("a", "b"))
    code, reason = write(derived, "choleskySolve3_reverse")
    refused = code == 3 and "the operation splat has no author spelling" in reason
    return [f"choleskySolve3_reverse refused by name: {'yes' if refused else 'NO'}: {reason}"]


if __name__ == "__main__":
    print("\n".join(lu_reverse_lines()))
    print("\n".join(cholesky_refusal_lines()))
