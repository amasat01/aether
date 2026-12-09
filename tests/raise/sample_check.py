"""The sampled-read kernel (a lookup plane read at a real coordinate: linearly under the clamp, wrap and zero
edge rules, and at the nearest element), raised by the driver, against hawk. The twin is the hawk-authored kernel
that states the same reads with `table.sample`. The built unit and the native run are checked against NumPy
(the oracle: `np.interp` clamped, with a period for the wrap and with zero neighbours for the zero rule; the
nearest element is `floor(x + 0.5)` clipped into the table)."""
import pathlib
import sys

import numpy as np

import hawk
from hawk import Mutable, Scalar, Table

import ops_common as common

out = pathlib.Path(__file__).parent / "out" / "sample_driver"
RNG = np.random.default_rng(20261209)
LENGTH = 16


@hawk.kernel
def tableSample(position: Scalar, table: Table[Scalar], clamped: Mutable[Scalar], wrapped: Mutable[Scalar],
                zeroed: Mutable[Scalar], nearest: Mutable[Scalar]):
    clamped = table.sample(position, filter="linear", edge="clamp")
    wrapped = table.sample(position, filter="linear", edge="wrap")
    zeroed = table.sample(position, filter="linear", edge="zero")
    nearest = table.sample(position, filter="nearest", edge="clamp")


def reference(position, table):
    """The four outputs of the kernel, from NumPy alone."""
    nodes = np.arange(len(table))
    padded = np.concatenate([[0.0], table, [0.0]])
    nearest = table[np.clip(np.floor(position + 0.5).astype(int), 0, len(table) - 1)]
    return (np.interp(position, nodes, table), np.interp(position, nodes, table, period=len(table)),
            np.interp(position, np.arange(-1, len(table) + 1), padded, left=0.0, right=0.0), nearest)


def positions() -> np.ndarray:
    """Random positions in and past the table, every node from two below it to two above, and the halves between."""
    nodes = np.arange(-2, LENGTH + 2)
    return np.concatenate([RNG.uniform(-4, LENGTH + 3, 200), nodes, nodes + 0.5])


def lines(got, position, table, directory) -> list[str]:
    """One line per output: the three interpolations within their bound, the nearest element equal."""
    names = ("clamped", "wrapped", "zeroed", "nearest")
    magnitude = np.max(np.abs(table))
    result = []
    for name, have, want in zip(names, got, reference(position, table)):
        if name == "nearest":
            result.append(f"tableSample {name}: {'equal to' if np.array_equal(have, want) else 'DIFFERENT from'} the reference")
        else:
            result.append(common.within("tableSample", directory, have, want, magnitude).replace(
                "tableSample:", f"tableSample {name}:"))
    return result


def values_checks() -> list[str]:
    """The built unit on the positions, against NumPy."""
    position, table = positions(), RNG.normal(size=LENGTH)
    outputs = [np.zeros_like(position) for _ in range(4)]
    common.raised(out, "tableSample")(position, table, *outputs)   # planes written are the arrays given
    return lines(outputs, position, table, out)


def native_checks(path: str) -> list[str]:
    """The native run, printed by sample_native.cpp, against NumPy."""
    arrays = {}
    for line in open(path).read().splitlines():
        name, count, *values = line.split()
        assert int(count) == len(values), f"{name}: {count} values announced, {len(values)} found"
        arrays[name] = np.array([float(v) for v in values])
    got = [arrays[name] for name in ("clamped", "wrapped", "zeroed", "nearest")]
    return [line.replace("tableSample", "tableSample native") for line in
            lines(got, arrays["position"], arrays["table"], out)]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\n".join(native_checks(sys.argv[1])))
    else:
        print(common.digest_line(out, "tableSample", tableSample))
        print("\n".join(values_checks()))
