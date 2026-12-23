"""The six group kernels run natively through the launcher, against NumPy.

Reads what group_native.cpp printed (each input and output array, one line each) and compares every
output with a reference computed here from the inputs alone: sums, running sums, rolls, maxima and
masks over the lanes of each group. A sum of n terms added in another association differs from the
reference by at most (n - 1) roundings of partial sums, each at most one epsilon of the sum of the
magnitudes; integers, rolls, maxima and masks must be equal."""
import sys

import numpy as np

EPS = np.finfo(np.float64).eps
GROUP = 8


def read(path: str) -> dict:
    """The arrays of the program's output, by name."""
    arrays = {}
    for line in open(path).read().splitlines():
        name, count, *values = line.split()
        assert int(count) == len(values), f"{name}: {count} values announced, {len(values)} found"
        arrays[name] = np.array([float(v) for v in values])
    return arrays


def summed(name: str, got, want, magnitude) -> str:
    """One report line for a sum over groups of eight lanes: the worst difference against the bound."""
    limit = (GROUP - 1) * EPS * np.max(magnitude)
    difference = float(np.max(np.abs(got - want)))
    state = "within the bound" if difference <= limit else "OUTSIDE the bound"
    return f"{name}: worst difference {difference:.3g}, bound {limit:.3g}: {state}"


def equal(name: str, got, want) -> str:
    """One report line for a result that must be equal to its reference."""
    state = "equal the reference" if np.array_equal(got, want) else "DIFFER from the reference"
    return f"{name}: values {state}"


def main(path: str) -> None:
    """Print one line per kernel."""
    out = read(path)
    rows = out["x"].reshape(-1, GROUP)
    magnitude = np.abs(rows).sum(axis=1)

    total = np.repeat(rows.sum(axis=1), GROUP)
    print(summed("groupTotal", out["groupTotal"], total, magnitude))
    print(summed("groupRunning", out["groupRunning"], np.cumsum(rows, axis=1).ravel(), magnitude))
    before = np.concatenate([np.zeros((rows.shape[0], 1)), np.cumsum(rows, axis=1)[:, :-1]], axis=1)
    print(summed("groupBefore", out["groupBefore"], before.ravel(), magnitude))
    print(equal("groupRing", out["groupRing"], np.roll(rows, -1, axis=1).ravel()))

    grid = out["gridX"].reshape(3, 4)
    peak = np.where((grid > 0.5).any(axis=1, keepdims=True), grid.max(axis=1, keepdims=True), 0.0)
    print(equal("groupRows", out["groupRows"], np.broadcast_to(peak, grid.shape).ravel()))

    cell = out["cell"].astype(int)
    place, count = np.zeros(cell.size), np.zeros(cell.size)
    for key in range(4):
        samples = np.flatnonzero(cell == key)
        place[samples], count[samples] = np.arange(samples.size), samples.size
    print(equal("groupKeyed place", out["place"], place))
    print(equal("groupKeyed count", out["count"], count))


if __name__ == "__main__":
    main(sys.argv[1])
