"""The vector negation kernel run natively, against NumPy.

Reads what vectors_native.cpp printed (each input and output array, one line each). A negation changes
only the sign bit, and a difference is one rounding that the negation does not alter, so both outputs
must be bitwise equal to NumPy's `-a` and `-(a - b)`."""
import sys

import numpy as np


def read(path: str) -> dict:
    """The arrays of the program's output, by name."""
    arrays = {}
    for line in open(path).read().splitlines():
        name, count, *values = line.split()
        assert int(count) == len(values), f"{name}: {count} values announced, {len(values)} found"
        arrays[name] = np.array([float(v) for v in values])
    return arrays


def main(path: str) -> None:
    """Print one line: whether the native outputs equal NumPy's."""
    out = read(path)
    same = np.array_equal(out["negated"], -out["a"]) and np.array_equal(out["flipped"], -(out["a"] - out["b"]))
    print(f"vectorNegations native: {'equal to' if same else 'DIFFERENT from'} NumPy")


if __name__ == "__main__":
    main(sys.argv[1])
