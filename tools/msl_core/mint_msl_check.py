#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Write the check sources for tests/msl_core/: every f32 corpus function, three ways.

The function list is ``tools/c_core/mint_golden.corpus_calls()``. Each call is
run through both renderers (``c_core`` at f32 and ``msl_core``), so the C and
the MSL function of a row are paired by construction; their shared stem is
the join key (``aether_c_f32_<stem>`` and ``aether::msl::<stem>``). What a
wrapper needs to know about a function (its parameter and result shapes, its
math calls) comes from the rules themselves (``Def.param_shapes``,
``Def.ret_shape``, ``Def.libm``), never from parsing rendered text.

One wrapper per function reads its parameters from a flat ``float`` array
(``in + p * n_in``, component by component, row-major), calls the function and
writes the result's components to ``out + p * n_out``. The wrappers are
written once, behind an ``AMC_KERNEL`` macro, and pasted into two files that
define the macro differently: ``check_kernels.metal`` (a
Metal kernel per function) and ``check_msl_host.cpp`` (a host function per
function, the stage-0 renderer check). ``check_host.c`` holds the C twins and
``check_table.h`` the harness's table.

Usage: PYTHONPATH=dsc python3 tools/msl_core/mint_msl_check.py --out DIR
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from aether_dsc import _numerics, c_core, msl_core

_spec = importlib.util.spec_from_file_location(
    "mint_golden", Path(__file__).resolve().parent.parent / "c_core" / "mint_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

Shape = _numerics.Shape  # None is the scalar

# neutral libm names (``Def.libm``): Tier A is exact-or-both-NaN on the GPU, Tier B gets a ulp histogram
TIER_A_LIBM = frozenset({"sqrt", "fmin", "fmax", "fabs", "copysign", "fmod"})
# calls whose result on an Apple GPU, for a subnormal operand, is the operand's own bits or
# fmod(0, 0): they compare (or divide) the operand as zero but do not flush what they return
DAZ_SELECT_LIBM = frozenset({"fmin", "fmax", "fmod"})
MAX_PARAMS = 8


def _components(shape: Shape) -> list[str]:
    """The member accessors of one value's components, row-major ("" for a scalar)."""
    return [f".{c}" if c else "" for c in _numerics.cells(shape)]


def flat_size(shape: Shape) -> int:
    return len(_components(shape))


def msl_type(d: _numerics.Def, shape: Shape) -> str:
    """The MSL type of ``shape`` as ``d`` spells it, qualified with the namespace for a struct."""
    return d.type_of(shape) if shape is None else f"aether::msl::{d.type_of(shape)}"


def c_type(shape: Shape) -> str:
    return c_core.real_typedef("f32").name if shape is None else c_core.struct(shape, "f32").name


def tier(libm: tuple[str, ...]) -> str:
    """``A0``: no math call; ``A1``: only ``TIER_A_LIBM``; else ``B``."""
    if not libm:
        return "A0"
    return "A1" if set(libm) <= TIER_A_LIBM else "B"


def daz_select(libm: tuple[str, ...]) -> int:
    """1 when the function calls one of ``DAZ_SELECT_LIBM``, else 0."""
    return int(bool(set(libm) & DAZ_SELECT_LIBM))


def _wrapper(sig: _numerics.Def, head: str, spell, callee: str) -> str:
    """One wrapper body; ``spell(sig, shape)`` names the type of ``shape`` in the target language."""
    n_in = sum(flat_size(sh) for sh in sig.param_shapes)
    lines = [head, "{", f"    const unsigned i = p * {n_in}u;", f"    const unsigned o = p * {flat_size(sig.ret_shape)}u;"]
    k, args = 0, []
    for n, sh in enumerate(sig.param_shapes):
        arg = f"a{n}"
        args.append(arg)
        lines.append(f"    {spell(sig, sh)} {arg};")
        for acc in _components(sh):
            lines.append(f"    {arg}{acc} = in[i + {k}u];")
            k += 1
    lines.append(f"    const {spell(sig, sig.ret_shape)} r = {callee}({', '.join(args)});")
    lines += [f"    out[o + {j}u] = r{acc};" for j, acc in enumerate(_components(sig.ret_shape))]
    return "\n".join(lines + ["}", ""])


def _rows() -> list[tuple[_numerics.Def, str]]:
    """``(MSL Def, C function name)`` per corpus call, with the C and MSL functions registered. The MSL
    ``Def`` is defined once and both rendered and read; the C side needs its own spelling."""
    rows = []
    for kind, shape, shape2 in golden.corpus_calls():
        c = c_core.function(kind, shape=shape, shape2=shape2, width="f32")
        d = msl_core.define(kind, shape=shape, shape2=shape2)
        m = msl_core.render(d)
        if c.name != f"aether_c_f32_{m.name}":  # both name the item after one define()'s stem; kept under -O
            raise ValueError(f"C/MSL pairing broken: {c.name} vs aether::msl::{m.name}")
        if len(d.param_shapes) > MAX_PARAMS:
            raise ValueError(f"{c.name} has {len(d.param_shapes)} params; the table holds {MAX_PARAMS}")
        rows.append((d, c.name))
    return rows


_LICENSE = "// Copyright 2026 Alessandro Masat\n// SPDX-License-Identifier: Apache-2.0\n"
_GENERATED = "// GENERATED by tools/msl_core/mint_msl_check.py -- DO NOT EDIT\n"
_KERNEL_MSL = ("#define AMC_KERNEL(f) kernel void f(device const float* in [[buffer(0)]], "
               "device float* out [[buffer(1)]], uint p [[thread_position_in_grid]])\n")
_KERNEL_HOST = "#define AMC_KERNEL(f) void f(const float* in, float* out, unsigned p)\n"


def build(out: Path) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = _rows()
    stems = [sig.stem for sig, _ in rows]

    wrappers = "\n".join(_wrapper(sig, f"AMC_KERNEL(amc_{sig.stem})", msl_type, f"aether::msl::{sig.stem}")
                         for sig, _ in rows)
    msl = msl_core.emit(stems)
    (out / "check_kernels.metal").write_text(_LICENSE + _GENERATED + msl + "\n" + _KERNEL_MSL + "\n" + wrappers)
    (out / "check_msl_host.cpp").write_text(_LICENSE + _GENERATED + msl + "\n" + _KERNEL_HOST + "\n" + wrappers)

    twins = "\n".join(_wrapper(sig, f"void amc_c_{sig.stem}(const float* in, float* out, unsigned p)",
                               lambda d, sh: c_type(sh), c_name) for sig, c_name in rows)
    c_text = c_core.emit([c_name for _, c_name in rows])
    (out / "check_host.c").write_text(_LICENSE + _GENERATED + "#include <math.h>\n\n" + c_text + "\n" + twins)

    entries = []
    for sig, c_name in rows:
        sizes = [flat_size(sh) for sh in sig.param_shapes]
        size_list = ", ".join(map(str, sizes))
        entries.append(f'    {{"{c_name}", "amc_{sig.stem}", {len(sizes)}u, {{{size_list}}}, {sum(sizes)}u, '
                       f'{flat_size(sig.ret_shape)}u, "{tier(sig.libm)}", {daz_select(sig.libm)}u, '
                       f'amc_c_{sig.stem}, amc_{sig.stem}}},')
    table = [_LICENSE, _GENERATED, "#pragma once\n\n",
             "typedef void (*AmcFn)(const float* in, float* out, unsigned p);\n\n",
             'extern "C" {\n', *(f"void amc_c_{s}(const float*, float*, unsigned);\n" for s in stems), "}\n\n",
             *(f"void amc_{s}(const float*, float*, unsigned);\n" for s in stems), "\n",
             "struct AmcEntry {\n    const char* name;\n    const char* kernel;\n    unsigned n_params;\n"
             f"    unsigned param_size[{MAX_PARAMS}];\n    unsigned n_in;\n    unsigned n_out;\n"
             "    const char* tier;\n    unsigned daz_select;\n    AmcFn c_twin;\n    AmcFn msl_host;\n};\n\n",
             "static const AmcEntry AMC_TABLE[] = {\n", *(e + "\n" for e in entries), "};\n\n",
             f"#define AMC_COUNT {len(rows)}\n"]
    (out / "check_table.h").write_text("".join(table))
    return len(rows)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="directory for the four generated files")
    n = build(ap.parse_args(argv).out)
    print(f"mint_msl_check: {n} functions")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
