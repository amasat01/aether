# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""aether's numerics core spelled as Metal Shading Language (MSL 4.0, a C++17 dialect).

The rules come from ``_numerics``, the same ones ``c_core`` spells as C, so
the two cores compute the same expression trees. This module spells them for
Metal: plain ``float`` structs ``vec<N>`` / ``mat<R>x<C>`` and ``inline``
functions named by stem (``vec3_dot``, ``mat2x3_mm_mat3x2``, ``ray_tri``),
all inside ``namespace aether::msl``, so ``aether_c_f32_<stem>`` and
``aether::msl::<stem>`` are the same function. Arguments are values, so no
address space is ever named. MSL has no ``double``: there is one width.

Math calls are ``libm::<name>``. The prelude aliases ``libm`` to
``metal::precise`` when compiled as MSL (``__METAL_VERSION__``) and to ``std``
otherwise; the host branch exists only so the output can be checked against
``c_core`` on the CPU. The prelude also pins, in the source itself, what the
bits depend on and Metal's runtime compiler has no flags for: safe math
(Metal's default is fast math, which reassociates the folds) and no FMA
contraction. So ``emit``'s text is pasted into a kernel source, never
``#include``d. The prelude's include, every struct and every function carries
its own include guard, so several ``emit`` results may be pasted into one
source; the two pragmas sit outside any guard on purpose, so every paste
re-pins them, even after the caller restored fast math between pastes. The
pragmas keep the core functions' own bodies strict; they do not keep the
caller's kernel code strict under Metal's default fast math (a negation keeps
its fast flags, ``-(x * 0.0f)`` folds to ``+0.0``), so a kernel whose own
arithmetic must be exact compiles with fast math off (``setFastMathEnabled(false)``
at runtime, ``-fno-fast-math`` offline).
Every result is memoised by name in one registry, which ``emit`` reads. The
module only uses the standard library.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Iterable

from . import _numerics

MSL_VERSION = "aether-msl/1"


# One struct or function: ``deps`` are the struct names it needs, ``libm`` the math functions the text
# calls, spelled as it calls them (``libm::sqrt``). The neutral names are ``Def.libm``.
MslItem = _numerics.Item


_REGISTRY_ = _numerics.Registry()  # ranks: 0 struct, 1 function
_REGISTRY: dict[str, MslItem] = _REGISTRY_.items


def _guarded(name: str, text: str) -> str:
    guard = f"AETHER_MSL_{name.upper()}"
    return f"#ifndef {guard}\n#define {guard}\n{text}#endif\n"


# The struct of a shape is named by its stem prefix (``vec3``, ``mat2x3``), so ``vec3_dot`` takes ``vec3``s.
_SPELLING = _numerics.Spelling(real="float", struct=_numerics.tag, libm=lambda name: f"libm::{name}")


def prelude() -> str:
    """The lines every pasted core starts with.

    The two pragmas sit outside any include guard, so every paste re-pins them, even after the caller
    restored fast math for its own code between two pastes. Order matters: ``math_mode(safe)`` resets
    contraction, so ``contract(off)`` comes after it. A host compiler that is not clang (GCC) gets
    neither pragma and must be given ``-ffp-contract=off``. The include and the ``libm`` alias are
    guarded: they are needed once per source."""
    return (f"// {MSL_VERSION}: aether's numerics core for Metal (MSL 4.0, C++17)\n"
            "#if defined(__METAL_VERSION__)\n"
            "#pragma METAL fp math_mode(safe)\n"
            "#endif\n"
            "#if defined(__clang__)\n"
            "#pragma clang fp contract(off)\n"
            "#endif\n"
            + _guarded("prelude",
                       "#if defined(__METAL_VERSION__)\n"
                       "#include <metal_stdlib>\n"
                       "namespace aether::msl { namespace libm = metal::precise; }\n"
                       "#else\n"
                       "#include <cmath>\n"
                       "namespace aether::msl { namespace libm = std; }\n"
                       "#endif\n"))


def struct(shape: tuple[int, ...]) -> MslItem:
    shape = _numerics.as_shape(shape)
    name = _numerics.tag(shape)
    if len(shape) == 1:
        body = f"float v[{shape[0]}];"
    else:
        body = f"float m[{shape[0]}][{shape[1]}];"
    return _REGISTRY_.add(MslItem(name, _guarded(name, f"struct {name} {{ {body} }};\n"), (), ()), 0)


def define(kind: str, *, shape=None, shape2=None) -> _numerics.Def:
    """The rules' ``Def`` of ``kind`` spelled for Metal: ``float``, ``vec<N>``/``mat<R>x<C>``, ``libm::<name>``."""
    return _numerics.define(kind, shape=shape, shape2=shape2, spelling=_SPELLING)


def function(kind: str, *, shape=None, shape2=None) -> MslItem:
    return render(define(kind, shape=shape, shape2=shape2))


def render(d: _numerics.Def) -> MslItem:
    """Registers the function ``define`` described (and the structs it needs) and returns it. A ``Def``
    spelled by any other ``Spelling`` is refused: the registry holds Metal text only."""
    if d.spelling is not _SPELLING:
        raise ValueError(f"{d.stem}: Def not spelled for Metal (use msl_core.define)")
    deps = tuple(dict.fromkeys(struct(sh).name for sh in d.shapes))
    params = ", ".join(f"{t} {n}" for t, n in d.params)
    head = f"// aether-msl: {d.kind} {d.shape!r} {MSL_VERSION}\n"
    lines = "".join(f"    {ln}\n" for ln in d.body)
    text = f"{head}inline {d.ret} {d.stem}({params})\n{{\n{lines}}}\n"
    return _REGISTRY_.add(MslItem(d.stem, _guarded(d.stem, text), deps, tuple(_SPELLING.libm(n) for n in d.libm)), 1)


def emit(names: Iterable[str]) -> str:
    """The prelude, then the closure of ``names`` inside ``namespace aether::msl``: structs, then functions."""
    body = "\n".join(_REGISTRY[n].text for n in _REGISTRY_.order(names))
    return f"{prelude()}\nnamespace aether::msl {{\n\n{body}\n}} // namespace aether::msl\n"


_FUSED = re.compile(r"@(?:llvm\.(?:fma|fmuladd)|air\.fma)\.")
_RELAXED = re.compile(r"= (?:f(?:add|sub|mul|div|rem|neg|cmp)|select|phi) (?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b")


def fused_or_fast(ir: str) -> str | None:
    """The first instruction in the LLVM IR text ``ir`` that fuses or relaxes float arithmetic (a call to
    ``llvm.fmuladd``/``llvm.fma`` or Metal's ``air.fma``, or a fast-math flag on an arithmetic instruction, a comparison, a
    ``select`` or a ``phi``; ``nnan`` on a comparison is what would fold ``x != x`` away), or ``None``. This
    is what the prelude's two pragmas must prevent. Library calls are not inspected: without
    ``-fno-fast-math`` the ``metal::precise`` calls carry ``fast`` whatever the source says, and the
    GPU gives the same bits either way."""
    for line in ir.splitlines():
        if _FUSED.search(line) or _RELAXED.search(line):
            return line.strip()
    return None


_PROBE_TIMEOUT = 30  # seconds; a probe that takes longer counts as no usable compiler


def metal_compiler() -> tuple[list[str], dict[str, str]] | None:
    """Xcode's Metal compiler as ``(argv prefix, environment)``, or ``None`` when it is not usable
    (not macOS, no Xcode, or the Metal Toolchain component not downloaded).

    The developer dir ``DEVELOPER_DIR`` names is tried first, then the one ``xcode-select -p``
    reports with ``DEVELOPER_DIR`` cleared: inside a nix shell, ``xcrun`` on PATH is nixpkgs' stub
    and ``DEVELOPER_DIR``/``SDKROOT`` name the nix SDK, which has no ``metal``. ``SDKROOT`` is
    always cleared so ``-sdk macosx`` resolves against the chosen Xcode."""
    if not (os.path.exists("/usr/bin/xcode-select") and os.path.exists("/usr/bin/xcrun")):
        return None
    env = {k: v for k, v in os.environ.items() if k not in ("DEVELOPER_DIR", "SDKROOT")}
    argv = ["/usr/bin/xcrun", "-sdk", "macosx", "metal"]

    def usable(dev: str) -> tuple[list[str], dict[str, str]] | None:
        if not dev:
            return None
        trial = dict(env, DEVELOPER_DIR=dev)
        try:
            probe = subprocess.run(argv + ["--version"], env=trial, capture_output=True, timeout=_PROBE_TIMEOUT)
        except subprocess.TimeoutExpired:  # e.g. a first-run prompt or a stalled toolchain download
            return None
        return (argv, trial) if probe.returncode == 0 else None

    tried = os.environ.get("DEVELOPER_DIR", "")
    found = usable(tried)
    if found:
        return found
    try:
        selected = subprocess.run(["/usr/bin/xcode-select", "-p"], env=env, capture_output=True, text=True,
                                  timeout=_PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None
    same = bool(tried) and os.path.realpath(selected.stdout.strip()) == os.path.realpath(tried)
    if selected.returncode != 0 or same:  # nothing new to try
        return None
    return usable(selected.stdout.strip())
