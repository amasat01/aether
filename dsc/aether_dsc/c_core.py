# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""aether's C reference core: a generator of plain C99 functions.

Each function reproduces, bit for bit, what aether's expression templates
evaluate on the host (see docs/content/numerics_contract.rst). The rules
that make that true live in ``_numerics``, which this module spells as C:
``aether_c_<width>_t`` and its struct typedefs, ``aether_c_<width>_<stem>``
names, ``static inline`` functions, and the ``f``-suffixed libm for ``f32``.

Consumers: aether's gtest suite pins the corpus header minted from these
texts against the C++ templates; hawk imports this module, requests
functions by ``(kind, shape, width)``, resolves ``deps`` transitively and
inlines the texts verbatim into standalone C files. The module only uses the
standard library. Every ``function``/``struct``/``real_typedef`` result is
memoised by name in one registry, which ``emit`` reads.
"""

from typing import Iterable

from . import _numerics
from ._numerics import as_shape, tag
from ._numerics import kinds as kinds  # re-exported: part of the public API

CORE_VERSION = "aether-c/1"
WIDTHS = ("f64", "f32")

# width -> (C type, libm suffix)
_WIDTH = {"f64": ("double", ""), "f32": ("float", "f")}


CFunction = _numerics.Item  # name, text, deps, libm (libm spelled as the C calls it: ``sqrtf``)


_REGISTRY_ = _numerics.Registry()  # ranks: 0 width typedef, 1 struct typedef, 2 function
_REGISTRY: dict[str, CFunction] = _REGISTRY_.items


def _check_width(width: str) -> None:
    if width not in _WIDTH:
        raise ValueError(f"unknown width {width!r}; expected one of {WIDTHS}")


def _t(width: str) -> str:
    return f"aether_c_{width}_t"


def real_typedef(width: str) -> CFunction:
    _check_width(width)
    name = _t(width)
    guard = name.upper()
    text = f"#ifndef {guard}\n#define {guard}\ntypedef {_WIDTH[width][0]} {name};\n#endif\n"
    return _REGISTRY_.add(CFunction(name, text, (), ()), 0)


def _struct_name(shape: tuple[int, ...], width: str) -> str:
    return f"aether_c_{width}_{tag(shape)}_t"


def struct(shape: tuple[int, ...], width: str) -> CFunction:
    shape = as_shape(shape)
    name = _struct_name(shape, width)  # validates the shape before anything is memoised
    real = real_typedef(width)
    if len(shape) == 1:
        body = f"{real.name} v[{shape[0]}];"
    else:
        body = f"{real.name} m[{shape[0]}][{shape[1]}];"
    guard = name.upper()
    text = f"#ifndef {guard}\n#define {guard}\ntypedef struct {{ {body} }} {name};\n#endif\n"
    return _REGISTRY_.add(CFunction(name, text, (real.name,), ()), 1)


def _render(d: _numerics.Def, width: str) -> CFunction:
    name = f"aether_c_{width}_{d.stem}"
    params = ", ".join(f"{t} {n}" for t, n in d.params)
    head = f"/* aether-c: {d.kind} {d.shape!r} {width} {CORE_VERSION} */\n"
    lines = "".join(f"    {ln}\n" for ln in d.body)
    text = f"{head}static inline {d.ret} {name}({params})\n{{\n{lines}}}\n"
    libm = tuple(d.spelling.libm(n) for n in d.libm)
    return _REGISTRY_.add(CFunction(name, text, _deps(width, *d.shapes), libm), 2)


def _deps(width: str, *shapes: tuple[int, ...]) -> tuple[str, ...]:
    """Width typedef first, then each struct type in order of first use."""
    out = [real_typedef(width).name]
    for sh in shapes:
        n = struct(sh, width).name
        if n not in out:
            out.append(n)
    return tuple(out)


def _make_spelling(width: str) -> _numerics.Spelling:
    suffix = _WIDTH[width][1]
    return _numerics.Spelling(real=_t(width), struct=lambda shape: _struct_name(shape, width),
                              libm=lambda name: name + suffix)


_SPELLINGS = {w: _make_spelling(w) for w in WIDTHS}


def _spelling(width: str) -> _numerics.Spelling:
    """The one C spelling of ``width``."""
    return _SPELLINGS[width]


def function(kind: str, *, shape=None, shape2=None, width: str = "f64") -> CFunction:
    _check_width(width)
    return _render(_numerics.define(kind, shape=shape, shape2=shape2, spelling=_spelling(width)), width)


def emit(names: Iterable[str]) -> str:
    """The closure of ``names``: typedefs, then structs, then functions, each once."""
    return "\n".join(_REGISTRY[n].text for n in _REGISTRY_.order(names))
