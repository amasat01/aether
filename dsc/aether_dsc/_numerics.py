# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What each core function computes, independent of the language it is written in.

The arithmetic rules that make a core function reproduce, bit for bit, what
aether's expression templates evaluate on the host (see
docs/content/numerics_contract.rst):

* folds (dot, norm, sum) are right-nested, highest index outermost, with no
  zero seed: ``e[N-1] + (e[N-2] + (... + e[0]))``;
* ``x / s`` is ``r = 1/s`` once, then ``r * x_k``;
* ``neg`` is ``x * -1``; ``norm`` is ``sqrt(ssq)`` (no hypot);
* nothing promotes: every value has the one real type, and literals are cast
  to it.

The body lines use only the syntax C and C++ share. Everything a language
spells differently comes in through a ``Spelling``: the real type, the struct
type of a shape, and the name of a math function (given its neutral name,
``"sqrt"``). ``define`` returns a ``Def``; the renderers (``c_core``,
``msl_core``) name it, wrap it and register it. The module only uses the
standard library.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

Shape = Optional[tuple[int, ...]]  # None is the real scalar


@dataclass(frozen=True)
class Spelling:
    real: str
    struct: Callable[[tuple[int, ...]], str]
    libm: Callable[[str], str]


@dataclass(frozen=True)
class Def:
    """One function of the core, spelled by one ``Spelling``.

    ``ret_shape`` and ``param_shapes`` are the shapes of the result and parameters (``None`` for the
    real), ``param_names`` the parameter names; ``ret`` and ``params`` (type, name) spell them with
    ``spelling``, the ``Spelling`` that also wrote ``body``, so a renderer can refuse one meant for
    another. ``shapes`` are the struct shapes the function needs, in first-use order. ``libm`` are the
    neutral names of the math functions the body calls, sorted."""
    kind: str
    shape: tuple[int, ...]
    stem: str
    body: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    libm: tuple[str, ...]
    ret_shape: Shape
    param_shapes: tuple[Shape, ...]
    param_names: tuple[str, ...]
    spelling: Spelling

    def type_of(self, shape: Shape) -> str:
        return self.spelling.real if shape is None else self.spelling.struct(shape)

    @property
    def ret(self) -> str:
        return self.type_of(self.ret_shape)

    @property
    def params(self) -> tuple[tuple[str, str], ...]:
        return tuple((self.type_of(sh), n) for sh, n in zip(self.param_shapes, self.param_names))


def _def(kind: str, shape: tuple[int, ...], stem: str, ret: Shape, params: tuple[tuple[Shape, str], ...],
         body: list, shapes: tuple[tuple[int, ...], ...], libm: tuple[str, ...], sp: Spelling) -> Def:
    """Builds the ``Def``: the builders name shapes, ``Def`` spells them on read."""
    return Def(kind, shape, stem, tuple(body), shapes, tuple(sorted(set(libm))), ret,
               tuple(sh for sh, _ in params), tuple(n for _, n in params), sp)


def check_shape(shape) -> None:
    """Every extent an ``int`` (not ``bool``) >= 1; raised before anything is memoised."""
    if not all(type(n) is int and n >= 1 for n in shape):
        raise ValueError(f"invalid shape {shape!r}: every extent must be an int >= 1")


def as_shape(shape) -> tuple[int, ...]:
    """``shape`` as a tuple; a non-iterable (a bare ``3``) is the same ``ValueError`` as any bad shape."""
    try:
        return tuple(shape)
    except TypeError:
        raise ValueError(f"invalid shape {shape!r}: expected a tuple of extents, e.g. (3,)") from None


def tag(shape: tuple[int, ...]) -> str:
    """The shape's name in a stem: ``vec3``, ``mat2x3``."""
    check_shape(shape)
    if len(shape) == 1:
        return f"vec{shape[0]}"
    if len(shape) == 2:
        return f"mat{shape[0]}x{shape[1]}"
    raise ValueError(f"no struct for shape {shape!r}")


# ---- per-family formatters; each returns (body lines, libm) ----
# ``cells`` are the component accessors in row-major order ("v[k]" or "m[r][c]"),
# so one formatter serves a vector kind and its matrix mirror; ``x`` names the
# operand of a unary kind.

def _fold(terms: list[str]) -> str:
    """Right-nested, highest index outermost, no seed."""
    if len(terms) == 1:
        return terms[0]
    return f"({terms[-1]} + {_fold(terms[:-1])})"


def _cells(shape: tuple[int, ...]) -> list[str]:
    if len(shape) == 1:
        return [f"v[{k}]" for k in range(shape[0])]
    return [f"m[{r}][{c}]" for r in range(shape[0]) for c in range(shape[1])]


def cells(shape: Shape) -> list[str]:
    """The accessors of one value's components, row-major: ``v[k]``, ``m[r][c]``, or ``""`` for the real."""
    return [""] if shape is None else _cells(shape)


def _fold_kind(op: str, cells: list[str], sp: Spelling, x: str) -> tuple[list[str], tuple[str, ...]]:
    if op == "vec_dot":
        return [f"return {_fold([f'(a.{c} * b.{c})' for c in cells])};"], ()
    if op == "vec_norm":
        sq = _fold([f"({x}.{c} * {x}.{c})" for c in cells])
        return [f"return {sp.libm('sqrt')}({sq});"], ("sqrt",)
    return [f"return {_fold([f'{x}.{c}' for c in cells])};"], ()


def _out_body(cells: list[str], exprs: list[str]) -> list[str]:
    return [f"out.{c} = {e};" for c, e in zip(cells, exprs)]


def _cwise_binary(kind: str, cells: list[str], sp: Spelling, x: str) -> tuple[list[str], tuple[str, ...]]:
    if kind in _ARITH:
        op = _ARITH[kind]
        return _out_body(cells, [f"(a.{c} {op} b.{c})" for c in cells]), ()
    fn = sp.libm(_LIBM_BINARY[kind])
    return _out_body(cells, [f"{fn}(a.{c}, b.{c})" for c in cells]), (_LIBM_BINARY[kind],)


def _cwise_unary(kind: str, cells: list[str], sp: Spelling, x: str) -> tuple[list[str], tuple[str, ...]]:
    t = sp.real
    if kind == "vec_neg":
        return _out_body(cells, [f"({x}.{c} * ({t})-1.0)" for c in cells]), ()
    if kind == "vec_rsqrt":
        fn = sp.libm("sqrt")
        return _out_body(cells, [f"(({t})1.0 / {fn}({x}.{c}))" for c in cells]), ("sqrt",)
    fn = sp.libm(_LIBM_UNARY[kind])
    return _out_body(cells, [f"{fn}({x}.{c})" for c in cells]), (_LIBM_UNARY[kind],)


def _scale(kind: str, cells: list[str], sp: Spelling, x: str) -> tuple[list[str], tuple[str, ...]]:
    t = sp.real
    if kind == "vec_scale":
        return _out_body(cells, [f"(s * a.{c})" for c in cells]), ()
    pre = [f"const {t} r = (({t})1.0 / s);"]
    return pre + _out_body(cells, [f"(r * a.{c})" for c in cells]), ()


def _cross(kind: str, cells: list[str], sp: Spelling, x: str) -> tuple[list[str], tuple[str, ...]]:
    return _out_body(cells, [
        "((a.v[1] * b.v[2]) - (a.v[2] * b.v[1]))",
        "((a.v[2] * b.v[0]) - (a.v[0] * b.v[2]))",
        "((a.v[0] * b.v[1]) - (a.v[1] * b.v[0]))",
    ]), ()


_ARITH = {"vec_add": "+", "vec_sub": "-", "vec_mul": "*", "vec_cwise_div": "/"}
_LIBM_BINARY = {"vec_min": "fmin", "vec_max": "fmax", "vec_pow": "pow"}
_LIBM_UNARY = {"vec_abs": "fabs", "vec_sqrt": "sqrt", "vec_exp": "exp", "vec_log": "log",
               "vec_sin": "sin", "vec_cos": "cos", "vec_tan": "tan", "vec_tanh": "tanh",
               "vec_asin": "asin", "vec_acos": "acos", "vec_atan": "atan"}

# kind -> (arg layout, result, body formatter); layout "fold2"/"bin"=(a,b), "un"=(a) or (m),
# "scalar"=(a, s); result "vec" or "real". Insertion order here IS the order kinds() reports.
_VEC_KINDS: dict[str, tuple[str, str, Callable]] = {}


def _register(names: Iterable[str], layout: str, result: str, fmt: Callable) -> None:
    for n in names:
        _VEC_KINDS[n] = (layout, result, fmt)


_register(("vec_dot",), "fold2", "real", _fold_kind)
_register(("vec_norm", "vec_sum"), "un", "real", _fold_kind)
_register(("vec_cross",), "fold2", "vec", _cross)
_register(tuple(_ARITH), "fold2", "vec", _cwise_binary)
_register(("vec_scale", "vec_div_s"), "scalar", "vec", _scale)
_register(("vec_min", "vec_max", "vec_pow"), "fold2", "vec", _cwise_binary)
_register(("vec_neg", "vec_abs", "vec_sqrt", "vec_rsqrt", "vec_exp", "vec_log", "vec_sin",
           "vec_cos", "vec_tan", "vec_tanh", "vec_asin", "vec_acos", "vec_atan"),
          "un", "vec", _cwise_unary)
assert set(_LIBM_BINARY) | set(_ARITH) | set(_LIBM_UNARY) <= set(_VEC_KINDS)

_VEC_ORDER = tuple(_VEC_KINDS)
# matrix mirrors: every elementwise vector kind (not the folds or cross) over m[r][c]
_MAT_CWISE = tuple("mat_" + k[4:] for k, v in _VEC_KINDS.items()
                   if v[1] == "vec" and k != "vec_cross")
_MAT_OTHER = ("mat_sum", "mat_mv", "mat_mm", "mat_transpose", "vec_outer")
_QUAT = ("quat_mul", "quat_conj", "quat_recip", "quat_rotate", "quat_as_pure", "quat_as_vec3")
_SCALARS = ("rsqrt", "sign", "clip", "remainder")
_RAYS = ("ray_tri", "ray_aabb", "ray_sphere")


def kinds() -> tuple[str, ...]:
    return _VEC_ORDER + _MAT_CWISE + _MAT_OTHER + _QUAT + _SCALARS + _RAYS


def _require_rank(kind: str, shape: tuple[int, ...], rank: int) -> None:
    if len(shape) != rank:
        raise ValueError(f"{kind} needs a rank-{rank} shape, got {shape!r}")


def _vector_function(kind: str, shape: tuple[int, ...], sp: Spelling) -> Def:
    """A vector kind, or (kind ``mat_*``) its elementwise matrix mirror."""
    is_mat = kind.startswith("mat_")
    base = "vec_" + kind[4:] if is_mat else kind
    _require_rank(kind, shape, 2 if is_mat else 1)
    if kind == "vec_cross" and shape != (3,):
        raise ValueError(f"vec_cross is defined only for shape (3,), got {shape!r}")
    layout, result, fmt = _VEC_KINDS[base]
    st = sp.struct(shape)
    x = "m" if is_mat else "a"
    body, libm = fmt(base, _cells(shape), sp, x)
    params = {"fold2": ((shape, "a"), (shape, "b")), "un": ((shape, x),), "scalar": ((shape, "a"), (None, "s"))}[layout]
    if result == "vec":
        body = [f"{st} out;"] + body + ["return out;"]
    return _def(kind, shape, f"{tag(shape)}_{kind[4:]}", shape if result == "vec" else None, params,
                body, (shape,), libm, sp)


def _matrix_function(kind: str, shape: tuple[int, ...], shape2, sp: Spelling) -> Def:
    t = sp.real
    if kind == "vec_outer":
        _require_rank(kind, shape, 1)
        if shape2 is None or len(shape2) != 1:
            raise ValueError(f"vec_outer needs shape2 of rank 1, got shape={shape!r} shape2={shape2!r}")
        out_shape = (shape[0], shape2[0])
        ot = sp.struct(out_shape)
        body = [f"{ot} out;"] + _out_body(_cells(out_shape), [
            f"(u.v[{r}] * v.v[{c}])" for r in range(shape[0]) for c in range(shape2[0])]) + ["return out;"]
        stem = f"vec{shape[0]}_outer_vec{shape2[0]}"
        return _def(kind, shape, stem, out_shape, ((shape, "u"), (shape2, "v")), body,
                    (shape, shape2, out_shape), (), sp)
    _require_rank(kind, shape, 2)
    rows, cols = shape
    if kind == "mat_sum":
        terms = [f"(m.{c} * ({t})1.0)" for c in _cells(shape)]
        return _def(kind, shape, f"mat{rows}x{cols}_sum", None, ((shape, "m"),),
                    [f"return {_fold(terms)};"], (shape,), (), sp)
    if kind == "mat_transpose":
        out_shape = (cols, rows)
        ot = sp.struct(out_shape)
        body = [f"{ot} out;"] + _out_body(_cells(out_shape), [
            f"m.m[{r}][{c}]" for c in range(cols) for r in range(rows)]) + ["return out;"]
        return _def(kind, shape, f"mat{rows}x{cols}_transpose", out_shape, ((shape, "m"),),
                    body, (shape, out_shape), (), sp)
    if kind == "mat_mv":
        ot = sp.struct((rows,))
        body = [f"{ot} out;"] + _out_body(_cells((rows,)), [
            _fold([f"(m.m[{r}][{c}] * v.v[{c}])" for c in range(cols)]) for r in range(rows)]) + ["return out;"]
        return _def(kind, shape, f"mat{rows}x{cols}_mv", (rows,), ((shape, "m"), ((cols,), "v")),
                    body, (shape, (cols,), (rows,)), (), sp)
    # mat_mm
    if shape2 is None or len(shape2) != 2 or shape2[0] != cols:
        raise ValueError(f"mat_mm needs shape2 (K, C) with K == {cols}, got shape={shape!r} shape2={shape2!r}")
    out_shape = (rows, shape2[1])
    ot = sp.struct(out_shape)
    body = [f"{ot} out;"] + _out_body(_cells(out_shape), [
        _fold([f"(l.m[{i}][{k}] * r.m[{k}][{j}])" for k in range(cols)])
        for i in range(rows) for j in range(shape2[1])]) + ["return out;"]
    stem = f"mat{rows}x{cols}_mm_mat{shape2[0]}x{shape2[1]}"
    return _def(kind, shape, stem, out_shape, ((shape, "l"), (shape2, "r")), body,
                (shape, shape2, out_shape), (), sp)


def _quat_function(kind: str, shape, shape2, sp: Spelling) -> Def:
    """Quaternions are vec4 values laid out (w, x, y, z); a 3-vector is a vec3."""
    if shape is not None or shape2 is not None:
        raise ValueError(f"{kind} takes no shape, got shape={shape!r} shape2={shape2!r}")
    t = sp.real
    q4, q3 = (4,), (3,)
    conj = lambda k: f"(q.v[{k}] * ({t})-1.0)"
    pre: list[str] = []
    if kind == "quat_mul":
        # (l_i * r_j) term indices per output component, in aether's left-to-right order
        pairs = [[(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 1), (1, 0), (2, 3), (3, 2)],
                 [(0, 2), (1, 3), (2, 0), (3, 1)], [(0, 3), (1, 2), (2, 1), (3, 0)]]
        signs = [("-", "-", "-"), ("+", "+", "-"), ("-", "+", "+"), ("+", "-", "+")]
        exprs = []
        for ps, sg in zip(pairs, signs):
            e = f"(l.v[{ps[0][0]}] * r.v[{ps[0][1]}])"
            for (i, j), op in zip(ps[1:], sg):
                e = f"({e} {op} (l.v[{i}] * r.v[{j}]))"
            exprs.append(e)
        params, ret, shapes, cs = ((q4, "l"), (q4, "r")), q4, (q4,), _cells(q4)
    elif kind == "quat_conj":
        exprs = ["q.v[0]"] + [conj(k) for k in (1, 2, 3)]
        params, ret, shapes, cs = ((q4, "q"),), q4, (q4,), _cells(q4)
    elif kind == "quat_recip":
        ssq = _fold([f"(q.v[{k}] * q.v[{k}])" for k in range(4)])
        pre = [f"const {t} r = (({t})1.0 / {ssq});"]
        exprs = ["(r * q.v[0])"] + [f"(r * {conj(k)})" for k in (1, 2, 3)]
        params, ret, shapes, cs = ((q4, "q"),), q4, (q4,), _cells(q4)
    elif kind == "quat_rotate":
        # component i uses j = i+1, k = i+2 (mod 3); u_j is q.v[j+1]
        for i, n in enumerate("xyz"):
            j, k = (i + 1) % 3, (i + 2) % 3
            pre.append(f"const {t} t{n} = (({t})2.0 * ((q.v[{j + 1}] * v.v[{k}]) - (q.v[{k + 1}] * v.v[{j}])));")
        exprs = []
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            exprs.append(f"((v.v[{i}] + (q.v[0] * t{'xyz'[i]})) + "
                         f"((q.v[{j + 1}] * t{'xyz'[k]}) - (q.v[{k + 1}] * t{'xyz'[j]})))")
        params, ret, shapes, cs = ((q4, "q"), (q3, "v")), q3, (q4, q3), _cells(q3)
    elif kind == "quat_as_pure":
        exprs = [f"({t})0.0"] + [f"v.v[{k}]" for k in range(3)]
        params, ret, shapes, cs = ((q3, "v"),), q4, (q3, q4), _cells(q4)
    else:  # quat_as_vec3
        exprs = [f"q.v[{k}]" for k in (1, 2, 3)]
        params, ret, shapes, cs = ((q4, "q"),), q3, (q4, q3), _cells(q3)
    body = pre + [f"{sp.struct(ret)} out;"] + _out_body(cs, exprs) + ["return out;"]
    return _def(kind, q4, f"quat_{kind[5:]}", ret, params, body, shapes, (), sp)


def _scalar_function(kind: str, sp: Spelling) -> Def:
    t = sp.real
    sq, fm, cs = sp.libm("sqrt"), sp.libm("fmod"), sp.libm("copysign")
    if kind == "rsqrt":
        params, body, libm = ((None, "x"),), [f"return (({t})1.0 / {sq}(x));"], ("sqrt",)
    elif kind == "sign":
        params, libm = ((None, "x"),), ()
        body = [f"return (x > ({t})0.0) ? ({t})1.0 : ((x < ({t})0.0) ? ({t})-1.0 : ({t})0.0);"]
    elif kind == "clip":
        params, libm = ((None, "x"), (None, "lo"), (None, "hi")), ()
        body = [f"const {t} t = ((x >= lo) || (x != x)) ? x : lo;",
                "return ((t <= hi) || (t != t)) ? t : hi;"]
    else:
        params, libm = ((None, "a"), (None, "b")), ("fmod", "copysign")
        body = [f"{t} m = {fm}(a, b);",
                f"if (m != ({t})0.0) {{",
                f"    if ((b < ({t})0.0) != (m < ({t})0.0)) {{",
                "        m += b;",
                "    }",
                "} else {",
                f"    m = {cs}(({t})0.0, b);",
                "}",
                "return m;"]
    return _def(kind, (), kind, None, params, body, (), libm, sp)


def _ray_function(kind: str, shape, shape2, sp: Spelling) -> Def:
    """Ray primitives of ``aether/geometry/Ray.h``: a vec4 ``[hit, a, b, c]`` result, safe denominators.

    Same expressions, same order as the header: dot is ``(x*x + y*y) + z*z`` and every
    division or ``sqrt`` sees a guarded operand before the select.
    """
    if shape is not None or shape2 is not None:
        raise ValueError(f"{kind} takes no shape, got shape={shape!r} shape2={shape2!r}")
    t = sp.real
    v3, v4 = (3,), (4,)
    c = lambda x: f"(({t}){x})"
    lines: list[str] = []

    def sub(name: str, a: str, b: str) -> None:
        lines.extend(f"const {t} {name}{k} = ({a}.v[{k}] - {b}.v[{k}]);" for k in range(3))

    def dot(a: str, b: str) -> str:
        return f"((({a}0 * {b}0) + ({a}1 * {b}1)) + ({a}2 * {b}2))"

    def cross(name: str, a: str, b: str) -> None:
        lines.extend([f"const {t} {name}0 = (({a}1 * {b}2) - ({a}2 * {b}1));",
                      f"const {t} {name}1 = (({a}2 * {b}0) - ({a}0 * {b}2));",
                      f"const {t} {name}2 = (({a}0 * {b}1) - ({a}1 * {b}0));"])

    def vecs(name: str, v: str) -> str:
        lines.extend(f"const {t} {name}{k} = {v}.v[{k}];" for k in range(3))
        return name

    def flag(name: str, cond: str) -> list:
        """``int name`` set to 1 when ``cond`` holds: a statement, not a conditional expression, so no
        composite expression is assigned to the wider ``int``."""
        return [f"int {name} = 0;", f"if ({cond}) {{ {name} = 1; }}"]

    libm: tuple[str, ...] = ()
    if kind == "ray_tri":
        params = ((v3, "o"), (v3, "d"), (v3, "a"), (v3, "b"), (v3, "c"), (None, "tmax"))
        d = vecs("d", "d")
        sub("e1_", "b", "a"); sub("e2_", "c", "a")
        cross("p", d, "e2_")
        lines += [f"const {t} det = {dot('e1_', 'p')};",
                  *flag("ok", f"(det > {c(0.0)}) || (det < {c(0.0)})"),
                  f"const {t} dets = (ok != 0) ? det : {c(1.0)};",
                  f"const {t} inv = (ok != 0) ? ({c(1.0)} / dets) : {c(0.0)};"]
        sub("s", "o", "a")
        lines.append(f"const {t} u = (inv * {dot('s', 'p')});")
        cross("q", "s", "e1_")
        lines += [f"const {t} v = (inv * {dot(d, 'q')});",
                  f"const {t} t = (inv * {dot('e2_', 'q')});",
                  *flag("hit", f"ok && (u >= {c(0.0)}) && (v >= {c(0.0)}) && ((u + v) <= {c(1.0)})"
                                f" && (t >= {c(0.0)}) && (t <= tmax)")]
        out = ["t", "u", "v"]
    elif kind == "ray_aabb":
        params = ((v3, "o"), (v3, "d"), (v3, "lo"), (v3, "hi"), (None, "tmax"))
        cs = sp.libm("copysign")
        libm = ("copysign",)
        for k in range(3):
            lines += [*flag(f"ok{k}", f"(d.v[{k}] > {c(0.0)}) || (d.v[{k}] < {c(0.0)})"),
                      f"const {t} ds{k} = (ok{k} != 0) ? d.v[{k}] : {c(1.0)};",
                      f"const {t} inv{k} = (ok{k} != 0) ? ({c(1.0)} / ds{k}) : {cs}(({t})1e18, d.v[{k}]);",
                      f"const {t} a{k} = ((lo.v[{k}] - o.v[{k}]) * inv{k});",
                      f"const {t} b{k} = ((hi.v[{k}] - o.v[{k}]) * inv{k});",
                      f"const {t} n{k} = (a{k} < b{k}) ? a{k} : b{k};",
                      f"const {t} f{k} = (a{k} < b{k}) ? b{k} : a{k};"]
        lines += [f"const {t} tin1 = (n1 > n0) ? n1 : n0;", f"const {t} tout1 = (f1 < f0) ? f1 : f0;",
                  f"const {t} tin = (n2 > tin1) ? n2 : tin1;", f"const {t} tout = (f2 < tout1) ? f2 : tout1;",
                  *flag("hit", f"(tin <= tout) && (tout >= {c(0.0)}) && (tin <= tmax)")]
        out = ["tin", "tout", c(0.0)]
    else:  # ray_sphere
        params = ((v3, "o"), (v3, "d"), (v3, "c"), (None, "r"), (None, "tmax"))
        libm = ("sqrt",)
        d = vecs("d", "d")
        sub("oc", "o", "c")
        lines += [f"const {t} qa = {dot('d', 'd')};", f"const {t} hb = {dot('oc', 'd')};",
                  f"const {t} qc = ({dot('oc', 'oc')} - (r * r));",
                  f"const {t} disc = ((hb * hb) - (qa * qc));",
                  *flag("ok", f"(qa > {c(0.0)}) && (disc >= {c(0.0)})"),
                  f"const {t} qas = (qa > {c(0.0)}) ? qa : {c(1.0)};",
                  f"const {t} ds = (ok != 0) ? disc : {c(1.0)};",
                  f"const {t} sq = {sp.libm('sqrt')}(ds);",
                  f"const {t} inv = ({c(1.0)} / qas);",
                  f"const {t} t0 = (ok != 0) ? (((-hb) - sq) * inv) : {c(0.0)};",
                  f"const {t} t1 = (ok != 0) ? (((-hb) + sq) * inv) : {c(0.0)};",
                  *flag("hit", f"ok && (t1 >= {c(0.0)}) && (t0 <= tmax)")]
        out = ["t0", "t1", c(0.0)]
    lines += [f"{sp.struct(v4)} out;", f"out.v[0] = hit ? {c(1.0)} : {c(0.0)};"]
    lines += [f"out.v[{k + 1}] = {e};" for k, e in enumerate(out)]
    lines.append("return out;")
    return _def(kind, (), kind, v4, params, lines, (v3, v4), libm, sp)


@dataclass(frozen=True)
class Item:
    """One rendered typedef, struct or function: its ``name``, its ``text``, the ``deps`` (names of the
    items it needs) and ``libm`` (the math functions the text calls, spelled as it calls them:
    ``sqrtf`` in C, ``libm::sqrt`` in MSL). ``c_core.CFunction`` and ``msl_core.MslItem`` are this."""
    name: str
    text: str
    deps: tuple[str, ...]
    libm: tuple[str, ...]


class Registry:
    """A renderer's items by name (``items``), each with the names it depends on and a rank that
    orders the emitted text (typedefs before structs before functions). The first registration of a
    name wins, so asking twice for the same function returns the same object."""

    def __init__(self) -> None:
        self.items: dict[str, Item] = {}
        self.ranks: dict[str, int] = {}

    def add(self, item: Item, rank: int) -> Item:
        self.ranks.setdefault(item.name, rank)
        return self.items.setdefault(item.name, item)

    def order(self, names: Iterable[str]) -> list[str]:
        """``names`` and their dependency closure, in emit order; ``KeyError`` for an unknown name."""
        return closure(names, lambda n: self.items[n].deps, self.ranks.__getitem__)


def closure(names: Iterable[str], deps: Callable[[str], tuple[str, ...]],
            rank: Callable[[str], int]) -> list[str]:
    """``names`` and everything they depend on, each once: dependencies before their users, then
    sorted by ``rank`` (stable, so dependency order is kept within a rank). ``deps`` raises
    ``KeyError`` for an unknown name."""
    order: list[str] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        if name in seen:
            return
        needs = deps(name)
        seen.add(name)
        for dep in needs:
            visit(dep)
        order.append(name)

    for name in names:
        visit(name)
    order.sort(key=rank)
    return order


def define(kind: str, *, shape=None, shape2=None, spelling: Spelling) -> Def:
    """The function of ``kind`` at ``shape`` (and ``shape2`` for ``mat_mm``/``vec_outer``).

    ``Def.libm`` holds the neutral names of the math functions the body calls, sorted and
    without repeats, so every renderer and tool classifies a function the same way."""
    sp = spelling
    if kind in _SCALARS:
        if shape is not None or shape2 is not None:
            raise ValueError(f"{kind} takes no shape, got shape={shape!r} shape2={shape2!r}")
        return _scalar_function(kind, sp)
    if kind not in kinds():
        raise ValueError(f"unknown kind {kind!r}; known kinds: {', '.join(kinds())}")
    if kind in _RAYS:
        return _ray_function(kind, shape, shape2, sp)
    if kind in _QUAT:
        return _quat_function(kind, shape, shape2, sp)
    if shape is None:
        raise ValueError(f"{kind} needs a shape")
    shape = as_shape(shape)
    shape2 = None if shape2 is None else as_shape(shape2)
    check_shape(shape)
    if shape2 is not None:
        check_shape(shape2)
        if kind not in ("mat_mm", "vec_outer"):
            raise ValueError(f"{kind} takes no shape2, got shape2={shape2!r}")
    if kind in _VEC_KINDS or kind in _MAT_CWISE:
        return _vector_function(kind, shape, sp)
    return _matrix_function(kind, shape, shape2, sp)
