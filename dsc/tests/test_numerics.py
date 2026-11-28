# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
import ast
import dataclasses
import re
from pathlib import Path

import pytest

from aether_dsc import _numerics as N
from aether_dsc import c_core as C

TOY = N.Spelling(real="R", struct=lambda sh: "S" + "x".join(map(str, sh)), libm=lambda n: "L_" + n)

def _code_text(path):  # identifiers and non-docstring string literals: comments and docstrings may name languages
    tree = ast.parse(Path(path).read_text())
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    parts = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            parts.append(n.id)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            parts.append(n.value)
    return "\n".join(parts)

def test_rules_carry_no_language():
    code = _code_text(N.__file__)
    for word in ("aether_c_", "typedef", "static inline", "metal", "libm::", "float", "double",
                 "sqrtf", "powf", "fminf", "copysignf"):
        assert word not in code, word

def test_struct_shapes_raise_value_error_like_function_shapes():
    from aether_dsc import msl_core
    for bad in (3, (0,), (1, 2, 3)):
        with pytest.raises(ValueError):
            msl_core.struct(bad)
        with pytest.raises(ValueError):
            C.struct(bad, "f32")
    assert N.as_shape([2, 3]) == (2, 3)

def test_def_stores_shapes_once_and_spells_them_on_read():
    d = N.define("mat_mv", shape=(2, 3), spelling=TOY)
    assert d.ret == "S2" and d.params == (("S2x3", "m"), ("S3", "v"))
    assert {"ret", "params"}.isdisjoint(f.name for f in dataclasses.fields(d))  # derived, not stored

def test_define_uses_only_the_hooks_for_language():
    d = N.define("vec_norm", shape=(3,), spelling=TOY)
    assert (d.stem, d.ret, d.params, d.shapes, d.libm) == ("vec3_norm", "R", (("S3", "a"),), ((3,),), ("sqrt",))
    assert d.body == ("return L_sqrt(((a.v[2] * a.v[2]) + ((a.v[1] * a.v[1]) + (a.v[0] * a.v[0]))));",)

def test_stems_match_c_core_names():
    for kind, shape, shape2 in [("mat_mm", (2, 3), (3, 2)), ("vec_outer", (2,), (3,)), ("quat_mul", None, None),
                                ("rsqrt", None, None), ("ray_tri", None, None), ("mat_transpose", (2, 3), None)]:
        assert C.function(kind, shape=shape, shape2=shape2, width="f32").name == \
            "aether_c_f32_" + N.define(kind, shape=shape, shape2=shape2, spelling=TOY).stem

def test_libm_is_sorted_deduped_neutral_names():
    assert N.define("remainder", spelling=TOY).libm == ("copysign", "fmod")
    assert N.define("ray_sphere", spelling=TOY).libm == ("sqrt",)
    assert N.define("vec_add", shape=(2,), spelling=TOY).libm == ()

def test_def_carries_the_shapes_behind_its_spelled_types():
    d = N.define("mat_mv", shape=(2, 3), spelling=TOY)
    assert d.param_shapes == ((2, 3), (3,)) and d.ret_shape == (2,)
    r = N.define("remainder", spelling=TOY)
    assert r.param_shapes == (None, None) and r.ret_shape is None
    t = N.define("ray_tri", spelling=TOY)
    assert t.param_shapes == ((3,),) * 5 + (None,) and t.ret_shape == (4,)
    s = N.define("vec_scale", shape=(2,), spelling=TOY)
    assert s.param_shapes == ((2,), None) and s.ret_shape == (2,) and [t for t, _ in s.params] == ["S2", "R"]

def test_cells_lists_a_values_components_row_major():
    assert N.cells(None) == [""]
    assert N.cells((3,)) == ["v[0]", "v[1]", "v[2]"]
    assert N.cells((2, 2)) == ["m[0][0]", "m[0][1]", "m[1][0]", "m[1][1]"]

def test_tag_and_check_shape_are_the_public_shape_vocabulary():
    assert N.tag((3,)) == "vec3" and N.tag((2, 3)) == "mat2x3"
    with pytest.raises(ValueError):
        N.check_shape((0,))
    with pytest.raises(ValueError):
        N.tag((1, 2, 3))

def test_renderers_use_only_public_numerics_names():
    from aether_dsc import msl_core
    for mod in (C, msl_core):
        src = Path(mod.__file__).read_text()
        assert "_numerics._" not in src, mod.__name__
        for names in re.findall(r"from \._numerics import (.+)", src):
            assert not any(n.strip().startswith("_") for n in names.split(",")), (mod.__name__, names)
        assert "vec{" not in src and "mat{" not in src, mod.__name__  # a shape is named once, by _numerics.tag

def test_a_bare_int_shape_is_a_value_error():
    for kind in ("vec_dot", "mat_sum"):
        with pytest.raises(ValueError):
            N.define(kind, shape=3, spelling=TOY)
    with pytest.raises(ValueError):
        N.define("mat_mm", shape=(2, 3), shape2=3, spelling=TOY)

def test_def_records_its_spelling():
    assert N.define("vec_dot", shape=(3,), spelling=TOY).spelling is TOY

def test_registry_memoises_first_and_emits_deps_first_by_rank():
    r = N.Registry()
    a = r.add(N.Item("f", "F1", ("s",), ()), 1)
    assert r.add(N.Item("f", "F2", ("s",), ()), 1) is a and r.items["f"].text == "F1"  # the first registration wins
    r.add(N.Item("s", "S", (), ()), 0)
    assert r.order(["f"]) == ["s", "f"]
    with pytest.raises(KeyError):
        r.order(["nope"])

def test_both_renderers_keep_their_items_in_a_numerics_registry():
    from aether_dsc import msl_core
    assert isinstance(C._REGISTRY_, N.Registry) and isinstance(msl_core._REGISTRY_, N.Registry)
    assert C._REGISTRY is C._REGISTRY_.items and msl_core._REGISTRY is msl_core._REGISTRY_.items

def test_both_renderers_share_one_item_type_and_registry_entry_point():
    from aether_dsc import msl_core
    assert C.CFunction is N.Item and msl_core.MslItem is N.Item
    r = N.Registry()
    item = N.Item("f", "text", ("s",), ())
    assert r.add(item, 1) is item and r.add(N.Item("f", "other", (), ()), 1) is item

def test_c_core_spells_each_width_with_one_spelling():
    assert C._spelling("f32") is C._spelling("f32") and C._spelling("f64") is not C._spelling("f32")

def test_kinds_are_c_cores_kinds():
    assert N.kinds() == C.kinds() and len(N.kinds()) == 66

def test_closure_puts_deps_first_then_sorts_by_rank_stably():
    deps = {"f": ("s2", "t"), "g": ("s1",), "s1": ("t",), "s2": ("t",), "t": ()}
    rank = {"t": 0, "s1": 1, "s2": 1, "f": 2, "g": 2}
    assert N.closure(["f", "g"], deps.__getitem__, rank.__getitem__) == ["t", "s2", "s1", "f", "g"]
    with pytest.raises(KeyError):
        N.closure(["nope"], deps.__getitem__, rank.__getitem__)
