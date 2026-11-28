# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests for mint_msl_check.py. Run: PYTHONPATH=dsc:tools/msl_core python3 -m pytest tools/msl_core"""
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from aether_dsc import c_core as C
from aether_dsc import msl_core as S
import mint_msl_check as M

CALLS = M.golden.corpus_calls()


def fns_f32():
    return [C.function(k, shape=sh, shape2=sh2, width="f32").name for k, sh, sh2 in CALLS]


def test_corpus_calls_drive_names_for():
    fns = fns_f32()
    assert [n for n in M.golden.names_for("f32") if "_t" != n[-2:]] == fns
    assert len(fns) == 269


def test_the_tool_reads_shapes_from_the_msl_def():
    s = S.define("mat_mv", shape=(2, 3))
    assert s.stem == "mat2x3_mv" and s.ret_shape == (2,) and s.param_shapes == ((2, 3), (3,)) and s.libm == ()
    r = S.define("remainder")
    assert r.ret_shape is None and r.param_shapes == (None, None) and r.libm == ("copysign", "fmod")
    t = S.define("ray_tri")
    assert t.ret_shape == (4,) and t.param_shapes == ((3,),) * 5 + (None,)


def test_flat_size_and_type_names():
    shapes = (None, (3,), (2, 3))
    assert [M.flat_size(s) for s in shapes] == [1, 3, 6]
    d = S.define("mat_mv", shape=(2, 3))
    assert [M.msl_type(d, s) for s in shapes] == ["float", "aether::msl::vec3", "aether::msl::mat2x3"]
    assert [M.c_type(s) for s in shapes] == ["aether_c_f32_t", "aether_c_f32_vec3_t", "aether_c_f32_mat2x3_t"]


def test_msl_type_is_the_defs_own_spelling_and_registers_nothing():
    from aether_dsc import _numerics as N
    toy = N.define("vec_dot", shape=(7,), spelling=N.Spelling(real="R", struct=lambda sh: "S7", libm=str))
    assert M.msl_type(toy, (7,)) == "aether::msl::S7" and M.msl_type(toy, None) == "R"  # read from the Def
    assert "vec7" not in S._REGISTRY


def test_tiers_are_keyed_to_neutral_libm_names():
    libm = lambda k: S.define(k, shape=(3,)).libm
    assert [M.tier(libm(k)) for k in ("vec_dot", "vec_norm", "vec_min", "vec_exp")] == ["A0", "A1", "A1", "B"]
    counts = Counter(M.tier(S.define(k, shape=sh, shape2=sh2).libm) for k, sh, sh2 in CALLS)
    assert counts == {"A0": 110, "A1": 59, "B": 100}


def test_daz_select_marks_the_functions_whose_libm_selects_or_divides():
    libm = lambda k: S.define(k, shape=(3,)).libm
    assert [M.daz_select(libm(k)) for k in ("vec_min", "vec_max", "vec_add", "vec_sqrt")] == [1, 1, 0, 0]
    assert M.daz_select(S.define("remainder").libm) == 1


def test_tool_reads_no_private_c_core_state_and_parses_no_c_text():
    src = Path(M.__file__).read_text()
    assert "_REGISTRY" not in src and "import re\n" not in src and "static inline" not in src
    assert "repr(" not in src and "_cells" not in src  # shapes and accessors come from Def and _numerics.cells
    assert "Spelling(" not in src  # the tool spells nothing: it reads the Def msl_core renders


def test_generator_is_executable():
    assert os.access(Path(M.__file__), os.X_OK)


def test_table_carries_daz_select(tmp_path):
    M.build(tmp_path)
    t = (tmp_path / "check_table.h").read_text()
    assert "    unsigned daz_select;\n" in t
    assert '"A1", 1u, amc_c_vec3_min, amc_vec3_min}' in t and '"A0", 0u, amc_c_vec3_add, amc_vec3_add}' in t


def test_max_arity_fits_the_table(tmp_path):
    M.build(tmp_path)
    assert "aether_c_f32_ray_tri" in (tmp_path / "check_table.h").read_text()  # 6 params: o, d, a, b, c, tmax
    assert max(len(S.define(k, shape=sh, shape2=sh2).param_shapes) for k, sh, sh2 in CALLS) <= M.MAX_PARAMS


def test_every_function_gets_three_twins(tmp_path):
    n = M.build(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["check_host.c", "check_kernels.metal", "check_msl_host.cpp",
                                                           "check_table.h"]
    host = (tmp_path / "check_msl_host.cpp").read_text()
    wrappers = host.split(M._KERNEL_HOST, 1)[1]  # the one wrapper text, after the macro that shapes it
    assert n == 269 and wrappers.count("AMC_KERNEL(amc_") == n
    assert (tmp_path / "check_kernels.metal").read_text().endswith(wrappers)
    assert (tmp_path / "check_host.c").read_text().count("void amc_c_") == n
    assert f"#define AMC_COUNT {n}" in (tmp_path / "check_table.h").read_text()


def test_generated_host_files_compile(tmp_path):  # with $CC/$CXX, as CI pins them
    M.build(tmp_path)
    c = subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-pedantic", "-Wall", "-Werror",
                        "-Wno-unused-function", "-ffp-contract=off", "-fsyntax-only", "-include", "math.h",
                        str(tmp_path / "check_host.c")], capture_output=True, text=True)
    cpp = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Werror", "-ffp-contract=off",
                          "-fsyntax-only", str(tmp_path / "check_msl_host.cpp")], capture_output=True, text=True)
    assert c.returncode == 0, c.stderr
    assert cpp.returncode == 0, cpp.stderr


def test_every_kernel_compiles_with_no_flags_and_never_fuses(tmp_path):  # skipped without the Metal toolchain
    metal = S.metal_compiler()  # one probe: this file's only use
    if metal is None:
        pytest.skip("Xcode Metal Toolchain not installed (xcodebuild -downloadComponent MetalToolchain)")
    argv, env = metal
    n = M.build(tmp_path)
    # no -fno-fast-math, no -ffp-contract=off: the pasted prelude must carry the contract by itself
    ir = subprocess.run(argv + ["-std=metal4.0", "-S", "-emit-llvm", str(tmp_path / "check_kernels.metal"), "-o", "-"],
                        env=env, capture_output=True, text=True)
    assert ir.returncode == 0, ir.stderr
    assert ir.stdout.count("define void @amc_") == n  # every function is reached from its kernel
    assert S.fused_or_fast(ir.stdout) is None
