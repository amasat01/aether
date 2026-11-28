# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
import functools, os, re, shutil, subprocess
import pytest
from aether_dsc import _numerics as N
from aether_dsc import c_core as C
from aether_dsc import msl_core as M

_VEC = ("vec_dot", "vec_norm", "vec_sum", "vec_cross", "vec_add", "vec_sub", "vec_mul", "vec_cwise_div",
        "vec_scale", "vec_div_s", "vec_min", "vec_max", "vec_pow", "vec_neg", "vec_abs", "vec_sqrt",
        "vec_rsqrt", "vec_exp", "vec_log", "vec_sin", "vec_cos", "vec_tan", "vec_tanh", "vec_asin",
        "vec_acos", "vec_atan")
_MAT = tuple("mat_" + k[4:] for k in _VEC if k not in ("vec_dot", "vec_norm", "vec_sum", "vec_cross")) + (
    "mat_sum", "mat_mv", "mat_transpose")
_NO_SHAPE = ("quat_mul", "quat_conj", "quat_recip", "quat_rotate", "quat_as_pure", "quat_as_vec3",
             "rsqrt", "sign", "clip", "remainder", "ray_tri", "ray_aabb", "ray_sphere")
# one (kind, shape, shape2) per kind: every family, every libm name
ONE_PER_KIND = ([(k, (3,), None) for k in _VEC] + [(k, (2, 3), None) for k in _MAT]
                + [("mat_mm", (2, 3), (3, 2)), ("vec_outer", (2,), (3,))] + [(k, None, None) for k in _NO_SHAPE])


def _cxx():
    return os.environ.get("CXX", "c++")


def _all():
    return [M.function(k, shape=sh, shape2=sh2).name for k, sh, sh2 in ONE_PER_KIND]


def test_one_per_kind_covers_every_kind():
    assert sorted(k for k, _, _ in ONE_PER_KIND) == sorted(N.kinds())


def test_prelude_pins_safe_math_then_no_contraction_in_source():
    p = M.prelude()
    assert p.startswith("// aether-msl/1:") and M.MSL_VERSION == "aether-msl/1"
    # Metal's default math mode is fast; math_mode(safe) resets contraction, so it must come first
    assert "#if defined(__METAL_VERSION__)\n#pragma METAL fp math_mode(safe)\n#endif\n" in p
    assert "#include <metal_stdlib>\nnamespace aether::msl { namespace libm = metal::precise; }\n" in p
    assert "#if defined(__clang__)\n#pragma clang fp contract(off)\n#endif\n" in p  # Metal's compiler is clang
    assert p.index("math_mode(safe)") < p.index("contract(off)")
    assert "#pragma once" not in p


def test_prelude_is_self_contained(tmp_path):
    tu = tmp_path / "prelude.cpp"
    tu.write_text(M.prelude() + "int probe = 0;\n")
    r = subprocess.run([_cxx(), "-std=c++17", "-Wall", "-Werror", "-fsyntax-only", str(tu)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_two_emits_paste_into_one_source(tmp_path):
    a = M.emit([M.function("vec_dot", shape=(3,)).name])
    b = M.emit([M.function("vec_norm", shape=(4,)).name, M.function("vec_dot", shape=(3,)).name])
    tu = tmp_path / "twice.cpp"
    tu.write_text(a + b + "float probe(aether::msl::vec4 v) { return aether::msl::vec4_norm(v); }\n")
    r = subprocess.run([_cxx(), "-std=c++17", "-Wall", "-Werror", "-ffp-contract=off", "-fsyntax-only", str(tu)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_metal_compiler_falls_back_when_developer_dir_has_no_metal(monkeypatch):
    # the nix shell's DEVELOPER_DIR names an SDK without `metal`; the CLT is the same shape of thing
    monkeypatch.setenv("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    mc = M.metal_compiler()
    if mc is None:
        pytest.skip("Xcode Metal Toolchain not installed")
    assert mc[1]["DEVELOPER_DIR"] != "/Library/Developer/CommandLineTools" and "SDKROOT" not in mc[1]


def test_metal_compiler_honours_a_developer_dir_that_has_metal(monkeypatch):
    mc = M.metal_compiler()
    if mc is None:
        pytest.skip("Xcode Metal Toolchain not installed")
    monkeypatch.setenv("DEVELOPER_DIR", mc[1]["DEVELOPER_DIR"])
    monkeypatch.setattr(M.subprocess, "run", _refusing_xcode_select(M.subprocess.run))  # must not need xcode-select
    assert M.metal_compiler()[1]["DEVELOPER_DIR"] == mc[1]["DEVELOPER_DIR"]


def _refusing_xcode_select(real_run):
    def run(argv, **kw):
        assert argv[0] != "/usr/bin/xcode-select", "a DEVELOPER_DIR with a usable metal must be taken as given"
        return real_run(argv, **kw)
    return run


def test_metal_compiler_is_none_when_a_probe_hangs(monkeypatch):
    seen = []

    def hang(argv, **kw):
        seen.append(kw.get("timeout"))
        raise M.subprocess.TimeoutExpired(argv, kw.get("timeout"))
    monkeypatch.setattr(M.subprocess, "run", hang)
    monkeypatch.setattr(M.os.path, "exists", lambda p: True)
    monkeypatch.setenv("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    assert M.metal_compiler() is None
    assert seen and all(t is not None and t > 0 for t in seen)


def test_prelude_banner_carries_msl_version(monkeypatch):
    monkeypatch.setattr(M, "MSL_VERSION", "aether-msl/9")
    assert M.prelude().startswith("// aether-msl/9:")


def test_metal_compiler_does_not_reprobe_the_same_developer_dir(monkeypatch):
    calls = []

    def run(argv, **kw):
        calls.append(argv[0])
        if argv[0] == "/usr/bin/xcode-select":
            return M.subprocess.CompletedProcess(argv, 0, "/X\n", "")
        return M.subprocess.CompletedProcess(argv, 1, b"", b"")  # metal not usable under /X
    monkeypatch.setattr(M.subprocess, "run", run)
    monkeypatch.setattr(M.os.path, "exists", lambda p: True)
    monkeypatch.setenv("DEVELOPER_DIR", "/X")
    assert M.metal_compiler() is None
    assert calls.count("/usr/bin/xcrun") == 1


def test_metal_compiler_compares_developer_dirs_by_real_path(monkeypatch):
    calls = []

    def run(argv, **kw):
        calls.append(argv[0])
        if argv[0] == "/usr/bin/xcode-select":
            return M.subprocess.CompletedProcess(argv, 0, "/X\n", "")
        return M.subprocess.CompletedProcess(argv, 1, b"", b"")
    monkeypatch.setattr(M.subprocess, "run", run)
    monkeypatch.setattr(M.os.path, "exists", lambda p: True)
    monkeypatch.setenv("DEVELOPER_DIR", "/X/")  # same dir, trailing slash
    assert M.metal_compiler() is None and calls.count("/usr/bin/xcrun") == 1


def test_metal_compiler_is_none_without_xcode(monkeypatch):
    monkeypatch.setattr(M.os.path, "exists", lambda p: False)
    assert M.metal_compiler() is None


def test_function_is_the_c_body_respelled():
    m, c = M.function("vec_norm", shape=(3,)), C.function("vec_norm", shape=(3,), width="f32")
    assert m.name == "vec3_norm" and m.libm == ("libm::sqrt",) and m.deps == ("vec3",)
    assert m.text.startswith("#ifndef AETHER_MSL_VEC3_NORM\n#define AETHER_MSL_VEC3_NORM\n"
                             "// aether-msl: vec_norm (3,) aether-msl/1\n") and m.text.endswith("}\n#endif\n")
    assert "inline float vec3_norm(vec3 a)" in m.text and "libm::sqrt(" in m.text
    body = m.text.split("{", 1)[1].removesuffix("#endif\n")  # the MSL item ends with its guard
    assert body.replace("libm::sqrt", "sqrtf") == c.text.split("{", 1)[1]


def test_libm_is_spelled_as_the_text_calls_it():  # the same convention as CFunction.libm ("sqrtf")
    m = M.function("remainder")
    assert m.libm == ("libm::copysign", "libm::fmod") and all(f"{n}(" in m.text for n in m.libm)
    c = C.function("remainder", width="f32")
    assert c.libm == ("copysignf", "fmodf") and all(f"{n}(" in c.text for n in c.libm)


def test_fused_or_fast_flags_arithmetic_but_not_precise_calls():
    assert M.fused_or_fast("  %1 = fmul float %a, %b\n  %2 = tail call fast float @air.sqrt.f32(float %1)\n") is None
    assert M.fused_or_fast("  %1 = fmul fast float %a, %b\n") == "%1 = fmul fast float %a, %b"
    assert M.fused_or_fast("  %1 = fadd reassoc nsz float %a, %b\n").startswith("%1 = fadd reassoc")
    assert "fmuladd" in M.fused_or_fast("  %1 = call float @llvm.fmuladd.f32(float %a, float %b, float %c)\n")
    # comparisons and selects carry flags too; nnan on fcmp is what would fold clip's `x != x` away
    assert M.fused_or_fast("  %c = fcmp nnan une float %x, %x\n") == "%c = fcmp nnan une float %x, %x"
    assert M.fused_or_fast("  %r = select nnan i1 %c, float %a, float %b\n").startswith("%r = select nnan")
    assert M.fused_or_fast("  %c = fcmp une float %x, %x\n  %r = select i1 %c, float %a, float %b\n") is None
    # Metal's own fused intrinsic, whatever flags the call carries
    assert "air.fma" in M.fused_or_fast("  %1 = tail call fast float @air.fma.f32(float %a, float %b, float %c)\n")
    assert M.fused_or_fast("  %1 = frem fast float %a, %b\n").startswith("%1 = frem fast")


def test_render_refuses_a_def_that_only_differs_in_libm():
    fast = N.Spelling(real="float", struct=N.tag, libm=lambda n: "metal::fast::" + n)
    before = dict(M._REGISTRY)
    with pytest.raises(ValueError, match="not spelled for Metal"):
        M.render(N.define("vec_norm", shape=(5,), spelling=fast))
    assert M._REGISTRY == before


def test_pragmas_head_every_emit_outside_any_guard():
    s = M.emit([M.function("vec_dot", shape=(3,)).name])
    head = s[:s.index("#ifndef")]  # everything before the first include guard
    assert "#pragma METAL fp math_mode(safe)" in head and "#pragma clang fp contract(off)" in head
    assert head.index("math_mode(safe)") < head.index("contract(off)")


def test_a_second_paste_after_a_fast_math_restore_is_strict_again(tmp_path):
    source = (M.emit([M.function("vec_dot", shape=(3,)).name])
              + "#pragma METAL fp math_mode(fast)\n#pragma clang fp contract(on)\n"
              + M.emit([M.function("vec_norm", shape=(4,)).name])
              + "kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
                " aether::msl::vec4 v = {{a[i], a[i+1], a[i+2], a[i+3]}}; a[i] = aether::msl::vec4_norm(v); }\n")
    ir = _metal_ir(tmp_path, source)
    if ir is None:
        pytest.skip("Xcode Metal Toolchain not installed (xcodebuild -downloadComponent MetalToolchain)")
    assert M.fused_or_fast(ir) is None


def test_render_refuses_a_def_spelled_for_another_language():
    c_spelled = N.define("vec_sum", shape=(7,), spelling=N.Spelling(real="double", struct=lambda sh: "cvec", libm=str))
    before = dict(M._REGISTRY)
    with pytest.raises(ValueError, match="not spelled for Metal"):
        M.render(c_spelled)
    assert M._REGISTRY == before  # nothing was registered on the way to the error


def test_define_surfaces_the_msl_spelled_def_and_render_registers_it():
    d = M.define("mat_mv", shape=(2, 3))
    assert d.ret == "vec2" and d.params == (("mat2x3", "m"), ("vec3", "v")) and d.param_shapes == ((2, 3), (3,))
    assert M.render(d) is M.function("mat_mv", shape=(2, 3))  # one registry entry, whichever way it is reached


def test_struct_is_a_plain_float_struct():
    assert M.struct((3,)).text == "#ifndef AETHER_MSL_VEC3\n#define AETHER_MSL_VEC3\nstruct vec3 { float v[3]; };\n#endif\n"
    assert "struct mat2x3 { float m[2][3]; };\n" in M.struct((2, 3)).text


def test_emit_wraps_structs_then_functions_in_the_namespace():
    s = M.emit([M.function("mat_mv", shape=(2, 3)).name])
    body = s[len(M.prelude()):]
    assert body.index("namespace aether::msl {") < body.index("struct mat2x3") < body.index("inline vec2 mat2x3_mv")
    assert s.endswith("} // namespace aether::msl\n")


def test_output_stays_inside_msl():
    s = M.emit(_all())
    assert not re.search(r"\bdouble\b|aether_c_|using namespace", s)


def test_compiles_as_host_cpp17(tmp_path):
    tu = tmp_path / "host.cpp"
    tu.write_text(M.emit(_all()))
    r = subprocess.run([_cxx(), "-std=c++17", "-Wall", "-Werror", "-ffp-contract=off", "-fsyntax-only", str(tu)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _is_gcc(cxx):  # by the preprocessor, not the version banner: Ubuntu's g++-13 prints no "GCC"
    r = subprocess.run([cxx, "-dM", "-E", "-x", "c++", os.devnull], capture_output=True, text=True)
    return r.returncode == 0 and "__GNUC__" in r.stdout and "__clang__" not in r.stdout


def _gcc():  # a real GCC g++ ($AETHER_TEST_GXX, else $CXX, else g++, whichever is GCC), or None
    for gxx in (os.environ.get("AETHER_TEST_GXX"), os.environ.get("CXX"), shutil.which("g++")):
        if gxx and _is_gcc(gxx):
            return gxx
    return None


def test_gcc_detection_uses_the_preprocessor():
    if shutil.which("clang++"):
        assert not _is_gcc("clang++")
    gxx = _gcc()
    if gxx is None:
        pytest.skip("no GCC g++ (set AETHER_TEST_GXX or CXX)")
    out = subprocess.run([gxx, "-dM", "-E", "-x", "c++", os.devnull], capture_output=True, text=True).stdout
    assert "__GNUC__" in out and "__clang__" not in out  # clang defines __GNUC__ too; _is_gcc must reject it


def test_compiles_as_host_cpp17_with_gcc(tmp_path):  # CI's c++ is GCC
    gxx = _gcc()
    if gxx is None:
        pytest.skip("no GCC g++ (set AETHER_TEST_GXX)")
    tu = tmp_path / "host.cpp"
    tu.write_text(M.emit(_all()))
    r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Werror", "-ffp-contract=off", "-fsyntax-only", str(tu)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


_PROBE_KERNEL = (
    "kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
    " aether::msl::vec3 v = {{a[i], a[i+1], a[i+2]}};"
    " aether::msl::mat2x3 m = {{{a[i], a[i+1], a[i+2]}, {a[i+3], a[i+4], a[i+5]}}};"
    " a[i] = aether::msl::vec3_dot(v, v) + aether::msl::mat2x3_mv(m, v).v[1]; }\n")


@functools.lru_cache(maxsize=None)
def _metal_once():  # one toolchain probe per session for the tests that only use the compiler
    return M.metal_compiler()


def _metal_ir(tmp_path, source):  # the IR of ``source`` compiled with no math flags, or None without the toolchain
    metal = _metal_once()
    if metal is None:
        return None
    argv, env = metal
    src = tmp_path / "k.metal"
    src.write_text(source)
    ir = subprocess.run(argv + ["-std=metal4.0", "-S", "-emit-llvm", str(src), "-o", "-"],
                        env=env, capture_output=True, text=True)
    assert ir.returncode == 0, ir.stderr
    return ir.stdout


@pytest.mark.parametrize("pragma", ["#pragma METAL fp math_mode(safe)\n", "#pragma clang fp contract(off)\n"])
def test_fused_or_fast_fires_on_real_ir_without_either_pragma(tmp_path, pragma):  # negative control
    source = M.emit(_all()) + _PROBE_KERNEL
    assert source.count(pragma) == 1
    ir = _metal_ir(tmp_path, source.replace(pragma, ""))
    if ir is None:
        pytest.skip("Xcode Metal Toolchain not installed (xcodebuild -downloadComponent MetalToolchain)")
    assert M.fused_or_fast(ir) is not None


def test_compiles_as_msl_with_no_flags_and_never_fuses(tmp_path):  # skipped without the Metal toolchain
    if _metal_once() is None:
        pytest.skip("Xcode Metal Toolchain not installed (xcodebuild -downloadComponent MetalToolchain)")
    ir = _metal_ir(tmp_path, M.emit(_all()) + _PROBE_KERNEL)  # no -fno-fast-math: the prelude alone must pin both
    assert M.fused_or_fast(ir) is None
