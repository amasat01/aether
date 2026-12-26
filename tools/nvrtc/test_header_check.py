# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The NVRTC header gate's own logic: where CCCL is found, which NVRTC notices count, and that the facts header reaches
the compile first."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import header_check as _tools


def _hide_cccl_wheel_entirely(monkeypatch):
    """`importlib.util.find_spec("nvidia.cuda_cccl")` as it behaves on a box
    with NO `nvidia-cuda-*` wheel installed at all: the dotted lookup tries
    to import the PARENT (`nvidia`) first and raises `ModuleNotFoundError`
    rather than returning `None`: the shape `cccl_include_dir()` must treat as "not installed"."""
    real = _tools.importlib.util.find_spec

    def fake(name, *a, **k):
        if name == "nvidia.cuda_cccl":
            raise ModuleNotFoundError("simulated: no module named 'nvidia'")
        return real(name, *a, **k)

    monkeypatch.setattr(_tools.importlib.util, "find_spec", fake)


def _hide_cccl_wheel_missing_submodule(monkeypatch):
    """The DIFFERENT "not installed" shape: the `nvidia` namespace package
    exists (some other `nvidia-*` wheel created it) but `cuda_cccl` is not
    one of its submodules — `find_spec` returns `None` here, no raise."""
    real = _tools.importlib.util.find_spec
    monkeypatch.setattr(
        _tools.importlib.util, "find_spec",
        lambda name, *a, **k: None if name == "nvidia.cuda_cccl" else real(name, *a, **k))


def _toolkit(root, include: str):
    d = root / include
    (d / "cuda" / "std").mkdir(parents=True)
    return d


def test_cccl_include_dir_does_not_raise_when_no_nvidia_namespace_package_exists(
        monkeypatch, tmp_path):
    """The actual bug: `find_spec` raising `ModuleNotFoundError` (not
    returning `None`) used to propagate straight out of `cccl_include_dir()`
    instead of being treated as "the wheel is not installed" and falling
    through to the toolkit search below."""
    _hide_cccl_wheel_entirely(monkeypatch)
    want = _toolkit(tmp_path, "include")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    assert _tools.cccl_include_dir() == str(want)


def test_cccl_found_in_a_conda_toolkit_targets_layout(monkeypatch, tmp_path):
    """A conda CUDA toolkit has no flat include/cuda/std; its CCCL lives
    under targets/<arch>-linux/include."""
    _hide_cccl_wheel_missing_submodule(monkeypatch)
    want = _toolkit(tmp_path, f"targets/{_tools.platform.machine()}-linux/include")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    assert _tools.cccl_include_dir() == str(want)


def test_cccl_found_through_conda_prefix_when_cuda_path_is_unset(monkeypatch, tmp_path):
    _hide_cccl_wheel_missing_submodule(monkeypatch)
    want = _toolkit(tmp_path, f"targets/{_tools.platform.machine()}-linux/include")
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))
    assert _tools.cccl_include_dir() == str(want)


def test_cccl_found_in_a_cuda13_include_cccl_layout(monkeypatch, tmp_path):
    """CUDA 13 moved CCCL under include/cccl."""
    _hide_cccl_wheel_missing_submodule(monkeypatch)
    monkeypatch.setattr(_tools, "_loaded_nvrtc_root", lambda: None)
    want = _toolkit(tmp_path, "include/cccl")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    assert _tools.cccl_include_dir() == str(want)


def test_cccl_prefers_a_flat_toolkit_include_over_the_targets_layout(monkeypatch, tmp_path):
    _hide_cccl_wheel_missing_submodule(monkeypatch)
    want = _toolkit(tmp_path, "include")
    _toolkit(tmp_path, f"targets/{_tools.platform.machine()}-linux/include")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    assert _tools.cccl_include_dir() == str(want)


def test_the_target_deprecation_notice_does_not_count_as_a_diagnostic():
    _is_target_deprecation_notice = _tools._is_target_deprecation_notice

    assert _is_target_deprecation_notice(
        "nvrtc: warning: Architectures prior to '<compute/sm>_75' are deprecated and may be "
        "removed in a future release")
    assert not _is_target_deprecation_notice("error: identifier \"foo\" is undefined")


def test_the_gate_compiles_with_the_facts_header_included_first(tmp_path):
    """A header that demands a facts macro compiles clean once the facts header is served and included first, and is a
    diagnostic without it: the facts reach the gate's compile, and only through ``facts_header``."""
    pytest.importorskip("cuda.bindings")
    demands = {"aether/x.h": b"#ifndef RAPTOR_PROBE_FACT\n#error the facts header was not included first\n#endif\n"}
    assert _tools.check_headers_nvrtc_clean(demands, cccl_include=str(tmp_path),
                                            facts_header=b"#define RAPTOR_PROBE_FACT 1\n") == []
    missing = _tools.check_headers_nvrtc_clean(demands, cccl_include=str(tmp_path))
    assert any("the facts header was not included first" in line for line in missing), missing
