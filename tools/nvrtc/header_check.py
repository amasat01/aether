#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The NVRTC-clean gate: every header of the manifest compiles under NVRTC with zero diagnostics, in one translation
unit that includes them all, served from this checkout (never from disk paths NVRTC chooses itself).

    python tools/nvrtc/header_check.py [--facts-dir DIR] [--integers-dir DIR] [--verbose]

``--facts-dir`` names the folder holding ``raptor_facts.h`` (the facts header of a raptor wing); it is served and included
first, as every real compile does. ``--integers-dir`` names the folder holding ``raptor_integers.h`` (the IR contract's
integer header, which aether's type definitions include); it is served under that name. Exit 0 means clean; 1 means at least one diagnostic (a warning counts); an environment
failure (no NVRTC binding, no CCCL) raises. Needs ``cuda-bindings``, ``nvidia-cuda-nvrtc-cu12`` and
``nvidia-cuda-cccl-cu12`` (or a CUDA toolkit for CCCL); the compile itself needs no GPU.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The seven NVRTC compatibility shims — see ``aether/rtc/``'s own files for the served text.
RTC_SHIM_NAMES = ("cstddef", "cstdint", "type_traits", "utility", "concepts",
                   "cmath", "atomic")

#: NVRTC options measured to compile cleanly: c++20 device standard, this
#: box's default arch (P2000 = sm_61), ``-default-device`` so a bare
#: ``AETHER_DEVICE()``-qualified free function needs no
#: ``extern "C" __global__`` wrapper to be reachable from the probe TU.
NVRTC_OPTIONS = ["-std=c++20", "-arch=compute_61", "-default-device"]

#: The committed manifest: the ``aether/...`` paths claimed to be NVRTC-clean. A directory walk is deliberately not the
#: source of truth (see the manifest's own header): the claim grows one evidenced line at a time.
MANIFEST = Path(__file__).resolve().parent / "clean_headers.txt"

#: The raptor wing's generated header every aether linalg / geometry compile includes first (CMake: AETHER_FACTS_DIR).
FACTS_HEADER = "raptor_facts.h"
#: The IR contract's integer header, which ``aether/typedefs.h`` includes by this name.
INTEGERS_HEADER = "raptor_integers.h"
#: The C name of the fixed-width integer header, which the integer header includes.
C_STDINT = "stdint.h"


def manifest_paths() -> list[str]:
    """The manifest's ``aether/...`` entries: comments (``#``) and blank lines skipped, in committed order."""
    lines = MANIFEST.read_text().splitlines()
    return [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def repo_headers(aether_root: Path, rtc_dir: Path) -> dict[str, bytes]:
    """Every manifested ``aether/...`` file under ``aether_root``, plus the
    seven ``rtc/<name>`` shims under ``rtc_dir``, keyed by the name they are served under. Raises ``FileNotFoundError`` naming the missing
    file; never silently returns fewer headers than the manifest promises."""
    headers: dict[str, bytes] = {}
    for rel in manifest_paths():
        f = aether_root / rel
        if not f.is_file():
            raise FileNotFoundError(
                f"{MANIFEST} lists {rel!r}, which does not exist under {aether_root}")
        headers[rel] = f.read_bytes()
    for name in RTC_SHIM_NAMES:
        f = rtc_dir / name
        if not f.is_file():
            raise FileNotFoundError(f"NVRTC shim missing: {f}")
        headers[f"rtc/{name}"] = f.read_bytes()
    return headers


def _default_options(nvrtc) -> list[str]:
    """:data:`NVRTC_OPTIONS` with ``-arch`` set to the oldest architecture the
    loaded NVRTC supports (``nvrtcGetSupportedArchs``): ``compute_61`` on a
    CUDA 12.x NVRTC, ``compute_75`` on CUDA 13, whose NVRTC dropped the older
    targets. Falls back to the constant when the query is unavailable."""
    try:
        err, archs = nvrtc.nvrtcGetSupportedArchs()
        oldest = min(int(a) for a in archs)
    except Exception:
        return list(NVRTC_OPTIONS)
    return [f"-arch=compute_{oldest}" if o.startswith("-arch=") else o
            for o in NVRTC_OPTIONS]


def _loaded_nvrtc_root() -> str | None:
    """The toolkit root (the directory above ``lib``/``lib64``) of the
    ``libnvrtc`` this process has loaded, or ``None`` when none is mapped."""
    try:
        from cuda.bindings import nvrtc  # noqa: F401  (loads the library)
    except Exception:
        pass
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split(None, 5)[-1].strip() if line.count(" ") >= 5 else ""
                if "/libnvrtc.so" in path or "/libnvrtc-" in path:
                    lib = Path(path).resolve().parent
                    while lib.name in ("lib", "lib64", "x86_64-linux", "sbsa-linux",
                                       "aarch64-linux") or lib.parent.name == "targets":
                        lib = lib.parent
                    return str(lib.parent if lib.name == "targets" else lib)
    except OSError:
        pass
    return None


def cccl_include_dir() -> str:
    """Where ``<cuda/std/...>`` lives: the ``nvidia-cuda-cccl-cu12`` wheel's
    ``include/`` directory when it is installed, else a CUDA toolkit's own
    headers. Every CUDA 12.x/13 toolkit ships CCCL, either in a flat
    ``include/`` (CUDA 13: ``include/cccl/``) or in NVIDIA's
    ``targets/<arch>-linux/include/`` layout (a
    conda toolkit has only the latter). Toolkit roots are tried in order:
    the root of the loaded NVRTC, ``$CUDA_PATH``, ``$CONDA_PREFIX``, the toolkit holding the ``nvcc`` on
    ``PATH``, then ``/usr/local/cuda``.

    ``importlib.util.find_spec`` on a DOTTED name imports the PARENT first
    (``nvidia``) to look inside it, and raises ``ModuleNotFoundError`` rather
    than returning ``None`` when that parent does not exist at all — the
    exact shape of a box with no ``nvidia-cuda-*`` wheel installed to create
    the ``nvidia`` namespace package at all. That is a "not installed"
    answer, the same as the wheel existing but lacking ``cuda_cccl``, so it
    is caught here rather than left to crash a caller that only wanted to
    know whether the wheel is there."""
    try:
        spec = importlib.util.find_spec("nvidia.cuda_cccl")
    except ModuleNotFoundError:
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidate = Path(loc) / "include"
            if (candidate / "cuda" / "std").is_dir():
                return str(candidate)
    for candidate in _toolkit_include_dirs():
        if (candidate / "cuda" / "std").is_dir():
            return str(candidate)
    raise RuntimeError(
        "no CCCL include directory found: install nvidia-cuda-cccl-cu12 or "
        "set $CUDA_PATH to a toolkit whose include/cuda/std exists")


def _toolkit_include_dirs() -> list[Path]:
    """Candidate toolkit include directories for :func:`cccl_include_dir`,
    most specific first: for each toolkit root, its flat ``include/``, then
    ``targets/<arch>-linux/include/`` (this machine's arch first, then any
    other ``targets/*-linux`` the toolkit carries, e.g. ``sbsa-linux``)."""
    roots = [_loaded_nvrtc_root(), os.environ.get("CUDA_PATH"),
             os.environ.get("CONDA_PREFIX")]
    nvcc = shutil.which("nvcc")
    if nvcc:
        roots.append(str(Path(nvcc).resolve().parent.parent))
    roots.append("/usr/local/cuda")
    dirs: list[Path] = []
    for root in dict.fromkeys(r for r in roots if r):
        base = Path(root)
        targets = base / "targets"
        own = targets / f"{platform.machine()}-linux" / "include"
        others = sorted(targets.glob("*-linux/include")) if targets.is_dir() else []
        flat = [base / "include", own, *others]
        # CUDA 13 moved CCCL into an ``include/cccl`` subdirectory.
        for d in [p for x in flat for p in (x / "cccl", x)]:
            if d not in dirs:
                dirs.append(d)
    return dirs


def served_name(entry_name: str) -> str:
    """The name NVRTC is asked to resolve for a manifest entry: what a REAL
    ``#include`` directive spells. ``aether/...`` entries are
    ``#include``d by that exact prefixed name, so they serve unchanged; an
    ``rtc/<std name>`` shim is never included by that stored path itself — it
    satisfies aether's own plain ``#include <cstdint>`` et al., so it must be
    offered under the bare std name with the ``rtc/`` storage prefix
    stripped (NVRTC's header lookup is an exact string match)."""
    return entry_name.split("/", 1)[1] if entry_name.startswith("rtc/") else entry_name


def check_headers_nvrtc_clean(headers: Mapping[str, bytes], *,
                               cccl_include: str | None = None,
                               options: list[str] | None = None,
                               facts_header: bytes | None = None,
                               integers_header: bytes | None = None,
                               ) -> list[str]:
    """Compile ONE synthetic TU ``#include``-ing every TOP-LEVEL name in
    ``headers`` (sorted, for a reproducible diagnostic order) through NVRTC,
    serving every name from ``headers`` itself — never from disk — under its
    :func:`served_name`. Only ``aether/...`` entries are ``#include``d
    directly; ``rtc/...`` shims are reachable only indirectly, exactly as real aether source reaches them.

    ``facts_header`` is the content of a raptor wing's ``raptor_facts.h``:
    served under that name and included FIRST, as every real compile
    includes it before aether. It is an input of the compile, not a header under test.
    ``integers_header`` is the content of the IR contract's ``raptor_integers.h``, served under that name for the
    headers that include it; an input of the compile too.

    Returns the NVRTC log's diagnostic lines (empty means the claim holds);
    raises only on an environment failure (no NVRTC binding, no CCCL) that
    is not itself the thing under test.
    """
    from cuda.bindings import nvrtc  # function-local: only a real check pays for this

    cccl_include = cccl_include or cccl_include_dir()
    opts = list(options or _default_options(nvrtc)) + [f"-I{cccl_include}"]
    served = dict(headers)
    if facts_header is not None:
        served[FACTS_HEADER] = facts_header
    if integers_header is not None:
        served[INTEGERS_HEADER] = integers_header
        # the integer header is a C header and includes <stdint.h>, which NVRTC does not have: the cstdint shim
        # answers that name too, as every real runtime compile serves it.
        served[C_STDINT] = headers["rtc/cstdint"]
    names = sorted(served)
    top_level = [n for n in sorted(headers)
                 if not n.startswith("rtc/")]
    src = (f'#include "{FACTS_HEADER}"\n' if facts_header is not None else "")
    src += "".join(f'#include "{n}"\n' for n in top_level)
    src += "\n// reachability only — the TU need not use anything.\n"

    _, prog = nvrtc.nvrtcCreateProgram(
        src.encode(), b"header_check.cu",
        len(names), [served[n] for n in names],
        [(n if n in (FACTS_HEADER, INTEGERS_HEADER, C_STDINT) else served_name(n)).encode() for n in names])
    try:
        nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
        _, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        log_buf = bytearray(log_size)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log = bytes(log_buf).decode(errors="replace").rstrip("\x00")
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    return [line for line in log.splitlines()
            if line.strip() and not _is_target_deprecation_notice(line)]


def _is_target_deprecation_notice(line: str) -> bool:
    """NVRTC 12.x warns that pre-sm_75 targets are deprecated. That notice is about
    the toolkit's support window for the chosen ``-arch``, not about the headers
    under test, so it never counts against the NVRTC-clean claim."""
    return "Architectures prior to" in line and "are deprecated" in line


def main(argv: list[str] | None = None) -> int:
    """Run the gate on this checkout's manifest; print GREEN, or every diagnostic line and return 1."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--facts-dir", type=Path, help="folder holding raptor_facts.h, included first")
    ap.add_argument("--integers-dir", type=Path, help="folder holding raptor_integers.h, served by that name")
    ap.add_argument("--verbose", action="store_true", help="print every header name before compiling")
    args = ap.parse_args(argv)

    headers = repo_headers(REPO_ROOT, REPO_ROOT / "rtc")
    facts = None
    if args.facts_dir is not None:
        facts_file = args.facts_dir / FACTS_HEADER
        if not facts_file.is_file():
            raise FileNotFoundError(f"{FACTS_HEADER} is not in {args.facts_dir}; point --facts-dir at a raptor wing's cards folder")
        facts = facts_file.read_bytes()
    integers = None
    if args.integers_dir is not None:
        integers_file = args.integers_dir / INTEGERS_HEADER
        if not integers_file.is_file():
            raise FileNotFoundError(f"{INTEGERS_HEADER} is not in {args.integers_dir}; point --integers-dir at the IR contract's include folder")
        integers = integers_file.read_bytes()
    if args.verbose:
        for name in sorted(headers):
            print(f"  header: {name}")
        print(f"{len(headers)} headers, NVRTC options: {NVRTC_OPTIONS}")

    diagnostics = check_headers_nvrtc_clean(headers, facts_header=facts, integers_header=integers)
    if diagnostics:
        print(f"RED: {len(diagnostics)} NVRTC diagnostic line(s) (zero required):", file=sys.stderr)
        for line in diagnostics:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"GREEN: {len(headers)} headers compile under NVRTC with zero diagnostics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
