#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# Configure, build and run the MSL core check (see CMakeLists.txt beside this).
#
# Usage: tests/msl_core/run.sh [--clean] [--build-only] [cmake -D args...]
#   --clean       remove tests/msl_core/build first
#   --build-only  configure and build, do not run
#   anything else is passed to the configure step, e.g.
#   -DMETAL_CPP_DIR=/path/to/metal-cpp (else Apple's zip is fetched),
#   -DXCODE_DEVELOPER_DIR=/path/to/Xcode.app/Contents/Developer (else found via msl_core.metal_compiler()),
#   -DMSL_CORE_OFFLINE=OFF (runtime compilation only)
# The build runs `msl_core_check --self-test` before the GPU.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$here/build"
clean=0
build_only=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) clean=1; shift ;;
    --build-only) build_only=1; shift ;;
    *) break ;;
  esac
done

if [[ $clean -eq 1 ]]; then
  rm -rf "$build"
fi

generator=()
if command -v ninja >/dev/null 2>&1 && [[ ! -f "$build/CMakeCache.txt" ]]; then
  generator=(-G Ninja)
fi
cmake -S "$here" -B "$build" ${generator[@]+"${generator[@]}"} "$@"  # bash 3.2: empty array under set -u
cmake --build "$build"

if [[ $build_only -eq 1 ]]; then
  exit 0
fi
"$build/msl_core_check" --self-test
args=("$build/gen/check_kernels.metal")
if [[ -f "$build/check_kernels.metallib" ]]; then
  args+=("$build/check_kernels.metallib")
fi
exec "$build/msl_core_check" "${args[@]}"
