#!/bin/sh
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# Runs the linalg suite built with contraction on (aether_linalg_contracted) and fails unless it ran tests and all passed.
# Usage: tests/check_contracted.sh BINARY
bin=${1:?binary}
log=$(mktemp)
trap 'rm -f "$log"' EXIT
"$bin" > "$log" 2>&1
rc=$?
tail -3 "$log"
[ "$rc" -eq 0 ] || { echo "RED: $bin exited with rc $rc"; exit 1; }
grep -Eq '^\[  PASSED  \] [1-9][0-9]* test' "$log" || { echo "RED: $bin ran no test"; exit 1; }
echo "GREEN: the linalg suite with contraction on"
