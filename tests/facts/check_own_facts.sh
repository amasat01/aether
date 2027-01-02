#!/usr/bin/env bash
# The facts the tests run under are this tree's own: tests/facts/{cpu,cuda}/raptor_facts.h. No gate leg, script or
# docs tool reads them from a sibling checkout, so the gate runs with no raptor path set.
#
# Usage: tests/facts/check_own_facts.sh        (from anywhere; needs make and python3)
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(pwd)
fail=0
say_red() { echo "RED: $1"; fail=1; }

for arm in cpu cuda; do
    header=tests/facts/$arm/raptor_facts.h
    [ -f "$header" ] || { say_red "$header is missing"; continue; }
    grep -q '^#define RAPTOR_LINALG_MAX_DIM 32$' "$header" || say_red "$header does not state RAPTOR_LINALG_MAX_DIM"
    grep -q '^#define RAPTOR_LINALG_TEAM_MAX_DIM 4096$' "$header" || say_red "$header does not state RAPTOR_LINALG_TEAM_MAX_DIM"
    grep -q "^#define RAPTOR_WING_NAME \"$arm\"\$" "$header" || say_red "$header does not name the $arm wing"
done

# every leg that reads facts names this tree's folder, with the sibling path unset
for target in gate-cpp gate-sanitize gate-nvrtc gate-gpu-build; do
    plan=$(env -u RAPTOR_SRC make -n "$target" CUDA_PATH=/nvcc CC=cc CXX=c++ 2>&1) || { say_red "make $target does not plan without RAPTOR_SRC"; continue; }
    case $target in gate-nvrtc | gate-gpu-build) arm=cuda ;; *) arm=cpu ;; esac
    grep -q "$root/tests/facts/$arm" <<<"$plan" || say_red "make $target does not take its facts from tests/facts/$arm"
done

# the raise scripts and the notebook verifier name no folder outside the tree for facts
for file in tests/raise/run.sh tests/raise/round_trip.sh docs/_tools/verify_cpp.py; do
    if grep -q 'wings/cards' "$file"; then say_red "$file reads facts from a sibling checkout"; fi
done
flags=$(env -u AETHER_NB_FACTS_CPU -u AETHER_NB_FACTS_CUDA python3 -I -c "
import sys; sys.path.insert(0, 'docs/_tools')
import verify_cpp
print(*verify_cpp.facts_flags('cpu', '-include'))
" 2>&1) || flags=""
case $flags in *"-I$root/tests/facts/cpu -include raptor_facts.h"*) ;; *) say_red "verify_cpp.facts_flags does not give the cpu facts of this tree (got '$flags')" ;; esac

[ "$fail" = 0 ] && echo "own facts OK"
exit "$fail"
