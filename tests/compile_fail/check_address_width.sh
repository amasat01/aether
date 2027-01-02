#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
# Compile gate for the address width of the index family (`aether/typedefs.h`):
#
#   (1) the address type is four bytes by default and eight under RAPTOR_ADDRESS_BITS=64 (two compile arms whose
#       static_asserts state the sizes and the largest offset);
#   (2) the retired switch is refused by name: a build defining AETHER_INDEX_T stops with a diagnostic that names
#       RAPTOR_ADDRESS_BITS, the way out;
#   (3) a width other than 32 or 64 is refused by the contract's header.
#
# A build at a width is a claim no single test binary can hold (one binary is one width), so the widths are compiled
# here, side by side. g++ or clang++, CPP_MODE, no CUDA toolchain.
#
# Needs the raptor wing's generated header (`AETHER_FACTS_DIR`, the directory holding `raptor_facts.h`) and the
# contract's integer header (`AETHER_INTEGERS_DIR`, the directory holding `raptor_integers.h`).

set -uo pipefail

REPO_ROOT="${1:-${AETHER_REPO_ROOT:-}}"
if [[ -z "${REPO_ROOT}" ]]; then
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

CXX="${CXX:-g++}"
FACTS_DIR="${AETHER_FACTS_DIR:-}"
INTEGERS_DIR="${AETHER_INTEGERS_DIR:-}"
WORK=$(mktemp -d)
trap 'rm -rf "${WORK}"' EXIT

FAIL=0

if ! command -v "${CXX}" > /dev/null 2>&1; then
    echo "WARNING [fatal]: compiler '${CXX}' not found; this gate cannot run"
    exit 1
fi
if [[ ! -f "${FACTS_DIR}/raptor_facts.h" ]]; then
    echo "WARNING [fatal]: set AETHER_FACTS_DIR to the directory holding the raptor" \
         "wing's raptor_facts.h (got '${FACTS_DIR}')" >&2
    exit 1
fi
if [[ ! -f "${INTEGERS_DIR}/raptor_integers.h" ]]; then
    echo "WARNING [fatal]: set AETHER_INTEGERS_DIR to the directory holding the" \
         "contract's raptor_integers.h (got '${INTEGERS_DIR}')" >&2
    exit 1
fi
AETHER_H="${REPO_ROOT}/aether/aether.h"
if [[ ! -f "${AETHER_H}" ]]; then
    echo "WARNING [fatal]: '${AETHER_H}' does not exist; REPO_ROOT is wrong" >&2
    exit 1
fi

# arm <NAME> <fail|compile> <required-stderr-substring-or-'-'> <source file> [extra compiler flags...]
arm() {
    local name="$1" expect="$2" pattern="$3" src="$4"
    shift 4
    local log="${WORK}/arm.log"
    local rc=0

    LC_ALL=C "${CXX}" -std=c++23 -DAETHER_CPP_MODE=1 "$@" -I"${REPO_ROOT}" -I"${INTEGERS_DIR}" \
        -I"${FACTS_DIR}" -include raptor_facts.h -c "${src}" -o "${WORK}/arm.o" > "${log}" 2>&1 || rc=$?

    if [[ "${expect}" == "fail" ]]; then
        if [[ ${rc} -eq 0 ]]; then
            echo "FAIL ${name}: compiled, but must be refused"
            FAIL=1
        elif ! grep -qF -- "${pattern}" "${log}"; then
            echo "FAIL ${name}: refused (rc=${rc}) but the diagnostic does not contain '${pattern}'"
            sed -n '1,20p' "${log}" >&2
            FAIL=1
        else
            echo "PASS ${name}: refused, naming '${pattern}'"
        fi
    elif [[ ${rc} -ne 0 ]]; then
        echo "FAIL ${name}: did not compile (rc=${rc})"
        sed -n '1,40p' "${log}" >&2
        FAIL=1
    else
        echo "PASS ${name}"
    fi
}

# One source, compiled at each width: the sizes it states are the width's.
cat > "${WORK}/width.cpp" <<EOF
#include "${AETHER_H}"
#include <cstdint>
#include <type_traits>
static_assert(std::is_same_v<aether::idx_t, raptor_address_t>);
static_assert(std::is_unsigned_v<aether::idx_t>);
static_assert(sizeof(aether::idx_t) == EXPECTED_BYTES);
static_assert(sizeof(aether::dims_t) == EXPECTED_BYTES);
static_assert(sizeof(aether::offset_t) == EXPECTED_BYTES);
static_assert(aether::index_bytes == EXPECTED_BYTES);
static_assert(aether::offset_max == (EXPECTED_BYTES == 8 ? UINT64_MAX : UINT64_C(0xFFFFFFFF)));
EOF
cat > "${WORK}/umbrella.cpp" <<EOF
#include "${AETHER_H}"
EOF

echo "address width gate (${CXX}), repo root: ${REPO_ROOT}"
arm "the address type is four bytes by default" compile - "${WORK}/width.cpp" -DEXPECTED_BYTES=4
arm "the address type is eight bytes under RAPTOR_ADDRESS_BITS=64" compile - "${WORK}/width.cpp" \
    -DEXPECTED_BYTES=8 -DRAPTOR_ADDRESS_BITS=64
arm "the retired switch is refused by name" fail "AETHER_INDEX_T is retired: the address width is set by RAPTOR_ADDRESS_BITS" "${WORK}/umbrella.cpp" \
    "-DAETHER_INDEX_T=std::uint64_t"
arm "an address width of 48 bits is refused" fail "RAPTOR_ADDRESS_BITS is 32 or 64" "${WORK}/umbrella.cpp" \
    -DRAPTOR_ADDRESS_BITS=48

if [[ "${FAIL}" -ne 0 ]]; then
    echo "ADDRESS WIDTH GATE: RED"
    exit 1
fi
echo "ADDRESS WIDTH GATE: GREEN"
