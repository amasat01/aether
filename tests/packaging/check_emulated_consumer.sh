#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# tests/packaging/check_emulated_consumer.sh: a consumer that includes only <aether/emulated.h> and names only
# `aether::emulated` folds a plane by each of the three folds, packs and unpacks, and reads the widths.
#
# The consumer folds the rows as a device fold does (lifted, joined pairwise in a fixed tree, kept between levels) and
# checks values that are exact in the precision: the sum of a zeroed plane of partials, the largest and the smallest of 1..1000, the round trip of a
# value, and the refusal of a value the precision cannot hold. It also fails if its own text names anything of aether
# but the facade. Needs a C++20 compiler in CXX.
#
# Usage: CXX=<compiler> AETHER_INTEGERS_DIR=<dir holding raptor_integers.h> tests/packaging/check_emulated_consumer.sh
set -eu -o pipefail

: "${CXX:?set CXX to a C++20 compiler}"
: "${AETHER_INTEGERS_DIR:?set AETHER_INTEGERS_DIR to the directory holding raptor_integers.h}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/consumer.cpp" <<'CPP'
#include <aether/emulated.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace em = aether::emulated;

// The value of `rows` by `Fold`, joined pairwise in a fixed tree and kept between levels, as a device fold is.
template<class Fold>
typename Fold::Value fold(std::vector<typename Fold::Row> rows)
{
    while (rows.size() > 1) {
        std::vector<typename Fold::Row> next;
        for (std::size_t i = 0; i < rows.size(); i += 2) {
            typename Fold::Value low = Fold::lift(rows[i]);
            Fold::join(low, i + 1 < rows.size() ? Fold::lift(rows[i + 1]) : Fold::empty());
            next.push_back(Fold::keep(low));
        }
        rows = next;
    }
    return rows.empty() ? Fold::empty() : Fold::lift(rows[0]);
}

int main()
{
    int failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };
    static_assert(em::cell_bytes == sizeof(em::Cell) && em::partial_bytes == sizeof(em::Partial));
    static_assert(em::partial_compensated, "a partial carries its compensation");
    expect(em::cell_bytes == 8, "a cell is 8 bytes");

    // a zeroed plane of partials is a plane of empty sums
    std::vector<em::Partial> sums(1000);
    std::memset(sums.data(), 0, sums.size() * em::partial_bytes);
    std::vector<em::Cell> cells;
    for (int i = 1; i <= 1000; ++i)
        cells.push_back(em::pack(static_cast<double>(i), "row"));
    em::SumFold::Value kept = em::SumFold::lift(em::SumFold::keep(em::SumFold::empty()));
    expect(em::unpack(em::SumFold::cell(kept)) == 0.0, "an empty sum kept and lifted is zero");
    expect(em::unpack(em::SumFold::cell(fold<em::SumFold>(sums))) == 0.0, "the sum of empty partials is zero");
    expect(em::unpack(em::MaxFold::cell(fold<em::MaxFold>(cells))) == 1000.0, "the largest of 1..1000 is 1000");
    expect(em::unpack(em::MinFold::cell(fold<em::MinFold>(cells))) == 1.0, "the smallest of 1..1000 is 1");
    expect(em::unpack(em::MaxFold::cell(em::MaxFold::empty())) < 0.0, "the largest of no rows is below every value");
    expect(em::unpack(em::pack(0.1, "x")) == 0.1, "0.1 round-trips");
    try {
        (void)em::pack(1e300, "the plane x");
        expect(false, "a value outside the precision is refused");
    } catch (const aether::Error& e) {
        expect(std::string(e.what()).rfind("the plane x: ", 0) == 0, "the refusal starts with the caller's name");
    }
    if (failures == 0)
        std::printf("emulated consumer: OK\n");
    return failures == 0 ? 0 : 1;
}
CPP

# the consumer names aether only through the facade
if grep -nE 'banded|Band[A-Z]|BandedReal|aether::(detail|banded)' "$work/consumer.cpp"; then
    echo "FAIL: the consumer names something of aether outside the facade"
    exit 1
fi
"$CXX" -std=c++20 -Wall -Wextra -Werror -DAETHER_CPP_MODE -I"$repo" -I"$AETHER_INTEGERS_DIR" "$work/consumer.cpp" -o "$work/consumer"
"$work/consumer"
