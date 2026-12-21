// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0
#pragma once
// The emulated precision's facade (`aether/emulated.h`) against the code it fronts: every fold, pack and unpack gives the
// bits the banded accumulator, carrier and cell give when called directly, the way a consumer called them before the
// facade. Included by test_EmulatedFacade.cpp (host) and test_EmulatedFacade.cu (host and device).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <aether/aether.h>
#include <aether/emulated.h>

#include "aether/banded/banded.h"

namespace aether_tests {
namespace EmulatedFacadeTest {

namespace em = aether::emulated;
namespace bd = aether::banded;

/// The 64-bit word of a cell.
inline std::uint64_t bits(const em::Cell& c) { return c.toBits(); }

/// The four words of a partial.
inline std::vector<std::uint32_t> bits(const em::Partial& p)
{
    std::uint32_t w[4];
    static_assert(sizeof w == sizeof p);
    std::memcpy(w, &p, sizeof p);
    return { w[0], w[1], w[2], w[3] };
}

/// A reproducible corpus of `n` values spanning several binades and both signs, each one the precision holds.
inline std::vector<double> corpus(std::size_t n)
{
    const aether::random::Generator rng(0xE3017A7Eull);
    const auto draw = rng.uniform<double, 2>(-1.0, 1.0);
    std::vector<double> out;
    for (std::size_t k = 0; k < n; ++k) {
        const aether::SampleIndex i = aether::SampleIndex::make(k);
        out.push_back(draw.get<0>(i) * std::ldexp(1.0, static_cast<int>(40.0 * draw.get<1>(i))));
    }
    return out;
}

/// The partial of the one-term sum of `x`, as a unit's running sum writes it.
inline em::Partial partialOf(double x)
{
    bd::BandAccum a;
    a.addTerm(bd::Band(bd::BandedReal::fromDouble(x)));
    return a.partial();
}

/// The cell `Fold` gives for `rows`, joined pairwise in a fixed tree and kept between levels.
template<class Fold>
em::Cell facadeTree(std::vector<typename Fold::Row> rows)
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
    return Fold::cell(rows.empty() ? Fold::empty() : Fold::lift(rows[0]));
}

TEST(EmulatedFacadeTest, TheWidthsAreTheStoredTypes)
{
    EXPECT_EQ(em::cell_bytes, sizeof(bd::BandedReal));
    EXPECT_EQ(em::cell_bytes, 8u);
    EXPECT_EQ(em::partial_bytes, sizeof(bd::BandPartial));
    EXPECT_TRUE(em::partial_compensated);
}

TEST(EmulatedFacadeTest, TheSumFoldGivesTheAccumulatorsBits)
{
    std::vector<em::Partial> rows;
    for (double x : corpus(4099))
        rows.push_back(partialOf(x));
    // the oracle: the accumulator's own calls, in the same tree
    std::vector<bd::BandPartial> level(rows.begin(), rows.end());
    while (level.size() > 1) {
        std::vector<bd::BandPartial> next;
        for (std::size_t i = 0; i < level.size(); i += 2) {
            bd::BandAccum low = bd::BandAccum::fromPartial(level[i]);
            low.combine(i + 1 < level.size() ? bd::BandAccum::fromPartial(level[i + 1]) : bd::BandAccum{});
            next.push_back(low.partial());
        }
        level = next;
    }
    const bd::BandedReal want = bd::BandAccum::fromPartial(level[0]).toBandedReal();
    EXPECT_EQ(bits(facadeTree<em::SumFold>(rows)), bits(want));
    EXPECT_EQ(bits(em::SumFold::keep(em::SumFold::lift(rows[7]))), bits(bd::BandAccum::fromPartial(rows[7]).partial()));
}

TEST(EmulatedFacadeTest, TheExtremeFoldsGiveTheCarriersCompareBits)
{
    std::vector<em::Cell> rows;
    for (double x : corpus(4099))
        rows.push_back(bd::BandedReal::fromDouble(x));
    for (bool largest : { true, false }) {
        std::vector<bd::BandedReal> level(rows.begin(), rows.end());
        while (level.size() > 1) {
            std::vector<bd::BandedReal> next;
            for (std::size_t i = 0; i < level.size(); i += 2) {
                bd::Band low(level[i]);
                const bd::Band high = i + 1 < level.size() ? bd::Band(level[i + 1])
                                                           : bd::Band(largest ? -__builtin_inff() : __builtin_inff(), 0.0f, 0.0f);
                low = largest ? bd::detail::fmax(low, high) : bd::detail::fmin(low, high);
                next.push_back(bd::BandedReal(low));
            }
            level = next;
        }
        const em::Cell got = largest ? facadeTree<em::MaxFold>(rows) : facadeTree<em::MinFold>(rows);
        EXPECT_EQ(bits(got), bits(level[0])) << (largest ? "largest" : "smallest");
    }
}

TEST(EmulatedFacadeTest, PackAndUnpackAreTheCellsOwnConversions)
{
    for (double x : corpus(512)) {
        EXPECT_EQ(bits(em::pack(x, "x")), bits(bd::BandedReal::fromDouble(x)));
        EXPECT_EQ(em::unpack(em::pack(x, "x")), bd::BandedReal::fromDouble(x).toDouble());
    }
}

/// The refusal `pack` gives `x`, or the empty string when it accepts `x`.
static std::string packRefusal(double x)
{
    try {
        (void)em::pack(x, "plane y");
    } catch (const aether::Error& e) {
        return e.what();
    }
    return {};
}

/// Oracle: the range read off the precision's own exponent window, the value printed with `%.17g` by hand; the sentence
/// names the caller's value and the precision, never how the precision is built.
TEST(EmulatedFacadeTest, PackRefusesAFiniteValueOutsideTheRangeNamingTheValueExactlyAndNoInnerWord)
{
    const std::string range = " is outside the range the emulated precision holds [2^-94, 2^126)";
    EXPECT_EQ(packRefusal(1e-30), "plane y: value 1.0000000000000001e-30" + range);
    EXPECT_EQ(packRefusal(-1e300), "plane y: value -1.0000000000000001e+300" + range);
    EXPECT_EQ(packRefusal(std::ldexp(1.0, 126)), "plane y: value 8.5070591730234616e+37" + range);
    EXPECT_NE(packRefusal(std::nextafter(std::ldexp(1.0, -94), 0.0)), "");
    for (const char* word : {"Band", "band", "tier", "bias", "Cell", "escape"})
        EXPECT_EQ(packRefusal(1e-30).find(word), std::string::npos) << word;
    const double held[] = {0.0, -0.0, std::ldexp(1.0, -94), std::nextafter(std::ldexp(1.0, 126), 0.0),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()};
    for (double x : held)
        EXPECT_EQ(packRefusal(x), "") << x;
}

#ifndef AETHER_CPP_MODE

/// Lane `threadIdx.x` folds its row, then the warp joins by `shuffle_xor` in a butterfly; lane 0 writes the value kept.
template<class Fold>
__global__ void warpFold(const typename Fold::Row* in, typename Fold::Row* out)
{
    const int lane = static_cast<int>(threadIdx.x);
    typename Fold::Value mine = Fold::lift(in[lane]);
    for (int m = 16; m > 0; m >>= 1) {
        typename Fold::Value other = Fold::shuffle_xor(0xffffffffu, mine, m);
        if (lane & m) {
            Fold::join(other, mine);
            mine = other;
        } else {
            Fold::join(mine, other);
        }
    }
    if (lane == 0)
        *out = Fold::keep(mine);
}

/// The same butterfly on the host.
template<class Fold>
typename Fold::Row hostButterfly(const std::vector<typename Fold::Row>& rows)
{
    std::vector<typename Fold::Value> v;
    for (const auto& r : rows)
        v.push_back(Fold::lift(r));
    for (int m = 16; m > 0; m >>= 1) {
        std::vector<typename Fold::Value> next(v);
        for (int lane = 0; lane < 32; ++lane) {
            typename Fold::Value low = (lane & m) ? v[lane ^ m] : v[lane];
            Fold::join(low, (lane & m) ? v[lane] : v[lane ^ m]);
            next[lane] = low;
        }
        v = next;
    }
    return Fold::keep(v[0]);
}

template<class Fold>
typename Fold::Row deviceButterfly(const std::vector<typename Fold::Row>& rows)
{
    typename Fold::Row *in = nullptr, *out = nullptr, got{};
    EXPECT_EQ(cudaMalloc(&in, 32 * sizeof(got)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&out, sizeof(got)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(in, rows.data(), 32 * sizeof(got), cudaMemcpyHostToDevice), cudaSuccess);
    warpFold<Fold><<<1, 32>>>(in, out);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(&got, out, sizeof(got), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(in);
    cudaFree(out);
    return got;
}

TEST(EmulatedFacadeTest, AWarpFoldByShuffleGivesTheHostsBitsForEachFold)
{
    std::vector<em::Partial> sums;
    std::vector<em::Cell> cells;
    for (double x : corpus(32)) {
        sums.push_back(partialOf(x));
        cells.push_back(em::pack(x, "x"));
    }
    EXPECT_EQ(bits(deviceButterfly<em::SumFold>(sums)), bits(hostButterfly<em::SumFold>(sums)));
    EXPECT_EQ(bits(deviceButterfly<em::MaxFold>(cells)), bits(hostButterfly<em::MaxFold>(cells)));
    EXPECT_EQ(bits(deviceButterfly<em::MinFold>(cells)), bits(hostButterfly<em::MinFold>(cells)));
}

#endif // !AETHER_CPP_MODE

} // namespace EmulatedFacadeTest
} // namespace aether_tests
