// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Elementwise expression tests (host / AETHER_CPP_MODE build;
// test_ExprElementwise.cu is the identical CUDA-build twin).
// `cwiseMin`/`cwiseMax`/`cwiseAbs`/`clamp`/`cwiseSign`
// (aether/expr/nodes/Elementwise.h, free functions — not `Expression`
// members, mirroring `CWiseScale`'s own call-site shape per that file's
// docstring) are DEVICEHOST-safe with no CUDA-specific behaviour a plain
// host build cannot already exercise.
//
// Every check compares against the same `std::`/comparison expression the
// implementation itself evaluates (same operation order), so
// EXPECT_DOUBLE_EQ/EXPECT_FLOAT_EQ (bit-for-bit), never a tolerance, except
// where noted.

#include <cmath>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>

#include <aether/aether.h>

namespace aether_tests {
namespace {

using aether::Mat33d;
using aether::Vec3d;

class ExprElementwiseTest : public ::testing::Test { };

TEST_F(ExprElementwiseTest, CwiseMinBroadcastsScalarBoundComponentwise)
{
    Vec3d a{ -2.0, 0.5, 5.0 };
    Vec3d out = aether::cwiseMin(a, 1.0);
    EXPECT_DOUBLE_EQ(out(0), std::fmin(a(0), 1.0));
    EXPECT_DOUBLE_EQ(out(1), std::fmin(a(1), 1.0));
    EXPECT_DOUBLE_EQ(out(2), std::fmin(a(2), 1.0));
    EXPECT_DOUBLE_EQ(out(0), -2.0);
    EXPECT_DOUBLE_EQ(out(1), 0.5);
    EXPECT_DOUBLE_EQ(out(2), 1.0);
}

TEST_F(ExprElementwiseTest, CwiseMaxBroadcastsScalarBoundComponentwise)
{
    Vec3d a{ -2.0, 0.5, 5.0 };
    Vec3d out = aether::cwiseMax(a, 1.0);
    EXPECT_DOUBLE_EQ(out(0), std::fmax(a(0), 1.0));
    EXPECT_DOUBLE_EQ(out(1), std::fmax(a(1), 1.0));
    EXPECT_DOUBLE_EQ(out(2), std::fmax(a(2), 1.0));
    EXPECT_DOUBLE_EQ(out(0), 1.0);
    EXPECT_DOUBLE_EQ(out(1), 1.0);
    EXPECT_DOUBLE_EQ(out(2), 5.0);
}

TEST_F(ExprElementwiseTest, CwiseMaximumAndMinimumKeepAMissingValueComponentwise)
{
    // Oracle: the scalar `aether::math::maximum` / `minimum` per component, against an expression and a scalar bound.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Vec3d a{ -2.0, nan, 5.0 };
    Vec3d b{ 1.0, 0.5, nan };
    Vec3d larger = aether::cwiseMaximum(a, b);
    Vec3d smaller = aether::cwiseMinimum(a, b);
    Vec3d bounded = aether::cwiseMaximum(a, 1.0);
    for (std::size_t k = 0; k < 3; ++k) {
        const double big = aether::math::maximum(a(k), b(k));
        const double small = aether::math::minimum(a(k), b(k));
        EXPECT_TRUE(larger(k) == big || (std::isnan(larger(k)) && std::isnan(big))) << k;
        EXPECT_TRUE(smaller(k) == small || (std::isnan(smaller(k)) && std::isnan(small))) << k;
    }
    EXPECT_DOUBLE_EQ(larger(0), 1.0);
    EXPECT_TRUE(std::isnan(larger(1)) && std::isnan(larger(2)));
    EXPECT_DOUBLE_EQ(smaller(0), -2.0);
    EXPECT_DOUBLE_EQ(bounded(0), 1.0);
    EXPECT_TRUE(std::isnan(bounded(1)));
    EXPECT_DOUBLE_EQ(bounded(2), 5.0);
}

TEST_F(ExprElementwiseTest, CwiseAbsComponentwise)
{
    Vec3d a{ -3.5, 0.0, 4.25 };
    Vec3d out = aether::cwiseAbs(a);
    EXPECT_DOUBLE_EQ(out(0), std::abs(a(0)));
    EXPECT_DOUBLE_EQ(out(1), std::abs(a(1)));
    EXPECT_DOUBLE_EQ(out(2), std::abs(a(2)));
    EXPECT_DOUBLE_EQ(out(0), 3.5);
    EXPECT_DOUBLE_EQ(out(2), 4.25);
}

TEST_F(ExprElementwiseTest, ClampBoundsComponentwiseToLoHi)
{
    // Below lo, inside [lo,hi], above hi — the whole range in one vector.
    Vec3d a{ -10.0, 0.5, 10.0 };
    Vec3d out = aether::clamp(a, -1.0, 1.0);
    EXPECT_DOUBLE_EQ(out(0), std::fmin(std::fmax(a(0), -1.0), 1.0));
    EXPECT_DOUBLE_EQ(out(1), std::fmin(std::fmax(a(1), -1.0), 1.0));
    EXPECT_DOUBLE_EQ(out(2), std::fmin(std::fmax(a(2), -1.0), 1.0));
    EXPECT_DOUBLE_EQ(out(0), -1.0);
    EXPECT_DOUBLE_EQ(out(1), 0.5);
    EXPECT_DOUBLE_EQ(out(2), 1.0);
}

TEST_F(ExprElementwiseTest, CwiseSignComponentwiseIncludingZerosAndNegatives)
{
    Vec3d a{ -7.0, 0.0, 3.0 };
    Vec3d out = aether::cwiseSign(a);
    EXPECT_DOUBLE_EQ(out(0), -1.0);
    EXPECT_DOUBLE_EQ(out(1), 0.0);
    EXPECT_DOUBLE_EQ(out(2), 1.0);

    Vec3d negZero{ -0.0, -0.0, -0.0 };
    Vec3d signOfNegZero = aether::cwiseSign(negZero);
    EXPECT_DOUBLE_EQ(signOfNegZero(0), 0.0);
    EXPECT_DOUBLE_EQ(signOfNegZero(1), 0.0);
    EXPECT_DOUBLE_EQ(signOfNegZero(2), 0.0);
}

TEST_F(ExprElementwiseTest, RankGenericWorksOnAMatrixItemToo)
{
    // One rank-generic operator set: the same cwiseMin/cwiseAbs used above
    // on a rank-1 Vec3d must also work, unmodified, on a rank-2 Mat33d.
    Mat33d a = Mat33d::Zeros();
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            a(r, c) = static_cast<double>(r) - static_cast<double>(c) * 2.0;

    Mat33d minOut   = aether::cwiseMin(a, 0.0);
    Mat33d absOut   = aether::cwiseAbs(a);
    Mat33d clampOut = aether::clamp(a, -1.0, 1.0);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_DOUBLE_EQ(minOut(r, c), std::fmin(a(r, c), 0.0));
            EXPECT_DOUBLE_EQ(absOut(r, c), std::abs(a(r, c)));
            EXPECT_DOUBLE_EQ(clampOut(r, c), std::fmin(std::fmax(a(r, c), -1.0), 1.0));
        }
    }
}

TEST_F(ExprElementwiseTest, ViewMaterializedCwiseOpsMatchRawAccessorArithmetic)
{
    // The batched `view[i].get()` materialization path (mirrors
    // test_ExprGeometric.cpp's analogous batched test).
    constexpr std::size_t N = 4;
    aether::Array<double, 3> arr(N);
    auto v = arr.hostView();
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t c = 0; c < 3; ++c)
            v(c, i) = static_cast<double>(c) * 3.0 - static_cast<double>(i);

    const aether::SampleIndex i2 = aether::SampleIndex::make(2);
    Vec3d a                      = v[i2].get();

    Vec3d clampActual = aether::clamp(a, -1.0, 1.0);
    for (std::size_t c = 0; c < 3; ++c)
        EXPECT_DOUBLE_EQ(clampActual(c), std::fmin(std::fmax(a(c), -1.0), 1.0));
}

TEST_F(ExprElementwiseTest, CwiseComparisonsGiveATensorOfBoolWithTheOperatorsOwnMeaning)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Vec3d a{ -0.0, nan, 2.0 };
    Vec3d b{ 0.0, nan, 1.0 };
    // A hand-computed table: -0.0 equals 0.0, and a NaN makes every comparison false but `!=`.
    //                    -0.0 vs 0.0   NaN vs NaN   2.0 vs 1.0
    // ==                   true          false        false
    // !=                   false         true         true
    // <                    false         false        false
    // <=                   true          false        false
    // >                    false         false        true
    // >=                   true          false        true
    const bool table[6][3] = { { true, false, false }, { false, true, true }, { false, false, false },
        { true, false, false }, { false, false, true }, { true, false, true } };
    const aether::Item<bool, 3> out[6] = { aether::cwiseEq(a, b), aether::cwiseNe(a, b), aether::cwiseLt(a, b),
        aether::cwiseLe(a, b), aether::cwiseGt(a, b), aether::cwiseGe(a, b) };
    for (std::size_t k = 0; k < 6; ++k)
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_EQ(out[k](c), table[k][c]) << "comparison " << k << " component " << c;
}

TEST_F(ExprElementwiseTest, CwiseComparisonWithAScalarBoundBroadcastsIt)
{
    Vec3d a{ -1.0, 0.0, 1.0 };
    const aether::Item<bool, 3> lt = aether::cwiseLt(a, 0.0);
    const aether::Item<bool, 3> ge = aether::cwiseGe(a, 0.0);
    const aether::Item<bool, 3> eq = aether::cwiseEq(a, 1.0);
    EXPECT_TRUE(lt(0));
    EXPECT_FALSE(lt(1));
    EXPECT_FALSE(lt(2));
    EXPECT_FALSE(ge(0));
    EXPECT_TRUE(ge(1));
    EXPECT_TRUE(ge(2));
    EXPECT_FALSE(eq(0));
    EXPECT_FALSE(eq(1));
    EXPECT_TRUE(eq(2));
}

TEST_F(ExprElementwiseTest, ACwiseComparisonIsTheConditionOfASelectWithScalarBranches)
{
    Vec3d a{ 0.0, 2.0, 0.0 };
    // Where `a == 0` the result is 0, elsewhere the quotient: no 0 * inf reaches the result.
    Vec3d q{ std::numeric_limits<double>::infinity(), 3.0, std::numeric_limits<double>::infinity() };
    Vec3d out = aether::select(aether::cwiseEq(a, 0.0), Vec3d{ 0.0, 0.0, 0.0 }, q);
    EXPECT_EQ(out(0), 0.0);
    EXPECT_EQ(out(1), 3.0);
    EXPECT_EQ(out(2), 0.0);
    // A scalar (rank-0) condition chooses the whole branch.
    aether::Item<double> s{ 1.0 };
    aether::Item<bool> yes = aether::cwiseEq(s, 1.0);
    Vec3d whole            = aether::select(yes, q, Vec3d{ 7.0, 7.0, 7.0 });
    EXPECT_EQ(whole(1), 3.0);
}

} // namespace
} // namespace aether_tests
