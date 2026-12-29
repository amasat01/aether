// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Math dispatch tests (host / AETHER_CPP_MODE build; test_Math.cu is the
// identical CUDA-build twin). Exercises
// `aether::math::{abs,floor,fma,fmax,fmin,min,pow,sqrt,isfinite,sign}`
// (aether/math/math.h) on the host route (`std::`) for both `float` and
// `double` — the device route (the CUDA math intrinsics, and for
// `sin`/`cos`/`sincos` the zero-stack `detail::cwSin`/`cwCos`/
// `cwSinCos` path in `aether/math/detail/BoundedTrig.h`) is exercised by
// `test_Math.cu`'s CUDA-mode kernel build and by
// `test_BoundedTrig.{cpp,cu}`'s dedicated ULP-parity suite. `sign` has no
// device/host split, so this file's host-route coverage is the whole story
// for it.
//
// `exp`/`exp2`/`exp10`/`log`/`log2`/`log10` (`aether/math/explog.h`) get
// their own paired test file, `test_MathExpLog.{cpp,cu}` — mirroring the
// `test_Expr<NodeFile>` convention `expr/nodes/` already uses (one
// node-header, one test pair).
//
// These are original value checks against `std::` known answers, one case
// per function, `float` and `double`.

#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <aether/aether.h>

namespace aether_tests {
namespace {

class MathDispatchTest : public ::testing::Test { };

TEST_F(MathDispatchTest, AbsMatchesStdForFloatAndDouble)
{
    EXPECT_DOUBLE_EQ(aether::math::abs(-3.5), 3.5);
    EXPECT_DOUBLE_EQ(aether::math::abs(3.5), 3.5);
    EXPECT_FLOAT_EQ(aether::math::abs(-2.5f), 2.5f);
}

TEST_F(MathDispatchTest, FloorMatchesStdForFloatAndDouble)
{
    EXPECT_DOUBLE_EQ(aether::math::floor(2.9), std::floor(2.9));
    EXPECT_DOUBLE_EQ(aether::math::floor(-2.1), std::floor(-2.1));
    EXPECT_FLOAT_EQ(aether::math::floor(2.9f), std::floor(2.9f));
}

TEST_F(MathDispatchTest, FmaMatchesStdForFloatAndDouble)
{
    EXPECT_DOUBLE_EQ(aether::math::fma(2.0, 3.0, 4.0), std::fma(2.0, 3.0, 4.0));
    EXPECT_DOUBLE_EQ(aether::math::fma(2.0, 3.0, 4.0), 10.0);
    EXPECT_FLOAT_EQ(aether::math::fma(2.0f, 3.0f, 4.0f), std::fma(2.0f, 3.0f, 4.0f));
}

TEST_F(MathDispatchTest, FmaxFminMinMatchKnownAnswers)
{
    EXPECT_DOUBLE_EQ(aether::math::fmax(3.0, 7.0), 7.0);
    EXPECT_DOUBLE_EQ(aether::math::fmax(7.0, 3.0), 7.0);
    EXPECT_DOUBLE_EQ(aether::math::fmin(3.0, 7.0), 3.0);
    EXPECT_DOUBLE_EQ(aether::math::min(3.0, 7.0), 3.0);
    EXPECT_DOUBLE_EQ(aether::math::min(-1.0, -5.0), -5.0);
    EXPECT_FLOAT_EQ(aether::math::fmax(3.0f, 7.0f), 7.0f);
}

/// The special pairs of a two-value row: finite values of both signs, both zeros, both infinities and NaN, each against
/// each.
template<class T>
std::vector<T> specialValues()
{
    const T inf = std::numeric_limits<T>::infinity();
    return { T(-3.5), T(-1), T(-0.0), T(0), T(1), T(2.25), -inf, inf, std::numeric_limits<T>::quiet_NaN() };
}

/// Oracle: `std::fmax` / `std::fmin`. `maximum` / `minimum` keep a missing value (NaN when either operand is NaN) and
/// otherwise equal `std::fmax` / `std::fmin`, up to the sign of a zero (`==` treats `+0` and `-0` alike).
template<class T>
void checkKeepsTheMissingValue()
{
    for (const T a : specialValues<T>()) {
        for (const T b : specialValues<T>()) {
            const T larger = aether::math::maximum(a, b);
            const T smaller = aether::math::minimum(a, b);
            if (std::isnan(a) || std::isnan(b)) {
                EXPECT_TRUE(std::isnan(larger)) << a << " " << b;
                EXPECT_TRUE(std::isnan(smaller)) << a << " " << b;
            } else {
                EXPECT_EQ(larger, std::fmax(a, b)) << a << " " << b;
                EXPECT_EQ(smaller, std::fmin(a, b)) << a << " " << b;
            }
        }
    }
}

TEST_F(MathDispatchTest, MaximumAndMinimumKeepAMissingValueAndOtherwiseAreFmaxAndFmin)
{
    checkKeepsTheMissingValue<double>();
    checkKeepsTheMissingValue<float>();
}

TEST_F(MathDispatchTest, MaximumAndMinimumNestedTakeTheirOperandsByValue)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(aether::math::maximum(aether::math::minimum(5.0, 2.0) + 1.0, 4.0), 4.0);
    EXPECT_TRUE(std::isnan(aether::math::maximum(aether::math::minimum(nan, 2.0), 4.0)));
}

TEST_F(MathDispatchTest, FmaxFminMinAreExactOnIntegers)
{
    // Values a double cannot hold: a float round trip would return the wrong one.
    constexpr long long big = (1LL << 62) + 1;
    constexpr long long bigger = (1LL << 62) + 3;
    EXPECT_EQ(aether::math::fmax(big, bigger), bigger);
    EXPECT_EQ(aether::math::fmin(bigger, big), big);
    EXPECT_EQ(aether::math::min(big, bigger), big);
    EXPECT_EQ(aether::math::fmax(-5, 3), 3);
    EXPECT_EQ(aether::math::fmin(-5, 3), -5);
    EXPECT_EQ(aether::math::min(7, 7), 7);
    EXPECT_EQ(aether::math::fmax(std::int64_t{ -4 }, std::int64_t{ -9 }), std::int64_t{ -4 });
    EXPECT_EQ(aether::math::fmin(std::uint32_t{ 4000000000u }, std::uint32_t{ 3u }), std::uint32_t{ 3u });
    EXPECT_EQ(aether::math::fmax(std::uint64_t{ ~0ull }, std::uint64_t{ 1u }), ~0ull);
    static_assert(std::is_same_v<decltype(aether::math::fmax(1, 2)), int>);
}

TEST_F(MathDispatchTest, PowMatchesStdForFloatAndDouble)
{
    EXPECT_DOUBLE_EQ(aether::math::pow(2.0, 10.0), std::pow(2.0, 10.0));
    EXPECT_DOUBLE_EQ(aether::math::pow(2.0, 10.0), 1024.0);
    EXPECT_FLOAT_EQ(aether::math::pow(2.0f, 10.0f), std::pow(2.0f, 10.0f));
}

TEST_F(MathDispatchTest, PowOfAnIntegerExponentIsThePowOfTheSameValueAsAReal)
{
    // The meaning is exactly pow(a, T(n)), so every comparison is bit-exact.
    for (const double a : { -2.5, -1.0, -0.0, 0.0, 0.3, 1.0, 1.7, 40.0 }) {
        for (int n = -4; n <= 8; ++n) {
            EXPECT_EQ(aether::math::pow(a, n), aether::math::pow(a, double(n))) << a << " ** " << n;
            EXPECT_EQ(aether::math::pow(float(a), n), aether::math::pow(float(a), float(n))) << a << " ** " << n;
        }
    }
    // n == 0 is 1 for every base, a NaN too; the other results are the plain powers.
    EXPECT_EQ(aether::math::pow(std::nan(""), 0), 1.0);
    EXPECT_EQ(aether::math::pow(0.0, 0), 1.0);
    EXPECT_EQ(aether::math::pow(-3.0, 3), -27.0);
    EXPECT_EQ(aether::math::pow(-3.0, 4), 81.0);
    EXPECT_EQ(aether::math::pow(2.0, -2), 0.25);
    // A zero base with a negative n is an infinity, signed by the base when n is odd.
    EXPECT_EQ(aether::math::pow(0.0, -3), std::numeric_limits<double>::infinity());
    EXPECT_EQ(aether::math::pow(-0.0, -3), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(aether::math::pow(-0.0, -2), std::numeric_limits<double>::infinity());
    EXPECT_EQ(aether::math::pow(0.0, 2), 0.0);
    static_assert(std::is_same_v<decltype(aether::math::pow(1.0f, 2)), float>);
    static_assert(std::is_same_v<decltype(aether::math::pow(1.0, 2L)), double>);
}

TEST_F(MathDispatchTest, SqrtMatchesStdForFloatAndDouble)
{
    EXPECT_DOUBLE_EQ(aether::math::sqrt(2.0), std::sqrt(2.0));
    EXPECT_DOUBLE_EQ(aether::math::sqrt(16.0), 4.0);
    EXPECT_FLOAT_EQ(aether::math::sqrt(16.0f), 4.0f);
}

TEST_F(MathDispatchTest, IsFiniteDetectsInfAndNan)
{
    EXPECT_TRUE(aether::math::isfinite(1.0));
    EXPECT_FALSE(aether::math::isfinite(std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(aether::math::isfinite(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_TRUE(aether::math::isfinite(1.0f));
    EXPECT_FALSE(aether::math::isfinite(std::numeric_limits<float>::infinity()));
}

TEST_F(MathDispatchTest, SignMatchesConventionForFloatAndDouble)
{
    // +1/-1/0, with x==0 (either IEEE sign) and NaN all landing on 0 — the
    // convention documented on aether::math::sign itself (math.h).
    EXPECT_DOUBLE_EQ(aether::math::sign(3.5), 1.0);
    EXPECT_DOUBLE_EQ(aether::math::sign(-3.5), -1.0);
    EXPECT_DOUBLE_EQ(aether::math::sign(0.0), 0.0);
    EXPECT_DOUBLE_EQ(aether::math::sign(-0.0), 0.0);
    EXPECT_DOUBLE_EQ(aether::math::sign(std::numeric_limits<double>::quiet_NaN()), 0.0);

    EXPECT_FLOAT_EQ(aether::math::sign(2.5f), 1.0f);
    EXPECT_FLOAT_EQ(aether::math::sign(-2.5f), -1.0f);
    EXPECT_FLOAT_EQ(aether::math::sign(0.0f), 0.0f);
    EXPECT_FLOAT_EQ(aether::math::sign(-0.0f), 0.0f);
}

TEST_F(MathDispatchTest, SinCosSincosMatchStdOnTheHostRoute)
{
    // Host route (this TU's own build mode, and — for a CUDA-mode build —
    // the HOST PASS of test_Math.cu) is a plain std:: call for BOTH float
    // and double, regardless of AETHER_DEVICE_COMPILE: the zero-stack
    // detail::cwSin/cwCos/cwSinCos path is DEVICE-ONLY (see
    // aether/math/math.h's docstring). The device path's accuracy is
    // test_BoundedTrig.{cpp,cu}'s job.
    const double x = 1.23456789;
    EXPECT_DOUBLE_EQ(aether::math::sin(x), std::sin(x));
    EXPECT_DOUBLE_EQ(aether::math::cos(x), std::cos(x));

    double s = 0.0, c = 0.0;
    aether::math::sincos(x, &s, &c);
    EXPECT_DOUBLE_EQ(s, std::sin(x));
    EXPECT_DOUBLE_EQ(c, std::cos(x));

    const float xf = 0.5f;
    EXPECT_FLOAT_EQ(aether::math::sin(xf), std::sin(xf));
    EXPECT_FLOAT_EQ(aether::math::cos(xf), std::cos(xf));
}

} // namespace
} // namespace aether_tests
