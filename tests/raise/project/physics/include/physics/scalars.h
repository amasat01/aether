// Kernels that call the library's scalar math and integer helpers by the names the writers emit:
// the same call is written here and in the unit the writers produce. Each is raised, and its value
// is checked against NumPy.
#pragma once

#include "aether/integer/integer.h"
#include "aether/math/math.h"
#include "aether/raise/real.h"

namespace physics {

using aether::Int;
using aether::Real;

/// Every one-operand math call over a value in (0, 1), one weight each so a wrong call shows.
inline void mathUnary(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    namespace m = aether::math;
    y = m::sinh(x) + 2.0 * m::cosh(x) + 3.0 * m::tanh(x) + 4.0 * m::tan(x) + 5.0 * m::sin(x) +
        6.0 * m::cos(x) + 7.0 * m::exp(x) + 8.0 * m::exp2(x) + 9.0 * m::expm1(x) + 10.0 * m::log(x) +
        11.0 * m::log2(x) + 12.0 * m::log10(x) + 13.0 * m::log1p(x) + 14.0 * m::sqrt(x) +
        15.0 * m::rsqrt(x) + 16.0 * m::cbrt(x) + 17.0 * m::asin(x) + 18.0 * m::acos(x) +
        19.0 * m::atan(x) + 20.0 * m::asinh(x) + 21.0 * m::acosh(x + 1.0) + 22.0 * m::atanh(x) +
        23.0 * m::erf(x) + 24.0 * m::erfc(x);
}

/// The rounding calls and the absolute value over a value in (-3, 3).
inline void mathRounding(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    namespace m = aether::math;
    y = m::floor(x) + 2.0 * m::ceil(x) + 3.0 * m::trunc(x) + 4.0 * m::round(x) + 5.0 * m::rint(x) +
        6.0 * m::abs(x);
}

/// Every two- and three-operand math call, a literal beside a traced value included.
inline void mathBinary(aether::PerSample<Real> x, aether::Uniform<Real> k, aether::Mutable<Real> y) {
    namespace m = aether::math;
    y = m::pow(x, k) + 2.0 * m::atan2(x, k) + 3.0 * m::hypot(x, k) + 4.0 * m::copysign(k - x, x - 1.0) +
        5.0 * m::fmod(x, k) + 6.0 * m::remainder(x, k) + 7.0 * m::fdim(x, k) + 8.0 * m::fmin(x, k) +
        9.0 * m::fmax(x, k) + 10.0 * m::fma(x, k, 1.0) + 11.0 * m::clip(x, -0.5, 0.5);
}

/// The three tests of a value, told apart by the number each returns.
inline void mathFlags(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    namespace m = aether::math;
    y = m::isnan(x) ? Real(1.0) : (m::isinf(x) ? Real(2.0) : (m::isfinite(x) ? Real(3.0) : Real(4.0)));
}

/// Every integer helper that has a row for the wide integer, one result plane each.
inline void integerHelpers(aether::PerSample<Int> a, aether::PerSample<Int> b, aether::Mutable<Int> quotient,
                           aether::Mutable<Int> remainder, aether::Mutable<Int> both, aether::Mutable<Int> either,
                           aether::Mutable<Int> differ, aether::Mutable<Int> left, aether::Mutable<Int> right,
                           aether::Mutable<Int> flipped, aether::Mutable<Int> smaller, aether::Mutable<Int> larger) {
    namespace in = aether::integer;
    quotient = in::floorDiv(a, b);
    remainder = in::mod(a, b);
    both = in::bitAnd(a, b);
    either = in::bitOr(a, b);
    differ = in::bitXor(a, b);
    left = in::shiftLeft(a, Int(3));
    right = in::shiftRight(a, Int(2));
    flipped = in::bitNot(a);
    smaller = in::min<Int>(a, Int(7));
    larger = in::max<Int>(b, Int(-7));
}

} // namespace physics
