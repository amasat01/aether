// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file DoubleDouble.h
 * @brief A ~106-bit reference number for tests (an unevaluated sum of two doubles), built from error-free
 *        transformations only, so it is the same on every platform.
 *
 * Tests that judge a ~70-bit result need a reference with more bits than the result. `__float128` is not a type on
 * arm64 and `long double` is no wider than `double` there; this type is wider everywhere. Its relative error is
 * about 2^-104 per operation: far below the error the tests resolve.
 */

#include <cmath>

namespace aether_tests {

/// The value `hi + lo`, with |lo| <= ulp(hi)/2 after every operation.
struct DoubleDouble {
    double hi = 0;
    double lo = 0;

    constexpr DoubleDouble() = default;
    /// Exact for every double (and so for float, int and the 53-bit integers the tests use).
    constexpr DoubleDouble(double v) : hi(v) {}
    constexpr DoubleDouble(double h, double l) : hi(h), lo(l) {}

    /// The nearest double (`hi` is already the rounded sum).
    explicit constexpr operator double() const { return hi; }
    /// The float nearest to `hi + lo`: a half-way `hi` is broken by the sign of `lo`.
    explicit operator float() const
    {
        const float f = static_cast<float>(hi);
        if (static_cast<double>(f) == hi || lo == 0)
            return f;
        const float up = std::nextafter(f, lo > 0 ? INFINITY : -INFINITY);
        const double mid = 0.5 * (static_cast<double>(f) + static_cast<double>(up));
        return hi == mid ? up : f;
    }

    friend DoubleDouble operator-(const DoubleDouble& a) { return { -a.hi, -a.lo }; }

    friend DoubleDouble operator+(const DoubleDouble& a, const DoubleDouble& b)
    {
        auto [s, e] = twoSum(a.hi, b.hi);
        auto [t, f] = twoSum(a.lo, b.lo);
        e += t;
        Pair p = quickTwoSum(s, e);
        p.e += f;
        return fromPair(quickTwoSum(p.s, p.e));
    }
    friend DoubleDouble operator-(const DoubleDouble& a, const DoubleDouble& b) { return a + (-b); }

    friend DoubleDouble operator*(const DoubleDouble& a, const DoubleDouble& b)
    {
        const double p = a.hi * b.hi;
        const double e = std::fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
        return fromPair(quickTwoSum(p, e));
    }

    /// Long division: three quotient digits, each from the remainder of the one before.
    friend DoubleDouble operator/(const DoubleDouble& a, const DoubleDouble& b)
    {
        const double q1 = a.hi / b.hi;
        DoubleDouble r  = a - b * q1;
        const double q2 = r.hi / b.hi;
        r               = r - b * q2;
        const double q3 = r.hi / b.hi;
        return DoubleDouble(q1, q2) + q3;
    }

    DoubleDouble& operator+=(const DoubleDouble& b) { return *this = *this + b; }
    DoubleDouble& operator-=(const DoubleDouble& b) { return *this = *this - b; }
    DoubleDouble& operator*=(const DoubleDouble& b) { return *this = *this * b; }
    DoubleDouble& operator/=(const DoubleDouble& b) { return *this = *this / b; }

    friend bool operator==(const DoubleDouble& a, const DoubleDouble& b) { return a.hi == b.hi && a.lo == b.lo; }
    friend bool operator<(const DoubleDouble& a, const DoubleDouble& b)
    {
        return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
    }
    friend bool operator>(const DoubleDouble& a, const DoubleDouble& b) { return b < a; }
    friend bool operator<=(const DoubleDouble& a, const DoubleDouble& b) { return !(b < a); }
    friend bool operator>=(const DoubleDouble& a, const DoubleDouble& b) { return !(a < b); }

private:
    struct Pair {
        double s, e;
    };
    /// s + e == a + b exactly, s = fl(a + b) (Knuth).
    static Pair twoSum(double a, double b)
    {
        const double s  = a + b;
        const double bb = s - a;
        return { s, (a - (s - bb)) + (b - bb) };
    }
    /// The same when |a| >= |b|.
    static Pair quickTwoSum(double a, double b)
    {
        const double s = a + b;
        return { s, b - (s - a) };
    }
    static DoubleDouble fromPair(Pair p) { return { p.s, p.e }; }
};

} // namespace aether_tests
