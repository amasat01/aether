// Recurrences over a scratch array of values, written as a counted loop: each turn reads the entries the
// turns before it wrote. They are raised, and their values are checked against NumPy.
#pragma once
#include "aether/raise/real.h"

namespace physics {

using aether::Mutable;
using aether::PerSample;
using aether::Real;

/// The Legendre polynomial of degree five by the three-term recurrence (reads n - 1 and n - 2).
inline void legendreFive(PerSample<Real> x, Mutable<Real> y)
{
    Real p[6];
    p[0] = 1.0;
    p[1] = x;
    for (int n = 2; n < 6; ++n) {
        const int degree = n;
        p[n] = ((2 * degree - 1) * x * p[n - 1] - (degree - 1) * p[n - 2]) / degree;
    }
    y = p[5];
}

/// Powers of x by the two-term recurrence (reads n - 1 only).
inline void powerFive(PerSample<Real> x, Mutable<Real> y)
{
    Real p[6];
    p[0] = 1.0;
    for (int n = 1; n < 6; ++n) {
        p[n] = p[n - 1] * x;
    }
    y = p[5];
}

/// A triangle of values filled by nested loops whose inner start follows the outer index.
inline void triangleFill(PerSample<Real> x, Mutable<Real> y)
{
    Real v[5][5];
    for (int m = 0; m < 4; ++m) {
        v[m][m] = x * (m + 1);
        for (int n = m + 1; n < 5; ++n) {
            v[n][m] = v[n - 1][m] * x + 1.0;
        }
    }
    y = v[4][3];
}

/// The same triangle summed in a second pair of nested loops.
inline void triangleSum(PerSample<Real> x, Mutable<Real> y)
{
    Real v[5][5];
    for (int m = 0; m < 4; ++m) {
        v[m][m] = x * (m + 1);
        for (int n = m + 1; n < 5; ++n) {
            v[n][m] = v[n - 1][m] * x + 1.0;
        }
    }
    Real total = 0.0;
    for (int m = 0; m < 4; ++m) {
        for (int n = m; n < 5; ++n) {
            total = total + v[n][m];
        }
    }
    y = total;
}

/// A plain number multiplied up by a counted loop, then used to scale a traced value.
inline void plainProduct(PerSample<Real> x, Mutable<Real> y)
{
    double scale = 1.0;
    for (int k = 2; k < 6; ++k) {
        scale *= k;
    }
    y = x * scale;
}

/// Two plain numbers moved together each turn (a two-term recurrence that reads the loop index), then used to
/// scale a traced value.
inline void plainRecurrence(PerSample<Real> x, Mutable<Real> y)
{
    double behind = 1.0;
    double ahead  = 0.3;
    for (int n = 1; n < 6; ++n) {
        const double next = ((2 * n + 1) * 0.3 * ahead - n * behind) / (n + 1);
        behind            = ahead;
        ahead             = next;
    }
    y = x * ahead;
}

} // namespace physics
