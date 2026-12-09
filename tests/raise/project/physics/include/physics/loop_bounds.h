// The carried pair of coupledPair, in loops whose header is written with each bound the reader knows: the
// same six trips counted up with `<=` and `!=` and down with `>` and `>=`. They are raised, and their
// values are checked against NumPy.
#pragma once
#include "aether/raise/real.h"

namespace physics {

using aether::Mutable;
using aether::PerSample;
using aether::Real;

/// Six trips up to an inclusive bound.
inline void coupledLessEqual(PerSample<Real> x, Mutable<Real> y)
{
    Real first  = x;
    Real second = 1.0;
    for (int step = 0; step <= 5; ++step) {
        Real sum = first + second;
        first    = second;
        second   = sum;
    }
    y = first;
}

/// Six trips up to a value the index must reach.
inline void coupledNotEqual(PerSample<Real> x, Mutable<Real> y)
{
    Real first  = x;
    Real second = 1.0;
    for (int step = 0; step != 6; ++step) {
        Real sum = first + second;
        first    = second;
        second   = sum;
    }
    y = first;
}

/// Six trips down to an exclusive bound.
inline void coupledDown(PerSample<Real> x, Mutable<Real> y)
{
    Real first  = x;
    Real second = 1.0;
    for (int step = 6; step > 0; --step) {
        Real sum = first + second;
        first    = second;
        second   = sum;
    }
    y = first;
}

/// Six trips down to an inclusive bound.
inline void coupledDownEqual(PerSample<Real> x, Mutable<Real> y)
{
    Real first  = x;
    Real second = 1.0;
    for (int step = 5; step >= 0; step -= 1) {
        Real sum = first + second;
        first    = second;
        second   = sum;
    }
    y = first;
}

} // namespace physics
