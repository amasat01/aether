// A bounded loop whose carried values read each other within one step: each
// step the pair moves to (the second, the sum of both). It is raised, and its
// value is checked against NumPy.
#pragma once
#include "aether/raise/real.h"

namespace physics {

using aether::Mutable;
using aether::PerSample;
using aether::Real;

/// Six steps of the pair (a, b) -> (b, a + b) from (x, 1); the first of the
/// pair is the result.
inline void coupledPair(PerSample<Real> x, Mutable<Real> y)
{
    Real first  = x;
    Real second = 1.0;
    for (int step = 0; step < 6; ++step) {
        Real sum = first + second;
        first    = second;
        second   = sum;
    }
    y = first;
}

} // namespace physics
