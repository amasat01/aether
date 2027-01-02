// Loops that end early on `if (condition) break;`: at the top of the body, in the middle of it, and an inner
// loop of an outer one that breaks too. Each is raised, and its values are checked against NumPy. The carried values are
// declared in the order of their names, as the hawk loops they are compared with carry them, and the loop counter is read
// through a traced integer, so that the loop stays one loop.
#pragma once
#include "aether/raise/real.h"

namespace physics {

using aether::Mutable;
using aether::PerSample;
using aether::Real;

/// The sum of (n + 1) x^(n + 1) over the turns before the index reaches `count`.
inline void breakAtTop(PerSample<Real> x, PerSample<Real> count, Mutable<Real> y)
{
    Real term  = 1.0;
    Real total = 0.0;
    for (int turn = 0; turn < 5; ++turn) {
        aether::Int n = turn;
        if (n >= count) break;
        term  = term * x;
        total = total + term * (n + 1.0);
    }
    y = total;
}

/// Powers of x added until their sum passes `limit`; the weighted sum `late` skips the turn that breaks.
inline void breakInTheMiddle(PerSample<Real> x, PerSample<Real> limit, Mutable<Real> y)
{
    Real late  = 0.0;
    Real term  = 1.0;
    Real total = 0.0;
    for (int turn = 0; turn < 5; ++turn) {
        aether::Int n = turn;
        term  = term * x;
        total = total + term;
        if (total > limit) break;
        late = late + total * (n + 1.0);
    }
    y = total + 0.5 * late;
}

/// Turn n of the outer loop adds x (n + 1)(n + 2) / 2 + n / 2 through an inner loop that breaks after n + 1 turns.
inline void breakInAnInnerLoop(PerSample<Real> x, PerSample<Real> count, Mutable<Real> y)
{
    Real total = 0.0;
    for (int turn = 0; turn < 5; ++turn) {
        aether::Int n = turn;
        if (n >= count) break;
        Real row = 0.0;
        for (int step = 0; step < 5; ++step) {
            aether::Int k = step;
            row = row + x * (k + 1.0);
            if (k >= n) break;
            row = row + 0.5;
        }
        total = total + row;
    }
    y = total;
}

} // namespace physics
