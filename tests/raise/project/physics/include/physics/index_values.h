// A kernel whose loop index is read beside a traced real: in products and sums, in a conversion to a real and as the
// exponent of a power. The loop stays one loop; it is raised, and its value is checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/math/math.h"
#include "aether/raise/real.h"

namespace physics {

using aether::Real;

/// The sum over n below five of (n x - n + (x + n) / 2) times x to the power n.
inline void indexBesideReal(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    Real total = 0.0;
    for (int n = 0; n < 5; ++n) {
        total = total + (n * x - Real(n) + (x + n) * 0.5) * aether::math::pow(x, n);
    }
    y = total;
}

/// The sum over n below five of x squared, plus x from n = 2 on. The index is compared with a whole number in a traced
/// integer (`aether::Int turn = n;`): a comparison of the bare index would read it as a plain integer.
inline void indexCompared(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    Real total = 0.0;
    for (int n = 0; n < 5; ++n) {
        aether::Int turn = n;
        Real weight      = x * x;
        if (turn >= 2) {
            weight = weight + x;
        }
        total = total + weight;
    }
    y = total;
}

} // namespace physics
