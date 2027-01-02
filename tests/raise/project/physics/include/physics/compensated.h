// Sums of a table of terms, carried across the turns of a bounded loop: a plain running sum, and the three
// compensated forms (the library's error-free sum, Kahan's loop and Neumaier's loop written by hand). They are
// raised, and their values are checked against an exactly rounded sum.
#pragma once
#include "aether/accum/TwoSum.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::View;

/// The most terms a table of these kernels holds; a shorter table is padded with zeros.
inline constexpr int termCount = 32;

/// The terms added one by one to the start value, each rounded as it comes.
inline void plainSum(PerSample<Real> start, const View<const double, extents<dyn>> terms, Mutable<Real> y)
{
    Real sum = start;
    for (int n = 0; n < termCount; ++n) {
        sum = sum + terms.at(n, aether::edge::clamp);
    }
    y = sum;
}

/// The library's error-free sum: the rounding error of each addition is gathered and added at the end.
inline void libraryCompensated(PerSample<Real> start, const View<const double, extents<dyn>> terms, Mutable<Real> y)
{
    Real sum   = start;
    Real error = 0.0;
    for (int n = 0; n < termCount; ++n) {
        const Real term  = terms.at(n, aether::edge::clamp);
        const Real total = sum + term;
        error            = error + aether::accum::twoSumErr(sum, term, total);
        sum              = total;
    }
    y = sum + error;
}

/// Kahan's compensated sum, written out: the lost low part is taken from each term before it is added.
inline void kahanSum(PerSample<Real> start, const View<const double, extents<dyn>> terms, Mutable<Real> y)
{
    Real sum  = start;
    Real lost = 0.0;
    for (int n = 0; n < termCount; ++n) {
        const Real corrected = terms.at(n, aether::edge::clamp) - lost;
        const Real total     = sum + corrected;
        lost                 = (total - sum) - corrected;
        sum                  = total;
    }
    y = sum;
}

/// Neumaier's variant, written out: the low part of each addition is read from the larger of the two operands,
/// so a term larger than the running sum is compensated too.
inline void neumaierSum(PerSample<Real> start, const View<const double, extents<dyn>> terms, Mutable<Real> y)
{
    Real sum  = start;
    Real lost = 0.0;
    for (int n = 0; n < termCount; ++n) {
        const Real term  = terms.at(n, aether::edge::clamp);
        const Real total = sum + term;
        if (aether::math::abs(sum) >= aether::math::abs(term)) {
            lost = lost + ((sum - total) + term);
        } else {
            lost = lost + ((term - total) + sum);
        }
        sum = total;
    }
    y = sum + lost;
}

} // namespace physics
