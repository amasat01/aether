// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file twosum.h
 * @brief The traced error-free sum: the exact residual of a rounded sum,
 * recorded as plain IR arithmetic in the order the normal arm computes it.
 *
 * The normal arm's host form (`aether/accum/TwoSum.h`) is Knuth's two-sum
 * `bb = s - a; (a - (s - bb)) + (b - bb)`. Here the same six operations are
 * recorded, so a kernel that carries `(sum, error)` across loop turns raises.
 * The two rules the normal arm pins hold in the recorded form: a non-finite
 * `s` makes `s - bb` an `inf - inf`, a NaN; a zero residual is made `+0` by
 * adding `+0`, which leaves every other value and a NaN as it is.
 */

#include "aether/raise/trace.h"

namespace aether::accum {

namespace detail {

/** @brief Knuth's two-sum residual of `s == fl(a + b)`, six operations. */
inline trace::Real knuthResidual(
    const trace::Real& a, const trace::Real& b, const trace::Real& s)
{
    const trace::Real bb = s - a;
    return (a - (s - bb)) + (b - bb);
}

} // namespace detail

/** @brief The exact residual `(a + b) - s` of `s == fl(a + b)`, `+0` when it
 *         is zero and NaN when `s` is not finite. */
inline trace::Real twoSumErr(
    const trace::Real& a, const trace::Real& b, const trace::Real& s)
{
    return detail::knuthResidual(a, b, s) + trace::Real(0.0);
}

/** @brief `twoSumErr` for a caller that gates on `s` being finite itself. */
inline trace::Real twoSumErrFinite(
    const trace::Real& a, const trace::Real& b, const trace::Real& s)
{
    return twoSumErr(a, b, s);
}

/** @brief `twoSumErr` for a commit that waits on an atomic's returned value:
 *         the same recorded form. */
inline trace::Real twoSumErrAtomic(
    const trace::Real& a, const trace::Real& b, const trace::Real& s)
{
    return twoSumErr(a, b, s);
}

/** @brief `twoSumErr` for a caller that sums the residual into a compensation
 *         that starts at `+0`: Knuth's residual alone. */
inline trace::Real twoSumErrAccum(
    const trace::Real& a, const trace::Real& b, const trace::Real& s)
{
    return detail::knuthResidual(a, b, s);
}

} // namespace aether::accum
