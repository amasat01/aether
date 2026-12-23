// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file SampleReduce.h
 * @brief The sum, minimum, maximum, mean and the index of the minimum or maximum of a value over all the samples of
 * the run, as a kernel's body writes them.
 *
 *     y = aether::sum(x, aether::contract::ordered);
 *
 * gives every sample the one value the whole run reduces to; beside the axes of
 * `aether::over(...)` it reduces over the samples along those axes only and gives
 * every sample the value of its own coordinates along the others:
 *
 *     y = x / aether::sum(x, aether::over(col));
 *
 * What a reduction
 * over samples means is stated by the IR a kernel is raised into; a single call
 * has no other samples to reduce over, so every entry stops a native build with
 * the one message of `aether/raise/refusal.h`. The trace arm replaces this
 * header with one that records the reduction (`aether/raise/arm`).
 */

#include "aether/accum/Contract.h"
#include "aether/group/Group.h"
#include "aether/raise/refusal.h"

namespace aether {

/** @brief The sum of `x` over all the samples, added in the order the target
 * chooses. */
template<class V>
V sum(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief The sum of `x` over all the samples, added in sample order. */
template<class V>
V sum(const V&, contract::Ordered)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief The sum of `x` over all the samples, with the rounding error of each
 * addition carried along. */
template<class V>
V sum(const V&, contract::Compensated)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief The smallest value of `x` over all the samples. */
template<class V>
V min(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::min"));
    return detail::refusedValue<V>();
}

/** @brief The largest value of `x` over all the samples. */
template<class V>
V max(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::max"));
    return detail::refusedValue<V>();
}

/** @brief The index of the sample that holds the smallest value of `x`, as a real number holding a whole number: the lowest
 * sample wins a tie, a NaN never wins, and when no sample wins (every value is NaN) the index is the number of samples. */
template<class V>
V argmin(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::argmin"));
    return detail::refusedValue<V>();
}

/** @brief The index of the sample that holds the largest value of `x`, under the rules of `argmin`. */
template<class V>
V argmax(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::argmax"));
    return detail::refusedValue<V>();
}

/** @brief The mean of `x` over all the samples. */
template<class V>
V mean(const V&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::mean"));
    return detail::refusedValue<V>();
}

/** @brief The sum of `x` over the samples along the axes of `axes`, for each
 * coordinate along the other axes. */
template<class V>
V sum(const V&, const detail::Membership&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief `sum(x, axes)`, added in sample order. */
template<class V>
V sum(const V&, const detail::Membership&, contract::Ordered)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief `sum(x, axes)` with the rounding error of each addition carried
 * along. */
template<class V>
V sum(const V&, const detail::Membership&, contract::Compensated)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::sum"));
    return detail::refusedValue<V>();
}

/** @brief The mean of `x` over the samples along the axes of `axes`, for each
 * coordinate along the other axes. */
template<class V>
V mean(const V&, const detail::Membership&)
{
    static_assert(detail::notRunnable<V>, AETHER_NOT_RUNNABLE("aether::mean"));
    return detail::refusedValue<V>();
}

} // namespace aether
