// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Sample.h
 * @brief The place of the sample a kernel runs for, and the number of samples,
 * as values of the kernel's body.
 *
 * `sampleIndex()` is the sample's index in the launch (the value the launch
 * names), `samplePosition()` its position among the samples run and
 * `sampleCount()` how many there are. What they mean is stated by the IR a
 * kernel is raised into; a call has no sample to ask in a native build, so
 * every entry stops the compiler with the one message of
 * `aether/raise/refusal.h`. The trace arm replaces this header with one that
 * records the element (`aether/raise/arm`).
 */

#include "aether/raise/real.h"
#include "aether/raise/refusal.h"

namespace aether {

/** @brief The index of the sample the kernel body runs for. */
template<class Unused = void>
Int sampleIndex()
{
    static_assert(detail::notRunnable<Unused>,
        AETHER_NOT_RUNNABLE("aether::sampleIndex"));
    return detail::refusedValue<Int>();
}

/** @brief The position of this sample among the samples of the launch; equal
 * to `sampleIndex()` unless the launch runs a chosen set of samples. */
template<class Unused = void>
Int samplePosition()
{
    static_assert(detail::notRunnable<Unused>,
        AETHER_NOT_RUNNABLE("aether::samplePosition"));
    return detail::refusedValue<Int>();
}

/** @brief The number of samples of the run. */
template<class Unused = void>
Int sampleCount()
{
    static_assert(detail::notRunnable<Unused>,
        AETHER_NOT_RUNNABLE("aether::sampleCount"));
    return detail::refusedValue<Int>();
}

} // namespace aether
