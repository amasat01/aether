// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Terminated.h
 * @brief The terminated mask of a kernel, as an author finishes samples with
 * it.
 *
 * A kernel takes the mask as a parameter and ends a sample's run by assigning
 * the condition that finishes it, once:
 *
 *     void step(aether::PerSample<Real> x, aether::Terminated terminated) {
 *         terminated = x > 3.0;
 *     }
 *
 * The mask is set-only: a sample that is finished stays finished. What the
 * mask means is stated by the IR a kernel is raised into; a single call has no
 * launch to finish a sample in, so the assignment stops a native build with
 * the one message of `aether/raise/refusal.h`. The trace arm replaces this
 * header with one that records the finish (`aether/raise/arm`).
 */

#include "aether/raise/refusal.h"

namespace aether {

/** @brief The mask of the samples that are finished. */
class Terminated {
public:
    /** @brief Finishes the samples for which `condition` holds. */
    template<class Condition>
    Terminated& operator=(const Condition&)
    {
        static_assert(detail::notRunnable<Condition>,
            AETHER_NOT_RUNNABLE("aether::Terminated"));
        return *this;
    }
};

} // namespace aether
