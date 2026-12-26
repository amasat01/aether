// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file samples.h
 * @brief The traced `aether::sampleIndex`, `samplePosition` and `sampleCount`
 * of `aether/index/Sample.h`, each recording the element the IR has for it.
 *
 * The index and the position are `SampleIndex` and `SamplePosition` nodes; the
 * count is the leaf of role `nsamples` that the sample count is read from.
 */

#include "aether/raise/real.h"

namespace aether {

/** @brief The index of the sample the kernel body runs for. */
inline Int sampleIndex()
{
    return Int(trace::makeNew("SampleIndex", "()"));
}

/** @brief The position of this sample among the samples of the launch. */
inline Int samplePosition()
{
    return Int(trace::makeNew("SamplePosition", "()"));
}

/** @brief The number of samples of the run. */
inline Int sampleCount()
{
    return Int(trace::makeNode("Leaf", "i32", { },
        trace::leafFields("nsamples", "nsamples", "n_samples")));
}

} // namespace aether
