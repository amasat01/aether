// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file reduce.h
 * @brief The traced `aether::sum`, `min`, `max` and `mean` of
 * `aether/accum/SampleReduce.h`: each records one `ReduceSamples` of the IR
 * over all the samples, the sum with the contract the author named.
 *
 * The mean is the sum of each sample's value divided by the number of samples,
 * as a mean over all the samples is stated in the IR.
 */

#include <string>

#include "aether/accum/Contract.h"
#include "aether/raise/real.h"
#include "aether/raise/samples.h"

namespace aether::trace::samples {

/** @brief The reduction `op` (`sum`, `min`, `max`) of `value` over all the
 * samples, under `contract` (`auto`, `ordered`, `compensated`). */
inline Real reduce(const char* op, const char* contract, const Real& value)
{
    return Real(makeNew("ReduceSamples",
        std::string("(('op', '") + op + "'), ('value', #0), ('contract', '"
            + contract + "'), ('kept', ()))",
        { value.node() }));
}

} // namespace aether::trace::samples

namespace aether {

/** @brief The sum of `x` over all the samples, added in the order the target
 * chooses. */
inline Real sum(const Real& x)
{
    return trace::samples::reduce("sum", "auto", x);
}

/** @brief The sum of `x` over all the samples, added in sample order. */
inline Real sum(const Real& x, contract::Ordered)
{
    return trace::samples::reduce("sum", "ordered", x);
}

/** @brief The sum of `x` over all the samples, with the rounding error of each
 * addition carried along. */
inline Real sum(const Real& x, contract::Compensated)
{
    return trace::samples::reduce("sum", "compensated", x);
}

/** @brief The smallest value of `x` over all the samples. */
inline Real min(const Real& x)
{
    return trace::samples::reduce("min", "auto", x);
}

/** @brief The largest value of `x` over all the samples. */
inline Real max(const Real& x)
{
    return trace::samples::reduce("max", "auto", x);
}

/** @brief The mean of `x` over all the samples. */
inline Real mean(const Real& x)
{
    const Real count(trace::makeOp("cast", { sampleCount().node() }, "'f64'"));
    return trace::samples::reduce("sum", "auto", x / count);
}

} // namespace aether
