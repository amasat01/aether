// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file scatter.h
 * @brief The traced `aether::scatter` of `aether/accum/Scatter.h`: each
 * `scatter(plane, contract)[key] += v` records an `Update` of the IR that adds
 * `v` into the plane at `key`, with the summation and the order the contract
 * states.
 *
 * With no contract, or `contract::compensated`, the add is a compensated sum
 * in no fixed order; `contract::ordered` states the sample order and leaves the
 * summation to the target.
 */

#include "aether/accum/Contract.h"
#include "aether/raise/real.h"
#include "aether/raise/views.h"

namespace aether::trace::planes {

/** @brief `scatter(plane, contract)[key]`: the element that `+=` adds into. */
class ScatterElement {
public:
    ScatterElement(
        ViewPlane& plane, rx_node key, const char* summation, const char* order)
        : plane_(plane)
        , key_(key)
        , summation_(summation)
        , order_(order)
    {
    }

    /** @brief Adds `value` into the element. */
    ScatterElement& operator+=(const Real& value)
    {
        plane_.accumulate(value.node(), key_, summation_, order_);
        return *this;
    }

private:
    ViewPlane& plane_;
    rx_node key_;
    const char* summation_;
    const char* order_;
};

/** @brief `scatter(plane, contract)`: the plane, to be indexed by key. */
class ScatterTarget {
public:
    ScatterTarget(ViewPlane& plane, const char* summation, const char* order)
        : plane_(plane)
        , summation_(summation)
        , order_(order)
    {
    }

    /** @brief The element at `key`. */
    ScatterElement operator[](const Int& key) const
    {
        return { plane_, key.node(), summation_, order_ };
    }

private:
    ViewPlane& plane_;
    const char* summation_;
    const char* order_;
};

} // namespace aether::trace::planes

namespace aether {

/** @brief The plane `plane`, to add into by key with compensated adds. */
template<class Plane>
trace::planes::ScatterTarget scatter(const Plane& plane)
{
    return { plane.plane(), "compensated", "any" };
}

/** @brief The plane `plane`, to add into by key in sample order. */
template<class Plane>
trace::planes::ScatterTarget scatter(const Plane& plane, contract::Ordered)
{
    return { plane.plane(), "auto", "lane" };
}

/** @brief The plane `plane`, to add into by key with compensated adds, as when
 * no contract is named. */
template<class Plane>
trace::planes::ScatterTarget scatter(const Plane& plane, contract::Compensated)
{
    return { plane.plane(), "compensated", "any" };
}

} // namespace aether
