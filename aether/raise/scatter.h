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
 * `.min(v)` and `.max(v)` of a scatter under `contract::ordered` record the
 * `Update` that folds `v` into the element in sample order.
 *
 * With no contract, or `contract::compensated`, the add is a compensated sum
 * in no fixed order; `contract::ordered` states the sample order and leaves the
 * summation to the target; `contract::automatic` states neither. `.at(key,
 * rule)` names the edge rule of the element, as a read does.
 */

#include "aether/accum/Contract.h"
#include "aether/raise/real.h"
#include "aether/raise/views.h"

namespace aether::trace::planes {

/** @brief `scatter(plane, contract)[key]`: the element that `+=` adds into. */
class ScatterElement {
public:
    ScatterElement(ViewPlane& plane, rx_node key, const char* summation,
        const char* order, const char* edge)
        : plane_(plane)
        , key_(key)
        , summation_(summation)
        , order_(order)
        , edge_(edge)
    {
    }

    /** @brief Adds `value` into the element. */
    ScatterElement& operator+=(const Real& value)
    {
        plane_.accumulate(value.node(), key_, summation_, order_, edge_);
        return *this;
    }

    /** @brief Folds `value` into the element as the smallest value met, in
     * sample order. */
    ScatterElement& min(const Real& value) { return fold("min", value); }

    /** @brief Folds `value` into the element as the largest value met, in
     * sample order. */
    ScatterElement& max(const Real& value) { return fold("max", value); }

private:
    ScatterElement& fold(const char* op, const Real& value)
    {
        if (std::string(order_) != "sample")
            refuse(4,
                std::string("aether::scatter(...)[key].") + op
                    + " needs contract::ordered; an unordered fold is "
                      "aether::accum::atomic::"
                    + op + "At");
        plane_.fold(value.node(), key_, op, order_, edge_);
        return *this;
    }

    ViewPlane& plane_;
    rx_node key_;
    const char* summation_;
    const char* order_;
    const char* edge_;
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
        return { plane_, key.node(), summation_, order_, "unchecked" };
    }

    /** @brief The element at `key` under the edge rule `rule`
     * (`aether::edge::clamp`, `wrap`, `zero`). */
    ScatterElement at(
        const Int& key, std::size_t (*rule)(int, std::size_t)) const
    {
        return { plane_, key.node(), summation_, order_, edgeName(rule) };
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
    return { plane.plane(), "auto", "sample" };
}

/** @brief The plane `plane`, to add into by key with compensated adds, as when
 * no contract is named. */
template<class Plane>
trace::planes::ScatterTarget scatter(const Plane& plane, contract::Compensated)
{
    return { plane.plane(), "compensated", "any" };
}

/** @brief The plane `plane`, to add into by key with the rule left to the
 * build. */
template<class Plane>
trace::planes::ScatterTarget scatter(const Plane& plane, contract::Automatic)
{
    return { plane.plane(), "auto", "any" };
}

} // namespace aether
