// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Scatter.h
 * @brief A scatter of values into a plane by key, with the contract that states
 * how the adds that meet at one key combine.
 *
 *     aether::scatter(bins, aether::contract::ordered)[key] += v;
 *     aether::scatter(bins, aether::contract::ordered)[key].min(v);
 *
 * `.min` and `.max` fold the values that meet at a key into the plane's
 * element, in sample order; the contract must be `ordered` (the unordered fold
 * is `aether::accum::atomic::minAt` and `maxAt`). The winner of each element is
 * read from the bound plan, not in the kernel body.
 *
 * Many samples may share a key. Named with no contract the adds are
 * compensated; `contract::ordered` adds each key's values in sample order and
 * `contract::automatic` leaves the choice to the build. An element is also
 * named with an edge rule, `.at(key, aether::edge::clamp)`, as a read is. What
 * a scatter means is stated by the IR a kernel is raised into; a single call
 * has no other samples to meet at a key, so every entry stops a native build
 * with the one message of `aether/raise/refusal.h`. The trace arm replaces this
 * header with one that records the update (`aether/raise/arm`).
 */

#include "aether/accum/Contract.h"
#include "aether/raise/real.h"
#include "aether/raise/refusal.h"
#include "aether/view/Edge.h"

namespace aether::detail {

/** @brief What `scatter(...)[key]` gives: the element that `+=` adds into.
 * Declared only: the entry that returns it has stopped the build. */
struct ScatterElement {
    ScatterElement& operator+=(const Real&);
    ScatterElement& min(const Real&);
    ScatterElement& max(const Real&);
};

/** @brief What `scatter(...)` gives: the plane, to be indexed by key. */
struct ScatterTarget {
    ScatterElement operator[](const Int&) const;
    /** @brief The element at `key` under the edge rule `rule` (`edge::clamp`,
     * `wrap`, `zero`). */
    ScatterElement at(const Int&, std::size_t (*rule)(int, std::size_t)) const;
};

} // namespace aether::detail

namespace aether {

/** @brief The plane `plane`, to add into by key with compensated adds. */
template<class Plane>
detail::ScatterTarget scatter(const Plane&)
{
    static_assert(
        detail::notRunnable<Plane>, AETHER_NOT_RUNNABLE("aether::scatter"));
    return detail::refusedValue<detail::ScatterTarget>();
}

/** @brief The plane `plane`, to add into by key in sample order. */
template<class Plane>
detail::ScatterTarget scatter(const Plane&, contract::Ordered)
{
    static_assert(
        detail::notRunnable<Plane>, AETHER_NOT_RUNNABLE("aether::scatter"));
    return detail::refusedValue<detail::ScatterTarget>();
}

/** @brief The plane `plane`, to add into by key with compensated adds, as when
 * no contract is named. */
template<class Plane>
detail::ScatterTarget scatter(const Plane&, contract::Compensated)
{
    static_assert(
        detail::notRunnable<Plane>, AETHER_NOT_RUNNABLE("aether::scatter"));
    return detail::refusedValue<detail::ScatterTarget>();
}

/** @brief The plane `plane`, to add into by key with the rule left to the
 * build. */
template<class Plane>
detail::ScatterTarget scatter(const Plane&, contract::Automatic)
{
    static_assert(
        detail::notRunnable<Plane>, AETHER_NOT_RUNNABLE("aether::scatter"));
    return detail::refusedValue<detail::ScatterTarget>();
}

} // namespace aether
