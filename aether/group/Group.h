// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Group.h
 * @brief A group of lanes, as a kernel author writes it.
 *
 * A group is a set of lanes that know their place in it (`rank`, `size`), meet
 * at a barrier, share scratch planes indexed by place and combine one value per
 * lane (`sum`, `min`, `max`, `any`, `all`, `scan`). The declaration is the
 * first statement of a kernel's body, once:
 *
 *     aether::Group g = aether::group(aether::lanes(8));
 *
 * What a group means is stated by the IR a kernel is raised into; no native
 * launcher runs one. In a normal build every entry of this header therefore
 * stops the compiler with `AETHER_GROUP_NOT_RUNNABLE`. The trace arm replaces
 * this header with one that records the group (`aether/raise/arm`).
 */

#include <cstddef>

#include "aether/group/Tags.h"
#include "aether/raise/real.h"

/** @brief The one message of every entry of this header in a normal build. */
#define AETHER_GROUP_NOT_RUNNABLE                                              \
    "aether::Group cannot run in a native build: raise the kernel with the "   \
    "raise driver (the trace arm) and run the unit it writes"

namespace aether {

namespace detail {

/** @brief False for every argument; a dependent condition keeps a
 * `static_assert` from firing until an entry is used. */
template<class...>
inline constexpr bool groupNotRunnable = false;

/** @brief Declared and never defined: the value an entry that cannot run
 * would return. */
template<class T>
T neverRuns();

/** @brief What a membership constructor returns, so that the compiler reports
 * the entry that stopped it and nothing after it. */
struct Membership { };

} // namespace detail

/** @brief A scratch plane of a group: one `T` per place of the group. */
template<class T>
class Scratch {
public:
    /** @brief The element at `place`, to read or to store into. */
    T& operator[](const Int&) const
    {
        static_assert(detail::groupNotRunnable<T>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<T&>();
    }

    /** @brief The element at `place` under the edge rule `rule`
     * (`edge::clamp`, `edge::wrap`, `edge::unchecked`) for a place outside the
     * plane. */
    T at(const Int&, EdgeRule) const
    {
        static_assert(detail::groupNotRunnable<T>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<T>();
    }
};

/** @brief The lanes that make one group. */
class Group {
public:
    /** @brief This lane's place in its group, from 0. */
    template<class Unused = void>
    Int rank() const
    {
        static_assert(
            detail::groupNotRunnable<Unused>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<Int>();
    }

    /** @brief The number of lanes of this lane's group. */
    template<class Unused = void>
    Int size() const
    {
        static_assert(
            detail::groupNotRunnable<Unused>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<Int>();
    }

    /** @brief Ends the phase: every lane of the group reaches this point
     * before any goes on, so scratch stored before it is visible after it. */
    template<class Unused = void>
    void barrier() const
    {
        static_assert(
            detail::groupNotRunnable<Unused>, AETHER_GROUP_NOT_RUNNABLE);
    }

    /** @brief Declares the scratch plane `name`, one `T` (a scalar) per place
     * of the group. */
    template<class T>
    Scratch<T> scratch(const char*) const
    {
        static_assert(detail::groupNotRunnable<T>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<Scratch<T>>();
    }

    /** @brief The sum of `x` over the lanes of the group, the same on every
     * lane, added in a fixed tree. */
    template<class V>
    V sum(const V&) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }

    /** @brief The sum of `x` over the group, added one lane after the other in
     * rank order. */
    template<class V>
    V sum(const V&, order::Lane) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }

    /** @brief The minimum of `x` over the group. */
    template<class V>
    V min(const V&) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }

    /** @brief The maximum of `x` over the group. */
    template<class V>
    V max(const V&) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }

    /** @brief Whether `flag` holds on any lane of the group. */
    template<class B>
    B any(const B&) const
    {
        static_assert(detail::groupNotRunnable<B>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<B>();
    }

    /** @brief Whether `flag` holds on every lane of the group. */
    template<class B>
    B all(const B&) const
    {
        static_assert(detail::groupNotRunnable<B>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<B>();
    }

    /** @brief The running sum of `x` over the lanes in rank order, the lane's
     * own value included. */
    template<class V>
    V scan(const V&) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }

    /** @brief The running sum of `x` over the lanes in rank order, the lane's
     * own value left out. */
    template<class V>
    V scan(const V&, Exclusive) const
    {
        static_assert(detail::groupNotRunnable<V>, AETHER_GROUP_NOT_RUNNABLE);
        return detail::neverRuns<V>();
    }
};

/** @brief Membership: `count` consecutive lanes make a group. */
template<class Count>
constexpr detail::Membership lanes(Count)
{
    static_assert(detail::groupNotRunnable<Count>, AETHER_GROUP_NOT_RUNNABLE);
    return { };
}

/** @brief Membership: the lanes along the named axes make a group; the other
 * axes of the launch tell the groups apart. */
template<std::size_t... Extents>
constexpr detail::Membership over(const Axis<Extents>&...)
{
    static_assert(
        detail::groupNotRunnable<Axis<Extents>...>, AETHER_GROUP_NOT_RUNNABLE);
    return { };
}

/** @brief Membership: the lanes whose integer `plane` value is equal make a
 * group; every value lies in `[0, keys)`. */
template<class Plane, class Keys>
constexpr detail::Membership key(const Plane&, Keys)
{
    static_assert(
        detail::groupNotRunnable<Plane, Keys>, AETHER_GROUP_NOT_RUNNABLE);
    return { };
}

/** @brief The largest number of lanes of one group of a `key` membership;
 * needed when the body declares scratch. */
template<class Count>
constexpr detail::Membership maxSize(Count)
{
    static_assert(detail::groupNotRunnable<Count>, AETHER_GROUP_NOT_RUNNABLE);
    return { };
}

/** @brief The group a membership (and, for `key`, a `maxSize`) describes. The
 * first statement of a kernel's body, once. */
template<class... Parts>
Group group(const Parts&...)
{
    static_assert(
        detail::groupNotRunnable<Parts...>, AETHER_GROUP_NOT_RUNNABLE);
    return Group{ };
}

} // namespace aether
