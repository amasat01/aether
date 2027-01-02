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
 * A group is made by whoever launches its lanes. `Group::of` makes the group a
 * host team or a device block runs under; the place (`rank`, `size`) and the
 * barrier run there. `aether::launchGroups` (`aether/group/Launch.h`) runs a
 * group kernel natively: one host thread per lane, the lanes of one group
 * together, the groups one after another. That is the reference meaning of the
 * author form, not the fast path: the unit the writers emit runs each phase as
 * one loop over the lanes. `scratch`, the combines and `group` need a launcher
 * and stop by name without one. The trace arm replaces this header with one
 * that records the group (`aether/raise/arm`).
 */

#include <cstddef>

#include "aether/group/Tags.h"
#include "aether/macros.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"

namespace aether {

namespace detail {
/** @brief How the lanes of a launch are put into groups; defined by the
 * launcher's header. */
struct Membership;
} // namespace detail

/** @brief A scratch plane of a group: one `T` per place of the group, shared by
 * the lanes of the group. Made by `Group::scratch`. */
template<class T>
class Scratch {
public:
    /** @brief The element at `place`, to read or to store into; a place outside
     * `[0, size)` stops (`at` takes an edge rule for such a place). */
    AETHER_DEVICEHOST() T& operator[](const Int& place) const;

    /** @brief The element at `place` under the edge rule `rule`
     * (`edge::clamp`, `edge::wrap`, `edge::unchecked`) for a place outside the
     * plane. */
    AETHER_DEVICEHOST() T at(const Int& place, EdgeRule rule) const;

private:
    friend class Group;
    AETHER_DEVICEHOST()
    Scratch(T* elements, int size)
        : elements_(elements)
        , size_(size)
    {
    }

    T* elements_;
    int size_;
};

/**
 * @brief The lanes that make one group.
 *
 * Whoever launches the lanes (a host team of threads, a device block, the
 * launcher of `aether/group/Launch.h`) makes the group with `of`; the lane then
 * asks it for its place and meets the others at its barrier. These run on the
 * host and on the device. The members that combine the lanes' values or share
 * planes (`scratch`, the reductions, `scan`) are declared here and defined by
 * the launcher's header; on the host each stores the lane's value at its
 * place, meets the group at the barrier, folds the values in rank order and
 * meets again.
 */
class Group {
public:
    /** @brief The group of one lane: rank 0, size 1, a barrier that does
     * nothing. */
    constexpr Group() = default;

    /**
     * @brief The group a launcher made of `size` lanes, as seen from the lane
     * of place `rank`.
     * @param rank This lane's place in the group, from 0.
     * @param size The number of lanes in the group.
     * @param barrier Host only: called by every lane of the group at
     * `barrier()`, with `context`; null for a group of one. On a device the
     * block barrier is used whatever it holds.
     * @param context Host only: the pointer handed to `barrier`.
     */
    AETHER_DEVICEHOST()
    static constexpr Group of(int rank, int size,
        void (*barrier)(void*) = nullptr, void* context = nullptr)
    {
        Group g;
        g.rank_    = rank;
        g.size_    = size;
        g.barrier_ = barrier;
        g.context_ = context;
        return g;
    }

    /** @brief The group of one lane. */
    AETHER_DEVICEHOST() static constexpr Group alone() { return Group{ }; }

    /** @brief This lane's place in its group, from 0 up to `size() - 1`. A
     * plain `int`: the team headers index and count with it, and it is what
     * the trace arm's `Int` is in a normal build. */
    AETHER_DEVICEHOST() constexpr int rank() const { return rank_; }

    /** @brief The number of lanes of this lane's group, as an `int` like
     * `rank()`. */
    AETHER_DEVICEHOST() constexpr int size() const { return size_; }

    /** @brief Ends the phase: every lane of the group reaches this point
     * before any goes on, so memory written before it is visible after it. */
    AETHER_DEVICEHOST() void barrier() const
    {
#if defined(__CUDA_ARCH__)
        __syncthreads();
#else
        if (barrier_ != nullptr) {
            barrier_(context_);
        }
#endif
    }

    /** @brief Declares the scratch plane `name`, one `T` (a scalar) per place
     * of the group. Every lane of the group declares it, in the same order. */
    template<class T>
    AETHER_DEVICEHOST()
    Scratch<T> scratch(const char* name) const;

    /** @brief The sum of `x` over the lanes of the group, the same on every
     * lane, added in a fixed tree: the two halves of the lanes are added, the
     * width halving down to one. */
    template<class V>
    AETHER_DEVICEHOST()
    V sum(const V& x) const;

    /** @brief The sum of `x` over the group, added one member after the other
     * in the order of their samples. */
    template<class V>
    AETHER_DEVICEHOST()
    V sum(const V& x, order::Sample) const;

    /** @brief The retired spelling of the sum in sample order: it does not
     * compile, and the error names `order::sample`. */
    template<class V>
    AETHER_DEVICEHOST()
    V sum(const V& x, order::Lane) const
    {
        static_assert(detail::retired<V>,
            "aether::order::lane is now aether::order::sample");
        return x;
    }

    /** @brief The minimum of `x` over the group. */
    template<class V>
    AETHER_DEVICEHOST()
    V min(const V& x) const;

    /** @brief The maximum of `x` over the group. */
    template<class V>
    AETHER_DEVICEHOST()
    V max(const V& x) const;

    /** @brief Whether `flag` holds on any lane of the group. */
    template<class B>
    AETHER_DEVICEHOST()
    B any(const B& flag) const;

    /** @brief Whether `flag` holds on every lane of the group. */
    template<class B>
    AETHER_DEVICEHOST()
    B all(const B& flag) const;

    /** @brief The running sum of `x` over the lanes in rank order, the lane's
     * own value included. */
    template<class V>
    AETHER_DEVICEHOST()
    V scan(const V& x) const;

    /** @brief The running sum of `x` over the lanes in rank order, the lane's
     * own value left out. */
    template<class V>
    AETHER_DEVICEHOST()
    V scan(const V& x, Exclusive) const;

private:
    /** @brief The value of every lane, stored at its place, met at the
     * barrier, folded by `fold` from the values in rank order, and met again so
     * that no lane stores into the slots before every lane has read them. */
    template<class V, class Fold>
    AETHER_DEVICEHOST()
    V combine(const V& x, Fold fold) const;

    int rank_               = 0;
    int size_               = 1;
    void (*barrier_)(void*) = nullptr;
    void* context_          = nullptr;
};

/** @brief Membership: `count` consecutive lanes make a group. */
AETHER_DEVICEHOST() detail::Membership lanes(long count);

/** @brief Membership: the lanes along the named axes make a group; the other
 * axes of the launch tell the groups apart. */
template<std::size_t... Extents>
AETHER_DEVICEHOST()
detail::Membership over(const Axis<Extents>&... axes);

/** @brief Membership: the lanes whose integer `plane` value is equal make a
 * group; every value lies in `[0, keys)`. */
template<class Plane, class Keys>
AETHER_DEVICEHOST()
detail::Membership key(const Plane& plane, Keys keys);

/** @brief The largest number of lanes of one group of a `key` membership;
 * needed when the body declares scratch. */
struct MaxSize {
    /** @brief Largest number of lanes of one group of the membership. */
    long lanes;
};

/** @brief The largest group `lanes` lanes may make; given to `group` and to the
 * launcher beside a `key` membership. */
AETHER_DEVICEHOST() inline MaxSize maxSize(long lanes)
{
    return MaxSize{ lanes };
}

/** @brief The group the launcher runs this lane under. The first statement of
 * a kernel's body, once; the membership must be the one the launcher was given.
 */
AETHER_DEVICEHOST() Group group(const detail::Membership& membership);

/** @brief The group a `key` membership and its `maxSize` describe. */
AETHER_DEVICEHOST()
Group group(detail::Membership membership, const MaxSize& largest);

} // namespace aether
