// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Launch.h
 * @brief `aether::launchGroups`: runs a group kernel natively on the host.
 *
 * The launcher forms the groups of a launch by the rules the written unit
 * states: `lanes(n)` takes consecutive lanes (the last group may be partial and
 * has its real size); `over(axes...)` takes the lanes along the named axes of
 * the launch's grid, the other axes enumerating the groups in sample order;
 * `key(plane, keys)` takes the lanes that hold one key, in sample order, a
 * key no lane holds being an empty group. It runs the lanes of one group together, one
 * host thread per lane, each seeing its group as `Group::of(rank, size,
 * barrier, context)`, and the groups one after another.
 *
 *     aether::launchGroups(aether::lanes(8), sampleCount,
 *         [&](std::size_t sample) {
 *         groupTotal(x[sample], y[sample]);
 *     });
 *
 * This is the reference meaning of the author form, not the fast path: a thread
 * per lane and a barrier per phase. The unit the writers emit runs the same
 * kernel as loops over the lanes of each group.
 *
 * This header also holds the host definitions of what `aether/group/Group.h`
 * declares (`scratch`, the combines, the memberships, `group`); a kernel's
 * translation unit includes it to run natively. Host only.
 */

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <type_traits>
#include <typeindex>
#include <vector>

#include "aether/group/Common.h"
#include "aether/group/Group.h"
#include "aether/group/Shared.h"

namespace aether {

template<class T>
T& Scratch<T>::operator[](const Int& place) const
{
    if (place < 0 || place >= size_) {
        detail::stopGroup("Scratch::operator[]",
            "place " + std::to_string(place) + " is outside the group of "
                + std::to_string(size_),
            "index with a place of the group or read with at(place, rule)");
    }
    return elements_[place];
}

template<class T>
T Scratch<T>::at(const Int& place, EdgeRule rule) const
{
    const std::size_t index = rule(place, static_cast<std::size_t>(size_));
    // `edge::zero` answers with the size itself for a place outside the group.
    if (index == static_cast<std::size_t>(size_)) {
        return T{ };
    }
    if (index > static_cast<std::size_t>(size_)) {
        detail::stopGroup("Scratch::at",
            "place " + std::to_string(place) + " is outside the group of "
                + std::to_string(size_) + " under the rule given",
            "use edge::clamp, edge::wrap or edge::zero, or a place of the "
            "group");
    }
    return elements_[index];
}

template<class T>
Scratch<T> Group::scratch(const char* name) const
{
    static_assert(std::is_trivially_copyable_v<T>,
        "aether::Group::scratch holds plain values");
    detail::LaneState& lane = detail::laneOf("Group::scratch");
    bool sameType           = true;
    std::byte* bytes        = lane.shared->plane(
        name, std::type_index(typeid(T)), sizeof(T), sameType);
    if (!sameType) {
        detail::stopGroup("Group::scratch",
            std::string("the plane ") + name
                + " is declared with two element types",
            "give each scratch plane of the group one name and one type");
    }
    return Scratch<T>(reinterpret_cast<T*>(bytes), size_);
}

template<class V, class Fold>
V Group::combine(const V& x, Fold fold) const
{
    static_assert(
        std::is_trivially_copyable_v<V> && sizeof(V) <= detail::slotBytes,
        "aether::Group combines plain values of at most 32 bytes");
    detail::GroupShared& shared = *detail::laneOf("Group").shared;
    std::memcpy(shared.slot(rank_), &x, sizeof(V));
    barrier();
    std::vector<V> values;
    values.reserve(static_cast<std::size_t>(size_));
    for (int k = 0; k < size_; ++k) {
        V value;
        std::memcpy(&value, shared.slot(k), sizeof(V));
        values.push_back(value);
    }
    const V folded = fold(values);
    barrier();
    return folded;
}

template<class V>
V Group::sum(const V& x) const
{
    return combine(x, [](std::vector<V>& values) {
        const int n = static_cast<int>(values.size());
        int width   = 1;
        while (width * 2 < n) {
            width *= 2;
        }
        for (; width >= 1; width /= 2) {
            for (int t = 0; t < std::min(n - width, width); ++t) {
                values[t] = values[t] + values[t + width];
            }
        }
        return values[0];
    });
}

template<class V>
V Group::sum(const V& x, order::Sample) const
{
    return combine(x, [](std::vector<V>& values) {
        V total = values[0];
        for (std::size_t k = 1; k < values.size(); ++k) {
            total = total + values[k];
        }
        return total;
    });
}

template<class V>
V Group::min(const V& x) const
{
    return combine(x, [](std::vector<V>& values) {
        return *std::min_element(values.begin(), values.end());
    });
}

template<class V>
V Group::max(const V& x) const
{
    return combine(x, [](std::vector<V>& values) {
        return *std::max_element(values.begin(), values.end());
    });
}

template<class B>
B Group::any(const B& flag) const
{
    return combine(flag, [](std::vector<B>& values) {
        return static_cast<B>(std::any_of(
            values.begin(), values.end(), [](const B& v) { return bool(v); }));
    });
}

template<class B>
B Group::all(const B& flag) const
{
    return combine(flag, [](std::vector<B>& values) {
        return static_cast<B>(std::all_of(
            values.begin(), values.end(), [](const B& v) { return bool(v); }));
    });
}

template<class V>
V Group::scan(const V& x) const
{
    return combine(x, [this](std::vector<V>& values) {
        V total = values[0];
        for (int k = 1; k <= rank_; ++k) {
            total = total + values[k];
        }
        return total;
    });
}

template<class V>
V Group::scan(const V& x, Exclusive) const
{
    return combine(x, [this](std::vector<V>& values) {
        V total{ };
        for (int k = 0; k < rank_; ++k) {
            total = total + values[k];
        }
        return total;
    });
}

/** @brief Membership: `count` consecutive lanes make a group. */
inline detail::Membership lanes(long count)
{
    detail::Membership m;
    m.kind  = detail::MembershipKind::count;
    m.count = count;
    return m;
}

/** @brief Membership: the lanes along the named axes make a group; the other
 * axes of the launch tell the groups apart. */
template<std::size_t... Extents>
detail::Membership over(const Axis<Extents>&... axes)
{
    detail::Membership m;
    m.kind = detail::MembershipKind::axes;
    for (const char* label : { axes.label()... }) {
        if (label == nullptr) {
            detail::stopGroup("over", "an axis has no label",
                "construct the axis with its name: Axis<N>(\"name\")");
        }
        m.labels.emplace_back(label);
    }
    return m;
}

/** @brief Membership: the lanes whose integer `plane` value is equal make a
 * group; every value lies in `[0, keys)`. */
template<class Plane, class Keys>
detail::Membership key(const Plane& plane, Keys keys)
{
    detail::Membership m;
    m.kind      = detail::MembershipKind::key;
    m.keys      = static_cast<long>(keys);
    m.plane     = &plane;
    m.planeData = plane.data();
    m.readKey   = [](const void* p, std::size_t sample) {
        return static_cast<long>((*static_cast<const Plane*>(p))(sample));
    };
    return m;
}

/** @brief The group the launcher runs this lane under. The first statement of
 * a kernel's body, once; the membership must be the one the launcher was given.
 */
inline Group group(const detail::Membership& membership)
{
    detail::LaneState& lane = detail::laneOf("group");
    if (lane.declared) {
        detail::stopGroup("group", "the body declares its group twice",
            "declare the group once, as the first statement of the body");
    }
    if (!(membership == *lane.membership)) {
        detail::stopGroup("group",
            "the body declares " + membership.spelled()
                + " and the launcher was given " + lane.membership->spelled(),
            "give the launcher the membership the body declares");
    }
    lane.declared   = true;
    auto trampoline = +[](void* sync) {
        static_cast<std::barrier<>*>(sync)->arrive_and_wait();
    };
    return Group::of(
        lane.rank, lane.shared->size(), trampoline, &lane.shared->sync());
}

/** @brief The group a `key` membership and its `maxSize` describe. */
inline Group group(detail::Membership membership, const MaxSize& largest)
{
    membership.maxSize = largest.lanes;
    return group(membership);
}


} // namespace aether

namespace aether {

namespace detail {

/** @brief The lanes of every group of a launch, groups in order, lanes of a
 * group in sample order. */
using GroupLanes = std::vector<std::vector<std::size_t>>;

/** @brief The groups of `sampleCount` samples under `lanes(n)`. */
inline GroupLanes formByCount(const Membership& m, std::size_t sampleCount)
{
    if (m.count < 1) {
        stopGroup("launchGroups",
            "lanes(" + std::to_string(m.count) + ") is empty",
            "give a group at least one lane");
    }
    const auto size = static_cast<std::size_t>(m.count);
    GroupLanes groups;
    for (std::size_t first = 0; first < sampleCount; first += size) {
        std::vector<std::size_t> lanes;
        const std::size_t end = std::min(first + size, sampleCount);
        for (std::size_t sample = first; sample < end; ++sample) {
            lanes.push_back(sample);
        }
        groups.push_back(std::move(lanes));
    }
    return groups;
}

/** @brief The groups of `sampleCount` samples under `key(plane, keys)`:
 * group `k` holds the samples of key `k`. */
inline GroupLanes formByKey(const Membership& m, std::size_t sampleCount)
{
    GroupLanes groups(static_cast<std::size_t>(m.keys));
    for (std::size_t sample = 0; sample < sampleCount; ++sample) {
        const long keyOfSample = m.readKey(m.plane, sample);
        if (keyOfSample < 0 || keyOfSample >= m.keys) {
            stopGroup("launchGroups",
                "sample " + std::to_string(sample) + " holds key "
                    + std::to_string(keyOfSample) + " outside [0, "
                    + std::to_string(m.keys) + ")",
                "keep every key of the plane below the number of keys");
        }
        groups[static_cast<std::size_t>(keyOfSample)].push_back(sample);
    }
    for (std::size_t k = 0; k < groups.size(); ++k) {
        if (m.maxSize >= 0
            && groups[k].size() > static_cast<std::size_t>(m.maxSize)) {
            stopGroup("launchGroups",
                "the group of key " + std::to_string(k) + " holds "
                    + std::to_string(groups[k].size())
                    + " lanes, above maxSize(" + std::to_string(m.maxSize)
                    + ")",
                "raise the maxSize or give the samples more keys");
        }
    }
    groups.erase(
        std::remove_if(groups.begin(), groups.end(),
            [](const std::vector<std::size_t>& g) { return g.empty(); }),
        groups.end());
    return groups;
}

/** @brief The groups of a launch over `grid` (the last axis varying fastest)
 * under `over(axes...)`: the group is the coordinates along the other axes. */
inline GroupLanes formByAxes(
    const Membership& m, const std::vector<GridAxis>& grid)
{
    std::vector<bool> spanned(grid.size(), false);
    for (const std::string& label : m.labels) {
        bool found = false;
        for (std::size_t a = 0; a < grid.size(); ++a) {
            if (label == grid[a].label) {
                spanned[a] = found = true;
            }
        }
        if (!found) {
            stopGroup("launchGroups", "the grid has no axis " + label,
                "name in the grid every axis the group spans");
        }
    }
    std::size_t sampleCount = 1;
    for (const GridAxis& axis : grid) {
        sampleCount *= axis.extent;
    }
    std::size_t groupCount = 1;
    for (std::size_t a = 0; a < grid.size(); ++a) {
        groupCount *= spanned[a] ? 1 : grid[a].extent;
    }
    GroupLanes groups(groupCount);
    for (std::size_t sample = 0; sample < sampleCount; ++sample) {
        std::size_t rest  = sample;
        std::size_t id    = 0;
        std::size_t radix = 1;
        // the coordinates from the last axis, the fastest, to the first
        for (std::size_t a = grid.size(); a-- > 0;) {
            const std::size_t coordinate = rest % grid[a].extent;
            rest /= grid[a].extent;
            if (!spanned[a]) {
                id += coordinate * radix;
                radix *= grid[a].extent;
            }
        }
        groups[id].push_back(sample);
    }
    return groups;
}

/** @brief Runs each group of `groups` in turn: one thread per lane, each under
 * the lane state that makes `group(membership)` answer. */
inline void runGroups(const Membership& m, const GroupLanes& groups,
    const std::function<void(std::size_t)>& body)
{
    for (const std::vector<std::size_t>& lanes : groups) {
        GroupShared shared(static_cast<int>(lanes.size()));
        std::vector<std::thread> threads;
        for (std::size_t rank = 0; rank < lanes.size(); ++rank) {
            threads.emplace_back([&, rank] {
                LaneState state{ &shared, &m, static_cast<int>(rank), false };
                currentLane() = &state;
                body(lanes[rank]);
                currentLane() = nullptr;
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
    }
}

/** @brief Stops a launch whose membership needs a grid but was given none, or
 * the reverse. */
inline void needGrid(const Membership& m, bool hasGrid)
{
    const bool wantsGrid = m.kind == MembershipKind::axes;
    if (wantsGrid != hasGrid) {
        stopGroup("launchGroups",
            wantsGrid ? "over(...) needs the extents of the launch's axes"
                      : m.spelled() + " takes the number of lanes, not a grid",
            wantsGrid ? "pass the grid, one GridAxis per axis"
                      : "pass the lane count");
    }
}

} // namespace detail

/** @brief Runs `body(sample)` for each of `sampleCount` samples, the lanes
 * of one group together, under the membership `lanes(n)` or `key(plane, keys)`. */
inline void launchGroups(const detail::Membership& membership,
    std::size_t sampleCount, const std::function<void(std::size_t)>& body)
{
    detail::needGrid(membership, false);
    const detail::GroupLanes groups
        = membership.kind == detail::MembershipKind::count
        ? detail::formByCount(membership, sampleCount)
        : detail::formByKey(membership, sampleCount);
    detail::runGroups(membership, groups, body);
}

/** @brief The same under `key(plane, keys)` with the largest group stated. */
inline void launchGroups(detail::Membership membership, const MaxSize& largest,
    std::size_t sampleCount, const std::function<void(std::size_t)>& body)
{
    membership.maxSize = largest.lanes;
    launchGroups(membership, sampleCount, body);
}

/** @brief Runs `body(sample)` for each sample of the launch shape `grid`
 * (the last axis varying fastest), the lanes along the axes of `over(...)` together. */
inline void launchGroups(const detail::Membership& membership,
    const std::vector<GridAxis>& grid,
    const std::function<void(std::size_t)>& body)
{
    detail::needGrid(membership, true);
    detail::runGroups(membership, detail::formByAxes(membership, grid), body);
}

} // namespace aether
