// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file group.h
 * @brief The traced `aether::Group`: the spellings of `aether/group/Group.h`,
 * each recording the element the IR has for it.
 *
 * The declaration `aether::Group g = aether::group(...)` states the membership
 * and opens the group for the rest of the body. `rank`, `size`, `barrier`,
 * the reductions, the scans and the scratch planes record `GroupRank`,
 * `GroupSize`, `Barrier`, `GroupReduce`, `GroupScan`, `Scratch` and the
 * `Update` and `At` that store into and read it. When the body has run, every
 * sink it made (scratch stores, barriers, stores at a computed index) and every
 * plane it assigned becomes the body of one `Group` node, which is the kernel's
 * only root.
 */

#include <algorithm>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "aether/group/Tags.h"
#include "aether/raise/real.h"
#include "aether/raise/views.h"
#include "aether/view/Edge.h"

namespace aether::trace::groups {

/** @brief The group of the kernel being recorded and what it was declared
 * with; every `-1` is "not stated". */
struct State {
    bool declared = false;
    /** @brief `count`, `axes` or `key`; empty until a membership is given. */
    std::string membership;
    long count = -1;
    long keys  = -1;
    /** @brief The largest group of a `key` membership. */
    long maxSize = -1;
    rx_node key  = kNone;
    /** @brief The labels of the axes one group spans. */
    std::vector<std::string> over;
    /** @brief The launch shape, one entry per axis parameter; extent `-1` is
     * decided at launch. */
    std::vector<std::pair<std::string, long>> grid;
    std::vector<rx_node> scratches;
};

/** @brief The state of the group of the kernel being recorded; one per
 * process. */
inline State& state()
{
    static State current;
    return current;
}

/** @brief The text of a whole number, or `None` when it is not stated. */
inline std::string number(long value)
{
    return value < 0 ? "None" : std::to_string(value);
}

/** @brief The number of places a scratch plane of the group holds, `-1` when
 * the membership does not state it. */
inline long places(const State& s)
{
    if (s.membership == "count")
        return s.count;
    if (s.membership == "key")
        return s.maxSize;
    long product = 1;
    for (const auto& [label, extent] : s.grid) {
        const bool spanned
            = std::find(s.over.begin(), s.over.end(), label) != s.over.end();
        if (!spanned)
            continue;
        if (extent < 0)
            return -1;
        product *= extent;
    }
    return product;
}

/** @brief A tuple of values as the IR's value text writes it. */
inline std::string tupleText(const std::vector<std::string>& items)
{
    std::string text = "(";
    for (const std::string& item : items)
        text += item + ", ";
    return text + ")";
}

/** @brief The text of the scratch plane's axes: one axis, `rank`, over the
 * places of the group. */
inline std::string scratchAxes(const State& s)
{
    return "(('rank', " + number(places(s)) + ", ), )";
}

/** @brief Membership: `count` consecutive lanes. */
struct Lanes {
    long count;
};
/** @brief Membership: the lanes along the axes labelled `labels`. */
struct Over {
    std::vector<std::string> labels;
};
/** @brief Membership: the lanes whose key (the node) is equal, every key in
 * `[0, keys)`. */
struct Key {
    rx_node node;
    long keys;
};
/** @brief The largest group of a `key` membership. */
struct MaxSize {
    long count;
};

/** @brief Records the membership kind `membership` on `s`; refuses a second
 * membership on the same group. */
inline void takeMembership(State& s, const char* membership)
{
    if (!s.membership.empty())
        planes::refuse(4,
            "aether::group takes exactly one membership (lanes, over or key); "
            "it was given more than one");
    s.membership = membership;
}

/** @brief Gives the group `part.count` consecutive lanes. */
inline void apply(State& s, const Lanes& part)
{
    takeMembership(s, "count");
    s.count = part.count;
}
/** @brief Gives the group the lanes along the axes `part.labels`. */
inline void apply(State& s, const Over& part)
{
    takeMembership(s, "axes");
    s.over = part.labels;
}
/** @brief Gives the group the lanes of equal key `part.node`, every key in
 * `[0, part.keys)`. */
inline void apply(State& s, const Key& part)
{
    takeMembership(s, "key");
    s.key  = part.node;
    s.keys = part.keys;
}
/** @brief States the largest group of a `key` membership. */
inline void apply(State& s, const MaxSize& part)
{
    s.maxSize = part.count;
}

/** @brief Refuses a group element used inside a branch or a loop: a group sits
 * at the top level of the body. */
inline void requireTopLevel(const char* what)
{
    if (tape().branchDepth > 0 || tape().loopDepth > 0)
        planes::refuse(6,
            std::string(what)
                + " sits in a branch or a loop body; a group holds neither, "
                  "write it at the top level of the kernel");
}

/** @brief The IR's text of a shape: `()` for a scalar, `(3,)` for a vector. */
inline std::string shapeText(const Shape& shape)
{
    std::string text;
    for (const std::int64_t extent : shape)
        text += std::to_string(extent) + ",";
    return "(" + text + ")";
}

/** @brief A traced vector `Item<Real, N>`: the one non-scalar value a group
 * holds in scratch. A group combines scalars, so a vector is combined one
 * component at a time, as the library's own group does. */
template<class T>
concept TracedVector = requires {
    requires T::Rank == 1;
    T::Size;
};

/** @brief The scratch plane of a group: its leaf, its name and the type of one
 * element.
 */
struct ScratchPlane {
    std::string name;
    const char* dtype;
    rx_node leaf;
    std::string axes;
    Shape shape;

    /** @brief The store of `value` at `place`; it joins the group's body. */
    void store(rx_node place, rx_node value) const
    {
        requireTopLevel("a store into a scratch plane");
        tape().commit(makeNew("Update",
            "(('name', '" + name
                + "'), ('value', #0), ('indices', (#1, )), "
                  "('op', 'store'), ('summation', 'auto'), ('role', "
                  "'scratch'), "
                  "('order', 'any'), ('conflict', 'unique'), "
                  "('returns_old', False), ('edge', 'unchecked'), ('axes', "
                + axes + "))",
            { value, place }));
    }

    /** @brief The read at `place` under the edge rule `edge`. */
    rx_node read(rx_node place, const char* edge) const
    {
        return makeNode("At", dtype, shape, { leaf, place },
            std::string("(('kind', 'at'), ('literal', None), ('edge', '") + edge
                + "'))");
    }
};

/** @brief `t[place]`: reads as the element (the place is taken as inside the
 * plane, as a normal build takes it) or is assigned. */
template<class T>
class ScratchSlot {
public:
    ScratchSlot(const ScratchPlane& plane, rx_node place)
        : plane_(plane)
        , place_(place)
    {
    }

    operator T() const
    { // NOLINT(google-explicit-constructor): a slot reads as its value
        return T(plane_.read(place_, "unchecked"));
    }
    ScratchSlot& operator=(const T& value)
    {
        plane_.store(place_, value.node());
        return *this;
    }

private:
    const ScratchPlane& plane_;
    rx_node place_;
};

} // namespace aether::trace::groups

namespace aether {

/** @brief A scratch plane of a group: one `T` per place of the group. */
template<class T>
class Scratch {
public:
    explicit Scratch(trace::groups::ScratchPlane plane)
        : plane_(std::move(plane))
    {
    }

    /** @brief The element at `place`, to read or to store into. */
    trace::groups::ScratchSlot<T> operator[](const Int& place) const
    {
        return { plane_, place.node() };
    }

    /** @brief The element at `place` under the edge rule `rule`. */
    T at(const Int& place, EdgeRule rule) const
    {
        return T(plane_.read(place.node(), trace::planes::edgeName(rule)));
    }

private:
    trace::groups::ScratchPlane plane_;
};

/** @brief The lanes that make one group, recorded. */
class Group {
public:
    /** @brief This lane's place in its group, from 0. */
    Int rank() const { return Int(trace::makeNew("GroupRank", "()")); }

    /** @brief The number of lanes of this lane's group. */
    Int size() const { return Int(trace::makeNew("GroupSize", "()")); }

    /** @brief Ends the phase. */
    void barrier() const
    {
        trace::groups::requireTopLevel("a barrier");
        trace::tape().commit(trace::makeNew("Barrier", "()"));
    }

    /** @brief Declares the scratch plane `name`; `T` is `Real`, `Int` or a
     * vector `Item<Real, N>`. */
    template<class T>
    Scratch<T> scratch(const char* name) const
    {
        static_assert(std::is_same_v<T, Real> || std::is_same_v<T, Int>
                || trace::groups::TracedVector<T>,
            "Group::scratch: the element type of a scratch plane is "
            "aether::Real, aether::Int or a vector Item<Real, N>; a matrix or "
            "any other type is not recorded");
        const auto& s = trace::groups::state();
        trace::groups::requireTopLevel("a scratch declaration");
        const std::string axes = trace::groups::scratchAxes(s);
        const std::string type = std::string("'") + T().dtype() + "'";
        const trace::Shape shape = T().shape();
        const rx_node leaf       = trace::makeNew("Scratch",
            "(('name', '" + std::string(name) + "'), ('ttype', TensorType(shape="
                + trace::groups::shapeText(shape) + ", dtype=" + type
                + ", tag=None)), ('axes', " + axes + "))");
        trace::groups::state().scratches.push_back(leaf);
        return Scratch<T>({ name, T().dtype(), leaf, axes, shape });
    }

    /** @brief The sum of `x` over the lanes of the group, in a fixed tree. */
    template<class V>
    V sum(const V& x) const
    {
        return V(reduce("sum", "tree", x.node()));
    }
    /** @brief The sum of `x` over the group, one member after the other in
     * the order of their samples. */
    template<class V>
    V sum(const V& x, order::Sample) const
    {
        return V(reduce("sum", "sample", x.node()));
    }
    /** @brief The retired spelling of the sum in sample order: it does not
     * compile, and the error names `order::sample`. */
    template<class V>
    V sum(const V& x, order::Lane) const
    {
        static_assert(detail::retired<V>,
            "aether::order::lane is now aether::order::sample");
        return x;
    }
    /** @brief The minimum of `x` over the group. */
    template<class V>
    V min(const V& x) const
    {
        return V(reduce("min", "tree", x.node()));
    }
    /** @brief The maximum of `x` over the group. */
    template<class V>
    V max(const V& x) const
    {
        return V(reduce("max", "tree", x.node()));
    }
    /** @brief Whether `flag` holds on any lane of the group. */
    trace::Bool any(const trace::Bool& flag) const
    {
        return { reduce("any", "tree", flag.node) };
    }
    /** @brief Whether `flag` holds on every lane of the group. */
    trace::Bool all(const trace::Bool& flag) const
    {
        return { reduce("all", "tree", flag.node) };
    }
    /** @brief The running sum of `x` in rank order, the lane's own included. */
    template<class V>
    V scan(const V& x) const
    {
        return V(running(x.node(), true));
    }
    /** @brief The running sum of `x` in rank order, the lane's own left out. */
    template<class V>
    V scan(const V& x, Exclusive) const
    {
        return V(running(x.node(), false));
    }

private:
    static rx_node reduce(const char* op, const char* order, rx_node value)
    {
        return trace::makeNew("GroupReduce",
            std::string("(('op', '") + op + "'), ('value', #0), ('order', '"
                + order + "'))",
            { value });
    }
    static rx_node running(rx_node value, bool inclusive)
    {
        return trace::makeNew("GroupScan",
            std::string("(('op', 'sum'), ('value', #0), ('inclusive', ")
                + (inclusive ? "True" : "False") + "))",
            { value });
    }
};

/** @brief Membership: `count` consecutive lanes. */
inline trace::groups::Lanes lanes(long count)
{
    return { count };
}

/** @brief Membership: the lanes along the named axes. */
template<std::size_t... Extents>
trace::groups::Over over(const Axis<Extents>&... axes)
{
    static_assert(sizeof...(Extents) > 0, "over: name at least one axis");
    return { { std::string(axes.label())... } };
}

/** @brief Membership: the lanes whose value of the index plane `plane` is
 * equal; every value lies in `[0, keys)`. */
template<class T, class Ext, class Layout, bool Volatile, bool ReadOnly>
trace::groups::Key key(
    const View<T, Ext, Layout, Volatile, ReadOnly>& plane, long keys)
{
    return { plane[SampleIndex::make(0)].get().node(), keys };
}

/** @brief The largest group of a `key` membership. */
inline trace::groups::MaxSize maxSize(long count)
{
    return { count };
}

/** @brief Declares the group of the kernel's body from its membership. */
template<class... Parts>
Group group(const Parts&... parts)
{
    auto& s = trace::groups::state();
    if (s.declared)
        trace::planes::refuse(
            4, "aether::group is declared twice in one kernel");
    s.declared = true;
    (trace::groups::apply(s, parts), ...);
    if (s.membership.empty())
        trace::planes::refuse(4,
            "aether::group needs a membership: aether::lanes, aether::over or "
            "aether::key");
    if (s.membership == "key" && s.keys < 1)
        trace::planes::refuse(4,
            "aether::key needs keys, the bound of its values: every key lies "
            "in [0, keys)");
    return Group{ };
}

} // namespace aether

namespace aether::trace::groups {

/** @brief The `Group` node over `body`, the sinks of the kernel in the order
 * the author wrote them. */
inline rx_node build(const std::vector<rx_node>& body)
{
    const State& s            = state();
    std::vector<rx_node> refs = body;
    refs.insert(refs.end(), s.scratches.begin(), s.scratches.end());
    std::vector<std::string> inBody, inScratch, labels, shape;
    for (std::size_t i = 0; i < body.size(); ++i)
        inBody.push_back("#" + std::to_string(i));
    for (std::size_t i = 0; i < s.scratches.size(); ++i)
        inScratch.push_back("#" + std::to_string(body.size() + i));
    std::string key = "None";
    if (s.key != kNone) {
        key = "#" + std::to_string(refs.size());
        refs.push_back(s.key);
    }
    for (const std::string& label : s.over)
        labels.push_back("'" + label + "'");
    if (s.membership == "axes") {
        for (const auto& [label, extent] : s.grid)
            shape.push_back("('" + label + "', " + number(extent) + ", )");
    }
    return makeNew("Group",
        "(('membership', '" + s.membership + "'), ('body_sinks', "
            + tupleText(inBody) + "), ('key', " + key + "), ('count', "
            + number(s.count) + "), ('grid', " + tupleText(shape)
            + "), ('axes', " + tupleText(labels) + "), ('max_size', "
            + number(s.maxSize) + "), ('keys', " + number(s.keys)
            + "), ('scratch', " + tupleText(inScratch) + "))",
        refs);
}

} // namespace aether::trace::groups
