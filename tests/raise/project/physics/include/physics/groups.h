// Kernels written with a group of lanes: the group's total, running sums, scratch shared between
// the lanes behind a barrier, a group along an axis and a group by key. They are raised, not run.
#pragma once
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/group/Group.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace physics {

using aether::Int;
using aether::Real;

/// Every lane of a group of eight gets the sum of the eight values.
inline void groupTotal(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    y = g.sum(x);
}

/// The running sum over the lanes of a group, the lane's own value included.
inline void groupRunning(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    y = g.scan(x);
}

/// The running sum over the lanes of a group, the lane's own value left out.
inline void groupBefore(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    y = g.scan(x, aether::exclusive);
}

/// Each lane stores its value, the group meets at a barrier, each lane reads its neighbour's.
inline void groupRing(aether::PerSample<Real> x, aether::Mutable<Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    auto t = g.scratch<Real>("t");
    t[g.rank()] = x;
    g.barrier();
    y = t.at(g.rank() + 1, aether::edge::wrap);
}

/// A group along the `col` axis of a launch with a `row` axis: the largest value, or zero when no
/// value of the group is above one half.
inline void groupRows(aether::Axis<aether::dyn> row, aether::Axis<4> col, aether::PerSample<Real> x,
                      aether::Mutable<Real> y) {
    aether::Group g = aether::group(aether::over(col));
    y = g.any(x > 0.5) ? g.max(x) : Real(0.0);
}

/// A group of the lanes that share a cell: each lane's place in its group and the group's size.
inline void groupKeyed(const aether::View<const std::int32_t, aether::extents<aether::dyn>> cell,
                       aether::Mutable<Int> place, aether::Mutable<Int> count, aether::SampleIndex i) {
    aether::Group g = aether::group(aether::key(cell, 4), aether::maxSize(16));
    place = g.rank();
    count = g.size();
}

} // namespace physics
