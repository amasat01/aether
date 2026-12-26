// Kernels that read under the `zero` edge rule: a lookup plane at an index of
// any size and a group's scratch one place past the lane's own.
#pragma once
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/group/Group.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Int;
using aether::Real;
using aether::SampleIndex;
using aether::View;

/// The table at an index of any size; an index outside it reads zero.
inline void tableZero(const View<const std::int32_t, extents<dyn>> row,
    const View<const double, extents<dyn>> table, View<double, extents<dyn>> y,
    SampleIndex i)
{
    Int r = row[i].eval<>();
    y[i]  = table.at(r, aether::edge::zero);
}

/// Each lane reads its right neighbour's value; the last lane of the group
/// reads zero.
inline void groupZero(aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    aether::Group g = aether::group(aether::lanes(8));
    auto t          = g.scratch<Real>("t");
    t[g.rank()]     = x;
    g.barrier();
    y = t.at(g.rank() + 1, aether::edge::zero);
}

} // namespace physics
