// A kernel that reads a lookup plane at a real coordinate: linearly under each edge rule of the library, and at the
// nearest element. It is raised, and its value is checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/Filter.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Real;
using aether::SampleIndex;
using aether::View;

/// The table at the position under the clamp, wrap and zero edge rules, interpolated, and the nearest element.
inline void tableSample(const View<const double, extents<dyn>> position,
                        const View<const double, extents<dyn>> table, View<double, extents<dyn>> clamped,
                        View<double, extents<dyn>> wrapped, View<double, extents<dyn>> zeroed,
                        View<double, extents<dyn>> nearest, SampleIndex i) {
    Real x     = position[i].eval<>();
    clamped[i] = table.sample(x, aether::filter::linear, aether::edge::clamp);
    wrapped[i] = table.sample(x, aether::filter::linear, aether::edge::wrap);
    zeroed[i]  = table.sample(x, aether::filter::linear, aether::edge::zero);
    nearest[i] = table.sample(x, aether::filter::nearest, aether::edge::clamp);
}

} // namespace physics
