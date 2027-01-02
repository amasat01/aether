// A kernel that reads a lookup plane at a real coordinate: linearly under each edge rule of the library, and at the
// nearest element. It is raised, and its value is checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/index/SampleIndex.h"
#include "aether/math/math.h"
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

/// The rise of the table over the cell the position is in: the element at the next whole index less the element at the
/// whole index of the position, both under the clamp rule. It is the derivative of the clamped read in the position.
inline void tableRise(const View<const double, extents<dyn>> position, const View<const double, extents<dyn>> table,
                      View<double, extents<dyn>> rise, SampleIndex i) {
    Real x         = position[i].eval<>();
    aether::Int at = aether::Int(aether::math::floor(x));
    rise[i]        = table.at(at + 1, aether::edge::clamp) - table.at(at, aether::edge::clamp);
}

} // namespace physics
