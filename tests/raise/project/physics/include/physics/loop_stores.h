// Bounded loops whose bodies fold into a plane by key: the smallest and the
// largest value offered to each of three slots from the sample's own. Each trip
// is its own commit, as when the loop is unrolled; one loop per plane, as the
// plane's folds are listed together. It is raised, and its value is checked
// against NumPy.
#pragma once
#include <cstdint>

#include "aether/accum/ElementAtomic.h"
#include "aether/expr/Assign.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Int;
using aether::Real;
using aether::SampleIndex;
using aether::View;

/// The smallest and the largest value offered to the three slots that start at
/// the sample's slot.
inline void loopStores(const View<const std::int32_t, extents<dyn>> slot,
    const View<const double, extents<dyn>> value,
    View<double, extents<dyn>> lowest, View<double, extents<dyn>> highest,
    SampleIndex i)
{
    Int k  = slot[i].eval<>();
    Real v = value[i].eval<>();
    for (int step = 0; step < 3; ++step) {
        aether::accum::atomic::minAt(lowest(k + step), v);
    }
    for (int step = 0; step < 3; ++step) {
        aether::accum::atomic::maxAt(highest(k + step), v);
    }
}

} // namespace physics
