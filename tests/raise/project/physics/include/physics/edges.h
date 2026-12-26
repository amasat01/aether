// A kernel that reads a lookup plane under each edge rule of the library (clamp, wrap, unchecked)
// and asks the plane for its extent. It is raised, and its value is checked against NumPy.
#pragma once
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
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

/// The table at an index of any size under `clamp`, one past it under `wrap`, and at an index that
/// is known to be inside it unchecked; and the table's extent.
inline void tableEdges(const View<const std::int32_t, extents<dyn>> row,
                       const View<const std::int32_t, extents<dyn>> inside, const View<const double, extents<dyn>> table,
                       View<double, extents<dyn>> clamped, View<double, extents<dyn>> wrapped,
                       View<double, extents<dyn>> raw, aether::Mutable<Int> size, SampleIndex i) {
    Int r = row[i].eval<>();
    Int k = inside[i].eval<>();
    clamped[i] = table.at(r, aether::edge::clamp);
    wrapped[i] = table.at(r + 1, aether::edge::wrap);
    raw[i] = table.at(k, aether::edge::unchecked);
    size = table.extent(0);
}

} // namespace physics
