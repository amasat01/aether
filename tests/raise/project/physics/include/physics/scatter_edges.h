// Kernels that scatter by key with the automatic contract, and with an edge rule on the key as a
// read states it, and kernels that fold by key in sample order. The keys of the edge kernels may fall
// outside the plane.
#pragma once
#include <cstdint>

#include "aether/accum/Scatter.h"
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
using aether::SampleIndex;
using aether::View;

/// The values added into bins by key, the rule left to the build.
inline void scatterAuto(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    aether::scatter(bins, aether::contract::automatic)[key[i].eval<>()] += value[i].eval<>();
}

/// A key past either end adds into the nearest bin.
inline void scatterClamp(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    Int k = key[i].eval<>();
    aether::scatter(bins, aether::contract::automatic).at(k, aether::edge::clamp) +=
        value[i].eval<>();
}

/// A key past either end adds into the bin it wraps to.
inline void scatterWrap(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    Int k = key[i].eval<>();
    aether::scatter(bins, aether::contract::automatic).at(k, aether::edge::wrap) +=
        value[i].eval<>();
}

/// A key outside the plane adds nothing.
inline void scatterZero(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    Int k = key[i].eval<>();
    aether::scatter(bins, aether::contract::automatic).at(k, aether::edge::zero) +=
        value[i].eval<>();
}

/// The edge rule under the default contract.
inline void scatterEdgeDefault(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    Int k = key[i].eval<>();
    aether::scatter(bins).at(k, aether::edge::clamp) += value[i].eval<>();
}

/// The smallest value met at each key, folded in sample order.
inline void orderedMin(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    aether::scatter(bins, aether::contract::ordered)[key[i].eval<>()].min(value[i].eval<>());
}

/// The largest value met at each key, folded in sample order.
inline void orderedMax(const View<const std::int32_t, extents<dyn>> key,
    const View<const double, extents<dyn>> value, View<double, extents<dyn>> bins,
    SampleIndex i)
{
    aether::scatter(bins, aether::contract::ordered)[key[i].eval<>()].max(value[i].eval<>());
}

} // namespace physics
