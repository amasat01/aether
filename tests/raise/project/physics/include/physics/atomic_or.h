// A kernel that sets bits of an integer word per slot with the atomic or.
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
using aether::SampleIndex;
using aether::View;

/// Bits or-ed into an integer word per slot.
inline void atomicOr(const View<const std::int32_t, extents<dyn>> slot,
    const View<const std::int32_t, extents<dyn>> bits,
    View<std::int32_t, extents<dyn>> flags, SampleIndex i)
{
    Int k = slot[i].eval<>();
    Int b = bits[i].eval<>();
    aether::accum::atomic::orAt(flags(k), b);
}

} // namespace physics
