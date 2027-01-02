// A kernel that reads a lookup plane under an edge rule of its own: only the library's clamp, wrap
// and unchecked have an IR spelling.
#pragma once
#include <cstddef>
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace bad {

inline std::size_t mirror(int index, std::size_t extent) {
    return extent - 1 - static_cast<std::size_t>(index);
}

inline void customEdge(const aether::View<const double, aether::extents<aether::dyn>> table,
                       aether::View<double, aether::extents<aether::dyn>> out, aether::SampleIndex i) {
    out[i] = table.at(aether::Int(2), mirror);
}

} // namespace bad
