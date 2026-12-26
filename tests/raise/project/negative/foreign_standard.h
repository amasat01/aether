// A kernel that calls a standard function the trace arm has no overload for.
#pragma once
#include <cmath>

#include "aether/expr/Assign.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"

namespace bad {

inline void standardFunction(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    y = std::lgamma(x);
}

} // namespace bad
