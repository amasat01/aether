// A kernel that calls a helper of a header outside the project roots, written for plain numbers:
// the trace arm has no overload for it and the driver never rewrites it.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "outside.h"

namespace bad {

inline void outsideHelper(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    y = outside::softKnee(x);
}

} // namespace bad
