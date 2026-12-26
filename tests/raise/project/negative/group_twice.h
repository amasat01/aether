// A kernel that declares two groups.
#pragma once
#include "aether/group/Group.h"
#include "aether/raise/real.h"

namespace bad {

inline void twice(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    aether::Group h = aether::group(aether::lanes(4));
    y = g.sum(x) + h.sum(x);
}

} // namespace bad
