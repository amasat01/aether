// A kernel whose group is declared inside a branch.
#pragma once
#include "aether/group/Group.h"
#include "aether/raise/real.h"

namespace bad {

inline void nested(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    if (x > 0.5) {
        aether::Group g = aether::group(aether::lanes(8));
        y = g.sum(x);
    } else {
        y = 0.0;
    }
}

} // namespace bad
