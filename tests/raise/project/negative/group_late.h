// A kernel whose group is declared after another statement.
#pragma once
#include "aether/group/Group.h"
#include "aether/raise/real.h"

namespace bad {

inline void late(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    aether::Real doubled = x * 2.0;
    aether::Group g = aether::group(aether::lanes(8));
    y = g.sum(doubled);
}

} // namespace bad
