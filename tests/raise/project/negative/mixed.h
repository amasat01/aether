// A file with one kernel that can be raised and one the reader cannot read: the first is raised
// without the second named, and the second is refused by name when asked for.
#pragma once
#include "aether/raise/real.h"

namespace mixed {

inline void good(aether::PerSample<aether::Real> v, aether::Mutable<aether::Real> x) {
    x = 2.0 * v;
}

inline void unreadable(aether::PerSample<aether::Real> v, aether::Mutable<aether::Real> x) {
    aether::Real root = v;
    while (aether::math::abs(root * root - v) > 1e-12) {
        root = 0.5 * (root + v / root);
    }
    x = root;
}

} // namespace mixed
