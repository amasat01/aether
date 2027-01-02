// A counted loop that carries a plain number from one turn to the next without reading its index: it would
// be recorded once, so the raise refuses it by name.
#pragma once
#include "aether/raise/real.h"

namespace bad {

inline void plainCarry(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    double scale = 1.0;
    for (int turn = 0; turn < 4; ++turn) {
        scale *= 2.0;
    }
    y = x * scale;
}

} // namespace bad
