// A helper that lives outside the project roots, written for plain numbers: the driver never
// rewrites it and the trace arm has no overload for it.
#pragma once

namespace outside {

inline double softKnee(double value) {
    return value < 0.0 ? 0.0 : value;
}

} // namespace outside
