// Kernels that update an element of a plane in place, atomically, by the library's own calls: the
// folds, an exchange, a compare-exchange and an add that returns the value the element held. Each
// is raised, and its value is checked against NumPy.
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
using aether::Real;
using aether::SampleIndex;
using aether::View;

/// The smallest and the largest value offered to each slot.
inline void atomicFolds(const View<const std::int32_t, extents<dyn>> slot, const View<const double, extents<dyn>> value,
                        View<double, extents<dyn>> lowest, View<double, extents<dyn>> highest, SampleIndex i) {
    Int k = slot[i].eval<>();
    Real v = value[i].eval<>();
    aether::accum::atomic::minAt(lowest(k), v);
    aether::accum::atomic::maxAt(highest(k), v);
}

/// An exchange, a compare-exchange and an add that return what the slot held, summed into a plane.
inline void atomicOld(const View<const std::int32_t, extents<dyn>> slot, const View<const double, extents<dyn>> value,
                      const View<const double, extents<dyn>> other, View<double, extents<dyn>> swapped,
                      View<double, extents<dyn>> claimed, View<double, extents<dyn>> ticket,
                      View<double, extents<dyn>> seen, SampleIndex i) {
    Int k = slot[i].eval<>();
    Real v = value[i].eval<>();
    Real w = other[i].eval<>();
    Real first = aether::accum::atomic::exchangeAt(swapped(k), v);
    Real second = aether::accum::atomic::compareExchangeAt(claimed(k), v, w);
    Real third = aether::accum::atomic::fetchAddAt(ticket(k), v);
    seen[i] = first + second + third;
}

/// Bits and-ed into, and xor-ed into, an integer word per slot.
inline void atomicBits(const View<const std::int32_t, extents<dyn>> slot, const View<const std::int32_t, extents<dyn>> bits,
                       View<std::int32_t, extents<dyn>> kept, View<std::int32_t, extents<dyn>> flipped, SampleIndex i) {
    Int k = slot[i].eval<>();
    Int b = bits[i].eval<>();
    aether::accum::atomic::andAt(kept(k), b);
    aether::accum::atomic::xorAt(flipped(k), b);
}

} // namespace physics
