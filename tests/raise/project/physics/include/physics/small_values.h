// Kernels written with the small values of a launch (the sample's index and position, the sample
// count), the terminated mask and sums over all the samples under a contract. They are raised, not
// run.
#pragma once
#include <cstdint>

#include "aether/accum/SampleReduce.h"
#include "aether/accum/Scatter.h"
#include "aether/expr/Terminated.h"
#include "aether/index/Sample.h"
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

/// Every sample writes its index, its position and the number of samples.
inline void samplePlace(aether::Mutable<Int> index, aether::Mutable<Int> position,
                        aether::Mutable<Int> count) {
    index = aether::sampleIndex();
    position = aether::samplePosition();
    count = aether::sampleCount();
}

/// A sample is finished once twice its value is above three.
inline void finishAbove(aether::PerSample<Real> x, aether::Mutable<Real> y,
                        aether::Terminated terminated) {
    y = x * 2.0;
    terminated = y > 3.0;
}

/// Every sample adds to its own value the sums, the smallest and largest value and the mean over all
/// the samples. (A reduction that is only written out is a stage of its own; read back in an
/// expression it is the element itself.)
inline void sampleSums(aether::PerSample<Real> x, aether::Mutable<Real> total,
                       aether::Mutable<Real> ordered, aether::Mutable<Real> compensated,
                       aether::Mutable<Real> least, aether::Mutable<Real> greatest,
                       aether::Mutable<Real> average) {
    total = x + aether::sum(x);
    ordered = x + aether::sum(x, aether::contract::ordered);
    compensated = x + aether::sum(x, aether::contract::compensated);
    least = x + aether::min(x);
    greatest = x + aether::max(x);
    average = x + aether::mean(x);
}

/// A reduction over all the samples is itself the result: each plane holds that one value (the sum
/// under each contract, the smallest and the largest value).
inline void sampleTotals(aether::PerSample<Real> x, aether::Mutable<Real> total,
                         aether::Mutable<Real> ordered, aether::Mutable<Real> compensated,
                         aether::Mutable<Real> least, aether::Mutable<Real> greatest) {
    total = aether::sum(x);
    ordered = aether::sum(x, aether::contract::ordered);
    compensated = aether::sum(x, aether::contract::compensated);
    least = aether::min(x);
    greatest = aether::max(x);
}

/// The smallest and the largest value over all the samples and the sample that holds each.
inline void sampleWinners(aether::PerSample<Real> x, aether::Mutable<Real> least,
                          aether::Mutable<Real> leastAt, aether::Mutable<Real> greatest,
                          aether::Mutable<Real> greatestAt) {
    least = aether::min(x);
    leastAt = aether::argmin(x);
    greatest = aether::max(x);
    greatestAt = aether::argmax(x);
}

/// The values added into bins by key: one plane with the default contract, one in sample order.
inline void scatterTotals(const View<const std::int32_t, extents<dyn>> key,
                          const View<const double, extents<dyn>> value,
                          View<double, extents<dyn>> bins, View<double, extents<dyn>> orderedBins,
                          SampleIndex i) {
    aether::scatter(bins)[key[i].eval<>()] += value[i].eval<>();
    aether::scatter(orderedBins, aether::contract::ordered)[key[i].eval<>()] += value[i].eval<>();
}

} // namespace physics
