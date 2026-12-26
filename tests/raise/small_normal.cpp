// The kernels of the small values, built in a normal build: the compiler stops at each entry with
// the message that names it.
#include <physics/small_values.h>

void place(aether::Mutable<aether::Int> index, aether::Mutable<aether::Int> position,
           aether::Mutable<aether::Int> count) {
    physics::samplePlace(index, position, count);
}

void finish(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y,
            aether::Terminated terminated) {
    physics::finishAbove(x, y, terminated);
}

void sums(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> total,
          aether::Mutable<aether::Real> ordered, aether::Mutable<aether::Real> compensated,
          aether::Mutable<aether::Real> least, aether::Mutable<aether::Real> greatest,
          aether::Mutable<aether::Real> average) {
    physics::sampleSums(x, total, ordered, compensated, least, greatest, average);
}

void winners(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> least,
             aether::Mutable<aether::Real> leastAt, aether::Mutable<aether::Real> greatest,
             aether::Mutable<aether::Real> greatestAt) {
    physics::sampleWinners(x, least, leastAt, greatest, greatestAt);
}

void scatterInto(const aether::View<const std::int32_t, aether::extents<aether::dyn>> key,
                 const aether::View<const double, aether::extents<aether::dyn>> value,
                 aether::View<double, aether::extents<aether::dyn>> bins,
                 aether::View<double, aether::extents<aether::dyn>> orderedBins,
                 aether::SampleIndex i) {
    physics::scatterTotals(key, value, bins, orderedBins, i);
}
