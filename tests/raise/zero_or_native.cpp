// The zero-edge kernels and the atomic or, built in a normal build and checked
// against the definition of each: a table read outside the table is zero, the
// last lane of a group reads zero past its own place, and a word ends as the
// or of every value offered to it. Exits non-zero naming the first difference.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aether/group/Launch.h"
#include "aether/index/SampleIndex.h"

#include <physics/atomic_or.h>
#include <physics/edge_zero.h>

namespace {

constexpr std::size_t kLength = 12;
constexpr int kLow            = -3;
constexpr int kHigh           = 14;
constexpr std::size_t kRows   = kHigh - kLow + 1;
constexpr std::size_t kSamples  = 16;
constexpr std::size_t kGroup  = 8;

/// A view over `data` with `length` elements.
template<class V, class T>
V viewOver(T* data, std::size_t length)
{
    return V(data, typename V::mapping_type(typename V::extents_type(length)),
        aether::Device{ });
}

int different(const char* what, std::size_t at, double got, double want)
{
    std::printf(
        "%s differs at %zu: got %.17g, want %.17g\n", what, at, got, want);
    return 1;
}

} // namespace

int main()
{
    using aether::dyn;
    using aether::extents;
    using aether::View;
    using IndexView = View<const std::int32_t, extents<dyn>>;

    std::vector<std::int32_t> row(kRows);
    for (std::size_t s = 0; s < kRows; ++s)
        row[s] = kLow + static_cast<int>(s);
    std::vector<double> table(kLength), read(kRows);
    for (std::size_t k = 0; k < kLength; ++k)
        table[k] = 1.0 + 0.25 * static_cast<double>(k * k);
    const auto rows = viewOver<IndexView>(row.data(), kRows);
    const auto tableView
        = viewOver<View<const double, extents<dyn>>>(table.data(), kLength);
    const auto readView
        = viewOver<View<double, extents<dyn>>>(read.data(), kRows);
    for (std::size_t s = 0; s < kRows; ++s)
        physics::tableZero(
            rows, tableView, readView, aether::SampleIndex::make(s));
    for (std::size_t s = 0; s < kRows; ++s) {
        const bool inside = row[s] >= 0 && row[s] < static_cast<int>(kLength);
        const double want
            = inside ? table[static_cast<std::size_t>(row[s])] : 0.0;
        if (read[s] != want)
            return different("tableZero", s, read[s], want);
    }

    std::vector<double> x(kSamples), y(kSamples);
    for (std::size_t sample = 0; sample < kSamples; ++sample)
        x[sample] = 0.5 + static_cast<double>(sample);
    aether::launchGroups(aether::lanes(kGroup), kSamples,
        [&](std::size_t sample) { physics::groupZero(x[sample], y[sample]); });
    for (std::size_t sample = 0; sample < kSamples; ++sample) {
        const bool last   = sample % kGroup == kGroup - 1;
        const double want = last ? 0.0 : x[sample + 1];
        if (y[sample] != want)
            return different("groupZero", sample, y[sample], want);
    }

    std::vector<std::int32_t> slot  = { 0, 1, 0, 2, 1, 0 };
    std::vector<std::int32_t> bits  = { 1, 2, 4, 8, 16, 32 };
    std::vector<std::int32_t> flags = { 64, 0, 0 };
    const auto flagView = viewOver<View<std::int32_t, extents<dyn>>>(
        flags.data(), flags.size());
    for (std::size_t s = 0; s < slot.size(); ++s)
        physics::atomicOr(viewOver<IndexView>(slot.data(), slot.size()),
            viewOver<IndexView>(bits.data(), bits.size()), flagView,
            aether::SampleIndex::make(s));
    const std::int32_t wanted[] = { 64 | 1 | 4 | 32, 2 | 16, 8 };
    for (std::size_t k = 0; k < flags.size(); ++k)
        if (flags[k] != wanted[k])
            return different("atomicOr", k, flags[k], wanted[k]);

    std::printf("zero edge and atomic or: equal to their definitions\n");
    return 0;
}
