// The edge-rule kernel of the example, run natively on fixed inputs: a lookup
// table read at indices below, inside and above it under clamp, wrap and
// unchecked, and asked for its extent. It prints each input and output array
// for edge_check.py to compare with NumPy.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aether/index/SampleIndex.h"
#include "physics/edges.h"

namespace {

constexpr std::size_t kSamples = 256;
constexpr std::size_t kLength  = 16;

std::uint64_t state = 0x9e3779b97f4a7c15ull;
double uniform(double low, double high)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return low
        + (high - low) * static_cast<double>(state >> 11) / 9007199254740992.0;
}

/// A random integer in `[low, high)`.
std::int32_t index(int low, int high)
{
    return static_cast<std::int32_t>(uniform(low, high));
}

template<class T>
void print(const char* name, const std::vector<T>& values)
{
    std::printf("%s %zu", name, values.size());
    for (T v : values)
        std::printf(" %.17g", static_cast<double>(v));
    std::printf("\n");
}

/// A view over `data` with `length` elements.
template<class V, class T>
V viewOver(T* data, std::size_t length)
{
    return V(data, typename V::mapping_type(typename V::extents_type(length)),
        aether::Device{ });
}

} // namespace

int main()
{
    using aether::dyn;
    using aether::extents;
    using aether::View;

    std::vector<std::int32_t> row(kSamples), inside(kSamples);
    for (auto& v : row)
        v = index(-static_cast<int>(kLength), 2 * static_cast<int>(kLength));
    for (auto& v : inside)
        v = index(0, static_cast<int>(kLength));
    std::vector<double> table(kLength);
    for (auto& v : table)
        v = uniform(-1.0, 1.0);
    std::vector<double> clamped(kSamples), wrapped(kSamples), raw(kSamples);
    std::vector<int> size(kSamples);

    const auto rows = viewOver<View<const std::int32_t, extents<dyn>>>(
        row.data(), kSamples);
    const auto insides = viewOver<View<const std::int32_t, extents<dyn>>>(
        inside.data(), kSamples);
    const auto tableView
        = viewOver<View<const double, extents<dyn>>>(table.data(), kLength);
    const auto clampedView
        = viewOver<View<double, extents<dyn>>>(clamped.data(), kSamples);
    const auto wrappedView
        = viewOver<View<double, extents<dyn>>>(wrapped.data(), kSamples);
    const auto rawView
        = viewOver<View<double, extents<dyn>>>(raw.data(), kSamples);
    for (std::size_t s = 0; s < kSamples; ++s)
        physics::tableEdges(rows, insides, tableView, clampedView, wrappedView,
            rawView, size[s], aether::SampleIndex::make(s));

    print("row", row);
    print("inside", inside);
    print("table", table);
    print("clamped", clamped);
    print("wrapped", wrapped);
    print("raw", raw);
    print("size", size);
    return 0;
}
