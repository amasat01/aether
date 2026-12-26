// The sampled-read kernel of the example, run natively on fixed inputs: a lookup table read at positions inside it, on
// its nodes, on the halves between them and past both ends. It prints each input and output array for sample_check.py
// to compare with NumPy.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aether/index/SampleIndex.h"
#include "physics/sample.h"

namespace {

constexpr std::size_t kLength = 16;

std::uint64_t state = 0x9e3779b97f4a7c15ull;
double uniform(double low, double high)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return low
        + (high - low) * static_cast<double>(state >> 11) / 9007199254740992.0;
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

    // random positions, every node from two below the table to two above it, and the halves between them
    std::vector<double> position;
    for (int k = 0; k < 200; ++k)
        position.push_back(uniform(-4.0, kLength + 3.0));
    for (int k = -2; k < static_cast<int>(kLength) + 2; ++k) {
        position.push_back(k);
        position.push_back(k + 0.5);
    }
    const std::size_t samples = position.size();
    std::vector<double> table(kLength);
    for (auto& v : table)
        v = uniform(-1.0, 1.0);
    std::vector<double> clamped(samples), wrapped(samples), zeroed(samples), nearest(samples), rise(samples);

    const auto positions
        = viewOver<View<const double, extents<dyn>>>(position.data(), samples);
    const auto tableView
        = viewOver<View<const double, extents<dyn>>>(table.data(), kLength);
    const auto clampedView
        = viewOver<View<double, extents<dyn>>>(clamped.data(), samples);
    const auto wrappedView
        = viewOver<View<double, extents<dyn>>>(wrapped.data(), samples);
    const auto zeroedView
        = viewOver<View<double, extents<dyn>>>(zeroed.data(), samples);
    const auto nearestView
        = viewOver<View<double, extents<dyn>>>(nearest.data(), samples);
    const auto riseView
        = viewOver<View<double, extents<dyn>>>(rise.data(), samples);
    for (std::size_t s = 0; s < samples; ++s) {
        physics::tableSample(positions, tableView, clampedView, wrappedView,
            zeroedView, nearestView, aether::SampleIndex::make(s));
        physics::tableRise(
            positions, tableView, riseView, aether::SampleIndex::make(s));
    }

    print("position", position);
    print("table", table);
    print("clamped", clamped);
    print("wrapped", wrapped);
    print("zeroed", zeroed);
    print("nearest", nearest);
    print("rise", rise);
    return 0;
}
