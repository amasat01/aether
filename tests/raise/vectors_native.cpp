// The negation of a vector, run natively on fixed inputs: a vector negated and
// a difference of two vectors negated. It prints each input and output array
// for vectors_native_check.py to compare with NumPy.
#include <cstdio>
#include <vector>

#include "aether/index/SampleIndex.h"
#include "physics/vectors.h"

namespace {

constexpr std::size_t kSamples = 64;

/// A view over a `3 x kSamples` array stored one component after another.
template<class V, class T>
V viewOver(T* data)
{
    return V(data, typename V::mapping_type(typename V::extents_type(kSamples)),
        aether::Device{ });
}

void print(const char* name, const std::vector<double>& values)
{
    std::printf("%s %zu", name, values.size());
    for (double v : values)
        std::printf(" %.17g", v);
    std::printf("\n");
}

} // namespace

int main()
{
    using aether::dyn;
    using aether::extents;
    using aether::View;
    using In  = View<const double, extents<3, dyn>>;
    using Out = View<double, extents<3, dyn>>;

    std::vector<double> a(3 * kSamples), b(3 * kSamples);
    std::vector<double> negated(3 * kSamples), flipped(3 * kSamples);
    for (std::size_t k = 0; k < a.size(); ++k) {
        a[k] = 0.37 * static_cast<double>(k % 17) - 2.9;
        b[k] = 1.1 - 0.23 * static_cast<double>(k % 13);
    }
    for (std::size_t s = 0; s < kSamples; ++s)
        physics::vectorNegations(viewOver<In>(a.data()), viewOver<In>(b.data()),
            viewOver<Out>(negated.data()), viewOver<Out>(flipped.data()),
            aether::SampleIndex::make(s));

    print("a", a);
    print("b", b);
    print("negated", negated);
    print("flipped", flipped);
    return 0;
}
