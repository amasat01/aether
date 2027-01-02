// The plain-break kernels and the sampled-read kernel of the example, unchanged, launched on the device and checked
// against closed forms computed here on the host. A line prints the number of samples that differ per kernel; the program
// exits with their sum.
#include <cmath>
#include <cstdio>
#include <vector>

#include "aether/chunk/Chunk.h"
#include "aether/group/DeviceLaunch.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/View.h"

namespace physics {
__host__ __device__ void breakAtTop(aether::PerSample<aether::Real> x, aether::PerSample<aether::Real> count, aether::Mutable<aether::Real> y);
__host__ __device__ void breakInTheMiddle(aether::PerSample<aether::Real> x, aether::PerSample<aether::Real> limit, aether::Mutable<aether::Real> y);
__host__ __device__ void breakInAnInnerLoop(aether::PerSample<aether::Real> x, aether::PerSample<aether::Real> count, aether::Mutable<aether::Real> y);
__host__ __device__ void tableSample(const aether::View<const double, aether::extents<aether::dyn>> position,
    const aether::View<const double, aether::extents<aether::dyn>> table, aether::View<double, aether::extents<aether::dyn>> clamped,
    aether::View<double, aether::extents<aether::dyn>> wrapped, aether::View<double, aether::extents<aether::dyn>> zeroed,
    aether::View<double, aether::extents<aether::dyn>> nearest, aether::SampleIndex i);
} // namespace physics
#include "physics/early_break.h"
#include "physics/sample.h"

using aether::Real;
namespace {
template <class T> struct OnDevice {
    explicit OnDevice(const std::vector<T>& v) : n(v.size()), held(aether::Chunk::allocate(aether::Device{ kDLCUDA, 0 }, n * sizeof(T)))
    { AETHER_CHECK_CUDA(cudaMemcpy(data(), v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    T* data() const { return reinterpret_cast<T*>(held.data()); }
    std::vector<T> back() const { std::vector<T> v(n); AETHER_CHECK_CUDA(cudaMemcpy(v.data(), data(), n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
    std::size_t n; aether::Chunk held;
};
template <void (*K)(Real, Real, Real&)> struct Two {
    const Real* x; const Real* c; Real* y;
    AETHER_DEVICE() void operator()(std::size_t i) const { K(x[i], c[i], y[i]); }
};
double topRef(double x, double count) { double t = 1, s = 0; for (int n = 0; n < 5; ++n) { if (n >= count) break; t *= x; s += t * (n + 1.0); } return s; }
double midRef(double x, double lim) { double late = 0, t = 1, s = 0; for (int n = 0; n < 5; ++n) { t *= x; s += t; if (s > lim) break; late += s * (n + 1.0); } return s + 0.5 * late; }
double innerRef(double x, double count) { double s = 0; for (int n = 0; n < 5; ++n) { if (n >= count) break; double row = 0; for (int k = 0; k < 5; ++k) { row += x * (k + 1.0); if (k >= n) break; row += 0.5; } s += row; } return s; }
template <void (*K)(Real, Real, Real&)> int run(const char* name, double (*ref)(double, double), const std::vector<double>& x, const std::vector<double>& c) {
    const OnDevice<Real> dx(x), dc(c), dy(std::vector<double>(x.size(), 0.0));
    aether::launchGroups(aether::lanes(8), x.size(), Two<K>{ dx.data(), dc.data(), dy.data() });
    const auto y = dy.back(); int bad = 0;
    for (std::size_t i = 0; i < x.size(); ++i) if (std::fabs(y[i] - ref(x[i], c[i])) > 1e-12 * (1 + std::fabs(ref(x[i], c[i])))) ++bad;
    std::printf("%s: %d of %zu differ\n", name, bad, x.size()); return bad;
}
template <class V, class T> V deviceView(T* data, std::size_t length) {
    return V(data, typename V::mapping_type(typename V::extents_type(length)), aether::Device{ kDLCUDA, 0 });
}
using Reals = aether::View<const double, aether::extents<aether::dyn>>;
using Results = aether::View<double, aether::extents<aether::dyn>>;
struct Sample {
    Reals p, t; Results a, b, z, n;
    AETHER_DEVICE() void operator()(std::size_t i) const { physics::tableSample(p, t, a, b, z, n, aether::SampleIndex::make(i)); }
};
template <class Body> AETHER_KERNEL() void perSample(Body body, std::size_t count) {
    const std::size_t i = std::size_t{ blockIdx.x } * blockDim.x + threadIdx.x;
    if (i < count) body(i);
}
} // namespace

int main() {
    std::vector<double> x, c;
    for (int i = 0; i < 40; ++i) { x.push_back(0.3 + 0.05 * i); c.push_back(i % 8 - 1.0 + 0.5 * (i % 3)); }
    int bad = run<physics::breakAtTop>("breakAtTop", topRef, x, c) + run<physics::breakInAnInnerLoop>("breakInAnInnerLoop", innerRef, x, c);
    std::vector<double> lim; for (std::size_t i = 0; i < x.size(); ++i) lim.push_back(0.5 + 0.7 * (i % 9));
    bad += run<physics::breakInTheMiddle>("breakInTheMiddle", midRef, x, lim);
    std::vector<double> table{ 1.0, 3.0, 2.0, 5.0, 4.0 }, pos;
    for (int i = 0; i < 21; ++i) pos.push_back(-0.7 + 0.3 * i);
    const OnDevice<double> dp(pos), dt(table), a(std::vector<double>(pos.size())), b(std::vector<double>(pos.size())), z(std::vector<double>(pos.size())), n(std::vector<double>(pos.size()));
    perSample<Sample><<<1, 64>>>(Sample{ deviceView<Reals>(dp.data(), pos.size()), deviceView<Reals>(dt.data(), table.size()), deviceView<Results>(a.data(), pos.size()), deviceView<Results>(b.data(), pos.size()), deviceView<Results>(z.data(), pos.size()), deviceView<Results>(n.data(), pos.size()) }, pos.size());
    AETHER_CHECK_CUDA(cudaDeviceSynchronize());
    const auto ca = a.back(); int sbad = 0;
    for (std::size_t i = 0; i < pos.size(); ++i) {
        double p = std::min(std::max(pos[i], 0.0), 4.0); int lo = int(std::floor(p)); int hi = std::min(lo + 1, 4); double w = p - lo;
        double want = table[lo] * (1 - w) + table[hi] * w;
        if (std::fabs(ca[i] - want) > 1e-14 * 5) ++sbad;
    }
    std::printf("tableSample clamp-linear: %d of %zu differ\n", sbad, pos.size());
    return bad + sbad;
}
