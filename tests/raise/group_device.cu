// The group kernels of the example, unchanged, launched on the device. With the
// file the host native run printed, it reads that run's input arrays, runs the
// kernels on them and prints the lines in the same form, so the two outputs can
// be compared byte for byte and checked against NumPy by group_native_check.py.
// With `misuse <name>` it runs that misuse, which the launcher stops by name.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "aether/chunk/Chunk.h"
#include "aether/group/DeviceLaunch.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"

// The example's kernels carry no execution-space annotation: declaring them
// device callable ahead of their header leaves the header as its author wrote
// it.
namespace physics {
__host__ __device__ void groupTotal(
    aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y);
__host__ __device__ void groupRunning(
    aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y);
__host__ __device__ void groupBefore(
    aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y);
__host__ __device__ void groupRing(
    aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y);
__host__ __device__ void groupRows(aether::Axis<aether::dyn> row,
    aether::Axis<4> col, aether::PerSample<aether::Real> x,
    aether::Mutable<aether::Real> y);
} // namespace physics

#include "physics/groups.h"

namespace {

using aether::Int;
using aether::Real;

using Arrays = std::map<std::string, std::vector<double>>;

/// The arrays of the host run's output, by name.
Arrays read(const char* path)
{
    std::ifstream file(path);
    Arrays arrays;
    for (std::string line; std::getline(file, line);) {
        std::istringstream words(line);
        std::string name;
        std::size_t count = 0;
        words >> name >> count;
        std::vector<double> values(count);
        for (double& v : values)
            words >> v;
        arrays[name] = values;
    }
    return arrays;
}

template<class T>
void print(const char* name, const std::vector<T>& values)
{
    std::printf("%s %zu", name, values.size());
    for (T v : values)
        std::printf(" %.17g", static_cast<double>(v));
    std::printf("\n");
}

/// A copy of a host array in device memory.
template<class T>
class OnDevice {
public:
    explicit OnDevice(const std::vector<T>& values)
        : count_(values.size())
        , held_(aether::Chunk::allocate(
              aether::Device{ kDLCUDA, 0 }, count_ * sizeof(T)))
    {
        AETHER_CHECK_CUDA(cudaMemcpy(
            data(), values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    T* data() const { return reinterpret_cast<T*>(held_.data()); }
    std::vector<T> back() const
    {
        std::vector<T> values(count_);
        AETHER_CHECK_CUDA(cudaMemcpy(
            values.data(), data(), count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }

private:
    std::size_t count_;
    aether::Chunk held_;
};

template<void (*Kernel)(Real, Real&)>
struct OneInOneOut {
    const Real* x;
    Real* y;
    AETHER_DEVICE() void operator()(std::size_t lane) const
    {
        Kernel(x[lane], y[lane]);
    }
};

/// Prints the output of a kernel of one input and one output, launched in
/// groups of eight over `x`.
template<void (*Kernel)(Real, Real&)>
void inEights(const char* name, const std::vector<Real>& x)
{
    const OnDevice<Real> in(x), out(std::vector<Real>(x.size(), 0.0));
    aether::launchGroups(aether::lanes(8), x.size(),
        OneInOneOut<Kernel>{ in.data(), out.data() });
    print(name, out.back());
}

struct Rows {
    const Real* x;
    Real* y;
    AETHER_DEVICE() void operator()(std::size_t lane) const
    {
        const aether::Axis<aether::dyn> row("row");
        const aether::Axis<4> col("col");
        physics::groupRows(row, col, x[lane], y[lane]);
    }
};

/// Prints the output of the kernel of the groups along `col`, over the rows of
/// four that `x` holds.
void inRows(const std::vector<Real>& x)
{
    const OnDevice<Real> in(x), out(std::vector<Real>(x.size(), 0.0));
    const aether::Axis<4> col("col");
    aether::launchGroups(aether::over(col),
        { { "row", x.size() / 4 }, { "col", 4 } },
        Rows{ in.data(), out.data() });
    print("gridX", x);
    print("groupRows", out.back());
}

int printValues(const char* hostRun)
{
    Arrays host                = read(hostRun);
    const std::vector<Real>& x = host.at("x");
    print("x", x);
    inEights<physics::groupTotal>("groupTotal", x);
    inEights<physics::groupRunning>("groupRunning", x);
    inEights<physics::groupBefore>("groupBefore", x);
    inEights<physics::groupRing>("groupRing", x);
    inRows(host.at("gridX"));
    return 0;
}

/// A group over the two outer axes of a grid of 2 x 3 x 5 lanes that are not
/// neighbours: `bad` counts the lanes whose place, size or sum of lane numbers
/// differs from the closed form.
struct Spanned {
    int* bad;
    AETHER_DEVICE() void operator()(std::size_t lane) const
    {
        const aether::Axis<2> a("a");
        const aether::Axis<5> c("c");
        aether::Group g = aether::group(aether::over(a, c));
        const int ia    = static_cast<int>(lane / 15),
                  ib    = static_cast<int>(lane / 5 % 3),
                  ic    = static_cast<int>(lane % 5);
        const bool good = g.size() == 10 && g.rank() == ia * 5 + ic
            && g.sum(static_cast<Int>(lane)) == 95 + 50 * ib;
        if (!good)
            atomicAdd(bad, 1);
    }
};

/// What the combines and the scratch planes give beyond the example's kernels,
/// checked lane by lane in groups whose size is not a power of two: `bad`
/// counts the lanes that differ from the closed form.
struct Combines {
    int* bad;
    AETHER_DEVICE() void operator()(std::size_t lane) const
    {
        aether::Group g           = aether::group(aether::lanes(7));
        const Real own            = static_cast<Real>(lane + 1);
        const Real first          = static_cast<Real>(lane - g.rank() + 1);
        const Real n              = static_cast<Real>(g.size());
        const Real total          = n * first + n * (n - 1) / 2;
        aether::Scratch<Int> seen = g.scratch<Int>("seen");
        const bool zeroAtFirst    = seen[g.rank()] == 0;
        g.barrier();
        seen[(g.rank() + 1) % g.size()] = g.rank() + 1;
        aether::Scratch<Int> again      = g.scratch<Int>("seen");
        g.barrier();
        const bool good = zeroAtFirst
            && again.at(g.rank() + 1, aether::edge::wrap) == g.rank() + 1
            && g.sum(own) == total && g.sum(own, aether::order::lane) == total
            && g.min(own) == first && g.max(own) == first + n - 1
            && g.any(g.rank() == g.size() - 1) && !g.any(g.rank() < 0)
            && g.all(g.rank() >= 0) && !g.all(g.rank() > 0 || g.size() == 0);
        if (!good)
            atomicAdd(bad, 1);
    }
};

int checkCombines()
{
    const OnDevice<int> bad(std::vector<int>(1, 0));
    // whole groups, a partial one of three lanes and a partial one of one lane
    for (std::size_t laneCount : { 70, 73, 71 }) {
        aether::launchGroups(
            aether::lanes(7), laneCount, Combines{ bad.data() });
    }
    const aether::Axis<2> a("a");
    const aether::Axis<5> c("c");
    aether::launchGroups(aether::over(a, c),
        { { "a", 2 }, { "b", 3 }, { "c", 5 } }, Spanned{ bad.data() });
    std::printf("combines: %d lanes differ\n", bad.back()[0]);
    return bad.back()[0] == 0 ? 0 : 1;
}

struct Mismatch {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::group(aether::lanes(4));
    }
};
struct Twice {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::group(aether::lanes(2));
        aether::group(aether::lanes(2));
    }
};
struct OtherAxis {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        const aether::Axis<2> row("row");
        aether::group(aether::over(row));
    }
};
struct Nothing {
    AETHER_DEVICE() void operator()(std::size_t) const { }
};
struct TwoTypes {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::Group g = aether::group(aether::lanes(2));
        g.scratch<Real>("t");
        g.scratch<Int>("t");
    }
};
struct TooMuch {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::Group g   = aether::group(aether::lanes(2));
        const char* names = "abcdefghijklmnopq";
        for (int k = 0; k < 17; ++k)
            g.scratch<Real>(names + k);
    }
};
struct Outside {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::Group g                = aether::group(aether::lanes(2));
        g.scratch<Real>("t")[g.size()] = 1.0;
    }
};
struct Unruled {
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::Group g = aether::group(aether::lanes(2));
        g.scratch<Real>("t").at(g.size(), aether::edge::unchecked);
    }
};

/// A misuse the launcher stops by name; returns only when `which` names no
/// misuse or nothing stopped it.
int misuse(const char* which)
{
    const aether::Axis<2> row("row"), col("col");
    if (!std::strcmp(which, "otheraxis")) {
        aether::launchGroups(
            aether::over(col), { { "row", 2 }, { "col", 2 } }, OtherAxis{});
    } else if (!std::strcmp(which, "noaxis")) {
        aether::launchGroups(aether::over(row), { { "col", 2 } }, Nothing{});
    } else if (!std::strcmp(which, "nogrid")) {
        aether::launchGroups(aether::over(row), 4, Nothing{});
    } else if (!std::strcmp(which, "mismatch")) {
        aether::launchGroups(aether::lanes(8), 8, Mismatch{});
    } else if (!std::strcmp(which, "twice")) {
        aether::launchGroups(aether::lanes(2), 2, Twice{});
    } else if (!std::strcmp(which, "limit")) {
        aether::launchGroups(aether::lanes(1025), 1025, Nothing{});
    } else if (!std::strcmp(which, "twotypes")) {
        aether::launchGroups(aether::lanes(2), 2, TwoTypes{});
    } else if (!std::strcmp(which, "room")) {
        aether::launchGroups(aether::lanes(2), 2, TooMuch{});
    } else if (!std::strcmp(which, "outside")) {
        aether::launchGroups(aether::lanes(2), 2, Outside{});
    } else if (!std::strcmp(which, "unruled")) {
        aether::launchGroups(aether::lanes(2), 2, Unruled{});
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && !std::strcmp(argv[1], "misuse"))
        return misuse(argv[2]);
    if (argc == 2 && !std::strcmp(argv[1], "combines"))
        return checkCombines();
    if (argc == 2)
        return printValues(argv[1]);
    std::fprintf(stderr,
        "usage: group_device <host run output> | combines | misuse <name>\n");
    return 2;
}
