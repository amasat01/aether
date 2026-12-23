// The group kernels of the example, unchanged, launched on the device. With the
// file the host native run printed, it reads that run's input arrays, runs the
// kernels on them and prints the lines in the same form, so the two outputs can
// be compared byte for byte and checked against NumPy by group_native_check.py.
// With `zero` it checks the zero edge rule and the atomic or on the device.
// With `misuse <name>` it runs that misuse, which the launcher stops by name.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "aether/chunk/Chunk.h"
#include "aether/group/DeviceLaunch.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/View.h"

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
__host__ __device__ void groupKeyed(
    const aether::View<const std::int32_t, aether::extents<aether::dyn>> cell,
    aether::Mutable<aether::Int> place, aether::Mutable<aether::Int> count,
    aether::SampleIndex i);
__host__ __device__ void tableZero(
    const aether::View<const std::int32_t, aether::extents<aether::dyn>> row,
    const aether::View<const double, aether::extents<aether::dyn>> table,
    aether::View<double, aether::extents<aether::dyn>> y,
    aether::SampleIndex i);
__host__ __device__ void groupZero(
    aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y);
__host__ __device__ void atomicOr(
    const aether::View<const std::int32_t, aether::extents<aether::dyn>> slot,
    const aether::View<const std::int32_t, aether::extents<aether::dyn>> bits,
    aether::View<std::int32_t, aether::extents<aether::dyn>> flags,
    aether::SampleIndex i);
} // namespace physics

#include "physics/atomic_or.h"
#include "physics/edge_zero.h"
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
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        Kernel(x[sample], y[sample]);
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
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        const aether::Axis<aether::dyn> row("row");
        const aether::Axis<4> col("col");
        physics::groupRows(row, col, x[sample], y[sample]);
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

using CellView = aether::View<const std::int32_t, aether::extents<aether::dyn>>;

CellView cellsOver(const std::int32_t* data, std::size_t samples)
{
    return CellView(data,
        CellView::mapping_type(CellView::extents_type(samples)),
        aether::Device{ kDLCUDA, 0 });
}

struct Keyed {
    CellView cell;
    Int* place;
    Int* count;
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        physics::groupKeyed(cell, place[sample], count[sample],
            aether::SampleIndex::make(sample));
    }
};

/// Prints the place and the group size of each sample under the keys `cells`
/// holds.
void byCell(const std::vector<double>& cells)
{
    const std::vector<std::int32_t> held(cells.begin(), cells.end());
    const OnDevice<std::int32_t> cell(held);
    const OnDevice<Int> place(std::vector<Int>(held.size(), 0)),
        count(std::vector<Int>(held.size(), 0));
    const CellView view = cellsOver(cell.data(), held.size());
    aether::launchGroups(aether::key(view, 4), aether::maxSize(16), held.size(),
        Keyed{ view, place.data(), count.data() });
    print("cell", held);
    print("place", place.back());
    print("count", count.back());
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
    byCell(host.at("cell"));
    return 0;
}

/// A group over the two outer axes of a grid of 2 x 3 x 5 samples that are not
/// neighbours: `bad` counts the samples whose place, size or sum of sample
/// numbers differs from the closed form.
struct Spanned {
    int* bad;
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        const aether::Axis<2> a("a");
        const aether::Axis<5> c("c");
        aether::Group g = aether::group(aether::over(a, c));
        const int ia    = static_cast<int>(sample / 15),
                  ib    = static_cast<int>(sample / 5 % 3),
                  ic    = static_cast<int>(sample % 5);
        const bool good = g.size() == 10 && g.rank() == ia * 5 + ic
            && g.sum(static_cast<Int>(sample)) == 95 + 50 * ib;
        if (!good)
            atomicAdd(bad, 1);
    }
};

/// What the combines and the scratch planes give beyond the example's kernels,
/// checked sample by sample in groups whose size is not a power of two: `bad`
/// counts the samples that differ from the closed form.
struct Combines {
    int* bad;
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        aether::Group g           = aether::group(aether::lanes(7));
        const Real own            = static_cast<Real>(sample + 1);
        const Real first          = static_cast<Real>(sample - g.rank() + 1);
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
            && g.sum(own) == total && g.sum(own, aether::order::sample) == total
            && g.min(own) == first && g.max(own) == first + n - 1
            && g.any(g.rank() == g.size() - 1) && !g.any(g.rank() < 0)
            && g.all(g.rank() >= 0) && !g.all(g.rank() > 0 || g.size() == 0);
        if (!good)
            atomicAdd(bad, 1);
    }
};

/// Groups by a key read through a strided view (every second element of its
/// memory): each sample stores its place and its group's sum of sample numbers.
using StridedKeys = aether::View<const std::int32_t,
    aether::extents<aether::dyn>, aether::layout_stride>;

struct Strided {
    StridedKeys keys;
    Int* place;
    Int* total;
    AETHER_DEVICE() void operator()(std::size_t sample) const
    {
        aether::Group g = aether::group(aether::key(keys, 5));
        place[sample]   = g.rank();
        total[sample]   = g.sum(static_cast<Int>(sample));
    }
};

/// The samples of the strided launch whose place or sum differs from a count
/// over the keys made here.
int stridedSamplesWrong()
{
    constexpr std::size_t n = 300;
    std::vector<std::int32_t> memory(2 * n, -1);
    // uneven groups, interleaved; no sample holds key 1
    for (std::size_t i = 0; i < n; ++i)
        memory[2 * i] = i % 11 == 0 ? 0 : 2 + static_cast<std::int32_t>(i % 3);
    const OnDevice<std::int32_t> held(memory);
    const OnDevice<Int> place(std::vector<Int>(n, -1)),
        total(std::vector<Int>(n, -1));
    using Map = StridedKeys::mapping_type;
    const StridedKeys keys(held.data(),
        Map(StridedKeys::extents_type(n), { 2 }), aether::Device{ kDLCUDA, 0 });
    aether::launchGroups(
        aether::key(keys, 5), n, Strided{ keys, place.data(), total.data() });
    const std::vector<Int> places = place.back(), totals = total.back();
    int wrong = 0;
    for (std::size_t i = 0; i < n; ++i) {
        int earlier = 0, sum = 0;
        for (std::size_t j = 0; j < n; ++j) {
            if (memory[2 * j] != memory[2 * i])
                continue;
            earlier += j < i;
            sum += static_cast<int>(j);
        }
        wrong += places[i] != earlier || totals[i] != sum;
    }
    return wrong;
}

int checkCombines()
{
    const OnDevice<int> bad(std::vector<int>(1, 0));
    // whole groups, a partial one of three lanes and a partial one of one lane
    for (std::size_t sampleCount : { 70, 73, 71 }) {
        aether::launchGroups(
            aether::lanes(7), sampleCount, Combines{ bad.data() });
    }
    const aether::Axis<2> a("a");
    const aether::Axis<5> c("c");
    aether::launchGroups(aether::over(a, c),
        { { "a", 2 }, { "b", 3 }, { "c", 5 } }, Spanned{ bad.data() });
    const int strided = stridedSamplesWrong();
    std::printf("combines: %d samples differ\n", bad.back()[0] + strided);
    return bad.back()[0] + strided == 0 ? 0 : 1;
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
struct OtherLargest {
    CellView cell;
    AETHER_DEVICE() void operator()(std::size_t) const
    {
        aether::group(aether::key(cell, 2), aether::maxSize(8));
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
        g.scratch<Real>("t").at(g.size() + 1, aether::edge::unchecked);
    }
};

/// A misuse the launcher stops by name; returns only when `which` names no
/// misuse or nothing stopped it.
int misuse(const char* which)
{
    const aether::Axis<2> row("row"), col("col");
    // four lanes of key 0 and one of key 1
    const OnDevice<std::int32_t> cell(
        std::vector<std::int32_t>{ 0, 0, 0, 0, 1 });
    const CellView cells = cellsOver(cell.data(), 5);
    if (!std::strcmp(which, "maxsize")) {
        aether::launchGroups(
            aether::key(cells, 2), aether::maxSize(3), 5, Nothing{});
        return 0;
    }
    if (!std::strcmp(which, "badkey")) {
        aether::launchGroups(aether::key(cells, 1), 5, Nothing{});
        return 0;
    }
    if (!std::strcmp(which, "otherlargest")) {
        aether::launchGroups(aether::key(cells, 2), aether::maxSize(16), 5,
            OtherLargest{ cells });
        return 0;
    }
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

/// A view over `length` elements of device memory.
template<class V, class T>
V deviceView(T* data, std::size_t length)
{
    return V(data, typename V::mapping_type(typename V::extents_type(length)),
        aether::Device{ kDLCUDA, 0 });
}

using Indices = aether::View<const std::int32_t, aether::extents<aether::dyn>>;
using Reals   = aether::View<const double, aether::extents<aether::dyn>>;
using Words   = aether::View<std::int32_t, aether::extents<aether::dyn>>;
using Results = aether::View<double, aether::extents<aether::dyn>>;

struct TableRead {
    Indices row;
    Reals table;
    Results y;
    AETHER_DEVICE() void operator()(std::size_t i) const
    {
        physics::tableZero(row, table, y, aether::SampleIndex::make(i));
    }
};

struct OrWords {
    Indices slot, bits;
    Words flags;
    AETHER_DEVICE() void operator()(std::size_t i) const
    {
        physics::atomicOr(slot, bits, flags, aether::SampleIndex::make(i));
    }
};

/// One thread per sample, `count` of them.
template<class Body>
AETHER_KERNEL()
void perSample(Body body, std::size_t count)
{
    const std::size_t i = std::size_t{ blockIdx.x } * blockDim.x + threadIdx.x;
    if (i < count)
        body(i);
}

template<class Body>
void forEachSample(const Body& body, std::size_t count)
{
    perSample<Body>
        <<<static_cast<unsigned>((count + 255) / 256), 256>>>(body, count);
    aether::cuda::checkLastLaunch("forEachSample");
    AETHER_CHECK_CUDA(cudaDeviceSynchronize());
}

/// The zero edge rule and the atomic or on the device, against their
/// definitions: a table read outside the table is zero, the last lane of a
/// group reads zero past its own place, and a word ends as the or of every
/// value offered to it. Returns the number of values that differ.
int checkZeroAndOr()
{
    int wrong = 0;

    std::vector<std::int32_t> row;
    for (int r = -3; r <= 14; ++r)
        row.push_back(r);
    std::vector<double> table(12);
    for (std::size_t k = 0; k < table.size(); ++k)
        table[k] = 1.0 + 0.25 * static_cast<double>(k * k);
    const OnDevice<std::int32_t> rows(row);
    const OnDevice<double> held(table),
        read(std::vector<double>(row.size(), -1.0));
    forEachSample(TableRead{ deviceView<Indices>(rows.data(), row.size()),
                      deviceView<Reals>(held.data(), table.size()),
                      deviceView<Results>(read.data(), row.size()) },
        row.size());
    const std::vector<double> got = read.back();
    for (std::size_t s = 0; s < row.size(); ++s) {
        const bool inside = row[s] >= 0 && row[s] < 12;
        wrong += got[s]
            != (inside ? table[static_cast<std::size_t>(row[s])] : 0.0);
    }

    std::vector<Real> x(16);
    for (std::size_t sample = 0; sample < x.size(); ++sample)
        x[sample] = 0.5 + static_cast<double>(sample);
    const OnDevice<Real> in(x), out(std::vector<Real>(x.size(), -1.0));
    aether::launchGroups(aether::lanes(8), x.size(),
        OneInOneOut<physics::groupZero>{ in.data(), out.data() });
    const std::vector<Real> y = out.back();
    for (std::size_t sample = 0; sample < x.size(); ++sample)
        wrong += y[sample] != (sample % 8 == 7 ? 0.0 : x[sample + 1]);

    constexpr std::size_t samples = 100000, words = 37;
    std::vector<std::int32_t> slot(samples), bits(samples), wanted(words, 0);
    wanted[0]                       = 1 << 30;
    std::vector<std::int32_t> start = wanted;
    for (std::size_t i = 0; i < samples; ++i) {
        slot[i] = static_cast<std::int32_t>((i * 7) % words);
        bits[i] = 1 << ((i / 41) % 29);
        wanted[static_cast<std::size_t>(slot[i])] |= bits[i];
    }
    const OnDevice<std::int32_t> slots(slot), offered(bits), flags(start);
    forEachSample(OrWords{ deviceView<Indices>(slots.data(), samples),
                      deviceView<Indices>(offered.data(), samples),
                      deviceView<Words>(flags.data(), words) },
        samples);
    const std::vector<std::int32_t> ored = flags.back();
    for (std::size_t k = 0; k < words; ++k)
        wrong += ored[k] != wanted[k];

    std::printf("zero edge and atomic or: %d values differ\n", wrong);
    return wrong == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && !std::strcmp(argv[1], "misuse"))
        return misuse(argv[2]);
    if (argc == 2 && !std::strcmp(argv[1], "combines"))
        return checkCombines();
    if (argc == 2 && !std::strcmp(argv[1], "zero"))
        return checkZeroAndOr();
    if (argc == 2)
        return printValues(argv[1]);
    std::fprintf(stderr,
        "usage: group_device <host run output> | combines | zero | misuse "
        "<name>\n");
    return 2;
}
