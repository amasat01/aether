// The six group kernels of the example, run natively through the launcher on fixed inputs. With no
// argument it prints each input and output array for group_native_check.py to compare with NumPy; with
// the name of a misuse it runs that misuse, which the launcher stops by name.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "aether/group/Launch.h"
#include "aether/index/SampleIndex.h"
#include "physics/groups.h"

namespace {

constexpr std::size_t kSamples = 16;
constexpr std::size_t kRows = 3;
constexpr std::size_t kCols = 4;
constexpr std::size_t kKeyed = 40;

std::uint64_t state = 0x9e3779b97f4a7c15ull;
double uniform(double low, double high) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return low + (high - low) * static_cast<double>(state >> 11) / 9007199254740992.0;
}

template <class T>
void print(const char* name, const std::vector<T>& values) {
    std::printf("%s %zu", name, values.size());
    for (T v : values) std::printf(" %.17g", static_cast<double>(v));
    std::printf("\n");
}

using CellView = aether::View<const std::int32_t, aether::extents<aether::dyn>>;

CellView cellsOver(const std::int32_t* data, std::size_t samples) {
    return CellView(data, CellView::mapping_type(CellView::extents_type(samples)), aether::Device{});
}

/// The output of a kernel of one input and one output, launched in groups of eight lanes over `x`.
template <class Kernel>
std::vector<double> inEights(const std::vector<double>& x, Kernel kernel) {
    std::vector<double> y(x.size(), 0.0);
    aether::launchGroups(aether::lanes(8), x.size(), [&](std::size_t sample) { kernel(x[sample], y[sample]); });
    return y;
}

int printValues() {
    std::vector<double> x(kSamples);
    for (double& v : x) v = uniform(-1.0, 1.0);
    print("x", x);
    print("groupTotal", inEights(x, physics::groupTotal));
    print("groupRunning", inEights(x, physics::groupRunning));
    print("groupBefore", inEights(x, physics::groupBefore));
    print("groupRing", inEights(x, physics::groupRing));

    std::vector<double> gridX(kRows * kCols);
    for (double& v : gridX) v = uniform(0.0, 1.0);
    print("gridX", gridX);
    std::vector<double> gridY(gridX.size(), 0.0);
    const aether::Axis<aether::dyn> row("row");
    const aether::Axis<4> col("col");
    aether::launchGroups(aether::over(col), {{"row", kRows}, {"col", kCols}}, [&](std::size_t sample) {
        physics::groupRows(row, col, gridX[sample], gridY[sample]);
    });
    print("groupRows", gridY);

    // The key of sample i steps by 7 and shifts every fifth sample, so the samples of one key interleave; no
    // sample holds key 2, which is an empty group.
    std::vector<std::int32_t> cell(kKeyed);
    for (std::size_t i = 0; i < kKeyed; ++i) {
        const auto key = static_cast<std::int32_t>((i * 7 + i / 5) % 4);
        cell[i] = key == 2 ? 3 : key;
    }
    print("cell", cell);
    std::vector<int> place(kKeyed, 0), count(kKeyed, 0);
    const CellView cellView = cellsOver(cell.data(), kKeyed);
    aether::launchGroups(aether::key(cellView, 4), aether::maxSize(16), kKeyed, [&](std::size_t sample) {
        physics::groupKeyed(cellView, place[sample], count[sample], aether::SampleIndex::make(sample));
    });
    print("place", place);
    print("count", count);
    return 0;
}

/// A misuse the library stops by name; returns only when `which` names no misuse.
int misuse(const char* which) {
    std::vector<std::int32_t> sameKey(4, 0);
    const CellView cellView = cellsOver(sameKey.data(), sameKey.size());
    if (!std::strcmp(which, "mismatch")) {
        aether::launchGroups(aether::lanes(8), 8, [](std::size_t) { aether::group(aether::lanes(4)); });
    } else if (!std::strcmp(which, "outside")) {
        aether::group(aether::lanes(8));
    } else if (!std::strcmp(which, "twice")) {
        aether::launchGroups(aether::lanes(2), 2, [](std::size_t) {
            aether::group(aether::lanes(2));
            aether::group(aether::lanes(2));
        });
    } else if (!std::strcmp(which, "maxsize")) {
        aether::launchGroups(aether::key(cellView, 2), aether::maxSize(3), sameKey.size(), [](std::size_t) {});
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    return argc > 1 ? misuse(argv[1]) : printValues();
}
