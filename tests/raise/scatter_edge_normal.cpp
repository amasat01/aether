// The scatter kernels of the automatic contract, the edge rules and the ordered folds, built in a normal build: the
// compiler stops at each scatter with the message that names it.
#include <physics/scatter_edges.h>

using Keys = aether::View<const std::int32_t, aether::extents<aether::dyn>>;
using Values = aether::View<const double, aether::extents<aether::dyn>>;
using Bins = aether::View<double, aether::extents<aether::dyn>>;

void scatterAll(Keys key, Values value, Bins bins, aether::SampleIndex i) {
    physics::scatterAuto(key, value, bins, i);
    physics::scatterClamp(key, value, bins, i);
    physics::scatterWrap(key, value, bins, i);
    physics::scatterZero(key, value, bins, i);
    physics::scatterEdgeDefault(key, value, bins, i);
    physics::orderedMin(key, value, bins, i);
    physics::orderedMax(key, value, bins, i);
}
