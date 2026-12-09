// Kernels that add to an output plane other kernels also add to: `+=` and `-=` on a written
// scalar and on a plane of scalars or of 3-vectors, where the plane's earlier contents are the
// starting value. They are raised, and their values are checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Geometric.h"
#include "aether/expr/nodes/Product.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Item;
using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::SampleIndex;
using aether::Uniform;
using aether::View;

using Vec3 = Item<Real, 3>;

/// A written scalar gains the scaled input.
inline void accumulateScalar(PerSample<Real> x, Uniform<Real> gain, Mutable<Real> y)
{
    y += gain * x;
}

/// A plane of scalars gains one term and loses another.
inline void accumulateOnPlane(const View<const double, extents<dyn>> x, Uniform<Real> gain,
    View<double, extents<dyn>> y, SampleIndex i)
{
    y[i] += gain * x[i].eval<>();
    y[i] -= 0.5 * x[i].eval<>();
}

/// A plane of 3-vectors gains the scaled input vector.
inline void accumulateVector(const View<const double, extents<3, dyn>> a, Uniform<Real> gain,
    View<double, extents<3, dyn>> y, SampleIndex i)
{
    Vec3 scaled = gain * a[i].get();
    y[i] += scaled;
}

} // namespace physics
