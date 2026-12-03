// Kernels on the library's vector value: dot, cross and norm, component-wise
// arithmetic, a vector built from components, the outer product and the read of
// one component. Each vector is materialized before it is read, as the
// library's lazy expressions require, so that the same text builds in the
// normal arm. They are raised, and their values are checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Constant.h"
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
using aether::Real;
using aether::SampleIndex;
using aether::View;

using Vec3  = Item<Real, 3>;
using Mat33 = Item<Real, 3, 3>;

/// The dot product, the length of a difference and the cross product of two
/// 3-vectors.
inline void vectorProducts(const View<const double, extents<3, dyn>> a,
    const View<const double, extents<3, dyn>> b, View<double, extents<dyn>> dotted,
    View<double, extents<dyn>> distance, View<double, extents<3, dyn>> crossed,
    SampleIndex i)
{
    Vec3 u           = a[i].get();
    Vec3 v           = b[i].get();
    dotted[i]        = u.dot(v);
    Vec3 gap         = u - v;
    distance[i]      = gap.norm();
    Vec3 w           = u.cross(v);
    crossed[i].at(0) = w.get<0>();
    crossed[i].at(1) = w.get<1>();
    crossed[i].at(2) = w.get<2>();
}

/// Component-wise sum, scaling, product and division, a vector built from
/// components, and one entry of the outer product.
inline void vectorAlgebra(const View<const double, extents<3, dyn>> a,
    const View<const double, extents<3, dyn>> b, aether::Uniform<Real> gain,
    View<double, extents<3, dyn>> blended, View<double, extents<dyn>> entry,
    SampleIndex i)
{
    Vec3 u       = a[i].get();
    Vec3 v       = b[i].get();
    Vec3 sum     = u + v;
    Vec3 scaled  = gain * u;
    Vec3 product = u * v;
    Vec3 shrunk  = v / gain;
    Vec3 built{ sum.get<0>(), scaled.get<1>(),
        product.get<2>() - shrunk.get<0>() };
    blended[i].at(0) = built.get<0>();
    blended[i].at(1) = built.get<1>();
    blended[i].at(2) = built.get<2>();
    Mat33 spread     = aether::outer(u, v);
    entry[i]         = spread(1, 2);
}

} // namespace physics
