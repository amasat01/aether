// Kernels on the library's ray intersections and quaternion operations: a ray
// against a triangle, a box and a sphere, and the six quaternion operations.
// The four values of an intersection are read by element, as the library's
// `Vec4` is. They are raised, and their values are checked against NumPy.
#pragma once

#include <cmath>

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Quaternion.h"
#include "aether/expr/nodes/Structural.h"
#include "aether/geometry/geometry.h"
#include "aether/index/SampleIndex.h"
#include "aether/macros.h"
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

using Vec3 = Item<Real, 3>;
using Vec4 = Item<Real, 4>;

/// A ray against a triangle, a box and a sphere: each result is the hit flag
/// and the three values the library gives, stored as one 4-vector. The ray is
/// limited to `reach` against the triangle and the sphere, and unlimited
/// against the box.
inline void rayHits(const View<const double, extents<3, dyn>> origin,
    const View<const double, extents<3, dyn>> direction,
    const View<const double, extents<3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    const View<const double, extents<3, dyn>> c,
    const View<const double, extents<3, dyn>> low,
    const View<const double, extents<3, dyn>> high,
    const View<const double, extents<3, dyn>> centre,
    const View<const double, extents<dyn>> radius,
    const View<const double, extents<dyn>> reach,
    View<double, extents<4, dyn>> triangle, View<double, extents<4, dyn>> box,
    View<double, extents<4, dyn>> sphere, SampleIndex i)
{
    Vec3 o    = origin[i].get();
    Vec3 d    = direction[i].get();
    Vec3 pa   = a[i].get();
    Vec3 pb   = b[i].get();
    Vec3 pc   = c[i].get();
    Vec3 lo   = low[i].get();
    Vec3 hi   = high[i].get();
    Vec3 mid  = centre[i].get();
    Real r    = radius[i].eval<>();
    Real tmax = reach[i].eval<>();
    auto hitTriangle
        = aether::geometry::rayTriangle<Real>(o, d, pa, pb, pc, tmax);
    auto hitBox = aether::geometry::rayAabb<Real>(o, d, lo, hi, Real(INFINITY));
    auto hitSphere = aether::geometry::raySphere<Real>(o, d, mid, r, tmax);
    Vec4 t{ hitTriangle.v[0], hitTriangle.v[1], hitTriangle.v[2],
        hitTriangle.v[3] };
    Vec4 x{ hitBox.v[0], hitBox.v[1], hitBox.v[2], hitBox.v[3] };
    Vec4 s{ hitSphere.v[0], hitSphere.v[1], hitSphere.v[2], hitSphere.v[3] };
    triangle[i] = t;
    box[i]      = x;
    sphere[i]   = s;
}

/// The six quaternion operations: the product of two quaternions, the
/// conjugate, the reciprocal, the rotation of a vector by a unit quaternion, a
/// vector as a quaternion with no real part, and the vector part.
inline void quaternionOps(const View<const double, extents<4, dyn>> q,
    const View<const double, extents<4, dyn>> p,
    const View<const double, extents<3, dyn>> v,
    View<double, extents<4, dyn>> product,
    View<double, extents<4, dyn>> conjugate,
    View<double, extents<4, dyn>> reciprocal,
    View<double, extents<3, dyn>> rotated, View<double, extents<4, dyn>> pure,
    View<double, extents<3, dyn>> vectorPart, SampleIndex i)
{
    Vec4 a        = q[i].get();
    Vec4 b        = p[i].get();
    Vec3 w        = v[i].get();
    Vec4 ab       = a.quatMul(b);
    Vec4 star     = a.quatConj();
    Vec4 inv      = a.quatReciprocal();
    Vec3 turned   = a.quatRotate(w);
    Vec4 lifted   = w.asPureQuaternion();
    Vec3 part     = b.asBack3DVector();
    product[i]    = ab;
    conjugate[i]  = star;
    reciprocal[i] = inv;
    rotated[i]    = turned;
    pure[i]       = lifted;
    vectorPart[i] = part;
}

} // namespace physics
