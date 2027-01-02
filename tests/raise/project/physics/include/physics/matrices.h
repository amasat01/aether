// Kernels on the library's matrix value: the product of a matrix and a vector,
// the product of two matrices, the transpose, the component-wise product of two
// matrices, and the choice by a condition between two vectors, one of them
// possibly a vector of one value. The shapes are not square, so a swapped
// operand or a transpose left out changes the shape and not only the value.
// Each matrix is materialized before it is read, as the library's lazy
// expressions require, so that the same text builds in the normal arm. They are
// raised, and their values are checked against NumPy.
#pragma once

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Product.h"
#include "aether/expr/nodes/Structural.h"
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

using Vec2  = Item<Real, 2>;
using Vec3  = Item<Real, 3>;
using Mat23 = Item<Real, 2, 3>;
using Mat34 = Item<Real, 3, 4>;
using Mat24 = Item<Real, 2, 4>;
using Mat32 = Item<Real, 3, 2>;
using Mat33 = Item<Real, 3, 3>;

/// A 2x3 matrix times a 3-vector, and times a 3x4 matrix.
inline void matrixProducts(const View<const double, extents<2, 3, dyn>> a,
    const View<const double, extents<3, dyn>> x,
    const View<const double, extents<3, 4, dyn>> b,
    View<double, extents<2, dyn>> applied,
    View<double, extents<2, 4, dyn>> product, SampleIndex i)
{
    Mat23 m    = a[i].get();
    Vec3 v     = x[i].get();
    Mat34 n    = b[i].get();
    Vec2 mv    = m * v;
    Mat24 mm   = m * n;
    applied[i] = mv;
    product[i] = mm;
}

/// The transpose of a 2x3 matrix stored whole, and the transpose applied to a
/// 2-vector.
inline void matrixTransposes(const View<const double, extents<2, 3, dyn>> a,
    const View<const double, extents<2, dyn>> y,
    View<double, extents<3, 2, dyn>> flipped,
    View<double, extents<3, dyn>> pulled, SampleIndex i)
{
    Mat23 m    = a[i].get();
    Vec2 w     = y[i].get();
    Mat32 t    = m.transpose();
    Vec3 back  = t * w;
    flipped[i] = t;
    pulled[i]  = back;
}

/// The product of two square matrices and their component-wise product.
inline void matrixSquares(const View<const double, extents<3, 3, dyn>> a,
    const View<const double, extents<3, 3, dyn>> b,
    View<double, extents<3, 3, dyn>> product,
    View<double, extents<3, 3, dyn>> entrywise, SampleIndex i)
{
    Mat33 p      = a[i].get();
    Mat33 q      = b[i].get();
    Mat33 pq     = p * q;
    Mat33 cw     = p.cwiseMul(q);
    product[i]   = pq;
    entrywise[i] = cw;
}

/// The choice by a condition on the sample between two vectors, between a
/// vector and the vector of zeros, between a matrix and the matrix of one value
/// read from a plane, and the same choice written as a branch.
inline void vectorChoices(aether::PerSample<Real> t,
    aether::PerSample<Real> level, const View<const double, extents<3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    const View<const double, extents<3, 3, dyn>> q,
    View<double, extents<3, dyn>> kept, View<double, extents<3, dyn>> chosen,
    View<double, extents<3, 3, dyn>> leveled,
    View<double, extents<3, dyn>> branched, SampleIndex i)
{
    Vec3 u     = a[i].get();
    Vec3 v     = b[i].get();
    Mat33 grid = q[i].get();
    kept[i]    = (t > 0.5) ? u : Vec3::filled(0.0);
    chosen[i]  = (t > 0.5) ? u : v;
    leveled[i] = (t > 0.5) ? grid : Mat33::filled(level);
    Vec3 w     = u;
    if (t > 0.5) {
        w = v;
    }
    branched[i] = w;
}

} // namespace physics
