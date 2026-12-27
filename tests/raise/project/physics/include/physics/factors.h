// Kernels on the library's factorisations: the LU solve with a vector and a
// matrix of right-hand sides and the determinant, the Cholesky solve and the
// factor itself, the Cholesky factor of a triangle the kernel was given, the
// status of each factorisation, the eigendecomposition read by element, the
// solves against the transposed LU factor and the solves against the triangle
// of a Cholesky factor.
// They are raised, and their values are checked against NumPy.
#pragma once

#include <cstddef>

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/index/SampleIndex.h"
#include "aether/linalg/linalg.h"
#include "aether/macros.h"
#include "aether/raise/real.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Int32;
using aether::Item;
using aether::Real;
using aether::SampleIndex;
using aether::View;

/// The solves and the determinant of an `N x N` matrix by LU: `a x = b`, the
/// same matrix against two right-hand sides, and the determinant.
template<std::size_t N>
void luSolves(const View<const double, extents<N, N, dyn>> a,
    const View<const double, extents<N, dyn>> b,
    const View<const double, extents<N, 2, dyn>> c,
    View<double, extents<N, dyn>> x, View<double, extents<N, 2, dyn>> xs,
    View<double, extents<dyn>> det, SampleIndex i)
{
    Item<Real, N, N> matrix = a[i].get();
    Item<Real, N> rhs       = b[i].get();
    Item<Real, N, 2> pair   = c[i].get();
    auto factor             = aether::linalg::lu<N>(matrix);
    Item<Real, N> solution;
    aether::linalg::luSolve(factor, rhs, solution);
    Item<Real, N, 2> solutions;
    aether::linalg::luSolve<2>(factor, pair, solutions);
    x[i]   = solution;
    xs[i]  = solutions;
    det[i] = aether::linalg::luDet(factor);
}

/// The solves against the transpose of an `N x N` matrix by LU: `a^T x = b` for
/// a vector and for two right-hand sides.
template<std::size_t N>
void transposedSolves(const View<const double, extents<N, N, dyn>> a,
    const View<const double, extents<N, dyn>> b,
    const View<const double, extents<N, 2, dyn>> c,
    View<double, extents<N, dyn>> x, View<double, extents<N, 2, dyn>> xs,
    SampleIndex i)
{
    Item<Real, N, N> matrix = a[i].get();
    Item<Real, N> rhs       = b[i].get();
    Item<Real, N, 2> pair   = c[i].get();
    auto factor             = aether::linalg::lu<N>(matrix);
    Item<Real, N> solution;
    aether::linalg::luSolveT(factor, rhs, solution);
    Item<Real, N, 2> solutions;
    aether::linalg::luSolveT<2>(factor, pair, solutions);
    x[i]  = solution;
    xs[i] = solutions;
}

/// The solves against the triangle `L` of the Cholesky factor of an `N x N`
/// matrix alone: `L x = b` for a vector and `L^T x = c` for two right-hand
/// sides.
template<std::size_t N>
void triangularSolves(const View<const double, extents<N, N, dyn>> a,
    const View<const double, extents<N, dyn>> b,
    const View<const double, extents<N, 2, dyn>> c,
    View<double, extents<N, dyn>> x, View<double, extents<N, 2, dyn>> xs,
    SampleIndex i)
{
    Item<Real, N, N> matrix = a[i].get();
    Item<Real, N> rhs       = b[i].get();
    Item<Real, N, 2> pair   = c[i].get();
    auto factor             = aether::linalg::cholesky<N>(matrix);
    Item<Real, N> forward;
    aether::linalg::triLower<N>(factor.l, rhs, forward);
    Item<Real, N, 2> backward;
    aether::linalg::triUpperT<N, 2>(factor.l, pair, backward);
    x[i]  = forward;
    xs[i] = backward;
}

/// The solve against the Cholesky factor of an `N x N` matrix, and the factor
/// stored.
template<std::size_t N>
void choleskySolves(const View<const double, extents<N, N, dyn>> a,
    const View<const double, extents<N, dyn>> b,
    View<double, extents<N, dyn>> x, View<double, extents<N, N, dyn>> lower,
    SampleIndex i)
{
    Item<Real, N, N> matrix = a[i].get();
    Item<Real, N> rhs       = b[i].get();
    auto factor             = aether::linalg::cholesky<N>(matrix);
    Item<Real, N> solution;
    aether::linalg::choSolve(factor, rhs, solution);
    Item<Real, N, N> triangle;
    aether::linalg::choleskyFactor(factor, triangle);
    x[i]     = solution;
    lower[i] = triangle;
}

/// The solve against the factor of `l l^T` for a lower triangle `l` the kernel
/// was given.
inline void choleskyFromSolve(const View<const double, extents<3, 3, dyn>> l,
    const View<const double, extents<3, dyn>> b,
    View<double, extents<3, dyn>> x, SampleIndex i)
{
    Item<Real, 3, 3> triangle = l[i].get();
    Item<Real, 3> rhs         = b[i].get();
    aether::linalg::Cholesky<Real, 3> factor;
    aether::linalg::choleskyFrom<3>(factor, triangle);
    Item<Real, 3> solution;
    aether::linalg::choSolve(factor, rhs, solution);
    x[i] = solution;
}

/// Whether each factorisation of an `N x N` matrix failed, and whether its
/// status is the second column's, so that a status told apart by its value and
/// not only by being set shows: the LU factor (a zero pivot), the Cholesky
/// factor (a column not positive) and the eigendecomposition (status bit 2,
/// eigenvalues too close).
template<std::size_t N>
void factorStatus(const View<const double, extents<N, N, dyn>> a,
    View<double, extents<dyn>> luFailed, View<double, extents<dyn>> luSecond,
    View<double, extents<dyn>> cholFailed,
    View<double, extents<dyn>> cholSecond, View<double, extents<dyn>> eighSet,
    View<double, extents<dyn>> eighClose, SampleIndex i)
{
    Item<Real, N, N> matrix = a[i].get();
    auto lu                 = aether::linalg::lu<N>(matrix);
    auto chol               = aether::linalg::cholesky<N>(matrix);
    auto eig                = aether::linalg::eigh<N>(matrix);
    Int32 luStatus          = aether::linalg::info(lu);
    luFailed[i]             = (luStatus > 0) ? Real(1.0) : Real(0.0);
    luSecond[i]             = (aether::linalg::info(lu) == 2) ? Real(1.0) : Real(0.0);
    cholFailed[i]           = (aether::linalg::info(chol) > 0) ? Real(1.0) : Real(0.0);
    cholSecond[i]           = (aether::linalg::info(chol) == 2) ? Real(1.0) : Real(0.0);
    eighSet[i]              = (aether::linalg::info(eig) > 0) ? Real(1.0) : Real(0.0);
    eighClose[i]            = (aether::linalg::info(eig) == 2) ? Real(1.0) : Real(0.0);
}

/// The eigenvalues and the three eigenvector columns of a symmetric 3 x 3
/// matrix, each read from the decomposition by element: `w[k]` and
/// `v[row * 3 + column]`.
inline void eighParts(const View<const double, extents<3, 3, dyn>> a,
    View<double, extents<3, dyn>> values, View<double, extents<3, dyn>> first,
    View<double, extents<3, dyn>> second, View<double, extents<3, dyn>> third,
    SampleIndex i)
{
    Item<Real, 3, 3> matrix = a[i].get();
    auto eig                = aether::linalg::eigh<3>(matrix);
    Item<Real, 3> w{ eig.w[0], eig.w[1], eig.w[2] };
    Item<Real, 3> c0{ eig.v[0], eig.v[3], eig.v[6] };
    Item<Real, 3> c1{ eig.v[1], eig.v[4], eig.v[7] };
    Item<Real, 3> c2{ eig.v[2], eig.v[5], eig.v[8] };
    values[i] = w;
    first[i]  = c0;
    second[i] = c1;
    third[i]  = c2;
}

} // namespace physics
