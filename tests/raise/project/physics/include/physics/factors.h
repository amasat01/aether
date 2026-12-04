// Kernels on the library's factorisations: the LU solve with a vector and a
// matrix of right-hand sides and the determinant, the Cholesky solve and the
// factor itself, and the Cholesky factor of a triangle the kernel was given.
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

} // namespace physics
