// The translation unit of the factorisation kernels, one concrete kernel per
// matrix order.
#include <physics/factors.h>

namespace physics {

/// `luSolves` of a 2 x 2 matrix.
inline void luSolve2(const View<const double, extents<2, 2, dyn>> a,
    const View<const double, extents<2, dyn>> b,
    const View<const double, extents<2, 2, dyn>> c,
    View<double, extents<2, dyn>> x, View<double, extents<2, 2, dyn>> xs,
    View<double, extents<dyn>> det, SampleIndex i)
{
    luSolves<2>(a, b, c, x, xs, det, i);
}

/// `choleskySolves` of a 2 x 2 matrix.
inline void choleskySolve2(const View<const double, extents<2, 2, dyn>> a,
    const View<const double, extents<2, dyn>> b,
    View<double, extents<2, dyn>> x, View<double, extents<2, 2, dyn>> lower,
    SampleIndex i)
{
    choleskySolves<2>(a, b, x, lower, i);
}

/// `luSolves` of a 3 x 3 matrix.
inline void luSolve3(const View<const double, extents<3, 3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    const View<const double, extents<3, 2, dyn>> c,
    View<double, extents<3, dyn>> x, View<double, extents<3, 2, dyn>> xs,
    View<double, extents<dyn>> det, SampleIndex i)
{
    luSolves<3>(a, b, c, x, xs, det, i);
}

/// `choleskySolves` of a 3 x 3 matrix.
inline void choleskySolve3(const View<const double, extents<3, 3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    View<double, extents<3, dyn>> x, View<double, extents<3, 3, dyn>> lower,
    SampleIndex i)
{
    choleskySolves<3>(a, b, x, lower, i);
}

/// `luSolves` of a 4 x 4 matrix.
inline void luSolve4(const View<const double, extents<4, 4, dyn>> a,
    const View<const double, extents<4, dyn>> b,
    const View<const double, extents<4, 2, dyn>> c,
    View<double, extents<4, dyn>> x, View<double, extents<4, 2, dyn>> xs,
    View<double, extents<dyn>> det, SampleIndex i)
{
    luSolves<4>(a, b, c, x, xs, det, i);
}

/// `choleskySolves` of a 4 x 4 matrix.
inline void choleskySolve4(const View<const double, extents<4, 4, dyn>> a,
    const View<const double, extents<4, dyn>> b,
    View<double, extents<4, dyn>> x, View<double, extents<4, 4, dyn>> lower,
    SampleIndex i)
{
    choleskySolves<4>(a, b, x, lower, i);
}

/// `transposedSolves` of a 3 x 3 matrix.
inline void transposedSolve3(const View<const double, extents<3, 3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    const View<const double, extents<3, 2, dyn>> c,
    View<double, extents<3, dyn>> x, View<double, extents<3, 2, dyn>> xs,
    SampleIndex i)
{
    transposedSolves<3>(a, b, c, x, xs, i);
}

/// `triangularSolves` of a 3 x 3 matrix.
inline void triangularSolve3(const View<const double, extents<3, 3, dyn>> a,
    const View<const double, extents<3, dyn>> b,
    const View<const double, extents<3, 2, dyn>> c,
    View<double, extents<3, dyn>> x, View<double, extents<3, 2, dyn>> xs,
    SampleIndex i)
{
    triangularSolves<3>(a, b, c, x, xs, i);
}

/// `factorStatus` of a 3 x 3 matrix.
inline void factorStatus3(const View<const double, extents<3, 3, dyn>> a,
    View<double, extents<dyn>> luFailed, View<double, extents<dyn>> luSecond,
    View<double, extents<dyn>> cholFailed,
    View<double, extents<dyn>> cholSecond, View<double, extents<dyn>> eighSet,
    View<double, extents<dyn>> eighClose, SampleIndex i)
{
    factorStatus<3>(
        a, luFailed, luSecond, cholFailed, cholSecond, eighSet, eighClose, i);
}

} // namespace physics
