// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Lu.h
 * @brief `aether::linalg::Lu`: `P A = L U` with partial pivoting, and the
 *        solves, determinant and inverse built on it.
 *
 * Column-by-column (Crout) elimination on a dense row-major matrix: each entry
 * is reduced by one dot product of already-final factors, which is the order
 * LAPACK's `getrf` kernels use, so an exactly singular matrix such as
 * `[[1,2,3],[4,5,6],[7,8,9]]` hits the same zero pivot. The pivot is the
 * first entry of largest magnitude in the column (LAPACK `idamax`, ties to the
 * lowest row). A column whose pivot is exactly zero leaves `info(f)` at the first
 * such column, 1-based as LAPACK `getrf` numbers it; the elimination carries
 * on, so `a` holds the partial factorisation. Every consumer of a failed
 * factor writes zeros (`det` returns 0): a singular system has no answer to
 * hand back.
 *
 * Matrices and right-hand sides are row-major pointers or per-sample operands
 * (`view[i]`, `Item`; see `detail/Common.h`). A right-hand side is solved one
 * column at a time through a length-`N` local, so a sample holds the factor and
 * one column, never a copy of the whole plane. Every loop stays rolled
 * (`AETHER_NO_UNROLL()`): the matrix lives in local memory and a long fold
 * does not turn into registers.
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aether/linalg/detail/Common.h"
#include "aether/math/math.h"

namespace aether {
namespace linalg {

/**
 * @brief Result of `lu`: packed factors, pivot rows and status, in the storage `A` and `P`: arrays by default (the factor
 *        in the thread), or a sample's held slices (an item, or the proxy of a view at the sample) that the routines read
 *        and write in place.
 */
template<class T, std::size_t N, class A = T[N * N], class P = std::int32_t[N + 1]>
struct Lu {
    /** @brief The elements of the INT32 part `ints`. */
    static constexpr std::size_t ints_count = N + 1;
    A a;     ///< `N x N`, row-major: `U` on and above the diagonal, `L`'s multipliers (unit diagonal implied) below.
    P ints;  ///< `N + 1`: the row exchanged with row `k` at step `k` (0-based), then `info(f)`: 0 on success, `k > 0` when
             ///< column `k` (1-based) had a zero pivot.
};

/**
 * @brief Factor the matrix `f.a` already holds as `P A = L U`, in place: `f.a` becomes the packed factors, the pivot rows and
 *        the status are written to `f.ints`. The matrix is where the caller wrote it, so a producer of the matrix may fill
 *        `f.a` itself and never make a copy of it.
 *
 * @tparam N  Dimension.
 * @param f   The factorisation: `f.a` holds `N x N`, row-major, on entry.
 */
template<std::size_t N, class T, class FA, class FP>
AETHER_DEVICEHOST() void luInPlace(Lu<T, N, FA, FP>& f)
{
    static_assert(detail::supported_v<T, N>, "aether::linalg: T must be float or double and 1 <= N <= 32");
    detail::infoAt(f) = 0;
    AETHER_NO_UNROLL()
    for (std::size_t j = 0; j < N; ++j) {
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t m = i < j ? i : j;
            T acc = T(0);
            AETHER_NO_UNROLL()
            for (std::size_t k = 0; k < m; ++k) {
                acc += detail::elemAt<N>(f.a, i, k) * detail::elemAt<N>(f.a, k, j);
            }
            detail::elemAt<N>(f.a, i, j) -= acc;
        }
        std::size_t p = j;
        T big = math::abs(detail::elemAt<N>(f.a, j, j));
        AETHER_NO_UNROLL()
        for (std::size_t i = j + 1; i < N; ++i) {
            const T m = math::abs(detail::elemAt<N>(f.a, i, j));
            if (m > big) {
                big = m;
                p = i;
            }
        }
        detail::elemAt<1>(f.ints, j, 0) = static_cast<std::int32_t>(p);
        if (detail::elemAt<N>(f.a, p, j) != T(0)) {
            if (p != j) {
                AETHER_NO_UNROLL()
                for (std::size_t c = 0; c < N; ++c) {
                    const T t = detail::elemAt<N>(f.a, j, c);
                    detail::elemAt<N>(f.a, j, c) = detail::elemAt<N>(f.a, p, c);
                    detail::elemAt<N>(f.a, p, c) = t;
                }
            }
            const T r = T(1) / detail::elemAt<N>(f.a, j, j);
            AETHER_NO_UNROLL()
            for (std::size_t i = j + 1; i < N; ++i) {
                detail::elemAt<N>(f.a, i, j) *= r;
            }
        } else if (info(f) == 0) {
            detail::infoAt(f) = static_cast<std::int32_t>(j + 1);
        }
    }
}

/**
 * @brief Factor `a` as `P A = L U` into `f`, in place: the factor is built where it
 *        lives, never returned or copied by value.
 *
 * @tparam N  Dimension.
 * @param f   The factorisation, overwritten.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class T, class FA, class FP, class A>
    requires(detail::operand<A> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void lu(Lu<T, N, FA, FP>& f, const A& a)
{
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        AETHER_NO_UNROLL()
        for (std::size_t j = 0; j < N; ++j) {
            detail::elemAt<N>(f.a, i, j) = detail::elemAt<N>(a, i, j);
        }
    }
    luInPlace<N>(f);
}

/**
 * @brief Factor `a` as `P A = L U`, returned by value.
 *
 * @tparam N  Dimension.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class A>
    requires detail::operand<A>
AETHER_DEVICEHOST() Lu<detail::value_t<A>, N> lu(const A& a)
{
    Lu<detail::value_t<A>, N> f;
    lu<N>(f, a);
    return f;
}

namespace detail {

/** @brief One right-hand-side column of `luSolve`, in place: the row exchanges, `L y = P b`, `U x = y`. */
template<class T, std::size_t N, class FA, class FP>
AETHER_DEVICEHOST() void luSolveColumn(const Lu<T, N, FA, FP>& f, T* x)
{
    AETHER_NO_UNROLL()
    for (std::size_t k = 0; k < N; ++k) {
        const std::size_t p = static_cast<std::size_t>(detail::elemAt<1>(f.ints, k, 0));
        if (p != k && p < N) {
            const T t = x[k];
            x[k] = x[p];
            x[p] = t;
        }
    }
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        T s = x[i];
        AETHER_NO_UNROLL()
        for (std::size_t j = 0; j < i; ++j) {
            s -= detail::elemAt<N>(f.a, i, j) * x[j];
        }
        x[i] = s;
    }
    AETHER_NO_UNROLL()
    for (std::size_t r = 0; r < N; ++r) {
        const std::size_t i = N - 1 - r;
        T s = x[i];
        AETHER_NO_UNROLL()
        for (std::size_t j = i + 1; j < N; ++j) {
            s -= detail::elemAt<N>(f.a, i, j) * x[j];
        }
        x[i] = s / detail::elemAt<N>(f.a, i, i);
    }
}

/** @brief One right-hand-side column of `luSolveT`, in place: `U^T y = b`, `L^T z = y`, the row exchanges undone. */
template<class T, std::size_t N, class FA, class FP>
AETHER_DEVICEHOST() void luSolveTColumn(const Lu<T, N, FA, FP>& f, T* x)
{
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        T s = x[i];
        AETHER_NO_UNROLL()
        for (std::size_t j = 0; j < i; ++j) {
            s -= detail::elemAt<N>(f.a, j, i) * x[j];
        }
        x[i] = s / detail::elemAt<N>(f.a, i, i);
    }
    AETHER_NO_UNROLL()
    for (std::size_t r = 0; r < N; ++r) {
        const std::size_t i = N - 1 - r;
        T s = x[i];
        AETHER_NO_UNROLL()
        for (std::size_t j = i + 1; j < N; ++j) {
            s -= detail::elemAt<N>(f.a, j, i) * x[j];
        }
        x[i] = s;
    }
    AETHER_NO_UNROLL()
    for (std::size_t r = 0; r < N; ++r) {
        const std::size_t k = N - 1 - r;
        const std::size_t p = static_cast<std::size_t>(detail::elemAt<1>(f.ints, k, 0));
        if (p != k && p < N) {
            const T t = x[k];
            x[k] = x[p];
            x[p] = t;
        }
    }
}

/**
 * @brief Solve the `K` columns of `b` against `A` (`A^T` when `Transposed`), writing `x`:
 *        all zeros when `f` failed. `b` and `x` may be the same operand.
 */
template<std::size_t K, bool Transposed, class T, std::size_t N, class FA, class FP, class B, class X>
AETHER_DEVICEHOST() void solveColumns(const Lu<T, N, FA, FP>& f, const B& b, X&& x)
{
    if (info(f) == 0) {
        AETHER_NO_UNROLL()
        for (std::size_t c = 0; c < K; ++c) {
            T col[N];
            AETHER_NO_UNROLL()
            for (std::size_t i = 0; i < N; ++i) {
                col[i] = elemAt<K>(b, i, c);
            }
            if constexpr (Transposed) {
                luSolveTColumn(f, col);
            } else {
                luSolveColumn(f, col);
            }
            AETHER_NO_UNROLL()
            for (std::size_t i = 0; i < N; ++i) {
                elemAt<K>(x, i, c) = col[i];
            }
        }
    } else {
        AETHER_NO_UNROLL()
        for (std::size_t c = 0; c < K; ++c) {
            AETHER_NO_UNROLL()
            for (std::size_t i = 0; i < N; ++i) {
                elemAt<K>(x, i, c) = T(0);
            }
        }
    }
}

} // namespace detail

/**
 * @brief Solve `A X = B`: apply the row exchanges, `L Y = P B`, `U X = Y`.
 *        All zeros when the factorisation failed.
 *
 * @tparam K  Number of right-hand sides (1 for a vector).
 * @param f   Factorisation of `A`.
 * @param b   `N x K`, row-major.
 * @param x   `N x K`, row-major. May be `b` (in-place).
 */
template<std::size_t K = 1, class T, std::size_t N, class FA, class FP, class B, class X>
    requires(detail::operand<B> && detail::operand<X>)
AETHER_DEVICEHOST() void luSolve(const Lu<T, N, FA, FP>& f, const B& b, X&& x)
{
    detail::solveColumns<K, false>(f, b, x);
}

/**
 * @brief Solve `A^T X = B` from the same factor: `U^T Y = B`, `L^T Z = Y`,
 *        then the row exchanges undone. All zeros when the factorisation
 *        failed.
 *
 * @tparam K  Number of right-hand sides.
 * @param f   Factorisation of `A`.
 * @param b   `N x K`, row-major.
 * @param x   `N x K`, row-major. May be `b` (in-place).
 */
template<std::size_t K = 1, class T, std::size_t N, class FA, class FP, class B, class X>
    requires(detail::operand<B> && detail::operand<X>)
AETHER_DEVICEHOST() void luSolveT(const Lu<T, N, FA, FP>& f, const B& b, X&& x)
{
    detail::solveColumns<K, true>(f, b, x);
}

/** @brief `det(A)` from its factor: the product of `U`'s diagonal, one sign flip per row exchange. 0 when the factorisation failed. */
template<class T, std::size_t N, class FA, class FP>
AETHER_DEVICEHOST() T luDet(const Lu<T, N, FA, FP>& f)
{
    T d = T(0);
    if (info(f) == 0) {
        d = T(1);
        AETHER_NO_UNROLL()
        for (std::size_t k = 0; k < N; ++k) {
            d *= detail::elemAt<N>(f.a, k, k);
            if (static_cast<std::size_t>(detail::elemAt<1>(f.ints, k, 0)) != k) {
                d = -d;
            }
        }
    }
    return d;
}

/**
 * @brief `A^{-1}` from its factor into `out` (`N x N`), one unit column at a
 *        time: no `N x N` identity is built. All zeros when the factorisation
 *        failed.
 */
template<class T, std::size_t N, class FA, class FP, class X>
    requires detail::operand<X>
AETHER_DEVICEHOST() void luInverse(const Lu<T, N, FA, FP>& f, X&& out)
{
    AETHER_NO_UNROLL()
    for (std::size_t c = 0; c < N; ++c) {
        T col[N];
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < N; ++i) {
            col[i] = (i == c) ? T(1) : T(0);
        }
        if (info(f) == 0) {
            detail::luSolveColumn(f, col);
        } else {
            detail::zeroFill(col, N);
        }
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < N; ++i) {
            detail::elemAt<N>(out, i, c) = col[i];
        }
    }
}

/**
 * @brief Solve `A x = b` (`K` right-hand sides). Returns `info`; `x` is zero when it is not.
 *
 * @tparam N  Dimension.
 * @tparam K  Number of right-hand sides.
 */
template<std::size_t N, std::size_t K = 1, class A, class B, class X>
    requires(detail::operand<A> && detail::operand<B> && detail::operand<X>)
AETHER_DEVICEHOST() std::int32_t solve(const A& a, const B& b, X&& x)
{
    const auto f = lu<N>(a);
    luSolve<K>(f, b, x);
    return info(f);
}

/** @brief `A^{-1}` into `ainv` (`N x N`). Returns `info`; `ainv` is zero when it is not. */
template<std::size_t N, class A, class X>
    requires(detail::operand<A> && detail::operand<X>)
AETHER_DEVICEHOST() std::int32_t inv(const A& a, X&& ainv)
{
    const auto f = lu<N>(a);
    luInverse(f, ainv);
    return info(f);
}

/** @brief `det(A)`; 0 for a singular matrix. */
template<std::size_t N, class A>
    requires detail::operand<A>
AETHER_DEVICEHOST() detail::value_t<A> det(const A& a)
{
    return luDet(lu<N>(a));
}

} // namespace linalg
} // namespace aether
