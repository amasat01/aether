// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Cholesky.h
 * @brief `aether::linalg::Cholesky`: `S = L L^T` of the symmetrised input,
 *        and the solve against it.
 *
 * The factorisation reads `S = (A + A^T) / 2`, so a non-symmetric `A` gives
 * the factor of its symmetric part, bit for bit what `cholesky` returns for
 * that symmetric part. A column whose pivot is not positive (`!(d > 0)`, so a
 * NaN fails too) stops the factorisation: `info(f)` is that column, 1-based as
 * LAPACK `potrf` numbers it, the columns before it are complete and the rest
 * of `l` is zero. `choleskyFrom` wraps a factor the caller built.
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aether/linalg/Triangular.h"
#include "aether/linalg/detail/Common.h"
#include "aether/math/math.h"

namespace aether {
namespace linalg {

/**
 * @brief Result of `cholesky`: the lower factor (upper part zero) and its status, in the storage `L` and `I`: arrays by
 *        default (the factor in the thread), or a sample's held slices (an item, or the proxy of a view at the sample) that
 *        the routines read and write in place.
 */
template<class T, std::size_t N, class L = detail::array_t<T, N * N>, class I = detail::array_t<std::int32_t, 1>>
struct Cholesky {
    /** @brief The elements of the INT32 part `ints`. */
    static constexpr std::size_t ints_count = 1;
    L l;     ///< Lower factor, row-major; partial when `info(f) > 0`.
    I ints;  ///< `info(f)`: 0 on success; `k > 0` when column `k` (1-based) was not positive.
};

namespace detail {

/**
 * @brief The columns of the lower factor of the symmetric part of `a`, written to the lower entries of `f.l`, and the status.
 *        Entries above the diagonal and those of the columns from a failed one on are not written. `a` may be `f.l` itself:
 *        column `j` writes its own lower entries only after reading them and the upper entries they pair with.
 */
template<std::size_t N, class T, class FL, class FI, class A>
AETHER_DEVICEHOST() AETHER_FORCEINLINE() void choleskyColumns(Cholesky<T, N, FL, FI>& f, const A& a)
{
    static_assert(supported_v<T, N>, "aether::linalg: T must be float or double and 1 <= N <= 32");
    infoAt(f) = 0;
    AETHER_NO_UNROLL()
    for (std::size_t j = 0; j < N; ++j) {
        if (info(f) == 0) {
            T d = symAt<N>(a, j, j);
            AETHER_NO_UNROLL()
            for (std::size_t k = 0; k < j; ++k) {
                d -= elemAt<N>(f.l, j, k) * elemAt<N>(f.l, j, k);
            }
            if (d > T(0)) {
                const T ljj = math::sqrt(d);
                elemAt<N>(f.l, j, j) = ljj;
                AETHER_NO_UNROLL()
                for (std::size_t i = j + 1; i < N; ++i) {
                    T s = symAt<N>(a, i, j);
                    AETHER_NO_UNROLL()
                    for (std::size_t k = 0; k < j; ++k) {
                        s -= elemAt<N>(f.l, i, k) * elemAt<N>(f.l, j, k);
                    }
                    elemAt<N>(f.l, i, j) = s / ljj;
                }
            } else {
                infoAt(f) = static_cast<std::int32_t>(j + 1);
            }
        }
    }
}

} // namespace detail

/**
 * @brief Factor the symmetric part of the matrix `f.l` already holds as `L L^T`, in place: `f.l` becomes the lower factor
 *        (upper part zero) and the status is written to `f.ints`. The matrix is where the caller wrote it, so a producer of
 *        the matrix may fill `f.l` itself and never make a copy of it. Its symmetric part is `0.5 l[i][j] + 0.5 l[j][i]`,
 *        both read before either is overwritten: column `j` writes its own lower entries only after reading them and the
 *        upper entries they pair with, which only the final pass overwrites.
 *
 * @tparam N  Dimension.
 * @param f   The factorisation: `f.l` holds `N x N`, row-major, on entry.
 */
template<std::size_t N, class T, class FL, class FI>
AETHER_DEVICEHOST() void choleskyInPlace(Cholesky<T, N, FL, FI>& f)
{
    detail::choleskyColumns<N>(f, f.l);
    // the upper part is zero, and so is every column from the failed one on
    const std::size_t failed = info(f) == 0 ? N : static_cast<std::size_t>(info(f) - 1);
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (j > i || j >= failed) {
                detail::elemAt<N>(f.l, i, j) = T(0);
            }
        }
    }
}

/**
 * @brief Factor the symmetric part of `a` as `L L^T` into `f`, in place: the factor
 *        is built where it lives, never returned or copied by value.
 *        `a` is read where it lies, with no copy. A call whose `a` is `f.l` itself (its
 *        first element has the same address) is `choleskyInPlace(f)`.
 *        An operand whose elements are only values (an expression, a read-only view that
 *        loads through the data cache) is not compared: it must not read the storage of
 *        `f`; a matrix that is already there is `choleskyInPlace`'s.
 *
 * @tparam N  Dimension.
 * @param f   The factorisation, overwritten.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class T, class FL, class FI, class A>
    requires(detail::operand<A> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void cholesky(Cholesky<T, N, FL, FI>& f, const A& a)
{
    if constexpr (std::is_lvalue_reference_v<decltype(detail::elemAt<N>(a, 0, 0))>
        && std::is_lvalue_reference_v<decltype(detail::elemAt<N>(f.l, 0, 0))>) {
        if (&detail::elemAt<N>(a, 0, 0) == &detail::elemAt<N>(f.l, 0, 0)) {
            choleskyInPlace<N>(f);
            return;
        }
    }
    // the factor is zeroed before `a` is read, so the two must not share storage from here on
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            detail::elemAt<N>(f.l, i, j) = T(0);
        }
    }
    detail::choleskyColumns<N>(f, a);
}

/**
 * @brief Factor the symmetric part of `a` as `L L^T`, returned by value.
 *
 * @tparam N  Dimension.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class A>
    requires detail::operand<A>
AETHER_DEVICEHOST() Cholesky<detail::value_t<A>, N> cholesky(const A& a)
{
    Cholesky<detail::value_t<A>, N> f;
    cholesky<N>(f, a);
    return f;
}

/**
 * @brief The factorisation of a lower triangular `l` taken as the factor itself
 *        (`S = L L^T`), into `f`: its factor is the lower triangle of `l`, the part above
 *        the diagonal is never read.
 *
 * The status is read from the diagonal alone: `info(f)` is the first column (1-based)
 * whose entry is not positive and finite (`!(d > 0)`, so zero, negative and NaN
 * fail, and so does infinity). A failed factor is all zeros, so every solve against
 * it returns zeros. The entries below the diagonal are not checked.
 *
 * @tparam N  Dimension.
 * @param f   The factorisation, overwritten.
 * @param l   `N x N`, row-major.
 */
template<std::size_t N, class T, class FL, class FI, class A>
    requires(detail::operand<A> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void choleskyFrom(Cholesky<T, N, FL, FI>& f, const A& l)
{
    static_assert(detail::supported_v<T, N>, "aether::linalg: T must be float or double and 1 <= N <= 32");
    detail::infoAt(f) = 0;
    AETHER_NO_UNROLL()
    for (std::size_t j = 0; j < N; ++j) {
        const T d = detail::elemAt<N>(l, j, j);
        if (info(f) == 0 && !(d > T(0) && math::isfinite(d))) {
            detail::infoAt(f) = static_cast<std::int32_t>(j + 1);
        }
    }
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            detail::elemAt<N>(f.l, i, j) = (info(f) == 0 && j <= i) ? detail::elemAt<N>(l, i, j) : T(0);
        }
    }
}

/**
 * @brief The factor as a user-visible matrix: the lower factor of `f`, or all zeros when the
 *        factorisation failed.
 *
 * @param f    Factorisation.
 * @param out  `N x N`, row-major.
 */
template<class T, std::size_t N, class FL, class FI, class X>
    requires detail::operand<X>
AETHER_DEVICEHOST() void choleskyFactor(const Cholesky<T, N, FL, FI>& f, X&& out)
{
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            detail::elemAt<N>(out, i, j) = (info(f) == 0) ? detail::elemAt<N>(f.l, i, j) : T(0);
        }
    }
}

/**
 * @brief Solve `S X = B` from the factor: `L Y = B`, then `L^T X = Y`. All
 *        zeros when the factorisation failed.
 *
 * @tparam K  Number of right-hand sides (1 for a vector).
 * @param f   Factorisation of `S`.
 * @param b   `N x K`, row-major.
 * @param x   `N x K`, row-major. May be `b` (in-place).
 */
template<std::size_t K = 1, class T, std::size_t N, class FL, class FI, class B, class X>
    requires(detail::operand<B> && detail::operand<X>)
AETHER_DEVICEHOST() void choSolve(const Cholesky<T, N, FL, FI>& f, const B& b, X&& x)
{
    if (info(f) == 0) {
        detail::triColumns<N, K, true, true>(f.l, b, x);
    } else {
        AETHER_NO_UNROLL()
        for (std::size_t c = 0; c < K; ++c) {
            for (std::size_t i = 0; i < N; ++i) {
                detail::elemAt<K>(x, i, c) = T(0);
            }
        }
    }
}

} // namespace linalg
} // namespace aether
