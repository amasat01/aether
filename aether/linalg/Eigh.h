// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Eigh.h
 * @brief `aether::linalg::Eigh`: eigenvalues and eigenvectors of the
 *        symmetrised input by cyclic Jacobi.
 *
 * The input is `S = (A + A^T) / 2`. Rotations run in a fixed order
 * (`p < q`, ascending) for a fixed number of sweeps (`eighSweeps`), each
 * rotation skipped when `|s_pq| <= eps * sqrt(|s_pp s_qq|)`; there is no
 * early exit, so the control flow does not depend on the data (`eighValues` alone stops after a
 * sweep that rotated nothing, which changes no bit). The
 * eigenvalues come back ascending and every eigenvector (a column of `v`) is
 * signed so its largest-magnitude component, the first of equals, is positive.
 *
 * `info(r)` is a bit mask: bit 1 the off-diagonal part is still above
 * `N * eps * ||S||_F` after the sweeps (or a NaN got in), bit 2 two
 * neighbouring eigenvalues are within `N * eps * ||S||_F` of each other, so
 * their eigenvectors are not determined. The values are returned either way.
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aether/linalg/detail/Common.h"
#include "aether/math/math.h"

namespace aether {
namespace linalg {

/** @brief Jacobi sweeps run for dimension `n`: 2, 6, 8, 12, 15 up to 2, 4, 8, 16, 32. */
AETHER_DEVICEHOST() constexpr std::size_t eighSweeps(std::size_t n)
{
    return n <= 2 ? 2 : n <= 4 ? 6 : n <= 8 ? 8 : n <= 16 ? 12 : 15;
}

/**
 * @brief Result of `eigh`: ascending eigenvalues, eigenvectors as columns, status bits, in the storage `W`, `V` and `I`:
 *        arrays by default (the result in the thread), or a sample's held slices (an item, or the proxy of a view at the
 *        sample) that the routines write in place.
 */
template<class T, std::size_t N, class W = detail::array_t<T, N>, class V = detail::array_t<T, N * N>,
         class I = detail::array_t<std::int32_t, 1>>
struct Eigh {
    /** @brief The elements of the INT32 part `ints`. */
    static constexpr std::size_t ints_count = 1;
    W w;     ///< Eigenvalues, ascending.
    V v;     ///< Row-major; column `j` is the eigenvector of eigenvalue `j`.
    I ints;  ///< `info(r)`: bit 1 not converged; bit 2 neighbouring eigenvalues too close.
};

/** @brief Result of `eighValues`: the eigenvalues and status bits of `Eigh`, without the eigenvectors, stored as `Eigh`'s. */
template<class T, std::size_t N, class W = detail::array_t<T, N>, class I = detail::array_t<std::int32_t, 1>>
struct EighValues {
    /** @brief The elements of the INT32 part `ints`. */
    static constexpr std::size_t ints_count = 1;
    W w;     ///< Eigenvalues, ascending.
    I ints;  ///< `info(r)`, as `Eigh`'s.
};

namespace detail {

/**
 * @brief The Jacobi run behind `eigh` (`WithV`) and `eighValues` (eigenvalues and `info`, `v` unused): `w`, `v` and the
 *        `N x N` work part `s` are operands, written in place; `info` is the status element.
 */
template<bool WithV, std::size_t N, class T, class Wp, class Vp, class Sp, class A>
AETHER_DEVICEHOST() void eighRun(Wp&& w, [[maybe_unused]] Vp&& v, std::int32_t& info, Sp&& s, const A& a)
{
    static_assert(supported_v<T, N>, "aether::linalg: T must be float or double and 1 <= N <= 32");
    info = 0;
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < N; ++i) {
        elemAt<1>(w, i, 0) = T(0);
    }
    if constexpr (WithV) {
        AETHER_NO_UNROLL()
        for (std::size_t k = 0; k < N * N; ++k) {
            elemAt<N>(v, k / N, k % N) = T(0);
        }
    }
    if constexpr (N == 1) {
        elemAt<1>(w, 0, 0) = elemAt<1>(a, 0, 0);
        if constexpr (WithV) {
            elemAt<1>(v, 0, 0) = T(1);
        }
    } else {
        constexpr T eps = detail::epsilon_v<T>;
        T fro2 = T(0);
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < N; ++i) {
            AETHER_NO_UNROLL()
            for (std::size_t j = 0; j < N; ++j) {
                elemAt<N>(s, i, j) = (j >= i) ? detail::symAt<N>(a, i, j) : elemAt<N>(s, j, i);
                fro2 += elemAt<N>(s, i, j) * elemAt<N>(s, i, j);
            }
            if constexpr (WithV) {
                elemAt<N>(v, i, i) = T(1);
            }
        }
        constexpr std::size_t sweeps = eighSweeps(N);
        AETHER_NO_UNROLL()
        for (std::size_t sweep = 0; sweep < sweeps; ++sweep) {
            bool rotated = false;
            AETHER_NO_UNROLL()
            for (std::size_t p = 0; p + 1 < N; ++p) {
                // the inner marker keeps the rotation's registers from multiplying with an unrolled q loop; removing it measured 18 percent slower
                // on one device row
                AETHER_NO_UNROLL()
                for (std::size_t q = p + 1; q < N; ++q) {
                    const T app = elemAt<N>(s, p, p);
                    const T aqq = elemAt<N>(s, q, q);
                    const T apq = elemAt<N>(s, p, q);
                    if (!(math::abs(apq) <= eps * math::sqrt(math::abs(app * aqq)))) {
                        const T theta = (aqq - app) / (T(2) * apq);
                        const T sg = theta < T(0) ? T(-1) : T(1);
                        const T t = sg / (math::abs(theta) + math::sqrt(theta * theta + T(1)));
                        const T c = T(1) / math::sqrt(t * t + T(1));
                        const T sn = t * c;
                        rotated = true;
                        elemAt<N>(s, p, p) = app - t * apq;
                        elemAt<N>(s, q, q) = aqq + t * apq;
                        elemAt<N>(s, p, q) = T(0);
                        elemAt<N>(s, q, p) = T(0);
                        AETHER_NO_UNROLL()
                        for (std::size_t k = 0; k < N; ++k) {
                            if (k != p && k != q) {
                                const T akp = elemAt<N>(s, k, p);
                                const T akq = elemAt<N>(s, k, q);
                                const T np = c * akp - sn * akq;
                                const T nq = sn * akp + c * akq;
                                elemAt<N>(s, k, p) = np;
                                elemAt<N>(s, p, k) = np;
                                elemAt<N>(s, k, q) = nq;
                                elemAt<N>(s, q, k) = nq;
                            }
                            if constexpr (WithV) {
                                const T vp = elemAt<N>(v, k, p);
                                const T vq = elemAt<N>(v, k, q);
                                elemAt<N>(v, k, p) = c * vp - sn * vq;
                                elemAt<N>(v, k, q) = sn * vp + c * vq;
                            }
                        }
                    }
                }
            }
            if constexpr (!WithV) {
                if (!rotated) {
                    break;  // a sweep that rotated nothing leaves `s` as it is: so would every later one
                }
            }
        }
        T off2 = T(0);
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < N; ++i) {
            elemAt<1>(w, i, 0) = elemAt<N>(s, i, i);
            AETHER_NO_UNROLL()
            for (std::size_t j = 0; j < N; ++j) {
                if (j != i) {
                    off2 += elemAt<N>(s, i, j) * elemAt<N>(s, i, j);
                }
            }
        }
        const T tol = static_cast<T>(N) * eps;
        if (!(off2 <= tol * tol * fro2)) {
            info |= 1;
        }
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i + 1 < N; ++i) {
            std::size_t m = i;
            AETHER_NO_UNROLL()
            for (std::size_t j = i + 1; j < N; ++j) {
                if (elemAt<1>(w, j, 0) < elemAt<1>(w, m, 0)) {
                    m = j;
                }
            }
            if (m != i) {
                const T tw = elemAt<1>(w, i, 0);
                elemAt<1>(w, i, 0) = elemAt<1>(w, m, 0);
                elemAt<1>(w, m, 0) = tw;
                if constexpr (WithV) {
                    AETHER_NO_UNROLL()
                    for (std::size_t k = 0; k < N; ++k) {
                        const T tv = elemAt<N>(v, k, i);
                        elemAt<N>(v, k, i) = elemAt<N>(v, k, m);
                        elemAt<N>(v, k, m) = tv;
                    }
                }
            }
        }
        if constexpr (WithV) {
            AETHER_NO_UNROLL()
            for (std::size_t j = 0; j < N; ++j) {
                std::size_t big = 0;
                AETHER_NO_UNROLL()
                for (std::size_t k = 1; k < N; ++k) {
                    if (math::abs(elemAt<N>(v, k, j)) > math::abs(elemAt<N>(v, big, j))) {
                        big = k;
                    }
                }
                if (elemAt<N>(v, big, j) < T(0)) {
                    AETHER_NO_UNROLL()
                    for (std::size_t k = 0; k < N; ++k) {
                        elemAt<N>(v, k, j) = -elemAt<N>(v, k, j);
                    }
                }
            }
        }
        const T gap = tol * math::sqrt(fro2);
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i + 1 < N; ++i) {
            if (!(elemAt<1>(w, i + 1, 0) - elemAt<1>(w, i, 0) > gap)) {
                info |= 2;
            }
        }
    }
}

} // namespace detail

/**
 * @brief Eigendecomposition `S = V diag(w) V^T` of the symmetric part of `a` into
 *        `r`, in place: the result is built where it lives, never returned or
 *        copied by value.
 *
 * @tparam N  Dimension.
 * @param r   The decomposition, overwritten.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class T, class FW, class FV, class FI, class A>
    requires(detail::operand<A> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void eigh(Eigh<T, N, FW, FV, FI>& r, const A& a)
{
    T s[N * N];
    detail::eighRun<true, N, T>(r.w, r.v, detail::infoAt(r), s, a);
}

/**
 * @brief `eigh` into `r` with the `N x N` work part `s` given (a sample's held slice), bit for bit the same.
 *
 * @tparam N  Dimension.
 * @param r   The decomposition, overwritten.
 * @param a   `N x N`, row-major.
 * @param s   `N x N` work part, overwritten.
 */
template<std::size_t N, class T, class FW, class FV, class FI, class A, class S>
    requires(detail::operand<A> && detail::operand<S> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void eigh(Eigh<T, N, FW, FV, FI>& r, const A& a, S&& s)
{
    detail::eighRun<true, N, T>(r.w, r.v, detail::infoAt(r), s, a);
}

/**
 * @brief The eigenvalues and `info` of `eigh`, bit for bit, without the eigenvectors: `V` is never
 *        accumulated, and the sweeps stop after one in which no rotation passed the skip test.
 *
 * @tparam N  Dimension.
 * @param r   Eigenvalues and status, overwritten.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class T, class FW, class FI, class A>
    requires(detail::operand<A> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void eighValues(EighValues<T, N, FW, FI>& r, const A& a)
{
    T s[N * N];
    detail::eighRun<false, N, T>(r.w, static_cast<T*>(nullptr), detail::infoAt(r), s, a);
}

/**
 * @brief `eighValues` into `r` with the `N x N` work part `s` given (a sample's held slice), bit for bit the same.
 *
 * @tparam N  Dimension.
 * @param r   Eigenvalues and status, overwritten.
 * @param a   `N x N`, row-major.
 * @param s   `N x N` work part, overwritten.
 */
template<std::size_t N, class T, class FW, class FI, class A, class S>
    requires(detail::operand<A> && detail::operand<S> && std::is_same_v<T, detail::value_t<A>>)
AETHER_DEVICEHOST() void eighValues(EighValues<T, N, FW, FI>& r, const A& a, S&& s)
{
    detail::eighRun<false, N, T>(r.w, static_cast<T*>(nullptr), detail::infoAt(r), s, a);
}

/**
 * @brief Eigendecomposition `S = V diag(w) V^T` of the symmetric part of `a`, returned by value.
 *
 * @tparam N  Dimension.
 * @param a   `N x N`, row-major.
 */
template<std::size_t N, class A>
    requires detail::operand<A>
AETHER_DEVICEHOST() Eigh<detail::value_t<A>, N> eigh(const A& a)
{
    Eigh<detail::value_t<A>, N> r;
    eigh<N>(r, a);
    return r;
}

} // namespace linalg
} // namespace aether
