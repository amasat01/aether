// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file linalg.h
 * @brief The traced `aether::linalg`: factorisations, solves and the
 * determinant, with the spelling of the library's own calls.
 *
 * A factor is a value of the IR of the matrix's shape, its status read by
 * `info(f)`; its storage parameters are the library's and are not read. `lu`,
 * `cholesky` and `eigh` return it, `eigh` with its `w` and `v` read by
 * element; `luSolve`, `choSolve` and `choleskyFactor` fill an `Item` the caller
 * declared, as the library's do; `luDet` returns the determinant. Each call
 * records one operation the IR has for it.
 */

#include <cstddef>
#include <cstdint>

#include "aether/raise/item.h"
#include "aether/raise/real.h"

namespace aether::linalg {

/** @brief The LU factor of an `N x N` matrix and its status. */
template<class T, std::size_t N, class A = T[N * N], class P = std::int32_t[N + 1]>
class Lu;

/** @brief The traced LU factor of an `N x N` matrix of `Real`; its status is
 * read by `info`. */
template<std::size_t N>
class Lu<trace::Real, N> final : public trace::Var {
public:
    /** @brief A factor not yet made. */
    Lu()
        : Var(trace::kNone, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
    {
    }

    /** @brief The factor of the node `node`. */
    explicit Lu(rx_node node)
        : Var(node, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
        , info_(trace::Int32(trace::makeOp("lu_info", { node })))
    {
    }

private:
    template<std::size_t M>
    friend trace::Int32 info(const Lu<trace::Real, M>& f);

    trace::Int32 info_;
};

/** @brief The status of the LU factorisation `f`, as the library's. */
template<std::size_t N>
trace::Int32 info(const Lu<trace::Real, N>& f)
{
    return f.info_;
}

/**
 * @brief The lower triangle `l` of a Cholesky factor, as the library's
 * triangular solves take it: it names the factor it is read from, so it is
 * valid while that factor is.
 */
class LowerTriangle {
public:
    /** @brief The triangle of `factor`. */
    explicit LowerTriangle(const trace::Var* factor)
        : factor_(factor)
    {
    }

    /** @brief The node of the factor the triangle is read from. */
    rx_node node() const { return factor_->node(); }

private:
    const trace::Var* factor_;
};

/** @brief The Cholesky factor of an `N x N` matrix and its status. */
template<class T, std::size_t N, class L = T[N * N], class I = std::int32_t[1]>
class Cholesky;

/** @brief The traced Cholesky factor of an `N x N` matrix of `Real`, with its
 * lower triangle in `l`. */
template<std::size_t N>
class Cholesky<trace::Real, N> final : public trace::Var {
public:
    /** @brief A factor not yet made. */
    Cholesky()
        : Var(trace::kNone, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
        , l(this)
    {
    }

    /** @brief The factor of the node `node`. */
    explicit Cholesky(rx_node node)
        : Var(node, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
        , l(this)
        , info_(trace::Int32(trace::makeOp("chol_info", { node })))
    {
    }

    /** @brief A copy: its triangle is read from the copy. */
    Cholesky(const Cholesky& other)
        : Var(other)
        , l(this)
        , info_(other.info_)
    {
    }

    /** @brief The factor and status of `other`; the triangle stays this
     * factor's. */
    Cholesky& operator=(const Cholesky& other)
    {
        Var::operator=(other);
        info_ = other.info_;
        return *this;
    }

    /** @brief The lower triangle, `N x N`, upper part zero. */
    LowerTriangle l;

private:
    template<std::size_t M>
    friend trace::Int32 info(const Cholesky<trace::Real, M>& f);

    trace::Int32 info_;
};

/** @brief The status of the Cholesky factorisation `f`, as the library's. */
template<std::size_t N>
trace::Int32 info(const Cholesky<trace::Real, N>& f)
{
    return f.info_;
}

/**
 * @brief The eigenvalues or the eigenvectors of an `Eigh`, read by element as
 * the library's arrays are: `w[k]` is eigenvalue `k`, `v[i * N + j]` is row `i`
 * of eigenvector column `j`.
 */
template<std::size_t... Es>
class Elements final {
public:
    Elements() = default;

    /** @brief The elements of the node `node`, which has the shape `Es...`. */
    explicit Elements(rx_node node)
        : items_(node)
    {
    }

    /** @brief Element `k`, counted in row-major order. */
    trace::Real operator[](std::size_t k) const
    {
        if constexpr (sizeof...(Es) == 1) {
            return items_(k);
        } else {
            constexpr std::size_t columns = (Es, ...);
            return items_(k / columns, k % columns);
        }
    }

private:
    Item<trace::Real, Es...> items_;
};

/** @brief The eigendecomposition of a symmetric `N x N` matrix. */
template<class T, std::size_t N, class W = T[N], class V = T[N * N], class I = std::int32_t[1]>
class Eigh;

/** @brief The traced eigendecomposition of a symmetric `N x N` matrix of
 * `Real`: eigenvalues `w`, eigenvectors `v`. */
template<std::size_t N>
class Eigh<trace::Real, N> final : public trace::Var {
public:
    /** @brief A decomposition not yet made. */
    Eigh()
        : Var(trace::kNone, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
    {
    }

    /** @brief The decomposition of the node `node`. */
    explicit Eigh(rx_node node)
        : Var(node, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
        , w(trace::makeOp("eigh_w", { node }))
        , v(trace::makeOp("eigh_v", { node }))
        , info_(trace::Int32(trace::makeOp("eigh_info", { node })))
    {
    }

    /** @brief The eigenvalues, ascending. */
    Elements<N> w;
    /** @brief The eigenvectors as columns, row-major. */
    Elements<N, N> v;

private:
    template<std::size_t M>
    friend trace::Int32 info(const Eigh<trace::Real, M>& f);

    trace::Int32 info_;
};

/** @brief The status bits of the eigendecomposition `f`, as the library's. */
template<std::size_t N>
trace::Int32 info(const Eigh<trace::Real, N>& f)
{
    return f.info_;
}

/** @brief `P A = L U` of the `N x N` matrix `a`. */
template<std::size_t N, class A>
Lu<trace::Real, N> lu(const A& a)
{
    return Lu<trace::Real, N>(trace::makeOp("lu", { a.node() }));
}

/** @brief `A x = b` from the LU factor `f`, written into `x`: `b` is a vector
 * or an `N x K` matrix. */
template<std::size_t K = 1, class T, std::size_t N, class B, class X>
void luSolve(const Lu<T, N>& f, const B& b, X&& x)
{
    x.rebind(trace::makeOp("lu_solve", { f.node(), b.node() }));
}

/** @brief `A^T x = b` from the LU factor `f`, written into `x`. */
template<std::size_t K = 1, class T, std::size_t N, class B, class X>
void luSolveT(const Lu<T, N>& f, const B& b, X&& x)
{
    x.rebind(trace::makeOp("lu_solve_t", { f.node(), b.node() }));
}

/** @brief The determinant from the LU factor `f`. */
template<class T, std::size_t N>
trace::Real luDet(const Lu<T, N>& f)
{
    return trace::Real(trace::makeOp("lu_det", { f.node() }));
}

/** @brief The eigendecomposition of the symmetric part of the `N x N` matrix
 * `a`. */
template<std::size_t N, class A>
Eigh<trace::Real, N> eigh(const A& a)
{
    return Eigh<trace::Real, N>(trace::makeOp("eigh", { a.node() }));
}

/** @brief The Cholesky factor of the symmetric part of the `N x N` matrix
 * `a`. */
template<std::size_t N, class A>
Cholesky<trace::Real, N> cholesky(const A& a)
{
    return Cholesky<trace::Real, N>(trace::makeOp("chol", { a.node() }));
}

/** @brief The factor of `l l^T`, taken from the lower triangle `l` of a matrix
 * the caller built, written into `f`. */
template<std::size_t N, class T, class A>
void choleskyFrom(Cholesky<T, N>& f, const A& l)
{
    f = Cholesky<trace::Real, N>(trace::makeOp("chol_from", { l.node() }));
}

/** @brief `A x = b` from the Cholesky factor `f`, written into `x`. */
template<std::size_t K = 1, class T, std::size_t N, class B, class X>
void choSolve(const Cholesky<T, N>& f, const B& b, X&& x)
{
    x.rebind(trace::makeOp("cho_solve", { f.node(), b.node() }));
}

/** @brief `L x = b` for the lower triangle `l` of a Cholesky factor, written
 * into `x`. */
template<std::size_t N, std::size_t K = 1, class B, class X>
void triLower(const LowerTriangle& l, const B& b, X&& x)
{
    x.rebind(trace::makeOp("tri_lower", { l.node(), b.node() }));
}

/** @brief `L^T x = b` for the lower triangle `l` of a Cholesky factor, written
 * into `x`. */
template<std::size_t N, std::size_t K = 1, class B, class X>
void triUpperT(const LowerTriangle& l, const B& b, X&& x)
{
    x.rebind(trace::makeOp("tri_upper_t", { l.node(), b.node() }));
}

/** @brief The lower triangle of the Cholesky factor `f`, written into `out`. */
template<class T, std::size_t N, class X>
void choleskyFactor(const Cholesky<T, N>& f, X&& out)
{
    out.rebind(trace::makeOp("chol_factor", { f.node() }));
}

} // namespace aether::linalg
