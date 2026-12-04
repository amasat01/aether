// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file linalg.h
 * @brief The traced `aether::linalg`: factorisations, solves and the
 * determinant, with the spelling of the library's own calls.
 *
 * A factor is a value of the IR of the matrix's shape. `lu` and `cholesky`
 * return it; `luSolve`, `choSolve` and `choleskyFactor` fill an
 * `Item` the caller declared, as the library's do; `luDet` returns the
 * determinant. Each call records one operation the IR has for it.
 */

#include <cstddef>

#include "aether/raise/item.h"
#include "aether/raise/real.h"

namespace aether::linalg {

/** @brief The LU factor of an `N x N` matrix and its status. */
template<class T, std::size_t N>
class Lu;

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
    {
    }
};

/** @brief The Cholesky factor of an `N x N` matrix and its status. */
template<class T, std::size_t N>
class Cholesky;

template<std::size_t N>
class Cholesky<trace::Real, N> final : public trace::Var {
public:
    /** @brief A factor not yet made. */
    Cholesky()
        : Var(trace::kNone, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
    {
    }

    /** @brief The factor of the node `node`. */
    explicit Cholesky(rx_node node)
        : Var(node, "f64",
              { static_cast<std::int64_t>(N), static_cast<std::int64_t>(N) })
    {
    }
};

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

/** @brief The determinant from the LU factor `f`. */
template<class T, std::size_t N>
trace::Real luDet(const Lu<T, N>& f)
{
    return trace::Real(trace::makeOp("lu_det", { f.node() }));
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

/** @brief The lower triangle of the Cholesky factor `f`, written into `out`. */
template<class T, std::size_t N, class X>
void choleskyFactor(const Cholesky<T, N>& f, X&& out)
{
    out.rebind(trace::makeOp("chol_factor", { f.node() }));
}

} // namespace aether::linalg
