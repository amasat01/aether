// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Rt.h
 * @brief `aether::rt`: rolled-loop twins of the static reductions and
 *        contractions, for one sample inside a kernel or a host loop.
 *
 * The static forms (`a[i].get().dot(b[i].get())`, `y[i] = M * v`) unroll every
 * element, so a long fold keeps about n values live: on sm_61 a 144-long dot
 * takes 32 registers and a 16x144 `M * v` spills. The twins walk the element
 * index in a loop kept rolled (`AETHER_NO_UNROLL()`) and read each element when
 * needed: 17 and 21 registers on the same shapes, no spill.
 *
 * Each twin returns the same bits as its static form: same functors, same
 * order (`acc = T(x0)`, then `acc = Op(T(x_k), acc)` for ascending `k`;
 * products `acc = a_k * b_k + acc`), same working carrier, one encode per
 * result. FMA contraction is left to the TU flags. The k = 1 step is peeled
 * and written as the static fold writes it, so a contracting compiler fuses
 * the same product: nvcc sm_61 fuses `a0*b0` over registers (`Item`, the fused
 * `=` caches) and `a1*b1` over views (`MatVecRowDot`, `+=`/`-=` `MatMatDot`);
 * each twin mirrors its own static path. This holds where the compiler
 * contracts per statement (nvcc). GCC -O3 with FMA may vectorise the static
 * fold and fuse differently, so compare on the host with `-ffp-contract=off`.
 *
 * Operands are the per-sample proxies `view[i]`. An `Item` is accepted as a
 * host convenience; on the device a runtime-indexed `Item` lives in local
 * memory, so pass the proxy. Shapes are static types (a mismatch is a compile
 * error). Outputs must not alias the operands. Unlike `eval/Runtime.h`, there
 * are no descriptors, launch or checks.
 */

#include <cstddef>
#include <type_traits>

#include "aether/dtype/WorkingType.h"
#include "aether/expr/Assign.h"
#include "aether/expr/Reduce.h"
#include "aether/macros.h"
#include "aether/math/math.h"

namespace aether {
namespace rt {
namespace detail {

using aether::detail::AssignOp;
using aether::detail::toWorkingValue;

template<class X>
using elem_t = std::remove_cv_t<typename std::remove_cvref_t<X>::element_type>;
template<class X>
using ext_t = typename std::remove_cvref_t<X>::element_extents;

/** @brief Element `ks...` of one sample: `x.at(ks...)` on a proxy, `x(ks...)` on an `Item`. */
template<class X, class... Ks>
AETHER_DEVICEHOST() AETHER_FORCEINLINE() constexpr decltype(auto) at(X&& x, Ks... ks)
{
    if constexpr (requires { x.at(ks...); }) {
        return x.at(ks...);
    } else {
        return x(ks...);
    }
}

/** @brief Component `k` (row-major flat position) of one sample of `a`, whatever its rank. */
template<class A, std::size_t... Axes>
AETHER_DEVICEHOST() AETHER_FORCEINLINE() constexpr decltype(auto) atFlat(
    const A& a, std::size_t k, std::index_sequence<Axes...>)
{
    using X = ext_t<A>;
    return at(a, ((k / aether::detail::staticNumel<X, Axes + 1>()) % X::static_extent(Axes))...);
}

/** @brief `acc = T(x0); acc = R(T(x_k), acc)`, k ascending over every component: `GenericReduce`'s order. */
template<class R, class T, class Out, class A>
AETHER_DEVICEHOST() constexpr Out reduce(const A& a)
{
    static_assert(ext_t<A>::Rank >= 1, "rt: a rank-0 operand has no components");
    constexpr std::size_t N = aether::detail::staticNumel<ext_t<A>>();
    constexpr auto axes = std::make_index_sequence<ext_t<A>::Rank>{};
    Out acc = T{}(toWorkingValue(atFlat(a, std::size_t{ 0 }, axes)));
    if constexpr (N > 1) {
        acc = R{}(T{}(toWorkingValue(atFlat(a, std::size_t{ 1 }, axes))), acc);
    }
    AETHER_NO_UNROLL()
    for (std::size_t k = 2; k < N; ++k) {
        acc = R{}(T{}(toWorkingValue(atFlat(a, k, axes))), acc);
    }
    return acc;
}

template<class A>
AETHER_DEVICEHOST() constexpr working_type_t<elem_t<A>> squaredNormW(const A& a)
{
    using W = working_type_t<elem_t<A>>;
    return reduce<aether::detail::SumOp<W>, aether::detail::SquareOp<W>, W>(a);
}

/** @brief What `at` gives for one element of `X` read by a cursor of `Mode` (a vector's element, or a matrix's). */
template<class X, int Mode>
struct SlotOf {
    using type = decltype(at(std::declval<X&>(), std::size_t{ }));
};
template<class X>
struct SlotOf<X, 1> {
    using type = decltype(at(std::declval<X&>(), std::size_t{ }, std::size_t{ }));
};
template<class X>
struct SlotOf<X, 2> : SlotOf<X, 1> { };

/**
 * @brief The slots of an operand walked from one to the next: the position of each is found once, then a step adds the
 *        distance between neighbours that the operand's own addresses show, instead of forming the address of each element
 *        from its row, column and sample stride. An operand whose elements are not slots (a read-only view that loads
 *        through the data cache) is indexed element by element as before. Mode 0 is a vector, 1 the elements of a row of a
 *        matrix, 2 those of a column. `Steps` false indexes every operand.
 */
template<class X, int Mode, bool Steps = true>
class Cursor {
    using Slot                    = typename SlotOf<X, Mode>::type;
    static constexpr bool direct_ = Steps && std::is_lvalue_reference_v<Slot>;

public:
    /** @brief The distances between neighbouring slots of `x`: along its first axis and along its second. */
    class Pitch {
    public:
        AETHER_DEVICEHOST() constexpr explicit Pitch(X& x)
        {
            if constexpr (direct_) {
                if constexpr (Mode == 0) {
                    constexpr std::size_t N = ext_t<X>::static_extent(0);
                    along_                  = N > 1 ? &at(x, std::size_t{ 1 }) - &at(x, std::size_t{ 0 }) : 0;
                } else {
                    constexpr std::size_t R = ext_t<X>::static_extent(0);
                    constexpr std::size_t C = ext_t<X>::static_extent(1);
                    down_                   = R > 1 ? &at(x, std::size_t{ 1 }, std::size_t{ 0 }) - &at(x, std::size_t{ 0 }, std::size_t{ 0 }) : 0;
                    along_                  = C > 1 ? &at(x, std::size_t{ 0 }, std::size_t{ 1 }) - &at(x, std::size_t{ 0 }, std::size_t{ 0 }) : 0;
                }
            }
        }

    private:
        friend class Cursor;
        std::ptrdiff_t down_  = 0;
        std::ptrdiff_t along_ = 0;
    };

    /** @brief The cursor at the first slot of the vector `x`, or of row `fixed` (Mode 1) or column `fixed` (Mode 2) of `x`. */
    AETHER_DEVICEHOST() constexpr Cursor(X& x, const Pitch& pitch, std::size_t fixed = 0)
    {
        if constexpr (direct_) {
            if constexpr (Mode == 0) {
                p_ = &at(x, std::size_t{ 0 });
                s_ = pitch.along_;
            } else if constexpr (Mode == 1) {
                p_ = &at(x, std::size_t{ 0 }, std::size_t{ 0 }) + static_cast<std::ptrdiff_t>(fixed) * pitch.down_;
                s_ = pitch.along_;
            } else {
                p_ = &at(x, std::size_t{ 0 }, std::size_t{ 0 }) + static_cast<std::ptrdiff_t>(fixed) * pitch.along_;
                s_ = pitch.down_;
            }
        } else {
            x_     = &x;
            fixed_ = fixed;
        }
    }

    /** @brief The slot under the cursor. */
    AETHER_DEVICEHOST() AETHER_FORCEINLINE() constexpr Slot get() const
    {
        if constexpr (direct_) {
            return *p_;
        } else if constexpr (Mode == 0) {
            return at(*x_, k_);
        } else if constexpr (Mode == 1) {
            return at(*x_, fixed_, k_);
        } else {
            return at(*x_, k_, fixed_);
        }
    }

    /** @brief The cursor at the next slot. */
    AETHER_DEVICEHOST() AETHER_FORCEINLINE() constexpr void next()
    {
        if constexpr (direct_) {
            p_ += s_;
        } else {
            ++k_;
        }
    }

private:
    using Ptr = std::remove_reference_t<Slot>*;
    Ptr p_ = nullptr;
    std::ptrdiff_t s_ = 0;
    X* x_ = nullptr;
    std::size_t fixed_ = 0;
    std::size_t k_ = 0;
};

/**
 * @brief `out (=|+=|-=) m * v`, rows ascending, `acc = m(r,0)*v(0); acc = m(r,k)*v(k) + acc`.
 *        `Registers` picks the contraction of the first two terms the static form takes
 *        for its operands: over views `m(r,1)*v(1) + m(r,0)*v(0)`, over `Item`s (register
 *        caches) `m(r,1)*v(1) + acc` with `acc = m(r,0)*v(0)` rounded first, as `matMat` does.
 */
template<AssignOp Op, bool Registers = false, class Out, class M, class V>
AETHER_DEVICEHOST() constexpr void matVec(Out&& out, const M& m, const V& v)
{
    static_assert(ext_t<M>::Rank == 2 && ext_t<V>::Rank == 1, "rt::matVec: m must be rank-2, v rank-1");
    static_assert(ext_t<M>::static_extent(1) == ext_t<V>::static_extent(0), "rt::matVec: m's column count must equal v's length");
    static_assert(std::is_same_v<ext_t<Out>, extents<ext_t<M>::static_extent(0)>>, "rt::matVec: out must have m's row count");
    static_assert(std::is_same_v<elem_t<M>, elem_t<V>> && std::is_same_v<elem_t<M>, elem_t<Out>>, "rt::matVec: element_type must match");
    using W                    = working_type_t<elem_t<M>>;
    constexpr std::size_t Rows = ext_t<M>::static_extent(0);
    constexpr std::size_t K    = ext_t<M>::static_extent(1);
    using MatrixCursor = Cursor<const std::remove_reference_t<M>, 1>;
    using VectorCursor = Cursor<const std::remove_reference_t<V>, 0>;
    const typename MatrixCursor::Pitch mPitch(m);
    const typename VectorCursor::Pitch vPitch(v);
    AETHER_NO_UNROLL()
    for (std::size_t r = 0; r < Rows; ++r) {
        MatrixCursor mc(m, mPitch, r);
        VectorCursor vc(v, vPitch);
        const W m0 = toWorkingValue(mc.get());
        const W v0 = toWorkingValue(vc.get());
        W acc      = m0 * v0;
        if constexpr (K > 1) {
            mc.next();
            vc.next();
            const W m1 = toWorkingValue(mc.get());
            const W v1 = toWorkingValue(vc.get());
            if constexpr (Registers) {
                acc = m1 * v1 + acc;
            } else {
                // the first pair is read again: over a named pair a device compiler shares its product with `acc` above and
                // contracts the other product of this sum than the static form does
                acc = m1 * v1 + toWorkingValue(at(m, r, std::size_t{ 0 })) * toWorkingValue(at(v, std::size_t{ 0 }));
            }
        }
        // the k loop is left to the compiler: a device keeps fewer registers with it unrolled than with the row loop's copies
        for (std::size_t k = 2; k < K; ++k) {
            mc.next();
            vc.next();
            acc = toWorkingValue(mc.get()) * toWorkingValue(vc.get()) + acc;
        }
        aether::detail::storeWorking<Op>(at(out, r), acc);
    }
}

/**
 * @brief Whether `matMat` steps pointers: in code compiled for a device only. A host compiler computes several columns at once
 *        when it sees them side by side, which a distance known at run time hides from it.
 */
#if defined(AETHER_DEVICE_COMPILE)
inline constexpr bool matmat_steps_v = true;
#else
inline constexpr bool matmat_steps_v = false;
#endif

/** @brief `out (=|+=|-=) l * r`, (row, col) row-major, `acc = l(i,0)*r(0,j); acc = l(i,k)*r(k,j) + acc`. */
template<AssignOp Op, class Out, class L, class R>
AETHER_DEVICEHOST() constexpr void matMat(Out&& out, const L& l, const R& r)
{
    static_assert(ext_t<L>::Rank == 2 && ext_t<R>::Rank == 2, "rt::matMat: operands must be rank-2");
    static_assert(ext_t<L>::static_extent(1) == ext_t<R>::static_extent(0), "rt::matMat: l's column count must equal r's row count");
    static_assert(std::is_same_v<ext_t<Out>, extents<ext_t<L>::static_extent(0), ext_t<R>::static_extent(1)>>,
        "rt::matMat: out must be l's rows x r's columns");
    static_assert(std::is_same_v<elem_t<L>, elem_t<R>> && std::is_same_v<elem_t<L>, elem_t<Out>>, "rt::matMat: element_type must match");
    using W                    = working_type_t<elem_t<L>>;
    constexpr std::size_t Rows = ext_t<L>::static_extent(0);
    constexpr std::size_t K    = ext_t<L>::static_extent(1);
    constexpr std::size_t Cols = ext_t<R>::static_extent(1);
    using LeftCursor  = Cursor<const std::remove_reference_t<L>, 1, matmat_steps_v>;
    using RightCursor = Cursor<const std::remove_reference_t<R>, 2, matmat_steps_v>;
    using OutCursor   = Cursor<std::remove_reference_t<Out>, 1, matmat_steps_v>;
    const typename LeftCursor::Pitch lPitch(l);
    const typename RightCursor::Pitch rPitch(r);
    const typename OutCursor::Pitch oPitch(out);
    AETHER_NO_UNROLL()
    for (std::size_t i = 0; i < Rows; ++i) {
        OutCursor oc(out, oPitch, i);
        // the inner marker keeps the product's accumulators from multiplying with an unrolled j loop; measured on a device, removing it
        // is mixed (some products gain, some lose), so it stays
        AETHER_NO_UNROLL()
        for (std::size_t j = 0; j < Cols; ++j) {
            LeftCursor lc(l, lPitch, i);
            RightCursor rc(r, rPitch, j);
            const W l0 = toWorkingValue(lc.get());
            const W r0 = toWorkingValue(rc.get());
            W acc      = l0 * r0;
            if constexpr (K > 1) {
                lc.next();
                rc.next();
                const W l1 = toWorkingValue(lc.get());
                const W r1 = toWorkingValue(rc.get());
                if constexpr (Op == AssignOp::Set) {
                    // The static `=` folds register caches of l and r (Product.h's fused path).
                    acc = l1 * r1 + acc;
                } else {
                    // The static `+=`/`-=` folds the views themselves (`MatMatDot`, one expression); the first pair is read
                    // again, as in `matVec`.
                    acc = l1 * r1 + toWorkingValue(at(l, i, std::size_t{ 0 })) * toWorkingValue(at(r, std::size_t{ 0 }, j));
                }
            }
            AETHER_NO_UNROLL()
            for (std::size_t k = 2; k < K; ++k) {
                lc.next();
                rc.next();
                acc = toWorkingValue(lc.get()) * toWorkingValue(rc.get()) + acc;
            }
            aether::detail::storeWorking<Op>(oc.get(), acc);
            oc.next();
        }
    }
}

} // namespace detail

/**
 * @brief A rank-2 operand read transposed: `at(r, c)` is `x.at(c, r)`. Holds `x` by
 *        reference, so it lives within the statement that names it.
 */
template<class X>
class Transposed {
public:
    /** @brief Element type of the transposed operand. */
    using element_type    = typename std::remove_cvref_t<X>::element_type;
    /** @brief Element extents of the transpose: the two extents of the operand swapped. */
    using element_extents = extents<detail::ext_t<X>::static_extent(1), detail::ext_t<X>::static_extent(0)>;

    /** @brief Wraps `x`, which must be of rank 2 or it does not compile; `x` is referenced, not copied. */
    AETHER_DEVICEHOST() constexpr explicit Transposed(const X& x)
        : x_(x)
    {
        static_assert(detail::ext_t<X>::Rank == 2, "rt::transposed: only rank-2 operands are supported");
    }

    /** @brief The element at row `r` and column `c`: the operand's element at row `c` and column `r`. */
    AETHER_DEVICEHOST() constexpr decltype(auto) at(std::size_t r, std::size_t c) const
    {
        return detail::at(x_, c, r);
    }

private:
    const X& x_;
};

/** @brief `x` read as its transpose, for an operand of `matVec`/`matMat`: the twin of `x.transpose()`. */
template<class X>
AETHER_DEVICEHOST() constexpr Transposed<X> transposed(const X& x)
{
    return Transposed<X>(x);
}

/**
 * @brief `out = x` element by element, rolled: twin of `view[i] = x` for an operand `x` (an `Item`)
 *        of the same extents. The static assignment unrolls one load and one store per element,
 *        and a wide `x` keeps a register for each; the loop keeps one.
 */
template<class Out, class X>
AETHER_DEVICEHOST() constexpr void store(Out&& out, const X& x)
{
    static_assert(detail::ext_t<X>::Rank == 1 || detail::ext_t<X>::Rank == 2, "rt::store: only rank-1 and rank-2 operands are supported");
    static_assert(std::is_same_v<detail::ext_t<Out>, detail::ext_t<X>>, "rt::store: operand element_extents must match");
    static_assert(std::is_same_v<detail::elem_t<Out>, detail::elem_t<X>>, "rt::store: operand element_type must match");
    using detail::at;
    if constexpr (detail::ext_t<X>::Rank == 1) {
        constexpr std::size_t N = detail::ext_t<X>::static_extent(0);
        AETHER_NO_UNROLL()
        for (std::size_t k = 0; k < N; ++k) {
            at(out, k) = at(x, k);
        }
    } else {
        constexpr std::size_t R = detail::ext_t<X>::static_extent(0);
        constexpr std::size_t C = detail::ext_t<X>::static_extent(1);
        AETHER_NO_UNROLL()
        for (std::size_t i = 0; i < R; ++i) {
            for (std::size_t j = 0; j < C; ++j) {
                at(out, i, j) = at(x, i, j);
            }
        }
    }
}

/** @brief Dot product of two rank-1 operands; twin of `Expression::dot`. */
template<class A, class B>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> dot(const A& a, const B& b)
{
    using E = detail::elem_t<A>;
    using W = working_type_t<E>;
    static_assert(detail::ext_t<A>::Rank == 1, "rt::dot: only rank-1 operands are supported");
    static_assert(std::is_same_v<detail::ext_t<A>, detail::ext_t<B>>, "rt::dot: operand element_extents must match");
    static_assert(std::is_same_v<E, detail::elem_t<B>>, "rt::dot: operand element_type must match");
    using aether::detail::SumOp;
    using aether::detail::TimesOp;
    using detail::at;
    using detail::toWorkingValue;
    constexpr std::size_t N = detail::ext_t<A>::static_extent(0);
    W acc = TimesOp<W>{}(toWorkingValue(at(a, std::size_t{ 0 })), toWorkingValue(at(b, std::size_t{ 0 })));
    if constexpr (N > 1) {
        acc = SumOp<W>{}(TimesOp<W>{}(toWorkingValue(at(a, std::size_t{ 1 })), toWorkingValue(at(b, std::size_t{ 1 }))), acc);
    }
    AETHER_NO_UNROLL()
    for (std::size_t k = 2; k < N; ++k) {
        acc = SumOp<W>{}(TimesOp<W>{}(toWorkingValue(at(a, k)), toWorkingValue(at(b, k))), acc);
    }
    return aether::detail::fromWorkingValue<E>(acc);
}

/** @brief Sum of the components; twin of `Expression::sum`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> sum(const A& a)
{
    using W = working_type_t<detail::elem_t<A>>;
    return aether::detail::fromWorkingValue<detail::elem_t<A>>(
        detail::reduce<aether::detail::SumOp<W>, aether::detail::SelfOp<W>, W>(a));
}

/** @brief Squared L2 norm; twin of `Expression::squaredNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> squaredNorm(const A& a)
{
    return aether::detail::fromWorkingValue<detail::elem_t<A>>(detail::squaredNormW(a));
}

/** @brief L2 norm; twin of `Expression::norm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> norm(const A& a)
{
    return aether::detail::fromWorkingValue<detail::elem_t<A>>(math::sqrt(detail::squaredNormW(a)));
}

/** @brief `1 / norm` (division, not rsqrt); twin of `Expression::rNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> rNorm(const A& a)
{
    using E = detail::elem_t<A>;
    return aether::detail::fromWorkingValue<E>(E{ 1 } / math::sqrt(detail::squaredNormW(a)));
}

/** @brief `1 / squaredNorm`; twin of `Expression::rSquaredNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> rSquaredNorm(const A& a)
{
    using E = detail::elem_t<A>;
    return aether::detail::fromWorkingValue<E>(E{ 1 } / detail::squaredNormW(a));
}

/** @brief `norm^3`; twin of `Expression::cubedNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> cubedNorm(const A& a)
{
    const auto s = detail::squaredNormW(a);
    return aether::detail::fromWorkingValue<detail::elem_t<A>>(s * math::sqrt(s));
}

/** @brief `1 / norm^3`; twin of `Expression::rCubedNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> rCubedNorm(const A& a)
{
    using E      = detail::elem_t<A>;
    const auto s = detail::squaredNormW(a);
    return aether::detail::fromWorkingValue<E>(E{ 1 } / (s * math::sqrt(s)));
}

/** @brief Max-abs norm (same NaN behaviour, `MaxOp` operand order kept); twin of `Expression::maxNorm`. */
template<class A>
AETHER_DEVICEHOST() constexpr detail::elem_t<A> maxNorm(const A& a)
{
    using W = working_type_t<detail::elem_t<A>>;
    return aether::detail::fromWorkingValue<detail::elem_t<A>>(
        detail::reduce<aether::detail::MaxOp<W>, aether::detail::AbsOp<W>, W>(a));
}

/** @brief `true` iff every component is finite; twin of `aether::isFinite`. */
template<class A>
AETHER_DEVICEHOST() constexpr bool isFinite(const A& a)
{
    return detail::reduce<aether::detail::LogicalAndOp, aether::detail::IsFiniteOp<working_type_t<detail::elem_t<A>>>, bool>(a);
}

/** @brief Frobenius inner product of two rank-2 operands, row-major; twin of `Expression::matDot`. */
template<class L, class R>
AETHER_DEVICEHOST() constexpr detail::elem_t<L> matDot(const L& l, const R& r)
{
    using E = detail::elem_t<L>;
    using W = working_type_t<E>;
    static_assert(detail::ext_t<L>::Rank == 2, "rt::matDot: only rank-2 operands are supported");
    static_assert(std::is_same_v<detail::ext_t<L>, detail::ext_t<R>>, "rt::matDot: operand element_extents must match");
    static_assert(std::is_same_v<E, detail::elem_t<R>>, "rt::matDot: operand element_type must match");
    using detail::at;
    using detail::toWorkingValue;
    constexpr std::size_t Cols = detail::ext_t<L>::static_extent(1);
    constexpr std::size_t N    = detail::ext_t<L>::static_extent(0) * Cols;
    W acc = toWorkingValue(at(l, std::size_t{ 0 }, std::size_t{ 0 })) * toWorkingValue(at(r, std::size_t{ 0 }, std::size_t{ 0 }));
    if constexpr (N > 1) {
        acc = toWorkingValue(at(l, std::size_t{ 1 } / Cols, std::size_t{ 1 } % Cols))
                * toWorkingValue(at(r, std::size_t{ 1 } / Cols, std::size_t{ 1 } % Cols))
            + acc;
    }
    AETHER_NO_UNROLL()
    for (std::size_t k = 2; k < N; ++k) {
        acc = toWorkingValue(at(l, k / Cols, k % Cols)) * toWorkingValue(at(r, k / Cols, k % Cols)) + acc;
    }
    return aether::detail::fromWorkingValue<E>(acc);
}

/** @brief `out = m * v`; twin of `view[i] = M * v`. */
template<class Out, class M, class V>
AETHER_DEVICEHOST() constexpr void matVec(Out&& out, const M& m, const V& v)
{
    detail::matVec<detail::AssignOp::Set>(out, m, v);
}
/** @brief `out = m * v` of register operands; twin of `view[i] = m.get() * v.get()` (the contraction differs, see `detail::matVec`). */
template<class Out, class M, class V>
AETHER_DEVICEHOST() constexpr void matVecItems(Out&& out, const M& m, const V& v)
{
    detail::matVec<detail::AssignOp::Set, true>(out, m, v);
}
/** @brief `out += m * v`. */
template<class Out, class M, class V>
AETHER_DEVICEHOST() constexpr void matVecAdd(Out&& out, const M& m, const V& v)
{
    detail::matVec<detail::AssignOp::Add>(out, m, v);
}
/** @brief `out -= m * v`. */
template<class Out, class M, class V>
AETHER_DEVICEHOST() constexpr void matVecSub(Out&& out, const M& m, const V& v)
{
    detail::matVec<detail::AssignOp::Sub>(out, m, v);
}

/** @brief `out = l * r`; twin of `view[i] = L * R`. */
template<class Out, class L, class R>
AETHER_DEVICEHOST() constexpr void matMat(Out&& out, const L& l, const R& r)
{
    detail::matMat<detail::AssignOp::Set>(out, l, r);
}
/** @brief `out += l * r`. */
template<class Out, class L, class R>
AETHER_DEVICEHOST() constexpr void matMatAdd(Out&& out, const L& l, const R& r)
{
    detail::matMat<detail::AssignOp::Add>(out, l, r);
}
/** @brief `out -= l * r`. */
template<class Out, class L, class R>
AETHER_DEVICEHOST() constexpr void matMatSub(Out&& out, const L& l, const R& r)
{
    detail::matMat<detail::AssignOp::Sub>(out, l, r);
}

} // namespace rt
} // namespace aether
