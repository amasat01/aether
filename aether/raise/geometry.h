// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file geometry.h
 * @brief The traced `aether::geometry`: the ray intersections, with the
 * spelling of the library's own calls.
 *
 * Each call records one operation the IR has for it and returns the `Vec4` of
 * the library, whose four values `v[0..3]` are read by element as the
 * library's are.
 */

#include "aether/raise/item.h"
#include "aether/raise/real.h"

namespace aether::geometry {

/** @brief Four values of one sample, read by element. */
template<class Real>
struct Vec4 {
    Real v[4];
};

namespace detail {

/** @brief The four values of the ray operation `kind` over `operands`. */
inline Vec4<trace::Real> rayValues(
    const char* kind, const std::vector<rx_node>& operands)
{
    const rx_node ray = trace::makeOp(kind, operands);
    const auto at     = [&](const char* k) {
        return trace::Real(trace::makeOp("component", { ray }, k));
    };
    return { { at("0"), at("1"), at("2"), at("3") } };
}

} // namespace detail

/** @brief The ray `o + t d` against the triangle `(a, b, c)`:
 * `[hit, t, u, v]`. */
template<class Real, class O, class D, class A, class B, class C>
Vec4<Real> rayTriangle(
    const O& o, const D& d, const A& a, const B& b, const C& c, Real tmax)
{
    return detail::rayValues("ray_tri",
        { o.node(), d.node(), a.node(), b.node(), c.node(), tmax.node() });
}

/** @brief The ray `o + t d` against the box `[lo, hi]`:
 * `[hit, t_enter, t_exit, 0]`. */
template<class Real, class O, class D, class Lo, class Hi>
Vec4<Real> rayAabb(
    const O& o, const D& d, const Lo& lo, const Hi& hi, Real tmax)
{
    return detail::rayValues(
        "ray_aabb", { o.node(), d.node(), lo.node(), hi.node(), tmax.node() });
}

/** @brief The ray `o + t d` against the sphere of centre `c` and radius `r`:
 * `[hit, t0, t1, 0]`. */
template<class Real, class O, class D, class C>
Vec4<Real> raySphere(const O& o, const D& d, const C& c, Real r, Real tmax)
{
    return detail::rayValues(
        "ray_sphere", { o.node(), d.node(), c.node(), r.node(), tmax.node() });
}

} // namespace aether::geometry
