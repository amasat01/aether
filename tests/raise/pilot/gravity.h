// Gravity of a central body written in the numerics library's vocabulary: the point mass with its J2 term
// (steps 1 and 2 of the pilot), and the same acceleration from a table of spherical-harmonic coefficients.
// Every kernel reads the inertial position and the position of the central body and writes the acceleration.
#pragma once

#include <cmath>
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/expr/Operations.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/expr/nodes/Geometric.h"
#include "aether/expr/nodes/Product.h"
#include "aether/expr/nodes/Quaternion.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"

namespace pilot {

using aether::dyn;
using aether::extents;
using aether::Int;
using aether::Item;
using aether::Real;
using aether::SampleIndex;
using aether::View;

using Vec3 = Item<Real, 3>;
using Vec4 = Item<Real, 4>;

/// The point-mass attraction plus the zonal J2 term, for a body whose axis is the z axis of the inertial frame.
/// With r the position relative to the centre and s = z / |r|, the J2 term is
/// -(3/2) J2 mu radius^2 / |r|^5 * (x (1 - 5 s^2), y (1 - 5 s^2), z (3 - 5 s^2)).
inline Vec3 zonalAcceleration(const Vec3& r, Real mu, Real radius, Real j2)
{
    Real r2        = r.dot(r);
    Real distance  = aether::math::sqrt(r2);
    Real inverse3  = 1.0 / (r2 * distance);
    Real s2        = r.get<2>() * r.get<2>() / r2;
    Real zonal     = -1.5 * j2 * mu * radius * radius * inverse3 / r2;
    Real pointMass = -mu * inverse3;
    return Vec3{ r.get<0>() * (pointMass + zonal * (1.0 - 5.0 * s2)),
        r.get<1>() * (pointMass + zonal * (1.0 - 5.0 * s2)),
        r.get<2>() * (pointMass + zonal * (3.0 - 5.0 * s2)) };
}

/// Step 1: J2 gravity with the body axis fixed along z.
inline void j2Gravity(const View<const double, extents<3, dyn>> position, const View<const double, extents<3, dyn>> centre, aether::Uniform<Real> mu,
    aether::Uniform<Real> radius, aether::Uniform<Real> j2, View<double, extents<3, dyn>> acceleration,
    SampleIndex i)
{
    Vec3 p            = position[i].get();
    Vec3 c            = centre[i].get();
    Vec3 r            = p - c;
    acceleration[i]   = zonalAcceleration(r, mu, radius, j2);
}

/// Step 2: J2 gravity with the body axes given by a unit quaternion that rotates body vectors into the inertial
/// frame: the relative position is rotated into the body frame, the zonal acceleration is formed there and
/// rotated back.
inline void j2GravityRotated(const View<const double, extents<3, dyn>> position, const View<const double, extents<3, dyn>> centre, const View<const double, extents<4, dyn>> attitude,
    aether::Uniform<Real> mu, aether::Uniform<Real> radius, aether::Uniform<Real> j2,
    View<double, extents<3, dyn>> acceleration, SampleIndex i)
{
    Vec3 p            = position[i].get();
    Vec3 c            = centre[i].get();
    Vec4 q            = attitude[i].get();
    Vec3 r            = p - c;
    Vec4 inverse      = q.quatConj();
    Vec3 body         = inverse.quatRotate(r);
    Vec3 local        = zonalAcceleration(body, mu, radius, j2);
    acceleration[i]   = q.quatRotate(local);
}


/// The factor that turns a fully normalised coefficient of degree n and order m into the coefficient of the
/// unnormalised recursion below: sqrt((2 - delta_m0) (2n + 1) (n - m)! / (n + m)!). A constant of the trace.
inline double normalisation(int n, int m)
{
    double ratio = 1.0;
    for (int k = n - m + 1; k <= n + m; ++k) {
        ratio /= k;
    }
    return std::sqrt((m == 0 ? 1.0 : 2.0) * (2 * n + 1) * ratio);
}

/// The position of the coefficient of degree n and order m in the triangle stored row after row.
inline int triangular(int n, int m)
{
    return n * (n + 1) / 2 + m;
}

#ifndef PILOT_MAX_DEGREE
#define PILOT_MAX_DEGREE 4
#endif
/// The highest degree and order the kernels below evaluate; the loops run to it.
inline constexpr int kMaxDegree = PILOT_MAX_DEGREE;

/// The acceleration at the position `r` relative to the centre, in the frame of the coefficients, from the spherical
/// harmonics up to degree and order `kMaxDegree`, by the Cartesian recursion of the solid harmonics
/// V_nm = (radius / |r|)^(n+1) P_nm(z / |r|) cos(m lambda) and W_nm with sin(m lambda), with the order m outside
/// and the degree n inside. `keep(n, m)` scales the coefficients of degree n and order m, so that a caller can
/// switch a coefficient off; the coefficient table holds the cosine terms of the triangle, then the sine terms.
template<class Keep>
inline Vec3 harmonicAcceleration(const Vec3& r, const View<const double, extents<dyn>>& coefficients,
    Real mu, Real radius, Keep keep)
{
    constexpr int top = kMaxDegree + 1;
    constexpr int sines = (kMaxDegree + 1) * (kMaxDegree + 2) / 2;
    Real r2   = r.dot(r);
    Real rho  = radius * radius / r2;
    Real x0   = radius * r.get<0>() / r2;
    Real y0   = radius * r.get<1>() / r2;
    Real z0   = radius * r.get<2>() / r2;
    Real v[top + 1][top + 1];
    Real w[top + 1][top + 1];
    for (int m = 0; m <= top; ++m) {
        if (m == 0) {
            v[0][0] = radius / aether::math::sqrt(r2);
            w[0][0] = 0.0;
        } else {
            v[m][m] = (2 * m - 1) * (x0 * v[m - 1][m - 1] - y0 * w[m - 1][m - 1]);
            w[m][m] = (2 * m - 1) * (x0 * w[m - 1][m - 1] + y0 * v[m - 1][m - 1]);
        }
        if (m < top) {
            v[m + 1][m] = (2 * m + 1) * z0 * v[m][m];
            w[m + 1][m] = (2 * m + 1) * z0 * w[m][m];
        }
        for (int n = m + 2; n <= top; ++n) {
            v[n][m] = ((2 * n - 1) * z0 * v[n - 1][m] - (n + m - 1) * rho * v[n - 2][m]) / (n - m);
            w[n][m] = ((2 * n - 1) * z0 * w[n - 1][m] - (n + m - 1) * rho * w[n - 2][m]) / (n - m);
        }
    }
    Real ax = 0.0;
    Real ay = 0.0;
    Real az = 0.0;
    for (int m = 0; m <= kMaxDegree; ++m) {
        for (int n = m; n <= kMaxDegree; ++n) {
            Real c = normalisation(n, m) * keep(n, m) * coefficients.at(triangular(n, m), aether::edge::clamp);
            Real s = normalisation(n, m) * keep(n, m)
                * coefficients.at(sines + triangular(n, m), aether::edge::clamp);
            if (m == 0) {
                ax = ax - c * v[n + 1][1];
                ay = ay - c * w[n + 1][1];
            } else {
                double lower = (n - m + 2) * (n - m + 1);
                ax = ax + 0.5 * ((-c * v[n + 1][m + 1] - s * w[n + 1][m + 1])
                    + lower * (c * v[n + 1][m - 1] + s * w[n + 1][m - 1]));
                ay = ay + 0.5 * ((-c * w[n + 1][m + 1] + s * v[n + 1][m + 1])
                    + lower * (-c * w[n + 1][m - 1] + s * v[n + 1][m - 1]));
            }
            az = az + (n - m + 1) * (-c * v[n + 1][m] - s * w[n + 1][m]);
        }
    }
    Real scale = mu / (radius * radius);
    return Vec3{ scale * ax, scale * ay, scale * az };
}

/// Step 3: spherical-harmonic gravity to a fixed degree and order, in the frame of the body given by `attitude`.
inline void harmonicGravity(const View<const double, extents<3, dyn>> position,
    const View<const double, extents<3, dyn>> centre, const View<const double, extents<4, dyn>> attitude,
    const View<const double, extents<dyn>> coefficients, aether::Uniform<Real> mu, aether::Uniform<Real> radius,
    View<double, extents<3, dyn>> acceleration, SampleIndex i)
{
    Vec3 p          = position[i].get();
    Vec3 c          = centre[i].get();
    Vec4 q          = attitude[i].get();
    Vec3 r          = p - c;
    Vec4 inverse    = q.quatConj();
    Vec3 body       = inverse.quatRotate(r);
    Vec3 local      = harmonicAcceleration(body, coefficients, mu, radius, [](int, int) { return 1.0; });
    acceleration[i] = q.quatRotate(local);
}

/// Step 4: the degree and order the table was loaded with are read from its header at run time; the loops run to the
/// declared maximum `kMaxDegree` and a coefficient above the loaded degree or order is switched off.
inline void harmonicGravityLoaded(const View<const double, extents<3, dyn>> position,
    const View<const double, extents<3, dyn>> centre, const View<const double, extents<4, dyn>> attitude,
    const View<const std::int32_t, extents<dyn>> header, const View<const double, extents<dyn>> coefficients,
    aether::Uniform<Real> mu, aether::Uniform<Real> radius, View<double, extents<3, dyn>> acceleration,
    SampleIndex i)
{
    Int degree      = header.at(0, aether::edge::clamp);
    Int order       = header.at(1, aether::edge::clamp);
    Vec3 p          = position[i].get();
    Vec3 c          = centre[i].get();
    Vec4 q          = attitude[i].get();
    Vec3 r          = p - c;
    Vec4 inverse    = q.quatConj();
    Vec3 body       = inverse.quatRotate(r);
    Vec3 local      = harmonicAcceleration(body, coefficients, mu, radius, [&](int n, int m) {
        Real inside = degree >= n ? Real(1.0) : Real(0.0);
        Real within = order >= m ? Real(1.0) : Real(0.0);
        return inside * within;
    });
    acceleration[i] = q.quatRotate(local);
}

} // namespace pilot
