// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 ray -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 710fd11614d4e613cb74149c72f1b17a) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC3_T
#define AETHER_C_F64_VEC3_T
typedef struct { aether_c_f64_t v[3]; } aether_c_f64_vec3_t;
#endif

#ifndef AETHER_C_F64_VEC4_T
#define AETHER_C_F64_VEC4_T
typedef struct { aether_c_f64_t v[4]; } aether_c_f64_vec4_t;
#endif

/* aether-c: ray_tri () f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_ray_tri(aether_c_f64_vec3_t o, aether_c_f64_vec3_t d, aether_c_f64_vec3_t a, aether_c_f64_vec3_t b, aether_c_f64_vec3_t c, aether_c_f64_t tmax)
{
    const aether_c_f64_t d0 = d.v[0];
    const aether_c_f64_t d1 = d.v[1];
    const aether_c_f64_t d2 = d.v[2];
    const aether_c_f64_t e1_0 = (b.v[0] - a.v[0]);
    const aether_c_f64_t e1_1 = (b.v[1] - a.v[1]);
    const aether_c_f64_t e1_2 = (b.v[2] - a.v[2]);
    const aether_c_f64_t e2_0 = (c.v[0] - a.v[0]);
    const aether_c_f64_t e2_1 = (c.v[1] - a.v[1]);
    const aether_c_f64_t e2_2 = (c.v[2] - a.v[2]);
    const aether_c_f64_t p0 = ((d1 * e2_2) - (d2 * e2_1));
    const aether_c_f64_t p1 = ((d2 * e2_0) - (d0 * e2_2));
    const aether_c_f64_t p2 = ((d0 * e2_1) - (d1 * e2_0));
    const aether_c_f64_t det = (((e1_0 * p0) + (e1_1 * p1)) + (e1_2 * p2));
    int ok = 0;
    if ((det > ((aether_c_f64_t)0.0)) || (det < ((aether_c_f64_t)0.0))) { ok = 1; }
    const aether_c_f64_t dets = (ok != 0) ? det : ((aether_c_f64_t)1.0);
    const aether_c_f64_t inv = (ok != 0) ? (((aether_c_f64_t)1.0) / dets) : ((aether_c_f64_t)0.0);
    const aether_c_f64_t s0 = (o.v[0] - a.v[0]);
    const aether_c_f64_t s1 = (o.v[1] - a.v[1]);
    const aether_c_f64_t s2 = (o.v[2] - a.v[2]);
    const aether_c_f64_t u = (inv * (((s0 * p0) + (s1 * p1)) + (s2 * p2)));
    const aether_c_f64_t q0 = ((s1 * e1_2) - (s2 * e1_1));
    const aether_c_f64_t q1 = ((s2 * e1_0) - (s0 * e1_2));
    const aether_c_f64_t q2 = ((s0 * e1_1) - (s1 * e1_0));
    const aether_c_f64_t v = (inv * (((d0 * q0) + (d1 * q1)) + (d2 * q2)));
    const aether_c_f64_t t = (inv * (((e2_0 * q0) + (e2_1 * q1)) + (e2_2 * q2)));
    int hit = 0;
    if (ok && (u >= ((aether_c_f64_t)0.0)) && (v >= ((aether_c_f64_t)0.0)) && ((u + v) <= ((aether_c_f64_t)1.0)) && (t >= ((aether_c_f64_t)0.0)) && (t <= tmax)) { hit = 1; }
    aether_c_f64_vec4_t out;
    out.v[0] = hit ? ((aether_c_f64_t)1.0) : ((aether_c_f64_t)0.0);
    out.v[1] = t;
    out.v[2] = u;
    out.v[3] = v;
    return out;
}

/* aether-c: ray_aabb () f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_ray_aabb(aether_c_f64_vec3_t o, aether_c_f64_vec3_t d, aether_c_f64_vec3_t lo, aether_c_f64_vec3_t hi, aether_c_f64_t tmax)
{
    int ok0 = 0;
    if ((d.v[0] > ((aether_c_f64_t)0.0)) || (d.v[0] < ((aether_c_f64_t)0.0))) { ok0 = 1; }
    const aether_c_f64_t ds0 = (ok0 != 0) ? d.v[0] : ((aether_c_f64_t)1.0);
    const aether_c_f64_t inv0 = (ok0 != 0) ? (((aether_c_f64_t)1.0) / ds0) : copysign((aether_c_f64_t)1e18, d.v[0]);
    const aether_c_f64_t a0 = ((lo.v[0] - o.v[0]) * inv0);
    const aether_c_f64_t b0 = ((hi.v[0] - o.v[0]) * inv0);
    const aether_c_f64_t n0 = (a0 < b0) ? a0 : b0;
    const aether_c_f64_t f0 = (a0 < b0) ? b0 : a0;
    int ok1 = 0;
    if ((d.v[1] > ((aether_c_f64_t)0.0)) || (d.v[1] < ((aether_c_f64_t)0.0))) { ok1 = 1; }
    const aether_c_f64_t ds1 = (ok1 != 0) ? d.v[1] : ((aether_c_f64_t)1.0);
    const aether_c_f64_t inv1 = (ok1 != 0) ? (((aether_c_f64_t)1.0) / ds1) : copysign((aether_c_f64_t)1e18, d.v[1]);
    const aether_c_f64_t a1 = ((lo.v[1] - o.v[1]) * inv1);
    const aether_c_f64_t b1 = ((hi.v[1] - o.v[1]) * inv1);
    const aether_c_f64_t n1 = (a1 < b1) ? a1 : b1;
    const aether_c_f64_t f1 = (a1 < b1) ? b1 : a1;
    int ok2 = 0;
    if ((d.v[2] > ((aether_c_f64_t)0.0)) || (d.v[2] < ((aether_c_f64_t)0.0))) { ok2 = 1; }
    const aether_c_f64_t ds2 = (ok2 != 0) ? d.v[2] : ((aether_c_f64_t)1.0);
    const aether_c_f64_t inv2 = (ok2 != 0) ? (((aether_c_f64_t)1.0) / ds2) : copysign((aether_c_f64_t)1e18, d.v[2]);
    const aether_c_f64_t a2 = ((lo.v[2] - o.v[2]) * inv2);
    const aether_c_f64_t b2 = ((hi.v[2] - o.v[2]) * inv2);
    const aether_c_f64_t n2 = (a2 < b2) ? a2 : b2;
    const aether_c_f64_t f2 = (a2 < b2) ? b2 : a2;
    const aether_c_f64_t tin1 = (n1 > n0) ? n1 : n0;
    const aether_c_f64_t tout1 = (f1 < f0) ? f1 : f0;
    const aether_c_f64_t tin = (n2 > tin1) ? n2 : tin1;
    const aether_c_f64_t tout = (f2 < tout1) ? f2 : tout1;
    int hit = 0;
    if ((tin <= tout) && (tout >= ((aether_c_f64_t)0.0)) && (tin <= tmax)) { hit = 1; }
    aether_c_f64_vec4_t out;
    out.v[0] = hit ? ((aether_c_f64_t)1.0) : ((aether_c_f64_t)0.0);
    out.v[1] = tin;
    out.v[2] = tout;
    out.v[3] = ((aether_c_f64_t)0.0);
    return out;
}

/* aether-c: ray_sphere () f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_ray_sphere(aether_c_f64_vec3_t o, aether_c_f64_vec3_t d, aether_c_f64_vec3_t c, aether_c_f64_t r, aether_c_f64_t tmax)
{
    const aether_c_f64_t d0 = d.v[0];
    const aether_c_f64_t d1 = d.v[1];
    const aether_c_f64_t d2 = d.v[2];
    const aether_c_f64_t oc0 = (o.v[0] - c.v[0]);
    const aether_c_f64_t oc1 = (o.v[1] - c.v[1]);
    const aether_c_f64_t oc2 = (o.v[2] - c.v[2]);
    const aether_c_f64_t qa = (((d0 * d0) + (d1 * d1)) + (d2 * d2));
    const aether_c_f64_t hb = (((oc0 * d0) + (oc1 * d1)) + (oc2 * d2));
    const aether_c_f64_t qc = ((((oc0 * oc0) + (oc1 * oc1)) + (oc2 * oc2)) - (r * r));
    const aether_c_f64_t disc = ((hb * hb) - (qa * qc));
    int ok = 0;
    if ((qa > ((aether_c_f64_t)0.0)) && (disc >= ((aether_c_f64_t)0.0))) { ok = 1; }
    const aether_c_f64_t qas = (qa > ((aether_c_f64_t)0.0)) ? qa : ((aether_c_f64_t)1.0);
    const aether_c_f64_t ds = (ok != 0) ? disc : ((aether_c_f64_t)1.0);
    const aether_c_f64_t sq = sqrt(ds);
    const aether_c_f64_t inv = (((aether_c_f64_t)1.0) / qas);
    const aether_c_f64_t t0 = (ok != 0) ? (((-hb) - sq) * inv) : ((aether_c_f64_t)0.0);
    const aether_c_f64_t t1 = (ok != 0) ? (((-hb) + sq) * inv) : ((aether_c_f64_t)0.0);
    int hit = 0;
    if (ok && (t1 >= ((aether_c_f64_t)0.0)) && (t0 <= tmax)) { hit = 1; }
    aether_c_f64_vec4_t out;
    out.v[0] = hit ? ((aether_c_f64_t)1.0) : ((aether_c_f64_t)0.0);
    out.v[1] = t0;
    out.v[2] = t1;
    out.v[3] = ((aether_c_f64_t)0.0);
    return out;
}
// ---8<--- CORE END ---8<---
