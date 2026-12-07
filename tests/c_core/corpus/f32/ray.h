// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 ray -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 7e7150fb58ea556f0c1e44a027c991fc) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_VEC3_T
#define AETHER_C_F32_VEC3_T
typedef struct { aether_c_f32_t v[3]; } aether_c_f32_vec3_t;
#endif

#ifndef AETHER_C_F32_VEC4_T
#define AETHER_C_F32_VEC4_T
typedef struct { aether_c_f32_t v[4]; } aether_c_f32_vec4_t;
#endif

/* aether-c: ray_tri () f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_ray_tri(aether_c_f32_vec3_t o, aether_c_f32_vec3_t d, aether_c_f32_vec3_t a, aether_c_f32_vec3_t b, aether_c_f32_vec3_t c, aether_c_f32_t tmax)
{
    const aether_c_f32_t d0 = d.v[0];
    const aether_c_f32_t d1 = d.v[1];
    const aether_c_f32_t d2 = d.v[2];
    const aether_c_f32_t e1_0 = (b.v[0] - a.v[0]);
    const aether_c_f32_t e1_1 = (b.v[1] - a.v[1]);
    const aether_c_f32_t e1_2 = (b.v[2] - a.v[2]);
    const aether_c_f32_t e2_0 = (c.v[0] - a.v[0]);
    const aether_c_f32_t e2_1 = (c.v[1] - a.v[1]);
    const aether_c_f32_t e2_2 = (c.v[2] - a.v[2]);
    const aether_c_f32_t p0 = ((d1 * e2_2) - (d2 * e2_1));
    const aether_c_f32_t p1 = ((d2 * e2_0) - (d0 * e2_2));
    const aether_c_f32_t p2 = ((d0 * e2_1) - (d1 * e2_0));
    const aether_c_f32_t det = (((e1_0 * p0) + (e1_1 * p1)) + (e1_2 * p2));
    int ok = 0;
    if ((det > ((aether_c_f32_t)0.0)) || (det < ((aether_c_f32_t)0.0))) { ok = 1; }
    const aether_c_f32_t dets = (ok != 0) ? det : ((aether_c_f32_t)1.0);
    const aether_c_f32_t inv = (ok != 0) ? (((aether_c_f32_t)1.0) / dets) : ((aether_c_f32_t)0.0);
    const aether_c_f32_t s0 = (o.v[0] - a.v[0]);
    const aether_c_f32_t s1 = (o.v[1] - a.v[1]);
    const aether_c_f32_t s2 = (o.v[2] - a.v[2]);
    const aether_c_f32_t u = (inv * (((s0 * p0) + (s1 * p1)) + (s2 * p2)));
    const aether_c_f32_t q0 = ((s1 * e1_2) - (s2 * e1_1));
    const aether_c_f32_t q1 = ((s2 * e1_0) - (s0 * e1_2));
    const aether_c_f32_t q2 = ((s0 * e1_1) - (s1 * e1_0));
    const aether_c_f32_t v = (inv * (((d0 * q0) + (d1 * q1)) + (d2 * q2)));
    const aether_c_f32_t t = (inv * (((e2_0 * q0) + (e2_1 * q1)) + (e2_2 * q2)));
    int hit = 0;
    if (ok && (u >= ((aether_c_f32_t)0.0)) && (v >= ((aether_c_f32_t)0.0)) && ((u + v) <= ((aether_c_f32_t)1.0)) && (t >= ((aether_c_f32_t)0.0)) && (t <= tmax)) { hit = 1; }
    aether_c_f32_vec4_t out;
    out.v[0] = hit ? ((aether_c_f32_t)1.0) : ((aether_c_f32_t)0.0);
    out.v[1] = t;
    out.v[2] = u;
    out.v[3] = v;
    return out;
}

/* aether-c: ray_aabb () f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_ray_aabb(aether_c_f32_vec3_t o, aether_c_f32_vec3_t d, aether_c_f32_vec3_t lo, aether_c_f32_vec3_t hi, aether_c_f32_t tmax)
{
    int ok0 = 0;
    if ((d.v[0] > ((aether_c_f32_t)0.0)) || (d.v[0] < ((aether_c_f32_t)0.0))) { ok0 = 1; }
    const aether_c_f32_t ds0 = (ok0 != 0) ? d.v[0] : ((aether_c_f32_t)1.0);
    const aether_c_f32_t inv0 = (ok0 != 0) ? (((aether_c_f32_t)1.0) / ds0) : copysignf((aether_c_f32_t)1e18, d.v[0]);
    const aether_c_f32_t a0 = ((lo.v[0] - o.v[0]) * inv0);
    const aether_c_f32_t b0 = ((hi.v[0] - o.v[0]) * inv0);
    const aether_c_f32_t n0 = (a0 < b0) ? a0 : b0;
    const aether_c_f32_t f0 = (a0 < b0) ? b0 : a0;
    int ok1 = 0;
    if ((d.v[1] > ((aether_c_f32_t)0.0)) || (d.v[1] < ((aether_c_f32_t)0.0))) { ok1 = 1; }
    const aether_c_f32_t ds1 = (ok1 != 0) ? d.v[1] : ((aether_c_f32_t)1.0);
    const aether_c_f32_t inv1 = (ok1 != 0) ? (((aether_c_f32_t)1.0) / ds1) : copysignf((aether_c_f32_t)1e18, d.v[1]);
    const aether_c_f32_t a1 = ((lo.v[1] - o.v[1]) * inv1);
    const aether_c_f32_t b1 = ((hi.v[1] - o.v[1]) * inv1);
    const aether_c_f32_t n1 = (a1 < b1) ? a1 : b1;
    const aether_c_f32_t f1 = (a1 < b1) ? b1 : a1;
    int ok2 = 0;
    if ((d.v[2] > ((aether_c_f32_t)0.0)) || (d.v[2] < ((aether_c_f32_t)0.0))) { ok2 = 1; }
    const aether_c_f32_t ds2 = (ok2 != 0) ? d.v[2] : ((aether_c_f32_t)1.0);
    const aether_c_f32_t inv2 = (ok2 != 0) ? (((aether_c_f32_t)1.0) / ds2) : copysignf((aether_c_f32_t)1e18, d.v[2]);
    const aether_c_f32_t a2 = ((lo.v[2] - o.v[2]) * inv2);
    const aether_c_f32_t b2 = ((hi.v[2] - o.v[2]) * inv2);
    const aether_c_f32_t n2 = (a2 < b2) ? a2 : b2;
    const aether_c_f32_t f2 = (a2 < b2) ? b2 : a2;
    const aether_c_f32_t tin1 = (n1 > n0) ? n1 : n0;
    const aether_c_f32_t tout1 = (f1 < f0) ? f1 : f0;
    const aether_c_f32_t tin = (n2 > tin1) ? n2 : tin1;
    const aether_c_f32_t tout = (f2 < tout1) ? f2 : tout1;
    int hit = 0;
    if ((tin <= tout) && (tout >= ((aether_c_f32_t)0.0)) && (tin <= tmax)) { hit = 1; }
    aether_c_f32_vec4_t out;
    out.v[0] = hit ? ((aether_c_f32_t)1.0) : ((aether_c_f32_t)0.0);
    out.v[1] = tin;
    out.v[2] = tout;
    out.v[3] = ((aether_c_f32_t)0.0);
    return out;
}

/* aether-c: ray_sphere () f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_ray_sphere(aether_c_f32_vec3_t o, aether_c_f32_vec3_t d, aether_c_f32_vec3_t c, aether_c_f32_t r, aether_c_f32_t tmax)
{
    const aether_c_f32_t d0 = d.v[0];
    const aether_c_f32_t d1 = d.v[1];
    const aether_c_f32_t d2 = d.v[2];
    const aether_c_f32_t oc0 = (o.v[0] - c.v[0]);
    const aether_c_f32_t oc1 = (o.v[1] - c.v[1]);
    const aether_c_f32_t oc2 = (o.v[2] - c.v[2]);
    const aether_c_f32_t qa = (((d0 * d0) + (d1 * d1)) + (d2 * d2));
    const aether_c_f32_t hb = (((oc0 * d0) + (oc1 * d1)) + (oc2 * d2));
    const aether_c_f32_t qc = ((((oc0 * oc0) + (oc1 * oc1)) + (oc2 * oc2)) - (r * r));
    const aether_c_f32_t disc = ((hb * hb) - (qa * qc));
    int ok = 0;
    if ((qa > ((aether_c_f32_t)0.0)) && (disc >= ((aether_c_f32_t)0.0))) { ok = 1; }
    const aether_c_f32_t qas = (qa > ((aether_c_f32_t)0.0)) ? qa : ((aether_c_f32_t)1.0);
    const aether_c_f32_t ds = (ok != 0) ? disc : ((aether_c_f32_t)1.0);
    const aether_c_f32_t sq = sqrtf(ds);
    const aether_c_f32_t inv = (((aether_c_f32_t)1.0) / qas);
    const aether_c_f32_t t0 = (ok != 0) ? (((-hb) - sq) * inv) : ((aether_c_f32_t)0.0);
    const aether_c_f32_t t1 = (ok != 0) ? (((-hb) + sq) * inv) : ((aether_c_f32_t)0.0);
    int hit = 0;
    if (ok && (t1 >= ((aether_c_f32_t)0.0)) && (t0 <= tmax)) { hit = 1; }
    aether_c_f32_vec4_t out;
    out.v[0] = hit ? ((aether_c_f32_t)1.0) : ((aether_c_f32_t)0.0);
    out.v[1] = t0;
    out.v[2] = t1;
    out.v[3] = ((aether_c_f32_t)0.0);
    return out;
}
// ---8<--- CORE END ---8<---
