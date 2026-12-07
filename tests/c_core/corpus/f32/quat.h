// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 quat -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = eaf06367158d768a921ce175f8d3cadf) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_VEC4_T
#define AETHER_C_F32_VEC4_T
typedef struct { aether_c_f32_t v[4]; } aether_c_f32_vec4_t;
#endif

#ifndef AETHER_C_F32_VEC3_T
#define AETHER_C_F32_VEC3_T
typedef struct { aether_c_f32_t v[3]; } aether_c_f32_vec3_t;
#endif

/* aether-c: quat_mul (4,) f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_quat_mul(aether_c_f32_vec4_t l, aether_c_f32_vec4_t r)
{
    aether_c_f32_vec4_t out;
    out.v[0] = ((((l.v[0] * r.v[0]) - (l.v[1] * r.v[1])) - (l.v[2] * r.v[2])) - (l.v[3] * r.v[3]));
    out.v[1] = ((((l.v[0] * r.v[1]) + (l.v[1] * r.v[0])) + (l.v[2] * r.v[3])) - (l.v[3] * r.v[2]));
    out.v[2] = ((((l.v[0] * r.v[2]) - (l.v[1] * r.v[3])) + (l.v[2] * r.v[0])) + (l.v[3] * r.v[1]));
    out.v[3] = ((((l.v[0] * r.v[3]) + (l.v[1] * r.v[2])) - (l.v[2] * r.v[1])) + (l.v[3] * r.v[0]));
    return out;
}

/* aether-c: quat_conj (4,) f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_quat_conj(aether_c_f32_vec4_t q)
{
    aether_c_f32_vec4_t out;
    out.v[0] = q.v[0];
    out.v[1] = (q.v[1] * (aether_c_f32_t)-1.0);
    out.v[2] = (q.v[2] * (aether_c_f32_t)-1.0);
    out.v[3] = (q.v[3] * (aether_c_f32_t)-1.0);
    return out;
}

/* aether-c: quat_recip (4,) f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_quat_recip(aether_c_f32_vec4_t q)
{
    const aether_c_f32_t r = ((aether_c_f32_t)1.0 / ((q.v[3] * q.v[3]) + ((q.v[2] * q.v[2]) + ((q.v[1] * q.v[1]) + (q.v[0] * q.v[0])))));
    aether_c_f32_vec4_t out;
    out.v[0] = (r * q.v[0]);
    out.v[1] = (r * (q.v[1] * (aether_c_f32_t)-1.0));
    out.v[2] = (r * (q.v[2] * (aether_c_f32_t)-1.0));
    out.v[3] = (r * (q.v[3] * (aether_c_f32_t)-1.0));
    return out;
}

/* aether-c: quat_rotate (4,) f32 aether-c/1 */
static inline aether_c_f32_vec3_t aether_c_f32_quat_rotate(aether_c_f32_vec4_t q, aether_c_f32_vec3_t v)
{
    const aether_c_f32_t tx = ((aether_c_f32_t)2.0 * ((q.v[2] * v.v[2]) - (q.v[3] * v.v[1])));
    const aether_c_f32_t ty = ((aether_c_f32_t)2.0 * ((q.v[3] * v.v[0]) - (q.v[1] * v.v[2])));
    const aether_c_f32_t tz = ((aether_c_f32_t)2.0 * ((q.v[1] * v.v[1]) - (q.v[2] * v.v[0])));
    aether_c_f32_vec3_t out;
    out.v[0] = ((v.v[0] + (q.v[0] * tx)) + ((q.v[2] * tz) - (q.v[3] * ty)));
    out.v[1] = ((v.v[1] + (q.v[0] * ty)) + ((q.v[3] * tx) - (q.v[1] * tz)));
    out.v[2] = ((v.v[2] + (q.v[0] * tz)) + ((q.v[1] * ty) - (q.v[2] * tx)));
    return out;
}

/* aether-c: quat_as_pure (4,) f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_quat_as_pure(aether_c_f32_vec3_t v)
{
    aether_c_f32_vec4_t out;
    out.v[0] = (aether_c_f32_t)0.0;
    out.v[1] = v.v[0];
    out.v[2] = v.v[1];
    out.v[3] = v.v[2];
    return out;
}

/* aether-c: quat_as_vec3 (4,) f32 aether-c/1 */
static inline aether_c_f32_vec3_t aether_c_f32_quat_as_vec3(aether_c_f32_vec4_t q)
{
    aether_c_f32_vec3_t out;
    out.v[0] = q.v[1];
    out.v[1] = q.v[2];
    out.v[2] = q.v[3];
    return out;
}
// ---8<--- CORE END ---8<---
