// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 vec2 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 5971121df823337a01d0e468b631eb06) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_VEC2_T
#define AETHER_C_F32_VEC2_T
typedef struct { aether_c_f32_t v[2]; } aether_c_f32_vec2_t;
#endif

#ifndef AETHER_C_F32_VEC3_T
#define AETHER_C_F32_VEC3_T
typedef struct { aether_c_f32_t v[3]; } aether_c_f32_vec3_t;
#endif

#ifndef AETHER_C_F32_MAT2X3_T
#define AETHER_C_F32_MAT2X3_T
typedef struct { aether_c_f32_t m[2][3]; } aether_c_f32_mat2x3_t;
#endif

/* aether-c: vec_dot (2,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec2_dot(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    return ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0]));
}

/* aether-c: vec_norm (2,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec2_norm(aether_c_f32_vec2_t a)
{
    return sqrtf(((a.v[1] * a.v[1]) + (a.v[0] * a.v[0])));
}

/* aether-c: vec_sum (2,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec2_sum(aether_c_f32_vec2_t a)
{
    return (a.v[1] + a.v[0]);
}

/* aether-c: vec_add (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_add(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    return out;
}

/* aether-c: vec_sub (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_sub(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    return out;
}

/* aether-c: vec_mul (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_mul(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    return out;
}

/* aether-c: vec_cwise_div (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_cwise_div(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    return out;
}

/* aether-c: vec_scale (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_scale(aether_c_f32_vec2_t a, aether_c_f32_t s)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    return out;
}

/* aether-c: vec_div_s (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_div_s(aether_c_f32_vec2_t a, aether_c_f32_t s)
{
    aether_c_f32_vec2_t out;
    const aether_c_f32_t r = ((aether_c_f32_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    return out;
}

/* aether-c: vec_min (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_min(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = fminf(a.v[0], b.v[0]);
    out.v[1] = fminf(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_max (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_max(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = fmaxf(a.v[0], b.v[0]);
    out.v[1] = fmaxf(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_pow (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_pow(aether_c_f32_vec2_t a, aether_c_f32_vec2_t b)
{
    aether_c_f32_vec2_t out;
    out.v[0] = powf(a.v[0], b.v[0]);
    out.v[1] = powf(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_neg (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_neg(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = (a.v[0] * (aether_c_f32_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f32_t)-1.0);
    return out;
}

/* aether-c: vec_abs (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_abs(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = fabsf(a.v[0]);
    out.v[1] = fabsf(a.v[1]);
    return out;
}

/* aether-c: vec_sqrt (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_sqrt(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = sqrtf(a.v[0]);
    out.v[1] = sqrtf(a.v[1]);
    return out;
}

/* aether-c: vec_rsqrt (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_rsqrt(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = ((aether_c_f32_t)1.0 / sqrtf(a.v[0]));
    out.v[1] = ((aether_c_f32_t)1.0 / sqrtf(a.v[1]));
    return out;
}

/* aether-c: vec_exp (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_exp(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = expf(a.v[0]);
    out.v[1] = expf(a.v[1]);
    return out;
}

/* aether-c: vec_log (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_log(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = logf(a.v[0]);
    out.v[1] = logf(a.v[1]);
    return out;
}

/* aether-c: vec_sin (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_sin(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = sinf(a.v[0]);
    out.v[1] = sinf(a.v[1]);
    return out;
}

/* aether-c: vec_cos (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_cos(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = cosf(a.v[0]);
    out.v[1] = cosf(a.v[1]);
    return out;
}

/* aether-c: vec_tan (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_tan(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = tanf(a.v[0]);
    out.v[1] = tanf(a.v[1]);
    return out;
}

/* aether-c: vec_tanh (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_tanh(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = tanhf(a.v[0]);
    out.v[1] = tanhf(a.v[1]);
    return out;
}

/* aether-c: vec_asin (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_asin(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = asinf(a.v[0]);
    out.v[1] = asinf(a.v[1]);
    return out;
}

/* aether-c: vec_acos (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_acos(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = acosf(a.v[0]);
    out.v[1] = acosf(a.v[1]);
    return out;
}

/* aether-c: vec_atan (2,) f32 aether-c/1 */
static inline aether_c_f32_vec2_t aether_c_f32_vec2_atan(aether_c_f32_vec2_t a)
{
    aether_c_f32_vec2_t out;
    out.v[0] = atanf(a.v[0]);
    out.v[1] = atanf(a.v[1]);
    return out;
}

/* aether-c: vec_outer (2,) f32 aether-c/1 */
static inline aether_c_f32_mat2x3_t aether_c_f32_vec2_outer_vec3(aether_c_f32_vec2_t u, aether_c_f32_vec3_t v)
{
    aether_c_f32_mat2x3_t out;
    out.m[0][0] = (u.v[0] * v.v[0]);
    out.m[0][1] = (u.v[0] * v.v[1]);
    out.m[0][2] = (u.v[0] * v.v[2]);
    out.m[1][0] = (u.v[1] * v.v[0]);
    out.m[1][1] = (u.v[1] * v.v[1]);
    out.m[1][2] = (u.v[1] * v.v[2]);
    return out;
}
// ---8<--- CORE END ---8<---
