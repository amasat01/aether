// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 vec2 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = c2bb17e29c667abb607457a07c410221) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC2_T
#define AETHER_C_F64_VEC2_T
typedef struct { aether_c_f64_t v[2]; } aether_c_f64_vec2_t;
#endif

#ifndef AETHER_C_F64_VEC3_T
#define AETHER_C_F64_VEC3_T
typedef struct { aether_c_f64_t v[3]; } aether_c_f64_vec3_t;
#endif

#ifndef AETHER_C_F64_MAT2X3_T
#define AETHER_C_F64_MAT2X3_T
typedef struct { aether_c_f64_t m[2][3]; } aether_c_f64_mat2x3_t;
#endif

/* aether-c: vec_dot (2,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec2_dot(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    return ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0]));
}

/* aether-c: vec_norm (2,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec2_norm(aether_c_f64_vec2_t a)
{
    return sqrt(((a.v[1] * a.v[1]) + (a.v[0] * a.v[0])));
}

/* aether-c: vec_sum (2,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec2_sum(aether_c_f64_vec2_t a)
{
    return (a.v[1] + a.v[0]);
}

/* aether-c: vec_add (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_add(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    return out;
}

/* aether-c: vec_sub (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_sub(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    return out;
}

/* aether-c: vec_mul (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_mul(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    return out;
}

/* aether-c: vec_cwise_div (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_cwise_div(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    return out;
}

/* aether-c: vec_scale (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_scale(aether_c_f64_vec2_t a, aether_c_f64_t s)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    return out;
}

/* aether-c: vec_div_s (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_div_s(aether_c_f64_vec2_t a, aether_c_f64_t s)
{
    aether_c_f64_vec2_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    return out;
}

/* aether-c: vec_min (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_min(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = fmin(a.v[0], b.v[0]);
    out.v[1] = fmin(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_max (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_max(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = fmax(a.v[0], b.v[0]);
    out.v[1] = fmax(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_pow (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_pow(aether_c_f64_vec2_t a, aether_c_f64_vec2_t b)
{
    aether_c_f64_vec2_t out;
    out.v[0] = pow(a.v[0], b.v[0]);
    out.v[1] = pow(a.v[1], b.v[1]);
    return out;
}

/* aether-c: vec_neg (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_neg(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = (a.v[0] * (aether_c_f64_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: vec_abs (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_abs(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = fabs(a.v[0]);
    out.v[1] = fabs(a.v[1]);
    return out;
}

/* aether-c: vec_sqrt (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_sqrt(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = sqrt(a.v[0]);
    out.v[1] = sqrt(a.v[1]);
    return out;
}

/* aether-c: vec_rsqrt (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_rsqrt(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = ((aether_c_f64_t)1.0 / sqrt(a.v[0]));
    out.v[1] = ((aether_c_f64_t)1.0 / sqrt(a.v[1]));
    return out;
}

/* aether-c: vec_exp (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_exp(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = exp(a.v[0]);
    out.v[1] = exp(a.v[1]);
    return out;
}

/* aether-c: vec_log (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_log(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = log(a.v[0]);
    out.v[1] = log(a.v[1]);
    return out;
}

/* aether-c: vec_sin (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_sin(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = sin(a.v[0]);
    out.v[1] = sin(a.v[1]);
    return out;
}

/* aether-c: vec_cos (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_cos(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = cos(a.v[0]);
    out.v[1] = cos(a.v[1]);
    return out;
}

/* aether-c: vec_tan (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_tan(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = tan(a.v[0]);
    out.v[1] = tan(a.v[1]);
    return out;
}

/* aether-c: vec_tanh (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_tanh(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = tanh(a.v[0]);
    out.v[1] = tanh(a.v[1]);
    return out;
}

/* aether-c: vec_asin (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_asin(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = asin(a.v[0]);
    out.v[1] = asin(a.v[1]);
    return out;
}

/* aether-c: vec_acos (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_acos(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = acos(a.v[0]);
    out.v[1] = acos(a.v[1]);
    return out;
}

/* aether-c: vec_atan (2,) f64 aether-c/1 */
static inline aether_c_f64_vec2_t aether_c_f64_vec2_atan(aether_c_f64_vec2_t a)
{
    aether_c_f64_vec2_t out;
    out.v[0] = atan(a.v[0]);
    out.v[1] = atan(a.v[1]);
    return out;
}

/* aether-c: vec_outer (2,) f64 aether-c/1 */
static inline aether_c_f64_mat2x3_t aether_c_f64_vec2_outer_vec3(aether_c_f64_vec2_t u, aether_c_f64_vec3_t v)
{
    aether_c_f64_mat2x3_t out;
    out.m[0][0] = (u.v[0] * v.v[0]);
    out.m[0][1] = (u.v[0] * v.v[1]);
    out.m[0][2] = (u.v[0] * v.v[2]);
    out.m[1][0] = (u.v[1] * v.v[0]);
    out.m[1][1] = (u.v[1] * v.v[1]);
    out.m[1][2] = (u.v[1] * v.v[2]);
    return out;
}
// ---8<--- CORE END ---8<---
