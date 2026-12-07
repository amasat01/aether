// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 vec3 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 61d2cc34b59a3a8f2b6d56ec64ccebcb) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC3_T
#define AETHER_C_F64_VEC3_T
typedef struct { aether_c_f64_t v[3]; } aether_c_f64_vec3_t;
#endif

#ifndef AETHER_C_F64_MAT3X3_T
#define AETHER_C_F64_MAT3X3_T
typedef struct { aether_c_f64_t m[3][3]; } aether_c_f64_mat3x3_t;
#endif

/* aether-c: vec_dot (3,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec3_dot(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    return ((a.v[2] * b.v[2]) + ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0])));
}

/* aether-c: vec_norm (3,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec3_norm(aether_c_f64_vec3_t a)
{
    return sqrt(((a.v[2] * a.v[2]) + ((a.v[1] * a.v[1]) + (a.v[0] * a.v[0]))));
}

/* aether-c: vec_sum (3,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec3_sum(aether_c_f64_vec3_t a)
{
    return (a.v[2] + (a.v[1] + a.v[0]));
}

/* aether-c: vec_cross (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_cross(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = ((a.v[1] * b.v[2]) - (a.v[2] * b.v[1]));
    out.v[1] = ((a.v[2] * b.v[0]) - (a.v[0] * b.v[2]));
    out.v[2] = ((a.v[0] * b.v[1]) - (a.v[1] * b.v[0]));
    return out;
}

/* aether-c: vec_add (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_add(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    out.v[2] = (a.v[2] + b.v[2]);
    return out;
}

/* aether-c: vec_sub (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_sub(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    out.v[2] = (a.v[2] - b.v[2]);
    return out;
}

/* aether-c: vec_mul (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_mul(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    out.v[2] = (a.v[2] * b.v[2]);
    return out;
}

/* aether-c: vec_cwise_div (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_cwise_div(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    out.v[2] = (a.v[2] / b.v[2]);
    return out;
}

/* aether-c: vec_scale (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_scale(aether_c_f64_vec3_t a, aether_c_f64_t s)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    out.v[2] = (s * a.v[2]);
    return out;
}

/* aether-c: vec_div_s (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_div_s(aether_c_f64_vec3_t a, aether_c_f64_t s)
{
    aether_c_f64_vec3_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    out.v[2] = (r * a.v[2]);
    return out;
}

/* aether-c: vec_min (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_min(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = fmin(a.v[0], b.v[0]);
    out.v[1] = fmin(a.v[1], b.v[1]);
    out.v[2] = fmin(a.v[2], b.v[2]);
    return out;
}

/* aether-c: vec_max (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_max(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = fmax(a.v[0], b.v[0]);
    out.v[1] = fmax(a.v[1], b.v[1]);
    out.v[2] = fmax(a.v[2], b.v[2]);
    return out;
}

/* aether-c: vec_pow (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_pow(aether_c_f64_vec3_t a, aether_c_f64_vec3_t b)
{
    aether_c_f64_vec3_t out;
    out.v[0] = pow(a.v[0], b.v[0]);
    out.v[1] = pow(a.v[1], b.v[1]);
    out.v[2] = pow(a.v[2], b.v[2]);
    return out;
}

/* aether-c: vec_neg (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_neg(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = (a.v[0] * (aether_c_f64_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f64_t)-1.0);
    out.v[2] = (a.v[2] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: vec_abs (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_abs(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = fabs(a.v[0]);
    out.v[1] = fabs(a.v[1]);
    out.v[2] = fabs(a.v[2]);
    return out;
}

/* aether-c: vec_sqrt (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_sqrt(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = sqrt(a.v[0]);
    out.v[1] = sqrt(a.v[1]);
    out.v[2] = sqrt(a.v[2]);
    return out;
}

/* aether-c: vec_rsqrt (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_rsqrt(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = ((aether_c_f64_t)1.0 / sqrt(a.v[0]));
    out.v[1] = ((aether_c_f64_t)1.0 / sqrt(a.v[1]));
    out.v[2] = ((aether_c_f64_t)1.0 / sqrt(a.v[2]));
    return out;
}

/* aether-c: vec_exp (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_exp(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = exp(a.v[0]);
    out.v[1] = exp(a.v[1]);
    out.v[2] = exp(a.v[2]);
    return out;
}

/* aether-c: vec_log (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_log(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = log(a.v[0]);
    out.v[1] = log(a.v[1]);
    out.v[2] = log(a.v[2]);
    return out;
}

/* aether-c: vec_sin (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_sin(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = sin(a.v[0]);
    out.v[1] = sin(a.v[1]);
    out.v[2] = sin(a.v[2]);
    return out;
}

/* aether-c: vec_cos (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_cos(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = cos(a.v[0]);
    out.v[1] = cos(a.v[1]);
    out.v[2] = cos(a.v[2]);
    return out;
}

/* aether-c: vec_tan (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_tan(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = tan(a.v[0]);
    out.v[1] = tan(a.v[1]);
    out.v[2] = tan(a.v[2]);
    return out;
}

/* aether-c: vec_tanh (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_tanh(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = tanh(a.v[0]);
    out.v[1] = tanh(a.v[1]);
    out.v[2] = tanh(a.v[2]);
    return out;
}

/* aether-c: vec_asin (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_asin(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = asin(a.v[0]);
    out.v[1] = asin(a.v[1]);
    out.v[2] = asin(a.v[2]);
    return out;
}

/* aether-c: vec_acos (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_acos(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = acos(a.v[0]);
    out.v[1] = acos(a.v[1]);
    out.v[2] = acos(a.v[2]);
    return out;
}

/* aether-c: vec_atan (3,) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_vec3_atan(aether_c_f64_vec3_t a)
{
    aether_c_f64_vec3_t out;
    out.v[0] = atan(a.v[0]);
    out.v[1] = atan(a.v[1]);
    out.v[2] = atan(a.v[2]);
    return out;
}

/* aether-c: vec_outer (3,) f64 aether-c/1 */
static inline aether_c_f64_mat3x3_t aether_c_f64_vec3_outer_vec3(aether_c_f64_vec3_t u, aether_c_f64_vec3_t v)
{
    aether_c_f64_mat3x3_t out;
    out.m[0][0] = (u.v[0] * v.v[0]);
    out.m[0][1] = (u.v[0] * v.v[1]);
    out.m[0][2] = (u.v[0] * v.v[2]);
    out.m[1][0] = (u.v[1] * v.v[0]);
    out.m[1][1] = (u.v[1] * v.v[1]);
    out.m[1][2] = (u.v[1] * v.v[2]);
    out.m[2][0] = (u.v[2] * v.v[0]);
    out.m[2][1] = (u.v[2] * v.v[1]);
    out.m[2][2] = (u.v[2] * v.v[2]);
    return out;
}
// ---8<--- CORE END ---8<---
