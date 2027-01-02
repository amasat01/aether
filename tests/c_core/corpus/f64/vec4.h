// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 vec4 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 17335e738d8194565e4f4a69b2df0677) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC4_T
#define AETHER_C_F64_VEC4_T
typedef struct { aether_c_f64_t v[4]; } aether_c_f64_vec4_t;
#endif

/* aether-c: vec_dot (4,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec4_dot(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    return ((a.v[3] * b.v[3]) + ((a.v[2] * b.v[2]) + ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0]))));
}

/* aether-c: vec_norm (4,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec4_norm(aether_c_f64_vec4_t a)
{
    return sqrt(((a.v[3] * a.v[3]) + ((a.v[2] * a.v[2]) + ((a.v[1] * a.v[1]) + (a.v[0] * a.v[0])))));
}

/* aether-c: vec_sum (4,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec4_sum(aether_c_f64_vec4_t a)
{
    return (a.v[3] + (a.v[2] + (a.v[1] + a.v[0])));
}

/* aether-c: vec_add (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_add(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    out.v[2] = (a.v[2] + b.v[2]);
    out.v[3] = (a.v[3] + b.v[3]);
    return out;
}

/* aether-c: vec_sub (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_sub(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    out.v[2] = (a.v[2] - b.v[2]);
    out.v[3] = (a.v[3] - b.v[3]);
    return out;
}

/* aether-c: vec_mul (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_mul(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    out.v[2] = (a.v[2] * b.v[2]);
    out.v[3] = (a.v[3] * b.v[3]);
    return out;
}

/* aether-c: vec_cwise_div (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_cwise_div(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    out.v[2] = (a.v[2] / b.v[2]);
    out.v[3] = (a.v[3] / b.v[3]);
    return out;
}

/* aether-c: vec_scale (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_scale(aether_c_f64_vec4_t a, aether_c_f64_t s)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    out.v[2] = (s * a.v[2]);
    out.v[3] = (s * a.v[3]);
    return out;
}

/* aether-c: vec_div_s (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_div_s(aether_c_f64_vec4_t a, aether_c_f64_t s)
{
    aether_c_f64_vec4_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    out.v[2] = (r * a.v[2]);
    out.v[3] = (r * a.v[3]);
    return out;
}

/* aether-c: vec_min (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_min(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = fmin(a.v[0], b.v[0]);
    out.v[1] = fmin(a.v[1], b.v[1]);
    out.v[2] = fmin(a.v[2], b.v[2]);
    out.v[3] = fmin(a.v[3], b.v[3]);
    return out;
}

/* aether-c: vec_max (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_max(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = fmax(a.v[0], b.v[0]);
    out.v[1] = fmax(a.v[1], b.v[1]);
    out.v[2] = fmax(a.v[2], b.v[2]);
    out.v[3] = fmax(a.v[3], b.v[3]);
    return out;
}

/* aether-c: vec_pow (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_pow(aether_c_f64_vec4_t a, aether_c_f64_vec4_t b)
{
    aether_c_f64_vec4_t out;
    out.v[0] = pow(a.v[0], b.v[0]);
    out.v[1] = pow(a.v[1], b.v[1]);
    out.v[2] = pow(a.v[2], b.v[2]);
    out.v[3] = pow(a.v[3], b.v[3]);
    return out;
}

/* aether-c: vec_neg (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_neg(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = (a.v[0] * (aether_c_f64_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f64_t)-1.0);
    out.v[2] = (a.v[2] * (aether_c_f64_t)-1.0);
    out.v[3] = (a.v[3] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: vec_abs (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_abs(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = fabs(a.v[0]);
    out.v[1] = fabs(a.v[1]);
    out.v[2] = fabs(a.v[2]);
    out.v[3] = fabs(a.v[3]);
    return out;
}

/* aether-c: vec_sqrt (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_sqrt(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = sqrt(a.v[0]);
    out.v[1] = sqrt(a.v[1]);
    out.v[2] = sqrt(a.v[2]);
    out.v[3] = sqrt(a.v[3]);
    return out;
}

/* aether-c: vec_rsqrt (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_rsqrt(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = ((aether_c_f64_t)1.0 / sqrt(a.v[0]));
    out.v[1] = ((aether_c_f64_t)1.0 / sqrt(a.v[1]));
    out.v[2] = ((aether_c_f64_t)1.0 / sqrt(a.v[2]));
    out.v[3] = ((aether_c_f64_t)1.0 / sqrt(a.v[3]));
    return out;
}

/* aether-c: vec_exp (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_exp(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = exp(a.v[0]);
    out.v[1] = exp(a.v[1]);
    out.v[2] = exp(a.v[2]);
    out.v[3] = exp(a.v[3]);
    return out;
}

/* aether-c: vec_log (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_log(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = log(a.v[0]);
    out.v[1] = log(a.v[1]);
    out.v[2] = log(a.v[2]);
    out.v[3] = log(a.v[3]);
    return out;
}

/* aether-c: vec_sin (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_sin(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = sin(a.v[0]);
    out.v[1] = sin(a.v[1]);
    out.v[2] = sin(a.v[2]);
    out.v[3] = sin(a.v[3]);
    return out;
}

/* aether-c: vec_cos (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_cos(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = cos(a.v[0]);
    out.v[1] = cos(a.v[1]);
    out.v[2] = cos(a.v[2]);
    out.v[3] = cos(a.v[3]);
    return out;
}

/* aether-c: vec_tan (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_tan(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = tan(a.v[0]);
    out.v[1] = tan(a.v[1]);
    out.v[2] = tan(a.v[2]);
    out.v[3] = tan(a.v[3]);
    return out;
}

/* aether-c: vec_tanh (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_tanh(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = tanh(a.v[0]);
    out.v[1] = tanh(a.v[1]);
    out.v[2] = tanh(a.v[2]);
    out.v[3] = tanh(a.v[3]);
    return out;
}

/* aether-c: vec_asin (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_asin(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = asin(a.v[0]);
    out.v[1] = asin(a.v[1]);
    out.v[2] = asin(a.v[2]);
    out.v[3] = asin(a.v[3]);
    return out;
}

/* aether-c: vec_acos (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_acos(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = acos(a.v[0]);
    out.v[1] = acos(a.v[1]);
    out.v[2] = acos(a.v[2]);
    out.v[3] = acos(a.v[3]);
    return out;
}

/* aether-c: vec_atan (4,) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_vec4_atan(aether_c_f64_vec4_t a)
{
    aether_c_f64_vec4_t out;
    out.v[0] = atan(a.v[0]);
    out.v[1] = atan(a.v[1]);
    out.v[2] = atan(a.v[2]);
    out.v[3] = atan(a.v[3]);
    return out;
}
// ---8<--- CORE END ---8<---
