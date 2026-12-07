// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 vec6 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 736a43db6347a504e7746c4a74e30553) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC6_T
#define AETHER_C_F64_VEC6_T
typedef struct { aether_c_f64_t v[6]; } aether_c_f64_vec6_t;
#endif

/* aether-c: vec_dot (6,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec6_dot(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    return ((a.v[5] * b.v[5]) + ((a.v[4] * b.v[4]) + ((a.v[3] * b.v[3]) + ((a.v[2] * b.v[2]) + ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0]))))));
}

/* aether-c: vec_norm (6,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec6_norm(aether_c_f64_vec6_t a)
{
    return sqrt(((a.v[5] * a.v[5]) + ((a.v[4] * a.v[4]) + ((a.v[3] * a.v[3]) + ((a.v[2] * a.v[2]) + ((a.v[1] * a.v[1]) + (a.v[0] * a.v[0])))))));
}

/* aether-c: vec_sum (6,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec6_sum(aether_c_f64_vec6_t a)
{
    return (a.v[5] + (a.v[4] + (a.v[3] + (a.v[2] + (a.v[1] + a.v[0])))));
}

/* aether-c: vec_add (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_add(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    out.v[2] = (a.v[2] + b.v[2]);
    out.v[3] = (a.v[3] + b.v[3]);
    out.v[4] = (a.v[4] + b.v[4]);
    out.v[5] = (a.v[5] + b.v[5]);
    return out;
}

/* aether-c: vec_sub (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_sub(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    out.v[2] = (a.v[2] - b.v[2]);
    out.v[3] = (a.v[3] - b.v[3]);
    out.v[4] = (a.v[4] - b.v[4]);
    out.v[5] = (a.v[5] - b.v[5]);
    return out;
}

/* aether-c: vec_mul (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_mul(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    out.v[2] = (a.v[2] * b.v[2]);
    out.v[3] = (a.v[3] * b.v[3]);
    out.v[4] = (a.v[4] * b.v[4]);
    out.v[5] = (a.v[5] * b.v[5]);
    return out;
}

/* aether-c: vec_cwise_div (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_cwise_div(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    out.v[2] = (a.v[2] / b.v[2]);
    out.v[3] = (a.v[3] / b.v[3]);
    out.v[4] = (a.v[4] / b.v[4]);
    out.v[5] = (a.v[5] / b.v[5]);
    return out;
}

/* aether-c: vec_scale (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_scale(aether_c_f64_vec6_t a, aether_c_f64_t s)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    out.v[2] = (s * a.v[2]);
    out.v[3] = (s * a.v[3]);
    out.v[4] = (s * a.v[4]);
    out.v[5] = (s * a.v[5]);
    return out;
}

/* aether-c: vec_div_s (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_div_s(aether_c_f64_vec6_t a, aether_c_f64_t s)
{
    aether_c_f64_vec6_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    out.v[2] = (r * a.v[2]);
    out.v[3] = (r * a.v[3]);
    out.v[4] = (r * a.v[4]);
    out.v[5] = (r * a.v[5]);
    return out;
}

/* aether-c: vec_min (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_min(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = fmin(a.v[0], b.v[0]);
    out.v[1] = fmin(a.v[1], b.v[1]);
    out.v[2] = fmin(a.v[2], b.v[2]);
    out.v[3] = fmin(a.v[3], b.v[3]);
    out.v[4] = fmin(a.v[4], b.v[4]);
    out.v[5] = fmin(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_max (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_max(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = fmax(a.v[0], b.v[0]);
    out.v[1] = fmax(a.v[1], b.v[1]);
    out.v[2] = fmax(a.v[2], b.v[2]);
    out.v[3] = fmax(a.v[3], b.v[3]);
    out.v[4] = fmax(a.v[4], b.v[4]);
    out.v[5] = fmax(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_pow (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_pow(aether_c_f64_vec6_t a, aether_c_f64_vec6_t b)
{
    aether_c_f64_vec6_t out;
    out.v[0] = pow(a.v[0], b.v[0]);
    out.v[1] = pow(a.v[1], b.v[1]);
    out.v[2] = pow(a.v[2], b.v[2]);
    out.v[3] = pow(a.v[3], b.v[3]);
    out.v[4] = pow(a.v[4], b.v[4]);
    out.v[5] = pow(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_neg (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_neg(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = (a.v[0] * (aether_c_f64_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f64_t)-1.0);
    out.v[2] = (a.v[2] * (aether_c_f64_t)-1.0);
    out.v[3] = (a.v[3] * (aether_c_f64_t)-1.0);
    out.v[4] = (a.v[4] * (aether_c_f64_t)-1.0);
    out.v[5] = (a.v[5] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: vec_abs (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_abs(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = fabs(a.v[0]);
    out.v[1] = fabs(a.v[1]);
    out.v[2] = fabs(a.v[2]);
    out.v[3] = fabs(a.v[3]);
    out.v[4] = fabs(a.v[4]);
    out.v[5] = fabs(a.v[5]);
    return out;
}

/* aether-c: vec_sqrt (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_sqrt(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = sqrt(a.v[0]);
    out.v[1] = sqrt(a.v[1]);
    out.v[2] = sqrt(a.v[2]);
    out.v[3] = sqrt(a.v[3]);
    out.v[4] = sqrt(a.v[4]);
    out.v[5] = sqrt(a.v[5]);
    return out;
}

/* aether-c: vec_rsqrt (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_rsqrt(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = ((aether_c_f64_t)1.0 / sqrt(a.v[0]));
    out.v[1] = ((aether_c_f64_t)1.0 / sqrt(a.v[1]));
    out.v[2] = ((aether_c_f64_t)1.0 / sqrt(a.v[2]));
    out.v[3] = ((aether_c_f64_t)1.0 / sqrt(a.v[3]));
    out.v[4] = ((aether_c_f64_t)1.0 / sqrt(a.v[4]));
    out.v[5] = ((aether_c_f64_t)1.0 / sqrt(a.v[5]));
    return out;
}

/* aether-c: vec_exp (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_exp(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = exp(a.v[0]);
    out.v[1] = exp(a.v[1]);
    out.v[2] = exp(a.v[2]);
    out.v[3] = exp(a.v[3]);
    out.v[4] = exp(a.v[4]);
    out.v[5] = exp(a.v[5]);
    return out;
}

/* aether-c: vec_log (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_log(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = log(a.v[0]);
    out.v[1] = log(a.v[1]);
    out.v[2] = log(a.v[2]);
    out.v[3] = log(a.v[3]);
    out.v[4] = log(a.v[4]);
    out.v[5] = log(a.v[5]);
    return out;
}

/* aether-c: vec_sin (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_sin(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = sin(a.v[0]);
    out.v[1] = sin(a.v[1]);
    out.v[2] = sin(a.v[2]);
    out.v[3] = sin(a.v[3]);
    out.v[4] = sin(a.v[4]);
    out.v[5] = sin(a.v[5]);
    return out;
}

/* aether-c: vec_cos (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_cos(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = cos(a.v[0]);
    out.v[1] = cos(a.v[1]);
    out.v[2] = cos(a.v[2]);
    out.v[3] = cos(a.v[3]);
    out.v[4] = cos(a.v[4]);
    out.v[5] = cos(a.v[5]);
    return out;
}

/* aether-c: vec_tan (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_tan(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = tan(a.v[0]);
    out.v[1] = tan(a.v[1]);
    out.v[2] = tan(a.v[2]);
    out.v[3] = tan(a.v[3]);
    out.v[4] = tan(a.v[4]);
    out.v[5] = tan(a.v[5]);
    return out;
}

/* aether-c: vec_tanh (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_tanh(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = tanh(a.v[0]);
    out.v[1] = tanh(a.v[1]);
    out.v[2] = tanh(a.v[2]);
    out.v[3] = tanh(a.v[3]);
    out.v[4] = tanh(a.v[4]);
    out.v[5] = tanh(a.v[5]);
    return out;
}

/* aether-c: vec_asin (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_asin(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = asin(a.v[0]);
    out.v[1] = asin(a.v[1]);
    out.v[2] = asin(a.v[2]);
    out.v[3] = asin(a.v[3]);
    out.v[4] = asin(a.v[4]);
    out.v[5] = asin(a.v[5]);
    return out;
}

/* aether-c: vec_acos (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_acos(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = acos(a.v[0]);
    out.v[1] = acos(a.v[1]);
    out.v[2] = acos(a.v[2]);
    out.v[3] = acos(a.v[3]);
    out.v[4] = acos(a.v[4]);
    out.v[5] = acos(a.v[5]);
    return out;
}

/* aether-c: vec_atan (6,) f64 aether-c/1 */
static inline aether_c_f64_vec6_t aether_c_f64_vec6_atan(aether_c_f64_vec6_t a)
{
    aether_c_f64_vec6_t out;
    out.v[0] = atan(a.v[0]);
    out.v[1] = atan(a.v[1]);
    out.v[2] = atan(a.v[2]);
    out.v[3] = atan(a.v[3]);
    out.v[4] = atan(a.v[4]);
    out.v[5] = atan(a.v[5]);
    return out;
}
// ---8<--- CORE END ---8<---
