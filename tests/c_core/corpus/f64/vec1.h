// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 vec1 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = a303909cb660eba7cc6da9648f11fd29) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_VEC1_T
#define AETHER_C_F64_VEC1_T
typedef struct { aether_c_f64_t v[1]; } aether_c_f64_vec1_t;
#endif

/* aether-c: vec_dot (1,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec1_dot(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    return (a.v[0] * b.v[0]);
}

/* aether-c: vec_norm (1,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec1_norm(aether_c_f64_vec1_t a)
{
    return sqrt((a.v[0] * a.v[0]));
}

/* aether-c: vec_sum (1,) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_vec1_sum(aether_c_f64_vec1_t a)
{
    return a.v[0];
}

/* aether-c: vec_add (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_add(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    return out;
}

/* aether-c: vec_sub (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_sub(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    return out;
}

/* aether-c: vec_mul (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_mul(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    return out;
}

/* aether-c: vec_cwise_div (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_cwise_div(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    return out;
}

/* aether-c: vec_scale (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_scale(aether_c_f64_vec1_t a, aether_c_f64_t s)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (s * a.v[0]);
    return out;
}

/* aether-c: vec_div_s (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_div_s(aether_c_f64_vec1_t a, aether_c_f64_t s)
{
    aether_c_f64_vec1_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    return out;
}

/* aether-c: vec_min (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_min(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = fmin(a.v[0], b.v[0]);
    return out;
}

/* aether-c: vec_max (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_max(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = fmax(a.v[0], b.v[0]);
    return out;
}

/* aether-c: vec_pow (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_pow(aether_c_f64_vec1_t a, aether_c_f64_vec1_t b)
{
    aether_c_f64_vec1_t out;
    out.v[0] = pow(a.v[0], b.v[0]);
    return out;
}

/* aether-c: vec_neg (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_neg(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = (a.v[0] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: vec_abs (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_abs(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = fabs(a.v[0]);
    return out;
}

/* aether-c: vec_sqrt (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_sqrt(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = sqrt(a.v[0]);
    return out;
}

/* aether-c: vec_rsqrt (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_rsqrt(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = ((aether_c_f64_t)1.0 / sqrt(a.v[0]));
    return out;
}

/* aether-c: vec_exp (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_exp(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = exp(a.v[0]);
    return out;
}

/* aether-c: vec_log (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_log(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = log(a.v[0]);
    return out;
}

/* aether-c: vec_sin (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_sin(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = sin(a.v[0]);
    return out;
}

/* aether-c: vec_cos (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_cos(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = cos(a.v[0]);
    return out;
}

/* aether-c: vec_tan (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_tan(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = tan(a.v[0]);
    return out;
}

/* aether-c: vec_tanh (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_tanh(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = tanh(a.v[0]);
    return out;
}

/* aether-c: vec_asin (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_asin(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = asin(a.v[0]);
    return out;
}

/* aether-c: vec_acos (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_acos(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = acos(a.v[0]);
    return out;
}

/* aether-c: vec_atan (1,) f64 aether-c/1 */
static inline aether_c_f64_vec1_t aether_c_f64_vec1_atan(aether_c_f64_vec1_t a)
{
    aether_c_f64_vec1_t out;
    out.v[0] = atan(a.v[0]);
    return out;
}
// ---8<--- CORE END ---8<---
