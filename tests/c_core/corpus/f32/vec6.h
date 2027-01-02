// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 vec6 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = b4555529d8f143e1e4ec65cfe7d7d4a0) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_VEC6_T
#define AETHER_C_F32_VEC6_T
typedef struct { aether_c_f32_t v[6]; } aether_c_f32_vec6_t;
#endif

/* aether-c: vec_dot (6,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec6_dot(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    return ((a.v[5] * b.v[5]) + ((a.v[4] * b.v[4]) + ((a.v[3] * b.v[3]) + ((a.v[2] * b.v[2]) + ((a.v[1] * b.v[1]) + (a.v[0] * b.v[0]))))));
}

/* aether-c: vec_norm (6,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec6_norm(aether_c_f32_vec6_t a)
{
    return sqrtf(((a.v[5] * a.v[5]) + ((a.v[4] * a.v[4]) + ((a.v[3] * a.v[3]) + ((a.v[2] * a.v[2]) + ((a.v[1] * a.v[1]) + (a.v[0] * a.v[0])))))));
}

/* aether-c: vec_sum (6,) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_vec6_sum(aether_c_f32_vec6_t a)
{
    return (a.v[5] + (a.v[4] + (a.v[3] + (a.v[2] + (a.v[1] + a.v[0])))));
}

/* aether-c: vec_add (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_add(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (a.v[0] + b.v[0]);
    out.v[1] = (a.v[1] + b.v[1]);
    out.v[2] = (a.v[2] + b.v[2]);
    out.v[3] = (a.v[3] + b.v[3]);
    out.v[4] = (a.v[4] + b.v[4]);
    out.v[5] = (a.v[5] + b.v[5]);
    return out;
}

/* aether-c: vec_sub (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_sub(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (a.v[0] - b.v[0]);
    out.v[1] = (a.v[1] - b.v[1]);
    out.v[2] = (a.v[2] - b.v[2]);
    out.v[3] = (a.v[3] - b.v[3]);
    out.v[4] = (a.v[4] - b.v[4]);
    out.v[5] = (a.v[5] - b.v[5]);
    return out;
}

/* aether-c: vec_mul (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_mul(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (a.v[0] * b.v[0]);
    out.v[1] = (a.v[1] * b.v[1]);
    out.v[2] = (a.v[2] * b.v[2]);
    out.v[3] = (a.v[3] * b.v[3]);
    out.v[4] = (a.v[4] * b.v[4]);
    out.v[5] = (a.v[5] * b.v[5]);
    return out;
}

/* aether-c: vec_cwise_div (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_cwise_div(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (a.v[0] / b.v[0]);
    out.v[1] = (a.v[1] / b.v[1]);
    out.v[2] = (a.v[2] / b.v[2]);
    out.v[3] = (a.v[3] / b.v[3]);
    out.v[4] = (a.v[4] / b.v[4]);
    out.v[5] = (a.v[5] / b.v[5]);
    return out;
}

/* aether-c: vec_scale (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_scale(aether_c_f32_vec6_t a, aether_c_f32_t s)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (s * a.v[0]);
    out.v[1] = (s * a.v[1]);
    out.v[2] = (s * a.v[2]);
    out.v[3] = (s * a.v[3]);
    out.v[4] = (s * a.v[4]);
    out.v[5] = (s * a.v[5]);
    return out;
}

/* aether-c: vec_div_s (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_div_s(aether_c_f32_vec6_t a, aether_c_f32_t s)
{
    aether_c_f32_vec6_t out;
    const aether_c_f32_t r = ((aether_c_f32_t)1.0 / s);
    out.v[0] = (r * a.v[0]);
    out.v[1] = (r * a.v[1]);
    out.v[2] = (r * a.v[2]);
    out.v[3] = (r * a.v[3]);
    out.v[4] = (r * a.v[4]);
    out.v[5] = (r * a.v[5]);
    return out;
}

/* aether-c: vec_min (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_min(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = fminf(a.v[0], b.v[0]);
    out.v[1] = fminf(a.v[1], b.v[1]);
    out.v[2] = fminf(a.v[2], b.v[2]);
    out.v[3] = fminf(a.v[3], b.v[3]);
    out.v[4] = fminf(a.v[4], b.v[4]);
    out.v[5] = fminf(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_max (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_max(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = fmaxf(a.v[0], b.v[0]);
    out.v[1] = fmaxf(a.v[1], b.v[1]);
    out.v[2] = fmaxf(a.v[2], b.v[2]);
    out.v[3] = fmaxf(a.v[3], b.v[3]);
    out.v[4] = fmaxf(a.v[4], b.v[4]);
    out.v[5] = fmaxf(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_pow (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_pow(aether_c_f32_vec6_t a, aether_c_f32_vec6_t b)
{
    aether_c_f32_vec6_t out;
    out.v[0] = powf(a.v[0], b.v[0]);
    out.v[1] = powf(a.v[1], b.v[1]);
    out.v[2] = powf(a.v[2], b.v[2]);
    out.v[3] = powf(a.v[3], b.v[3]);
    out.v[4] = powf(a.v[4], b.v[4]);
    out.v[5] = powf(a.v[5], b.v[5]);
    return out;
}

/* aether-c: vec_neg (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_neg(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = (a.v[0] * (aether_c_f32_t)-1.0);
    out.v[1] = (a.v[1] * (aether_c_f32_t)-1.0);
    out.v[2] = (a.v[2] * (aether_c_f32_t)-1.0);
    out.v[3] = (a.v[3] * (aether_c_f32_t)-1.0);
    out.v[4] = (a.v[4] * (aether_c_f32_t)-1.0);
    out.v[5] = (a.v[5] * (aether_c_f32_t)-1.0);
    return out;
}

/* aether-c: vec_abs (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_abs(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = fabsf(a.v[0]);
    out.v[1] = fabsf(a.v[1]);
    out.v[2] = fabsf(a.v[2]);
    out.v[3] = fabsf(a.v[3]);
    out.v[4] = fabsf(a.v[4]);
    out.v[5] = fabsf(a.v[5]);
    return out;
}

/* aether-c: vec_sqrt (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_sqrt(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = sqrtf(a.v[0]);
    out.v[1] = sqrtf(a.v[1]);
    out.v[2] = sqrtf(a.v[2]);
    out.v[3] = sqrtf(a.v[3]);
    out.v[4] = sqrtf(a.v[4]);
    out.v[5] = sqrtf(a.v[5]);
    return out;
}

/* aether-c: vec_rsqrt (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_rsqrt(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = ((aether_c_f32_t)1.0 / sqrtf(a.v[0]));
    out.v[1] = ((aether_c_f32_t)1.0 / sqrtf(a.v[1]));
    out.v[2] = ((aether_c_f32_t)1.0 / sqrtf(a.v[2]));
    out.v[3] = ((aether_c_f32_t)1.0 / sqrtf(a.v[3]));
    out.v[4] = ((aether_c_f32_t)1.0 / sqrtf(a.v[4]));
    out.v[5] = ((aether_c_f32_t)1.0 / sqrtf(a.v[5]));
    return out;
}

/* aether-c: vec_exp (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_exp(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = expf(a.v[0]);
    out.v[1] = expf(a.v[1]);
    out.v[2] = expf(a.v[2]);
    out.v[3] = expf(a.v[3]);
    out.v[4] = expf(a.v[4]);
    out.v[5] = expf(a.v[5]);
    return out;
}

/* aether-c: vec_log (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_log(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = logf(a.v[0]);
    out.v[1] = logf(a.v[1]);
    out.v[2] = logf(a.v[2]);
    out.v[3] = logf(a.v[3]);
    out.v[4] = logf(a.v[4]);
    out.v[5] = logf(a.v[5]);
    return out;
}

/* aether-c: vec_sin (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_sin(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = sinf(a.v[0]);
    out.v[1] = sinf(a.v[1]);
    out.v[2] = sinf(a.v[2]);
    out.v[3] = sinf(a.v[3]);
    out.v[4] = sinf(a.v[4]);
    out.v[5] = sinf(a.v[5]);
    return out;
}

/* aether-c: vec_cos (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_cos(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = cosf(a.v[0]);
    out.v[1] = cosf(a.v[1]);
    out.v[2] = cosf(a.v[2]);
    out.v[3] = cosf(a.v[3]);
    out.v[4] = cosf(a.v[4]);
    out.v[5] = cosf(a.v[5]);
    return out;
}

/* aether-c: vec_tan (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_tan(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = tanf(a.v[0]);
    out.v[1] = tanf(a.v[1]);
    out.v[2] = tanf(a.v[2]);
    out.v[3] = tanf(a.v[3]);
    out.v[4] = tanf(a.v[4]);
    out.v[5] = tanf(a.v[5]);
    return out;
}

/* aether-c: vec_tanh (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_tanh(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = tanhf(a.v[0]);
    out.v[1] = tanhf(a.v[1]);
    out.v[2] = tanhf(a.v[2]);
    out.v[3] = tanhf(a.v[3]);
    out.v[4] = tanhf(a.v[4]);
    out.v[5] = tanhf(a.v[5]);
    return out;
}

/* aether-c: vec_asin (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_asin(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = asinf(a.v[0]);
    out.v[1] = asinf(a.v[1]);
    out.v[2] = asinf(a.v[2]);
    out.v[3] = asinf(a.v[3]);
    out.v[4] = asinf(a.v[4]);
    out.v[5] = asinf(a.v[5]);
    return out;
}

/* aether-c: vec_acos (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_acos(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = acosf(a.v[0]);
    out.v[1] = acosf(a.v[1]);
    out.v[2] = acosf(a.v[2]);
    out.v[3] = acosf(a.v[3]);
    out.v[4] = acosf(a.v[4]);
    out.v[5] = acosf(a.v[5]);
    return out;
}

/* aether-c: vec_atan (6,) f32 aether-c/1 */
static inline aether_c_f32_vec6_t aether_c_f32_vec6_atan(aether_c_f32_vec6_t a)
{
    aether_c_f32_vec6_t out;
    out.v[0] = atanf(a.v[0]);
    out.v[1] = atanf(a.v[1]);
    out.v[2] = atanf(a.v[2]);
    out.v[3] = atanf(a.v[3]);
    out.v[4] = atanf(a.v[4]);
    out.v[5] = atanf(a.v[5]);
    return out;
}
// ---8<--- CORE END ---8<---
