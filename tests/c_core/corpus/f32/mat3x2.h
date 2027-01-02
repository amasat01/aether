// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 mat3x2 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = ce21d1d997911bd44c621921c1b14ac4) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_MAT3X2_T
#define AETHER_C_F32_MAT3X2_T
typedef struct { aether_c_f32_t m[3][2]; } aether_c_f32_mat3x2_t;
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

/* aether-c: mat_add (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_add(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] + b.m[0][0]);
    out.m[0][1] = (a.m[0][1] + b.m[0][1]);
    out.m[1][0] = (a.m[1][0] + b.m[1][0]);
    out.m[1][1] = (a.m[1][1] + b.m[1][1]);
    out.m[2][0] = (a.m[2][0] + b.m[2][0]);
    out.m[2][1] = (a.m[2][1] + b.m[2][1]);
    return out;
}

/* aether-c: mat_sub (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_sub(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] - b.m[0][0]);
    out.m[0][1] = (a.m[0][1] - b.m[0][1]);
    out.m[1][0] = (a.m[1][0] - b.m[1][0]);
    out.m[1][1] = (a.m[1][1] - b.m[1][1]);
    out.m[2][0] = (a.m[2][0] - b.m[2][0]);
    out.m[2][1] = (a.m[2][1] - b.m[2][1]);
    return out;
}

/* aether-c: mat_mul (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_mul(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] * b.m[0][0]);
    out.m[0][1] = (a.m[0][1] * b.m[0][1]);
    out.m[1][0] = (a.m[1][0] * b.m[1][0]);
    out.m[1][1] = (a.m[1][1] * b.m[1][1]);
    out.m[2][0] = (a.m[2][0] * b.m[2][0]);
    out.m[2][1] = (a.m[2][1] * b.m[2][1]);
    return out;
}

/* aether-c: mat_cwise_div (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_cwise_div(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] / b.m[0][0]);
    out.m[0][1] = (a.m[0][1] / b.m[0][1]);
    out.m[1][0] = (a.m[1][0] / b.m[1][0]);
    out.m[1][1] = (a.m[1][1] / b.m[1][1]);
    out.m[2][0] = (a.m[2][0] / b.m[2][0]);
    out.m[2][1] = (a.m[2][1] / b.m[2][1]);
    return out;
}

/* aether-c: mat_scale (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_scale(aether_c_f32_mat3x2_t a, aether_c_f32_t s)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (s * a.m[0][0]);
    out.m[0][1] = (s * a.m[0][1]);
    out.m[1][0] = (s * a.m[1][0]);
    out.m[1][1] = (s * a.m[1][1]);
    out.m[2][0] = (s * a.m[2][0]);
    out.m[2][1] = (s * a.m[2][1]);
    return out;
}

/* aether-c: mat_div_s (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_div_s(aether_c_f32_mat3x2_t a, aether_c_f32_t s)
{
    aether_c_f32_mat3x2_t out;
    const aether_c_f32_t r = ((aether_c_f32_t)1.0 / s);
    out.m[0][0] = (r * a.m[0][0]);
    out.m[0][1] = (r * a.m[0][1]);
    out.m[1][0] = (r * a.m[1][0]);
    out.m[1][1] = (r * a.m[1][1]);
    out.m[2][0] = (r * a.m[2][0]);
    out.m[2][1] = (r * a.m[2][1]);
    return out;
}

/* aether-c: mat_min (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_min(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = fminf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fminf(a.m[0][1], b.m[0][1]);
    out.m[1][0] = fminf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fminf(a.m[1][1], b.m[1][1]);
    out.m[2][0] = fminf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fminf(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_max (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_max(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = fmaxf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmaxf(a.m[0][1], b.m[0][1]);
    out.m[1][0] = fmaxf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmaxf(a.m[1][1], b.m[1][1]);
    out.m[2][0] = fmaxf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmaxf(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_pow (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_pow(aether_c_f32_mat3x2_t a, aether_c_f32_mat3x2_t b)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = powf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = powf(a.m[0][1], b.m[0][1]);
    out.m[1][0] = powf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = powf(a.m[1][1], b.m[1][1]);
    out.m[2][0] = powf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = powf(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_neg (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_neg(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = (m.m[0][0] * (aether_c_f32_t)-1.0);
    out.m[0][1] = (m.m[0][1] * (aether_c_f32_t)-1.0);
    out.m[1][0] = (m.m[1][0] * (aether_c_f32_t)-1.0);
    out.m[1][1] = (m.m[1][1] * (aether_c_f32_t)-1.0);
    out.m[2][0] = (m.m[2][0] * (aether_c_f32_t)-1.0);
    out.m[2][1] = (m.m[2][1] * (aether_c_f32_t)-1.0);
    return out;
}

/* aether-c: mat_abs (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_abs(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = fabsf(m.m[0][0]);
    out.m[0][1] = fabsf(m.m[0][1]);
    out.m[1][0] = fabsf(m.m[1][0]);
    out.m[1][1] = fabsf(m.m[1][1]);
    out.m[2][0] = fabsf(m.m[2][0]);
    out.m[2][1] = fabsf(m.m[2][1]);
    return out;
}

/* aether-c: mat_sqrt (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_sqrt(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = sqrtf(m.m[0][0]);
    out.m[0][1] = sqrtf(m.m[0][1]);
    out.m[1][0] = sqrtf(m.m[1][0]);
    out.m[1][1] = sqrtf(m.m[1][1]);
    out.m[2][0] = sqrtf(m.m[2][0]);
    out.m[2][1] = sqrtf(m.m[2][1]);
    return out;
}

/* aether-c: mat_rsqrt (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_rsqrt(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][0]));
    out.m[0][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][1]));
    out.m[1][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][0]));
    out.m[1][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][1]));
    out.m[2][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][0]));
    out.m[2][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][1]));
    return out;
}

/* aether-c: mat_exp (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_exp(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = expf(m.m[0][0]);
    out.m[0][1] = expf(m.m[0][1]);
    out.m[1][0] = expf(m.m[1][0]);
    out.m[1][1] = expf(m.m[1][1]);
    out.m[2][0] = expf(m.m[2][0]);
    out.m[2][1] = expf(m.m[2][1]);
    return out;
}

/* aether-c: mat_log (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_log(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = logf(m.m[0][0]);
    out.m[0][1] = logf(m.m[0][1]);
    out.m[1][0] = logf(m.m[1][0]);
    out.m[1][1] = logf(m.m[1][1]);
    out.m[2][0] = logf(m.m[2][0]);
    out.m[2][1] = logf(m.m[2][1]);
    return out;
}

/* aether-c: mat_sin (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_sin(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = sinf(m.m[0][0]);
    out.m[0][1] = sinf(m.m[0][1]);
    out.m[1][0] = sinf(m.m[1][0]);
    out.m[1][1] = sinf(m.m[1][1]);
    out.m[2][0] = sinf(m.m[2][0]);
    out.m[2][1] = sinf(m.m[2][1]);
    return out;
}

/* aether-c: mat_cos (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_cos(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = cosf(m.m[0][0]);
    out.m[0][1] = cosf(m.m[0][1]);
    out.m[1][0] = cosf(m.m[1][0]);
    out.m[1][1] = cosf(m.m[1][1]);
    out.m[2][0] = cosf(m.m[2][0]);
    out.m[2][1] = cosf(m.m[2][1]);
    return out;
}

/* aether-c: mat_tan (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_tan(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = tanf(m.m[0][0]);
    out.m[0][1] = tanf(m.m[0][1]);
    out.m[1][0] = tanf(m.m[1][0]);
    out.m[1][1] = tanf(m.m[1][1]);
    out.m[2][0] = tanf(m.m[2][0]);
    out.m[2][1] = tanf(m.m[2][1]);
    return out;
}

/* aether-c: mat_tanh (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_tanh(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = tanhf(m.m[0][0]);
    out.m[0][1] = tanhf(m.m[0][1]);
    out.m[1][0] = tanhf(m.m[1][0]);
    out.m[1][1] = tanhf(m.m[1][1]);
    out.m[2][0] = tanhf(m.m[2][0]);
    out.m[2][1] = tanhf(m.m[2][1]);
    return out;
}

/* aether-c: mat_asin (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_asin(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = asinf(m.m[0][0]);
    out.m[0][1] = asinf(m.m[0][1]);
    out.m[1][0] = asinf(m.m[1][0]);
    out.m[1][1] = asinf(m.m[1][1]);
    out.m[2][0] = asinf(m.m[2][0]);
    out.m[2][1] = asinf(m.m[2][1]);
    return out;
}

/* aether-c: mat_acos (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_acos(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = acosf(m.m[0][0]);
    out.m[0][1] = acosf(m.m[0][1]);
    out.m[1][0] = acosf(m.m[1][0]);
    out.m[1][1] = acosf(m.m[1][1]);
    out.m[2][0] = acosf(m.m[2][0]);
    out.m[2][1] = acosf(m.m[2][1]);
    return out;
}

/* aether-c: mat_atan (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat3x2_t aether_c_f32_mat3x2_atan(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat3x2_t out;
    out.m[0][0] = atanf(m.m[0][0]);
    out.m[0][1] = atanf(m.m[0][1]);
    out.m[1][0] = atanf(m.m[1][0]);
    out.m[1][1] = atanf(m.m[1][1]);
    out.m[2][0] = atanf(m.m[2][0]);
    out.m[2][1] = atanf(m.m[2][1]);
    return out;
}

/* aether-c: mat_sum (3, 2) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_mat3x2_sum(aether_c_f32_mat3x2_t m)
{
    return ((m.m[2][1] * (aether_c_f32_t)1.0) + ((m.m[2][0] * (aether_c_f32_t)1.0) + ((m.m[1][1] * (aether_c_f32_t)1.0) + ((m.m[1][0] * (aether_c_f32_t)1.0) + ((m.m[0][1] * (aether_c_f32_t)1.0) + (m.m[0][0] * (aether_c_f32_t)1.0))))));
}

/* aether-c: mat_mv (3, 2) f32 aether-c/1 */
static inline aether_c_f32_vec3_t aether_c_f32_mat3x2_mv(aether_c_f32_mat3x2_t m, aether_c_f32_vec2_t v)
{
    aether_c_f32_vec3_t out;
    out.v[0] = ((m.m[0][1] * v.v[1]) + (m.m[0][0] * v.v[0]));
    out.v[1] = ((m.m[1][1] * v.v[1]) + (m.m[1][0] * v.v[0]));
    out.v[2] = ((m.m[2][1] * v.v[1]) + (m.m[2][0] * v.v[0]));
    return out;
}

/* aether-c: mat_transpose (3, 2) f32 aether-c/1 */
static inline aether_c_f32_mat2x3_t aether_c_f32_mat3x2_transpose(aether_c_f32_mat3x2_t m)
{
    aether_c_f32_mat2x3_t out;
    out.m[0][0] = m.m[0][0];
    out.m[0][1] = m.m[1][0];
    out.m[0][2] = m.m[2][0];
    out.m[1][0] = m.m[0][1];
    out.m[1][1] = m.m[1][1];
    out.m[1][2] = m.m[2][1];
    return out;
}
// ---8<--- CORE END ---8<---
