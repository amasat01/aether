// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 mat3x2 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 9ea069ac2657fc91a811c4c14c66e441) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_MAT3X2_T
#define AETHER_C_F64_MAT3X2_T
typedef struct { aether_c_f64_t m[3][2]; } aether_c_f64_mat3x2_t;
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

/* aether-c: mat_add (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_add(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] + b.m[0][0]);
    out.m[0][1] = (a.m[0][1] + b.m[0][1]);
    out.m[1][0] = (a.m[1][0] + b.m[1][0]);
    out.m[1][1] = (a.m[1][1] + b.m[1][1]);
    out.m[2][0] = (a.m[2][0] + b.m[2][0]);
    out.m[2][1] = (a.m[2][1] + b.m[2][1]);
    return out;
}

/* aether-c: mat_sub (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_sub(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] - b.m[0][0]);
    out.m[0][1] = (a.m[0][1] - b.m[0][1]);
    out.m[1][0] = (a.m[1][0] - b.m[1][0]);
    out.m[1][1] = (a.m[1][1] - b.m[1][1]);
    out.m[2][0] = (a.m[2][0] - b.m[2][0]);
    out.m[2][1] = (a.m[2][1] - b.m[2][1]);
    return out;
}

/* aether-c: mat_mul (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_mul(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] * b.m[0][0]);
    out.m[0][1] = (a.m[0][1] * b.m[0][1]);
    out.m[1][0] = (a.m[1][0] * b.m[1][0]);
    out.m[1][1] = (a.m[1][1] * b.m[1][1]);
    out.m[2][0] = (a.m[2][0] * b.m[2][0]);
    out.m[2][1] = (a.m[2][1] * b.m[2][1]);
    return out;
}

/* aether-c: mat_cwise_div (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_cwise_div(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (a.m[0][0] / b.m[0][0]);
    out.m[0][1] = (a.m[0][1] / b.m[0][1]);
    out.m[1][0] = (a.m[1][0] / b.m[1][0]);
    out.m[1][1] = (a.m[1][1] / b.m[1][1]);
    out.m[2][0] = (a.m[2][0] / b.m[2][0]);
    out.m[2][1] = (a.m[2][1] / b.m[2][1]);
    return out;
}

/* aether-c: mat_scale (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_scale(aether_c_f64_mat3x2_t a, aether_c_f64_t s)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (s * a.m[0][0]);
    out.m[0][1] = (s * a.m[0][1]);
    out.m[1][0] = (s * a.m[1][0]);
    out.m[1][1] = (s * a.m[1][1]);
    out.m[2][0] = (s * a.m[2][0]);
    out.m[2][1] = (s * a.m[2][1]);
    return out;
}

/* aether-c: mat_div_s (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_div_s(aether_c_f64_mat3x2_t a, aether_c_f64_t s)
{
    aether_c_f64_mat3x2_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.m[0][0] = (r * a.m[0][0]);
    out.m[0][1] = (r * a.m[0][1]);
    out.m[1][0] = (r * a.m[1][0]);
    out.m[1][1] = (r * a.m[1][1]);
    out.m[2][0] = (r * a.m[2][0]);
    out.m[2][1] = (r * a.m[2][1]);
    return out;
}

/* aether-c: mat_min (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_min(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = fmin(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmin(a.m[0][1], b.m[0][1]);
    out.m[1][0] = fmin(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmin(a.m[1][1], b.m[1][1]);
    out.m[2][0] = fmin(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmin(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_max (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_max(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = fmax(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmax(a.m[0][1], b.m[0][1]);
    out.m[1][0] = fmax(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmax(a.m[1][1], b.m[1][1]);
    out.m[2][0] = fmax(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmax(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_pow (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_pow(aether_c_f64_mat3x2_t a, aether_c_f64_mat3x2_t b)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = pow(a.m[0][0], b.m[0][0]);
    out.m[0][1] = pow(a.m[0][1], b.m[0][1]);
    out.m[1][0] = pow(a.m[1][0], b.m[1][0]);
    out.m[1][1] = pow(a.m[1][1], b.m[1][1]);
    out.m[2][0] = pow(a.m[2][0], b.m[2][0]);
    out.m[2][1] = pow(a.m[2][1], b.m[2][1]);
    return out;
}

/* aether-c: mat_neg (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_neg(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = (m.m[0][0] * (aether_c_f64_t)-1.0);
    out.m[0][1] = (m.m[0][1] * (aether_c_f64_t)-1.0);
    out.m[1][0] = (m.m[1][0] * (aether_c_f64_t)-1.0);
    out.m[1][1] = (m.m[1][1] * (aether_c_f64_t)-1.0);
    out.m[2][0] = (m.m[2][0] * (aether_c_f64_t)-1.0);
    out.m[2][1] = (m.m[2][1] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: mat_abs (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_abs(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = fabs(m.m[0][0]);
    out.m[0][1] = fabs(m.m[0][1]);
    out.m[1][0] = fabs(m.m[1][0]);
    out.m[1][1] = fabs(m.m[1][1]);
    out.m[2][0] = fabs(m.m[2][0]);
    out.m[2][1] = fabs(m.m[2][1]);
    return out;
}

/* aether-c: mat_sqrt (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_sqrt(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = sqrt(m.m[0][0]);
    out.m[0][1] = sqrt(m.m[0][1]);
    out.m[1][0] = sqrt(m.m[1][0]);
    out.m[1][1] = sqrt(m.m[1][1]);
    out.m[2][0] = sqrt(m.m[2][0]);
    out.m[2][1] = sqrt(m.m[2][1]);
    return out;
}

/* aether-c: mat_rsqrt (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_rsqrt(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][0]));
    out.m[0][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][1]));
    out.m[1][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][0]));
    out.m[1][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][1]));
    out.m[2][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][0]));
    out.m[2][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][1]));
    return out;
}

/* aether-c: mat_exp (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_exp(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = exp(m.m[0][0]);
    out.m[0][1] = exp(m.m[0][1]);
    out.m[1][0] = exp(m.m[1][0]);
    out.m[1][1] = exp(m.m[1][1]);
    out.m[2][0] = exp(m.m[2][0]);
    out.m[2][1] = exp(m.m[2][1]);
    return out;
}

/* aether-c: mat_log (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_log(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = log(m.m[0][0]);
    out.m[0][1] = log(m.m[0][1]);
    out.m[1][0] = log(m.m[1][0]);
    out.m[1][1] = log(m.m[1][1]);
    out.m[2][0] = log(m.m[2][0]);
    out.m[2][1] = log(m.m[2][1]);
    return out;
}

/* aether-c: mat_sin (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_sin(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = sin(m.m[0][0]);
    out.m[0][1] = sin(m.m[0][1]);
    out.m[1][0] = sin(m.m[1][0]);
    out.m[1][1] = sin(m.m[1][1]);
    out.m[2][0] = sin(m.m[2][0]);
    out.m[2][1] = sin(m.m[2][1]);
    return out;
}

/* aether-c: mat_cos (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_cos(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = cos(m.m[0][0]);
    out.m[0][1] = cos(m.m[0][1]);
    out.m[1][0] = cos(m.m[1][0]);
    out.m[1][1] = cos(m.m[1][1]);
    out.m[2][0] = cos(m.m[2][0]);
    out.m[2][1] = cos(m.m[2][1]);
    return out;
}

/* aether-c: mat_tan (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_tan(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = tan(m.m[0][0]);
    out.m[0][1] = tan(m.m[0][1]);
    out.m[1][0] = tan(m.m[1][0]);
    out.m[1][1] = tan(m.m[1][1]);
    out.m[2][0] = tan(m.m[2][0]);
    out.m[2][1] = tan(m.m[2][1]);
    return out;
}

/* aether-c: mat_tanh (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_tanh(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = tanh(m.m[0][0]);
    out.m[0][1] = tanh(m.m[0][1]);
    out.m[1][0] = tanh(m.m[1][0]);
    out.m[1][1] = tanh(m.m[1][1]);
    out.m[2][0] = tanh(m.m[2][0]);
    out.m[2][1] = tanh(m.m[2][1]);
    return out;
}

/* aether-c: mat_asin (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_asin(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = asin(m.m[0][0]);
    out.m[0][1] = asin(m.m[0][1]);
    out.m[1][0] = asin(m.m[1][0]);
    out.m[1][1] = asin(m.m[1][1]);
    out.m[2][0] = asin(m.m[2][0]);
    out.m[2][1] = asin(m.m[2][1]);
    return out;
}

/* aether-c: mat_acos (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_acos(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = acos(m.m[0][0]);
    out.m[0][1] = acos(m.m[0][1]);
    out.m[1][0] = acos(m.m[1][0]);
    out.m[1][1] = acos(m.m[1][1]);
    out.m[2][0] = acos(m.m[2][0]);
    out.m[2][1] = acos(m.m[2][1]);
    return out;
}

/* aether-c: mat_atan (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat3x2_t aether_c_f64_mat3x2_atan(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat3x2_t out;
    out.m[0][0] = atan(m.m[0][0]);
    out.m[0][1] = atan(m.m[0][1]);
    out.m[1][0] = atan(m.m[1][0]);
    out.m[1][1] = atan(m.m[1][1]);
    out.m[2][0] = atan(m.m[2][0]);
    out.m[2][1] = atan(m.m[2][1]);
    return out;
}

/* aether-c: mat_sum (3, 2) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_mat3x2_sum(aether_c_f64_mat3x2_t m)
{
    return ((m.m[2][1] * (aether_c_f64_t)1.0) + ((m.m[2][0] * (aether_c_f64_t)1.0) + ((m.m[1][1] * (aether_c_f64_t)1.0) + ((m.m[1][0] * (aether_c_f64_t)1.0) + ((m.m[0][1] * (aether_c_f64_t)1.0) + (m.m[0][0] * (aether_c_f64_t)1.0))))));
}

/* aether-c: mat_mv (3, 2) f64 aether-c/1 */
static inline aether_c_f64_vec3_t aether_c_f64_mat3x2_mv(aether_c_f64_mat3x2_t m, aether_c_f64_vec2_t v)
{
    aether_c_f64_vec3_t out;
    out.v[0] = ((m.m[0][1] * v.v[1]) + (m.m[0][0] * v.v[0]));
    out.v[1] = ((m.m[1][1] * v.v[1]) + (m.m[1][0] * v.v[0]));
    out.v[2] = ((m.m[2][1] * v.v[1]) + (m.m[2][0] * v.v[0]));
    return out;
}

/* aether-c: mat_transpose (3, 2) f64 aether-c/1 */
static inline aether_c_f64_mat2x3_t aether_c_f64_mat3x2_transpose(aether_c_f64_mat3x2_t m)
{
    aether_c_f64_mat2x3_t out;
    out.m[0][0] = m.m[0][0];
    out.m[0][1] = m.m[1][0];
    out.m[0][2] = m.m[2][0];
    out.m[1][0] = m.m[0][1];
    out.m[1][1] = m.m[1][1];
    out.m[1][2] = m.m[2][1];
    return out;
}
// ---8<--- CORE END ---8<---
