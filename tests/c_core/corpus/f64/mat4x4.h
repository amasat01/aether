// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 mat4x4 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = bac0a3238620fa4a483a62b44bfa4ad4) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

#ifndef AETHER_C_F64_MAT4X4_T
#define AETHER_C_F64_MAT4X4_T
typedef struct { aether_c_f64_t m[4][4]; } aether_c_f64_mat4x4_t;
#endif

#ifndef AETHER_C_F64_VEC4_T
#define AETHER_C_F64_VEC4_T
typedef struct { aether_c_f64_t v[4]; } aether_c_f64_vec4_t;
#endif

/* aether-c: mat_add (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_add(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (a.m[0][0] + b.m[0][0]);
    out.m[0][1] = (a.m[0][1] + b.m[0][1]);
    out.m[0][2] = (a.m[0][2] + b.m[0][2]);
    out.m[0][3] = (a.m[0][3] + b.m[0][3]);
    out.m[1][0] = (a.m[1][0] + b.m[1][0]);
    out.m[1][1] = (a.m[1][1] + b.m[1][1]);
    out.m[1][2] = (a.m[1][2] + b.m[1][2]);
    out.m[1][3] = (a.m[1][3] + b.m[1][3]);
    out.m[2][0] = (a.m[2][0] + b.m[2][0]);
    out.m[2][1] = (a.m[2][1] + b.m[2][1]);
    out.m[2][2] = (a.m[2][2] + b.m[2][2]);
    out.m[2][3] = (a.m[2][3] + b.m[2][3]);
    out.m[3][0] = (a.m[3][0] + b.m[3][0]);
    out.m[3][1] = (a.m[3][1] + b.m[3][1]);
    out.m[3][2] = (a.m[3][2] + b.m[3][2]);
    out.m[3][3] = (a.m[3][3] + b.m[3][3]);
    return out;
}

/* aether-c: mat_sub (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_sub(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (a.m[0][0] - b.m[0][0]);
    out.m[0][1] = (a.m[0][1] - b.m[0][1]);
    out.m[0][2] = (a.m[0][2] - b.m[0][2]);
    out.m[0][3] = (a.m[0][3] - b.m[0][3]);
    out.m[1][0] = (a.m[1][0] - b.m[1][0]);
    out.m[1][1] = (a.m[1][1] - b.m[1][1]);
    out.m[1][2] = (a.m[1][2] - b.m[1][2]);
    out.m[1][3] = (a.m[1][3] - b.m[1][3]);
    out.m[2][0] = (a.m[2][0] - b.m[2][0]);
    out.m[2][1] = (a.m[2][1] - b.m[2][1]);
    out.m[2][2] = (a.m[2][2] - b.m[2][2]);
    out.m[2][3] = (a.m[2][3] - b.m[2][3]);
    out.m[3][0] = (a.m[3][0] - b.m[3][0]);
    out.m[3][1] = (a.m[3][1] - b.m[3][1]);
    out.m[3][2] = (a.m[3][2] - b.m[3][2]);
    out.m[3][3] = (a.m[3][3] - b.m[3][3]);
    return out;
}

/* aether-c: mat_mul (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_mul(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (a.m[0][0] * b.m[0][0]);
    out.m[0][1] = (a.m[0][1] * b.m[0][1]);
    out.m[0][2] = (a.m[0][2] * b.m[0][2]);
    out.m[0][3] = (a.m[0][3] * b.m[0][3]);
    out.m[1][0] = (a.m[1][0] * b.m[1][0]);
    out.m[1][1] = (a.m[1][1] * b.m[1][1]);
    out.m[1][2] = (a.m[1][2] * b.m[1][2]);
    out.m[1][3] = (a.m[1][3] * b.m[1][3]);
    out.m[2][0] = (a.m[2][0] * b.m[2][0]);
    out.m[2][1] = (a.m[2][1] * b.m[2][1]);
    out.m[2][2] = (a.m[2][2] * b.m[2][2]);
    out.m[2][3] = (a.m[2][3] * b.m[2][3]);
    out.m[3][0] = (a.m[3][0] * b.m[3][0]);
    out.m[3][1] = (a.m[3][1] * b.m[3][1]);
    out.m[3][2] = (a.m[3][2] * b.m[3][2]);
    out.m[3][3] = (a.m[3][3] * b.m[3][3]);
    return out;
}

/* aether-c: mat_cwise_div (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_cwise_div(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (a.m[0][0] / b.m[0][0]);
    out.m[0][1] = (a.m[0][1] / b.m[0][1]);
    out.m[0][2] = (a.m[0][2] / b.m[0][2]);
    out.m[0][3] = (a.m[0][3] / b.m[0][3]);
    out.m[1][0] = (a.m[1][0] / b.m[1][0]);
    out.m[1][1] = (a.m[1][1] / b.m[1][1]);
    out.m[1][2] = (a.m[1][2] / b.m[1][2]);
    out.m[1][3] = (a.m[1][3] / b.m[1][3]);
    out.m[2][0] = (a.m[2][0] / b.m[2][0]);
    out.m[2][1] = (a.m[2][1] / b.m[2][1]);
    out.m[2][2] = (a.m[2][2] / b.m[2][2]);
    out.m[2][3] = (a.m[2][3] / b.m[2][3]);
    out.m[3][0] = (a.m[3][0] / b.m[3][0]);
    out.m[3][1] = (a.m[3][1] / b.m[3][1]);
    out.m[3][2] = (a.m[3][2] / b.m[3][2]);
    out.m[3][3] = (a.m[3][3] / b.m[3][3]);
    return out;
}

/* aether-c: mat_scale (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_scale(aether_c_f64_mat4x4_t a, aether_c_f64_t s)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (s * a.m[0][0]);
    out.m[0][1] = (s * a.m[0][1]);
    out.m[0][2] = (s * a.m[0][2]);
    out.m[0][3] = (s * a.m[0][3]);
    out.m[1][0] = (s * a.m[1][0]);
    out.m[1][1] = (s * a.m[1][1]);
    out.m[1][2] = (s * a.m[1][2]);
    out.m[1][3] = (s * a.m[1][3]);
    out.m[2][0] = (s * a.m[2][0]);
    out.m[2][1] = (s * a.m[2][1]);
    out.m[2][2] = (s * a.m[2][2]);
    out.m[2][3] = (s * a.m[2][3]);
    out.m[3][0] = (s * a.m[3][0]);
    out.m[3][1] = (s * a.m[3][1]);
    out.m[3][2] = (s * a.m[3][2]);
    out.m[3][3] = (s * a.m[3][3]);
    return out;
}

/* aether-c: mat_div_s (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_div_s(aether_c_f64_mat4x4_t a, aether_c_f64_t s)
{
    aether_c_f64_mat4x4_t out;
    const aether_c_f64_t r = ((aether_c_f64_t)1.0 / s);
    out.m[0][0] = (r * a.m[0][0]);
    out.m[0][1] = (r * a.m[0][1]);
    out.m[0][2] = (r * a.m[0][2]);
    out.m[0][3] = (r * a.m[0][3]);
    out.m[1][0] = (r * a.m[1][0]);
    out.m[1][1] = (r * a.m[1][1]);
    out.m[1][2] = (r * a.m[1][2]);
    out.m[1][3] = (r * a.m[1][3]);
    out.m[2][0] = (r * a.m[2][0]);
    out.m[2][1] = (r * a.m[2][1]);
    out.m[2][2] = (r * a.m[2][2]);
    out.m[2][3] = (r * a.m[2][3]);
    out.m[3][0] = (r * a.m[3][0]);
    out.m[3][1] = (r * a.m[3][1]);
    out.m[3][2] = (r * a.m[3][2]);
    out.m[3][3] = (r * a.m[3][3]);
    return out;
}

/* aether-c: mat_min (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_min(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = fmin(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmin(a.m[0][1], b.m[0][1]);
    out.m[0][2] = fmin(a.m[0][2], b.m[0][2]);
    out.m[0][3] = fmin(a.m[0][3], b.m[0][3]);
    out.m[1][0] = fmin(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmin(a.m[1][1], b.m[1][1]);
    out.m[1][2] = fmin(a.m[1][2], b.m[1][2]);
    out.m[1][3] = fmin(a.m[1][3], b.m[1][3]);
    out.m[2][0] = fmin(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmin(a.m[2][1], b.m[2][1]);
    out.m[2][2] = fmin(a.m[2][2], b.m[2][2]);
    out.m[2][3] = fmin(a.m[2][3], b.m[2][3]);
    out.m[3][0] = fmin(a.m[3][0], b.m[3][0]);
    out.m[3][1] = fmin(a.m[3][1], b.m[3][1]);
    out.m[3][2] = fmin(a.m[3][2], b.m[3][2]);
    out.m[3][3] = fmin(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_max (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_max(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = fmax(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmax(a.m[0][1], b.m[0][1]);
    out.m[0][2] = fmax(a.m[0][2], b.m[0][2]);
    out.m[0][3] = fmax(a.m[0][3], b.m[0][3]);
    out.m[1][0] = fmax(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmax(a.m[1][1], b.m[1][1]);
    out.m[1][2] = fmax(a.m[1][2], b.m[1][2]);
    out.m[1][3] = fmax(a.m[1][3], b.m[1][3]);
    out.m[2][0] = fmax(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmax(a.m[2][1], b.m[2][1]);
    out.m[2][2] = fmax(a.m[2][2], b.m[2][2]);
    out.m[2][3] = fmax(a.m[2][3], b.m[2][3]);
    out.m[3][0] = fmax(a.m[3][0], b.m[3][0]);
    out.m[3][1] = fmax(a.m[3][1], b.m[3][1]);
    out.m[3][2] = fmax(a.m[3][2], b.m[3][2]);
    out.m[3][3] = fmax(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_pow (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_pow(aether_c_f64_mat4x4_t a, aether_c_f64_mat4x4_t b)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = pow(a.m[0][0], b.m[0][0]);
    out.m[0][1] = pow(a.m[0][1], b.m[0][1]);
    out.m[0][2] = pow(a.m[0][2], b.m[0][2]);
    out.m[0][3] = pow(a.m[0][3], b.m[0][3]);
    out.m[1][0] = pow(a.m[1][0], b.m[1][0]);
    out.m[1][1] = pow(a.m[1][1], b.m[1][1]);
    out.m[1][2] = pow(a.m[1][2], b.m[1][2]);
    out.m[1][3] = pow(a.m[1][3], b.m[1][3]);
    out.m[2][0] = pow(a.m[2][0], b.m[2][0]);
    out.m[2][1] = pow(a.m[2][1], b.m[2][1]);
    out.m[2][2] = pow(a.m[2][2], b.m[2][2]);
    out.m[2][3] = pow(a.m[2][3], b.m[2][3]);
    out.m[3][0] = pow(a.m[3][0], b.m[3][0]);
    out.m[3][1] = pow(a.m[3][1], b.m[3][1]);
    out.m[3][2] = pow(a.m[3][2], b.m[3][2]);
    out.m[3][3] = pow(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_neg (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_neg(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = (m.m[0][0] * (aether_c_f64_t)-1.0);
    out.m[0][1] = (m.m[0][1] * (aether_c_f64_t)-1.0);
    out.m[0][2] = (m.m[0][2] * (aether_c_f64_t)-1.0);
    out.m[0][3] = (m.m[0][3] * (aether_c_f64_t)-1.0);
    out.m[1][0] = (m.m[1][0] * (aether_c_f64_t)-1.0);
    out.m[1][1] = (m.m[1][1] * (aether_c_f64_t)-1.0);
    out.m[1][2] = (m.m[1][2] * (aether_c_f64_t)-1.0);
    out.m[1][3] = (m.m[1][3] * (aether_c_f64_t)-1.0);
    out.m[2][0] = (m.m[2][0] * (aether_c_f64_t)-1.0);
    out.m[2][1] = (m.m[2][1] * (aether_c_f64_t)-1.0);
    out.m[2][2] = (m.m[2][2] * (aether_c_f64_t)-1.0);
    out.m[2][3] = (m.m[2][3] * (aether_c_f64_t)-1.0);
    out.m[3][0] = (m.m[3][0] * (aether_c_f64_t)-1.0);
    out.m[3][1] = (m.m[3][1] * (aether_c_f64_t)-1.0);
    out.m[3][2] = (m.m[3][2] * (aether_c_f64_t)-1.0);
    out.m[3][3] = (m.m[3][3] * (aether_c_f64_t)-1.0);
    return out;
}

/* aether-c: mat_abs (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_abs(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = fabs(m.m[0][0]);
    out.m[0][1] = fabs(m.m[0][1]);
    out.m[0][2] = fabs(m.m[0][2]);
    out.m[0][3] = fabs(m.m[0][3]);
    out.m[1][0] = fabs(m.m[1][0]);
    out.m[1][1] = fabs(m.m[1][1]);
    out.m[1][2] = fabs(m.m[1][2]);
    out.m[1][3] = fabs(m.m[1][3]);
    out.m[2][0] = fabs(m.m[2][0]);
    out.m[2][1] = fabs(m.m[2][1]);
    out.m[2][2] = fabs(m.m[2][2]);
    out.m[2][3] = fabs(m.m[2][3]);
    out.m[3][0] = fabs(m.m[3][0]);
    out.m[3][1] = fabs(m.m[3][1]);
    out.m[3][2] = fabs(m.m[3][2]);
    out.m[3][3] = fabs(m.m[3][3]);
    return out;
}

/* aether-c: mat_sqrt (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_sqrt(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = sqrt(m.m[0][0]);
    out.m[0][1] = sqrt(m.m[0][1]);
    out.m[0][2] = sqrt(m.m[0][2]);
    out.m[0][3] = sqrt(m.m[0][3]);
    out.m[1][0] = sqrt(m.m[1][0]);
    out.m[1][1] = sqrt(m.m[1][1]);
    out.m[1][2] = sqrt(m.m[1][2]);
    out.m[1][3] = sqrt(m.m[1][3]);
    out.m[2][0] = sqrt(m.m[2][0]);
    out.m[2][1] = sqrt(m.m[2][1]);
    out.m[2][2] = sqrt(m.m[2][2]);
    out.m[2][3] = sqrt(m.m[2][3]);
    out.m[3][0] = sqrt(m.m[3][0]);
    out.m[3][1] = sqrt(m.m[3][1]);
    out.m[3][2] = sqrt(m.m[3][2]);
    out.m[3][3] = sqrt(m.m[3][3]);
    return out;
}

/* aether-c: mat_rsqrt (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_rsqrt(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][0]));
    out.m[0][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][1]));
    out.m[0][2] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][2]));
    out.m[0][3] = ((aether_c_f64_t)1.0 / sqrt(m.m[0][3]));
    out.m[1][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][0]));
    out.m[1][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][1]));
    out.m[1][2] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][2]));
    out.m[1][3] = ((aether_c_f64_t)1.0 / sqrt(m.m[1][3]));
    out.m[2][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][0]));
    out.m[2][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][1]));
    out.m[2][2] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][2]));
    out.m[2][3] = ((aether_c_f64_t)1.0 / sqrt(m.m[2][3]));
    out.m[3][0] = ((aether_c_f64_t)1.0 / sqrt(m.m[3][0]));
    out.m[3][1] = ((aether_c_f64_t)1.0 / sqrt(m.m[3][1]));
    out.m[3][2] = ((aether_c_f64_t)1.0 / sqrt(m.m[3][2]));
    out.m[3][3] = ((aether_c_f64_t)1.0 / sqrt(m.m[3][3]));
    return out;
}

/* aether-c: mat_exp (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_exp(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = exp(m.m[0][0]);
    out.m[0][1] = exp(m.m[0][1]);
    out.m[0][2] = exp(m.m[0][2]);
    out.m[0][3] = exp(m.m[0][3]);
    out.m[1][0] = exp(m.m[1][0]);
    out.m[1][1] = exp(m.m[1][1]);
    out.m[1][2] = exp(m.m[1][2]);
    out.m[1][3] = exp(m.m[1][3]);
    out.m[2][0] = exp(m.m[2][0]);
    out.m[2][1] = exp(m.m[2][1]);
    out.m[2][2] = exp(m.m[2][2]);
    out.m[2][3] = exp(m.m[2][3]);
    out.m[3][0] = exp(m.m[3][0]);
    out.m[3][1] = exp(m.m[3][1]);
    out.m[3][2] = exp(m.m[3][2]);
    out.m[3][3] = exp(m.m[3][3]);
    return out;
}

/* aether-c: mat_log (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_log(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = log(m.m[0][0]);
    out.m[0][1] = log(m.m[0][1]);
    out.m[0][2] = log(m.m[0][2]);
    out.m[0][3] = log(m.m[0][3]);
    out.m[1][0] = log(m.m[1][0]);
    out.m[1][1] = log(m.m[1][1]);
    out.m[1][2] = log(m.m[1][2]);
    out.m[1][3] = log(m.m[1][3]);
    out.m[2][0] = log(m.m[2][0]);
    out.m[2][1] = log(m.m[2][1]);
    out.m[2][2] = log(m.m[2][2]);
    out.m[2][3] = log(m.m[2][3]);
    out.m[3][0] = log(m.m[3][0]);
    out.m[3][1] = log(m.m[3][1]);
    out.m[3][2] = log(m.m[3][2]);
    out.m[3][3] = log(m.m[3][3]);
    return out;
}

/* aether-c: mat_sin (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_sin(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = sin(m.m[0][0]);
    out.m[0][1] = sin(m.m[0][1]);
    out.m[0][2] = sin(m.m[0][2]);
    out.m[0][3] = sin(m.m[0][3]);
    out.m[1][0] = sin(m.m[1][0]);
    out.m[1][1] = sin(m.m[1][1]);
    out.m[1][2] = sin(m.m[1][2]);
    out.m[1][3] = sin(m.m[1][3]);
    out.m[2][0] = sin(m.m[2][0]);
    out.m[2][1] = sin(m.m[2][1]);
    out.m[2][2] = sin(m.m[2][2]);
    out.m[2][3] = sin(m.m[2][3]);
    out.m[3][0] = sin(m.m[3][0]);
    out.m[3][1] = sin(m.m[3][1]);
    out.m[3][2] = sin(m.m[3][2]);
    out.m[3][3] = sin(m.m[3][3]);
    return out;
}

/* aether-c: mat_cos (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_cos(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = cos(m.m[0][0]);
    out.m[0][1] = cos(m.m[0][1]);
    out.m[0][2] = cos(m.m[0][2]);
    out.m[0][3] = cos(m.m[0][3]);
    out.m[1][0] = cos(m.m[1][0]);
    out.m[1][1] = cos(m.m[1][1]);
    out.m[1][2] = cos(m.m[1][2]);
    out.m[1][3] = cos(m.m[1][3]);
    out.m[2][0] = cos(m.m[2][0]);
    out.m[2][1] = cos(m.m[2][1]);
    out.m[2][2] = cos(m.m[2][2]);
    out.m[2][3] = cos(m.m[2][3]);
    out.m[3][0] = cos(m.m[3][0]);
    out.m[3][1] = cos(m.m[3][1]);
    out.m[3][2] = cos(m.m[3][2]);
    out.m[3][3] = cos(m.m[3][3]);
    return out;
}

/* aether-c: mat_tan (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_tan(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = tan(m.m[0][0]);
    out.m[0][1] = tan(m.m[0][1]);
    out.m[0][2] = tan(m.m[0][2]);
    out.m[0][3] = tan(m.m[0][3]);
    out.m[1][0] = tan(m.m[1][0]);
    out.m[1][1] = tan(m.m[1][1]);
    out.m[1][2] = tan(m.m[1][2]);
    out.m[1][3] = tan(m.m[1][3]);
    out.m[2][0] = tan(m.m[2][0]);
    out.m[2][1] = tan(m.m[2][1]);
    out.m[2][2] = tan(m.m[2][2]);
    out.m[2][3] = tan(m.m[2][3]);
    out.m[3][0] = tan(m.m[3][0]);
    out.m[3][1] = tan(m.m[3][1]);
    out.m[3][2] = tan(m.m[3][2]);
    out.m[3][3] = tan(m.m[3][3]);
    return out;
}

/* aether-c: mat_tanh (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_tanh(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = tanh(m.m[0][0]);
    out.m[0][1] = tanh(m.m[0][1]);
    out.m[0][2] = tanh(m.m[0][2]);
    out.m[0][3] = tanh(m.m[0][3]);
    out.m[1][0] = tanh(m.m[1][0]);
    out.m[1][1] = tanh(m.m[1][1]);
    out.m[1][2] = tanh(m.m[1][2]);
    out.m[1][3] = tanh(m.m[1][3]);
    out.m[2][0] = tanh(m.m[2][0]);
    out.m[2][1] = tanh(m.m[2][1]);
    out.m[2][2] = tanh(m.m[2][2]);
    out.m[2][3] = tanh(m.m[2][3]);
    out.m[3][0] = tanh(m.m[3][0]);
    out.m[3][1] = tanh(m.m[3][1]);
    out.m[3][2] = tanh(m.m[3][2]);
    out.m[3][3] = tanh(m.m[3][3]);
    return out;
}

/* aether-c: mat_asin (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_asin(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = asin(m.m[0][0]);
    out.m[0][1] = asin(m.m[0][1]);
    out.m[0][2] = asin(m.m[0][2]);
    out.m[0][3] = asin(m.m[0][3]);
    out.m[1][0] = asin(m.m[1][0]);
    out.m[1][1] = asin(m.m[1][1]);
    out.m[1][2] = asin(m.m[1][2]);
    out.m[1][3] = asin(m.m[1][3]);
    out.m[2][0] = asin(m.m[2][0]);
    out.m[2][1] = asin(m.m[2][1]);
    out.m[2][2] = asin(m.m[2][2]);
    out.m[2][3] = asin(m.m[2][3]);
    out.m[3][0] = asin(m.m[3][0]);
    out.m[3][1] = asin(m.m[3][1]);
    out.m[3][2] = asin(m.m[3][2]);
    out.m[3][3] = asin(m.m[3][3]);
    return out;
}

/* aether-c: mat_acos (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_acos(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = acos(m.m[0][0]);
    out.m[0][1] = acos(m.m[0][1]);
    out.m[0][2] = acos(m.m[0][2]);
    out.m[0][3] = acos(m.m[0][3]);
    out.m[1][0] = acos(m.m[1][0]);
    out.m[1][1] = acos(m.m[1][1]);
    out.m[1][2] = acos(m.m[1][2]);
    out.m[1][3] = acos(m.m[1][3]);
    out.m[2][0] = acos(m.m[2][0]);
    out.m[2][1] = acos(m.m[2][1]);
    out.m[2][2] = acos(m.m[2][2]);
    out.m[2][3] = acos(m.m[2][3]);
    out.m[3][0] = acos(m.m[3][0]);
    out.m[3][1] = acos(m.m[3][1]);
    out.m[3][2] = acos(m.m[3][2]);
    out.m[3][3] = acos(m.m[3][3]);
    return out;
}

/* aether-c: mat_atan (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_atan(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = atan(m.m[0][0]);
    out.m[0][1] = atan(m.m[0][1]);
    out.m[0][2] = atan(m.m[0][2]);
    out.m[0][3] = atan(m.m[0][3]);
    out.m[1][0] = atan(m.m[1][0]);
    out.m[1][1] = atan(m.m[1][1]);
    out.m[1][2] = atan(m.m[1][2]);
    out.m[1][3] = atan(m.m[1][3]);
    out.m[2][0] = atan(m.m[2][0]);
    out.m[2][1] = atan(m.m[2][1]);
    out.m[2][2] = atan(m.m[2][2]);
    out.m[2][3] = atan(m.m[2][3]);
    out.m[3][0] = atan(m.m[3][0]);
    out.m[3][1] = atan(m.m[3][1]);
    out.m[3][2] = atan(m.m[3][2]);
    out.m[3][3] = atan(m.m[3][3]);
    return out;
}

/* aether-c: mat_sum (4, 4) f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_mat4x4_sum(aether_c_f64_mat4x4_t m)
{
    return ((m.m[3][3] * (aether_c_f64_t)1.0) + ((m.m[3][2] * (aether_c_f64_t)1.0) + ((m.m[3][1] * (aether_c_f64_t)1.0) + ((m.m[3][0] * (aether_c_f64_t)1.0) + ((m.m[2][3] * (aether_c_f64_t)1.0) + ((m.m[2][2] * (aether_c_f64_t)1.0) + ((m.m[2][1] * (aether_c_f64_t)1.0) + ((m.m[2][0] * (aether_c_f64_t)1.0) + ((m.m[1][3] * (aether_c_f64_t)1.0) + ((m.m[1][2] * (aether_c_f64_t)1.0) + ((m.m[1][1] * (aether_c_f64_t)1.0) + ((m.m[1][0] * (aether_c_f64_t)1.0) + ((m.m[0][3] * (aether_c_f64_t)1.0) + ((m.m[0][2] * (aether_c_f64_t)1.0) + ((m.m[0][1] * (aether_c_f64_t)1.0) + (m.m[0][0] * (aether_c_f64_t)1.0))))))))))))))));
}

/* aether-c: mat_mv (4, 4) f64 aether-c/1 */
static inline aether_c_f64_vec4_t aether_c_f64_mat4x4_mv(aether_c_f64_mat4x4_t m, aether_c_f64_vec4_t v)
{
    aether_c_f64_vec4_t out;
    out.v[0] = ((m.m[0][3] * v.v[3]) + ((m.m[0][2] * v.v[2]) + ((m.m[0][1] * v.v[1]) + (m.m[0][0] * v.v[0]))));
    out.v[1] = ((m.m[1][3] * v.v[3]) + ((m.m[1][2] * v.v[2]) + ((m.m[1][1] * v.v[1]) + (m.m[1][0] * v.v[0]))));
    out.v[2] = ((m.m[2][3] * v.v[3]) + ((m.m[2][2] * v.v[2]) + ((m.m[2][1] * v.v[1]) + (m.m[2][0] * v.v[0]))));
    out.v[3] = ((m.m[3][3] * v.v[3]) + ((m.m[3][2] * v.v[2]) + ((m.m[3][1] * v.v[1]) + (m.m[3][0] * v.v[0]))));
    return out;
}

/* aether-c: mat_transpose (4, 4) f64 aether-c/1 */
static inline aether_c_f64_mat4x4_t aether_c_f64_mat4x4_transpose(aether_c_f64_mat4x4_t m)
{
    aether_c_f64_mat4x4_t out;
    out.m[0][0] = m.m[0][0];
    out.m[0][1] = m.m[1][0];
    out.m[0][2] = m.m[2][0];
    out.m[0][3] = m.m[3][0];
    out.m[1][0] = m.m[0][1];
    out.m[1][1] = m.m[1][1];
    out.m[1][2] = m.m[2][1];
    out.m[1][3] = m.m[3][1];
    out.m[2][0] = m.m[0][2];
    out.m[2][1] = m.m[1][2];
    out.m[2][2] = m.m[2][2];
    out.m[2][3] = m.m[3][2];
    out.m[3][0] = m.m[0][3];
    out.m[3][1] = m.m[1][3];
    out.m[3][2] = m.m[2][3];
    out.m[3][3] = m.m[3][3];
    return out;
}
// ---8<--- CORE END ---8<---
