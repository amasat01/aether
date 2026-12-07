// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 mat4x4 -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = bf073f1e7ca6faabd35b3c8da2796a58) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

#ifndef AETHER_C_F32_MAT4X4_T
#define AETHER_C_F32_MAT4X4_T
typedef struct { aether_c_f32_t m[4][4]; } aether_c_f32_mat4x4_t;
#endif

#ifndef AETHER_C_F32_VEC4_T
#define AETHER_C_F32_VEC4_T
typedef struct { aether_c_f32_t v[4]; } aether_c_f32_vec4_t;
#endif

/* aether-c: mat_add (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_add(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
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

/* aether-c: mat_sub (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_sub(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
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

/* aether-c: mat_mul (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_mul(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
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

/* aether-c: mat_cwise_div (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_cwise_div(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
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

/* aether-c: mat_scale (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_scale(aether_c_f32_mat4x4_t a, aether_c_f32_t s)
{
    aether_c_f32_mat4x4_t out;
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

/* aether-c: mat_div_s (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_div_s(aether_c_f32_mat4x4_t a, aether_c_f32_t s)
{
    aether_c_f32_mat4x4_t out;
    const aether_c_f32_t r = ((aether_c_f32_t)1.0 / s);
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

/* aether-c: mat_min (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_min(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = fminf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fminf(a.m[0][1], b.m[0][1]);
    out.m[0][2] = fminf(a.m[0][2], b.m[0][2]);
    out.m[0][3] = fminf(a.m[0][3], b.m[0][3]);
    out.m[1][0] = fminf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fminf(a.m[1][1], b.m[1][1]);
    out.m[1][2] = fminf(a.m[1][2], b.m[1][2]);
    out.m[1][3] = fminf(a.m[1][3], b.m[1][3]);
    out.m[2][0] = fminf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fminf(a.m[2][1], b.m[2][1]);
    out.m[2][2] = fminf(a.m[2][2], b.m[2][2]);
    out.m[2][3] = fminf(a.m[2][3], b.m[2][3]);
    out.m[3][0] = fminf(a.m[3][0], b.m[3][0]);
    out.m[3][1] = fminf(a.m[3][1], b.m[3][1]);
    out.m[3][2] = fminf(a.m[3][2], b.m[3][2]);
    out.m[3][3] = fminf(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_max (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_max(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = fmaxf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = fmaxf(a.m[0][1], b.m[0][1]);
    out.m[0][2] = fmaxf(a.m[0][2], b.m[0][2]);
    out.m[0][3] = fmaxf(a.m[0][3], b.m[0][3]);
    out.m[1][0] = fmaxf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = fmaxf(a.m[1][1], b.m[1][1]);
    out.m[1][2] = fmaxf(a.m[1][2], b.m[1][2]);
    out.m[1][3] = fmaxf(a.m[1][3], b.m[1][3]);
    out.m[2][0] = fmaxf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = fmaxf(a.m[2][1], b.m[2][1]);
    out.m[2][2] = fmaxf(a.m[2][2], b.m[2][2]);
    out.m[2][3] = fmaxf(a.m[2][3], b.m[2][3]);
    out.m[3][0] = fmaxf(a.m[3][0], b.m[3][0]);
    out.m[3][1] = fmaxf(a.m[3][1], b.m[3][1]);
    out.m[3][2] = fmaxf(a.m[3][2], b.m[3][2]);
    out.m[3][3] = fmaxf(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_pow (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_pow(aether_c_f32_mat4x4_t a, aether_c_f32_mat4x4_t b)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = powf(a.m[0][0], b.m[0][0]);
    out.m[0][1] = powf(a.m[0][1], b.m[0][1]);
    out.m[0][2] = powf(a.m[0][2], b.m[0][2]);
    out.m[0][3] = powf(a.m[0][3], b.m[0][3]);
    out.m[1][0] = powf(a.m[1][0], b.m[1][0]);
    out.m[1][1] = powf(a.m[1][1], b.m[1][1]);
    out.m[1][2] = powf(a.m[1][2], b.m[1][2]);
    out.m[1][3] = powf(a.m[1][3], b.m[1][3]);
    out.m[2][0] = powf(a.m[2][0], b.m[2][0]);
    out.m[2][1] = powf(a.m[2][1], b.m[2][1]);
    out.m[2][2] = powf(a.m[2][2], b.m[2][2]);
    out.m[2][3] = powf(a.m[2][3], b.m[2][3]);
    out.m[3][0] = powf(a.m[3][0], b.m[3][0]);
    out.m[3][1] = powf(a.m[3][1], b.m[3][1]);
    out.m[3][2] = powf(a.m[3][2], b.m[3][2]);
    out.m[3][3] = powf(a.m[3][3], b.m[3][3]);
    return out;
}

/* aether-c: mat_neg (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_neg(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = (m.m[0][0] * (aether_c_f32_t)-1.0);
    out.m[0][1] = (m.m[0][1] * (aether_c_f32_t)-1.0);
    out.m[0][2] = (m.m[0][2] * (aether_c_f32_t)-1.0);
    out.m[0][3] = (m.m[0][3] * (aether_c_f32_t)-1.0);
    out.m[1][0] = (m.m[1][0] * (aether_c_f32_t)-1.0);
    out.m[1][1] = (m.m[1][1] * (aether_c_f32_t)-1.0);
    out.m[1][2] = (m.m[1][2] * (aether_c_f32_t)-1.0);
    out.m[1][3] = (m.m[1][3] * (aether_c_f32_t)-1.0);
    out.m[2][0] = (m.m[2][0] * (aether_c_f32_t)-1.0);
    out.m[2][1] = (m.m[2][1] * (aether_c_f32_t)-1.0);
    out.m[2][2] = (m.m[2][2] * (aether_c_f32_t)-1.0);
    out.m[2][3] = (m.m[2][3] * (aether_c_f32_t)-1.0);
    out.m[3][0] = (m.m[3][0] * (aether_c_f32_t)-1.0);
    out.m[3][1] = (m.m[3][1] * (aether_c_f32_t)-1.0);
    out.m[3][2] = (m.m[3][2] * (aether_c_f32_t)-1.0);
    out.m[3][3] = (m.m[3][3] * (aether_c_f32_t)-1.0);
    return out;
}

/* aether-c: mat_abs (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_abs(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = fabsf(m.m[0][0]);
    out.m[0][1] = fabsf(m.m[0][1]);
    out.m[0][2] = fabsf(m.m[0][2]);
    out.m[0][3] = fabsf(m.m[0][3]);
    out.m[1][0] = fabsf(m.m[1][0]);
    out.m[1][1] = fabsf(m.m[1][1]);
    out.m[1][2] = fabsf(m.m[1][2]);
    out.m[1][3] = fabsf(m.m[1][3]);
    out.m[2][0] = fabsf(m.m[2][0]);
    out.m[2][1] = fabsf(m.m[2][1]);
    out.m[2][2] = fabsf(m.m[2][2]);
    out.m[2][3] = fabsf(m.m[2][3]);
    out.m[3][0] = fabsf(m.m[3][0]);
    out.m[3][1] = fabsf(m.m[3][1]);
    out.m[3][2] = fabsf(m.m[3][2]);
    out.m[3][3] = fabsf(m.m[3][3]);
    return out;
}

/* aether-c: mat_sqrt (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_sqrt(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = sqrtf(m.m[0][0]);
    out.m[0][1] = sqrtf(m.m[0][1]);
    out.m[0][2] = sqrtf(m.m[0][2]);
    out.m[0][3] = sqrtf(m.m[0][3]);
    out.m[1][0] = sqrtf(m.m[1][0]);
    out.m[1][1] = sqrtf(m.m[1][1]);
    out.m[1][2] = sqrtf(m.m[1][2]);
    out.m[1][3] = sqrtf(m.m[1][3]);
    out.m[2][0] = sqrtf(m.m[2][0]);
    out.m[2][1] = sqrtf(m.m[2][1]);
    out.m[2][2] = sqrtf(m.m[2][2]);
    out.m[2][3] = sqrtf(m.m[2][3]);
    out.m[3][0] = sqrtf(m.m[3][0]);
    out.m[3][1] = sqrtf(m.m[3][1]);
    out.m[3][2] = sqrtf(m.m[3][2]);
    out.m[3][3] = sqrtf(m.m[3][3]);
    return out;
}

/* aether-c: mat_rsqrt (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_rsqrt(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][0]));
    out.m[0][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][1]));
    out.m[0][2] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][2]));
    out.m[0][3] = ((aether_c_f32_t)1.0 / sqrtf(m.m[0][3]));
    out.m[1][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][0]));
    out.m[1][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][1]));
    out.m[1][2] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][2]));
    out.m[1][3] = ((aether_c_f32_t)1.0 / sqrtf(m.m[1][3]));
    out.m[2][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][0]));
    out.m[2][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][1]));
    out.m[2][2] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][2]));
    out.m[2][3] = ((aether_c_f32_t)1.0 / sqrtf(m.m[2][3]));
    out.m[3][0] = ((aether_c_f32_t)1.0 / sqrtf(m.m[3][0]));
    out.m[3][1] = ((aether_c_f32_t)1.0 / sqrtf(m.m[3][1]));
    out.m[3][2] = ((aether_c_f32_t)1.0 / sqrtf(m.m[3][2]));
    out.m[3][3] = ((aether_c_f32_t)1.0 / sqrtf(m.m[3][3]));
    return out;
}

/* aether-c: mat_exp (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_exp(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = expf(m.m[0][0]);
    out.m[0][1] = expf(m.m[0][1]);
    out.m[0][2] = expf(m.m[0][2]);
    out.m[0][3] = expf(m.m[0][3]);
    out.m[1][0] = expf(m.m[1][0]);
    out.m[1][1] = expf(m.m[1][1]);
    out.m[1][2] = expf(m.m[1][2]);
    out.m[1][3] = expf(m.m[1][3]);
    out.m[2][0] = expf(m.m[2][0]);
    out.m[2][1] = expf(m.m[2][1]);
    out.m[2][2] = expf(m.m[2][2]);
    out.m[2][3] = expf(m.m[2][3]);
    out.m[3][0] = expf(m.m[3][0]);
    out.m[3][1] = expf(m.m[3][1]);
    out.m[3][2] = expf(m.m[3][2]);
    out.m[3][3] = expf(m.m[3][3]);
    return out;
}

/* aether-c: mat_log (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_log(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = logf(m.m[0][0]);
    out.m[0][1] = logf(m.m[0][1]);
    out.m[0][2] = logf(m.m[0][2]);
    out.m[0][3] = logf(m.m[0][3]);
    out.m[1][0] = logf(m.m[1][0]);
    out.m[1][1] = logf(m.m[1][1]);
    out.m[1][2] = logf(m.m[1][2]);
    out.m[1][3] = logf(m.m[1][3]);
    out.m[2][0] = logf(m.m[2][0]);
    out.m[2][1] = logf(m.m[2][1]);
    out.m[2][2] = logf(m.m[2][2]);
    out.m[2][3] = logf(m.m[2][3]);
    out.m[3][0] = logf(m.m[3][0]);
    out.m[3][1] = logf(m.m[3][1]);
    out.m[3][2] = logf(m.m[3][2]);
    out.m[3][3] = logf(m.m[3][3]);
    return out;
}

/* aether-c: mat_sin (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_sin(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = sinf(m.m[0][0]);
    out.m[0][1] = sinf(m.m[0][1]);
    out.m[0][2] = sinf(m.m[0][2]);
    out.m[0][3] = sinf(m.m[0][3]);
    out.m[1][0] = sinf(m.m[1][0]);
    out.m[1][1] = sinf(m.m[1][1]);
    out.m[1][2] = sinf(m.m[1][2]);
    out.m[1][3] = sinf(m.m[1][3]);
    out.m[2][0] = sinf(m.m[2][0]);
    out.m[2][1] = sinf(m.m[2][1]);
    out.m[2][2] = sinf(m.m[2][2]);
    out.m[2][3] = sinf(m.m[2][3]);
    out.m[3][0] = sinf(m.m[3][0]);
    out.m[3][1] = sinf(m.m[3][1]);
    out.m[3][2] = sinf(m.m[3][2]);
    out.m[3][3] = sinf(m.m[3][3]);
    return out;
}

/* aether-c: mat_cos (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_cos(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = cosf(m.m[0][0]);
    out.m[0][1] = cosf(m.m[0][1]);
    out.m[0][2] = cosf(m.m[0][2]);
    out.m[0][3] = cosf(m.m[0][3]);
    out.m[1][0] = cosf(m.m[1][0]);
    out.m[1][1] = cosf(m.m[1][1]);
    out.m[1][2] = cosf(m.m[1][2]);
    out.m[1][3] = cosf(m.m[1][3]);
    out.m[2][0] = cosf(m.m[2][0]);
    out.m[2][1] = cosf(m.m[2][1]);
    out.m[2][2] = cosf(m.m[2][2]);
    out.m[2][3] = cosf(m.m[2][3]);
    out.m[3][0] = cosf(m.m[3][0]);
    out.m[3][1] = cosf(m.m[3][1]);
    out.m[3][2] = cosf(m.m[3][2]);
    out.m[3][3] = cosf(m.m[3][3]);
    return out;
}

/* aether-c: mat_tan (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_tan(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = tanf(m.m[0][0]);
    out.m[0][1] = tanf(m.m[0][1]);
    out.m[0][2] = tanf(m.m[0][2]);
    out.m[0][3] = tanf(m.m[0][3]);
    out.m[1][0] = tanf(m.m[1][0]);
    out.m[1][1] = tanf(m.m[1][1]);
    out.m[1][2] = tanf(m.m[1][2]);
    out.m[1][3] = tanf(m.m[1][3]);
    out.m[2][0] = tanf(m.m[2][0]);
    out.m[2][1] = tanf(m.m[2][1]);
    out.m[2][2] = tanf(m.m[2][2]);
    out.m[2][3] = tanf(m.m[2][3]);
    out.m[3][0] = tanf(m.m[3][0]);
    out.m[3][1] = tanf(m.m[3][1]);
    out.m[3][2] = tanf(m.m[3][2]);
    out.m[3][3] = tanf(m.m[3][3]);
    return out;
}

/* aether-c: mat_tanh (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_tanh(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = tanhf(m.m[0][0]);
    out.m[0][1] = tanhf(m.m[0][1]);
    out.m[0][2] = tanhf(m.m[0][2]);
    out.m[0][3] = tanhf(m.m[0][3]);
    out.m[1][0] = tanhf(m.m[1][0]);
    out.m[1][1] = tanhf(m.m[1][1]);
    out.m[1][2] = tanhf(m.m[1][2]);
    out.m[1][3] = tanhf(m.m[1][3]);
    out.m[2][0] = tanhf(m.m[2][0]);
    out.m[2][1] = tanhf(m.m[2][1]);
    out.m[2][2] = tanhf(m.m[2][2]);
    out.m[2][3] = tanhf(m.m[2][3]);
    out.m[3][0] = tanhf(m.m[3][0]);
    out.m[3][1] = tanhf(m.m[3][1]);
    out.m[3][2] = tanhf(m.m[3][2]);
    out.m[3][3] = tanhf(m.m[3][3]);
    return out;
}

/* aether-c: mat_asin (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_asin(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = asinf(m.m[0][0]);
    out.m[0][1] = asinf(m.m[0][1]);
    out.m[0][2] = asinf(m.m[0][2]);
    out.m[0][3] = asinf(m.m[0][3]);
    out.m[1][0] = asinf(m.m[1][0]);
    out.m[1][1] = asinf(m.m[1][1]);
    out.m[1][2] = asinf(m.m[1][2]);
    out.m[1][3] = asinf(m.m[1][3]);
    out.m[2][0] = asinf(m.m[2][0]);
    out.m[2][1] = asinf(m.m[2][1]);
    out.m[2][2] = asinf(m.m[2][2]);
    out.m[2][3] = asinf(m.m[2][3]);
    out.m[3][0] = asinf(m.m[3][0]);
    out.m[3][1] = asinf(m.m[3][1]);
    out.m[3][2] = asinf(m.m[3][2]);
    out.m[3][3] = asinf(m.m[3][3]);
    return out;
}

/* aether-c: mat_acos (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_acos(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = acosf(m.m[0][0]);
    out.m[0][1] = acosf(m.m[0][1]);
    out.m[0][2] = acosf(m.m[0][2]);
    out.m[0][3] = acosf(m.m[0][3]);
    out.m[1][0] = acosf(m.m[1][0]);
    out.m[1][1] = acosf(m.m[1][1]);
    out.m[1][2] = acosf(m.m[1][2]);
    out.m[1][3] = acosf(m.m[1][3]);
    out.m[2][0] = acosf(m.m[2][0]);
    out.m[2][1] = acosf(m.m[2][1]);
    out.m[2][2] = acosf(m.m[2][2]);
    out.m[2][3] = acosf(m.m[2][3]);
    out.m[3][0] = acosf(m.m[3][0]);
    out.m[3][1] = acosf(m.m[3][1]);
    out.m[3][2] = acosf(m.m[3][2]);
    out.m[3][3] = acosf(m.m[3][3]);
    return out;
}

/* aether-c: mat_atan (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_atan(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
    out.m[0][0] = atanf(m.m[0][0]);
    out.m[0][1] = atanf(m.m[0][1]);
    out.m[0][2] = atanf(m.m[0][2]);
    out.m[0][3] = atanf(m.m[0][3]);
    out.m[1][0] = atanf(m.m[1][0]);
    out.m[1][1] = atanf(m.m[1][1]);
    out.m[1][2] = atanf(m.m[1][2]);
    out.m[1][3] = atanf(m.m[1][3]);
    out.m[2][0] = atanf(m.m[2][0]);
    out.m[2][1] = atanf(m.m[2][1]);
    out.m[2][2] = atanf(m.m[2][2]);
    out.m[2][3] = atanf(m.m[2][3]);
    out.m[3][0] = atanf(m.m[3][0]);
    out.m[3][1] = atanf(m.m[3][1]);
    out.m[3][2] = atanf(m.m[3][2]);
    out.m[3][3] = atanf(m.m[3][3]);
    return out;
}

/* aether-c: mat_sum (4, 4) f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_mat4x4_sum(aether_c_f32_mat4x4_t m)
{
    return ((m.m[3][3] * (aether_c_f32_t)1.0) + ((m.m[3][2] * (aether_c_f32_t)1.0) + ((m.m[3][1] * (aether_c_f32_t)1.0) + ((m.m[3][0] * (aether_c_f32_t)1.0) + ((m.m[2][3] * (aether_c_f32_t)1.0) + ((m.m[2][2] * (aether_c_f32_t)1.0) + ((m.m[2][1] * (aether_c_f32_t)1.0) + ((m.m[2][0] * (aether_c_f32_t)1.0) + ((m.m[1][3] * (aether_c_f32_t)1.0) + ((m.m[1][2] * (aether_c_f32_t)1.0) + ((m.m[1][1] * (aether_c_f32_t)1.0) + ((m.m[1][0] * (aether_c_f32_t)1.0) + ((m.m[0][3] * (aether_c_f32_t)1.0) + ((m.m[0][2] * (aether_c_f32_t)1.0) + ((m.m[0][1] * (aether_c_f32_t)1.0) + (m.m[0][0] * (aether_c_f32_t)1.0))))))))))))))));
}

/* aether-c: mat_mv (4, 4) f32 aether-c/1 */
static inline aether_c_f32_vec4_t aether_c_f32_mat4x4_mv(aether_c_f32_mat4x4_t m, aether_c_f32_vec4_t v)
{
    aether_c_f32_vec4_t out;
    out.v[0] = ((m.m[0][3] * v.v[3]) + ((m.m[0][2] * v.v[2]) + ((m.m[0][1] * v.v[1]) + (m.m[0][0] * v.v[0]))));
    out.v[1] = ((m.m[1][3] * v.v[3]) + ((m.m[1][2] * v.v[2]) + ((m.m[1][1] * v.v[1]) + (m.m[1][0] * v.v[0]))));
    out.v[2] = ((m.m[2][3] * v.v[3]) + ((m.m[2][2] * v.v[2]) + ((m.m[2][1] * v.v[1]) + (m.m[2][0] * v.v[0]))));
    out.v[3] = ((m.m[3][3] * v.v[3]) + ((m.m[3][2] * v.v[2]) + ((m.m[3][1] * v.v[1]) + (m.m[3][0] * v.v[0]))));
    return out;
}

/* aether-c: mat_transpose (4, 4) f32 aether-c/1 */
static inline aether_c_f32_mat4x4_t aether_c_f32_mat4x4_transpose(aether_c_f32_mat4x4_t m)
{
    aether_c_f32_mat4x4_t out;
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
