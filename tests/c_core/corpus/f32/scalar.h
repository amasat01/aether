// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f32 scalar -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = a039a198c9d9c6b228bf3693eef4bfc0) ---8<---
#ifndef AETHER_C_F32_T
#define AETHER_C_F32_T
typedef float aether_c_f32_t;
#endif

/* aether-c: rsqrt () f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_rsqrt(aether_c_f32_t x)
{
    return ((aether_c_f32_t)1.0 / sqrtf(x));
}

/* aether-c: sign () f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_sign(aether_c_f32_t x)
{
    return (x > (aether_c_f32_t)0.0) ? (aether_c_f32_t)1.0 : ((x < (aether_c_f32_t)0.0) ? (aether_c_f32_t)-1.0 : (aether_c_f32_t)0.0);
}

/* aether-c: clip () f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_clip(aether_c_f32_t x, aether_c_f32_t lo, aether_c_f32_t hi)
{
    const aether_c_f32_t t = ((x >= lo) || (x != x)) ? x : lo;
    return ((t <= hi) || (t != t)) ? t : hi;
}

/* aether-c: remainder () f32 aether-c/1 */
static inline aether_c_f32_t aether_c_f32_remainder(aether_c_f32_t a, aether_c_f32_t b)
{
    aether_c_f32_t m = fmodf(a, b);
    if (m != (aether_c_f32_t)0.0) {
        if ((b < (aether_c_f32_t)0.0) != (m < (aether_c_f32_t)0.0)) {
            m += b;
        }
    } else {
        m = copysignf((aether_c_f32_t)0.0, b);
    }
    return m;
}
// ---8<--- CORE END ---8<---
