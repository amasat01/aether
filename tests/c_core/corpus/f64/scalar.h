// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// part: f64 scalar -- included by tests/c_core/aether_c_corpus.h

// ---8<--- CORE BEGIN (md5 = 92e9b902a434844e5db19962c4ba5794) ---8<---
#ifndef AETHER_C_F64_T
#define AETHER_C_F64_T
typedef double aether_c_f64_t;
#endif

/* aether-c: rsqrt () f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_rsqrt(aether_c_f64_t x)
{
    return ((aether_c_f64_t)1.0 / sqrt(x));
}

/* aether-c: sign () f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_sign(aether_c_f64_t x)
{
    return (x > (aether_c_f64_t)0.0) ? (aether_c_f64_t)1.0 : ((x < (aether_c_f64_t)0.0) ? (aether_c_f64_t)-1.0 : (aether_c_f64_t)0.0);
}

/* aether-c: clip () f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_clip(aether_c_f64_t x, aether_c_f64_t lo, aether_c_f64_t hi)
{
    const aether_c_f64_t t = ((x >= lo) || (x != x)) ? x : lo;
    return ((t <= hi) || (t != t)) ? t : hi;
}

/* aether-c: remainder () f64 aether-c/1 */
static inline aether_c_f64_t aether_c_f64_remainder(aether_c_f64_t a, aether_c_f64_t b)
{
    aether_c_f64_t m = fmod(a, b);
    if (m != (aether_c_f64_t)0.0) {
        if ((b < (aether_c_f64_t)0.0) != (m < (aether_c_f64_t)0.0)) {
            m += b;
        }
    } else {
        m = copysign((aether_c_f64_t)0.0, b);
    }
    return m;
}
// ---8<--- CORE END ---8<---
