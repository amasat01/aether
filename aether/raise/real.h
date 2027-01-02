// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file real.h
 * @brief The scalar a kernel is written against, the role types of its planes
 * and the math it may call.
 *
 * The arm is chosen at build: the normal arm computes with double, the trace
 * arm builds the IR.
 */

#include <cmath>

#include "aether/macros.h"
#include "raptor_integers.h"

#ifdef AETHER_TRACE
#include "aether/raise/overloads.h"
#include "aether/raise/trace.h"
#endif

namespace aether {

#ifdef AETHER_TRACE
/** @brief The kernel's real scalar: a traced value while a kernel is
 * recorded. */
using Real  = trace::Real;
/** @brief The kernel's integer scalar: a traced value while a kernel is
 * recorded. */
using Int   = trace::Int;
/** @brief The kernel's 32-bit integer scalar: a traced value while a kernel is
 * recorded. */
using Int32 = trace::Int32;
#else
/** @brief The kernel's real scalar: a `double`. */
using Real  = double;
/** @brief The kernel's integer scalar: the library's `raptor_i32`. */
using Int   = raptor_i32;
/** @brief The kernel's 32-bit integer scalar: the library's `raptor_int32`. */
using Int32 = raptor_int32;
namespace math {
// Callable from device code as well: a kernel text built for a device sees
// these beside the library's own templates, and a plain function wins the call.
AETHER_DEVICEHOST() inline Real abs(Real x)
{
    return std::fabs(x);
}
AETHER_DEVICEHOST() inline Real sqrt(Real x)
{
    return std::sqrt(x);
}
} // namespace math
#endif

#ifdef AETHER_TRACE
/** @brief The condition of a `while` with the most iterations it may run. */
inline trace::Bool bounded(trace::Bool condition, long)
{
    return condition;
}
#endif
/** @brief The condition of a `while` with the most iterations it may run;
 * the plain condition outside a recording. */
inline bool bounded(bool condition, long)
{
    return condition;
}

/**
 * @brief One value per sample, read. A role type is the scalar itself: the body
 * computes with plain scalars, and the role is read from the kernel's
 * declaration.
 */
template<class T>
using PerSample = T;

/** @brief One value for the whole run, read. */
template<class T>
using Uniform = T;

/** @brief One value per sample, written. */
template<class T>
using Mutable = T&;

} // namespace aether
