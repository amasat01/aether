// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file refusal.h
 * @brief What an author header uses to stop a normal build at the entry of a
 * form that only the raise gives a meaning to.
 *
 * A form of that kind states an element of the kernel's IR (a reduction over
 * all the samples, the sample's place in the launch, ...); no single call of
 * the kernel can run it. Each entry places `static_assert(detail::notRunnable
 * <...>, AETHER_NOT_RUNNABLE("aether::name"))` in its body, so a native build
 * stops with one message that names the entry, and the trace arm replaces the
 * header with one that records the element (`aether/raise/arm`).
 */

/** @brief The message of an entry that cannot run in a native build; `what` is
 * the entry's name as the author wrote it. */
#define AETHER_NOT_RUNNABLE(what)                                              \
    what " cannot run in a native build: raise the kernel with the raise "     \
         "driver (the trace arm) and run the unit it writes"

namespace aether::detail {

/** @brief False for every argument; a dependent condition keeps a
 * `static_assert` from firing until an entry is used. */
template<class...>
inline constexpr bool notRunnable = false;

/** @brief Declared and never defined: the value an entry that cannot run
 * would return, so that the compiler reports that entry and nothing after it.
 */
template<class T>
T refusedValue();

} // namespace aether::detail
