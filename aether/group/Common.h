// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Common.h
 * @brief What the host and the device launcher of group kernels share: the axis
 * of a launch's grid, the kinds of membership and their spelling, the room of
 * one combine slot and the one way a launch is stopped. Host and device
 * translation units include it.
 */

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "aether/macros.h"

namespace aether {

/** @brief One axis of a launch: its label and its extent in samples. */
struct GridAxis {
    /** @brief Name of the axis, as a null-terminated string. */
    const char* label;
    /** @brief Number of samples along the axis. */
    std::size_t extent;
};

namespace detail {

/** @brief How the lanes of a launch are put into groups. */
enum class MembershipKind { count, axes, key };

/** @brief The bytes one lane's value takes in a combine's slot. */
inline constexpr std::size_t slotBytes = 32;

/** @brief Stops the program with the one message form of this library: what
 * is wrong; what to do. */
[[noreturn]] AETHER_HOST() inline void stopGroup(
    const std::string& entry, const std::string& wrong, const std::string& todo)
{
    std::fprintf(stderr, "aether::%s: %s; %s\n", entry.c_str(), wrong.c_str(),
        todo.c_str());
    std::abort();
}

/** @brief A membership as its author spells it, for a message: `count` for
 * `lanes`, the axis labels written `"row, col"` for `over`, `keys` for `key`,
 * and the largest group when `maxSize` states one. */
AETHER_HOST()
inline std::string spelledMembership(MembershipKind kind, long count,
    const std::string& axes, long keys, long maxSize)
{
    std::string text;
    switch (kind) {
    case MembershipKind::count:
        text = "lanes(" + std::to_string(count) + ")";
        break;
    case MembershipKind::axes:
        text = "over(" + axes + ")";
        break;
    case MembershipKind::key:
        text = "key(plane, " + std::to_string(keys) + ")";
        break;
    }
    if (maxSize >= 0) {
        text += ", maxSize(" + std::to_string(maxSize) + ")";
    }
    return text;
}

} // namespace detail
} // namespace aether
