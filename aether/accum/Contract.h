// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Contract.h
 * @brief The words that state how a sum over samples or a scatter adds, the
 * same in every build.
 *
 * `contract::ordered` adds in sample order, so that the bits of the result do
 * not depend on the launch; `contract::compensated` keeps the rounding error of
 * each addition and adds it back; `contract::automatic` states no rule, so the
 * build chooses. A sum or a scatter named with no contract adds compensated for
 * a scatter and leaves the choice to the target for a sum.
 */

namespace aether::contract {

/** @brief Tag of a sum or a scatter that adds in sample order. */
struct Ordered { };
/** @brief The value of tag `Ordered`. */
inline constexpr Ordered ordered{ };

/** @brief Tag of a sum or a scatter that carries the rounding error of each
 * addition along. */
struct Compensated { };
/** @brief The value of tag `Compensated`. */
inline constexpr Compensated compensated{ };

/** @brief Tag of a scatter that states no rule: the build chooses how the adds
 * that meet at one key combine. */
struct Automatic { };
/** @brief The value of tag `Automatic`. */
inline constexpr Automatic automatic{ };

} // namespace aether::contract
