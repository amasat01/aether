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
 * each addition and adds it back. A sum or a scatter named with no contract
 * leaves the choice to the target.
 */

namespace aether::contract {

/** @brief Tag of a sum or a scatter that adds in sample order. */
struct Ordered { };
inline constexpr Ordered ordered{ };

/** @brief Tag of a sum or a scatter that carries the rounding error of each
 * addition along. */
struct Compensated { };
inline constexpr Compensated compensated{ };

} // namespace aether::contract
