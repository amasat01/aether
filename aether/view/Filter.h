// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Filter.h
 * @brief The filters of a table read at a real coordinate: which stored elements the value comes from.
 *
 * `nearest` is the element at `floor(x + 0.5)`, a half rounding up; `linear` weighs the element at `floor(x)` and the
 * next by `1 - w` and `w`, with `w` the fraction of `x`. A whole coordinate is the stored element itself under either.
 * The edge rule of the read (`aether/view/Edge.h`) decides what a neighbour outside the table is.
 */

namespace aether::filter {

/** @brief Which stored elements a read at a real coordinate combines. */
enum Rule {
    nearest,
    linear,
};

} // namespace aether::filter
