// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Tags.h
 * @brief The words a group kernel is written with that mean the same in every
 * build: the order and scan tags, the edge rule type and the axis parameter.
 */

#include <cstddef>

#include "aether/view/View.h"

namespace aether {

namespace order {
/** @brief Tag of `Group::sum`: add the members' values one after another, in
 * the order of their samples. */
struct Sample { };
/** @brief The value of tag `Sample`. */
inline constexpr Sample sample{ };

/** @brief The retired name of `order::sample`: a sum given it does not
 * compile, and the error names `order::sample`. */
struct Lane { };
/** @brief The value of tag `Lane`. */
inline constexpr Lane lane{ };
} // namespace order

namespace detail {
/** @brief False for every `V`: a `static_assert` on it fails only where the
 * template that holds it is used. */
template<class V>
inline constexpr bool retired = false;
} // namespace detail

/** @brief Tag of `Group::scan`: the running sum leaves out the lane's own
 * value. */
struct Exclusive { };
/** @brief The value of tag `Exclusive`. */
inline constexpr Exclusive exclusive{ };

/** @brief An edge rule of `aether/view/Edge.h` that returns an index
 * (`edge::clamp`, `edge::wrap`, `edge::unchecked`), as `Scratch::at` takes it.
 */
using EdgeRule = std::size_t (*)(int, std::size_t);

/**
 * @brief One axis of the launch shape, taken by a kernel as a parameter named
 * after the axis; `Extent` is its sample count or `dyn` when the launch
 * decides.
 * Only the first axis of a launch may be `dyn`.
 */
template<std::size_t Extent>
class Axis {
public:
    /** @brief Makes an axis with no label (a null pointer). */
    constexpr Axis() = default;
    /** @brief The axis named `label`, as the launch hands it to the kernel. */
    AETHER_DEVICEHOST()
    explicit constexpr Axis(const char* label)
        : label_(label)
    {
    }

    /** @brief The name of the axis (the parameter's name). */
    AETHER_DEVICEHOST() constexpr const char* label() const { return label_; }

private:
    const char* label_ = nullptr;
};

} // namespace aether
