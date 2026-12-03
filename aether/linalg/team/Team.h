// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Team.h
 * @brief `aether::linalg::team::Team`: the handle a team kernel runs under, and
 *        the sizes and loop helpers shared by the team family.
 *
 * A team is the set of threads that work on ONE matrix: a 1-D thread block on
 * the device (`rank() = threadIdx.x`, `size() = blockDim.x`, `barrier() = __syncthreads()`),
 * or on the host a team of size 1 (`rank() 0`, `barrier()` a no-op) or a team of host
 * threads that bring their own barrier. The team size is a performance
 * constant: every result in this family is bit-independent of it, and the
 * size-1 team is the CPU twin of the same code.
 *
 * Every team function is COLLECTIVE: all threads of the team call it with the
 * same arguments, and the matrices live in caller-provided scratch (global
 * memory, one slice per team). A function returns with its results visible to
 * the whole team. Scratch views alias freely only where a function says so.
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aether/group/Group.h"
#include "aether/macros.h"

namespace aether {
namespace linalg {
namespace team {

#ifndef RAPTOR_LINALG_TEAM_MAX_DIM
#error "aether/linalg/team: include the raptor wing's generated header (raptor_facts.h) before any aether team linalg header"
#endif

/** @brief Largest supported dimension of the team family (memory is the real bound). Its one home is the raptor wing
 *  (RAPTOR_LINALG_TEAM_MAX_DIM, from the wing's generated header). */
inline constexpr std::size_t max_dim = RAPTOR_LINALG_TEAM_MAX_DIM;

/** @brief Rows per tile of the QR reductions: fixed, so a sum never depends on the team size. */
inline constexpr std::size_t qrTile = 64;

namespace detail {

/** @brief `T` is `float` or `double` and `1 <= N <= max_dim`. */
template<class T, std::size_t N>
inline constexpr bool supported_v = (std::is_same_v<T, float> || std::is_same_v<T, double>) && N >= 1 && N <= max_dim;

} // namespace detail

/**
 * @brief The calling thread's place in its team: the group whose lanes are the
 * threads that work on one matrix.
 *
 * Plain data, passed by value, held by `aether::Group`: `rank()`, `size()` and
 * `barrier()` are the group's. A host team of several threads is made with
 * `Group::of`; on the device `barrier()` is the block barrier whatever the
 * group holds.
 */
struct Team : aether::Group {
    /** @brief The team of one thread. */
    AETHER_DEVICEHOST() constexpr Team() = default;

    /** @brief The team whose place, size and barrier are the group `g`'s. */
    AETHER_DEVICEHOST() constexpr explicit Team(const aether::Group& g)
        : aether::Group(g)
    {
    }

    /** @brief The team of the current thread block (1-D blocks) on the device; the team of 1 on the host. */
    AETHER_DEVICEHOST() static Team here()
    {
#if defined(__CUDA_ARCH__)
        return Team(aether::Group::of(static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x)));
#else
        return Team();
#endif
    }
};

/** @brief Scratch elements `qr` and `qrSolve` need as `work` for `cols` columns of `m` rows (`cols = max(N, k)`). */
AETHER_DEVICEHOST() constexpr std::size_t qrWorkSize(std::size_t m, std::size_t cols)
{
    return cols * ((m + qrTile - 1) / qrTile) + 1;
}

/** @brief Scratch elements `eigh` needs as `work`. */
AETHER_DEVICEHOST() constexpr std::size_t eighWorkSize(std::size_t n)
{
    return n * n + 4;
}

} // namespace team
} // namespace linalg
} // namespace aether
