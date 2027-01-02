// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file typedefs.h
 * @brief `aether::idx_t`/`aether::dims_t` — the canonical index/dimension
 *        alias family, the address type of the IR contract.
 *
 * The width is not stated here: it is `raptor_address_t` of the contract's
 * generated `raptor_integers.h`, 32 bits by default and 64 bits when the
 * build defines `RAPTOR_ADDRESS_BITS=64` (the one switch). Consumers use
 * `idx_t`/`dims_t`, never a raw fixed-width integer. The switch changes
 * `View`/`Chunk` layout — rebuild the world, never mixable across binaries
 * in one process (DLPack strides stay `int64` regardless, so export is
 * unaffected). Host-side sizes (byte counts, capacities) stay `std::size_t`
 * — this is the element/dimension index family, `aether::offset_t`'s own
 * (`aether/index/Offset.h`). Included by `aether/aether.h`, and by
 * `device.h`.
 */

#ifdef AETHER_INDEX_T
#error "AETHER_INDEX_T is retired: the address width is set by RAPTOR_ADDRESS_BITS (32 or 64), e.g. -DRAPTOR_ADDRESS_BITS=64"
#endif

#include <cstddef>

#include "raptor_integers.h"

namespace aether {

/** @brief The index/dimension base type: the contract's address type. */
using index_base_t = raptor_address_t;
/** @brief Bytes of the address type, as the contract states them. */
inline constexpr std::size_t index_bytes = RAPTOR_ADDRESS_BYTES;
/** @brief Array-index/size alias, the address type. */
using idx_t = index_base_t;
/** @brief Dimension-count alias, the address type. */
using dims_t = index_base_t;

} // namespace aether
