// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0
#pragma once
/**
 * @file emulated.h
 * @brief The emulated precision as a consumer sees it: the cell one emulated real is stored in, the partial one sum is
 *        carried in, their widths, the three folds over planes of them, and the host's pack and unpack.
 *
 * This is the one header a consumer includes for emulated work. Everything it states is in terms of the cell, the
 * partial and a fold's own `Row` and `Value` types; how the precision is emulated stays behind it, so a consumer that
 * names only `aether::emulated` is unchanged when the emulation is.
 *
 * A fold reduces rows to one cell:
 *   - `empty()` is the value of no rows; `lift(row)` the value of one row;
 *   - `join(low, high)` merges `high` into `low`; joined in a fixed order (a fixed tree), the result is the same bits on
 *     every run;
 *   - `keep(value)` is the row a value is stored as between levels of a fold (a scratch plane of `Row`), and
 *     `lift(keep(v))` folds on as `v` does;
 *   - `cell(value)` is the value as the cell it ends in;
 *   - on the device, `shuffle_down`, `shuffle_up` and `shuffle_xor` move a whole value between the lanes of a warp, bit
 *     for bit, as `__shfl_*_sync` moves a word.
 * `SumFold`'s rows are partials: a partial carries its own compensation (`partial_compensated`), so a plane of partials
 * holds everything the sum needs and no residual plane goes beside it. `MaxFold`'s and `MinFold`'s rows are cells.
 * A zeroed plane of partials is a plane of empty sums.
 */
#include <cstdint>
#ifndef __CUDACC_RTC__
#include <cmath>
#include <cstdio>
#include <string>
#endif

#include "aether/banded/Accum.h"
#include "aether/banded/Band.h"
#include "aether/banded/BandedReal.h"
#include "aether/macros.h"
#ifndef __CUDACC_RTC__
#include "aether/err/Error.h"
#endif

namespace aether {
namespace emulated {

/// One emulated real, as a plane of the precision stores it (`cell_bytes` bytes, trivially copyable).
using Cell = banded::BandedReal;
/// One partial sum with its compensation, as a scratch plane of a sum stores it (`partial_bytes` bytes; all-zero bytes are
/// the empty sum).
using Partial = banded::BandPartial;

/// The bytes of one cell: a user's array of the precision holds one cell per element.
inline constexpr std::uint32_t cell_bytes = sizeof(Cell);
/// The bytes of one partial.
inline constexpr std::uint32_t partial_bytes = sizeof(Partial);
/// A partial carries the compensation of its sum: a fold over partials needs no residual plane beside them.
inline constexpr bool partial_compensated = true;

namespace detail {

#if defined(__CUDACC__)
/// The carrier moved between lanes as its three raw words.
template<class Move>
AETHER_DEVICE() AETHER_FORCEINLINE() banded::Band shuffle_carrier(const banded::Band& v, Move move)
{
    std::uint32_t hi, lo, tail;
    v.toBits(hi, lo, tail);
    return banded::Band::fromBits(move(hi), move(lo), move(tail));
}

/// The running sum moved between lanes: its carrier and its compensation (a fresh renormalise cadence, as a partial's).
template<class Move>
AETHER_DEVICE() AETHER_FORCEINLINE() banded::BandAccum shuffle_sum(const banded::BandAccum& v, Move move)
{
    banded::BandAccum o;
    o.s = shuffle_carrier(v.s, move);
    o.c = __uint_as_float(move(__float_as_uint(v.c)));
    return o;
}
#endif

} // namespace detail

/// The sum of rows of partials, ending in a cell.
struct SumFold {
    /// A row of the fold: one partial.
    using Row = Partial;
    /// A running sum.
    using Value = banded::BandAccum;

    /// The sum of no rows.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Value empty() { return Value{}; }
    /// The sum the partial `row` holds.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Value lift(const Row& row) { return Value::fromPartial(row); }
    /// Merges `high` into `low`, compensations included.
    static AETHER_DEVICEHOST() AETHER_FORCEINLINE() void join(Value& low, const Value& high) { low.combine(high); }
    /// The partial `value` is stored as.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Row keep(const Value& value) { return value.partial(); }
    /// The sum as a cell (one rounding of the compensated sum).
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Cell cell(const Value& value) { return value.toBandedReal(); }

#if defined(__CUDACC__)
    /// `value` of the lane `delta` above, as `__shfl_down_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_down(unsigned mask, const Value& value, unsigned delta)
    {
        return detail::shuffle_sum(value, [=](std::uint32_t w) { return __shfl_down_sync(mask, w, delta); });
    }
    /// `value` of the lane `delta` below, as `__shfl_up_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_up(unsigned mask, const Value& value, unsigned delta)
    {
        return detail::shuffle_sum(value, [=](std::uint32_t w) { return __shfl_up_sync(mask, w, delta); });
    }
    /// `value` of the lane `lane ^ lane_mask`, as `__shfl_xor_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_xor(unsigned mask, const Value& value, int lane_mask)
    {
        return detail::shuffle_sum(value, [=](std::uint32_t w) { return __shfl_xor_sync(mask, w, lane_mask); });
    }
#endif
};

/// The largest (`LARGEST`) or the smallest of rows of cells, under the precision's own compare.
template<bool LARGEST>
struct ExtremeFold {
    /// A row of the fold: one cell.
    using Row = Cell;
    /// A running extreme.
    using Value = banded::Band;

    /// The extreme of no rows: minus infinity for the largest, plus infinity for the smallest.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Value empty()
    {
        return Value(LARGEST ? -__builtin_inff() : __builtin_inff(), 0.0f, 0.0f);
    }
    /// The extreme of the one row `row`.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Value lift(const Row& row) { return Value(row); }
    /// Merges `high` into `low`.
    static AETHER_DEVICEHOST() AETHER_FORCEINLINE() void join(Value& low, const Value& high)
    {
        low = LARGEST ? banded::detail::fmax(low, high) : banded::detail::fmin(low, high);
    }
    /// The cell `value` is stored as.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Row keep(const Value& value) { return Row(value); }
    /// The extreme as a cell.
    [[nodiscard]] static AETHER_DEVICEHOST() AETHER_FORCEINLINE() Cell cell(const Value& value) { return Cell(value); }

#if defined(__CUDACC__)
    /// `value` of the lane `delta` above, as `__shfl_down_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_down(unsigned mask, const Value& value, unsigned delta)
    {
        return detail::shuffle_carrier(value, [=](std::uint32_t w) { return __shfl_down_sync(mask, w, delta); });
    }
    /// `value` of the lane `delta` below, as `__shfl_up_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_up(unsigned mask, const Value& value, unsigned delta)
    {
        return detail::shuffle_carrier(value, [=](std::uint32_t w) { return __shfl_up_sync(mask, w, delta); });
    }
    /// `value` of the lane `lane ^ lane_mask`, as `__shfl_xor_sync`.
    [[nodiscard]] static AETHER_DEVICE() AETHER_FORCEINLINE() Value shuffle_xor(unsigned mask, const Value& value, int lane_mask)
    {
        return detail::shuffle_carrier(value, [=](std::uint32_t w) { return __shfl_xor_sync(mask, w, lane_mask); });
    }
#endif
};

/// The largest of rows of cells.
using MaxFold = ExtremeFold<true>;
/// The smallest of rows of cells.
using MinFold = ExtremeFold<false>;

#ifndef __CUDACC_RTC__
/// Host only. The cell of `x`. A normal value whose magnitude is outside the range the precision holds is refused:
/// `aether::Error` naming `what` (the caller's name for the value), the value and the range. Zeros, subnormals, infinities
/// and NaN are not refused.
[[nodiscard]] inline Cell pack(double x, const char* what)
{
    if (std::isfinite(x) && !banded::detail::cell8Tier1Holds(x)) {
        char value[32];
        std::snprintf(value, sizeof value, "%.17g", x);
        throw Error(std::string(what) + ": value " + value + " is outside the range the emulated precision holds [2^"
            + std::to_string(banded::detail::kBandCell8FloorExp) + ", 2^"
            + std::to_string(banded::detail::kBandCell8CeilingExp + 1) + ")");
    }
    return Cell::fromDouble(x);
}

/// Host only. The value of `cell`, exactly: `unpack(pack(x, ...)) == x` for every `x` that `pack` accepts.
[[nodiscard]] inline double unpack(Cell cell) { return cell.toDouble(); }
#endif

} // namespace emulated
} // namespace aether
