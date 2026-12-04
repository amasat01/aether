// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file atomic.h
 * @brief The library's atomic updates of one element, `aether::accum::atomic`,
 * for the trace arm: each call records the IR `update` of the plane at the
 * element's index.
 *
 * The element is the traced slot `plane(k)` of a view. An update commits at
 * once, so it may not sit in a branch or a loop body. The folds (`minAt`,
 * `maxAt`, `andAt`, `orAt`, `xorAt`) return nothing, because the IR's update of
 * those operations has no old value; `fetchAddAt`, `exchangeAt` and
 * `compareExchangeAt` return the value the element held, as the IR update does
 * with `returns_old`.
 */

#include <string>
#include <vector>

#include "aether/raise/views.h"

namespace aether::accum::atomic {

namespace detail {

/**
 * @brief Records the update `op` of the element `slot` with the operands
 * `values` (the value, then the expected value of a compare-exchange), and
 * returns its node. A value is converted to the plane's element type, as the
 * library converts it.
 */
template<class V>
rx_node record(const trace::planes::Slot<V>& slot, const char* op,
    bool returnsOld, std::vector<rx_node> values)
{
    trace::planes::ViewPlane& plane = slot.plane();
    plane.requireWritable("updates");
    plane.requireUnconditional("an atomic update");
    plane.computedAccum = true;
    for (rx_node& value : values) {
        if (std::string(V().dtype()) != plane.dtype)
            value = trace::makeOp(
                "cast", { value }, std::string("'") + plane.dtype + "'");
    }
    values.push_back(slot.key());
    const std::string summation = std::string(op) == "add" ? "plain" : "auto";
    const rx_node node          = trace::makeNode("Update", plane.dtype, values,
        "(('kind', 'update'), ('role', 'plane_out'), ('name', '" + plane.name
            + "'), ('op', '" + op
            + "'), ('conflict', 'unique'), "
              "('summation', '"
            + summation + "'), ('order', 'any'), ('returns_old', "
            + (returnsOld ? "True" : "False")
            + "), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))");
    trace::tape().commit(node, plane.name);
    return node;
}

} // namespace detail

/** @brief Atomic minimum of `value` into the element `slot`. */
template<class V, class T>
void minAt(trace::planes::Slot<V> slot, T value)
{
    detail::record(slot, "min", false, { V(value).node() });
}

/** @brief Atomic maximum of `value` into the element `slot`. */
template<class V, class T>
void maxAt(trace::planes::Slot<V> slot, T value)
{
    detail::record(slot, "max", false, { V(value).node() });
}

/** @brief Atomic bitwise and of `bits` into the integer element `slot`. */
template<class V, class T>
void andAt(trace::planes::Slot<V> slot, T bits)
{
    detail::record(slot, "and", false, { V(bits).node() });
}

/** @brief Atomic bitwise or of `bits` into the integer element `slot`. */
template<class V, class T>
void orAt(trace::planes::Slot<V> slot, T bits)
{
    detail::record(slot, "or", false, { V(bits).node() });
}

/** @brief Atomic bitwise xor of `bits` into the integer element `slot`. */
template<class V, class T>
void xorAt(trace::planes::Slot<V> slot, T bits)
{
    detail::record(slot, "xor", false, { V(bits).node() });
}

/** @brief Atomic add of `term` into the element `slot`; the value the element
 * held before. */
template<class V, class T>
V fetchAddAt(trace::planes::Slot<V> slot, T term)
{
    return V(detail::record(slot, "add", true, { V(term).node() }));
}

/** @brief Atomic exchange: the element takes `value`; the value it held. */
template<class V, class T>
V exchangeAt(trace::planes::Slot<V> slot, T value)
{
    return V(detail::record(slot, "exchange", true, { V(value).node() }));
}

/** @brief Atomic compare-exchange: the element takes `desired` when it holds
 * `expected`; the value it held. */
template<class V, class T, class U>
V compareExchangeAt(trace::planes::Slot<V> slot, T expected, U desired)
{
    return V(detail::record(slot, "compare_exchange", true,
        { V(desired).node(), V(expected).node() }));
}

} // namespace aether::accum::atomic
