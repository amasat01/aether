// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file reduce.h
 * @brief The traced `aether::sum`, `min`, `max`, `argmin`, `argmax` and `mean` of
 * `aether/accum/SampleReduce.h`: each records one `ReduceSamples` of the IR
 * over all the samples, the sum with the contract the author named.
 *
 * The mean is the sum of each sample's value divided by the number of samples,
 * as a mean over all the samples is stated in the IR.
 *
 * With `aether::over(axes...)` beside the value the reduction is over the
 * samples along the named axes of the launch and keeps the others: every
 * sample reads the result of its own coordinates along the kept axes (the
 * sum of its row, say).
 * That is the meaning of `over=` in the IR's front end for Python. Such a
 * reduction states the launch's axes, kept or not, as the IR's `grid`.
 */

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "aether/accum/Contract.h"
#include "aether/raise/group.h"
#include "aether/raise/real.h"
#include "aether/raise/samples.h"

namespace aether::trace::samples {

/** @brief The reduction `op` (`sum`, `min`, `max`) of `value` over all the
 * samples, under `contract` (`auto`, `ordered`, `compensated`). */
inline Real reduce(const char* op, const char* contract, const Real& value)
{
    return Real(makeNew("ReduceSamples",
        std::string("(('op', '") + op + "'), ('value', #0), ('contract', '"
            + contract + "'), ('kept', ()))",
        { value.node() }));
}

/** @brief The sample coordinates of the launch's axes as nodes of the IR: the
 * coordinate of a sample along each axis is the quotient of its sample index by
 * the axis' stride, less the quotient of the axis before, times the extent. */
class SampleAxes {
public:
    using Grid = std::vector<std::pair<std::string, long>>;

    explicit SampleAxes(const Grid& grid)
        : grid_(grid)
    {
    }

    /** @brief The coordinate of the sample along axis `i`. */
    rx_node coordinate(std::size_t i) const
    {
        if (i == 0)
            return quotient(0);
        const rx_node extent = i + 1 == grid_.size()
            ? divisor(i - 1)
            : indexConstant(grid_[i].second);
        const rx_node major  = makeOp("mul", { quotient(i - 1), extent });
        return makeOp("sub", { quotient(i), major });
    }

    /** @brief The number of samples of the launch along axis `i`: the declared
     * extent, or the sample count over the extents after it. */
    rx_node extent(std::size_t i) const
    {
        if (grid_[i].second >= 0)
            return indexConstant(grid_[i].second);
        const long rest     = stride(0);
        const rx_node count = sampleCount().node();
        return rest == 1 ? count
                         : makeOp("div", { count, indexConstant(rest) });
    }

    /** @brief The samples between two neighbours along axis `i`. */
    long stride(std::size_t i) const
    {
        long product = 1;
        for (std::size_t j = i + 1; j < grid_.size(); ++j)
            product *= grid_[j].second;
        return product;
    }

    static rx_node indexConstant(long value)
    {
        return makeNode("Const", "i32", { },
            "(('literal', " + std::to_string(value) + "),)");
    }

private:
    rx_node divisor(std::size_t i) const
    {
        return makeNode("RoleConst", "i32", { },
            "(('literal', " + std::to_string(stride(i)) + "), ('label', 'sample_"
                + grid_[i].first + "_stride'))");
    }
    rx_node quotient(std::size_t i) const
    {
        const rx_node sample = sampleIndex().node();
        return i + 1 == grid_.size() ? sample
                                     : makeOp("div", { sample, divisor(i) });
    }

    const Grid& grid_;
};

/** @brief The reduction `op` of `value` over the lanes along the axes `over`
 * names, one result per coordinate along the other axes; over every axis it is
 * the reduction over all the samples. */
inline Real reduceOver(const char* op, const char* contract, const Real& value,
    const groups::Over& over)
{
    const groups::State& s = groups::state();
    std::vector<std::size_t> kept;
    for (std::size_t i = 0; i < s.grid.size(); ++i) {
        if (std::find(over.labels.begin(), over.labels.end(), s.grid[i].first)
            == over.labels.end())
            kept.push_back(i);
    }
    for (const std::string& label : over.labels) {
        const bool known = std::any_of(s.grid.begin(), s.grid.end(),
            [&](const auto& axis) { return axis.first == label; });
        if (!known)
            planes::refuse(4,
                "aether::over names " + label
                    + ", which is not an axis parameter of the kernel");
    }
    if (kept.empty())
        return reduce(op, contract, value);
    const SampleAxes sample(s.grid);
    rx_node key = kNone;
    long stride = 1;
    std::vector<std::string> keptAxes;
    std::vector<std::string> gridAxes;
    for (auto at = kept.rbegin(); at != kept.rend(); ++at) {
        rx_node term = sample.coordinate(*at);
        if (stride != 1)
            term = makeOp("mul", { term, SampleAxes::indexConstant(stride) });
        key = key == kNone ? term : makeOp("add", { term, key });
        stride *= std::max(s.grid[*at].second, 1L);
    }
    rx_node count = kNone;
    for (const std::size_t i : kept) {
        const rx_node extent = sample.extent(i);
        count = count == kNone ? extent : makeOp("mul", { count, extent });
        keptAxes.push_back("('" + s.grid[i].first + "', "
            + groups::number(s.grid[i].second) + ")");
    }
    for (const auto& [label, extent] : s.grid)
        gridAxes.push_back("('" + label + "', " + groups::number(extent) + ")");
    const std::string fields = std::string("('contract', '") + contract
        + "'), ('kept', " + groups::tupleText(keptAxes) + "), ('grid', "
        + groups::tupleText(gridAxes) + ")";
    if (std::string(contract) == "ordered")
        return Real(makeNode("BlockSum", "f64", { value.node(), key, count },
            "(" + fields + ")"));
    return Real(makeNew("ReduceSamples",
        std::string("(('op', '") + op
            + "'), ('value', #0), ('key', #1), "
              "('count', #2), "
            + fields + ")",
        { value.node(), key, count }));
}

} // namespace aether::trace::samples

namespace aether {

/** @brief The sum of `x` over all the samples, added in the order the target
 * chooses. */
inline Real sum(const Real& x)
{
    return trace::samples::reduce("sum", "auto", x);
}

/** @brief The sum of `x` over all the samples, added in sample order. */
inline Real sum(const Real& x, contract::Ordered)
{
    return trace::samples::reduce("sum", "ordered", x);
}

/** @brief The sum of `x` over all the samples, with the rounding error of each
 * addition carried along. */
inline Real sum(const Real& x, contract::Compensated)
{
    return trace::samples::reduce("sum", "compensated", x);
}

/** @brief The smallest value of `x` over all the samples. */
inline Real min(const Real& x)
{
    return trace::samples::reduce("min", "auto", x);
}

/** @brief The largest value of `x` over all the samples. */
inline Real max(const Real& x)
{
    return trace::samples::reduce("max", "auto", x);
}

/** @brief The index of the sample that holds the smallest value of `x`, as a
 * real number holding a whole number: the lowest sample wins a tie, a NaN never
 * wins, and when no sample wins (every value is NaN) the index is the number of
 * samples. */
inline Real argmin(const Real& x)
{
    return trace::samples::reduce("argmin", "auto", x);
}

/** @brief The index of the sample that holds the largest value of `x`, under
 * the rules of `argmin`. */
inline Real argmax(const Real& x)
{
    return trace::samples::reduce("argmax", "auto", x);
}

/** @brief The mean of `x` over all the samples. */
inline Real mean(const Real& x)
{
    const Real count(trace::makeOp("cast", { sampleCount().node() }, "'f64'"));
    return trace::samples::reduce("sum", "auto", x / count);
}

/** @brief The sum of `x` over the lanes along the axes `axes` names, for each
 * coordinate along the other axes. */
inline Real sum(const Real& x, const trace::groups::Over& axes)
{
    return trace::samples::reduceOver("sum", "auto", x, axes);
}

/** @brief `sum(x, axes)`, added in sample order. */
inline Real sum(
    const Real& x, const trace::groups::Over& axes, contract::Ordered)
{
    return trace::samples::reduceOver("sum", "ordered", x, axes);
}

/** @brief `sum(x, axes)` with the rounding error of each addition carried
 * along. */
inline Real sum(
    const Real& x, const trace::groups::Over& axes, contract::Compensated)
{
    return trace::samples::reduceOver("sum", "compensated", x, axes);
}

/** @brief The mean of `x` over the lanes along the axes `axes` names: the sum
 * of each value over the number of those samples. */
inline Real mean(const Real& x, const trace::groups::Over& axes)
{
    const trace::groups::State& s = trace::groups::state();
    const trace::samples::SampleAxes sample(s.grid);
    const auto spanned = [&](const auto& axis) {
        return std::find(axes.labels.begin(), axes.labels.end(), axis.first)
            != axes.labels.end();
    };
    if (std::all_of(s.grid.begin(), s.grid.end(), spanned))
        return mean(x);
    // a count known at build is a literal; one that depends on the launch is
    // the sample count over the extents after it
    long fixed      = 1;
    rx_node samples = trace::kNone;
    for (std::size_t i = 0; i < s.grid.size(); ++i) {
        if (!spanned(s.grid[i]))
            continue;
        fixed *= s.grid[i].second;
        const rx_node extent = sample.extent(i);
        samples = samples == trace::kNone
            ? extent
            : trace::makeOp("mul", { samples, extent });
    }
    const bool known = fixed > 0;
    const Real count = known ? Real(static_cast<double>(fixed))
                             : Real(trace::makeOp("cast", { samples },
                                   "'f64'"));
    return trace::samples::reduceOver("sum", "auto", x / count, axes);
}

} // namespace aether
