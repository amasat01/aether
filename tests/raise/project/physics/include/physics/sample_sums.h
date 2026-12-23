// Kernels that read a sum or a mean over the samples along some axes of the
// launch back as a value: the sum names the axes it adds over, and every sample
// reads the result for its own coordinates along the others. They are raised,
// not run.
#pragma once

#include "aether/accum/Contract.h"
#include "aether/accum/SampleReduce.h"
#include "aether/expr/Assign.h"
#include "aether/group/Group.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace physics {

using aether::Real;

/// Each value over the sum of its row: the sum adds along `col` and keeps
/// `row`.
inline void rowShares(aether::Axis<aether::dyn> row, aether::Axis<4> col,
    aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    y = x / aether::sum(x, aether::over(col));
}

/// Each value over the sum of its column: the sum adds along `row` and keeps
/// `col`.
inline void columnShares(aether::Axis<aether::dyn> row, aether::Axis<4> col,
    aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    y = x / aether::sum(x, aether::over(row));
}

/// `columnShares` with the sum added in sample order.
inline void columnOrdered(aether::Axis<aether::dyn> row, aether::Axis<4> col,
    aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    y = x / aether::sum(x, aether::over(row), aether::contract::ordered);
}

/// Each value less the mean of its row.
inline void rowCentred(aether::Axis<aether::dyn> row, aether::Axis<4> col,
    aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    y = x - aether::mean(x, aether::over(col));
}

/// Each value over the compensated sum of its row.
inline void rowCompensated(aether::Axis<aether::dyn> row, aether::Axis<4> col,
    aether::PerSample<Real> x, aether::Mutable<Real> y)
{
    y = x / aether::sum(x, aether::over(col), aether::contract::compensated);
}

} // namespace physics
