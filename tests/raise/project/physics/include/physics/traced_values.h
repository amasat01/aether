// Kernels on traced integers and on a choice between plain numbers: `*`, `-` and negation between a traced
// integer and a plain one in both orders, the conversion of an integer to a real, and a `?:` whose two
// results are plain real literals, and a parameter typed by a `using` alias of a view. They are raised, and their values are checked against NumPy.
#pragma once
#include <cstdint>

#include "aether/expr/Assign.h"
#include "aether/expr/nodes/Constant.h"
#include "aether/index/SampleIndex.h"
#include "aether/raise/real.h"
#include "aether/view/View.h"

namespace physics {

using aether::dyn;
using aether::extents;
using aether::Int;
using aether::Real;
using aether::SampleIndex;
using aether::View;

using Samples = View<const double, extents<dyn>>;

/// The integer read at the sample taken through `*`, `-` and negation against plain integers, then as a real.
inline void integerCombination(const View<const std::int32_t, extents<dyn>> count, View<double, extents<dyn>> out,
    SampleIndex i)
{
    Int n      = count[i].eval<>();
    Int total  = 2 * n + n * 3 + (n - 1) + (10 - n) + (-n);
    out[i]     = Real(total);
}

/// One for a positive value and zero otherwise, written as a choice between two plain literals.
inline void literalChoice(const Samples x, View<double, extents<dyn>> out, SampleIndex i)
{
    Real v = x[i].eval<>();
    out[i] = v > 0.0 ? 1.0 : 0.0;
}

} // namespace physics
