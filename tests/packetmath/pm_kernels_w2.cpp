// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Packet-math kernels at width 2, built for plain x86-64 (SSE2, no AVX, no
// FMA): the Packet<double, 2> specialization only exists there, and this is
// also the build that exercises the non-FMA (Dekker-split) code paths.

#include "tests/packetmath/PacketMathKernelImpl.h"

#if defined(__x86_64__) && (defined(__AVX__) || defined(__FMA__))
#error "pm_kernels_w2.cpp must be built for SSE2 without AVX/FMA"
#endif

namespace aether_pm_test {
#if defined(__SSE2__)
namespace {
bool always() { return true; }
} // namespace
#endif

const Kernels& kernelsW2()
{
#if defined(__SSE2__)
    static const Kernels k{ 2, &always, &unaryImpl<2>, &binaryImpl<2> };
    return k;
#else
    return unavailableKernels<2>(); // Packet<double, 2> exists only where SSE2 does
#endif
}

} // namespace aether_pm_test
