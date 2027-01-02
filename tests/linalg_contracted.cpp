// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// The linalg suite again, with contraction on as a host build under the vector-math profile compiles a kernel. It is its own
// binary: the main one builds test_Linalg.cpp with contraction off, and one binary keeps one copy of each instantiation.
// Not named test_*.cpp, so the main binary's glob does not take it.
#define AETHER_LINALG_TEST_CONTRACTED 1
#include "test_Linalg.cpp"
