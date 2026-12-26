// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Committed C99 reference corpus (aether-c/1); the md5 of each part's core is in its fence
// The whole C reference corpus: one include per part, f64 first, then f32.
// consumers: tests/test_CCore_common.h (bit-identity against the templates), tests/c_core/check_c99.sh (strict C99)

#include "corpus/f64/vec1.h"
#include "corpus/f64/vec2.h"
#include "corpus/f64/vec3.h"
#include "corpus/f64/vec4.h"
#include "corpus/f64/vec6.h"
#include "corpus/f64/mat2x2.h"
#include "corpus/f64/mat3x3.h"
#include "corpus/f64/mat4x4.h"
#include "corpus/f64/mat2x3.h"
#include "corpus/f64/mat3x2.h"
#include "corpus/f64/quat.h"
#include "corpus/f64/scalar.h"
#include "corpus/f64/ray.h"
#include "corpus/f32/vec1.h"
#include "corpus/f32/vec2.h"
#include "corpus/f32/vec3.h"
#include "corpus/f32/vec4.h"
#include "corpus/f32/vec6.h"
#include "corpus/f32/mat2x2.h"
#include "corpus/f32/mat3x3.h"
#include "corpus/f32/mat4x4.h"
#include "corpus/f32/mat2x3.h"
#include "corpus/f32/mat3x2.h"
#include "corpus/f32/quat.h"
#include "corpus/f32/scalar.h"
#include "corpus/f32/ray.h"
