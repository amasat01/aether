# Changelog

Releases after 0.2.7 are on [GitHub](https://github.com/amasat01/aether/releases): the notes are the pull request body.

## 0.8.0 (unreleased)

This section covers what changes from 0.7.3. aether is no longer a Python package: its headers ship inside the backend libraries. The banded mode (double precision on GPUs with weak or no FP64) grows.

### Breaking

- **`pip install aether-dsc` and `import aether` are gone.** No wheel is published for this release; Python users use hawk. The removed parts are listed under Removed.
- **A group sum in sample order is `g.sum(x, aether::order::sample)`.** The former tag, `lane` in `aether::order`, is retired: a sum given it does not compile, and the error names `aether::order::sample`. The words a raised kernel records for the order of a group sum and of an ordered scatter are `sample`, and the unit record's member for an index set of samples is `samples` (contract version 3); a unit stating `lanes` is refused naming it.
- **The host Fourier transforms take their loop from the caller.** `aether::fft::c2c`, `r2c` and `c2r` no longer take a thread count and no longer use OpenMP: the last argument is a loop that runs the independent chunks (`aether::fft::SerialLoop`, the default, runs them in order on the calling thread). Results are bit-identical for any loop. A caller that wants threads passes its own pool.

### Added

- **A loop that ends early by a break is written back.** A counted `for` that the front end traced with one `break` is written as a counted `for` holding `if (condition) break;` at the top level of its body, and raised again to the same loop; statements before the `break` run on the turn that ends the loop, those after it do not. The loop index may be used in the condition and in the body (a raised kernel reads the counter through an `aether::Int`, which keeps the loop one loop). The kernel reader refuses by name a second `break` in one loop, a `break` inside another `if` and a `continue`. `while (aether::bounded(condition, bound))` is unchanged.
- **A loop index beside a traced real is read as the traced integer.** `n * x`, `x + n`, `aether::Real(n)` and `aether::math::pow(x, n)` in a counted loop record the same operations the front end for Python records, and the loop stays one loop. Beside a plain `double` (a literal or a plain variable: the two cannot be told apart) and in a comparison with a plain integer the index is still read as a plain integer, which runs the loop once per turn; hold it in an `aether::Int` (`aether::Int turn = n;`) to compare it as a traced value.
- **A counted loop that reads its index as a value is written back.** The index beside a real, in a comparison and in a cast is read through an `aether::Int` declared from the loop counter, in every counted loop that reads it (it was so only in loops that leave early), so the text raises to the same loop; a condition read more than once is held by `auto`, so it raises to one node.
- **`aether::argmin(x)` and `aether::argmax(x)`: the index of the winning sample.** Beside `aether::min(x)` and `aether::max(x)` over all the samples: the result is a real number holding the index of the sample with the smallest (largest) value, the lowest sample wins a tie, a NaN never wins, and when no sample wins the index is the number of samples. Like the other reductions over samples they stop a native build with the one message that names them, and are raised and written back. A group has no `argmin`.
- **A vector held in group scratch is written back.** `g.scratch<aether::Item<aether::Real, 3>>("t")` and the vector read from it are written with the library's vector type and raise to the same digest.
- **The plain-state check of a traced branch, early-return choice and loop no longer depends on the compiler's frame layout.** It compares the frames above the function that records the branch, so a local of the recording function is never compared (the check refused every branch that returns under gcc on aarch64).
- **The whole index of a real value is written back.** `aether::Int(x)` of a real `x` converts it to an integer by truncating toward zero, in a raised kernel as in a normal build, so the table index of a real coordinate is `aether::Int(aether::math::floor(x))` and the derivative of a table read at a real coordinate (`View::sample`) is written as text, raised to the same digest and built. A value outside the range of `Int` and NaN have no value in the normal build's cast; the embedded-C kernels saturate at the limits and map NaN to 0.
- **Atomic element updates, `aether/accum/ElementAtomic.h`.** `aether::accum::atomic::minAt`, `maxAt`, `andAt`, `xorAt`, `fetchAddAt`, `exchangeAt` and `compareExchangeAt` update one element and return the value it held; on the host through `std::atomic_ref`, on the device through the atomic intrinsics, with a compare-exchange loop for floating min and max. A NaN absorbs in `minAt` and `maxAt`, so the fold does not depend on the order. The header is part of the runtime-compiled payload. New tests `AtomicElementTest.*`.
- **More banded functions:** `tan`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh`, each with a stated per-op ULP bound and a golden corpus behind it.
- **Banded expression chains.** `a * b + c` on banded values keeps the result unrestored between ops and normalises only where a consumer reads the parts in order (a division, a root, a comparison, a store). Where an op would need a normalised value and has none, the overload is deleted and the error names the fix.
- Banded headers compile under NVRTC, and `make gate-nvrtc` checks the device-reachable headers on the source tree.

### Removed

- **The `aether-dsc` Python wheel.** The distribution, its `aether` arrays and `aether.fft`, the `aether_dsc` header payload and its seal step, the OpenMP runtime it carried, the CUDA memory plugin and the plain-C generator `aether_dsc.c_core` are deleted. Python users use hawk; the headers ship inside the backend libraries. The committed C reference corpus under `tests/c_core/` stays as a fixed reference set. Versions already on the index stay there.

### Changed

- **The embedded-C report states the digest of the text its audit read.** `audit.sha256` holds the SHA-256 of the C source and of the header, each as written, beside `hits`; a build can refuse a text that is not the audited one.
- **Banded storage handles values outside the cell's range by label.** A magnitude at or above 2^126 is stored as signed infinity, one below 2^-94 as signed zero, and infinities and NaN keep their own words; it is one range test and a select, with no branch.
- Banded inverse trigonometry is tighter: a one-float sector tangent with a matched `atan` phase, exact `1 - |x|` in `asin` and `acos`.
- CI takes the release version from the top heading of `CHANGELOG.md`; the label is only checked against it. Memo digests are narrowed to real inputs, and the sdist-install job needs no pip cache.
- The internal words moved: a name for one of the N independent inputs says sample where it said lane (the writers' splitting, the tests and their gate); lane stays for the lanes of a SIMD register, a warp, a team or a group. No name a user types changes in this entry.

### Fixed

- Device allocation works on GPUs without memory pools (`cudaDevAttrMemoryPoolsSupported == 0`, common on virtualised GPUs): a stream-ordered `Chunk::allocate` falls back to plain `cudaMalloc` there, the chunk reports `streamOrdered() == false`, and allocating during a stream capture throws an error that names the missing pools.
- `Assign` with a long unrolled fold builds under clang: the fold is chunked so clang's 256-operand limit is not hit.
- A device loop of a fixed trip count whose counter indexes a vector held in registers is unrolled, so the vector stays in registers instead of local memory.
- `aether::edge::clamp` compares an index of 32 bits or fewer in its own width, so a device kernel with many clamped indices keeps fewer registers.

## 0.7.6 (2026-12-04)

### Fixed

- `aether-dsc` ships `eagle/cuda/WarpShuffle.h` in its sealed payload. With the published wheels and no source checkout, a banded sum, maximum or minimum over the samples failed to compile for the device: `fatal error: eagle/cuda/WarpShuffle.h: No such file or directory`.

## 0.7.5 (2026-11-10)

This section covers what changes from 0.7.3. `aether-dsc` moves with the C++ version. The public API is unchanged; the banded mode (double precision on GPUs with weak or no FP64) grows.

### Added

- **More banded functions:** `tan`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh`, each with a stated per-op ULP bound and a golden corpus behind it.
- **Banded expression chains.** `a * b + c` on banded values keeps the result unrestored between ops and normalises only where a consumer reads the parts in order (a division, a root, a comparison, a store). Where an op would need a normalised value and has none, the overload is deleted and the error names the fix.
- Banded headers compile under NVRTC, and `aether-dsc` ships them in its payload.
- The install page has a Best practices section: keep `aether-dsc` at the family release.
- **`pow` vectorises on aarch64 with GCC.** Under `AETHER_HOST_VECTOR_MATH`, `aether::math::pow` has the aarch64 vector variants GCC asks for, faithfully rounded (error < 1 ULP) and checked by `make faithful-gate`, which now runs on aarch64. Every other function stays libm's there, and clang keeps libm.
- The C++ test suite builds and runs on aarch64, Linux and macOS: the x86-only packet-math tests report skipped there, and so do the few whose reference needs a `long double` wider than `double` (Apple arm64).

### Changed

- **Banded storage handles values outside the cell's range by label.** A magnitude at or above 2^126 is stored as signed infinity, one below 2^-94 as signed zero, and infinities and NaN keep their own words; it is one range test and a select, with no branch.
- Banded inverse trigonometry is tighter: a one-float sector tangent with a matched `atan` phase, exact `1 - |x|` in `asin` and `acos`.
- CI takes the release version from the top heading of `CHANGELOG.md`; the label is only checked against it. Memo digests are narrowed to real inputs, and the sdist-install job needs no pip cache.

### Fixed

- Banded headers build without warnings under C++23 with libc++ (Apple clang): the deprecated denorm style in the banded `numeric_limits` no longer warns.
- The build finds OpenMP under Apple clang with Homebrew's `libomp`: the OpenMP flags pass as separate arguments, and `libomp`'s headers are on the include path.
- Device allocation works on GPUs without memory pools (`cudaDevAttrMemoryPoolsSupported == 0`, common on virtualised GPUs): a stream-ordered `Chunk::allocate` falls back to plain `cudaMalloc` there, the chunk reports `streamOrdered() == false`, and allocating during a stream capture throws an error that names the missing pools.
- `Assign` with a long unrolled fold builds under clang: the fold is chunked so clang's 256-operand limit is not hit.

## 0.7.3 (2026-11-05)

This section covers what changes from 0.7.2. `aether-dsc` moves with the C++ version. The library's API is unchanged; this release is about how it is built and shipped.

### Changed

- **Host `sqrt` no longer goes through the vector-ABI symbol `aether_hvm_sqrt`.** Under `AETHER_HOST_VECTOR_MATH` it is an inline `std::sqrt` the compiler widens itself, so a loop calling it is no longer kept scalar by an out-of-line call. Results are bit-identical.
- **macOS wheels need macOS 15 or newer.** They target the libomp minimum of the macOS 15 runners; macOS 14 is no longer built.
- **CPython 3.13t is dropped.** There are nine wheels per platform; the free-threaded tests run on 3.14t.
- **The CUDA toolchain comes from NVIDIA's pinned 12.9 redist archives** (nvcc, CUDA headers and CCCL), so a build sees the same compiler everywhere.
- `aether-dsc` finds the CUDA toolkit through `CUDA_PATH` when `AETHER_CUDA_ROOT` is not set.
- CI runs on `ubuntu-24.04`, and the checks are `make gate`, `make gate-gpu` and `make gate-all`.
- `make gate-gpu` also runs the header-diet check: the umbrella header never pulls in the host-only formatting and `mdspan` headers or the banded definitions.
- `aether_dsc.c_core.real_type` is gone; nothing used it.

### Fixed

- `aether-dsc` builds with a CUDA 13 toolkit: nvcc 13 launches kernels through `__cudaGetKernel` and `__cudaLaunchKernel`, which the driver-only runtime now provides.
- A build refuses an OpenMP runtime that does not match its compiler (libgomp for GCC, LLVM's libomp for Clang), instead of shipping a wheel that loads and then runs on a second runtime. This is the usual trap with a conda `libgomp.so.1` that links to LLVM's libomp.
- The macOS wheel's libomp is renamed and re-signed without stripping its signature first, which newer Xcode refuses.
- The Cholesky routine builds with nvcc 12.9.

## 0.7.2 (2026-10-29)

This section covers what changes from 0.7.1. `aether-dsc` moves with the C++ version.

### Added

**Linear algebra for large matrices, `aether/linalg/team/`.** A team of threads (a thread block on the GPU, one thread on the host) works on one matrix, for sizes `1 <= N <= 4096` that do not fit a lane. `lu`, `luSolve`, `luSolveT`, `luDet`, `luInverse`; `cholesky`, `choleskyFrom`, `choSolve`, `triLower`, `triUpperT`; `eigh`; Householder `qr`, `qrSolve` and `qrGramSolve` (least squares and `(A^T A)^-1 B`); and `blockSum`, the ordered `sum_r u_r v_r^T` behind `J^T J` and `J^T r`. The matrix lives in scratch you provide, so the size is bounded by memory, not registers. Results for different team sizes agree to a stated ULP bound (`50 N` machine epsilon), and the host's one-thread team runs the same code as the GPU. `info` follows the per-lane family. See the new linear-algebra page for the scratch each routine needs.

**Ray tests, `aether/geometry/`.** `rayTriangle` (Moller-Trumbore), `rayAabb` (slabs) and `raySphere` return `[hit, t, u, v]`, `[hit, t_enter, t_exit, 0]` and `[hit, t0, t1, 0]` for host and device alike. Parallel rays, zero direction components and degenerate triangles give finite answers, not NaN. `aether_dsc.c_core` has C99 twins that match bit for bit.

**Fourier transforms, `aether/fft/` and `aether.fft`.** Batched complex-to-complex, real-to-complex and complex-to-real transforms over interleaved (re, im) pairs, N-D, `norm="backward" | "forward" | "ortho"` as in NumPy. The host uses pocketfft (vendored, BSD-3-Clause) with OpenMP across the batch; the result is bit-identical for any thread count. On the GPU it uses cuFFT, which is not bundled: `pip install aether-dsc[cufft12]` or `[cufft13]`; without it a device transform raises `aether.FftUnavailable` naming the extra. Plans are built outside a stream capture and then run without allocating. The macOS arm64 wheels bundle libomp.

**CUDA plugin on Linux aarch64.** The aarch64 wheels carry the CUDA plugin, built and load-tested without a GPU; it has not run on one.

### Changed

- One CUDA plugin per wheel, `libaether_cuda.so`, for CUDA 12 and 13 alike. It uses the driver API only, so a GPU needs the NVIDIA driver and no CUDA toolkit or runtime library. `aether.cuda_runtime_version()` is the CUDA version the installed driver supports.
- CI cache keys and the wheel digest are portable across runners (cache keys v2).

### Fixed

- A staged copy through the bounce buffer waits on an event recorded on its stream, not on the stream itself, so destroying that stream before the next staged copy is safe.

### Removed

| Gone | Use instead |
|---|---|
| `libaether_cuda12.so` and `libaether_cuda13.so` | `libaether_cuda.so` |
| `AETHER_CUDA_MAJOR=12\|13` | nothing to set; the driver decides |

## 0.7.1

**Independent random draws.** Each `(seed, global, counter)` now owns its own Philox block, so neighbouring counters no longer share words (normals at lag 1 or 2, `randomBits64` halves), and `uniform01` is the open interval (0,1) for float and double. Every stream except counter 0's raw words moved; golden rows re-minted. New tests `RandomIndependenceTest.*`.

**Per-lane linear algebra, `aether/linalg/`.** `lu`, `luSolve`, `luSolveT`, `luDet`, `solve`, `inv`, `det`; `cholesky`, `choleskyFactor`, `choSolve`; the multi-right-hand-side `triLower` and `triUpperT`; and `eigh` (cyclic Jacobi, fixed sweeps, ascending eigenvalues). Dense row-major `N x N` with `1 <= N <= 32`, `float` or `double`, host and device, no allocation. `info` follows LAPACK `getrf`/`potrf` numbering; a failed factorisation makes every solve, inverse and determinant built on it zero. `cholesky` and `eigh` read the symmetric part of the input. Order of arithmetic is in the numerics contract. New tests `LinalgLu.*`, `LinalgCholesky.*`, `LinalgTriangular.*`, `LinalgEigh.*` and, in CUDA mode, `LinalgDevice.*`.

**`aether::linalg` reads and writes per-sample operands.** Every entry point takes a row-major pointer or a per-sample operand (`view[i]`, an `Item`): a plane is read element by element and a right-hand side is solved one column at a time, so a lane holds the factor and one column. The factorisations also fill a struct in place (`lu<N>(f, a)`, `cholesky<N>(f, a)`, `eigh<N>(r, a)`), because an `n x n` struct returned by value is copied and the copies spill; the by-value forms remain. `luInverse(f, out)` replaces the identity-matrix solve. Every loop is kept rolled (`AETHER_NO_UNROLL()`). On sm_61 an `n = 32` double `solve` goes from 255 registers and 33 KB of local memory to 32 and 8.8 KB. The results are the same arithmetic in the same order.

**`aether::rt` gains `transposed`, `store` and `matVecItems`.** `transposed(x)` reads a rank-2 operand as its transpose; `store(out, x)` is the rolled `out = x`; `matVecItems` is `matVec` for the register (`Item`) operands the static text multiplies, whose contraction of the first two terms differs from the view form by one rounding on nvcc. `aether/expr/Rt.h` is part of the `aether_dsc` NVRTC payload.

## 0.7.0

**A numerics-contract page.** One docs page, `numerics_contract`, states what every target computes against: the fold order of sums and dot products, division by a scalar as one reciprocal, the compensated sums, the non-finite rules, and where bit identity holds and where a ULP band replaces it. The bit-identity table moved there from the plain-C core page, which now links to it. The `CCore` corpus is named as the shared check for any further language core. No header changes.

**Keyed sums with one atomic per run, `aether/accum/run.h`.** `aether::accum::run::add<W>`, `addTested` and `addSorted` add a run of lanes that share a slot with one atomic: a run the caller proves, one a warp vote finds, or one of adjacent equal keys. Each has a compensated twin that sums the run plainly and makes its one commit compensated. A warp that does not qualify commits lane by lane; on the host each call adds into the caller's open run, committed when the slot changes and at `run::close`. New tests `AccumRun.*` check commit counts and errors on both paths.

## 0.2.7 (2026-10-23)

**A plain-C reference core, `aether_dsc.c_core`.** A pure-Python generator of C99 functions for vectors, matrices, quaternions and four scalar formulas, at both `double` and `float` widths, that reproduce aether's expression-template arithmetic bit for bit. The contract is the fold order: dot, norm and sum products are right-nested with the highest index outermost and no zero seed, division by a scalar multiplies by one reciprocal, and `neg` is `x * -1`. It exists so that a consumer such as hawk can inline the functions it needs into standalone C. The C++ headers are unchanged; the C++ version moves with `aether-dsc`, as every release now does.

**Pinned by its own tests.** The `CCore` suite compares every generated function with the template it mirrors, byte for byte, over a seeded spread and the special values. One result is outside the guarantee: the sign of a zero from `min` or `max` of `+0` and `-0`, which C leaves unspecified and compilers resolve differently, so the suite accepts either zero for those two kinds. The generated corpus is committed as one header per width and shape under `tests/c_core/corpus/`, behind the umbrella `tests/c_core/aether_c_corpus.h`; CI checks it is exactly what the generator produces (its minting script, removed in 0.8.0) and compiles the umbrella and every part as strict C99.

## 0.2.6 (2026-10-22)

**`aether::math::fmax`/`fmin`/`min` on integers** compile on host and device and are exact integer compare-selects (they failed before: ambiguous `fmax(long long, long long)` on the host).

**`aether::rt`** (`aether/expr/Rt.h`): loop forms of `dot`, `sum`, the norms, `maxNorm`, `isFinite`, `matDot`, `matVec` and `matMat`, for one sample in a kernel. Same bits as the static forms; a 144-long `dot` on sm_61 takes 17 registers instead of 32, and a 16x144 `matVec` 20 instead of 255 with spills. `view[i].at(k...)` reads one element of a sample at a runtime index.

**No size limit on static items.** Assigning or reducing an item of more than about 200 elements no longer stops nvcc ("excessive recursion"): the unrolls are folds now. Generated code is unchanged.

## 0.2.5 (C++ library 0.2.5, `aether-dsc` 0.2.5)

**Compensated-sum helpers** in `aether/accum/atomic.h`: the Neumaier step, a symmetric pair-combine, a rule for non-finite terms, and the 32-lane warp butterfly with its host twin. eagle 0.6.3's reductions use them, and its CMake build asks for aether 0.2.5.

**One version number.** The C++ library and `aether-dsc` now share it, so a tag names both. `aether-dsc` itself is unchanged from 0.2.4.

The notebook check also refuses a stored Python warning or a `/dev/shm` path in an output.

## 0.2.4 (C++ library 0.2.2, `aether-dsc` 0.2.4)

`select` holds every leaf operand by reference, like every other node. A nested
`select` over value leaves (`Item`, `Constant`) held by value was miscompiled by GCC's
points-to analysis (seen on 11.5 and 14.3): the result could be read from a stale stack
slot. Second-order derivative kernels (a `select` inside a `select`, as emitted for
`jvp` of `jvp`) built with GCC were affected. Vectorised loops and timing are unchanged.

## 0.2.3 (C++ library 0.2.1, `aether-dsc` 0.2.3)

Host vector math (`AETHER_HOST_VECTOR_MATH`): no masked vector variants on the
GCC releases that miscompile masked calls. GCC 13.1-13.3 and 14.1-14.2
if-convert a conditional call of a function with masked (inbranch) vector
variants using the inverted mask, so a loop such as
`r[i] = c[i] > lim ? a[i] : aether::math::tanh(b[i]) + 0.1` evaluated the lanes
that should be inactive and returned wrong results. The bug is fixed upstream
by GCC commit abbfe1e2616d ("middle-end: Fix ifcvt predicate generation for
masked function calls"), released in 13.4 and 14.3.

The header now applies a rule automatically: `AETHER_HVM_MASKED` is 0 on
exactly those compilers (GCC, not clang, 13 before 13.4 and 14 before 14.3) and
1 everywhere else. Under 0 every routed function is declared
`simd("notinbranch")` and no masked `_ZGV?M?v_` variant is defined or kept
alive; GCC cannot if-convert a call that has no masked clone, so only loops
with a conditional aether math call run scalar there. Unconditional math calls
keep their unmasked vector variants and every other loop vectorises as before.
Define `-DAETHER_HVM_MASKED=0` or `=1` to override the rule (for tests, or for
a distribution compiler that carries the backport). With the macro at 1 the
generated code is byte-identical to 0.2.2. CI (`host-gcc`, GCC 12, 13, 14) runs
`tests/packetmath/check_hvm_masked.sh`, which checks the results, the
vectorisation of the unaffected loops and the symbols; on 13 and 14 a further
step requires the miscompile to reproduce with `AETHER_HVM_MASKED=1`.

## 0.2.2 (C++ library 0.2.1, `aether-dsc` 0.2.2)

`orBool` on the device is a one-byte store (`ST.U8`) instead of a 32-bit word
`atomicOr`, which read and wrote the three bytes around the slot and ran out of
bounds on a one-byte allocation. The operation is an idempotent set-to-1, so a
plain byte store is correct and race-free; the invariant is documented at the
function.

Host SIMD `packetExp` and `packetLog` do their exponent-field arithmetic in
unsigned lanes: the signed form overflowed (undefined behaviour) for large
arguments. Results are bit-identical.

A sanitizer gate keeps memory and undefined-behaviour defects out: a CI job runs
the CPU suite under AddressSanitizer and UndefinedBehaviorSanitizer, and
`make sanitize-gate` runs the CUDA suite under compute-sanitizer (memcheck,
racecheck, synccheck, initcheck) and valgrind. Planted canaries must trip every
tool, so a gate that stops instrumenting goes red (`tests/sanitize/README.md`).

## 0.2.1 (C++ library 0.2.1, `aether-dsc` 0.2.1)

Host SIMD `packetExp` and `packetLog` use table-driven algorithms: a 128-entry
2^(i/128) table (exp) or (1/c, log c) table (log), a short polynomial, no
division, the table read by a gather (`PacketExpLog.h`, tables in
`PacketExpLogTables.h`). The scheme follows ARM's optimized-routines
(MIT OR Apache-2.0 WITH LLVM-exception; see `NOTICE`). Lanes outside the fast
path (exp: |x| >= 700 or NaN; log: x <= 0, subnormal, inf, NaN, |x - 1| < 1/16)
and `log` without a hardware FMA keep the double-double scheme, so special
values, subnormal results and the pow/exp2/exp10/expm1/log2/log10/log1p
family are unchanged. Accuracy stays inside the faithful bar; the packet-math
corpora gain the exp overflow/underflow/subnormal edges and log near 1 and
below the normal range.

`aether-dsc` 0.2.1 (2026-10-09): `payload()` is safe under free-threaded CPython: concurrent first calls
return one `Payload` object (the cache fill is now under a lock). README gains a
Threading section.

## 0.2.0 (first public release)

`AETHER_CUDA_ARCHS` picks the CUDA architectures when `CMAKE_CUDA_ARCHITECTURES`
is not given: `native` (the default; with no GPU, PTX for the oldest
architecture nvcc compiles, at least `sm_60`), `all` (every architecture from
Pascal to Blackwell that nvcc compiles), or one architecture or a list; the
Makefile's `cudaarch` passes it through. aether-dsc finds CCCL under CUDA 13's
`include/cccl` layout, prefers the CUDA root of the NVRTC library actually
loaded, and checks against the oldest architecture NVRTC compiles.

Host code that depends on exact rounding is now safe in a TU built with FMA
contraction (`-ffp-contract=fast`, gcc's and clang's default). The
`AETHER_HOST_VECTOR_MATH` symbols and the packet math they run are compiled
with contraction off whatever the TU asks for (`#pragma GCC optimize` with
push/pop in `aether/math/detail/HostVectorMath.h`; the TU's own arithmetic
keeps its setting); before, a contracting TU moved `sin`, `cos`, `tan`,
`atan`, `asin`, `acos` and `atan2` off their faithful results on some inputs.
New `AETHER_FP_BARRIER(x)` (`aether/macros.h`) pins a host value as rounded so
no product can be fused across it; `aether::accum::atomic`'s two-sum residual
and compensated sum use it, so the compensation stays exact when a term is a
product. Pinned by `ContractionGuard.*` and
`PacketMathHostVectorHook.HookUnderContractionMatchesKernels` (the hook TU is
now built with `-ffp-contract=fast`); both fail with the guards removed.

Adds vector math for the CPU packet layer
(`aether/backend/cpu/simd/math/PacketMath.h`, host-only, opt-in include):
`exp`/`exp2`/`exp10`/`expm1`, `log`/`log2`/`log10`/`log1p`, `pow` (with C's
special cases), `sin`/`cos`/`sincos`/`tan`, `atan`/`atan2`/`asin`/`acos`, the
hyperbolic and inverse hyperbolic functions, `cbrt`, `hypot`, `sqrt`,
`rsqrt`, the rounding family, `abs`, `fmax`/`fmin`/`fdim`/`copysign` and
`fma`, on `aether::simd::Packet<double, W>` for W = 1, 2 (SSE2), 4 (AVX2),
8 (AVX-512). Every function is faithfully rounded (error < 1 ULP against the
exact result, every width; exact for the rounding and selection functions),
verified against a 128-bit mpmath reference over more than 10^6
inputs per function (2^20 seeded random inputs plus special values and
domain edges): `make faithful-gate` regenerates that corpus with
`tools/packet_math_ref/gen_golden.py`, checks it against committed md5 sums
and scores every width; the unit suite scores a committed hard-case subset.

Adds the opt-in `AETHER_HOST_VECTOR_MATH` macro: in a GCC x86-64 host TU it
routes the `double` math functions of `aether::math` to x86-64
vector-ABI functions built on that packet math, so GCC can vectorise scalar
loops that call them. Without the macro nothing changes: the default
`aether::math` host path compiles to the same object code as before.

Adds the numpy-parity elementwise functions to `aether::math`, on host and
device: `expm1`, `log1p` (`explog.h`), `sinh`, `cosh`, `asinh`, `acosh`,
`atanh` (new `aether/math/hyperbolic.h`), `rint` and `remainder` (`round.h`;
`remainder` has numpy's semantics, the sign of the divisor, not C's IEEE
remainder), `clip`, `isnan`, `isinf` (`math.h`), and `erf`, `erfc` (new
`aether/math/special.h`). Under `AETHER_HOST_VECTOR_MATH` the `double` host
legs of `expm1`, `log1p`, the hyperbolics, `ceil`, `trunc`, `round`, `rint`
and `fdim` route to the packet math, and `copysign` to an inline sign-bit
mask; `fmod`, `remainder`, `fma`, `clip`, `erf` and `erfc` stay scalar on
the host.

Makes the device FP64 `aether::math::sin`/`cos`/`sincos` total: Inf and NaN
give NaN and arguments of any size up to `DBL_MAX` are reduced exactly (full-
range Payne-Hanek, still inline with no stack), within 2 ULP of glibc.

Removes the unused consumer aliases `Vec3f`, `Mat66d`, `Vec4dView`,
`Vec6dView`, `Vec3fView`, `Mat66dView` and `Mat36dView` from `aether/aether.h`
(spell them as `Vec<float, 3>`, `MatView<double, 6, 6>`, ...), and the opt-in
`aether/unprefixed.h` short macro spellings (use the `AETHER_*` names).

aether is the RAPTOR family's numerics core: header-only C++23/CUDA typed
tensor views, expression templates, and a dual-mode evaluator that runs
the same code on the GPU or on CPU threads.

Adds the generic DLPack buffer layer, `aether::interop::BufferView`: a
zero-copy view over a DLPack producer (either generation), a raw
`__cuda_array_interface__`, or a raw `__array_interface__`. Access is
reported exactly as the producer declared it (`ReadWrite`, `ReadOnly`, or
`Unknown` for legacy DLPack, never upgraded to writable on its own),
checked against a `Requirements` object that names the first failed check,
and a type-erased keep-alive holds the producer's buffer alive across an
import/export chain. A `BufferView` re-exports as DLPack under the 1.0
stream contract. This layer is host-only by design; eagle's plugin adds
the CUDA-aware stream ordering on top of it.

Device types are now tracked as metadata in pure C++ builds: a CPP_MODE
build (no CUDA toolchain on the machine) can still record and compare a
buffer's declared device type without needing the CUDA headers that type
would otherwise pull in.

Licensed under Apache-2.0, with a documentation site (install,
quickstart, executed C++ tutorials, examples, and the API reference).

This is aether's first public release.
