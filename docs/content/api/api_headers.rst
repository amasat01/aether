Headers
=======

Every public header of aether and what it is for, one line each. The list is written by
``docs/_tools/gen_api_headers.py`` from the first ``@brief`` of each header, so it always matches the tree.
Headers in a ``detail`` folder, the copies under ``raise/arm`` and the two vendored ones are left out. The classes and functions are on the
module pages in :doc:`api_reference`.

(top level)
-----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/aether.h``
     - Umbrella header for the aether library
   * - ``aether/device.h``
     - The device-safe (NVRTC-parseable) subset of the aether umbrella
   * - ``aether/emulated.h``
     - The emulated precision as a consumer sees it
   * - ``aether/macros.h``
     - AETHER\_-prefixed device/host qualification macros
   * - ``aether/typedefs.h``
     - ``aether::idx_t``/``aether::dims_t``
   * - ``aether/version.h``
     - ``aether::version()``/``gitRevision()``/``abi()``

accum/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/accum/AccumPlane.h``
     - ``aether::accum::Plane``/``PlaneView``
   * - ``aether/accum/AppendCounter.h``
     - ``aether::accum::AppendCounter``
   * - ``aether/accum/Contract.h``
     - The words that state how a sum over samples or a scatter adds, the same in every build
   * - ``aether/accum/ElementAtomic.h``
     - ``aether::accum::atomic``: one named atomic update per operation on a single array element, on the host (``std::atomic_ref``) and on the device (the atomic ...
   * - ``aether/accum/SampleReduce.h``
     - The sum, minimum, maximum, mean and the index of the minimum or maximum of a value over all the samples of the run, as a kernel's body writes them
   * - ``aether/accum/Scatter.h``
     - A scatter of values into a plane by key, with the contract that states how the adds that meet at one key combine
   * - ``aether/accum/TwoSum.h``
     - The exact residual of a rounded sum, defined once for every compensated-sum consumer (``atomic.h``, ``run.h``, hawk's emitted text)
   * - ``aether/accum/atomic.h``
     - ``aether::accum::atomic``: lightweight atomic primitives used by producers that aggregate per-sample results across concurrent contributors, on both CUDA and ...
   * - ``aether/accum/run.h``
     - ``aether::accum::run``: add per-sample terms into a keyed accumulator with ONE atomic per run of samples that share a slot, on both CUDA and host paths behind a ...

array/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/array/Array.h``
     - ``aether::Array``: the GPU-resident, host-mirrored container you allocate once and read/write via ``hostView()``/``upload()`` — aether's owning convenience per the ...

backend/
--------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/backend/cpu/L2Cache.h``
     - Runtime detection of the L2 cache size for tile-size sizing
   * - ``aether/backend/cpu/PacketItem.h``
     - ``aether::PacketItem``: a register-resident SIMD vector/ matrix — one ``Packet<T,W>`` per ELEMENT of ``element_extents``.
   * - ``aether/backend/cpu/Tiled.h``
     - SIMD-packet loop drivers: ``packetFor``/``packetFlatFor`` (context-aware — ``omp_in_parallel()`` -> ``omp for nowait``; explicit ``parallel=true`` at nesting level 0 -> ...
   * - ``aether/backend/cpu/packet/Assign.h``
     - Packet assignment: the rank-generic, compile-time-unrolled ``RecursivePacketAssign`` (mirrors ``expr/Assign.h``'s scalar ``RecursiveAssign``, generalized to ...
   * - ``aether/backend/cpu/packet/LoadStore.h``
     - Packet element access: ``packetGet<Is...>(leaf_or_node, PacketIndex)`` for ``View`` (contiguous SIMD load / ``maskLoad`` on tails), ``Item`` (broadcast), ``PacketItem`` ...
   * - ``aether/backend/cpu/simd/Packet.h``
     - ``aether::simd::Packet<DataT, Width>``
   * - ``aether/backend/cpu/simd/PacketMask.h``
     - SIMD lane masks for conditional (masked) load/store
   * - ``aether/backend/cpu/simd/PacketTraits.h``
     - Compile-time SIMD ISA detection + packet-width selection
   * - ``aether/backend/cpu/simd/math/PacketArcTrig.h``
     - Vectorised ``atan``, ``atan2``, ``asin``, ``acos`` for ``aether::simd::Packet<double, W>``, faithfully rounded
   * - ``aether/backend/cpu/simd/math/PacketExpLog.h``
     - Vectorised ``exp``, ``exp2``, ``exp10``, ``expm1``, ``log``, ``log2``, ``log10``, ``log1p`` and ``pow`` for ``aether::simd::Packet<double, W>`` (W = 1, 2, 4, 8)
   * - ``aether/backend/cpu/simd/math/PacketExpLogTables.h``
     - 128-entry lookup tables for the table-driven ``exp`` and ``log`` of ``PacketExpLog.h`` (bit patterns, so a gather reads them as integers)
   * - ``aether/backend/cpu/simd/math/PacketHyperbolic.h``
     - Vectorised ``sinh``, ``cosh``, ``tanh``, ``asinh``, ``acosh``, ``atanh`` for ``aether::simd::Packet<double, W>``, faithfully rounded
   * - ``aether/backend/cpu/simd/math/PacketMath.h``
     - Vector transcendental and rounding math on ``aether::simd::Packet<double, W>``
   * - ``aether/backend/cpu/simd/math/PacketMathCore.h``
     - Lane-generic building blocks shared by the CPU packet math headers (``PacketExpLog.h``, ``PacketSinCos.h``, ``PacketArcTrig.h``, ``PacketHyperbolic.h``, ...
   * - ``aether/backend/cpu/simd/math/PacketMisc.h``
     - Vectorised ``fabs``, ``copysign``, ``fmax``, ``fmin``, ``maximum``, ``minimum``, ``fdim``, ``sqrt``, ``rsqrt``, ``cbrt``, ``hypot`` for ``aether::simd::Packet<double, W>``
   * - ``aether/backend/cpu/simd/math/PacketRounding.h``
     - Vectorised ``floor``, ``ceil``, ``trunc``, ``round`` (half away from zero, as ``std::round``) and ``rint`` (nearest-even) for ``aether::simd::Packet<double, W>``
   * - ``aether/backend/cpu/simd/math/PacketSinCos.h``
     - Vectorised ``sin``, ``cos``, ``sincos``, ``tan`` for ``aether::simd::Packet<double, W>``, faithfully rounded
   * - ``aether/backend/cpu/simd/simd.h``
     - Umbrella header for the aether CPU SIMD packet subsystem
   * - ``aether/backend/cuda/DeviceBundle.h``
     - ``aether::DeviceBundle``: the device analog of ``backend/cpu/ PacketItem.h``'s ``PacketItem`` — ``W`` samples per thread, register-resident (GPUs have no SIMD ...
   * - ``aether/backend/cuda/Launch.h``
     - CUDA launch helpers: ``launchConfig(n, block)`` -> a ``{blocks, threads}`` 1D grid shape; ``AETHER_CHECK_CUDA(call)`` (throws ``aether::Error`` with the CUDA error ...
   * - ``aether/backend/cuda/bundle/Assign.h``
     - Bundle assignment: ``RecursiveBundleAssign`` (mirrors ``backend/cpu/packet/Assign.h``'s ``RecursivePacketAssign`` — rank- generic compile-time unroll over ...
   * - ``aether/backend/cuda/bundle/LoadStore.h``
     - Bundle element access: ``bundleGet<Is...>(leaf_or_node, BundleIndex<W>) -> Carray<T,W>`` (one scalar per lane) for: - ``View`` leaf — vectorized ``double2``/``float4`` ...

banded/
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/banded/Accum.h``
     - ``BandAccum`` / ``BandAccumVec<N>``
   * - ``aether/banded/AtanSector.h``
     - ``AtanSector`` / ``atanSector``
   * - ``aether/banded/Band.h``
     - ``Band`` — the metadata-free 53-bit WORKING carrier, and the certified arithmetic over it.
   * - ``aether/banded/BandCell.h``
     - ``BandCell`` — a 16-byte biased-``Band`` storage cell.
   * - ``aether/banded/BandCell8.h``
     - ``BandCell8`` — the 8-byte ``Band`` storage cell, and the codec between the two.
   * - ``aether/banded/BandExpLog.h``
     - ``exp`` / ``expm1`` / ``log`` / ``log1p`` / ``exp2`` / ``log2`` / ``log10`` / ``pow`` over ``Band``, plus the 16-entry ``log`` table and their admission predicates ...
   * - ``aether/banded/BandHyp.h``
     - ``tanh`` / ``sinh`` / ``cosh`` over ``Band``, as compositions of ``expm1`` (``BandExpLog.h``)
   * - ``aether/banded/BandInvHyp.h``
     - ``asinh`` / ``acosh`` / ``atanh`` over ``Band``
   * - ``aether/banded/BandInvTrig.h``
     - ``atan`` / ``atan2`` / ``asin`` / ``acos`` over ``Band``, with explicit ``fma`` and no ``std::`` math in device code
   * - ``aether/banded/BandRoot.h``
     - ``cbrt`` / ``hypot`` / the ``rsqrt`` IEEE-divergence wrapper / the root family's admission predicates
   * - ``aether/banded/BandRound.h``
     - ``floor`` / ``ceil`` / ``round`` / ``trunc`` / ``fmod`` / the Band ``fma`` over ``Band``
   * - ``aether/banded/BandTable.h``
     - ``BandPair`` — the fetchable (hi, lo) float-pair coefficient-table element, ``Band``-typed half.
   * - ``aether/banded/BandTrig.h``
     - ``trigReduce`` / ``sincos`` / ``sin`` / ``cos`` over ``Band``, with explicit ``fma`` and no ``std::`` math in device code
   * - ``aether/banded/BandedLimits.h``
     - ``std::numeric_limits`` specialization for ``aether::banded::BandedReal``
   * - ``aether/banded/BandedReal.h``
     - ``BandedReal`` — the 8-byte storage value type of the banded carrier.
   * - ``aether/banded/BandedRealOps.h``
     - The namespace-scope arithmetic operator set for ``BandedReal``, and the definition of the ``detail::BandedFacade`` the ``aether::math`` facade routes through
   * - ``aether/banded/Chain.h``
     - Compile-time normalisation tracking for banded expression chains
   * - ``aether/banded/Ff1.h``
     - ``Ff1`` — the certified 4-byte single-float working-carrier rung, ``certifiedBits == 24``.
   * - ``aether/banded/Ff2.h``
     - ``Ff2`` — the certified 8-byte float-float (df64) working-carrier rung, ``certifiedBits == 45``.
   * - ``aether/banded/Ladder.h``
     - The banded-domain working-carrier ladder
   * - ``aether/banded/RsqrtCore.h``
     - ``RsqrtCore`` / ``rsqrtCore`` / ``rsqrt`` / ``sqrt_`` / ``rsqrtCube``
   * - ``aether/banded/banded.h``
     - Opt-in umbrella for the ``aether::banded`` module

chunk/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/chunk/Chunk.h``
     - ``Chunk``: a move-only byte allocation on ONE ``Device`` — OWNING by default, or a NON-OWNING wrap of foreign memory.
   * - ``aether/chunk/Copy.h``
     - ``copy``/``copyAsync``: byte-range transfers between ``Chunk``\ s.
   * - ``aether/chunk/Fill.h``
     - ``fill``: set every element of a ``Chunk`` to one repeated value, on a stream.
   * - ``aether/chunk/StreamOrdered.h``
     - The stream-ordered side of ``Chunk``
   * - ``aether/chunk/TextureBinding.h``
     - ``aether::TextureBinding<T>``

device/
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/device/Device.h``
     - ``Device``: a thin, ``AETHER_DEVICEHOST()``-safe wrapper around DLPack's ``DLDevice``, plus the ``backend_enabled<DLDeviceType>`` compile-time backend gate.

dtype/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/dtype/DType.h``
     - ``DType`` (L2): a thin, ``AETHER_DEVICEHOST()``-safe wrapper around DLPack's ``DLDataType``, plus the ``dtype_of<T>()`` trait mapping a C++ scalar type to its ``DType``.
   * - ``aether/dtype/Fetch.h``
     - ``aether::texture_handle_t`` and ``aether::dtype::Fetch<T>``
   * - ``aether/dtype/Format.h``
     - Host-only pretty-printing for ``DType`` (L2)
   * - ``aether/dtype/WorkingType.h``
     - ``aether::WorkingType<T>`` — the storage -> working carrier map, and the two value-level helpers the expression layer converts through.

err/
----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/err/DeviceFlag.h``
     - ``aether::DeviceFlag``: the device-side half of aether's error contract.
   * - ``aether/err/Error.h``
     - ``aether::Error`` and message-building helpers

eval/
-----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/eval/Runtime.h``
     - ``aether::eval::runtimeEval``

expr/
-----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/expr/Assign.h``
     - Expression assignment: the compile-time recursive-unroll evaluator (``detail::RecursiveAssign``, over ``element_extents`` — rank-generic, since aether has no ...
   * - ``aether/expr/Expression.h``
     - ``aether::Expression<Derived,T>``
   * - ``aether/expr/Operations.h``
     - Expression-template operators
   * - ``aether/expr/Reduce.h``
     - Compile-time-unrolled reductions
   * - ``aether/expr/Rt.h``
     - ``aether::rt``: rolled-loop twins of the static reductions and contractions, for one sample inside a kernel or a host loop.
   * - ``aether/expr/Terminated.h``
     - The terminated mask of a kernel, as an author finishes samples with it
   * - ``aether/expr/nodes/Arithmetic.h``
     - Component-wise arithmetic expression nodes
   * - ``aether/expr/nodes/Constant.h``
     - Scalar broadcast expression leaf
   * - ``aether/expr/nodes/Elementwise.h``
     - ``aether::detail::CWiseMin<E>`` / ``CWiseMax<E>`` / ``CWiseAbs<E>`` / ``CWiseClamp<E>`` / ``CWiseSign<E>``
   * - ``aether/expr/nodes/Geometric.h``
     - ``aether::detail::Cross<L,R>`` / ``aether::detail::UnitVector<E>``
   * - ``aether/expr/nodes/Inverse.h``
     - ``aether::detail::Inverse<E>``
   * - ``aether/expr/nodes/Product.h``
     - Matrix product/Hadamard expression nodes
   * - ``aether/expr/nodes/Quaternion.h``
     - ``aether::detail::QuatMul<L,R>`` / ``QuatConj<E>`` / ``QuatRotate<Q,V>`` / ``AsPureQuaternion<E>``
   * - ``aether/expr/nodes/Structural.h``
     - ``aether::detail::Segment<E,Off,Len>``

fft/
----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/fft/Fft.h``
     - ``aether::fft``: batched fast Fourier transforms on the host, over interleaved (re, im) pairs.

geometry/
---------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/geometry/Ray.h``
     - ``aether::geometry::rayTriangle`` / ``rayAabb`` / ``raySphere``
   * - ``aether/geometry/geometry.h``
     - Umbrella header for ``aether::geometry``

group/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/group/Common.h``
     - What the host and the device launcher of group kernels share
   * - ``aether/group/DeviceLaunch.h``
     - ``aether::launchGroups`` on a CUDA device
   * - ``aether/group/Group.h``
     - A group of lanes, as a kernel author writes it
   * - ``aether/group/Launch.h``
     - ``aether::launchGroups``: runs a group kernel natively on the host.
   * - ``aether/group/Shared.h``
     - What the lanes of one group share while a launcher runs them
   * - ``aether/group/Tags.h``
     - The words a group kernel is written with that mean the same in every build

index/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/index/BundleIndex.h``
     - ``aether::BundleIndex<W>``: the device analog of ``backend/cpu/simd/ PacketMask.h``'s tail-handling idiom for ``DeviceBundle<T,W,Es...>`` ...
   * - ``aether/index/Offset.h``
     - ``aether::offset_t``: the index/offset width for every address computation in aether — a 32-bit unsigned integer.
   * - ``aether/index/Sample.h``
     - The place of the sample a kernel runs for, and the number of samples, as values of the kernel's body
   * - ``aether/index/SampleIndex.h``
     - ``aether::SampleIndex`` / ``aether::PacketIndex``

integer/
--------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/integer/integer.h``
     - ``aether::integer`` — integer arithmetic with defined results for every operand.

interop/
--------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/interop/Buffer.h``
     - The generic buffer layer: ``aether::interop::BufferView`` — a zero-copy ``RuntimeView`` plus the metadata every consumer of a foreign array needs (access, owner, ...
   * - ``aether/interop/DLPack.h``
     - ``aether::interop::fromDLPack``/``toDLPack``
   * - ``aether/interop/DLPackLegacy.h``
     - ``aether::interop::toDLPackLegacy``
   * - ``aether/interop/Mdspan.h``
     - ``aether::interop::toMdspan``/``fromMdspan``

layout/
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/layout/Extents.h``
     - ``aether::extents<Es...>``: static\|dynamic shape, mdspan-mirrored naming but with no ``std::`` dependence.
   * - ``aether/layout/Layout.h``
     - ``aether::layout_right`` / ``aether::layout_stride``

linalg/
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/linalg/Cholesky.h``
     - ``aether::linalg::Cholesky``
   * - ``aether/linalg/Eigh.h``
     - ``aether::linalg::Eigh``: eigenvalues and eigenvectors of the symmetrised input by cyclic Jacobi.
   * - ``aether/linalg/Lu.h``
     - ``aether::linalg::Lu``: ``P A = L U`` with partial pivoting, and the solves, determinant and inverse built on it.
   * - ``aether/linalg/Triangular.h``
     - ``aether::linalg::triLower`` / ``triUpperT``
   * - ``aether/linalg/WarpEigh.h``
     - ``aether::linalg::warp::eighValues``
   * - ``aether/linalg/linalg.h``
     - Umbrella header for ``aether::linalg``
   * - ``aether/linalg/team/BlockSum.h``
     - ``aether::linalg::team::blockSum``
   * - ``aether/linalg/team/Cholesky.h``
     - ``aether::linalg::team::cholesky``
   * - ``aether/linalg/team/Eigh.h``
     - ``aether::linalg::team::eigh``
   * - ``aether/linalg/team/Lu.h``
     - ``aether::linalg::team::lu``
   * - ``aether/linalg/team/Qr.h``
     - ``aether::linalg::team::qr``
   * - ``aether/linalg/team/Team.h``
     - ``aether::linalg::team::Team``
   * - ``aether/linalg/team/Triangular.h``
     - Team substitution against a packed triangle
   * - ``aether/linalg/team.h``
     - Umbrella header for ``aether::linalg::team``

math/
-----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/math/explog.h``
     - ``aether::math`` — exponential and logarithm family: ``exp``, ``exp2``, ``exp10``, ``expm1``, ``log``, ``log2``, ``log10``, ``log1p``. Device compiles route to the CUDA math ...
   * - ``aether/math/hyperbolic.h``
     - ``aether::math`` — hyperbolic and inverse hyperbolic functions: ``sinh``, ``cosh``, ``asinh``, ``acosh``, ``atanh`` (``tanh`` lives in ``trig.h``).
   * - ``aether/math/invtrig.h``
     - ``aether::math`` — the inverse-trig family: ``atan``/``atan2``/``asin``/ ``acos`` gain 3-way (``float``/``double``/``Band``) dispatch entries.
   * - ``aether/math/math.h``
     - ``aether::math`` — device-legal scalar math dispatch.
   * - ``aether/math/root.h``
     - ``aether::math`` — the ROOT family: ``sqrt`` gains its BANDED companion, and ``rsqrt``/``rsqrtCube``/``cbrt``/``hypot`` are 3-way (``float``/``double``/``Band``) dispatch ...
   * - ``aether/math/round.h``
     - ``aether::math`` — the round family: ``floor`` gains its banded companion, and ``ceil``/``round``/``trunc``/``fdim``/``fmod`` are 3-way (``float``/``double``/``Band``) dispatch ...
   * - ``aether/math/special.h``
     - ``aether::math`` — special functions: ``erf`` and ``erfc``.
   * - ``aether/math/trig.h``
     - ``aether::math`` — the trig family: ``sin``/``cos`` gain a banded companion overload, and ``sincos`` gains a Band-constrained overload alongside ``math.h``'s own ...

raise/
------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/raise/atomic.h``
     - The library's atomic updates of one element, ``aether::accum::atomic``, for the trace arm
   * - ``aether/raise/finish.h``
     - The traced ``aether::Terminated``
   * - ``aether/raise/geometry.h``
     - The traced ``aether::geometry``
   * - ``aether/raise/group.h``
     - The traced ``aether::Group``
   * - ``aether/raise/item.h``
     - The traced ``aether::Item``
   * - ``aether/raise/linalg.h``
     - The traced ``aether::linalg``
   * - ``aether/raise/overloads.h``
     - The trace arm's overloads of the scalar calls the writers emit
   * - ``aether/raise/raise.h``
     - The entry the raise driver's generated main calls
   * - ``aether/raise/real.h``
     - The scalar a kernel is written against, the role types of its planes and the math it may call
   * - ``aether/raise/reduce.h``
     - The traced ``aether::sum``, ``min``, ``max``, ``argmin``, ``argmax`` and ``mean`` of ``aether/accum/SampleReduce.h``
   * - ``aether/raise/refusal.h``
     - What an author header uses to stop a normal build at the entry of a form that only the raise gives a meaning to
   * - ``aether/raise/samples.h``
     - The traced ``aether::sampleIndex``, ``samplePosition`` and ``sampleCount`` of ``aether/index/Sample.h``, each recording the element the IR has for it
   * - ``aether/raise/scatter.h``
     - The traced ``aether::scatter`` of ``aether/accum/Scatter.h``
   * - ``aether/raise/trace.h``
     - The trace arm's scalar and recording calls
   * - ``aether/raise/twosum.h``
     - The traced error-free sum
   * - ``aether/raise/views.h``
     - The traced ``aether::View``, ``SampleIndex`` and element access, with the spelling of the library's own view

random/
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/random/Generator.h``
     - ``aether::random::Generator``
   * - ``aether/random/LowerTriangular.h``
     - ``aether::random::LowerTriangular<Real,VD>``
   * - ``aether/random/free.h``
     - Ambient / free-function spelling for ``aether::random``
   * - ``aether/random/random.h``
     - Umbrella header for the ``aether::random`` module

residency/
----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/residency/Partition.h``
     - ``aether::PartitionSpec`` / ``aether::padded_block_samples`` / ``aether::partition_view``
   * - ``aether/residency/PartitionedArray.h``
     - ``aether::PartitionedArray<T,Es...>``
   * - ``aether/residency/PeerAccess.h``
     - ``aether::Route`` + ``aether::peerRoute``
   * - ``aether/residency/Replica.h``
     - ``aether::ReplicaSet``: N ``Chunk``\ s of the same byte size, one per ``Device`` — the REPLICATED counterpart to ``Partition.h``'s PARTITIONED case. Minimal, not a ...
   * - ``aether/residency/Transport.h``
     - ``aether::transport<T>``: the C++20 concept every single-node or future multi-node data-mover for residency (``ReplicaSet:: broadcast``, a partitioned array's ...

view/
-----

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Header
     - What it is for
   * - ``aether/view/Copy.h``
     - ``aether::copyAsync(View, View, Stream)``
   * - ``aether/view/Edge.h``
     - The edge rules of an indexed read
   * - ``aether/view/Filter.h``
     - The filters of a table read at a real coordinate
   * - ``aether/view/Item.h``
     - ``aether::Item``: a register-resident, all-static-extent value type — ``Item<double,3>`` is ``Vec3d``, ``Item<double,3,3>`` is ``Mat33d``.
   * - ``aether/view/MakeReshape.h``
     - ``aether::reshaped<Ms...>(view)``
   * - ``aether/view/MakeRuntimeView.h``
     - ``aether::RuntimeView::as<>()`` and ``aether::fromView()``
   * - ``aether/view/MakeTableView.h``
     - ``aether::makeTableView()``
   * - ``aether/view/MakeView.h``
     - ``aether::make_view()`` — the host-only ``View`` factories split out of ``aether/view/View.h`` (device-safety split).
   * - ``aether/view/Reshape.h``
     - ``aether::reshaped<Ms...>(view)``
   * - ``aether/view/RuntimeView.h``
     - ``aether::RuntimeView``: rank/extents/strides/dtype/device held in a fixed-capacity runtime descriptor — the DLPack landing type (``aether/interop/DLPack.h``) and ...
   * - ``aether/view/TableHandle.h``
     - ``aether::TableHandle<T, Carrier>``
   * - ``aether/view/TableView.h``
     - ``aether::TableView``: a thin facade naming ``aether::View``'s existing row-major, non-owning, read-only multi-dimensional access pattern.
   * - ``aether/view/Tile.h``
     - ``aether::Tile``: a thin facade naming ``aether::Item`` + the existing ``Expression::segment<Off,Len>()`` slice mechanism.
   * - ``aether/view/View.h``
     - ``aether::View``: a typed, non-owning, zero-copy tensor over a ``Chunk`` (or foreign memory) — the aether tensor type.
   * - ``aether/view/WorkView.h``
     - ``aether::make_work_view``: a ``View`` factory over a shared-memory span, device-legal (``AETHER_DEVICEHOST()`` — unlike ``view/View.h``'s ``make_view``, which is ...
