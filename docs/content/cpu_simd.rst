CPU SIMD
========

Does aether use the CPU's vector units?

Yes, with no GPU involved. ``aether::simd::Packet<DataT, Width>`` wraps one
vector register. It picks the widest one the build targets and falls back to a
plain scalar when there is none. The source is the same either way.

Packet: one register, several lanes
-----------------------------------

``aether::simd::Packet`` (``aether/backend/cpu/simd/Packet.h``) is defined for
``float`` and ``double``. The width follows the instruction set the compiler is
told to target:

========  ===========  ===========
Target    ``double``   ``float``
========  ===========  ===========
AVX-512   8 lanes      16 lanes
AVX2      4 lanes      8 lanes
SSE2      2 lanes      4 lanes
other     1 lane       1 lane
========  ===========  ===========

"Other" includes ARM. aether has no NEON packet. A build for ARM runs the
scalar packet, and the compiler's own vectoriser works on the loops.

Every width offers the same small set: ``zero()``, ``broadcast(v)``,
``load()``, ``maskLoad()``, ``store()``, ``maskStore()``, the arithmetic
operators, ``fmadd``, comparisons that return a mask, and ``select``.
``aether::simd::PreferredWidth<T>`` is the width of the widest packet for
``T``, so you rarely write a number.

``aether::simd::PacketMask`` is the mask of active lanes. A loop whose sample
count is not a multiple of the width ends with a partial packet. The mask
handles it like any other packet.

Loops: packetFor
----------------

``aether/backend/cpu/Tiled.h`` has the loop drivers.

``aether::packetFlatFor`` walks a range one packet at a time on one thread.
``aether::packetFor`` does the same, and picks how to run by where you call
it. Inside an OpenMP parallel region, it shares the packets among the threads
(``omp for nowait``) and gives the tail to one thread. Outside a region, it
opens one if you pass ``parallel = true``. Otherwise it runs serially.

``aether::packetCapture`` turns an expression into a packet of registers.
``aether::packetEval`` assigns an expression to a destination one packet at a
time, and ``aether::packetEvalParallel`` does so with threads.
``aether::packetBatchedFor`` and ``aether::optimalTileSize`` add tiling. The
tile size is chosen from the destination's footprint in the L2 cache.

Loops that call an aether math function
---------------------------------------

On GCC 13.1 to 13.3 and 14.1 to 14.2, a loop that calls an aether math
function only under a condition stays scalar. These compilers mis-handle the
masked vector form of such a call (fixed in GCC 13.4 and 14.3). aether turns
the masked forms off on exactly those versions. Define ``AETHER_HVM_MASKED``
to ``0`` or ``1`` on the command line to override that choice.

The device counterpart
----------------------

:doc:`host_vs_device` introduces ``DeviceBundle``, the GPU counterpart of a
packet. The hardware differs and the idea is the same. Process several samples
per unit of work, held in registers.

An example
----------

Broadcast one scalar into every lane of a packet of the preferred ``double``
width.

.. aether-example:: tests/test_PacketOps.cpp:53-61

.. code-block:: cpp

   TEST_F(PacketTest, BroadcastFillsEveryLane)
   {
       constexpr std::size_t W = PreferredWidth<double>;
       auto p = Packet<double, W>::broadcast(3.5);
       double out[W];
       Packet<double, W>::store(out, p);
       for (std::size_t k = 0; k < W; ++k)
           EXPECT_EQ(out[k], 3.5);
   }

.. aether-example-end::

Every lane that ``store()`` writes holds ``3.5``. ``W`` is the preferred width
of this build, and ``1`` when no vector instruction set applies.
