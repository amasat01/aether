Host and device
===============

aether is one source for two machines. The same function can run on the CPU
(the *host*) or on a GPU (the *device*). This page says how a function is
marked for that, and when you need more than the mark.

Words used on this page
-----------------------

Host
   The CPU and its ordinary memory. Your program starts here.

Device
   A GPU and its own memory. Host code cannot read that memory directly. It
   needs a copy (see :doc:`memory_ownership`).

Kernel
   A function that the host launches and the device runs on many threads at
   once. Each thread runs the same body on its own piece of data. A kernel
   returns ``void``. Results go back through memory.

Stream
   An ordered queue of GPU work. aether spells it ``aether::Stream``. In a
   CUDA build it is ``cudaStream_t``. In a build without CUDA it is
   ``void*``, so code that passes one around still compiles.

Pinned memory
   Host memory that the driver keeps in place, so that copies to and from
   the device are fast. aether names its device kind ``kDLCUDAHost``.

Mark a function once
--------------------

Mark a function with ``AETHER_DEVICEHOST()`` and it is legal wherever you
call it: from plain CPU code, or from code running on the GPU. Almost
everything in aether is marked this way, so indexing a ``View``, adding
expressions and building an ``Item`` read the same on both sides.

The macros are in ``aether/macros.h``. They are all spelled
``AETHER_<NAME>()``:

``AETHER_DEVICEHOST()``
   Follows the pass that compiles it: ``__device__`` in the device pass,
   ``__host__`` in the host pass. Use this one by default.

``AETHER_DEVICE()``, ``AETHER_HOST()``, ``AETHER_DEVICEANDHOST()``
   The fixed forms: device only, host only, or both at once.

``AETHER_KERNEL()``
   A kernel entry point (``__global__``). You need one only to start new
   parallel work from the host.

``AETHER_GRID_CONSTANT()``
   Marks a kernel parameter as read only for the whole launch. It is
   ``const __grid_constant__`` on devices of compute capability 7.0 and
   later, and plain ``const`` before that.

``AETHER_SHARED()``
   A scratch variable shared by the threads of one block.

``AETHER_NOINLINE()`` and ``AETHER_FORCEINLINE()``
   Inlining hints. ``AETHER_FORCEINLINE()`` is ``__forceinline__`` on the
   device and ``inline`` on the host.

Two choices, kept apart
-----------------------

Two separate facts decide what a file can contain.

The build mode is chosen when aether is configured: CUDA mode, or
``AETHER_CPP_MODE``. It decides which types have which members, and whether
a GPU backend exists at all. It is the same for every file linked into one
program.

The compiler decides what syntax one file may use. ``AETHER_DEVICE_COMPILER``
is ``1`` when the file is compiled by ``nvcc`` and ``0`` otherwise. In a CUDA
build, a file compiled with the host compiler still sees the same types, with
the same layout. It can allocate, copy, view and index. It cannot define a
kernel or write a ``<<<...>>>`` launch.

So when a file in a CUDA build needs the host compiler, compile it with the
host compiler. Do not define ``AETHER_CPP_MODE`` for that one file. That would
change the members of aether's types for that file only, which breaks the
one-definition rule in a way the linker does not report.

``AETHER_DEVICE_COMPILE`` (without the final R) is a third, narrower macro. It
is defined only during the device pass of ``nvcc``.

What the macros become without a GPU
------------------------------------

In an ``AETHER_CPP_MODE`` build, ``AETHER_DEVICE()``, ``AETHER_HOST()``,
``AETHER_DEVICEANDHOST()`` and ``AETHER_DEVICEHOST()`` expand to nothing. The
same source builds as an ordinary C++ library. ``AETHER_SHARED()`` and
``AETHER_GRID_CONSTANT()`` belong to device code and are not defined there: a
file that names one does not compile. (In a host-compiler
file of a CUDA build both expand to nothing.)

``AETHER_KERNEL()`` is not defined there, and it is not defined in a
host-compiler file of a CUDA build either. A kernel written in such a file
fails to compile with "not declared", instead of quietly becoming a host
function.

Two headers
-----------

``aether/device.h`` is the part of the library that is safe to compile for the
device. It holds the expression templates and the ``View`` and ``Item``
arithmetic, and none of the host-only parts (allocation, errors that throw,
DLPack, text output).

``aether/aether.h`` includes ``device.h`` and adds the host side. Day to day,
write ``#include <aether/aether.h>``. Include ``device.h`` directly only when a
tool must read the device-safe half alone.

Two helpers for launching
-------------------------

``aether::cuda::launchConfig(n, block)`` in ``aether/backend/cuda/Launch.h``
turns a sample count into a one-dimensional grid. The block size defaults to
256. ``AETHER_CHECK_CUDA(call)`` in the same header throws ``aether::Error``
when a CUDA call fails.

``aether::DeviceBundle`` is the device counterpart of the CPU packet in
:doc:`cpu_simd`. It holds ``W`` samples per thread, one scalar per sample,
kept in registers. The type itself does not need CUDA: without a GPU, every
operation on it is a loop of ``W`` steps.

A function that runs anywhere
-----------------------------

The smoke test defines a function with ``AETHER_DEVICEHOST()`` and calls it
from host code. It is not a kernel. It is an ordinary function that is also
legal on the device.

.. aether-example:: tests/test_Smoke.cpp:18-21

.. code-block:: cpp

   AETHER_DEVICEHOST() int answer()
   {
       return 42;
   }

.. aether-example-end::

Where to go next: :doc:`views_and_items` for the data these functions work
on, and :doc:`multi_device_residency` for more than one GPU.
