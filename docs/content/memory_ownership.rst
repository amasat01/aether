Memory ownership
================

Who owns a buffer, on the host or the device, and how do I copy it?

An ``aether::Chunk`` is one byte allocation on one device. It frees itself
when it goes out of scope. If you asked it to borrow memory, it only wraps
that memory and never frees it. ``aether::copy`` and ``aether::copyAsync``
move bytes between two chunks along a fixed set of device pairs. Any other
pair throws.

Chunk: one allocation, one device
---------------------------------

``aether::Chunk`` (``aether/chunk/Chunk.h``) is move-only and host-side.
Allocation and release are host calls even when the bytes live on a GPU.

``Chunk::allocate(device, bytes)`` owns what it allocates. The default
alignment is 256 bytes. The chunk frees the memory when it is destroyed or
assigned over. A move constructor hands the memory to the new chunk.

``Chunk::borrow(ptr, bytes, device)`` wraps memory you already own, such as
the storage of a ``std::vector``. ``owns()`` reports ``false`` and the chunk
leaves that memory alone. A null pointer with a non-zero size throws.

A chunk has no element type and no shape. Those belong to the layers above it
(see :doc:`views_and_items`).

Copying between devices
-----------------------

``aether::copy`` and ``aether::copyAsync`` (``aether/chunk/Copy.h``) move raw
bytes from one chunk to another.

The blocking ``copy`` accepts these pairs: CPU to CPU, CPU to pinned memory
(``kDLCUDAHost``) and back, pinned to pinned, pinned to CUDA and back, and CUDA
to CUDA. A direct copy between plain CPU memory
and CUDA memory is refused on purpose. Stage it through pinned memory.

``copyAsync`` exists only in a CUDA build. It takes an ``aether::Stream`` (see
:doc:`host_vs_device`). It is narrower than ``copy``: pinned to pinned, pinned
to CUDA and back, and CUDA to CUDA work. Every pair that touches plain CPU
memory throws.

Array: the owning convenience
-----------------------------

``aether::Array<T, Es...>`` (``aether/array/Array.h``) owns the memory of a
batch. ``Array<double,3>`` is a batch of 3-vectors. :doc:`quickstart` shows
how to use one. This is what it holds.

In a CUDA build it holds two chunks, a pinned host chunk and a device chunk.
``upload()`` copies host to device. ``download()`` copies device to host. A
bare call blocks. Pass a ``Stream`` to make it asynchronous.

In an ``AETHER_CPP_MODE`` build it holds one chunk. ``hostView()`` and
``deviceView()`` look at the same memory, and ``upload()`` and ``download()``
do nothing. The same calls mean the same thing in both builds.

An ``Array`` separates its sample count, ``samples()``, from its capacity,
``capacity()``, so it can grow without moving data. The views it returns have
the shape of ``samples()`` and the strides of ``capacity()``. If you need the
compact layout, ``hostPacked()`` and ``devicePacked()`` give it. They throw
when capacity and sample count differ.

An example
----------

.. aether-example:: tests/test_Chunk.cpp:25-33

.. code-block:: cpp

   TEST_F(ChunkTest, CpuAllocateAndFree)
   {
       aether::Device cpu(kDLCPU);
       auto chunk = aether::Chunk::allocate(cpu, 256);
       EXPECT_NE(chunk.data(), nullptr);
       EXPECT_EQ(chunk.size(), 256u);
       EXPECT_EQ(chunk.device(), cpu);
       // Freed by the destructor at scope exit — no crash is the pass condition.
   }

.. aether-example-end::

There is no ``free()`` to call. ``chunk`` releases its 256 bytes when it goes
out of scope.
