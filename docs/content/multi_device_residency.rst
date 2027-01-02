Residency on several devices
============================

How do I keep a copy of the data on every GPU, or split it across several?

Use ``aether::ReplicaSet`` when every device needs the same bytes. Use
``aether::partition_view`` when you want to cut one batched view into blocks,
one per device or worker. Use ``aether::PartitionedArray`` when you want the
owning array that does the cutting and the moving for you.

aether does not discover devices. You pass the list of ``Device`` values.

Replicate: ReplicaSet
---------------------

``aether::ReplicaSet`` (``aether/residency/Replica.h``) holds one ``Chunk`` on
each device of the list you give its constructor, all of the same size.
``rs.chunk(i)`` is the ``i``-th replica. ``rs.broadcast(source)`` copies the
bytes of one source chunk into every replica, using ``aether::copy`` (see
:doc:`memory_ownership` for the pairs it accepts). There is also an
asynchronous form that takes a stream, in CUDA builds only.

Split: partition_view
---------------------

``aether::PartitionSpec``, ``aether::padded_block_samples`` and
``aether::partition_view`` (``aether/residency/Partition.h``) cut the sample
dimension of an existing ``View`` into ``parts`` blocks. Each block is padded
up to ``pad_to`` samples, 32 by default. The blocks have the real sample count
in their shape and the padded count in their stride. Only the last block can be
short.

No memory is allocated and nothing is copied. The blocks are windows on the
memory of the original view.

An owning array: PartitionedArray
---------------------------------

``aether::PartitionedArray`` (``aether/residency/PartitionedArray.h``) owns a
host chunk and one device chunk per rank, laid out with the padded block
pitch. ``scatter()`` moves each block from the host to its device, and
``gather()`` moves them back. Padding is never copied. ``deviceView(r)``
returns the view of rank ``r``.

Moving data between two GPUs
----------------------------

A CUDA-to-CUDA ``copy`` is a plain device-to-device copy, and the driver
decides whether it goes straight across or through the host.
``aether::peerRoute`` (``aether/residency/PeerAccess.h``) is the explicit
alternative. It reports for an ordered pair of devices whether peer access is
available and enables it once. If it is not available, the pair goes through a
pinned host buffer, an ``aether::BounceBuffer``.

The transport seam
------------------

``aether::transport`` (``aether/residency/Transport.h``) is a C++20 concept.
A type satisfies it when it offers a blocking ``copy`` between two chunks. In
a CUDA build it also needs ``copyAsync`` with a stream.
``aether::StreamTransport`` is the one implementation here, a thin wrapper
over ``aether::copy`` and ``aether::copyAsync``. A transport for several
machines would be another type satisfying the same concept. None is provided.

An example
----------

Three CPU-kind devices with different ids stand in for three devices. Each
gets its own 256-byte chunk.

.. aether-example:: tests/test_Replica.cpp:25-42

.. code-block:: cpp

   TEST_F(ReplicaTest, ConstructsOneChunkPerDeviceWithTheRequestedSize)
   {
       // Distinct DEVICE IDS stand in for distinct devices — Chunk::allocate
       // dispatches on device KIND, not id, so this exercises the "N chunks on
       // N devices" contract entirely within an AETHER_CPP_MODE (kDLCPU-only)
       // build.
       std::vector<aether::Device> devices{
           aether::Device(kDLCPU, 0), aether::Device(kDLCPU, 1), aether::Device(kDLCPU, 2)
       };
       aether::ReplicaSet rs(devices, 256);
       EXPECT_EQ(rs.size(), 3u);
       for (std::size_t i = 0; i < devices.size(); ++i) {
           EXPECT_EQ(rs.chunk(i).size(), 256u);
           EXPECT_EQ(rs.chunk(i).device(), devices[i]);
           EXPECT_NE(rs.chunk(i).data(), nullptr);
           EXPECT_TRUE(rs.chunk(i).owns());
       }
   }

.. aether-example-end::

On a machine with several GPUs you would write ``aether::Device(kDLCUDA, 0)``,
``aether::Device(kDLCUDA, 1)`` and so on. The code path is the same.
