Accumulation
============

Many producers need to add their contributions into the same per-sample slot.
How do you do that without a data race, and without giving every producer its
own copy?

``aether::accum`` has two independent pieces for this:

- An *accumulation plane*: many writers, one running total per sample.
- An *append counter*: many writers, an unknown number of results, one shared
  destination array.

Both work from a CUDA kernel or from an OpenMP loop, with the same spelling.

The problem: one thread per contribution
----------------------------------------

Most expression code assumes that one thread owns a sample and writes it once.
A force model breaks that on purpose. Several independent terms, such as
gravity and drag, can be cheaper as separate kernels that all add into the same
acceleration. Two threads running ``+=`` on the same ``double`` is a race, and
making the terms wait for each other removes the point of splitting them.
``aether::accum::Plane`` makes the ``+=`` safe without any ordering between
launches.

Accumulation planes
-------------------

``aether::accum::Plane<Real, VD, Policy>`` (``aether/accum/AccumPlane.h``) owns
``VD`` components of ``Real`` per sample. It is built once from a sample count.
``double`` is the only ``Real`` that is supported today.

A kernel gets the non-owning ``aether::accum::PlaneView`` from
``plane.hostView()`` or ``plane.deviceView()``. ``zeroHost()`` and
``zeroDeviceAsync()`` on the owning plane clear everything before a step.

In a kernel or loop, ``view[i]`` gives a ``LaneView``, a stateless handle for
one sample. ``view[i] += term`` folds a ``VD``-component expression into that
sample. ``view[i].accumulate(term)`` is the same call by name. The components
are added in ascending order, so the host and the device add up to the same
bits. What the ``+=`` does depends on the policy:

``aether::accum::CompensatedAtomic`` (the default for ``double``)
   Pairs a hardware atomic add with a second slot that holds the rounding
   error, using a two-sum. The delivered value, ``value + comp``, does not
   depend on the order in which the producers ran. It is safe for any number
   of concurrent producers.

``aether::accum::Serialized``
   A plain ``+=``, with no atomic and no second slot. It costs less, but you
   must make sure that only one producer writes a given sample at a time. A
   reduction that is already staged as one thread per sample is an example.

Both are read back with ``LaneView::delivered()``, which gives an
``Item<Real, VD>`` in registers, or with ``deliver(out, i)``, which writes
straight into a destination. ``zero()`` always clears both slots, so there is
no "first producer" flag that a replayed step could get wrong.

Variable-count producers: append counters
-----------------------------------------

A plane fits the case where the number of destinations is fixed and the number
of contributors varies. An append counter fits the opposite case: you do not
know how many results there will be. Detecting events is an example, where only
some samples produce one.

``aether::accum::AppendCounter`` (``aether/accum/AppendCounter.h``) hands out
slots in the spare capacity of an ``Array``, one atomic increment per claim.
A kernel calls ``tryAppend()`` on the ``AppendCounterView`` from
``counter.deviceView()``, then writes its result into the slot it got. Later
the host calls ``counter.commit(arr)``.

``tryAppend()`` never returns a slot at or beyond the capacity. Past that
point it sets an overflow flag and returns ``aether::accum::npos``, so every
accepted write is safe. ``commit()`` reads the claimed count, limits it to the
capacity, adopts that many samples into the array and resets the counter. It
never throws. A refused overflow does not discard the samples that fit. Ask
``counter.overflowed()`` whether it happened.

Keyed sums: one atomic per run
------------------------------

When many lanes add into one slot of a keyed sum, ``aether::accum::run``
(``aether/accum/run.h``) adds a whole run of lanes that share a slot with one
atomic instead of one per lane. There are three forms.

``add<W>(target, at, term, own, open)``
   You know the slot is the same over every aligned group of ``W`` lanes.
   ``W`` is a power of two up to 32.

``addTested(target, at, term, open)``
   You know nothing. One warp vote checks whether the whole warp shares the
   slot.

``addSorted(target, at, term, open)``
   Equal slots are next to each other in lane order. Each run is found at run
   time.

``addCompensated<W>``, ``addTestedCompensated`` and ``addSortedCompensated``
take a second view, ``comp``, after ``target``. The run is summed plainly and
committed once with compensation, so ``target + comp`` holds the sum. See
:doc:`numerics_contract`.

On the device, a warp that does not meet the condition of a form commits lane
by lane. Every call is therefore correct for any key. On the host, each call
adds into ``open``, your open run, made with ``auto open = run::open(target);``.
Keep one per target for a serial range of lanes. It is committed when the slot
changes, and by ``run::close(open)`` at the end of the range.

Other tools in the same folder
------------------------------

``aether::accum::atomic`` has one named atomic update per operation:
``fetchAddAt``, ``minAt``, ``maxAt``, ``andAt``, ``orAt``, ``xorAt``,
``exchangeAt`` and ``compareExchangeAt``. They run on the host through
``std::atomic_ref`` and on the device through the atomic instructions. Each
returns the value the element held before. The folds leave the element at the
same value in any order, while the returned old values and the winner of an
exchange depend on the order.

``aether/accum/Contract.h`` names how a sum or a scatter adds:
``contract::ordered`` adds in sample order, so the result does not depend on
the launch. ``contract::compensated`` carries the rounding error of each
addition. ``contract::automatic`` states no rule, so the build chooses.
``aether/accum/Scatter.h`` and ``SampleReduce.h`` write a scatter and a sum
over all samples as a kernel body states them, for example
``aether::scatter(bins, aether::contract::ordered)[key] += v;``. Those forms
have a meaning only when the kernel is run as a whole batch. Called on their
own they stop the build with a message.

An example
----------

.. aether-example:: tests/test_AppendCounter.cpp:26-36

.. code-block:: cpp

   TEST_F(AppendCounterTest, SequentialTryAppendFillsSlotsInOrder)
   {
       AppendCounter counter(8);
       auto view = counter.deviceView();
       for (std::size_t k = 0; k < 8; ++k) {
           const aether::offset_t slot = view.tryAppend();
           EXPECT_EQ(slot, static_cast<aether::offset_t>(k));
       }
       EXPECT_EQ(counter.rawCount(), 8u);
       EXPECT_FALSE(counter.overflowed());
   }

.. aether-example-end::

This runs on the CPU, in an ``AETHER_CPP_MODE`` build, with one atomic per
claim. ``tests/test_AppendCounter.cu`` checks the same contract from a CUDA
kernel with thousands of claimants, and that every slot is handed out exactly
once.
