Views and items
===============

What is a ``View``, and why does an ``Item`` live in registers?

A ``View`` is a light handle over memory that someone else owns. You index it
like a small tensor, ``v(component, sample)``. An ``Item`` is one small value
of fixed shape, such as a vector or a matrix, that the compiler can keep
entirely in a thread's registers, with no address at all.

View: a typed window, no copy
-----------------------------

``aether::View`` (``aether/view/View.h``) holds a pointer, a shape
(``aether::extents``, ``aether/layout/Extents.h``) and a layout that turns an
index into an offset (``aether/layout/Layout.h``). Building one copies
nothing.

Build one with ``aether::make_view<T, Es..., aether::dyn>(...)``, either over
a ``Chunk`` or over a raw pointer and a device (``aether/view/MakeView.h``,
included by ``aether/aether.h``). See :doc:`memory_ownership`. The last mode,
``aether::dyn``, is the sample dimension. It is chosen when you build the
view, and every batched view has one. ``make_view`` throws ``aether::Error``
when the memory is too small for the shape.

The default layout ``aether::layout_right`` stores components one after
another. This is the structure-of-arrays layout. For three components over
``N`` samples, ``v(c, i)`` sits at offset ``c*N + i``. All the samples of one
component are contiguous. When a GPU kernel reads one component from
neighbouring threads, the reads are neighbours in memory.

``aether::layout_stride`` lets a view carry its own strides. ``Array`` views
use it, because the gap between two components of an ``Array`` is its
capacity, which can be larger than its sample count.

Item: a value in registers
--------------------------

``aether::Item<T, Es...>`` (``aether/view/Item.h``) is what one sample
becomes when you read it. ``Item<double,3>`` is spelled ``Vec3d``.
``Item<double,3,3>`` is spelled ``Mat33d``.

Every extent of an ``Item`` is static. It cannot carry ``aether::dyn``,
because an ``Item`` has no batch dimension. That is what makes it small enough
for the compiler to hold in registers, on the host and on the device.

To get an ``Item`` from a view, write ``v[i].get()``. Here ``i`` is a
``SampleIndex`` and ``v[i]`` is a small proxy for that sample. Assigning an
expression to ``v[i]`` writes the sample back.

A large value does not fit in registers: an ``Item<double,128,128>`` of its own
takes 128 KB of the stack of every thread. When its elements already lie in
memory, contiguous and row-major, ``aether::itemAt<ItemT>(pointer)`` reads them
there. It copies nothing and returns a ``const ItemT&``; given a pointer to
writable memory it returns an ``ItemT&``, and a write through it lands there.

A check you can run
-------------------

The layout claim is an identity, ``&v(c, i) - v.data() == c*N + i``. The test
below sweeps every component and sample.

.. aether-example:: tests/test_View.cpp:27-38

.. code-block:: cpp

   TEST_F(ViewTest, SoaProofPointerArithmeticMatchesClosedFormOverAFullSweep)
   {
       // THE SoA PROOF: &v(c,i) - v.data() == c*N + i.
       constexpr std::size_t C = 3, N = 11;
       auto chunk = aether::Chunk::allocate(aether::Device(kDLCPU), C * N * sizeof(double));
       auto v     = aether::make_view<double, C, aether::dyn>(chunk, N);
       for (std::size_t c = 0; c < C; ++c) {
           for (std::size_t i = 0; i < N; ++i) {
               EXPECT_EQ(&v(c, i) - v.data(), static_cast<std::ptrdiff_t>(c * N + i));
           }
       }
   }

.. aether-example-end::

Next: :doc:`expression_templates` shows what happens when you combine several
views and items with ``+``, ``-`` and ``*``.
