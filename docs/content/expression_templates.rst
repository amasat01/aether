Expression templates
====================

Why does ``a + b*s`` not allocate?

Because it does not compute anything yet. It builds a small object that
describes the computation, called an *expression*. The numbers are produced
only when you assign the expression to a real destination, one element at a
time. Between writing the expression and assigning it, nothing is allocated
and nothing is computed.

The expression base
-------------------

Every leaf (``aether::Item``, ``aether::View``) and every node built from
them derives from ``aether::Expression`` in ``aether/expr/Expression.h``. An
expression type offers:

- ``element_type``, the type it stores, and ``working_type``, the type its
  arithmetic runs in. They are the same type for every native number type.
  :doc:`banded_emulated_real` covers the one case where they differ.
- ``element_extents``, the static shape of one element.
- ``isLeaf``, true for storage and false for a node.
- ``eval<Is...>(SampleIndex)``, which computes one element of one sample.
  ``Is...`` is the static element index.

The protocol does not care about the rank. A 3-vector and a 3x3 matrix use
the same base. There is no separate vector family and matrix family.

Operators build nodes
---------------------

``a + b``, ``a - b``, ``s * e``, ``e * s`` and ``e / s`` are declared in
``aether/expr/Operations.h``. They do not read the data of their operands.
They build a ``Sum`` or ``CWiseScale`` node (``aether/expr/nodes/
Arithmetic.h``) that remembers its operands. ``(a + b) - s*a`` is a ``Sum`` of
a ``Sum`` and a ``CWiseScale``. Three small objects, and no element read yet.

The whole chain is known to the compiler, so it can fuse it into one loop
with no intermediate storage.

Where the work happens
----------------------

An expression gives numbers when you assign it: ``Item c = a + b;`` or
``view[i] = a + b;``. ``aether::detail::RecursiveAssign`` (``aether/expr/
Assign.h``) drives the assignment. It unrolls over the destination's
``element_extents`` at compile time. For each element it calls
``eval<Is...>(SampleIndex)`` on the tree and stores the result. This is the
one place where a tree is walked.

An example
----------

.. aether-example:: tests/test_ExprArithmetic.cpp:31-41

.. code-block:: cpp

   TEST_F(ExprArithmeticTest, SumAddsComponentwise)
   {
       Vec3d a, b;
       for (std::size_t i = 0; i < 3; ++i) {
           a(i) = static_cast<double>(i) + 1.0;
           b(i) = static_cast<double>(i) * 2.0 - 3.0;
       }
       Vec3d c = a + b;
       for (std::size_t i = 0; i < 3; ++i)
           EXPECT_DOUBLE_EQ(c(i), a(i) + b(i));
   }

.. aether-example-end::

``Vec3d c = a + b;`` is the line that runs the addition, component by
component. :doc:`vector_matrix_cookbook` uses the same mechanism for cross
products, dot products and matrix algebra.

Long folds in a kernel
----------------------

The reductions and products above unroll every element. That is fast for
short vectors. On a long fold inside a kernel it keeps many values live. On
sm_61, a ``dot`` over 144 elements takes 32 registers, and ``y[i] = M * v``
with a 16 by 144 ``M`` spills to memory.

``aether/expr/Rt.h`` adds loop forms in the namespace ``aether::rt``. They
read each element when it is needed. On the same shapes they take 17 and 21
registers, with no spill.

.. code-block:: cpp

   const double d = aether::rt::dot(a[i], b[i]);  // same bits as a[i].get().dot(b[i].get())
   aether::rt::matVec(y[i], M[i], v[i]);          // same bits as y[i] = M * v

The set is ``dot``, ``sum``, ``squaredNorm``, ``norm``, ``rNorm``,
``rSquaredNorm``, ``cubedNorm``, ``rCubedNorm``, ``maxNorm``, ``isFinite``,
``matDot``, and ``matVec`` and ``matMat`` with ``Add`` and ``Sub`` forms. The
full list is in :doc:`api/api_expr`.

Each one returns the same bits as its static form, with the same order of
operations. Pass the per-sample proxies ``view[i]``. An ``Item`` also works,
but on the device an ``Item`` that is indexed at run time lives in local
memory. The outputs must not alias the operands. Whether a multiply and an add
fuse into one instruction is left to the compiler flags, so when you compare
on the host, build with ``-ffp-contract=off``.

``eval/Runtime.h`` is a different tool: an evaluator over whole arrays whose
shapes are known only at run time.
