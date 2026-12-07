Plain-C reference core
======================

Can I get aether's arithmetic as standalone C that gives the same bits?

Yes: the committed corpus under ``tests/c_core/`` is C99 that reproduces, bit for bit, what aether's expression
templates evaluate on the host. It needs no aether header and no C++ compiler.

What it holds
-------------

Each function is a ``static inline`` C99 function over small value structs.
The corpus covers vectors (``vec_dot``, ``vec_norm``, ``vec_sum``,
``vec_cross``, the componentwise operators and math functions), matrices
(their elementwise mirrors plus ``mat_mv``, ``mat_mm``, ``mat_transpose`` and
``vec_outer``), quaternions (``quat_mul``, ``quat_conj``, ``quat_recip``,
``quat_rotate`` and the pure/vec3 conversions) and four scalar formulas
(``rsqrt``, ``sign``, ``clip``, ``remainder``). Every kind exists at both
real widths, ``f64`` (``double``) and ``f32`` (``float``); ``f32`` text uses
the ``f``-suffixed libm and never promotes to ``double``. The format version tag is ``aether-c/1``.

The contract
------------

The functions follow the evaluation order in the
:doc:`numerics_contract`: right-nested folds with no zero seed, division by
one reciprocal, ``neg`` as ``x * -1``, ``norm`` as ``sqrt`` of the sum of
squares, no promotion. The page also holds the table of arithmetic
and the exact extent of the bit guarantee.

Build conditions
~~~~~~~~~~~~~~~~

The bit-identity holds under two conditions: compile the C translation unit
with ``-ffp-contract=off``, and compare against the templates' default
``std::`` host route (no ``AETHER_HOST_VECTOR_MATH``, no fast-math). The
sign of a zero from ``min`` or ``max`` of ``+0`` and ``-0`` is the one
exception. The reasons are in :doc:`numerics_contract`.

How it is pinned
----------------

Two checks keep the corpus and the templates from drifting apart:

* The ``CCore`` gtest suite (``tests/test_CCore.cpp`` and ``.cu``) compiles
  the corpus header and asserts that every generated function is
  ``memcmp``-equal to the corresponding template expression.
* ``tests/c_core/check_c99.sh`` compiles the corpus under a strict C99
  gate: the umbrella header, and every part on its own.

The corpus is committed as one small header per width and shape (``corpus/f64/vec3.h``, ``corpus/f32/mat2x3.h``, ...),
with an umbrella ``aether_c_corpus.h`` that includes them all. CI runs the C99 check before building; the ``CCore``
suite runs in CI's normal build-and-test job.
