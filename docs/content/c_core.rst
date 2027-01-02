The plain C arm
===============

Can I get aether's arithmetic as plain C that gives the same bits?

Yes. The committed corpus in ``tests/c_core/`` is C99 that gives, bit for bit,
the results of aether's expression templates on the host. It needs no aether
header and no C++ compiler. It needs ``<math.h>``, and nothing else.

What it holds
-------------

Each function is a ``static inline`` C99 function over small value structs. A
name is ``aether_c_<width>_<shape>_<operation>``, for example
``aether_c_f64_vec3_dot``. The corpus has:

- vectors of 1, 2, 3, 4 and 6 components: ``dot``, ``norm``, ``sum``,
  ``cross``, ``outer``, and the componentwise operators and math functions;
- matrices of shape 2x2, 3x3, 4x4, 2x3 and 3x2: the same componentwise forms,
  plus ``mv``, ``mm`` and ``transpose``;
- quaternions: ``mul``, ``conj``, ``recip``, ``rotate``, ``as_pure`` and
  ``as_vec3``;
- rays: ``ray_tri``, ``ray_aabb`` and ``ray_sphere``;
- four scalar formulas: ``rsqrt``, ``sign``, ``clip`` and ``remainder``.

Every part exists in two widths, ``f64`` for ``double`` and ``f32`` for
``float``. The ``f32`` text uses the ``f``-suffixed math functions and never
promotes to ``double``. The format tag is ``aether-c/1``.

The files are one small header per width and shape, such as
``corpus/f64/vec3.h`` and ``corpus/f32/mat2x3.h``. The umbrella
``aether_c_corpus.h`` includes all of them.

The rules it follows
--------------------

The functions follow the order of operations of :doc:`numerics_contract`:
right-nested folds with no zero seed, division by one reciprocal, ``neg`` as
``x * -1``, ``norm`` as the square root of the sum of squares, and no
promotion. That page also states the exact extent of the bit guarantee.

Two conditions apply. Compile the C file with ``-ffp-contract=off``, and
compare against the templates' default host route, which is the C++ standard
library, with neither ``AETHER_HOST_VECTOR_MATH`` nor fast-math. The sign of a
zero from ``min`` or ``max`` of ``+0`` and ``-0`` is the one exception.
:doc:`numerics_contract` gives the reasons.

How it is kept true
-------------------

Two checks stop the corpus and the templates from drifting apart.

- The ``CCore`` tests (``tests/test_CCore.cpp`` and ``tests/test_CCore.cu``)
  include the corpus and check that every function gives results that are
  ``memcmp``-equal to the template expression it mirrors.
- ``tests/c_core/check_c99.sh`` compiles the umbrella header, and then every
  part alone, with ``-std=c99 -pedantic`` and warnings as errors.
