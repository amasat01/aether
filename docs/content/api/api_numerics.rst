Numerics
===========================

Device-legal scalar math, the working-type indirection expression trees
compute through, and the two modules built on top of it: banded emulated
double precision (for FP64-less GPUs) and compensated/atomic accumulation.

Namespace ``aether::math``
------------------------------

The device-legal scalar dispatch facade — the SAME call spelling works
over a native ``float``/``double`` and, where certified, a banded operand
(see :doc:`../banded_emulated_real`). The functions declared by an
``AETHER_MATH_*`` macro (``sin``, ``cos``, ``rsqrt``, ``exp`` and the rest,
each with a banded overload) are in the reference index, each with its own
summary; they are not repeated here. The set of functions, the host vector
route and the accuracy rules are on :doc:`../numerics_contract`. ``fma`` and
the banded-constrained ``sincos`` overload are part of this facade too, but
their declarations carry a trailing C++20 ``requires``-clause that Doxygen up
to 1.9.1 cannot parse into a clean signature — a documented upstream
limitation (``docs/doxygen_allowlist.txt``), not a gap in their own
docstrings.

.. doxygenfunction:: aether::math::sign
   :project: aether

.. doxygenfunction:: aether::math::isfinite
   :project: aether

.. doxygenfunction:: aether::math::isnan
   :project: aether

.. doxygenfunction:: aether::math::isinf
   :project: aether

.. doxygenfunction:: aether::math::clip
   :project: aether

.. doxygenfunction:: aether::math::remainder
   :project: aether

.. doxygenfunction:: aether::math::maximum
   :project: aether

.. doxygenfunction:: aether::math::minimum
   :project: aether

``aether::WorkingType``
--------------------------

.. doxygenstruct:: aether::WorkingType
   :project: aether
   :members:

Banded emulated real (``aether/banded/banded.h``)
-----------------------------------------------------

Not included from the ``aether/aether.h`` umbrella — see
:doc:`../banded_emulated_real` for why and for the three types' roles.

.. doxygenstruct:: aether::banded::Band
   :project: aether
   :members:

.. doxygenstruct:: aether::banded::BandCell8
   :project: aether
   :members:

.. doxygenstruct:: aether::banded::BandedReal
   :project: aether
   :members: fromDouble, toDouble, toBits, cell, band, fromCell, fromBits, fromBand, operator==, operator!=, operator<, operator>, operator<=, operator>=

Namespace ``aether::accum``
-------------------------------

Compensated-sum and atomic accumulation policies for reductions.

.. doxygennamespace:: aether::accum
   :project: aether
   :members:
