Banded/emulated real arithmetic
==================================

What is ``BandedReal``, and when do I need it instead of native FP64?

``aether::banded::BandedReal`` is an emulated double-precision value — 53
certified significand bits assembled from three ordinary ``float`` limbs
instead of one hardware ``double`` — for target hardware that has no FP64
units at all, or only a crippled one; you build one explicitly from a
``double``, compute with it through a certified operator set, and read a
``double`` back out explicitly, never through an implicit conversion.

Why this module exists
--------------------------

Some GPUs this library targets have no FP64 hardware, or run it at a
steep fraction of the FP32 rate. ``aether::banded::Band`` delivers
double-class accuracy out of FP32 arithmetic and a handful of integer
operations, so a kernel that needs it can have it on hardware that cannot
spell ``double`` quickly. That is a portability statement, not a
performance one — this page makes no speed claim (nothing certifies a
number for the banded path yet, so none is quoted here).

Three types, three jobs
----------------------------

- ``aether::banded::Band`` (``aether/banded/Band.h``) — the WORKING
  carrier: three bare ``float`` limbs (``hi``, ``lo``, ``tail``), no
  memory form, ``certifiedBits == 53``. Every chain computation happens
  here.
- ``aether::banded::BandCell8`` (``aether/banded/BandCell8.h``) — the CODEC
  WORD: one 64-bit value, whose equality is a bitwise compare (right for
  "is this still the fill value", wrong for arithmetic).
- ``aether::banded::BandedReal`` (``aether/banded/BandedReal.h``) — the
  STORAGE value type: an 8-byte codec word with NUMERIC equality and
  ordering, an explicit ``double`` egress, and a ``std::numeric_limits``
  specialization. It carries no member arithmetic at all and no implicit
  ``operator double()`` — every namespace-scope operator (``+``, ``-``,
  ``*``, ``/``) returns the working ``Band`` rather than another
  ``BandedReal``, so a chain such as ``BandedReal e = (a - b) * c / d;``
  packs exactly ONCE, at the final assignment, never in between.

None of the three is reachable through the main ``aether/aether.h``
umbrella — the codec and carrier are a few thousand lines a translation
unit computing ``sin(double)`` has no use for. Include
``aether/banded/banded.h`` explicitly when you need the types.

The working-carrier trait
------------------------------

``aether::WorkingType<T>`` (``aether/dtype/WorkingType.h``) is the general
mechanism :doc:`expression_templates` mentioned in passing: the map from a
STORAGE scalar to the scalar an expression actually computes in. For
``float``/``double`` the map is the identity and costs nothing.
``BandedReal`` is the one storage type in this library where it is not:
``aether::working_type_t<BandedReal>`` is ``Band``, so an expression tree
over ``BandedReal`` operands computes entirely in the unpacked working
carrier and encodes back to the 8-byte codec word exactly once, at the
assignment terminal — never once per node in the middle of a chain.

Certified operations
--------------------------

The arithmetic core is the operator set of ``BandedReal`` and ``Band``:
``+``, ``-``, ``*``, ``/`` and unary negate. Every function below is called
through ``aether::math``, with the same spelling used for a native
``float``/``double``, and takes a ``Band`` or a ``BandedReal`` operand:

- sign and order, exact: ``abs``, ``copysign``, ``fmax``, ``fmin``, ``min``,
  ``fdim``;
- rounding: ``floor``, ``ceil``, ``trunc``, ``round``, ``fmod``;
- exponential and logarithm: ``exp``, ``exp2``, ``expm1``, ``log``, ``log2``,
  ``log10``, ``log1p``, ``pow`` (built as ``exp(y * log x)``);
- roots: ``sqrt``, ``rsqrt``, ``rsqrtCube``, ``cbrt``, ``hypot``;
- trigonometric: ``sin``, ``cos``, ``tan``, ``asin``, ``acos``, ``atan``,
  ``atan2``, and ``sincos``;
- hyperbolic: ``sinh``, ``cosh``, ``tanh``, ``asinh``, ``acosh``, ``atanh``;
- ``fma``.

Each one is certified over its own domain.

A runnable example
-------------------

Two stored values, the arithmetic core, and the sign and order functions of
the facade, with a ``double`` read back out at the end:

.. code-block:: cpp

   #include <aether/aether.h>
   #include <aether/banded/banded.h>

   using aether::banded::BandedReal;

   int main() {
       const BandedReal a = BandedReal::fromDouble(1.0);
       const BandedReal b = BandedReal::fromDouble(-3.0);
       const BandedReal c = BandedReal::fromDouble(0.7);
       const BandedReal d = BandedReal::fromDouble(1.9);

       BandedReal chain = (a - b) * c / d;   // packs once, at the assignment
       BandedReal facade = aether::math::copysign(
           aether::math::fmax(aether::math::abs(a), aether::math::abs(b)), b);
       return (chain.toDouble() > 1.4 && facade.toDouble() == -3.0) ? 0 : 1;
   }

Everyday code starts from a plain ``double``, as here; see the umbrella
header's own worked example (``aether/banded/banded.h``) for the same path
in the header.

Worked example
--------------

A runnable notebook computes ``1/3`` with ``BandedReal``, compares to native
``double``, and visualizes the limb representation:
:doc:`examples/banded_emulated_double`.
