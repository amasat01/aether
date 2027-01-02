FFT and ray geometry
====================

How do I take a Fourier transform of a batch of arrays on the host, and how
do I intersect a ray with a triangle, a box or a sphere?

The transforms are in ``aether/fft/Fft.h``, which the umbrella header does not include, so
include it yourself. The ray primitives are in ``aether/geometry/Ray.h``, which
``aether/aether.h`` includes. Both work on ``float`` or ``double``.

Fast Fourier transforms
-----------------------

``aether::fft`` runs batched transforms on the host over interleaved
(real, imaginary) pairs. There is no complex type: complex data is a plain
``float`` or ``double`` array whose last axis has extent 2, which is the layout
of ``std::complex<T>``. Arrays are dense and row-major, and ``shape`` counts
complex elements and never includes the trailing 2.

Three entry points cover the cases:

- ``aether::fft::c2c`` is complex to complex, forward or inverse, over the
  axes you name. It may run in place.
- ``aether::fft::r2c`` takes real input to complex output. The last of the
  axes you name is halved: the output has ``n / 2 + 1`` pairs along it.
- ``aether::fft::c2r`` is the inverse of ``r2c``. It leaves its input
  unchanged.

The ``Norm`` argument follows NumPy's ``norm``: ``Backward`` (the default)
leaves the forward transform unscaled and scales the inverse by ``1/n``,
``Forward`` does the opposite, and ``Ortho`` scales both by ``1/sqrt(n)``.

The header owns no threads. The last argument of each entry is the loop that
runs the independent lines of the transform: a callable taking a count and a
chunk body, which must call the body once for every index in ``[0, count)``.
The default, ``SerialLoop``, runs them in order on the calling thread. The
split into chunks depends only on the shape, so the result is bit-identical
for every loop. A bad axis list or a mismatched extent throws
``aether::Error``.

Ray geometry
------------

``aether::geometry::rayTriangle``, ``rayAabb`` and ``raySphere`` intersect one
ray with one primitive, and each returns a ``Vec4`` of four values:

================  =====================================================
Function          Result ``[v0, v1, v2, v3]``
================  =====================================================
``rayTriangle``   ``[hit, t, u, v]``: ``t`` along the ray, ``(u, v)`` the
                  barycentric weights of the second and third vertex
``rayAabb``       ``[hit, t_enter, t_exit, 0]``
``raySphere``     ``[hit, t0, t1, 0]``, the two roots in ascending order
================  =====================================================

``hit`` is 1 or 0. The other values are the computed ones also on a miss, so a
caller can select between candidates by ``hit``. A degenerate input (a ray
parallel to the triangle, a zero direction, a negative discriminant, a NaN)
gives finite values, never an infinity, so a derivative taken through these
formulas cannot meet ``0 * inf``. Operands are length-3 pointers or per-sample
operands such as ``view[i]`` and ``Item``.

A runnable example
------------------

The transform of an impulse is flat, and a ray along ``+z`` meets a unit sphere
at distance 5 in two places, 4 and 6:

.. code-block:: cpp

   #include <aether/fft/Fft.h>
   #include <aether/geometry/Ray.h>

   #include <cstddef>
   #include <cstdio>
   #include <vector>

   int main() {
       // A length-4 transform of an impulse: every output is 1 + 0i.
       const std::size_t shape[] = {4};
       const std::size_t axes[] = {0};
       std::vector<double> in(8, 0.0), out(8);   // (re, im) pairs
       in[0] = 1.0;
       aether::fft::c2c<double>(in.data(), out.data(), shape, axes, /*forward=*/true);
       std::printf("fft: %g %g %g %g\n", out[0], out[2], out[4], out[6]);

       // A ray along +z from the origin against a unit sphere centred at (0, 0, 5).
       const double origin[3] = {0, 0, 0}, dir[3] = {0, 0, 1}, centre[3] = {0, 0, 5};
       auto hit = aether::geometry::raySphere(origin, dir, centre, 1.0, 100.0);
       std::printf("sphere: hit=%g t0=%g t1=%g\n", hit.v[0], hit.v[1], hit.v[2]);
       return 0;
   }

It prints::

   fft: 1 1 1 1
   sphere: hit=1 t0=4 t1=6

The full list of names is in :doc:`api/api_algorithms`.
