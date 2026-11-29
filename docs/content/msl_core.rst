Metal (MSL) core
================

Can I get aether's arithmetic inside a Metal kernel?

Yes: ``aether_dsc.msl_core`` generates the same functions as the
:doc:`c_core`, spelled as Metal Shading Language (MSL 4.0). A consumer such as
hawk requests the functions it needs and pastes the generated text into the
kernel source it hands to Metal.

Why a separate renderer
-----------------------

MSL is a C++17 dialect, not C, and it cannot compile aether's own headers: it
has no inheritance, no concepts, no ``double`` and no standard library
headers, and every pointer must name its address space. So Metal gets neither
aether's templates nor the C texts. It gets its own spelling of the same
rules: what each kind computes lives in ``aether_dsc._numerics``, and
``c_core`` and ``msl_core`` only spell it. The two cores therefore compute the
same expression trees, by construction.

What it generates
-----------------

Everything lives in ``namespace aether::msl``:

* ``struct vec3 { float v[3]; };`` and ``struct mat2x3 { float m[2][3]; };``,
  one per shape used;
* one ``inline`` function per request, named by its *stem*. The C core's
  ``aether_c_f32_vec3_dot`` is ``aether::msl::vec3_dot``, and
  ``aether_c_f32_mat2x3_mm_mat3x2`` is ``aether::msl::mat2x3_mm_mat3x2``.

Arguments and results are values, so no address space is ever named. There is
one width, ``float``. Each struct and function sits in its own include guard,
and each function's first line inside it is a ``// aether-msl:`` comment
carrying the format version tag ``aether-msl/1`` (``msl_core.MSL_VERSION``).

.. code-block:: python

   from aether_dsc import msl_core as M

   f = M.function("vec_dot", shape=(3,))
   source = M.emit([f.name]) + my_kernel_source

The prelude carries the contract
--------------------------------

``emit`` starts with a prelude that pins, in the source itself, the two
compiler settings the bits depend on:

* ``#pragma METAL fp math_mode(safe)``. Metal's default is fast math, which
  may reassociate the right-nested folds; safe math keeps each operation as
  written.
* ``#pragma clang fp contract(off)``. Even in safe math, ``a*b + c`` compiles
  to a fusable multiply-add, and a fused result breaks bit identity. The order
  matters: ``math_mode(safe)`` resets contraction, so it comes first.

Metal's runtime compiler (``MTL::Device::newLibrary``) has no flag for
contraction, and a caller who forgets ``MTL::MathModeSafe`` would silently
get different bits, so neither setting is left to the compile options. That is
also why the output is pasted into the kernel source and never
``#include``\ d: the runtime compiler has no user include paths (system
headers such as ``<metal_stdlib>`` resolve, a file of ours does not), and the
pragmas must be in the same translation unit as the kernel. The ``<metal_stdlib>``
include, every struct and every function carries its own include guard, so
several ``emit`` results can be pasted into one source. The two pragmas are
deliberately outside any guard: every paste re-pins them. The core functions
need no compile flags on Metal; a GCC host build gets neither pragma and needs
``-ffp-contract=off``.

The pragmas keep the core functions' own bodies strict, and that is all they
are relied on for. They do not keep the code the caller writes after the paste
strict when the kernel compiles with Metal's default fast math. Measured on an
M5 Pro (offline compiler and ``newLibrary``): a negation in the kernel body
keeps its ``fast`` flags, and ``-(x * 0.0f)`` folds to the constant ``+0.0``,
where IEEE gives NaN for an infinite ``x`` and ``-0.0`` for a positive one.
A kernel whose own arithmetic must be exact compiles with fast math off:
``MTL::CompileOptions::setFastMathEnabled(false)`` (or ``MTL::MathModeSafe``)
at runtime, ``-fno-fast-math`` offline. eagle's Metal backend compiles every
library that way. A kernel that wants Metal's fast math for its own
arithmetic, and the core's strict bits, compiles with the default options and
may restore fast math explicitly with ``#pragma METAL fp math_mode(fast)`` and
``#pragma clang fp contract(on)`` after the pasted text; the core functions
already defined keep their strict bits (checked in IR: the caller's
arithmetic carries fast-math flags and fused multiply-adds, the core
functions' bodies do not). A later ``emit`` pasted after such a restore turns
strict math back on for the functions it adds.

One thing the source cannot pin: without ``-fno-fast-math`` (or
``MTL::MathModeSafe`` at runtime) the compiler still marks the
``metal::precise`` library calls ``fast`` in its IR, whatever the pragma
says. Measured on an M5 Pro, that changes no bits: ``precise::`` names the
exact intrinsic, and every function gives the same result with and without
the option. Setting the option anyway costs nothing, and the harness runs
without it so that the source alone is what gets checked.

Math functions are written ``libm::sqrt``. The prelude points ``libm`` at
``metal::precise`` when compiled as MSL. Anywhere else (``__METAL_VERSION__``
undefined) it points at ``std``, which exists only so the output can be
compiled on the CPU and checked against ``c_core`` bit for bit.

Known differences on Apple GPUs
-------------------------------

On the CPU, the generated MSL gives the C core's bits for every function. On
an Apple GPU (measured on an M5 Pro, macOS 27) the arithmetic is IEEE single
precision with subnormals flushed, which the C core does not do:

* **Subnormal inputs read as zero, and subnormal results become zero,**
  including intermediates the caller never sees. ``x / s`` computes
  ``r = 1/s`` first, so for ``|s|`` near ``FLT_MAX``, ``r`` flushes to zero
  and ``inf / s`` gives NaN instead of inf. ``pow`` zeroes a subnormal
  exponent too (``pow(NaN, denorm_min)`` is 1), and ``fmod`` of two
  subnormals is ``fmod(0, 0)``, so ``remainder`` gives NaN where the C core
  gives ``+0``. Every such result equals the C core run with flush-to-zero,
  on the inputs as given or with their subnormals zeroed.
* **min and max.** ``min``/``max`` of ``+0`` and ``-0`` may return the other
  zero (the C core's documented exception, too). With a subnormal operand they
  compare it as zero but return its bits: ``min(+0, denorm_min)`` is
  ``denorm_min``.
* **atan(-0) is +0.**
* **Transcendentals** (``exp``, ``log``, ``sin``, ``cos``, ``tan``, ``tanh``,
  ``asin``, ``acos``, ``atan``, ``pow``) use ``metal::precise``. On the
  inputs measured so far they are within 1 ulp of the host libm, and within 4
  ulp for a few arguments of ``tan``, ``cos``, ``log`` and ``sin``. That is a
  measurement over a small set of arguments, not a guarantee.

With normal-range inputs and intermediates, the arithmetic functions (those
calling no transcendental) match the C core bit for bit.

How it is checked
-----------------

``tests/msl_core/run.sh`` runs every f32 function of the C corpus three
ways: the C core, the MSL output compiled on the host, and the MSL output on
the GPU, compiled at runtime and, when Xcode's Metal compiler is installed,
offline.

* The host build must give the C core's bits on every row: both sides call
  the same libm, so a difference is a spelling bug.
* The runtime and offline GPU builds must give each other's bits.
* Every function that calls no transcendental must meet the contract above on
  every row: the C core's bits, or the C core's under flush-to-zero, or (only
  for functions calling ``fmin``/``fmax``/``fmod``) a zero of the other sign
  or, given a subnormal input, one of the inputs, a zero or NaN.
* The transcendentals are reported as a ulp histogram, not gated.

The report sorts every differing row by its cause, so a new kind of
difference shows up as a violation naming the function, its inputs and the
component. The classifier itself is pinned by ``msl_core_check --self-test``
on hand-built rows, which ``run.sh`` runs before the GPU.
