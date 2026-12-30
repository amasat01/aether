Concepts
========

The ideas behind aether, one question per page. New words are in the :doc:`glossary`.

Arrays and memory
-----------------

:doc:`Views and items <views_and_items>`
   What a ``View`` is, and why an ``Item`` lives in registers.
:doc:`Expression templates <expression_templates>`
   Why ``a + b*s`` does not allocate.
:doc:`Memory ownership <memory_ownership>`
   Who owns a buffer, on the host or the device, and how to copy it.

Running on both machines
------------------------

:doc:`Host and device <host_vs_device>`
   What ``AETHER_DEVICEHOST()`` means, and when you need a kernel entry point.
:doc:`CPU SIMD <cpu_simd>`
   How aether uses the CPU's vector units, with no GPU involved.
:doc:`Residency on several devices <multi_device_residency>`
   Keep a replica per GPU, or split the data across several.

Numerics and precision
----------------------

:doc:`Numerics contract <numerics_contract>`
   The rules every target computes against.
:doc:`Accumulation <accumulation>`
   Adding many producers' contributions into one per-sample slot without a data race.
:doc:`Banded emulated real <banded_emulated_real>`
   ``BandedReal``: double precision from three ``float`` limbs, and when to use it.

Large matrices
--------------

:doc:`Team linear algebra <linalg_team>`
   LU, Cholesky, eigenvalues, QR and ordered block sums by a team of threads on one matrix, up to 4096 by 4096.

Transforms and geometry
-----------------------

:doc:`FFT and ray geometry <fft_and_geometry>`
   Batched Fourier transforms on the host, and ray intersection with a triangle, a box or a sphere.

Other languages and libraries
-----------------------------

:doc:`The plain C arm <c_core>`
   Standalone C99 functions that reproduce aether's arithmetic bit for bit.
:doc:`Interoperability <interop>`
   How a tensor from another library becomes an aether ``View`` without a copy.

.. toctree::
   :maxdepth: 1
   :hidden:

   views_and_items
   expression_templates
   memory_ownership
   host_vs_device
   cpu_simd
   multi_device_residency
   numerics_contract
   accumulation
   banded_emulated_real
   linalg_team
   fft_and_geometry
   c_core
   interop
