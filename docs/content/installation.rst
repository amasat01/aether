Installation
=============

aether is a header-only C++23 library: using it from C++ is a CMake
``find_package(aether CONFIG REQUIRED)`` against an installed tree, not a
package manager step. Python users use hawk; the headers ship inside the backend libraries.

Requirements
------------

- CMake >= 3.20 and a C++23 compiler. CI builds and tests with GCC 12, 13 and 14 (CMake itself enforces no minimum).
- CUDA mode additionally needs CUDA 12.6 or newer (this repository's CI has no CUDA leg; eagle and hawk exercise the CUDA builds); nvcc accepts only host
  compilers up to a ceiling that depends on the toolkit release (see NVIDIA's host-compiler table), so point it at
  one with ``-DCMAKE_CUDA_HOST_COMPILER=<g++-13>`` if your default
  compiler is newer.
- OpenMP: the installed package asks for it (``find_dependency(OpenMP)``), so the compiler needs an OpenMP runtime
  (GCC has one; Apple clang needs ``libomp`` and ``-DOpenMP_ROOT=<its prefix>``).
- A GPU is OPTIONAL: build with ``AETHER_CPP_MODE=ON`` and the whole
  library — including every example on this site — runs on the CPU alone
  through its OpenMP backend.

From source (C++)
------------------

``PREFIX`` below is the install directory (inside a conda environment,
use ``${CONDA_PREFIX}``). Two inputs are required, and configuring stops
without either: ``AETHER_FACTS_DIR``, the folder with the generated
``raptor_facts.h`` (this repository keeps the ones its tests run under in
``tests/facts/cpu`` and ``tests/facts/cuda``), and ``AETHER_INTEGERS_DIR``,
the folder with ``raptor_integers.h`` (``rs/core/include`` of the raptor
checkout). The install carries both headers in its ``include`` folder.

.. code-block:: bash

   # CUDA mode
   cmake -DCMAKE_PREFIX_PATH=${PREFIX} -DAETHER_FACTS_DIR=$PWD/tests/facts/cuda \
         -DAETHER_INTEGERS_DIR=<raptor>/rs/core/include -DAETHER_BUILD_TESTS=ON -B build .
   # CPU-only mode (no CUDA toolchain needed)
   cmake -DCMAKE_PREFIX_PATH=${PREFIX} -DAETHER_FACTS_DIR=$PWD/tests/facts/cpu \
         -DAETHER_INTEGERS_DIR=<raptor>/rs/core/include -DAETHER_CPP_MODE=ON -DAETHER_BUILD_TESTS=ON -B build .

   cmake --build build
   cmake --install build --prefix ${PREFIX}

A consuming project then links against the installed package:

.. code-block:: cmake

   find_package(aether CONFIG REQUIRED)
   target_link_libraries(your_target PRIVATE aether::aether)

CUDA architectures
------------------

``AETHER_CUDA_ARCHS`` picks the architectures when ``CMAKE_CUDA_ARCHITECTURES``
is not given:

- ``native`` (the default): the GPUs in this machine only, the fastest build.
  With no GPU it builds PTX for the oldest architecture the ``nvcc`` in use
  compiles (at least ``sm_60``), which the driver compiles for any newer GPU
  at load.
- ``all``: every architecture from Pascal to Blackwell that the ``nvcc`` in
  use still compiles (CUDA 13 drops the ones below Turing).
- one architecture or a list, such as ``86`` or ``"75;86"``: exactly those.

.. code-block:: bash

   cmake -DAETHER_CUDA_ARCHS=all -B build .
   cmake -DAETHER_CUDA_ARCHS="80;90" -B build .

``CMAKE_CUDA_ARCHITECTURES``, when given, still wins.

Verify
------

Build with ``AETHER_BUILD_TESTS=ON`` (either mode above), then run the
test-integrity gate directly — never the test binary bare, see
``tests/check_gate.sh``'s own header comment:

.. code-block:: bash

   tests/check_gate.sh cpp build/tests/aether_tests   # or: cuda
