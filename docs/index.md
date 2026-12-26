```{raw} html
<div class="raptor-hero">
  <img class="raptor-reveal dark-light" src="_static/brand/wide_family_aether.svg" alt="aether">
</div>
```

# aether

**One array, two machines.** aether is a header-only C++23 library for arrays
and the arithmetic on them. You write a kernel once. It compiles for OpenMP
threads on the CPU or for CUDA threads on a GPU. An expression such as
`a + b*s` becomes one loop, with no temporary array.

You use aether if you write C++ and want that. You do not need Python for it.
Python users meet the same ideas through hawk, which is the front end of the
family. eagle builds on aether to run whole batches of kernels, and aether is
also where the family's arithmetic rules are stated (see
{doc}`content/numerics_contract`).

```{raw} html
:file: _static/ecosystem/ecosystem_cards_aether.html
```

## 30 seconds

```cpp
#include <aether/aether.h>

aether::Array<double, 3> arr(10);   // 10 samples, 3 components each
auto v = arr.hostView();            // a View: a typed window over arr's own memory
v(0, 0) = 1.0;                      // (component, sample)
// arr.samples() == 10, arr.size() == 30
```

Header-only means that you link no aether library. You do give the build two
small headers that it is configured with, and the installed package carries
them. {doc}`content/installation` has the steps and {doc}`content/quickstart`
reads and writes a whole array.

## One source, two machines

The same function runs on both sides when you mark it
`AETHER_DEVICEHOST()`. The build mode decides what exists. In
`AETHER_CPP_MODE` there is no GPU, everything runs on the CPU, and every
example on this site runs there. In the default mode a CUDA backend exists as
well. {doc}`content/host_vs_device` explains the marks, and
{doc}`content/memory_ownership` explains where the bytes live.

## What aether does and does not know

aether knows arrays, expressions, reductions and small dense linear algebra.
It does not know orbits, grids, epidemics or circuits. No function in it is
there for one field. When a field needs more, aether gets a primitive that is
right for every input of its kind, never a special case for that field. That
keeps the library small, and a fix made for one field helps all of them.

Mathematics earns a place where it exposes structure, improves conditioning or
gives a guarantee. A solve returns an `info` status next to its answer, so a
singular matrix is reported and not silently wrong
({doc}`content/numerics_contract`). A long sum can be compensated, so its
rounding error stays small ({doc}`content/accumulation`).

## What is in the folders

Every folder of `aether/` holds one idea. Names that matter to you are in
`aether::`; nested namespaces are named where they exist.

| Folder | What it holds |
|---|---|
| `aether.h`, `device.h` | the umbrella header, and its device-safe half ({doc}`content/host_vs_device`) |
| `macros.h` | the `AETHER_*` qualifier macros |
| `dtype/`, `device/`, `err/` | element types and DLPack types, the `Device` value, `Error` |
| `chunk/`, `array/` | one allocation on one device, and the owning `Array` ({doc}`content/memory_ownership`) |
| `layout/`, `index/`, `view/` | shapes and layouts, sample indices, `View` and `Item` ({doc}`content/views_and_items`) |
| `expr/` | the expression base, the operator nodes, the reductions, the rolled loops `aether::rt` ({doc}`content/expression_templates`) |
| `eval/` | the evaluator for shapes known only at run time |
| `math/` | scalar math that is legal on both sides, and the host vector math |
| `accum/` | accumulation planes, append counters, keyed sums, atomics, contracts ({doc}`content/accumulation`) |
| `backend/cpu/` | the SIMD packet and its loop drivers ({doc}`content/cpu_simd`) |
| `backend/cuda/` | launch helpers and the register-resident `DeviceBundle` |
| `residency/` | replicas, partitions, peer routes, transports ({doc}`content/multi_device_residency`) |
| `linalg/` | small matrices per sample, and the team forms for large ones ({doc}`content/linalg_team`) |
| `random/` | counter-based random numbers, identical on both sides |
| `fft/`, `geometry/` | fast Fourier transforms on the host, and ray intersection primitives |
| `integer/` | integer arithmetic with a defined result for every operand |
| `group/` | groups of lanes with a place, a barrier and shared scratch |
| `interop/` | DLPack exchange with other libraries ({doc}`content/interop`) |
| `banded/` | the emulated 53-bit real, opt-in |
| `raise/` | kernel-body forms (a sum or a scatter over all samples) that a native build refuses and a recording build records |

## What each tool can do

```{image} _static/capmap.svg
:alt: Capability map, one row per block of work, a CPU and a GPU square per tool, filled where the tool documents a way to do it.
:width: 100%
:class: only-light
```

```{image} _static/capmap-dark.svg
:alt: ""
:width: 100%
:class: only-dark
```

Squares are filled where a tool's own documentation shows a designed way to do the work. How the tools compare on speed and
fit is on the [family site](https://amasat01.github.io/learn/where-raptor-fits.html).

## Where to go

::::{grid} 2
:gutter: 3

:::{grid-item-card} Start here
:link: content/tutorials/01_one_array_two_machines
:link-type: doc
Build an array, read it through a view, and move it to the device and back.
:::

:::{grid-item-card} Tutorials
:link: content/tutorials
:link-type: doc
Arrays and views, expressions, device math, your own function.
:::

:::{grid-item-card} How-to guides
:link: content/examples
:link-type: doc
Quaternions, random numbers, the vector and matrix cookbook, banded double
precision.
:::

:::{grid-item-card} Reference
:link: content/api/api_reference
:link-type: doc
Every documented C++ class, function and macro.
:::
::::

The rest of the family is at the [RAPTOR front page](https://amasat01.github.io/).

```{toctree}
:maxdepth: 1
:caption: Start here
:hidden:

content/installation
content/quickstart
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

content/tutorials
```

```{toctree}
:maxdepth: 1
:caption: How-to guides
:hidden:

content/examples
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

content/concepts
```

```{toctree}
:maxdepth: 1
:caption: Reference
:hidden:

content/api/api_reference
content/glossary
```

```{toctree}
:maxdepth: 1
:caption: Contributing
:hidden:

content/contributing
```
