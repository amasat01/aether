<p align="center">
  <img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/brand/glyph_aether.svg" alt="" height="56">
</p>
<h1 align="center">aether</h1>
<p align="center">Header-only C++ numerics core. Part of the RAPTOR family.</p>

<h3 align="center">aether: one array, two machines</h3>
<p align="center">A header-only C++23 numerics core. Write the arithmetic once; it compiles for CUDA threads or for
CPU threads (OpenMP), and <code>a + b + c</code> becomes one loop with no temporary arrays.</p>

<p align="center">
  <a href="https://github.com/amasat01/aether/actions/workflows/ci.yml"><img src="https://github.com/amasat01/aether/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://amasat01.github.io/aether/"><img src="https://github.com/amasat01/aether/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/amasat01/aether/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.23250238"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.23250238.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://amasat01.github.io/"><b>The RAPTOR family</b></a><br>
  <a href="https://amasat01.github.io/hawk/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_hawk_aether_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_hawk_aether_light.svg" alt="hawk" width="430"></picture></a>
  <a href="https://amasat01.github.io/aerie/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_aerie_aether_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_aerie_aether_light.svg" alt="aerie" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/eagle/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_eagle_aether_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_eagle_aether_light.svg" alt="eagle" width="430"></picture></a>
  <a href="https://amasat01.github.io/aether/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_aether_aether_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_aether_aether_light.svg" alt="aether" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/raptor/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_raptor_aether_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aether/main/docs/_static/ecosystem/ecosystem_card_raptor_aether_light.svg" alt="raptor" width="430"></picture></a>
</p>

aether is the numerics core of the [RAPTOR family](https://amasat01.github.io/): the array layout and dual-mode
evaluator that keep the family's kernels efficient on the GPU and portable to CPU threads. See
[where RAPTOR fits](https://amasat01.github.io/where_raptor_fits.html) for the full story.

| **0** | **1** | **GPU + CPU** |
|:---:|:---:|:---:|
| libraries to link (header-only) | source, two targets: CUDA or OpenMP | the stack aether sits under is measured on every device in [eagle's performance cards](https://amasat01.github.io/eagle/content/performance.html) |

```cpp
#include <aether/aether.h>

int main() {
    aether::Array<double, 3> arr(10);     // 10 samples, 3 components each
    auto v = arr.hostView();
    for (std::size_t i = 0; i < arr.samples(); ++i)
        v(0, i) = static_cast<double>(i); // (component, sample)

    aether::Vec3d a, b;                   // register-resident, no batch dim
    a(0) = 1.0; b(0) = 2.0;
    aether::Vec3d sum = a + b;            // lazy: one assignment, no temporaries
    return 0;
}
```

Compile it as it is. The headers need two inputs besides their own folder: the generated `raptor_facts.h` (this
repository keeps the ones its tests run under in `tests/facts/cpu`) and `raptor_integers.h` (in `rs/core/include` of the
raptor checkout). An installed tree carries both in its `include` folder.

```bash
# CPU (OpenMP threads), no CUDA toolchain needed; from a source checkout
g++ -std=c++23 -DAETHER_CPP_MODE=1 -fopenmp -I/path/to/aether -I/path/to/aether/tests/facts/cpu \
    -I/path/to/raptor/rs/core/include -include raptor_facts.h hello.cpp -o hello
# the same against an installed tree
g++ -std=c++23 -DAETHER_CPP_MODE=1 -fopenmp -I${PREFIX}/include -include raptor_facts.h hello.cpp -o hello
# CUDA (name the file hello.cu; nvcc 12.6 takes at most -std=c++20; pick your GPU's architecture)
nvcc -std=c++20 -arch=sm_80 -DAETHER_HAS_CUDA=1 -I${PREFIX}/include --pre-include raptor_facts.h hello.cu -o hello
```

No separate install step beyond the below: it is header-only, so a consumer just `#include`s it and links no aether
library. See the
[Quickstart](https://amasat01.github.io/aether/content/quickstart.html).

<details>
<summary>Install</summary>

`PREFIX` is the install directory (inside a conda environment, use `${CONDA_PREFIX}`):

```bash
cmake -DCMAKE_PREFIX_PATH=${PREFIX} -DAETHER_FACTS_DIR=$PWD/tests/facts/cuda \
      -DAETHER_INTEGERS_DIR=/path/to/raptor/rs/core/include -DAETHER_BUILD_TESTS=ON -B build .   # CUDA mode
cmake --build build
cmake --install build --prefix ${PREFIX}
```

A CPU-only build (no CUDA toolchain needed) adds `-DAETHER_CPP_MODE=ON` and takes `-DAETHER_FACTS_DIR=$PWD/tests/facts/cpu`; see
[Installation](https://amasat01.github.io/aether/content/installation.html) for requirements, the CPU-only
invocation, and the verification one-liner.

`-DAETHER_CUDA_ARCHS=` picks the CUDA architectures when `CMAKE_CUDA_ARCHITECTURES` is not given: `native` (the
default, the GPUs in this machine), `all` (every architecture from Pascal to Blackwell that your nvcc compiles), or one
architecture or a list such as `"80;90"`.

Host (pure C++) execution runs on x86-64 and aarch64 Linux; the CPUs measured are listed on eagle's performance page. On x86-64 the default
`-march` is `x86-64-v3` (AVX2 + FMA); on ARM the build uses the compiler's generic default, and the host vector-math route
(`AETHER_HOST_VECTOR_MATH`) is for GCC on x86-64 only. Loops that call an aether math function under a condition run scalar on GCC 13.1-13.3 and 14.1-14.2, which if-convert such a call wrongly when masked vector variants exist (fixed in GCC 13.4 and 14.3); `-DAETHER_HVM_MASKED=0` or `=1` overrides the automatic rule. This repository's CI builds and tests the CPU mode (GCC 12, 13 and 14
on the host leg); the CUDA builds are exercised through eagle and hawk, which compile against aether. CUDA 12.6 or newer is required for device builds.

Python users use hawk; the headers ship inside the backend libraries. aether itself is used through CMake, as above.
</details>

---
<p align="center">
  <img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/brand/wide_family_raptor.svg" height="28" alt="">
  <b>hawk</b> write it ·
  <b>eagle</b> run it ·
  <b>aerie</b> the backend libraries ·
  <b>aether</b> the numerics core (this repo) ·
  <b>raptor</b> the shared contracts —
  <a href="https://amasat01.github.io/">the RAPTOR family</a>
</p>

Apache-2.0 (see [`LICENSE`](https://github.com/amasat01/aether/blob/main/LICENSE) and
[`NOTICE`](https://github.com/amasat01/aether/blob/main/NOTICE)) · cite via "Cite this repository"
(`CITATION.cff`; every tagged release is archived on Zenodo: [doi:10.5281/zenodo.23250238](https://doi.org/10.5281/zenodo.23250238)) · built to
make GPU computing accessible on modest hardware, for research and education. Collaboration is the point, and a
citation is the currency — get in touch.
