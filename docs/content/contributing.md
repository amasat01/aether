# Contributing and tools

This page is for you if you want to build aether from source, run its checks, or change it. The rules every
repository of the family follows are in [How we build](https://amasat01.github.io/raptor/content/principles.html). Read
that first. This page adds what is particular to aether.

aether is a header-only C++23 library. It builds in two modes, CUDA and `AETHER_CPP_MODE`, from the same headers, with
the same API. A change must work in both.

## Two inputs every build needs

An aether build is told where two generated headers are. Neither is part of this repository.

| Make variable | CMake option | What it holds |
|---|---|---|
| `facts_dir` | `AETHER_FACTS_DIR` | the folder with `raptor_facts.h`, which states the largest matrix size and similar numbers |
| `integers_dir` | `AETHER_INTEGERS_DIR` | the folder with `raptor_integers.h`, which states the width of the index type |

The folder for `integers_dir` is `rs/core/include` of the raptor checkout. For `facts_dir`, this repository keeps the
facts the tests run under in `tests/facts/cpu` and `tests/facts/cuda`. Configuring without either one stops with a
message that names it. The installed package carries both headers, so a program that uses an installed aether names
neither.

## Build and test

From the root of the repository. `cpp=ON` is the CPU-only mode. Leave it off for a CUDA build.

```bash
make test cpp=ON facts_dir=$PWD/tests/facts/cpu integers_dir=<raptor>/rs/core/include
```

`make test` configures, builds and then runs `tests/check_gate.sh`. Never run the test binary bare. With a filter that
matches nothing, the binary prints "0 tests" and exits 0, so its exit status cannot tell "everything passed" from
"nothing ran". The gate compares both the listing and the run with the committed list of test names,
`tests/expected_tests_cpp.txt` or `tests/expected_tests_cuda.txt`.

After you add or remove a test, rewrite that list from your build and commit it in the same commit as the tests:

```bash
make remint cpp=ON facts_dir=$PWD/tests/facts/cpu integers_dir=<raptor>/rs/core/include
```

`remint` refuses to run when `$CI` is set, because a gate that rewrites its own expectation proves nothing. If it would
delete lines, run `tests/check_gate.sh` with `--remint --allow-removals` yourself, so that the removal is a choice.

Useful variables: `j` (parallel jobs), `debug` (`ON` or `OFF`), `warn=ON` (warnings are errors, which is what CI
uses), `sanitizers` (for example `address,undefined`), `cudaarch` (`native`, `all`, or a list such as `"80;90"`),
`cuda_host` (the host compiler for `nvcc`).

## The gate

`make gate` runs the legs that need no GPU. CI runs the same legs, so a red is something you can reproduce before you
push. It needs `CC` and `CXX` set to a C++23 compiler and `integers_dir` set.

| Leg | What it checks |
|---|---|
| `gate-lint` | `ruff`, the strict C99 check of the plain C corpus, the facts the tests run under, the tests of the NVRTC tool |
| `gate-nvrtc` | the headers that are claimed device-safe compile under NVRTC with no diagnostics |
| `gate-cpp` | the CPU-only suite, debug on and off, with warnings as errors; the compile-fail checks; the consumer-flags check |
| `gate-sanitize` | the same suite under ASan and UBSan, with checks that the sanitizers are really running |
| `gate-hostgcc` | the reproducers for the GCC vector-math rule, with the compiler in `CXX` |
| `gate-docs` | the manifesto copy, the notebooks, the freshness check, Doxygen and Sphinx with warnings as errors |
| `gate-rs` | the Rust crates of `rs/`: format, dependencies, tests, lint budget |

`gate-gpu` builds with CUDA and runs the suite on a GPU. It needs `CUDA_PATH`. `gate-docs` needs `SITE_SRC`, a checkout
of the family site, which holds the docs tools. A leg that examines nothing is red, never green.

The host compiler matrix is part of CI: GCC 12, 13 and 14. When a compiler has a bug, the library works around it and a
check pins the workaround so that it fails on the bad compiler.

## The documentation

Install what the docs need with `pip install -r docs/requirements.txt`. The gate also needs `doxygen`. The skin, the
notebook tools and the freshness check come from the `raptor-docs` package of the family site. `docs/raptor_docs.toml`
holds this repository's settings. Do not copy the skin, the fonts or the notebook tools into `docs/`.

```bash
tests/docs/check_docs.sh      # Doxygen warnings, cited names exist, Sphinx with -W, embedded examples match their tests
cd docs && make nbexec && make nbcheck
```

An example that a page embeds is a literal excerpt of a test, between a `.. aether-example::` line and an
`.. aether-example-end::` line. The check fails when the test and the page differ. A new Doxygen warning is a
regression. Do not add it to `docs/doxygen_allowlist.txt`.

## What a pull request must show

- The code stays header-only C++23 and builds in both modes.
- Device-safe headers stay clean under NVRTC (`make gate-nvrtc`).
- The host compiler matrix stays green.
- A change to the math carries its rounding bound and a test that fails when the code is wrong.
- Every public name has a Doxygen `@brief`, and the docs cite only names that exist.

## Releases

Every pull request to `main` carries one label: `release:patch`, `release:minor`, `release:major`, `release:rc`, or
`release:none` for a change to the docs alone. The version is the latest `vX.Y.Z` tag plus that label. Nothing in the
tree holds it, except the heading of `CHANGELOG.md`, which the label is checked against. The pull request text is the
release note.

## The three tools

Each tool has a README next to it. Here is what each is for.

### Sanitizers (`tests/sanitize/`)

They wrap the test binary in tools that look for memory and race errors. There are three entry points, with one policy
for findings.

- `cmake --build build --target sanitize` runs valgrind and NVIDIA `compute-sanitizer` and prints a report. It needs a
  build with `-DAETHER_BUILD_SANITIZE=ON`.
- `make sanitize-gate` is the local gate before a release. It needs a CUDA build and a GPU, chosen with
  `CUDA_VISIBLE_DEVICES` (the variable `san_gpu`). Every tool runs through `tests/check_gate.sh`, and the planted
  canaries must turn red.
- `make gate-sanitize` is the CPU leg that CI runs, under ASan and UBSan.

### NVRTC header check (`tools/nvrtc/`)

NVRTC compiles device code at run time and ships no C++ standard library. `tools/nvrtc/header_check.py` compiles
every header on the device-safe list, `tools/nvrtc/clean_headers.txt`, in one unit under NVRTC. It serves the
standard headers from the toolkit's `libcu++` through the shims in `tools/nvrtc/shim_include`. It exits 0 when there is
no diagnostic, warnings included, and needs no GPU:

```bash
python tools/nvrtc/header_check.py --facts-dir tests/facts/cuda --integers-dir <raptor>/rs/core/include
```

When you add a header that a kernel reaches, add it to the list. `make gate-nvrtc` installs what the tool needs into its
own environment and runs it. The README in that folder gives the canonical option list for your own NVRTC calls.

### ULP oracle (`tools/ulp_oracle/`)

This tool makes the reference tables that the banded math is tested against. It computes each function with MPFR at 256
bits, rounds it correctly to `double`, and writes a header of rows. It is standalone, host-only and not part of the main
build. Build it out of tree. It needs MPFR and GMP, found in `$CONDA_PREFIX`.

```bash
cmake -S tools/ulp_oracle -B <scratch-build> && cmake --build <scratch-build>
<scratch-build>/ulp_oracle <function> <corpus-spec-file> <out-header>
```

A corpus file is a short list of directives (`seed`, `uniform`, `loguniform`, `points`, `reduction`). One seeded stream
draws in file order, and the points are sorted and made unique, so the order of directives never changes the
output. A fence line with an `md5` marks the rows of every header it writes. The tool's README gives the grammar and
the check.
