# aether

aether is a header-only C++23 expression library for the host and CUDA with one API (`aether/`). It is the layer the other repositories
build on: eagle (execution layer) uses it directly, raptor supplies the IR contract header it needs, aerie builds backend libraries from
its headers, and hawk (the Python front end) writes kernels that call it.

## Layout

- `aether/`: the headers, one folder per idea (`expr`, `array`, `math`, `linalg`, `fft`, `random`, `backend`, `device`, ...). `aether/aether.h` is the umbrella.
- `rtc/`: the small standard-library subset device code includes.
- `rs/`: Rust crates (`contract`, `writers`, `writer_host`, `writer_device`, `writer_c`, `reader`, `raise`).
- `tests/`: gtest sources, `check_gate.sh`, the name manifests `expected_tests_cpp.txt` and `expected_tests_cuda.txt`, and one folder per check family (`facts/`, `compile_fail/`, `packaging/`, `sanitize/`, `packetmath/`, ...).
- `tools/`: NVRTC header check, packet-math reference, release scripts. `ci/`: `gate_rs.sh`, `constraints.txt`. `docs/`: Sphinx and Doxygen sources.

## Build and test

Inputs are explicit: `integers_dir` is the directory holding raptor's `raptor_integers.h`, `facts_dir` the directory holding the `raptor_facts.h` the build reads (`tests/facts/cpu` or `tests/facts/cuda`). `make` variables: `cpp=ON` (host build; leave off for CUDA), `warn=ON` (warnings as errors; CI uses it), `debug=ON|OFF`, `j=<jobs>`, `builddir`.

- Host build and tests: `make test cpp=ON warn=ON integers_dir=<raptor>/rs/core/include facts_dir=$PWD/tests/facts/cpu`
- After adding or removing a test: `make remint cpp=ON ...` and commit the `tests/expected_tests_*.txt` diff with the tests. `remint` is refused when `$CI` is set.
- Never run `build/tests/aether_tests` bare: an empty filter exits 0. `tests/check_gate.sh` compares the run and listing with the manifest.
- The stateless gate: `make gate` (legs `gate-lint gate-nvrtc gate-cpp gate-sanitize gate-hostgcc gate-docs gate-rs`; each runs alone as `make gate-<leg>`), `make gate-gpu` needs `CUDA_PATH`. It needs `CC` and `CXX` (a C++23 GCC; CI uses gcc-13), `integers_dir`, and for `gate-docs` also `SITE_SRC` (landing-site checkout) and `doxygen`. `gate-nvrtc` needs no GPU.
- Other gates: `make sanitize-gate` (CUDA, local), `make faithful-gate` (CPU packet-math rounding), `sh ci/gate_rs.sh` (Rust legs; needs `cargo`, `CXX`).
- Docs: `make docs`, or `tests/docs/check_docs.sh`.

## Code standards

- `ruff.toml`: lint `F`, target py39; check with `ruff check` (needs `ruff`, pinned in `ci/constraints.txt`).
- `rustfmt.toml`: `max_width = 100`; check with `sh ci/gate_rs.sh fmt`.
- The code builds in both modes, CUDA and `AETHER_CPP_MODE`, with the same API; headers listed in `tools/nvrtc/clean_headers.txt` compile under NVRTC with zero diagnostics.
- Shipped headers hold only ASCII outside comments (`tests/headers/test_code_is_ascii.py`).
- Every public symbol has a Doxygen `@brief`. An added Doxygen warning is a regression: do not add it to `docs/doxygen_allowlist.txt`.
- Math changes carry their rounding bound and a test that fails when the code is wrong.

## Commits

One plain line that states what is true after the change. No trailers, no ticket ids. Every pull request to main carries one
label: `release:patch`, `release:minor`, `release:major`, `release:rc` or `release:none` (docs only).

## Reference of public names

`make -C docs html` converts the Doxygen XML into `docs/_build/html/reference.jsonl`, one JSON object per line
(name, kind, sig, summary, text, file, line); the tool is `docs/_tools/ref_index.py`. The file is built, never committed.
For hawk users, `python -m hawk guide` prints the usage guide of the whole stack.

## Never

- Do not hand-edit `tests/expected_tests_*.txt`; `make remint` writes them from a build.
- Do not run the test binary or a filtered run as the gate.
- Do not copy the docs skin, font or notebook tools into `docs/`: `python -m raptor_docs.fresh --check` fails on a second copy.
