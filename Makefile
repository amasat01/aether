# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

# Subdirectory of cwd where build artifacts will be generated
builddir ?= build

# Parallel jobs to use for build and tests
j ?= 8

# Make command to use in the build directory
mkcmd ?= make --directory $(builddir) -j$(j) --no-print-directory

# Path to NVCC compiler
nvcc ?= $(shell which nvcc)

# Passed to the CMake variable AETHER_DEBUG_MODE
debug ?= ON

# Passed to CMake variable AETHER_FACTS_DIR: the directory holding the raptor wing's generated raptor_facts.h (required),
# e.g. make test facts_dir=$(CURDIR)/tests/facts/cpu
facts_dir ?=

# Passed to CMake variable AETHER_INTEGERS_DIR: the directory holding the IR contract's raptor_integers.h (required),
# e.g. make test integers_dir=<raptor>/rs/core/include
integers_dir ?=

# Passed to CMake variable AETHER_BUILD_TESTS
test ?= ON

# Passed to CMake variable AETHER_CPP_MODE
cpp ?= OFF

# Passed to CMake variable CMAKE_CUDA_HOST_COMPILER when set (the gate sets $CXX)
cuda_host ?=

# Passed to CMake variable AETHER_WARN_AS_ERR (the gate sets ON)
warn ?= OFF

# Passed to CMake variable AETHER_SANITIZERS when set, e.g. address,undefined
sanitizers ?=

# CUDA Architectures: native (the GPUs in this machine, the default), all (every
# architecture the nvcc in use compiles), or a list such as cudaarch="61;80".
# Passed to CMake variable AETHER_CUDA_ARCHS.
cudaarch ?= native
ARCH_FLAG = -DAETHER_CUDA_ARCHS="$(cudaarch)"

# Installation path used by dependencies
install_path ?= "${CONDA_PREFIX}"

# prefix path
prefix_path ?= "${CONDA_PREFIX}"

.PHONY: all
all: build test

.PHONY: build
build: configure
	$(mkcmd) all

# Decide the configure command at make-parse time (not inside a shell recipe)
ifeq ($(cpp),ON)
CONFIGURE_CMD = cmake -B $(builddir) \
		-DFETCHCONTENT_QUIET=ON \
		-DAETHER_BUILD_TESTS=$(test) -DAETHER_FACTS_DIR=$(facts_dir) -DAETHER_INTEGERS_DIR=$(integers_dir) -DAETHER_WARN_AS_ERR=$(warn) $(if $(sanitizers),-DAETHER_SANITIZERS=$(sanitizers)) -DAETHER_DEBUG_MODE=$(debug) -DAETHER_CPP_MODE=$(cpp) \
		-DCMAKE_INSTALL_PREFIX=$(install_path) .
else
ifneq ($(strip $(nvcc)),)
CONFIGURE_CMD = cmake -B $(builddir) -DCMAKE_CUDA_COMPILER=$(nvcc) $(if $(cuda_host),-DCMAKE_CUDA_HOST_COMPILER=$(cuda_host)) $(ARCH_FLAG) \
		-DFETCHCONTENT_QUIET=ON \
		-DAETHER_BUILD_TESTS=$(test) -DAETHER_FACTS_DIR=$(facts_dir) -DAETHER_INTEGERS_DIR=$(integers_dir) -DAETHER_WARN_AS_ERR=$(warn) $(if $(sanitizers),-DAETHER_SANITIZERS=$(sanitizers)) -DAETHER_DEBUG_MODE=$(debug) -DAETHER_CPP_MODE=$(cpp) \
		-DCMAKE_INSTALL_PREFIX=$(install_path) .
else
# Fallback gracefully to CPU-only if nvcc is not available
CONFIGURE_CMD = cmake -B $(builddir) \
		-DFETCHCONTENT_QUIET=ON \
		-DAETHER_BUILD_TESTS=$(test) -DAETHER_FACTS_DIR=$(facts_dir) -DAETHER_INTEGERS_DIR=$(integers_dir) -DAETHER_WARN_AS_ERR=$(warn) $(if $(sanitizers),-DAETHER_SANITIZERS=$(sanitizers)) -DAETHER_DEBUG_MODE=$(debug) -DAETHER_CPP_MODE=ON \
		-DCMAKE_INSTALL_PREFIX=$(install_path) .
endif
endif

$(builddir)/Makefile: CMakeLists.txt tests/CMakeLists.txt
		mkdir -p $(builddir)
		$(CONFIGURE_CMD)
.PHONY: configure
configure: $(builddir)/Makefile

.PHONY: reconfigure
reconfigure:
	rm -f $(builddir)/Makefile
	make configure

install: build
	$(mkcmd) install

uninstall:
	$(mkcmd) uninstall

# Runs the suite through the INTEGRITY GATE, never the binary bare.
# `./$(builddir)/tests/aether_tests` on its own is VACUOUS: with a filter that matches
# nothing (or an ambient GTEST_FILTER) gtest prints "[  PASSED  ] 0 tests." and exits 0,
# so the exit code cannot distinguish "everything passed" from "nothing ran". The gate
# compares BOTH an env-scrubbed listing AND the actual run against the committed name
# manifest in tests/expected_tests_{cuda,cpp}.txt. This is the SAME command CI runs, so
# a red is reproducible before pushing.
test: configure
	$(mkcmd) aether_tests
	tests/check_gate.sh $(if $(filter ON,$(cpp)),cpp,cuda) $(builddir)/tests/aether_tests

# Regenerate the name manifest FROM YOUR BUILD after adding or removing tests, and commit
# the manifest diff in the SAME commit as the tests. --allow-removals is required when the
# re-mint would DELETE lines. Refused when $CI is set: a gate that regenerates its own
# expectation is a tautology.
.PHONY: remint
remint: configure
	$(mkcmd) aether_tests
	tests/check_gate.sh $(if $(filter ON,$(cpp)),cpp,cuda) $(builddir)/tests/aether_tests --remint


# Local pre-release sanitizer gate (CUDA mode, GPU $(san_gpu)). Rows: compute-sanitizer memcheck /
# racecheck / synccheck and valgrind, each THROUGH tests/check_gate.sh via an exec wrapper
# (listing + run + manifest + tool exit in one command), initcheck triage-only, then the
# device canaries must go red. Prints its log dir; record it with the suppressed count in the
# release ledger. Needs a CUDA-mode build (cpp=OFF). The CPP_MODE sanitizer leg is CI's
# `sanitize-cpp` job (-DAETHER_SANITIZERS=address,undefined).
san_gpu ?= 1
.PHONY: sanitize-gate
sanitize-gate: configure
	$(mkcmd) aether_tests aether_canary_cu
	CUDA_VISIBLE_DEVICES=$(san_gpu) tests/sanitize/sanitize_gate.sh $(builddir)

# Full-corpus faithful-rounding gate for the CPU packet math
# (aether/backend/cpu/simd/math/): >= 2^20 inputs per function scored at every
# width against a 128-bit mpmath reference. The corpus is regenerated (needs
# python3 + mpmath, ~10 min at j=4) into $(golden_dir) unless already there,
# then checked byte for byte against the committed md5 list, so the scored
# reference is the pinned one whatever produced it. The checker runs twice:
# it must be GREEN as is, and must catch a planted 2-ULP error in every
# function (non-vacuity).
golden_dir ?= $(builddir)/faithful_golden
# aarch64 routes pow alone: the checker scores, and the corpus is generated and checked for, pow only
# (the other references come from the host libm and are pinned for x86-64 glibc)
faithful_only := $(if $(filter aarch64 arm64,$(shell uname -m)),--only pow)
faithful_md5 := $(CURDIR)/tests/packetmath/faithful_golden.md5
faithful_sums = $(if $(faithful_only),grep ' pow.bin$$' $(faithful_md5),cat $(faithful_md5)) | md5sum --quiet --strict -c -
.PHONY: faithful-gate
faithful-gate: configure
	$(mkcmd) aether_faithful_check
	if ! ( cd $(golden_dir) 2>/dev/null && $(faithful_sums) ); then
		python3 tools/packet_math_ref/gen_golden.py --out $(golden_dir) --jobs $(j) $(faithful_only)
		( cd $(golden_dir) && $(faithful_sums) )
	fi
	$(builddir)/tests/aether_faithful_check $(golden_dir) $(faithful_only)
	$(builddir)/tests/aether_faithful_check $(golden_dir) $(faithful_only) --plant

# docs: doxygen (docs/Doxyfile.in -> docs/_doxybuild/html)
# THEN Sphinx (docs/conf.py + docs/content/*.rst -> docs/_build/html), both
# with warnings promoted to errors. Invoked as `python3 -m sphinx`, not the
# bare `sphinx-build` command: a user-site `~/.local/bin/sphinx-build` on
# PATH shadows the environment's pinned Sphinx (docs/requirements.txt) with
# an older one; `python3 -m sphinx` resolves through the active interpreter
# instead and reliably hits the pinned version.
.PHONY: docs
docs:
	( cd docs && doxygen Doxyfile.in )
	python3 -m sphinx -W -b html docs docs/_build/html

# ------------------------------------------------------------------------------------------------
# The stateless gate: `make gate` (the CPU legs CI runs), `make gate-gpu` (needs a GPU), `make gate-all`.
# CI calls these targets. Everything is built under $(GATE_DIR) (gitignored) with a fresh venv made by
# $(PYTHON); GATE_REUSE=1 keeps the venv for the inner loop. The facts are the tree's own. Siblings are inputs, never guessed:
# integers_dir (the directory holding the IR contract's raptor_integers.h; every build leg needs it),
# RAPTOR_SRC (optional: the checkout whose principles page is the manifesto source),
# SITE_SRC (a checkout of amasat01.github.io; gate-docs needs it). Toolchains come from the environment and the gate fails loudly
# without them: CC and CXX (a C++23 GCC; CI uses gcc-13), CUDA_PATH (a CUDA toolkit, for gate-gpu). Each leg is a
# target: `make gate-<leg>`. gate-nvrtc installs NVRTC and CCCL from PyPI and needs no GPU.
# On a GPU machine run `make gate-gpu-build`, then `make gate-gpu` under the GPU lock.
# ------------------------------------------------------------------------------------------------
GATE_DIR    ?= build/gate
PYTHON      ?= python3
GATE_JOBS   ?= 2
GATE_REUSE  ?=
GATE_NECESSITY ?=
gate_debug  ?= ON OFF
PYTEST_ARGS ?=
RAPTOR_SRC  ?=
SITE_SRC    ?=
CUDA_PATH   ?=
gate_venv    = $(GATE_DIR)/venv
gate_py      = $(CURDIR)/$(gate_venv)/bin/python
gate_env     = export CMAKE_BUILD_PARALLEL_LEVEL=$(GATE_JOBS) PATH="$(CURDIR)/$(gate_venv)/bin:$$PATH"
gate_sub     = $(MAKE) j=$(GATE_JOBS) install_path=$(GATE_DIR)/prefix warn=ON
# the facts header the tests run under, this tree's own (tests/facts/<cpu|cuda>/raptor_facts.h): gate_facts,<cpu|cuda>
gate_facts   = $(CURDIR)/tests/facts/$(1)
# the IR contract's integer header, the other named input of every aether build
gate_integers = $(abspath $(integers_dir))

# Layering guard for a header tree cut into root/, components/ and wings/<name>/: every AETHER_* macro the shared
# layers use is defined by each wing, and a planted violation is rejected. Usage: make check-layers layers_tree=<dir>
layers_tree ?=
.PHONY: check-layers
check-layers:
	@test -n "$(layers_tree)" || { echo "set layers_tree=<layered header tree>"; exit 2; }
	tests/layers/check_layers.sh "$(layers_tree)"

.PHONY: gate gate-gpu gate-gpu-build gate-all gate-venv gate-need-integers gate-need-cxx gate-need-cuda
.PHONY: gate-lint gate-nvrtc gate-cpp gate-sanitize gate-hostgcc gate-docs
gate: gate-lint gate-nvrtc gate-cpp gate-sanitize gate-hostgcc gate-docs gate-rs
gate-all: gate gate-gpu

# The throwaway environment: ruff (pinned in ci/constraints.txt) and pytest.
gate-venv:
	if [ -z "$(GATE_REUSE)" ] || [ ! -x "$(gate_py)" ]; then
	  rm -rf $(gate_venv)
	  mkdir -p $(GATE_DIR)
	  $(PYTHON) -m venv $(gate_venv)
	  $(gate_py) -m pip install --quiet -c ci/constraints.txt ruff pytest
	fi

gate-need-integers:
	[ -f "$(gate_integers)/raptor_integers.h" ] || { echo "gate: set integers_dir to the directory holding the IR contract's raptor_integers.h"; exit 1; }

gate-need-cxx:
	[ -n "$${CC:-}" ] && [ -n "$${CXX:-}" ] || { echo "gate: set CC and CXX to a C++23 compiler"; exit 1; }

gate-need-cuda:
	[ -n "$(CUDA_PATH)" ] && [ -x "$(CUDA_PATH)/bin/nvcc" ] || { echo "gate: set CUDA_PATH to a CUDA toolkit with bin/nvcc"; exit 1; }

# ruff, the C reference-core corpus's strict C99 check, the facts the tests run under, and the NVRTC gate tool's own tests
gate-lint: gate-venv gate-need-cxx
	$(gate_env)
	tests/facts/check_own_facts.sh
	$(gate_py) -m ruff check
	tests/c_core/check_c99.sh
	$(gate_py) -m pytest -q -p no:cacheprovider tools/nvrtc/test_header_check.py tests/headers/test_code_is_ascii.py $(PYTEST_ARGS)

# The CPP_MODE suite, debug on and off, warnings as errors, through the manifest gate; an installed aether hands
# a consumer none of its own build flags
gate-cpp: gate-need-cxx gate-need-integers
	for dbg in $(gate_debug); do
	  $(gate_sub) builddir=$(GATE_DIR)/cpp-$$dbg cpp=ON debug=$$dbg integers_dir=$(gate_integers) facts_dir=$(call gate_facts,cpu) build test
	  tests/check_contracted.sh $(GATE_DIR)/cpp-$$dbg/tests/aether_linalg_contracted || exit 1
	done
	AETHER_INTEGERS_DIR=$(gate_integers) AETHER_FACTS_DIR=$(call gate_facts,cpu) tests/compile_fail/check_bandedreal_typing_rejected.sh
	for s in address_width bandchain_typing_rejected constview_no_assign device_umbrella_hostfree texture_write_rejected; do
	  AETHER_INTEGERS_DIR=$(gate_integers) AETHER_FACTS_DIR=$(call gate_facts,cpu) tests/compile_fail/check_$$s.sh || exit 1
	done
	AETHER_INTEGERS_DIR=$(gate_integers) AETHER_FACTS_DIR=$(call gate_facts,cpu) tests/packaging/check_consumer_flags.sh
	AETHER_INTEGERS_DIR=$(gate_integers) tests/packaging/check_emulated_consumer.sh

# The same suite under ASan and UBSan, with the non-vacuity checks
gate-sanitize: gate-need-cxx gate-need-integers
	$(gate_sub) builddir=$(GATE_DIR)/san cpp=ON debug=ON integers_dir=$(gate_integers) facts_dir=$(call gate_facts,cpu) sanitizers=address,undefined build
	tests/sanitize/cpp_gate.sh $(GATE_DIR)/san

# The host-vector-math reproducers with the compiler in $CXX (CI runs three GCC majors). The necessity step proves
# that THIS compiler carries the bug the rule works around: it holds for Ubuntu's g++-13/14 (CI sets GATE_NECESSITY=1
# there) and not for every vendor build (Red Hat's gcc-toolset-14.2.1 has it fixed), so it is not a default.
gate-hostgcc: gate-need-cxx gate-need-integers
	tests/packetmath/check_hvm_masked.sh "$$CXX"
	if [ -n "$(GATE_NECESSITY)" ]; then tests/packetmath/check_hvm_masked.sh "$$CXX" --necessity; fi
	AETHER_INTEGERS_DIR=$(gate_integers) tests/hosttu/check_select_pta.sh "$$CXX"

# The aarch64 GCC route of aether::math::pow (GCC on aarch64 only; SKIP elsewhere)
gate-hostgcc-arm: gate-need-cxx
	tests/packetmath/check_hvm_arm.sh "$$CXX"

# The headers claimed device-reachable (tools/nvrtc/clean_headers.txt) compile under NVRTC with zero diagnostics, with
# the tree's own facts header first. The compile needs the NVRTC library and CCCL (both from PyPI), not a GPU.
gate-nvrtc: gate-venv gate-need-integers
	$(gate_env)
	$(gate_py) -m pip install --quiet cuda-bindings nvidia-cuda-nvrtc-cu12 nvidia-cuda-cccl-cu12
	$(gate_py) tools/nvrtc/header_check.py --facts-dir "$(call gate_facts,cuda)" --integers-dir "$(gate_integers)"

# Strict docs: manifesto copy, notebooks run, doxygen + Sphinx -W, every public name has a page
gate-docs: gate-venv
	[ -n "$(SITE_SRC)" ] || { echo "gate: set SITE_SRC to a checkout of amasat01.github.io (docs tools and capability data)"; exit 1; }
	$(gate_env)
	export RAPTOR_SITE="$(abspath $(SITE_SRC))"
	$(if $(RAPTOR_SRC),export MANIFESTO_SOURCE="$(abspath $(RAPTOR_SRC))/docs/content/principles.md")
	bash tools/manifesto_check.sh CONTRIBUTING.md
	grep -v '^raptor-docs' docs/requirements.txt > $(GATE_DIR)/docs-requirements.txt
	$(gate_py) -m pip install --quiet -r $(GATE_DIR)/docs-requirements.txt "$$RAPTOR_SITE"
	$(gate_py) -m raptor_docs.fresh --check --site "$$RAPTOR_SITE"
	$(MAKE) -C docs nbcheck
	$(MAKE) -C docs strict

# CUDA build (native architectures, warnings as errors) and the manifest gate on the GPU
gate-gpu-build: gate-need-cxx gate-need-cuda gate-need-integers
	$(gate_sub) builddir=$(GATE_DIR)/cuda cpp=OFF nvcc=$(CUDA_PATH)/bin/nvcc cuda_host="$$CXX" debug=ON integers_dir=$(gate_integers) facts_dir=$(call gate_facts,cuda) build
	NVCC=$(CUDA_PATH)/bin/nvcc AETHER_INTEGERS_DIR=$(gate_integers) AETHER_FACTS_DIR=$(call gate_facts,cuda) tests/headers/check_header_diet.sh
	NVCC=$(CUDA_PATH)/bin/nvcc CUDAHOSTCXX="$$CXX" AETHER_INTEGERS_DIR=$(gate_integers) AETHER_FACTS_DIR=$(call gate_facts,cuda) tests/packaging/check_consumer_flags_cuda.sh

gate-gpu: gate-gpu-build
	$(gate_sub) builddir=$(GATE_DIR)/cuda cpp=OFF nvcc=$(CUDA_PATH)/bin/nvcc cuda_host="$$CXX" debug=ON integers_dir=$(gate_integers) facts_dir=$(call gate_facts,cuda) test

.PHONY: clean
clean:
	rm -rf $(builddir)

# Special target that causes whole recipe to be run in one shell
.PHONY: .ONESHELL
.ONESHELL:
# Fail-fast for multi-line recipes under .ONESHELL: without -e, `test:`/`remint:` ran check_gate.sh
# against a STALE binary after a failed build and reported the gate's RC alone.
.SHELLFLAGS := -ec

# The Rust legs and the guards (fmt, empty dependencies, no global state, tests against the raptor library, clippy budget).
# RAPTOR_IR names the raptor checkout the raise crate's tests link (default: the sibling); `sh ci/gate_rs.sh <leg>` runs one leg.
.PHONY: gate-rs
gate-rs:
	JOBS=$(GATE_JOBS) sh ci/gate_rs.sh
