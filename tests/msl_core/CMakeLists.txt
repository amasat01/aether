# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# The MSL core check: every f32 function of the C reference corpus, run by the
# C core, by the MSL core compiled on the host (stage 0), and by the MSL core on
# the GPU, compiled at runtime and, when Xcode's Metal Toolchain is installed,
# offline. A standalone project (the root CMakeLists needs OpenMP and CUDA
# probing); run it with tests/msl_core/run.sh. See docs/content/msl_core.rst.

cmake_minimum_required(VERSION 3.24)
project(msl_core_check LANGUAGES C CXX)

if(NOT APPLE)
  message(FATAL_ERROR "msl_core: Metal exists only on Apple platforms")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(AETHER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# ---- metal-cpp (header-only): a local copy, or Apple's release zip ----
# -DMETAL_CPP_DIR wins, else $METAL_CPP_DIR, else Apple's zip. Neither the choice nor the include dir
# found under it is cached, so pointing at another metal-cpp on a later configure takes effect.
set(METAL_CPP_DIR "" CACHE PATH "metal-cpp root (holding Metal/Metal.hpp, or include/Metal/Metal.hpp); empty: $METAL_CPP_DIR, else Apple's zip")
set(_metal_cpp "${METAL_CPP_DIR}")
if(NOT _metal_cpp)
  set(_metal_cpp "$ENV{METAL_CPP_DIR}")
endif()
if(_metal_cpp)
  find_path(METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
    HINTS "${_metal_cpp}" "${_metal_cpp}/include" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  message(STATUS "msl_core: metal-cpp from ${METAL_CPP_INCLUDE_DIR}")
else()
  include(FetchContent)
  FetchContent_Declare(metal_cpp
    URL https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip
    URL_HASH SHA256=4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4)
  FetchContent_MakeAvailable(metal_cpp)
  set(METAL_CPP_INCLUDE_DIR "${metal_cpp_SOURCE_DIR}")
endif()

# ---- the generated sources ----
set(GEN "${CMAKE_BINARY_DIR}/gen")
set(GEN_FILES
  "${GEN}/check_kernels.metal" "${GEN}/check_msl_host.cpp" "${GEN}/check_host.c" "${GEN}/check_table.h")
add_custom_command(
  OUTPUT ${GEN_FILES}
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${AETHER_ROOT}/dsc"
          "${Python3_EXECUTABLE}" "${AETHER_ROOT}/tools/msl_core/mint_msl_check.py" --out "${GEN}"
  DEPENDS
    "${AETHER_ROOT}/dsc/aether_dsc/_numerics.py"
    "${AETHER_ROOT}/dsc/aether_dsc/c_core.py"
    "${AETHER_ROOT}/dsc/aether_dsc/msl_core.py"
    "${AETHER_ROOT}/tools/c_core/mint_golden.py"
    "${AETHER_ROOT}/tools/msl_core/mint_msl_check.py"
  COMMENT "mint_msl_check: generating the check sources")

# One target owns the generation; both consumers depend on it (a custom command's OUTPUT used by two
# targets runs twice under Makefile generators with -j).
add_custom_target(amc_gen DEPENDS ${GEN_FILES})

add_executable(msl_core_check msl_core_check.cpp "${GEN}/check_host.c" "${GEN}/check_msl_host.cpp")
add_dependencies(msl_core_check amc_gen)
target_include_directories(msl_core_check PRIVATE "${GEN}")
target_include_directories(msl_core_check SYSTEM PRIVATE "${METAL_CPP_INCLUDE_DIR}")
# Both reference sides must evaluate each expression as written: no fused multiply-add.
set_source_files_properties("${GEN}/check_host.c" "${GEN}/check_msl_host.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(msl_core_check.cpp PROPERTIES OBJECT_DEPENDS "${GEN}/check_table.h")
target_link_libraries(msl_core_check PRIVATE
  "-framework Foundation" "-framework Metal" "-framework QuartzCore")

# ---- the offline route, when Xcode's Metal compiler is usable ----
# One source of truth for finding Xcode's Metal compiler: aether_dsc.msl_core.metal_compiler()
# (it knows that inside `nix develop`, `xcrun` on PATH is a stub and DEVELOPER_DIR/SDKROOT name
# the nix SDK). The probe runs on every configure and its result is not cached, so a toolchain
# installed, removed or switched later is picked up. -DXCODE_DEVELOPER_DIR=... names one
# explicitly instead, and -DMSL_CORE_OFFLINE=OFF turns the route off.
option(MSL_CORE_OFFLINE "Also build check_kernels.metallib with Xcode's Metal compiler when one is usable" ON)
set(XCODE_DEVELOPER_DIR "" CACHE PATH "Xcode developer dir whose Metal compiler builds the offline route (empty: probe for one)")
set(_xcode_dir "${XCODE_DEVELOPER_DIR}")
if(MSL_CORE_OFFLINE AND NOT _xcode_dir)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${AETHER_ROOT}/dsc" "${Python3_EXECUTABLE}" -c
      "from aether_dsc.msl_core import metal_compiler; m = metal_compiler(); print(m[1]['DEVELOPER_DIR'] if m else '')"
    TIMEOUT 120 RESULT_VARIABLE _probe_rc OUTPUT_VARIABLE _xcode_dir ERROR_VARIABLE _probe_err OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _probe_rc EQUAL 0)
    message(WARNING "msl_core: the Metal compiler probe failed under ${Python3_EXECUTABLE}:\n${_probe_err}")
    set(_xcode_dir "")
  endif()
endif()
set(XCRUN env -u SDKROOT DEVELOPER_DIR=${_xcode_dir} /usr/bin/xcrun -sdk macosx)
set(_metal_rc 1)
if(MSL_CORE_OFFLINE AND _xcode_dir AND XCODE_DEVELOPER_DIR)
  # an explicit dir is checked here, with the same 30 s bound as msl_core.metal_compiler()
  execute_process(COMMAND ${XCRUN} metal --version RESULT_VARIABLE _metal_rc OUTPUT_QUIET ERROR_QUIET TIMEOUT 30)
elseif(MSL_CORE_OFFLINE AND _xcode_dir)
  set(_metal_rc 0)  # metal_compiler() only returns a dir whose metal it just ran
endif()
if(_metal_rc EQUAL 0)
  message(STATUS "msl_core: offline route on (Metal compiler under ${_xcode_dir})")
  set(AIR "${CMAKE_BINARY_DIR}/check_kernels.air")
  set(METALLIB "${CMAKE_BINARY_DIR}/check_kernels.metallib")
  add_custom_command(
    OUTPUT "${AIR}"
    # no -fno-fast-math, no -ffp-contract=off: the pasted prelude must pin both by itself
    COMMAND ${XCRUN} metal -std=metal4.0 -c "${GEN}/check_kernels.metal" -o "${AIR}"
    DEPENDS "${GEN}/check_kernels.metal"
    COMMENT "metal: check_kernels.metal -> check_kernels.air")
  add_custom_command(
    OUTPUT "${METALLIB}"
    COMMAND ${XCRUN} metallib "${AIR}" -o "${METALLIB}"
    DEPENDS "${AIR}"
    COMMENT "metallib: check_kernels.air -> check_kernels.metallib")
  add_custom_target(check_metallib ALL DEPENDS "${METALLIB}")
  add_dependencies(check_metallib amc_gen)
else()
  if(NOT MSL_CORE_OFFLINE)
    message(STATUS "msl_core: offline route off (MSL_CORE_OFFLINE=OFF); runtime compilation only")
  elseif(XCODE_DEVELOPER_DIR)
    message(WARNING "msl_core: no usable Metal compiler under XCODE_DEVELOPER_DIR=${XCODE_DEVELOPER_DIR}; "
                    "the offline route (stage 2) is off. Install Xcode's Metal Toolchain there "
                    "(xcodebuild -downloadComponent MetalToolchain) or drop the override to probe for one.")
  else()
    message(STATUS "msl_core: Metal Toolchain not found; runtime compilation only")
  endif()
  file(REMOVE "${CMAKE_BINARY_DIR}/check_kernels.metallib")  # run.sh passes it whenever it exists
endif()
