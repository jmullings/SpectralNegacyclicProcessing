# GENERATED for polynomial-multiplication/negacyclic-batched@1.0.0. Do not edit -
# `fherma implementation init --update` rewrites it.
#
# Edited from the generated CUDA CMakeLists in seven places, all marked below.
# `--update` restores the generated text, so re-apply these after any update.
#
# The submission is the repository's engine (src/cuda/swi_ntt32.cu) compiled as
# a library, so this file also points the build at include/ and src/cuda/, and
# links the one dependency the engine has: GMP, for the host-side modulus and
# root derivation. It does not use cuPQC.
cmake_minimum_required(VERSION 3.24)
project(fherma_solution LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Release unless told otherwise: an answer measured at -O0 is not a measurement
# of the answer.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The generated file's architecture knob. It is no longer used: EDIT 4 below
# replaced it with FHERMA_CUDA_ARCH_LIST, which can name more than one card.
# It is kept so the variable the generated file defines still exists for
# anything that reads it.
set(FHERMA_CUDA_ARCH sm_89 CACHE STRING "nvcc -arch value (unused; see FHERMA_CUDA_ARCH_LIST)")

# EDIT 1 of 6: the repository root, for include/ and src/cuda/.
get_filename_component(SWI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# EDIT 2 of 6: the engine joins the build. swi_engine_lib.cpp includes
# swi_ntt32.cu with its benchmark `main` renamed out of the way, so the kernels
# measured here are the kernels the repository benchmarks.
add_executable(solution
  main.cpp
  solve.cu
  ${SWI_ROOT}/src/cuda/swi_engine_lib.cpp)

# EDIT 3 of 6: compile swi_engine_lib.cpp as CUDA. CMake picks the compiler from
# the file extension, and a .cpp is handed to the host compiler, which does not
# know __global__ or __device__. The file includes swi_ntt32.cu, so it is CUDA
# source whatever it is named.
set_source_files_properties(${SWI_ROOT}/src/cuda/swi_engine_lib.cpp
  PROPERTIES LANGUAGE CUDA)

target_include_directories(solution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${SWI_ROOT}/include
  ${SWI_ROOT}/src/cuda)

# EDIT 4 of 6: the architectures, as a list CMake can expand.
#
# FHERMA_CUDA_ARCH is a single `-arch=` value, because that is what `-arch=`
# accepts: one architecture. A binary built for one card will not load on
# another, so the list lives here instead. `CUDA_ARCHITECTURES` takes semicolon
# separated real/virtual pairs — 89-real emits a cubin for the L40S the
# generated file names, 100-virtual is PTX a Blackwell card JITs — and
# CUDA_ARCHITECTURES OFF below is what kept it from being used at all.
#
# Override with -DFHERMA_CUDA_ARCH_LIST="89-real;100-real" to drop the PTX, or
# pass any other list; CMake translates each entry to -gencode.
set(FHERMA_CUDA_ARCH_LIST "89-real;100-virtual" CACHE STRING
  "CMake CUDA_ARCHITECTURES list, e.g. 89-real;100-real")

set_target_properties(solution PROPERTIES
  CUDA_ARCHITECTURES "${FHERMA_CUDA_ARCH_LIST}"
  CUDA_SEPARABLE_COMPILATION ON)

# EDIT 5 of 6: no -dlto, and no -arch=. The generated file carries -dlto
# because cuPQC's device objects need it; nothing here does, and device LTO
# only lengthens the link. The generated -arch=${FHERMA_CUDA_ARCH} is removed
# too: CUDA_ARCHITECTURES already emits -gencode, and passing both means nvcc
# silently takes the last, so one of them would not be the architecture asked
# for. The list above is the one authority.
# No target_compile_options for CUDA: nothing here needs one, and the
# generated -arch= is the only thing that had to go.

# EDIT 6 of 6: GMP, the engine's only external dependency. It derives the
# modulus and a guaranteed-primitive 2N-th root on the host, and backs the
# engine's independent verification path.
#
# Both the library and the header are located. The header matters: GMP is not
# installed under a default include prefix on every toolchain (Homebrew keeps it
# in /opt/homebrew/include), so relying on the compiler's default search path
# fails to build wherever it is not. find_path resolves either layout, and the
# header is required so a missing libgmp-dev fails here, not mid-compile.
find_library(GMP_LIBRARY NAMES gmp REQUIRED)
find_path(GMP_INCLUDE_DIR NAMES gmp.h REQUIRED)

target_include_directories(solution PRIVATE ${GMP_INCLUDE_DIR})
target_link_libraries(solution PRIVATE ${GMP_LIBRARY})

# A local benchmark driver, beside the answer rather than instead of it.
#
# snp/snp_bench.cu links the same engine as `solution`, through the same
# src/cuda/swi_engine_lib.cpp, so timing it measures the submitted kernels and
# not a second copy of them. What it adds is the part the platform's harness
# cannot report: many cases in one process, an explicit barrier after every
# interval, and an independent GMP reference to compare coefficients against.
#
# It is guarded on fherma.h so a regenerated tree degrades instead of failing:
# if `fherma implementation init --update` rewrites this directory, the answer
# still builds, and only the driver goes away until this block is re-applied.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/fherma.h AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/snp)
  add_executable(snp_bench
    snp/snp_bench.cu
    snp/point.cpp
    snp/solve_api.cpp
    snp/reference.cpp
    ${SWI_ROOT}/src/cuda/swi_engine_lib.cpp)

  target_include_directories(snp_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/snp
    ${SWI_ROOT}/include
    ${SWI_ROOT}/src/cuda
    ${GMP_INCLUDE_DIR})

  target_link_libraries(snp_bench PRIVATE ${GMP_LIBRARY})

  set_target_properties(snp_bench PROPERTIES
    CUDA_ARCHITECTURES "${FHERMA_CUDA_ARCH_LIST}"
    CUDA_SEPARABLE_COMPILATION ON)

  # Deliberately not the platform's flags. A driver built with its own -O level
  # and -lineinfo cannot be mistaken for a measured submission.
  target_compile_options(snp_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>)

  message(STATUS "snp_bench: local benchmark driver enabled")
endif()
