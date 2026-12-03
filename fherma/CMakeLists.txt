# GENERATED for polynomial-multiplication/negacyclic-batched@1.0.0. Do not edit -
# `fherma implementation init --update` rewrites it.
#
# Edited from the generated CUDA CMakeLists in four places, all marked below.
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

# The GPU to build for, left as the generated file had it: sm_89 is the NVIDIA
# L40S the generated comment names for the runners. Override with
# -DFHERMA_CUDA_ARCH=sm_90 for another card. -arch= covers only the one
# architecture, so a card older than sm_89 will not load the binary.
set(FHERMA_CUDA_ARCH sm_89 CACHE STRING "nvcc -arch value")

# EDIT 1 of 4: the repository root, for include/ and src/cuda/.
get_filename_component(SWI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# EDIT 2 of 4: the engine joins the build. swi_engine_lib.cpp includes
# swi_ntt32.cu with its benchmark `main` renamed out of the way, so the kernels
# measured here are the kernels the repository benchmarks.
add_executable(solution
  main.cpp
  solve.cu
  ${SWI_ROOT}/src/cuda/swi_engine_lib.cpp)

target_include_directories(solution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${SWI_ROOT}/include
  ${SWI_ROOT}/src/cuda)

set_target_properties(solution PROPERTIES
  CUDA_ARCHITECTURES OFF
  CUDA_SEPARABLE_COMPILATION ON)

# EDIT 3 of 4: no -dlto. The generated file carries it because cuPQC's device
# objects need it; nothing here does, and device LTO only lengthens the link.
target_compile_options(solution PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-arch=${FHERMA_CUDA_ARCH}>)

# EDIT 4 of 4: GMP, the engine's only external dependency. It derives the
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
