# A build-check image for the negacyclic-batched CUDA engine.
#
# This is NOT the FHERMA runtime image. FHERMA selects images from its own
# catalogue by digest (see https://www.fherma.io/docs/runners-and-images); a
# Dockerfile is not something a submission can carry. This image exists so the
# engine's CUDA translation unit and the fherma/ harness can be compiled from
# this repository on machines without a local CUDA toolkit, which is the only
# thing it proves. It contains no GPU and has never run a kernel.
#
# Build from the repository root:
#   docker buildx build --platform linux/amd64 \
#       -f docker/Dockerfile -t IMAGE --push .
#
# Compiling CUDA for amd64 under emulation is slow: expect tens of minutes.

# ---------------------------------------------------------------------------
# Stage 1: build
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        libgmp-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# The engine and the harness only, so a change to a certificate or a notebook
# does not invalidate the CUDA compile.
COPY include/ include/
COPY src/ src/
COPY fherma/ fherma/

# Target architectures, in the form nvcc accepts as a CUDA_ARCHITECTURES list.
# A `-real` entry emits a cubin for that card; `-virtual` emits PTX that a
# later card JITs on load. The default below therefore ships an sm_89 cubin
# (the L40S the generated file names) plus sm_100 PTX, which a Blackwell card
# JITs. Confirmed with `cuobjdump --list-elf` / `--list-ptx` on the objects:
# one sm_89 cubin, one sm_100 PTX. Use `100-real` to ship a Blackwell cubin.
# Override with
#   --build-arg FHERMA_CUDA_ARCH_LIST="89-real;100-real"
ARG FHERMA_CUDA_ARCH_LIST="89-real;100-virtual"

# fherma/fherma.toml carries the build command the platform runs. Running the
# same command here is what makes this image a check of the real build.
RUN cmake -S fherma -B fherma/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DFHERMA_CUDA_ARCH_LIST="${FHERMA_CUDA_ARCH_LIST}" \
    && cmake --build fherma/build --parallel "$(nproc)"

# ---------------------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------------------
# Only what the binary needs at run time: no nvcc, no CMake, no source.
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgmp10 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /solution

COPY --from=build /src/fherma/build/solution ./solution

# The binary takes one point directory as its argument. Supply one at run time:
#   docker run --rm --gpus all -v /path/to/point:/point ghcr.io/jmullings/... /point
ENTRYPOINT ["/solution/solution"]
