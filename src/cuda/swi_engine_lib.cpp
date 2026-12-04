// The engine, built as a library instead of the benchmark binary.
//
// swi_ntt32.cu is a single translation unit: the kernels, the host driver, and
// a `main` that runs the benchmark matrix. A host that wants the engine — the
// FHERMA solution under fherma/ is one — would otherwise have to reimplement
// the arithmetic or fork the file, and a fork is how two copies of a kernel
// come to disagree.
//
// So this file is the whole difference: it includes the engine with `main`
// renamed out of the way and links nothing of the benchmark. What is left is
// the `extern "C"` facade declared in swi_ntt32.cu, which is a thin wrapper
// over the same `swi_ctx_init`, `swi_h2d`, `swi_execute` and `swi_d2h` the
// benchmark calls.
//
// `main` is defined at file scope and named once, so a macro is enough to take
// it out of the way. The renamed symbol is never called.
//
// SWI_LIBRARY_ONLY also drops the benchmark driver and every GMP-only helper
// (the independent verifier, the q resolver, the sampling reference). They are
// development tools, and the submitted target must build where GMP is not
// installed — the FHERMA runner image carries nvcc and build-essential, not
// libgmp-dev. The setup path uses include/swi_bigint.h instead.
#define SWI_LIBRARY_ONLY 1
#define main swi_ntt32_benchmark_main
#include "swi_ntt32.cu"
#undef main

// The facade is all this object exports. Nothing here refers to the renamed
// `main`, so a host that links this library gets the engine and no benchmark.
