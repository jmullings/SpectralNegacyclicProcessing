// The engine behind the FHERMA answer, reachable from a host process.
//
// fherma/solve.cu is the same code in the shape the platform's harness links
// against: fherma::Point and fherma::Inputs, built by main.cpp, thrown away with
// the process. Here the parameters arrive as loose scalars and the planes as raw
// word arrays, so a driver can hold the state across many points and time one
// call at a time.
//
// Nothing below computes anything. Every entry point forwards to the engine in
// src/cuda/, the same functions fherma/solve.cu calls, so a timing taken here is
// a timing of the submitted answer and not of a second copy of it.
#ifndef SNP_SOLVE_API_H
#define SNP_SOLVE_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct snp_state snp_state;

// Allocates and tabulates everything that depends only on (B, N, W, L, q).
// `q` is L little-endian u32 words. NULL on failure, with a message on stderr.
snp_state* snp_init(uint32_t B, uint32_t N, uint32_t W, uint32_t L,
                    const uint32_t* q);

// Uploads one case. Each plane is B*N*L words.
void snp_h2d(snp_state* s, const uint32_t* a, const uint32_t* b);

// The multiplication alone: the call the platform scores. It queues
// asynchronously, so snp_sync is where a clock around it stops.
void snp_run(snp_state* s);

// Blocks until everything snp_run queued has finished. Without this, timing
// snp_run would time the queueing and the wait would land in snp_d2h.
void snp_sync(snp_state* s);

// Downloads the answer: B*N*L words into `c`. This is the only call that brings
// coefficients back, so a driver either takes the answer here or takes a time.
void snp_d2h(snp_state* s, uint32_t* c);

// The K the engine chose, and the coefficient count of one answer plane.
int snp_rns_limbs(const snp_state* s);
uint64_t snp_product_elements(const snp_state* s);

void snp_free(snp_state* s);

#ifdef __cplusplus
}
#endif

#endif  // SNP_SOLVE_API_H
