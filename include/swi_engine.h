// The engine's library interface.
//
// swi_ntt32.cu is the implementation; src/cuda/swi_engine_lib.cpp builds it as
// a library. This header is the contract between the two, in C so that it can
// be included from CUDA, C++ or a plain C host.
//
// The split is the one the pipeline already has:
//
//     create   everything that depends on (B, N, W, q) and not on the data
//     h2d      the two coefficient planes, B*N*L little-endian u32 words
//     run      the multiplication
//     d2h      the answer coeffcient plane, B*N*L little-endian u32 words
//     destroy  every allocation create made
//
// A host that separates them the way the benchmark does gets the same number
// the benchmark reports; a host that folds h2d and d2h into run gets a number
// that includes the transfer, which is a different number and should be
// reported as one.
#ifndef SWI_ENGINE_H
#define SWI_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct swi_engine swi_engine;

// Allocates and tabulates everything that depends only on (B, N, W, L, q).
// `q_limbs` is L little-endian u32 words, most significant word last, with no
// bits set at or above W. `L` must equal ceil(W/32).
//
// Returns NULL, with a message on stderr, when the point is outside the
// envelope this build was compiled for or when the parameters disagree with
// each other. A NULL return leaks nothing.
swi_engine* swi_engine_create(int B, int N, int W, int L,
                              const uint32_t* q_limbs);

// Upload both coefficient planes. Each is B*N*L words, coefficient j of batch
// element b at word offset (b*N + j)*L.
void swi_engine_h2d(swi_engine* e, const uint32_t* a, const uint32_t* b);

// The multiplication, and nothing else: encode, twist, forward NTT, pointwise
// product, inverse NTT, inverse twist, CRT fold to canonical [0, q) words. The
// answer lands in the engine's output plane, ready for swi_engine_d2h. Queues
// asynchronously; d2h is the synchronisation point.
void swi_engine_run(swi_engine* e);

// Download the answer plane: B*N*L words, canonical and reduced mod q.
void swi_engine_d2h(swi_engine* e, uint32_t* c);

// The number of RNS limbs the engine chose, K, with prod(p_r) > 2*N*(q-1)^2.
// Informational: it is what the per-point arithmetic cost is linear in.
int swi_engine_rns_limbs(const swi_engine* e);

void swi_engine_destroy(swi_engine* e);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SWI_ENGINE_H
