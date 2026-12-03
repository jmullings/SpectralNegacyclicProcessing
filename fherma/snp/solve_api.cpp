#include "solve_api.h"

#include <cstdio>
#include <memory>
#include <vector>

#include "swi_engine.h"

struct snp_state {
    swi_engine* engine = nullptr;
    int B = 0, N = 0, L = 0;
};

extern "C" {

snp_state* snp_init(uint32_t B, uint32_t N, uint32_t W, uint32_t L,
                    const uint32_t* q) {
    if (!q) {
        std::fprintf(stderr, "[snp] snp_init: q is null\n");
        return nullptr;
    }
    std::unique_ptr<snp_state> s(new snp_state);
    s->B = static_cast<int>(B);
    s->N = static_cast<int>(N);
    s->L = static_cast<int>(L);
    s->engine = swi_engine_create(s->B, s->N, static_cast<int>(W), s->L, q);
    if (!s->engine) return nullptr;
    return s.release();
}

void snp_h2d(snp_state* s, const uint32_t* a, const uint32_t* b) {
    if (!s || !s->engine) return;
    swi_engine_h2d(s->engine, a, b);
}

void snp_run(snp_state* s) {
    if (!s || !s->engine) return;
    swi_engine_run(s->engine);
}

// The engine publishes no barrier: its d2h is the synchronisation point, and it
// may be called once per run because it owns the copy back. So this bar de-livers
// into a full-size sink, consuming nothing the caller still wants. A short sink
// would be a heap overflow, not a cheap sync.
void snp_sync(snp_state* s) {
    if (!s || !s->engine) return;
    std::vector<uint32_t> sink(static_cast<size_t>(s->B) * s->N * s->L);
    swi_engine_d2h(s->engine, sink.data());
}

void snp_d2h(snp_state* s, uint32_t* c) {
    if (!s || !s->engine || !c) return;
    swi_engine_d2h(s->engine, c);
}

int snp_rns_limbs(const snp_state* s) {
    return (s && s->engine) ? swi_engine_rns_limbs(s->engine) : 0;
}

uint64_t snp_product_elements(const snp_state* s) {
    if (!s || !s->engine) return 0;
    return static_cast<uint64_t>(s->B) * static_cast<uint64_t>(s->N);
}

void snp_free(snp_state* s) {
    if (!s) return;
    swi_engine_destroy(s->engine);
    delete s;
}

}  // extern "C"
