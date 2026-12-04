// The answer: the repository's engine, behind the platform's signature.
//
// Everything measured here runs in src/cuda/swi_ntt32.cu. This file only moves
// the point and the case across the boundary: init builds the engine for the
// point (modulus, transform roots, RNS primes, device buffers), h2d copies a
// case up, run executes it, d2h copies the coefficients back.
#include "fherma.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "swi_engine.h"

namespace {

struct State {
    swi_engine* engine = nullptr;
    int B = 0, N = 0, L = 0, K = 0;
};

}  // namespace

// Once per point, and not measured. The point fixes q, so the engine can be
// built here: the RNS primes, the twists and the device buffers are derived
// from (B, N, W, q) alone and never depend on the coefficients.
void* fherma_init(const fherma::Point& p) {
    const int B = static_cast<int>(p.B);
    const int N = static_cast<int>(p.N);
    const int W = static_cast<int>(p.W);
    const int L = static_cast<int>(p.L);

    // The signature derives L as (W + 31) / 32, which is the engine's own limb
    // count; check it rather than assume the two conventions still agree.
    if (p.q.shape.size() != 1 || p.q.count() != L) {
        throw std::runtime_error("q is not a tensor of L words: expected " +
                                 std::to_string(L) + ", got " +
                                 std::to_string(p.q.count()));
    }

    State* st = new State();
    st->B = B;
    st->N = N;
    st->L = L;
    st->engine = swi_engine_create(B, N, W, L, p.q.data.data());
    if (st->engine == nullptr) {
        delete st;
        throw std::runtime_error("engine rejected the point: B=" +
                                 std::to_string(B) + " N=" + std::to_string(N) +
                                 " W=" + std::to_string(W) + " L=" +
                                 std::to_string(L));
    }
    st->K = swi_engine_rns_limbs(st->engine);
    return st;
}

// Optional, and not the score. Copies the case into the device buffers that run
// will read.
void fherma_h2d(void* state, const fherma::Inputs& in) {
    State* st = static_cast<State*>(state);
    const int64_t want = static_cast<int64_t>(st->B) * st->N * st->L;
    if (in.a.count() != want || in.b.count() != want) {
        throw std::runtime_error("case is not B x N x L: expected " +
                                 std::to_string(want) + " words per operand");
    }
    swi_engine_h2d(st->engine, in.a.data.data(), in.b.data.data());
}

// The answer. This is measured, and it is the only thing measured.
fherma::Outputs fherma_run(void* state, const fherma::Inputs& in) {
    (void)in;  // the case is already on the device, copied by fherma_h2d
    State* st = static_cast<State*>(state);
    swi_engine_run(st->engine);
    return fherma::Outputs{};  // the coefficients are still on the device
}

// Optional, and not the score. Brings the coefficients back and shapes them.
//
// The copy lands directly in the harness's output tensor. An earlier version
// copied device -> State::c -> answer.c, which is two passes over 1.84 GB at
// the ranked point: the second is host-to-host and is charged to d2h_s, whose
// challenge limit is 0.25 s. One device-to-host copy is the whole transfer.
fherma::Outputs fherma_d2h(void* state, fherma::Outputs answer) {
    State* st = static_cast<State*>(state);
    answer.c.shape = {st->B, st->N, st->L};
    answer.c.data.resize(static_cast<size_t>(st->B) * st->N * st->L);
    swi_engine_d2h(st->engine, answer.c.data.data());
    return answer;
}

// Reported beside every case. Read from host state only, so asking for it never
// costs a device round trip.
std::vector<std::pair<std::string, double>> fherma_metrics(void* state) {
    State* st = static_cast<State*>(state);
    return {{"rns_limbs", static_cast<double>(st->K)},
            {"product_elements",
             static_cast<double>(st->B) * st->N}};
}

void fherma_free(void* state) {
    State* st = static_cast<State*>(state);
    if (st == nullptr) return;
    swi_engine_destroy(st->engine);
    delete st;
}
