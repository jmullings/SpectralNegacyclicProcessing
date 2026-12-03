// Copyright 2024 The negacyclic-batched contributors
// SPDX-License-Identifier: Apache-2.0
//
// Parameter derivation for negacyclic-batched@1.0.0.
//
// This is pure host code and is shared by the CUDA engine, the CPU reference
// and the verifier, so that every one of them derives exactly the same q, the
// same transform roots and the same RNS word-prime set.

#include "negacyclic/params.h"

#include <algorithm>
#include <cstdio>

#include "negacyclic/modular.h"
#include "negacyclic/wide_mod.h"

namespace nb {
namespace {

// Guards against pathological parameters that would make the reference
// implementation run for hours. The CUDA engine has its own, tighter limits.
constexpr int kMaxDim = 1 << 20;
constexpr int kMinDim = 8;

bool is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

// Walks the primes p = 1 (mod 2N) downwards from `start`.
bool next_word_prime(uint64_t start, int N, uint64_t* out) {
    const uint64_t step = (uint64_t)2 * (uint64_t)N;
    if (start < step) return false;
    uint64_t candidate = start - ((start - 1) % step);
    for (int attempt = 0; attempt < 4096; ++attempt) {
        if (candidate < step) return false;
        if (is_prime_u64(candidate)) {
            *out = candidate;
            return true;
        }
        candidate -= step;
    }
    return false;
}

// Largest prime below 2^30 with p = 1 (mod 2N). Keeping every word prime below
// 2^30 is what lets the encode stage accumulate into 16-bit planes and the
// Crandall quotient stay exact in 50 bits.
bool highest_word_prime(int N, uint64_t* out) {
    const uint64_t step = (uint64_t)2 * (uint64_t)N;
    uint64_t k = ((1ULL << 30) - 2ULL) / step;
    while (k > 0) {
        if (next_word_prime(k * step + 1ULL, N, out)) return true;
        k = (k > 64) ? k - 64 : 0;
    }
    return false;
}

}  // namespace

std::string Problem::describe() const {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), "N=%d W=%d L=%d (%.2f MiB per polynomial)",
                  N, W, L, (double)bytes_per_poly() / (1024.0 * 1024.0));
    return std::string(buffer);
}

bool validate_problem(const Problem& p, std::string* error) {
    auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return false;
    };
    if (!is_power_of_two(p.N)) return fail("N must be a power of two");
    if (p.N < kMinDim || p.N > kMaxDim) return fail("N is outside the supported range");
    if (p.W < 32 || p.W > 8192) return fail("W must be in [32, 8192]");
    if (p.L != limbs_for_width(p.W)) return fail("L must equal ceil(W / 32)");
    if (error != nullptr) error->clear();
    return true;
}

bool find_negacyclic_prime(const Problem& p, mpz_t q) {
    // q is the largest prime <= 2^W - 2 with q = 1 (mod 2N), so that the ring
    // admits a primitive 2N-th root of unity and every coefficient stays
    // strictly below 2^W.
    mpz_t limit, step, candidate;
    mpz_inits(limit, step, candidate, nullptr);
    mpz_set_ui(limit, 1);
    mpz_mul_2exp(limit, limit, (mp_bitcnt_t)p.W);
    mpz_sub_ui(limit, limit, 2);
    mpz_set_ui(step, (unsigned long)p.N * 2UL);

    bool found = false;
    for (int attempt = 0; attempt < 1000000; ++attempt) {
        // candidate = limit - ((limit - 1) mod step), the largest value
        // congruent to 1 modulo 2N that is not greater than limit.
        mpz_sub_ui(candidate, limit, 1);
        mpz_tdiv_r(candidate, candidate, step);
        mpz_sub(candidate, limit, candidate);
        if (mpz_cmp_ui(candidate, 1) <= 0) break;
        if (mpz_probab_prime_p(candidate, 25) > 0) {
            mpz_set(q, candidate);
            found = true;
            break;
        }
        mpz_sub_ui(limit, candidate, 1);
    }

    mpz_clears(limit, step, candidate, nullptr);
    return found;
}

bool build_rns_params(const Problem& p, const mpz_t q, RnsParams* out, std::string* error) {
    auto fail = [error](const std::string& message) {
        if (error != nullptr) *error = message;
        return false;
    };

    out->u16_words = (p.W + 15) / 16;

    // The word primes must multiply to more than 2 * N * (q - 1)^2 with a
    // 2^10 headroom factor: each CRT accumulate sums at most N products of
    // residues below 2^30, and the 50-bit Crandall quotient must stay exact.
    mpz_t qm1, need;
    mpz_inits(qm1, need, nullptr);
    mpz_sub_ui(qm1, q, 1);
    mpz_mul(need, qm1, qm1);
    mpz_mul_ui(need, need, (unsigned long)p.N * 2UL);
    mpz_mul_2exp(need, need, 10);

    std::vector<uint64_t> primes;
    mpz_t product;
    mpz_init_set_ui(product, 1);
    uint64_t ceiling = 0;
    bool ok = highest_word_prime(p.N, &ceiling);
    while (ok && mpz_cmp(product, need) <= 0) {
        uint64_t prime = 0;
        if (!next_word_prime(ceiling, p.N, &prime)) {
            ok = false;
            break;
        }
        primes.push_back(prime);
        mpz_mul_ui(product, product, (unsigned long)prime);
        ceiling = prime - 1;  // strictly below the prime just taken
        if (primes.size() > 512) {
            ok = false;
            break;
        }
    }
    mpz_clears(qm1, need, product, nullptr);
    if (!ok) return fail("could not find enough RNS word primes");

    out->K = (int)primes.size();
    out->primes = primes;
    out->p_inv_neg.resize(primes.size());
    out->barrett_mu.resize(primes.size());
    out->alpha_r.resize(primes.size());
    out->yr_mont.resize(primes.size());

    for (size_t r = 0; r < primes.size(); ++r) {
        const uint32_t pr = (uint32_t)primes[r];
        out->p_inv_neg[r] = compute_p_inv_neg(pr);
        // floor(2^64 / p) built without forming 2^64.
        out->barrett_mu[r] = (uint64_t)(~(unsigned __int128)0 / (unsigned __int128)pr);
        out->alpha_r[r] = ((uint64_t)1 << 50) / (uint64_t)pr;
    }

    // P = prod(primes). Reconstruction needs P mod q, P mod 2^50 for the
    // Crandall quotient, and y_r = (P/p_r)^{-1} mod p_r for rescaled CRT.
    mpz_t P, Pmodq, partial;
    mpz_inits(P, Pmodq, partial, nullptr);
    mpz_set_ui(P, 1);
    for (uint64_t prime : primes) mpz_mul_ui(P, P, (unsigned long)prime);
    mpz_tdiv_r(Pmodq, P, q);

    auto to_u16_limbs = [](const mpz_t value, int words, std::vector<uint16_t>* limbs) {
        limbs->assign((size_t)words, 0);
        mpz_t tmp;
        mpz_init_set(tmp, value);
        for (int i = 0; i < words; ++i) {
            (*limbs)[(size_t)i] = (uint16_t)(mpz_get_ui(tmp) & 0xFFFFUL);
            mpz_tdiv_q_2exp(tmp, tmp, 16);
        }
        mpz_clear(tmp);
    };

    to_u16_limbs(Pmodq, out->u16_words, &out->p_tilde_u16);

    // y_r = (P/p_r)^{-1} mod p_r, stored in Montgomery form with R = 2^32.
    for (size_t r = 0; r < primes.size(); ++r) {
        const uint64_t pr = primes[r];
        mpz_divexact_ui(partial, P, (unsigned long)pr);
        mpz_t pr_mpz, val, inv_mpz;
        mpz_inits(pr_mpz, val, inv_mpz, nullptr);
        mpz_set_ui(pr_mpz, (unsigned long)pr);
        mpz_tdiv_r(val, partial, pr_mpz);
        mpz_invert(inv_mpz, val, pr_mpz);
        const uint64_t inverse = mpz_get_ui(inv_mpz);
        // R mod p = 2^32 mod p, then y_r * R mod p.
        const uint64_t r_mod = (1ULL << 32) % pr;
        out->yr_mont[r] = mulmod_small(inverse % pr, r_mod % pr, pr) % pr;
        mpz_clears(pr_mpz, val, inv_mpz, nullptr);
    }

    // P mod 2^50, folded limb by limb so that every intermediate stays below
    // 2^50 and plain uint64 arithmetic is exact.
    out->product_mod_2_50 = 1;
    for (uint64_t prime : primes) out->product_mod_2_50 = (out->product_mod_2_50 * prime) & ((1ULL << 50) - 1);

    // The CRT bias q*K keeps the accumulated 16-bit planes non-negative.
    mpz_t bias;
    mpz_init(bias);
    mpz_mul_ui(bias, q, (unsigned long)out->K);
    to_u16_limbs(bias, out->u16_words, &out->bias_u16);

    mpz_clears(P, Pmodq, partial, bias, nullptr);
    if (error != nullptr) error->clear();
    return true;
}

}  // namespace nb
