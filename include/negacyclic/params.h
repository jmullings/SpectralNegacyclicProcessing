// Copyright 2024 The negacyclic-batched contributors
// SPDX-License-Identifier: Apache-2.0
//
// Runtime parameters for negacyclic-batched@1.0.0: coefficient width W, limb
// count L, the coefficient modulus q, its 2N-th root of unity psi, and the set
// of RNS word primes used by the transform engine.

#ifndef NEGACYCLIC_PARAMS_H_
#define NEGACYCLIC_PARAMS_H_

#include <cstdint>
#include <string>
#include <vector>

#include <gmp.h>

namespace nb {

// Number of 32-bit little-endian limbs for a W-bit coefficient.
inline int limbs_for_width(int W) { return (W + 31) / 32; }

struct Problem {
    int N = 0;  // polynomial dimension, a power of two
    int W = 0;  // coefficient width in bits
    int L = 0;  // limb count, ceil(W / 32)

    size_t words_per_poly() const { return (size_t)N * (size_t)L; }
    size_t bytes_per_poly() const { return words_per_poly() * sizeof(uint32_t); }
    // Raw payload of a batch: three tensors (A, B, C), excluding scratch.
    size_t batch_bytes(int B) const { return 3 * (size_t)B * bytes_per_poly(); }

    std::string describe() const;
};

// Validation shared by every entry point.
bool validate_problem(const Problem& p, std::string* error);

// q = largest prime <= 2^W - 2 with q = 1 (mod 2N).
bool find_negacyclic_prime(const Problem& p, mpz_t q);

struct RnsParams {
    int K = 0;                                  // number of word primes
    std::vector<uint64_t> primes;               // word primes, descending
    std::vector<uint32_t> p_inv_neg;            // -p^{-1} mod 2^32
    std::vector<uint64_t> barrett_mu;           // floor(2^64 / p)
    std::vector<uint64_t> alpha_r;              // floor(2^50 / p)
    std::vector<uint64_t> yr_mont;              // (P/p)^{-1} mod p, R-scaled
    std::vector<uint16_t> p_tilde_u16;          // P mod q, as u16 limbs
    std::vector<uint16_t> bias_u16;             // q*K, as u16 limbs
    int u16_words = 0;                          // ceil(W / 16)
    uint64_t product_mod_2_50 = 0;              // P mod 2^50
};

// Builds the RNS word-prime set together with the CRT lookup tables.
//
// K is the smallest count such that the product of the primes exceeds
// 2 * N * (q-1)^2 * 2^10; the extra 10 bits keep the 50-bit Crandall quotient
// exact for every sum of N products.
bool build_rns_params(const Problem& p, const mpz_t q, RnsParams* out, std::string* error);

}  // namespace nb

#endif  // NEGACYCLIC_PARAMS_H_
