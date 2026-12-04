// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jason Mullings
//
// swi_common.h — shared host-side helpers for the SWI NTT32 engine.
//
// Included by swi_ntt32.cu and by the CPU-only tests. It contains no device
// code, so it also compiles with a plain host compiler when CUDA is absent
// (define SWI_HOST_ONLY).
//
// Spec: FHERMA polynomial-multiplication/negacyclic-batched@1.0.0

#ifndef SWI_COMMON_H
#define SWI_COMMON_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// GMP is a development-machine convenience: the standalone benchmark and the
// CPU tests use it as an independent reference. The submitted solution must
// build without it — the FHERMA runner image (fherma/cupqc) carries CUDA and
// build-essential, not libgmp-dev — so it is detected rather than required,
// and SWI_LIBRARY_ONLY (set by swi_engine_lib.cpp) excludes every helper that
// needs it. The setup path itself uses swi_bigint.h and never touches GMP.
#if !defined(SWI_USE_GMP)
#if !defined(SWI_NO_GMP) && defined(__has_include)
#if __has_include(<gmp.h>)
#define SWI_USE_GMP 1
#endif
#endif
#endif
#ifndef SWI_USE_GMP
#define SWI_USE_GMP 0
#endif

#if SWI_USE_GMP && !defined(SWI_LIBRARY_ONLY)
#define SWI_GMP_HELPERS 1
#include <gmp.h>
#else
#define SWI_GMP_HELPERS 0
#endif

#include "swi_bigint.h"

#if !defined(SWI_HOST_ONLY) && defined(__CUDACC__)
#include <cuda_runtime.h>
#define SWI_HD __host__
#else
#ifndef SWI_HOST_ONLY
#define SWI_HOST_ONLY 1
#endif
#define SWI_HD
#endif

// ---------------------------------------------------------------------------
// CUDA_CHK — every CUDA runtime call in the engine goes through this, so a
// failed launch is reported with the source site instead of silently
// producing a wrong coefficient.
// ---------------------------------------------------------------------------
#ifdef SWI_HOST_ONLY
#define CUDA_CHK(call)                                                        \
    do {                                                                      \
        (void)sizeof(call);                                                   \
        fprintf(stderr, "CUDA_CHK: host-only build, %s:%d\n", __FILE__,       \
                __LINE__);                                                    \
        exit(1);                                                              \
    } while (0)
#else
#define CUDA_CHK(call)                                                        \
    do {                                                                      \
        cudaError_t _e_ = (call);                                             \
        if (_e_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e_));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)
#endif

// ---------------------------------------------------------------------------
// MpzBox — RAII mpz_t
// ---------------------------------------------------------------------------
#if SWI_GMP_HELPERS
struct MpzBox {
    mpz_t v;
    MpzBox() { mpz_init(v); }
    explicit MpzBox(unsigned long x) { mpz_init_set_ui(v, x); }
    ~MpzBox() { mpz_clear(v); }
    MpzBox(const MpzBox& o) { mpz_init_set(v, o.v); }
    MpzBox& operator=(const MpzBox& o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
};
#endif  // SWI_GMP_HELPERS

// ---------------------------------------------------------------------------
// SHAKE256 — deterministic, platform-independent sampling
// ---------------------------------------------------------------------------
static const uint64_t SWI_K_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

static const unsigned SWI_K_ROTC[24] = {1,  3,  6,  10, 15, 21, 28, 36,
                                        45, 55, 2,  14, 27, 41, 56, 8,
                                        25, 43, 62, 18, 39, 61, 20, 44};

static const int SWI_K_PILN[24] = {10, 7,  11, 17, 18, 3,  5,  16,
                                   8,  21, 24, 4,  15, 23, 19, 13,
                                   12, 2,  20, 14, 22, 9,  6,  1};

static inline uint64_t swi_rotl64(uint64_t x, unsigned n) {
    return n ? ((x << n) | (x >> (64 - n))) : x;
}

static inline void swi_keccak_f1600(uint64_t st[25]) {
    for (int r = 0; r < 24; ++r) {
        uint64_t bc[5];
        for (int i = 0; i < 5; ++i)
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i + 4) % 5] ^ swi_rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = SWI_K_PILN[i];
            bc[0] = st[j];
            st[j] = swi_rotl64(t, SWI_K_ROTC[i]);
            t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i)
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= SWI_K_RC[r];
    }
}

static inline std::vector<uint8_t> shake256(const std::string& msg,
                                            size_t out_len) {
    const size_t RATE = 136;
    uint64_t st[25] = {0};
    size_t pos = 0;
    for (uint8_t b : msg) {
        st[pos / 8] ^= ((uint64_t)b) << (8 * (pos % 8));
        if (++pos == RATE) {
            swi_keccak_f1600(st);
            pos = 0;
        }
    }
    st[pos / 8] ^= 0x1FULL << (8 * (pos % 8));
    st[(RATE - 1) / 8] ^= 0x80ULL << (8 * ((RATE - 1) % 8));
    swi_keccak_f1600(st);

    std::vector<uint8_t> out;
    out.reserve(out_len);
    size_t rem = out_len;
    while (rem > 0) {
        size_t take = std::min(rem, RATE);
        for (size_t i = 0; i < take; ++i)
            out.push_back((uint8_t)((st[i / 8] >> (8 * (i % 8))) & 0xFF));
        rem -= take;
        if (rem > 0) swi_keccak_f1600(st);
    }
    return out;
}

#if SWI_GMP_HELPERS
// ---------------------------------------------------------------------------
// find_negacyclic_prime_gmp
//   q = the largest prime below 2^W with q = 1 (mod 2N). Mirrors the
//   specification's derivation of q from (N, W).
// ---------------------------------------------------------------------------
static inline void find_negacyclic_prime_gmp(mpz_t q_out, int N, int W) {
    unsigned long step = (unsigned long)(2 * N);
    MpzBox limit;
    mpz_set_ui(limit.v, 1);
    mpz_mul_2exp(limit.v, limit.v, (mp_bitcnt_t)W);
    mpz_sub_ui(limit.v, limit.v, 2);
    unsigned long rem = mpz_fdiv_ui(limit.v, step);
    mpz_sub_ui(q_out, limit.v, rem);
    mpz_add_ui(q_out, q_out, 1);
    while (mpz_probab_prime_p(q_out, 25) == 0) mpz_sub_ui(q_out, q_out, step);
}

// ---------------------------------------------------------------------------
// is_primitive_2n_root
//   z is a primitive 2N-th root of unity mod q iff
//     z^N  == q-1   (order is even, so z^N is the unique order-2 element)
//     z^2N == 1     (order divides 2N)
//     z^(2N/r) != 1 for every prime r | 2N   (order is not a proper divisor)
//   The usual "quadratic non-residue" shortcut only gives z^((q-1)/2) = -1,
//   which does not pin the order to 2N. The explicit test does.
// ---------------------------------------------------------------------------
static bool is_primitive_2n_root(const mpz_t z, const mpz_t q, int N) {
    const unsigned long order = (unsigned long)2 * (unsigned long)N;
    MpzBox qm1, t;
    mpz_sub_ui(qm1.v, q, 1);

    mpz_powm_ui(t.v, z, (unsigned long)N, q);
    if (mpz_cmp(t.v, qm1.v) != 0) return false;

    mpz_powm_ui(t.v, z, order, q);
    if (mpz_cmp_ui(t.v, 1) != 0) return false;

    unsigned long m = order;
    for (unsigned long r = 2; r * r <= m; ++r) {
        if (m % r != 0) continue;
        while (m % r == 0) m /= r;
        mpz_powm_ui(t.v, z, order / r, q);
        if (mpz_cmp_ui(t.v, 1) == 0) return false;
    }
    if (m > 1) {
        mpz_powm_ui(t.v, z, order / m, q);
        if (mpz_cmp_ui(t.v, 1) == 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// find_primitive_2n_root_gmp — a *guaranteed* primitive 2N-th root.
//   q - 1 = 2N * cofactor, so base^cofactor always lies in the subgroup of
//   order dividing 2N, but it may land on a proper divisor. Candidates are
//   therefore verified with is_primitive_2n_root and rejected until one
//   passes; the function returns false rather than yield an unverified root.
//   Many bases are scanned because a single base can land in a small
//   subgroup repeatedly.
// ---------------------------------------------------------------------------
static bool find_primitive_2n_root_gmp(mpz_t zeta_out, const mpz_t q, int N) {
    const unsigned long order = (unsigned long)2 * (unsigned long)N;
    MpzBox cofactor;
    {
        MpzBox qm1;
        mpz_sub_ui(qm1.v, q, 1);
        if (mpz_fdiv_ui(qm1.v, order) != 0) return false;
        mpz_fdiv_q_ui(cofactor.v, qm1.v, order);  // (q-1)/order, may exceed 64 bits
    }

    MpzBox base, cand;
    for (unsigned long b = 2; b < 200000; ++b) {
        mpz_set_ui(base.v, b);
        mpz_powm(cand.v, base.v, cofactor.v, q);
        if (mpz_cmp_ui(cand.v, 1) == 0) continue;
        if (is_primitive_2n_root(cand.v, q, N)) {
            mpz_set(zeta_out, cand.v);
            return true;
        }
    }
    return false;
}
#endif  // SWI_GMP_HELPERS

// ---------------------------------------------------------------------------
// Limb helpers — coefficients are little-endian u32 limbs, L per coefficient.
// ---------------------------------------------------------------------------
static inline int swi_limb_count(int W) { return (W + 31) / 32; }

static inline uint32_t swi_top_limb_mask(int W) {
    int rem_bits = W % 32;
    return (rem_bits == 0) ? 0xFFFFFFFFU : ((1U << rem_bits) - 1U);
}

#if SWI_GMP_HELPERS
static inline void swi_import_limbs(mpz_t out, const uint32_t* limbs, int L) {
    mpz_import(out, (size_t)L, -1, 4, -1, 0, limbs);
}

static inline void swi_export_limbs(uint32_t* limbs, int L, const mpz_t in) {
    size_t count = 0;
    memset(limbs, 0, sizeof(uint32_t) * (size_t)L);
    mpz_export(limbs, &count, -1, 4, -1, 0, in);
    // mpz_export writes nothing for zero and truncates at L words; callers pass
    // an in-range value so `count <= L` always holds here.
    (void)count;
}
#endif  // SWI_GMP_HELPERS

#if SWI_GMP_HELPERS
// ---------------------------------------------------------------------------
// sample_det_uniform_limbs — deterministic operands in [0, q)
// ---------------------------------------------------------------------------
static std::vector<uint32_t> sample_det_uniform_limbs(int N, int W,
                                                      const mpz_t q,
                                                      const std::string& label) {
    const int L = swi_limb_count(W);
    const uint32_t top_mask = swi_top_limb_mask(W);
    std::vector<uint32_t> out;
    out.reserve((size_t)N * (size_t)L);

    int count = 0, block_idx = 0;
    MpzBox g;
    std::vector<uint32_t> words((size_t)L);
    while (count < N) {
        int batch_c = std::min(N - count + 16, 16384);
        std::string tag = "negacyclic-v1/" + std::to_string(N) + "/" +
                          std::to_string(W) + "/" + label + "/" +
                          std::to_string(block_idx++);
        auto raw = shake256(tag, (size_t)batch_c * (size_t)L * 4);
        for (int c = 0; c < batch_c && count < N; ++c) {
            size_t base = (size_t)c * (size_t)L * 4;
            for (int wi = 0; wi < L; ++wi) {
                size_t off = base + (size_t)wi * 4;
                uint32_t v = (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) |
                             ((uint32_t)raw[off + 2] << 16) |
                             ((uint32_t)raw[off + 3] << 24);
                if (wi == L - 1) v &= top_mask;
                words[(size_t)wi] = v;
            }
            swi_import_limbs(g.v, words.data(), L);
            if (mpz_cmp(g.v, q) < 0) {
                out.insert(out.end(), words.begin(), words.end());
                ++count;
            }
        }
    }
    return out;
}
#endif  // SWI_GMP_HELPERS

#if SWI_GMP_HELPERS
// ---------------------------------------------------------------------------
// verify_8_random_roots_gmp — 8-point evaluation cross-check of c = a*b.
//   Samples 8 deterministic points z and checks c(z) == a(z)*b(z) mod q.
//   This is a randomised consistency check: it detects structural errors (bad
//   CRT, wrong twiddle indexing, wrong final reduction) with overwhelming
//   probability, but it is NOT a deterministic full-coefficient oracle. Full
//   exactness at the benchmark points is proven separately by
//   tests/test_exactness_gmp.cpp, which runs schoolbook GMP multiplication.
// ---------------------------------------------------------------------------
static bool verify_8_random_roots_gmp(const uint32_t* a, const uint32_t* b,
                                      const uint32_t* c, int N, int W,
                                      const mpz_t q, int n_points = 8,
                                      uint64_t seed = 0x5357494E545432ULL) {
    const int L = swi_limb_count(W);
    const uint32_t top_mask = swi_top_limb_mask(W);
    (void)top_mask;

    MpzBox acc, coef, prod;

    auto eval_poly = [&](const uint32_t* poly, uint64_t z) -> void {
        // Horner with z < 2^32: acc = (acc*z + coef) mod q.
        mpz_set_ui(acc.v, 0);
        for (int i = N - 1; i >= 0; --i) {
            mpz_mul_ui(acc.v, acc.v, (unsigned long)z);
            swi_import_limbs(coef.v, poly + (size_t)i * (size_t)L, L);
            mpz_add(acc.v, acc.v, coef.v);
            mpz_mod(acc.v, acc.v, q);
        }
    };

    // Deterministic, input-dependent points so the same inputs always pick the
    // same z values.
    std::vector<uint64_t> zs;
    zs.reserve((size_t)n_points);
    {
        uint64_t h = seed;
        for (int i = 0; i < L; ++i) {
            h = h * 0x100000001B3ULL ^
                (uint64_t)(a[(size_t)i] + 0x9E3779B9ULL * (uint64_t)i);
            h = h * 0x100000001B3ULL ^
                (uint64_t)(b[(size_t)i] + 0x85EBCA6BULL * (uint64_t)i);
        }
        for (int p = 0; p < n_points; ++p) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            zs.push_back(2 + (h % 1000000007ULL));
        }
    }

    std::vector<mpz_t*> hold(3);
    MpzBox av, bv, cv;
    for (uint64_t z : zs) {
        eval_poly(a, z);
        mpz_set(av.v, acc.v);
        eval_poly(b, z);
        mpz_set(bv.v, acc.v);
        eval_poly(c, z);
        mpz_set(cv.v, acc.v);

        mpz_mul(prod.v, av.v, bv.v);
        mpz_mod(prod.v, prod.v, q);
        if (mpz_cmp(prod.v, cv.v) != 0) return false;
    }
    return true;
}
#endif  // SWI_GMP_HELPERS

#if SWI_GMP_HELPERS
// ---------------------------------------------------------------------------
// shift_negacyclic — exact reference for  c(X) = a(X) * X^s  mod (X^N+1, q).
//   X^N = -1, so for each i the term a_i * X^(i+s) wraps to -a_i * X^(i+s-N)
//   whenever i + s >= N.
// ---------------------------------------------------------------------------
static void shift_negacyclic(std::vector<uint32_t>& out,
                             const std::vector<uint32_t>& a, int N, int W,
                             const mpz_t q, int s) {
    const int L = swi_limb_count(W);
    out.assign((size_t)N * (size_t)L, 0u);

    MpzBox v;
    const int shift = ((s % N) + N) % N;
    for (int i = 0; i < N; ++i) {
        int idx = i + shift;
        bool negate = idx >= N;
        if (negate) idx -= N;
        swi_import_limbs(v.v, a.data() + (size_t)i * (size_t)L, L);
        if (negate) {
            mpz_sub(v.v, q, v.v);  // a_i was in [0, q), so q - a_i is in (0, q]
            mpz_mod(v.v, v.v, q);  // handles a_i == 0 -> 0
        }
        swi_export_limbs(out.data() + (size_t)idx * (size_t)L, L, v.v);
    }
}
#endif  // SWI_GMP_HELPERS

// ---------------------------------------------------------------------------
// Small helpers for 64-bit moduli
// ---------------------------------------------------------------------------
static inline uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t m) {
    unsigned __int128 res = 1, b = base % m;
    while (exp > 0) {
        if (exp & 1ULL) res = (res * b) % m;
        b = (b * b) % m;
        exp >>= 1;
    }
    return (uint64_t)res;
}

static inline bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t P[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : P) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    for (uint64_t a : P) {
        if (a >= n) continue;
        uint64_t x = mod_pow_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool witness = true;
        for (int r = 0; r < s - 1; ++r) {
            x = (uint64_t)(((unsigned __int128)x * x) % n);
            if (x == n - 1) {
                witness = false;
                break;
            }
        }
        if (witness) return false;
    }
    return true;
}

#endif  // SWI_COMMON_H
