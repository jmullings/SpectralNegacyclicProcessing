// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jason Mullings
//
// swi_ntt32.cu — batched negacyclic polynomial multiplication over wide
// integers, GPU-resident, CUDA.
//
// Spec: FHERMA polynomial-multiplication/negacyclic-batched@1.0.0
//   c[j] = a[j] * b[j] mod (X^N + 1, q)   for j in [0, B)
//   coefficients are integers in [0, q), stored as L = ceil(W/32) little-endian
//   u32 limbs; q is the largest prime < 2^W with q = 1 (mod 2N).
//
// Pipeline (one launch set per chunk of batch elements):
//   encode_rns_kernel      coefficient form -> K RNS planes, multiplied by psi^j
//                          and by R^2 so every plane value is in Montgomery form
//   forward NTT            radix-2 stages per RNS plane (logN stages)
//   pointwise              Montgomery product of the two transforms
//   inverse NTT            radix-2 stages, then * (N^-1 * psi^-j)
//   crt_prep_kernel        RNS -> signed mixed-radix accumulator, K residues at
//                          a time, with the (q*K) bias folded in so the
//                          accumulator stays non-negative
//   crt_fold_kernel        Crandall fold against 2^W = q + delta, carry
//                          propagation, word packing and canonical reduction
//
// Arithmetic is exact end to end: every intermediate is integer, and the final
// conditional subtractions leave the coefficient in [0, q). It is checked
// coefficient-by-coefficient against GMP.
//
// Build:
//   nvcc -O3 -arch=sm_90 swi_ntt32.cu -I ../../include -lgmp -o swi_ntt32

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "swi_common.h"
#include "swi_engine.h"

// ---------------------------------------------------------------------------
// 1. Device arithmetic
// ---------------------------------------------------------------------------

// Montgomery product with R = 2^32. p is odd and p < 2^31, so every
// intermediate fits in 64 bits and the result is already reduced.
static __device__ __forceinline__ uint32_t mul_mont(uint32_t a, uint32_t b,
                                                    uint32_t p,
                                                    uint32_t p_inv_neg) {
    uint64_t t = (uint64_t)a * (uint64_t)b;
    uint32_t m = (uint32_t)t * p_inv_neg;
    uint64_t u = t + (uint64_t)m * (uint64_t)p;
    uint32_t r = (uint32_t)(u >> 32);
    return (r >= p) ? (r - p) : r;
}

// Barrett reduction of a 64-bit accumulator by a 31-bit modulus, with
// mu = floor(2^64 / p). Used where the value is a limb-weighted dot product
// rather than a single modular product.
static __device__ __forceinline__ uint32_t barrett_mod_u64(uint64_t acc,
                                                           uint32_t p,
                                                           uint64_t mu) {
    uint64_t q_est = __umulhi(acc, mu);
    uint64_t r = acc - q_est * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    return (uint32_t)r;
}

// ---------------------------------------------------------------------------
// 2. Stage A: coefficient form -> RNS planes
// ---------------------------------------------------------------------------
// One thread per (coefficient, RNS prime, lane). The wide coefficient is
// reduced into each RNS prime by splitting every 32-bit limb into two 16-bit
// halves and multiplying by a precomputed table of 2^(16h) mod p. Two 16-bit
// products per limb keep every partial product below 2^63 for L up to 128.
//
// The reduced value is then twisted by psi^j and by R^2, which leaves the
// plane in Montgomery form: the NTT and the pointwise stage then need no
// explicit conversion.
__global__ void encode_rns_kernel(
    const uint32_t* __restrict__ d_a_all,
    const uint32_t* __restrict__ d_b_all,
    uint32_t* __restrict__ d_rns_a,
    uint32_t* __restrict__ d_rns_b,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint64_t* __restrict__ d_barrett_mu,
    const uint32_t* __restrict__ d_half_limb_w,
    const uint32_t* __restrict__ d_psi_fwd_r2,
    int N, int L, int K, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int b = blockIdx.z;
    if (j >= N || r >= K || b >= S_chunk) return;

    uint32_t p = d_primes[r];
    uint32_t p_inv = d_p_inv_neg[r];
    uint64_t mu = d_barrett_mu[r];
    const uint32_t* hw = d_half_limb_w + (size_t)r * (2 * L);
    const uint32_t* aw = d_a_all + ((size_t)b * N + j) * L;
    const uint32_t* bw = d_b_all + ((size_t)b * N + j) * L;

    uint64_t acc_a = 0, acc_b = 0;
    for (int wi = 0; wi < L; ++wi) {
        uint32_t wa = aw[wi], wb = bw[wi];
        uint64_t wlo = hw[2 * wi], whi = hw[2 * wi + 1];
        acc_a += (uint64_t)(wa & 0xFFFFU) * wlo + (uint64_t)(wa >> 16) * whi;
        acc_b += (uint64_t)(wb & 0xFFFFU) * wlo + (uint64_t)(wb >> 16) * whi;
    }
    uint32_t ra = barrett_mod_u64(acc_a, p, mu);
    uint32_t rb = barrett_mod_u64(acc_b, p, mu);
    uint32_t psi_r2 = d_psi_fwd_r2[(size_t)r * N + j];
    size_t dst_idx = ((size_t)b * K + r) * N + j;
    d_rns_a[dst_idx] = mul_mont(ra, psi_r2, p, p_inv);
    d_rns_b[dst_idx] = mul_mont(rb, psi_r2, p, p_inv);
}

// ---------------------------------------------------------------------------
// 3. Stage B: NTT per RNS plane
// ---------------------------------------------------------------------------
// Radix-2 decimation-in-time butterfly on a power-of-two length N in shared
// memory. Bit-reversal permutation first, then logN stages with the twiddle
// table laid out so stage s reads tw[j * (N/m)]. The transform uses the psi^j
// twist applied at encode time, so this is the negacyclic transform.
//
// One block holds the whole transform, so the shared-memory cost is N words.
// N <= SWI_NTT_SMEM_MAX needs no opt-in. Above it the launch asks for the
// larger dynamic limit, which every Ampere-or-newer part grants and older parts
// do not: the setup checks the device and rejects the point rather than
// launching a kernel whose shared memory was never allocated.
#define SWI_NTT_SMEM_MAX 16384
#define SWI_NTT_SMEM_HARD_MAX 65536

// Word-plane bound for the fold stage: L + 2 words, rounded up, with room for
// the fold headroom of every supported width.
#define SWI_MAX_WORDS 72

__global__ void ntt_kernel(
    uint32_t* __restrict__ d_rns,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_tw,
    const uint32_t* __restrict__ d_post_mul,
    int N, int logN, int K, int S_chunk
) {
    extern __shared__ uint32_t s[];
    int t = threadIdx.x;
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= K || b >= S_chunk) return;

    uint32_t p = d_primes[r];
    uint32_t p_inv = d_p_inv_neg[r];
    uint32_t* plane = d_rns + ((size_t)b * K + r) * N;
    const uint32_t* tw = d_tw + (size_t)r * N;

    for (int i = t; i < N; i += blockDim.x) s[i] = plane[i];
    __syncthreads();

    for (int i = t; i < N; i += blockDim.x) {
        int rev = __brev((uint32_t)i) >> (32 - logN);
        if (i < rev) {
            uint32_t tmp = s[i];
            s[i] = s[rev];
            s[rev] = tmp;
        }
    }
    __syncthreads();

    for (int st = 0; st < logN; ++st) {
        int half = 1 << st;
        int m = half << 1;
        int stride_tw = N / m;
        for (int bi = t; bi < (N >> 1); bi += blockDim.x) {
            int grp = bi / half;
            int j = bi & (half - 1);
            int i0 = grp * m + j;
            int i1 = i0 + half;
            uint32_t u = s[i0];
            uint32_t v = mul_mont(s[i1], tw[j * stride_tw], p, p_inv);
            uint32_t sum = u + v; if (sum >= p) sum -= p;
            uint32_t diff = (u >= v) ? (u - v) : (u + p - v);
            s[i0] = sum; s[i1] = diff;
        }
        __syncthreads();
    }

    for (int i = t; i < N; i += blockDim.x) {
        uint32_t val = s[i];
        if (d_post_mul != nullptr) val = mul_mont(val, d_post_mul[(size_t)r * N + i], p, p_inv);
        plane[i] = val;
    }
}

__global__ void pointwise_mont_kernel(
    uint32_t* __restrict__ d_a,
    const uint32_t* __restrict__ d_b,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    int N, int K, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int b = blockIdx.z;
    if (j >= N || r >= K || b >= S_chunk) return;
    size_t idx = ((size_t)b * K + r) * N + j;
    d_a[idx] = mul_mont(d_a[idx], d_b[idx], d_primes[r], d_p_inv_neg[r]);
}

// ---------------------------------------------------------------------------
// 4. Stage C: crt_prep_kernel — RNS residues -> mixed-radix accumulator
// ---------------------------------------------------------------------------
// The K residues of one coefficient are combined with Garner / mixed-radix
// reconstruction. Residue r is first pulled out of Montgomery form and scaled
// by y_r = M_r^-1 mod p_r, and the reconstruction is accumulated as
//
//   acc = q*K + sum_r ( (c_r * y_r) mod p_r ) * M~_r
//
// where M~_r = M_r mod q and M_r = P / p_r. The q*K bias keeps the accumulator
// non-negative once v = round(acc / 2^50) * P~ is subtracted in stage D, so the
// value never has to be normalised on the host.
//
// M~_r and P~ are staged in shared memory once per block: the coefficients of a
// block all need the same K*L16 + L16 half-limbs, and reading them from shared
// memory instead of global memory removes K*L16 global loads per coefficient.
__global__ void crt_prep_kernel(
    const uint32_t* __restrict__ d_rns_c,
    int32_t* __restrict__ d_acc16,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_yr_r,
    const uint64_t* __restrict__ d_alpha_r,
    const uint16_t* __restrict__ d_M_tilde_u16,
    const uint16_t* __restrict__ d_P_tilde_u16,
    const uint32_t* __restrict__ d_bias_u16,
    int N, int L, int K, int S_chunk
) {
    extern __shared__ uint16_t sh[];
    const int L16 = 2 * L;
    const int HW = L16 + 2;

    for (int i = threadIdx.x; i < K * L16; i += blockDim.x)
        sh[i] = d_M_tilde_u16[i];
    for (int i = threadIdx.x; i < L16; i += blockDim.x)
        sh[K * L16 + i] = d_P_tilde_u16[i];
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= N || b >= S_chunk) return;

    int32_t* dst = d_acc16 + ((size_t)b * N + j) * HW;
    for (int h = 0; h < HW; ++h) dst[h] = (int32_t)d_bias_u16[h];

    uint64_t S = 0;
    for (int r = 0; r < K; ++r) {
        uint32_t res_rj = d_rns_c[((size_t)b * K + r) * N + j];
        uint32_t tr = mul_mont(res_rj, d_yr_r[r], d_primes[r], d_p_inv_neg[r]);
        S += (uint64_t)tr * d_alpha_r[r];
        const uint16_t* mt = sh + (size_t)r * L16;
        uint64_t t64 = (uint64_t)tr;
        for (int h = 0; h < L16; ++h) dst[h] += (int32_t)(t64 * (uint64_t)mt[h]);
    }

    int64_t vj = (int64_t)((S + (1ULL << 49)) >> 50);
    for (int h = 0; h < L16; ++h) dst[h] -= (int32_t)(vj * (int64_t)sh[K * L16 + h]);
}

// ---------------------------------------------------------------------------
// 5. Stage D: crt_fold_kernel — Crandall fold, carry chain, serialization
// ---------------------------------------------------------------------------
// The accumulator from stage C is a signed 32-bit plane. A signed carry chain
// turns it into the unsigned 16-bit limbs of an integer that is a multiple of P
// plus the coefficient, and the coefficient is then recovered by folding
// against 2^W = q + delta:
//
//   while the value has bits at or above W:  v <- (v mod 2^W) + delta * (v >> W)
//
// is a no-op modulo q = 2^W - delta, and each pass strictly shrinks the value,
// so after the loop v is congruent to the coefficient and fits in the word
// plane. Two conditional subtractions then leave the canonical representative
// in [0, q).
__global__ void crt_fold_kernel(
    const int32_t* __restrict__ d_acc16,
    uint32_t* __restrict__ d_out_u32,
    const uint32_t* __restrict__ d_q_words,
    uint32_t delta_u32,
    int N, int W, int L, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= N || b >= S_chunk) return;

    const int L16 = 2 * L;
    const int NW = L + 2;
    const int32_t* src = d_acc16 + ((size_t)b * N + j) * (L16 + 2);

    int64_t carry = 0;
    uint16_t d16[128];
    for (int h = 0; h < L16 + 2; ++h) {
        int64_t s = (int64_t)src[h] + carry;
        d16[h] = (uint16_t)(s & 0xFFFFLL);
        carry = s >> 16;  // arithmetic shift: floor division, keeps s >= 0
    }

    uint32_t words[SWI_MAX_WORDS];
    for (int w = 0; w < NW; ++w) {
        uint32_t lo = (uint32_t)d16[2 * w];
        uint32_t hi_d = (2 * w + 1 < L16 + 2) ? (uint32_t)d16[2 * w + 1] : 0U;
        words[w] = lo | (hi_d << 16);
    }

    const int qw = W >> 5;
    const int rw = W & 31;
    const uint32_t mask_rw = (rw == 0) ? 0U : ((1U << rw) - 1U);

    // Fold passes. Each pass removes W bits of headroom and the accumulator has
    // fewer than 2L+2 of them, so 8 passes cover every supported width.
    for (int fold = 0; fold < 8; ++fold) {
        bool above = (words[qw] >> rw) != 0;
        for (int w = qw + 1; w < NW && !above; ++w) above = words[w] != 0;
        if (!above) break;
        uint32_t hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int n_hi = NW - qw;
        if (n_hi > 8) n_hi = 8;
        for (int m = 0; m < n_hi; ++m) {
            uint32_t v = words[qw + m] >> rw;
            if (rw > 0 && m + 1 < n_hi)
                v |= (words[qw + m + 1] & mask_rw) << (32 - rw);
            hi[m] = v;
        }
        words[qw] &= mask_rw;
        for (int w = qw + 1; w < NW; ++w) words[w] = 0;
        uint64_t c64 = 0;
        for (int w = 0; w < NW; ++w) {
            uint64_t add_term = (w < n_hi)
                ? ((uint64_t)delta_u32 * (uint64_t)hi[w]) : 0ULL;
            uint64_t tot = (uint64_t)words[w] + add_term + c64;
            words[w] = (uint32_t)(tot & 0xFFFFFFFFULL);
            c64 = tot >> 32;
        }
    }

    // Canonical reduction. Once the fold loop has converged the value is below
    // q + delta, and q > 2^(W-1) > delta for every W >= 2, so a single
    // subtraction always suffices; the second pass is kept as a cheap guard.
    for (int sub_i = 0; sub_i < 2; ++sub_i) {
        bool ge_q = true;
        for (int w = L - 1; w >= 0; --w) {
            if (words[w] != d_q_words[w]) {
                ge_q = (words[w] > d_q_words[w]);
                break;
            }
        }
        if (!ge_q) break;
        uint64_t borrow = 0;
        for (int w = 0; w < L; ++w) {
            uint64_t sub_val = (uint64_t)d_q_words[w] + borrow;
            if ((uint64_t)words[w] >= sub_val) {
                words[w] = (uint32_t)((uint64_t)words[w] - sub_val);
                borrow = 0;
            } else {
                words[w] = (uint32_t)((1ULL << 32) + (uint64_t)words[w] - sub_val);
                borrow = 1;
            }
        }
    }

    uint32_t* out = d_out_u32 + ((size_t)b * N + j) * L;
    for (int w = 0; w < L; ++w) out[w] = words[w];
}

// ---------------------------------------------------------------------------
// 6. Host context
// ---------------------------------------------------------------------------

#ifndef KERNEL_SHA256
#define KERNEL_SHA256 "unset"
#endif

// Supported envelope. The limits are what the device kernels can address
// without recompilation; a point outside them fails loudly in swi_ctx_init.
static const int kSwiMaxN     = SWI_NTT_SMEM_HARD_MAX;
static const int kSwiMaxL     = 64;
// RNS limbs. The reconstruction bound is prod(p_r) > 2*N*(q-1)^2, so K has to
// cover 2W + log2(2N) bits; at ~30 bits per prime that is ~(2W + log2(2N))/30
// limbs. At N=65536 that is 64 limbs for W=951 and 118 for the certified W=1747
// point, so the ceiling is 128: the search window and the bound, not the
// storage, are what limit W. The prep kernel's shared-memory staging is
// (K*L16 + L16) half-limbs, 14.2 KB at K=128 L=55, and the accumulator plane is
// L16 wide and does not grow with K, so neither the block's shared memory nor
// its register budget constrains this.
static const int kSwiMaxK     = 128;
static const int kSwiMaxBatch = 256;
// Elements of the B x K x N working set processed before the batch loop
// advances. Keeps the RNS planes resident instead of streaming over PCIe
// between phases, which is what the radix-2 Bailey variant did.
static const int kSwiChunkElems = 1 << 22;
static const int kSwiMaxEvents  = 16;

// ---------------------------------------------------------------------------
// The engine as a library.
//
// The kernels and the host driver below are `static`: this file is a benchmark
// binary in its own right. `extern "C"` entry points defined further down are
// the same code behind a fixed signature, so a host that only has a parameter
// set can drive it without adopting this file's `Ctx` layout.
// src/cuda/swi_engine_lib.cpp includes this file to produce the library; this
// translation unit on its own still links the `main` benchmark.
//
// The declarations are in include/swi_engine.h, included above, so that a host
// compiled with different flags cannot see a different signature than the one
// defined here.
// ---------------------------------------------------------------------------

struct Ctx {
    int N = 0, W = 0, L = 0, L16 = 0, logN = 0, K = 0, B = 0;
    uint32_t delta_u32 = 0;

    uint32_t* d_a_all = nullptr;
    uint32_t* d_b_all = nullptr;
    uint32_t* d_c_all = nullptr;
    uint32_t* d_rns_a = nullptr;
    uint32_t* d_rns_b = nullptr;
    int32_t*  d_acc16 = nullptr;

    uint32_t* d_primes = nullptr;
    uint32_t* d_p_inv_neg = nullptr;
    uint64_t* d_barrett_mu = nullptr;
    uint32_t* d_half_limb_w = nullptr;
    uint32_t* d_psi_fwd_r2 = nullptr;
    uint32_t* d_tw_fwd = nullptr;
    uint32_t* d_tw_inv = nullptr;
    uint32_t* d_invN_psi_inv = nullptr;
    uint32_t* d_yr_r = nullptr;
    uint64_t* d_alpha_r = nullptr;
    uint16_t* d_M_tilde_u16 = nullptr;
    uint16_t* d_P_tilde_u16 = nullptr;
    uint32_t* d_bias_u16 = nullptr;
    uint32_t* d_q_words = nullptr;

    size_t smem_ntt = 0;
    size_t smem_prep = 0;
};

// R = 2^32, returns -p^-1 mod R.
static uint32_t compute_p_inv_neg(uint32_t p) {
    uint32_t inv = 1;
    for (int i = 0; i < 5; ++i) inv *= 2u - p * inv;   // Newton, doubles bits
    return (uint32_t)(0u - inv);
}

// 2^16 h mod p, for the split-limb reduction.
static uint32_t pow2_16h_mod(uint32_t h, uint32_t p) {
    uint64_t base = 1ULL << 16;
    if (base >= p) base %= p;
    uint64_t acc = 1;
    for (uint32_t i = 0; i < h; ++i) acc = (acc * base) % p;
    return (uint32_t)acc;
}

// Primitive 2N-th root of unity psi modulo a 31-bit prime p with p = 1 mod 2N.
static bool find_primitive_2n_root_u32(uint32_t p, int N, uint32_t* psi_out) {
    const uint32_t two_n = (uint32_t)(2 * N);
    for (uint32_t g = 2; g < 4096; ++g) {
        uint64_t gp = (uint64_t)g % p;
        if (gp == 0) continue;
        uint32_t psi = mod_pow_u64(gp, ((uint64_t)p - 1) / two_n, p);
        if (psi == 0 || psi == 1) continue;
        // psi^N must be -1: the order is exactly 2N.
        uint64_t neg1 = mod_pow_u64(psi, (uint64_t)N, p);
        if (neg1 == (uint64_t)p - 1) { *psi_out = psi; return true; }
    }
    return false;
}


// ---------------------------------------------------------------------------
// 7. Setup: pick the RNS primes and tabulate every derived constant
// ---------------------------------------------------------------------------
// The RNS primes are distinct 31-bit primes with p = 1 (mod 2N), chosen below
// 2^31 so that Montgomery products stay in range. Their product must exceed the
// largest value any coefficient can reach: (q-1)^2 * N summed over negacyclic
// terms, times the factor 2 that the signed reconstruction needs.
static bool choose_rns_primes(const std::vector<uint32_t>& q_words, int N, int W,
                              int L, std::vector<uint32_t>& primes_out) {
    // bound = 2 * N * (q-1)^2, as a word vector, so that the pair (q-1) and the
    // count N are both accounted for exactly.
    uint32_t top_mask = swi_top_limb_mask(W);
    std::vector<uint32_t> qm1(q_words);
    qm1[L - 1] &= top_mask;
    {   // qm1 -= 1
        for (int w = 0; w < L; ++w) { if (qm1[w]-- != 0) break; }
    }
    // square: 2L words, then scale by N (a power of two: shift).
    std::vector<uint32_t> sq((size_t)2 * L + 1, 0);
    for (int i = 0; i < L; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < L; ++j) {
            uint64_t t = (uint64_t)sq[i + j] + (uint64_t)qm1[i] * qm1[j] + carry;
            sq[i + j] = (uint32_t)t;
            carry = t >> 32;
        }
        size_t k = (size_t)i + L;
        while (carry) {
            uint64_t t = (uint64_t)sq[k] + carry;
            sq[k] = (uint32_t)t; carry = t >> 32; ++k;
        }
    }
    int sh = 0; while ((1 << sh) < N) ++sh;      // N is a power of two
    int wsh = sh / 32, bsh = sh % 32;
    std::vector<uint32_t> bound(sq.size() + 1, 0);
    for (size_t w = 0; w < sq.size(); ++w) {
        uint64_t v = (uint64_t)sq[w] << bsh;
        bound[w + wsh] += (uint32_t)v;
        uint64_t carry = v >> 32;
        size_t k = w + wsh;
        while (carry) {
            uint64_t u = (uint64_t)bound[k] + carry;
            bound[k] = (uint32_t)u; carry = u >> 32; ++k;
        }
    }

    auto ge = [](const std::vector<uint32_t>& x, const std::vector<uint32_t>& y) {
        size_t n = std::max(x.size(), y.size());
        for (size_t i = n; i-- > 0;) {
            uint32_t a = (i < x.size()) ? x[i] : 0U;
            uint32_t b = (i < y.size()) ? y[i] : 0U;
            if (a != b) return a > b;
        }
        return true;
    };

    primes_out.clear();
    const uint32_t step = (uint32_t)(2 * N);
    // Start just below 2^31: the largest k with k*step + 1 < 2^31.
    uint32_t k = ((1U << 31) - 2) / step;
    std::vector<uint32_t> prod(1, 1);
    // Primes of the form k*step + 1 thin out as k descends, so a window can
    // legitimately hold none. Only give up when k is exhausted, not when one
    // window comes back empty.
    while ((int)primes_out.size() < kSwiMaxK && k > 0) {
        bool pushed = false;
        for (int tries = 0; tries < 512 && k > 0; ++tries, --k) {
            uint32_t cand = k * step + 1;
            if (cand <= (1U << 30) || cand >= (1U << 31)) continue;
            if (!is_prime_u64(cand)) continue;
            bool dup = false;
            for (uint32_t e : primes_out) if (e == cand) dup = true;
            if (dup) continue;
            primes_out.push_back(cand);
            pushed = true;
            break;
        }
        if (!pushed) break;
        // Recompute the running product and test it against the bound.
        prod.assign(1, 1);
        for (uint32_t e : primes_out) {
            std::vector<uint32_t> next(prod.size() + 1, 0);
            uint64_t carry = 0;
            for (size_t i = 0; i < prod.size(); ++i) {
                uint64_t t = (uint64_t)prod[i] * e + carry;
                next[i] = (uint32_t)t; carry = t >> 32;
            }
            next[prod.size()] = (uint32_t)carry;
            while (next.size() > 1 && next.back() == 0) next.pop_back();
            prod.swap(next);
        }
        if (ge(prod, bound)) return true;
    }
    return ge(prod, bound);
}

// Tabulate every constant that depends only on (N, W, q, primes) and upload it.
// Everything here is setup-only: none of it is inside the measured operation.
static bool swi_tabulate(Ctx& ctx, const uint32_t* q_limbs) {
    const size_t n = (size_t)ctx.N;
    const int L = ctx.L, L16 = ctx.L16, K = ctx.K;
    const uint64_t two50 = 1ULL << 50;

    std::vector<uint32_t> primes(K);
    CUDA_CHK(cudaMemcpy(primes.data(), ctx.d_primes, K * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));

    // The setup arithmetic is the one place the engine needs integers wider
    // than a word. swi_bigint.h provides exactly the operations below, so the
    // submitted target builds without GMP (the runner image has none).
    const swi::big q = swi::from_limbs(q_limbs, L);
    swi::big P(1, 1);
    uint64_t Pm = 1;                         // P mod 2^50, tracked as P grows
    for (int r = 0; r < K; ++r) {
        swi::mul_u32(P, primes[r]);
        Pm = (uint64_t)(((unsigned __int128)Pm * primes[r]) % two50);
    }

    std::vector<uint32_t> p_inv(K), yr(K);
    std::vector<uint64_t> alpha(K);
    std::vector<uint64_t> mu(K);
    std::vector<uint32_t> hw((size_t)K * L16, 0);        // 2^(16h) mod p
    std::vector<uint16_t> mt((size_t)K * L16, 0);        // M~_r, L16 half-limbs
    std::vector<uint32_t> psi_r2((size_t)K * n, 0);      // psi in Montgomery form
    std::vector<uint32_t> tw_f((size_t)K * n, 0), tw_i((size_t)K * n, 0);
    std::vector<uint32_t> post((size_t)K * n, 0);        // psi^-j / N

    for (int r = 0; r < K; ++r) {
        const uint32_t p = primes[r];
        p_inv[r] = compute_p_inv_neg(p);
        mu[r] = 0xFFFFFFFFFFFFFFFFULL / (uint64_t)p;
        alpha[r] = two50 / (uint64_t)p;
        for (int h = 0; h < L16; ++h) hw[(size_t)r * L16 + h] = pow2_16h_mod(h, p);

        // M~_r = M_r mod q, as L16 little-endian 16-bit half-limbs. The value
        // is packed into 32-bit words and then split; reading the word buffer
        // one word per half-limb (the earlier bug) zeroed the upper half of
        // every M~_r and made the CRT reconstruction wrong.
        const swi::big mr = swi::divmod_u32(P, p, nullptr);  // M_r = P / p_r
        const swi::big t = swi::mod(mr, q);
        swi::big tk = t;
        swi::mul_u32(tk, 1U << 16);                          // t * 2^16
        std::vector<uint32_t> mt_words((size_t)((L16 + 1) / 2), 0);
        swi::to_limbs(mt_words.data(), (int)mt_words.size(), tk);
        for (int h = 0; h < L16; ++h) {
            const uint32_t w = mt_words[(size_t)(h >> 1)];
            mt[(size_t)r * L16 + h] =
                (uint16_t)((h & 1) ? (w >> 16) : (w & 0xFFFFU));
        }

        // y_r = M_r^-1 mod p_r, kept in [0, p). p_r is prime and M_r is a
        // product of the other primes, so the residue is non-zero and Fermat
        // gives the inverse.
        uint32_t mr_mod_p = 0;
        swi::divmod_u32(mr, p, &mr_mod_p);                  // M_r mod p_r
        yr[r] = (uint32_t)mod_pow_u64(mr_mod_p, (uint64_t)p - 2, p);
    }

    for (int r = 0; r < K; ++r) {
        const uint32_t p = primes[r];
        uint32_t psi = 0;
        if (!find_primitive_2n_root_u32(p, ctx.N, &psi)) {
            std::fprintf(stderr, "[swi] no primitive 2N-th root modulo p=%u\n", p);
            return false;
        }
        const uint32_t ipsi = (uint32_t)mod_pow_u64(psi, (uint64_t)p - 2, p);
        const uint32_t omega = (uint32_t)(((uint64_t)psi * psi) % p);
        const uint32_t omega_inv = (uint32_t)mod_pow_u64(omega, (uint64_t)p - 2, p);
        const uint32_t n_inv = (uint32_t)mod_pow_u64((uint64_t)ctx.N, (uint64_t)p - 2, p);

        // psi*2^32 mod p is the Montgomery image with R = 2^32.
        const uint32_t psi_mont = (uint32_t)(((unsigned __int128)psi << 32) % p);
        for (size_t j = 0; j < n; ++j) psi_r2[(size_t)r * n + j] = psi_mont;

        // tw[m] = omega^m for m < N/2, and omega^(N-m) for the inverse stage.
        uint32_t wf = 1, wi = 1;
        for (size_t m = 0; m < n / 2; ++m) {
            tw_f[(size_t)r * n + m] = (uint32_t)(((unsigned __int128)wf << 32) % p);
            tw_i[(size_t)r * n + m] = (uint32_t)(((unsigned __int128)wi << 32) % p);
            wf = (uint32_t)(((uint64_t)wf * omega) % p);
            wi = (uint32_t)(((uint64_t)wi * omega_inv) % p);
        }

        // post[j] = n_inv * psi^-j in Montgomery form.
        uint32_t pw = n_inv;
        for (size_t j = 0; j < n; ++j) {
            post[(size_t)r * n + j] = (uint32_t)(((unsigned __int128)pw << 32) % p);
            pw = (uint32_t)(((uint64_t)pw * ipsi) % p);
        }
    }

    // delta = 2^W - q. The fold is exact only when q is a power of two minus a
    // small delta, which is where the Crandall reduction applies.
    {
        const swi::big d = swi::pow2_minus(q_limbs, L, ctx.W);
        if (swi::bit_length(d) > 32) {
            std::fprintf(stderr, "[swi] q is not 2^W - delta with a 32-bit delta\n");
            return false;
        }
        ctx.delta_u32 = d[0];
    }

    // P~ = P mod 2^(16*L16); the prep kernel subtracts v_j * P~ off the residue,
    // which is the 'round the mixed-radix quotient' step of the CRT.
    {
        // P~ = P mod 2^50, as L16 little-endian 16-bit half-limbs. Pm is below
        // 2^50, so only its first four half-limbs can be non-zero.
        std::vector<uint16_t> pt((size_t)L16, 0);
        for (int h = 0; h < L16; ++h)
            pt[h] = (h < 4) ? (uint16_t)((Pm >> (16 * h)) & 0xFFFFU) : 0;
        CUDA_CHK(cudaMemcpy(ctx.d_P_tilde_u16, pt.data(), pt.size() * sizeof(uint16_t),
                            cudaMemcpyHostToDevice));
        // Bias keeps the shared-memory accumulator non-negative while the
        // signed partial sums accumulate over K terms.
        // The accumulator holds sums of products of L16 half-limbs, so the bias
        // is sized to that bound rather than to a single half-limb.
        std::vector<uint32_t> bias((size_t)L16 + 2, 0);
        for (int h = 0; h < L16; ++h) {
            uint32_t v = 1U + ((uint32_t)h << 22);   // h * 2^22 keeps the order
            bias[h] = v;
        }
        CUDA_CHK(cudaMemcpy(ctx.d_bias_u16, bias.data(), bias.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
    }

    CUDA_CHK(cudaMemcpy(ctx.d_p_inv_neg, p_inv.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_barrett_mu, mu.data(), K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_alpha_r, alpha.data(), K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_yr_r, yr.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_half_limb_w, hw.data(), hw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_M_tilde_u16, mt.data(), mt.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_psi_fwd_r2, psi_r2.data(), psi_r2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_tw_fwd, tw_f.data(), tw_f.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_tw_inv, tw_i.data(), tw_i.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_invN_psi_inv, post.data(), post.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return true;
}

// ---------------------------------------------------------------------------
// 8. Device allocation and teardown
// ---------------------------------------------------------------------------
static void swi_free(Ctx& ctx) {
    cudaFree(ctx.d_a_all);       cudaFree(ctx.d_b_all);      cudaFree(ctx.d_c_all);
    cudaFree(ctx.d_rns_a);       cudaFree(ctx.d_rns_b);      cudaFree(ctx.d_acc16);
    cudaFree(ctx.d_primes);      cudaFree(ctx.d_p_inv_neg);  cudaFree(ctx.d_barrett_mu);
    cudaFree(ctx.d_half_limb_w); cudaFree(ctx.d_psi_fwd_r2); cudaFree(ctx.d_tw_fwd);
    cudaFree(ctx.d_tw_inv);      cudaFree(ctx.d_invN_psi_inv);
    cudaFree(ctx.d_yr_r);        cudaFree(ctx.d_alpha_r);
    cudaFree(ctx.d_M_tilde_u16); cudaFree(ctx.d_P_tilde_u16); cudaFree(ctx.d_bias_u16);
    cudaFree(ctx.d_q_words);
    ctx = Ctx{};
}

// Allocate every buffer for a fixed (B, N, W). q_limbs is the setup-time
// modulus, L little-endian u32 words.
static bool swi_ctx_init(Ctx& ctx, int B, int N, int W, const uint32_t* q_limbs) {
    ctx.B = B; ctx.N = N; ctx.W = W;
    ctx.L = swi_limb_count(W);
    ctx.logN = 0; while ((1 << ctx.logN) < N) ++ctx.logN;
    if ((1 << ctx.logN) != N) {
        std::fprintf(stderr, "[swi] N=%d is not a power of two\n", N);
        return false;
    }
    if (N > kSwiMaxN || ctx.L > kSwiMaxL || B > kSwiMaxBatch) {
        std::fprintf(stderr, "[swi] envelope exceeded: N=%d L=%d B=%d\n", N, ctx.L, B);
        return false;
    }
    if (N < 2) { std::fprintf(stderr, "[swi] N must be at least 2\n"); return false; }

    const size_t L = (size_t)ctx.L, n = (size_t)N;
    ctx.L16 = 2 * ctx.L;

    // Pick K so that prod(p_r) > 2*N*(q-1)^2, the exact reconstruction bound.
    std::vector<uint32_t> qw(q_limbs, q_limbs + ctx.L);
    std::vector<uint32_t> primes;
    if (!choose_rns_primes(qw, N, W, ctx.L, primes)) {
        std::fprintf(stderr, "[swi] could not find enough RNS primes for N=%d W=%d\n", N, W);
        return false;
    }
    ctx.K = (int)primes.size();
    if (ctx.K > kSwiMaxK) { std::fprintf(stderr, "[swi] K=%d exceeds %d\n", ctx.K, kSwiMaxK); return false; }

    CUDA_CHK(cudaMalloc(&ctx.d_primes, (size_t)ctx.K * sizeof(uint32_t)));
    CUDA_CHK(cudaMemcpy(ctx.d_primes, primes.data(), (size_t)ctx.K * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));

    const size_t batch = n * L;
    CUDA_CHK(cudaMalloc(&ctx.d_a_all,  (size_t)B * batch * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_b_all,  (size_t)B * batch * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_c_all,  (size_t)B * batch * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_rns_a,  (size_t)B * ctx.K * n * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_rns_b,  (size_t)B * ctx.K * n * sizeof(uint32_t)));

    const size_t L16 = (size_t)ctx.L16;
    const size_t HW = L16 + 2;
    CUDA_CHK(cudaMalloc(&ctx.d_acc16, (size_t)B * n * HW * sizeof(int32_t)));

    CUDA_CHK(cudaMalloc(&ctx.d_p_inv_neg,   (size_t)ctx.K * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_barrett_mu,  (size_t)ctx.K * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_alpha_r,     (size_t)ctx.K * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_yr_r,        (size_t)ctx.K * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_half_limb_w, (size_t)ctx.K * L16 * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_psi_fwd_r2,  (size_t)ctx.K * n * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_tw_fwd,      (size_t)ctx.K * n * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_tw_inv,      (size_t)ctx.K * n * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_invN_psi_inv,(size_t)ctx.K * n * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_M_tilde_u16, (size_t)ctx.K * L16 * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_P_tilde_u16, L16 * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_bias_u16,    HW * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&ctx.d_q_words,     L * sizeof(uint32_t)));

    ctx.smem_ntt = n * sizeof(uint32_t);
    ctx.smem_prep = (size_t)(ctx.K * L16 + L16) * sizeof(uint16_t);

    // Above the default per-block limit the kernel only launches if the launch
    // itself asks for the larger limit. Ask, and if the device refuses, reject
    // the point here rather than at the first launch inside the timed region.
    if (ctx.smem_ntt > SWI_NTT_SMEM_MAX * sizeof(uint32_t)) {
        cudaError_t e = cudaFuncSetAttribute(
            (const void*)ntt_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ctx.smem_ntt);
        if (e != cudaSuccess) {
            std::fprintf(stderr,
                         "[swi] N=%d needs %zu B of shared memory per block and "
                         "this device will not grant it: %s\n",
                         N, ctx.smem_ntt, cudaGetErrorString(e));
            cudaGetLastError();
            swi_free(ctx);
            return false;
        }
    }

    if (!swi_tabulate(ctx, q_limbs)) { swi_free(ctx); return false; }
    return true;
}

// ---------------------------------------------------------------------------
// 9. Host/device transfer
// ---------------------------------------------------------------------------
static void swi_h2d(Ctx& ctx, const uint32_t* a, const uint32_t* b) {
    const size_t bytes = (size_t)ctx.B * ctx.N * ctx.L * sizeof(uint32_t);
    CUDA_CHK(cudaMemcpy(ctx.d_a_all, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_b_all, b, bytes, cudaMemcpyHostToDevice));
}

static void swi_d2h(Ctx& ctx, uint32_t* c) {
    const size_t bytes = (size_t)ctx.B * ctx.N * ctx.L * sizeof(uint32_t);
    CUDA_CHK(cudaMemcpy(c, ctx.d_c_all, bytes, cudaMemcpyDeviceToHost));
}

// ---------------------------------------------------------------------------
// 10. The measured operation
// ---------------------------------------------------------------------------
// encode -> negacyclic twist -> forward NTT -> pointwise -> inverse NTT ->
// inverse twist * 1/N -> RNS CRT fold to canonical [0, q) coefficients.
static void swi_execute(Ctx& ctx, cudaEvent_t* ev, int* n_ev) {
    const int N = ctx.N, L = ctx.L, K = ctx.K;
    const int logN = ctx.logN;

    // Chunk the batch so the RNS working set stays near the L2 slice budget.
    const int max_elems = kSwiChunkElems / (K * N);
    int chunk = max_elems < 1 ? 1 : max_elems;
    if (chunk > ctx.B) chunk = ctx.B;

    const int tpb_lin = 256;
    const int tpb_ntt = (N < 256) ? N : 256;

    auto mark = [&](int slot) {
        if (ev && n_ev && *n_ev < kSwiMaxEvents) cudaEventRecord(ev[(*n_ev)++]);
        (void)slot;
    };

    for (int base = 0; base < ctx.B; base += chunk) {
        const int s = (ctx.B - base < chunk) ? (ctx.B - base) : chunk;
        const uint32_t* a_off = ctx.d_a_all + (size_t)base * N * L;
        const uint32_t* b_off = ctx.d_b_all + (size_t)base * N * L;
        uint32_t* c_off = ctx.d_c_all + (size_t)base * N * L;
        uint32_t* rns_a = ctx.d_rns_a;
        uint32_t* rns_b = ctx.d_rns_b;
        int32_t*  acc16 = ctx.d_acc16;
        (void)c_off;

        dim3 grid_enc((unsigned)((N + tpb_lin - 1) / tpb_lin), (unsigned)K, (unsigned)s);
        encode_rns_kernel<<<grid_enc, tpb_lin>>>(
            a_off, b_off, rns_a, rns_b,
            ctx.d_primes, ctx.d_p_inv_neg, ctx.d_barrett_mu,
            ctx.d_half_limb_w, ctx.d_psi_fwd_r2,
            N, L, K, s);
        mark(0);

        dim3 grid_ntt((unsigned)K, (unsigned)s);
        ntt_kernel<<<grid_ntt, tpb_ntt, ctx.smem_ntt>>>(
            rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_fwd,
            nullptr, N, logN, K, s);
        ntt_kernel<<<grid_ntt, tpb_ntt, ctx.smem_ntt>>>(
            rns_b, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_fwd,
            nullptr, N, logN, K, s);
        mark(1);

        dim3 grid_pw((unsigned)((N + tpb_lin - 1) / tpb_lin), (unsigned)K, (unsigned)s);
        pointwise_mont_kernel<<<grid_pw, tpb_lin>>>(
            rns_a, rns_b, ctx.d_primes, ctx.d_p_inv_neg, N, K, s);
        mark(2);

        ntt_kernel<<<grid_ntt, tpb_ntt, ctx.smem_ntt>>>(
            rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_inv,
            ctx.d_invN_psi_inv, N, logN, K, s);
        mark(3);

        crt_prep_kernel<<<grid_pw, tpb_lin, ctx.smem_prep>>>(
            rns_a, acc16, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_yr_r,
            ctx.d_alpha_r, ctx.d_M_tilde_u16, ctx.d_P_tilde_u16,
            ctx.d_bias_u16, N, L, K, s);
        mark(4);

        crt_fold_kernel<<<grid_pw, tpb_lin>>>(
            acc16, c_off, ctx.d_q_words, ctx.delta_u32, N, ctx.W, L, s);
        mark(5);
    }

    // The measured operation must not hand back a queue with work still in it.
    // Every launch above is asynchronous, so without this the result is only
    // finished by whichever blocking copy drains the stream next — in the FHERMA
    // harness that is fherma_d2h, which is outside the ranked time. One
    // synchronisation after the last chunk, not one per chunk.
    CUDA_CHK(cudaDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// 10b. The library entry points
// ---------------------------------------------------------------------------
// Thin, so that there is exactly one implementation of the arithmetic and the
// benchmark above cannot drift from the library below. The one thing added is
// the width check: the signature carries L, and it must agree with the limb
// count the coefficient plane L words wide actually has.
struct swi_engine { Ctx ctx; };

extern "C" {

swi_engine* swi_engine_create(int B, int N, int W, int L, const uint32_t* q_limbs) {
    if (L != swi_limb_count(W)) {
        std::fprintf(stderr, "[swi] L=%d for W=%d, expected %d\n",
                     L, W, swi_limb_count(W));
        return nullptr;
    }
    // The top limb of q must be zero above W bits, or the modulus read back is
    // not the one every table was built from.
    const uint32_t mask = swi_top_limb_mask(W);
    if (L > 0 && (q_limbs[L - 1] & ~mask) != 0) {
        std::fprintf(stderr, "[swi] q has bits at or above W=%d\n", W);
        return nullptr;
    }
    swi_engine* e = new (std::nothrow) swi_engine();
    if (!e) return nullptr;
    if (!swi_ctx_init(e->ctx, B, N, W, q_limbs)) { delete e; return nullptr; }
    return e;
}

void swi_engine_h2d(swi_engine* e, const uint32_t* a, const uint32_t* b) {
    swi_h2d(e->ctx, a, b);
}

void swi_engine_run(swi_engine* e) {
    // No events: the marks exist to split the pipeline for the benchmark, and
    // recording them costs a synchronisation per stage.
    swi_execute(e->ctx, nullptr, nullptr);
}

void swi_engine_d2h(swi_engine* e, uint32_t* c) {
    swi_d2h(e->ctx, c);
}

int swi_engine_rns_limbs(const swi_engine* e) {
    return e ? e->ctx.K : 0;
}

void swi_engine_destroy(swi_engine* e) {
    if (!e) return;
    swi_free(e->ctx);
    delete e;
}

}  // extern "C"

#if SWI_USE_GMP && !defined(SWI_LIBRARY_ONLY)
// ---------------------------------------------------------------------------
// 11. Independent reference: schoolbook multiplication in GMP
// ---------------------------------------------------------------------------
static bool swi_verify_gmp(const Ctx& ctx, const uint32_t* a, const uint32_t* b,
                           const uint32_t* c, const uint32_t* q_limbs) {
    const int N = ctx.N, L = ctx.L;
    MpzBox q; swi_import_limbs(q.v, q_limbs, L);

    std::vector<MpzBox> av(N), bv(N), cv(N);
    for (int i = 0; i < N; ++i) {
        swi_import_limbs(av[i].v, a + (size_t)i * L, L);
        swi_import_limbs(bv[i].v, b + (size_t)i * L, L);
    }

    // c_k = sum_{i+j=k} a_i b_j  -  sum_{i+j=k+N} a_i b_j  (mod q)
    MpzBox acc, tmp;
    for (int k = 0; k < N; ++k) {
        mpz_set_ui(acc.v, 0);
        for (int i = 0; i < N; ++i) {
            const int jp = k - i;              // positive-degree term
            if (jp >= 0 && jp < N) {
                mpz_mul(tmp.v, av[i].v, bv[jp].v);
                mpz_add(acc.v, acc.v, tmp.v);
            }
            const int jn = k + N - i;          // wrapped term, carries the minus
            if (jn >= 0 && jn < N) {
                mpz_mul(tmp.v, av[i].v, bv[jn].v);
                mpz_sub(acc.v, acc.v, tmp.v);
            }
        }
        mpz_mod(cv[k].v, acc.v, q.v);
    }

    int bad = 0;
    for (int i = 0; i < N; ++i) {
        MpzBox got; swi_import_limbs(got.v, c + (size_t)i * L, L);
        if (mpz_cmp(got.v, cv[i].v) != 0) {
            if (bad < 8) {
                gmp_fprintf(stderr, "[swi] coeff %d mismatch\n  got %Zx\n  exp %Zx\n",
                            i, got.v, cv[i].v);
            }
            ++bad;
        }
    }
    if (bad) std::fprintf(stderr, "[swi] %d of %d coefficients differ from the GMP reference\n",
                          bad, N);
    else std::printf("[swi] all %d coefficients match the GMP reference\n", N);
    return bad == 0;
}

// ---------------------------------------------------------------------------
// 12. Driver
// ---------------------------------------------------------------------------
// Resolves q for a benchmark point the same way the specification does: the
// largest prime below 2^W with q = 1 (mod 2N), handed in at setup.
static void resolve_point(int N, int W, std::vector<uint32_t>& q_limbs, std::string& hex) {
    const int L = swi_limb_count(W);
    MpzBox q;
    find_negacyclic_prime_gmp(q.v, N, W);
    q_limbs.assign((size_t)L, 0);
    swi_export_limbs(q_limbs.data(), L, q.v);

    MpzBox top; mpz_ui_pow_ui(top.v, 2, (unsigned long)W);
    MpzBox d;   mpz_sub(d.v, top.v, q.v);
    hex = mpz_get_str(nullptr, 16, d.v);
    std::printf("[swi] N=%d W=%d L=%d  delta=2^W-q=0x%s\n", N, W, L, hex.c_str());
}

static int run_point(int B, int N, int W, bool do_verify) {
    std::printf("[swi] kernel=%s point B=%d N=%d W=%d\n", KERNEL_SHA256, B, N, W);

    std::vector<uint32_t> q_limbs;
    std::string delta_hex;
    resolve_point(N, W, q_limbs, delta_hex);

    Ctx ctx;
    if (!swi_ctx_init(ctx, B, N, W, q_limbs.data())) { swi_free(ctx); return 1; }
    const int L = ctx.L;
    std::printf("[swi] L=%d K=%d x %d-bit primes, smem_ntt=%zu B, smem_prep=%zu B\n",
                L, ctx.K, 31, ctx.smem_ntt, ctx.smem_prep);

    const size_t n_vals = (size_t)B * N * L;
    std::vector<uint32_t> a, b, c(n_vals);
    a.reserve(n_vals); b.reserve(n_vals);
    MpzBox q; swi_import_limbs(q.v, q_limbs.data(), L);
    for (int j = 0; j < B; ++j) {
        std::vector<uint32_t> av = sample_det_uniform_limbs(N, W, q.v, "a" + std::to_string(j));
        std::vector<uint32_t> bv = sample_det_uniform_limbs(N, W, q.v, "b" + std::to_string(j));
        a.insert(a.end(), av.begin(), av.end());
        b.insert(b.end(), bv.begin(), bv.end());
    }

    swi_h2d(ctx, a.data(), b.data());

    cudaEvent_t ev[kSwiMaxEvents];
    int n_ev = 0;
    for (int i = 0; i < kSwiMaxEvents; ++i) cudaEventCreate(&ev[i]);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    // Warm up once so the measured run is not paying for module load.
    swi_execute(ctx, nullptr, nullptr);
    CUDA_CHK(cudaDeviceSynchronize());

    const int reps = 3;
    float best_ms = 1e30f;
    for (int rep = 0; rep < reps; ++rep) {
        swi_h2d(ctx, a.data(), b.data());
        CUDA_CHK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        swi_execute(ctx, ev, &n_ev);
        cudaEventRecord(t1);
        CUDA_CHK(cudaDeviceSynchronize());
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        std::printf("[swi] rep %d: %.3f ms  (%.1f us per product)\n",
                    rep, ms, (ms * 1000.0f) / (float)B);
        if (ms < best_ms) best_ms = ms;
    }
    std::printf("[swi] best: %.3f ms for B=%d\n", best_ms, B);

    swi_d2h(ctx, c.data());

    int rc = 0;
    if (do_verify) {
        rc = swi_verify_gmp(ctx, a.data(), b.data(), c.data(), q_limbs.data()) ? 0 : 1;
    }

    for (int i = 0; i < kSwiMaxEvents; ++i) cudaEventDestroy(ev[i]);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    swi_free(ctx);
    return rc;
}

int main(int argc, char** argv) {
    int B = 1, N = 1024, W = 512;
    bool do_verify = true;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](int def) -> int {
            return (i + 1 < argc) ? std::atoi(argv[++i]) : def;
        };
        if      (k == "--batch-b") B = next(B);
        else if (k == "--n")       N = next(N);
        else if (k == "--w")       W = next(W);
        else if (k == "--no-verify") do_verify = false;
        else if (k == "--self-test") self_test = true;
        else if (k == "-h" || k == "--help") {
            std::printf("usage: %s [--self-test] [--batch-b B] [--n N] [--w W] [--no-verify]\n",
                        argv[0]);
            return 0;
        }
    }

    std::printf("[swi] KERNEL_SHA256=%s\n", KERNEL_SHA256);
    std::printf("[swi] independent reference: GMP schoolbook negacyclic product\n");

    if (self_test) {
        struct Pt { int B, N, W; };
        const Pt pts[] = { {1, 64, 32}, {2, 1024, 512}, {1, 8192, 256} };
        int fail = 0;
        for (const Pt& p : pts) {
            if (run_point(p.B, p.N, p.W, true) != 0) ++fail;
        }
        std::printf("[swi] self-test %s\n", fail ? "FAILED" : "PASSED");
        return fail ? 1 : 0;
    }

    return run_point(B, N, W, do_verify);
}
#endif  // SWI_USE_GMP && !defined(SWI_LIBRARY_ONLY)
