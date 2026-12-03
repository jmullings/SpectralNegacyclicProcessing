// Copyright 2024 The negacyclic-batched contributors
// SPDX-License-Identifier: Apache-2.0
//
// Modular arithmetic shared by the host parameter builder, the CUDA kernels and
// the CPU reference implementation. Everything here is plain integer math and
// compiles as both host and device code (no <gmp.h>, no STL).

#ifndef NEGACYCLIC_MODULAR_H_
#define NEGACYCLIC_MODULAR_H_

#include <cstdint>

#if !defined(__CUDACC__)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#endif

namespace nb {

// Portable 64x64 -> 128 multiply. Device builds use the native instruction.
inline void mul_wide_u64(uint64_t a, uint64_t b, uint64_t* lo, uint64_t* hi) {
#if defined(__CUDA_ARCH__)
    unsigned long long h, l;
    asm("mul.wide.u64 %0, %1, %2;" : "=l"(l), "=l"(h) : "l"(a), "l"(b));
    *lo = (uint64_t)l;
    *hi = (uint64_t)h;
#elif defined(__SIZEOF_INT128__)
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    *lo = (uint64_t)p;
    *hi = (uint64_t)(p >> 64);
#else
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);  // mid < 2^33 by construction
#endif
}

// High 64 bits of a * b.
inline uint64_t mul_hi_u64(uint64_t a, uint64_t b) {
    uint64_t lo, hi;
    mul_wide_u64(a, b, &lo, &hi);
    (void)lo;
    return hi;
}

// (a * b) mod m for a < 2^32 and b < m < 2^63. The product fits in 95 bits, so
// the host build can use one 128-bit modulo and the device build falls back to
// shift-and-add (CUDA has no 128-bit integer).
inline uint64_t mulmod_small(uint64_t a, uint64_t b, uint64_t m) {
#if defined(__SIZEOF_INT128__) && !defined(__CUDA_ARCH__)
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) % m);
#else
    // Shift-and-add on 32 bits of the multiplier keeps this portable for the
    // device build, where __int128 is unavailable.
    uint64_t result = 0;
    uint64_t addend = b;
    for (int i = 0; i < 32; ++i) {
        if ((a >> i) & 1ULL) {
            result = addmod_u64(result, addend, m);
        }
        addend = addmod_u64(addend, addend, m);
    }
    return result;
#endif
}

// a + b mod m for a, b < m < 2^63. a + b < 2^64 holds for such inputs, so a
// single conditional subtract is exact.
inline uint64_t addmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t s = a + b;
    return (s >= m) ? (s - m) : s;
}

// (a * b) mod m for a, b < m < 2^63, using the 128-bit product a*b = lo +
// hi*2^64 and reducing each piece modulo m with materialised 64-bit factors.
inline uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    a %= m;
    b %= m;
    uint64_t lo, hi;
    mul_wide_u64(a, b, &lo, &hi);
    const uint64_t two64 = addmod_u64(0xFFFFFFFFFFFFFFFFULL % m, 1ULL % m, m);
    const uint64_t two32 = (1ULL << 32) % m;
    const uint64_t r96 = mulmod_small(two64, two32, m);
    // hi < 2^62, so its two 32-bit halves are each < 2^32 and every partial
    // product below stays under 2^95: only one halving reduction is needed.
    uint64_t acc = addmod_u64(lo % m, mulmod_small(hi & 0xFFFFFFFFULL, two64, m), m);
    return addmod_u64(acc, mulmod_small(hi >> 32, r96, m), m);
}

// Modular exponentiation for moduli < 2^63 (so that base*base fits in uint64).
inline uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1 % mod;
    uint64_t b = base % mod;
    while (exp > 0) {
        if (exp & 1ULL) result = mulmod_u64(result, b, mod);
        b = mulmod_u64(b, b, mod);
        exp >>= 1;
    }
    return result;
}

// Deterministic Miller-Rabin with the first twelve prime bases; exact for
// every n < 3.3e24, so it is a proof for the 30-bit RNS primes used here.
inline bool is_prime_u64(uint64_t n) {
    static const uint64_t kSmallPrime[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    if (n < 2) return false;
    for (int i = 0; i < 12; ++i) {
        uint64_t p = kSmallPrime[i];
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    for (int i = 0; i < 12; ++i) {
        uint64_t a = kSmallPrime[i];
        if (a >= n) continue;
        uint64_t x = mod_pow_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 0; r < s - 1; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

// -p^{-1} mod 2^32, the Montgomery constant for R = 2^32 (five Newton steps).
inline uint32_t compute_p_inv_neg(uint32_t p) {
    uint32_t inv = 1U;
    for (int i = 0; i < 5; ++i) inv = inv * (2U - p * inv);
    return 0U - inv;
}

// a*b*R^{-1} mod p with R = 2^32, valid for p odd and a, b < p.
inline uint32_t mul_mont(uint32_t a, uint32_t b, uint32_t p, uint32_t p_inv_neg) {
    uint64_t t = (uint64_t)a * (uint64_t)b;
    uint32_t m = (uint32_t)t * p_inv_neg;
    uint64_t u = t + (uint64_t)m * (uint64_t)p;
    uint32_t r = (uint32_t)(u >> 32);
    return (r >= p) ? (r - p) : r;
}

// acc mod p for p < 2^32. acc = H*2^32 + L, so the residue is
// (H mod p) * (2^32 mod p) + L mod p; H mod p < 2^32 and 2^32 mod p < 2^32,
// so every product fits in 64 bits.
inline uint32_t reduce_u64_mod_u32(uint64_t acc, uint32_t p) {
    const uint64_t two32 = (1ULL << 32) % p;
    const uint64_t high = (acc >> 32) % p;
    const uint64_t low = acc & 0xFFFFFFFFULL;
    return (uint32_t)addmod_u64(high * two32 % p, low % p, p);
}

// Smallest quadratic non-residue modulo an odd prime p, scanning from 2.
inline uint64_t smallest_quadratic_nonresidue_u64(uint64_t p) {
    for (uint64_t g = 2; g < p; ++g) {
        if (mod_pow_u64(g, (p - 1) / 2, p) == p - 1) return g;
    }
    return 0;
}

// Modular inverse via Fermat's little theorem (p must be prime).
inline uint64_t inv_mod_prime_u64(uint64_t a, uint64_t p) {
    return mod_pow_u64(a % p, p - 2, p);
}

// Arithmetic right shift by 16, named for readability in the carry chains.
inline int64_t s16_carry(int64_t s) { return s >> 16; }

}  // namespace nb

#endif  // NEGACYCLIC_MODULAR_H_
