// Copyright 2024 The negacyclic-batched contributors
// SPDX-License-Identifier: Apache-2.0
//
// Exact 128-bit modular arithmetic for moduli below 2^63. Used by the host
// parameter builder and by the CPU reference paths.

#ifndef NEGACYCLIC_WIDE_MOD_H_
#define NEGACYCLIC_WIDE_MOD_H_

#include <cstdint>

#include "negacyclic/modular.h"

namespace nb {

inline uint64_t submod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return (a >= b) ? (a - b) : (a + m - b);
}

// (a * b) mod m for a, b < m < 2^63, using the full 128-bit product. This is
// the independent path used by the reference checks: it reuses mulmod_small so
// that the lo/hi reduction is spelled out separately from mulmod_u64.
inline uint64_t mulmod_u128(uint64_t a, uint64_t b, uint64_t m) {
    a %= m;
    b %= m;
    uint64_t lo, hi;
    mul_wide_u64(a, b, &lo, &hi);
    const uint64_t two64 = addmod_u64(0xFFFFFFFFFFFFFFFFULL % m, 1ULL % m, m);
    const uint64_t two32 = (1ULL << 32) % m;
    const uint64_t r96 = mulmod_small(two64, two32, m);
    uint64_t acc = addmod_u64(lo % m, mulmod_small(hi & 0xFFFFFFFFULL, two64, m), m);
    return addmod_u64(acc, mulmod_small(hi >> 32, r96, m), m);
}

// base^exp mod m for m < 2^63.
inline uint64_t mod_pow_wide(uint64_t base, uint64_t exp, uint64_t m) {
    uint64_t result = 1ULL % m;
    uint64_t b = base % m;
    while (exp > 0) {
        if (exp & 1ULL) result = mulmod_u128(result, b, m);
        b = mulmod_u128(b, b, m);
        exp >>= 1;
    }
    return result;
}

}  // namespace nb

#endif  // NEGACYCLIC_WIDE_MOD_H_
