// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jason Mullings
//
// swi_bigint.h — the small host-side big integer the setup path needs.
//
// The engine derives its RNS/CRT tables from q and the RNS primes. That used to
// be done with GMP, which is not in the FHERMA runner image (fherma/cupqc is
// CUDA 12.8 plus build-essential; there is no libgmp-dev). None of the
// operations below is inside the measured call — they run once, in `init` — so
// a plain word-vector implementation is enough, and it keeps the submitted
// target dependent on nothing but nvcc and a C++17 compiler.
//
// The type is a normalised little-endian vector of 32-bit words: no leading
// zero words, and at least one word. Only the operations the tabulation uses
// are here; this is not a general-purpose bignum.
#ifndef SWI_BIGINT_H
#define SWI_BIGINT_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace swi {

using big = std::vector<uint32_t>;

inline void trim(big& a) {
    while (a.size() > 1 && a.back() == 0) a.pop_back();
    if (a.empty()) a.push_back(0);
}

inline big from_limbs(const uint32_t* limbs, int L) {
    big a(limbs, limbs + L);
    trim(a);
    return a;
}

inline void to_limbs(uint32_t* out, int L, const big& a) {
    std::memset(out, 0, sizeof(uint32_t) * (size_t)L);
    const size_t n = std::min((size_t)L, a.size());
    std::memcpy(out, a.data(), sizeof(uint32_t) * n);
}

inline bool is_zero(const big& a) { return a.size() == 1 && a[0] == 0; }

inline int cmp(const big& a, const big& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

inline void mul_u32(big& a, uint32_t d) {
    uint64_t carry = 0;
    for (uint32_t& w : a) {
        uint64_t t = (uint64_t)w * d + carry;
        w = (uint32_t)t;
        carry = t >> 32;
    }
    if (carry) a.push_back((uint32_t)carry);
    trim(a);
}

// a = d * quotient + remainder, with d != 0. The remainder is returned by
// reference; the quotient is returned.
inline big divmod_u32(const big& a, uint32_t d, uint32_t* remainder) {
    big q(a.size());
    uint64_t rem = 0;
    for (size_t i = a.size(); i-- > 0;) {
        uint64_t cur = (rem << 32) | a[i];
        q[i] = (uint32_t)(cur / d);
        rem = cur % d;
    }
    trim(q);
    if (remainder) *remainder = (uint32_t)rem;
    return q;
}

inline int bit_length(const big& a) {
    size_t i = a.size();
    while (i > 1 && a[i - 1] == 0) --i;
    uint32_t top = a[i - 1];
    int bits = 0;
    while (top) {
        ++bits;
        top >>= 1;
    }
    return (int)(i - 1) * 32 + bits;
}

inline bool bit_at(const big& a, int k) {
    const size_t w = (size_t)k >> 5;
    return w < a.size() && (((a[w] >> (k & 31)) & 1U) != 0);
}

inline void shl1(big& a) {
    uint32_t carry = 0;
    for (uint32_t& w : a) {
        const uint32_t next = w >> 31;
        w = (w << 1) | carry;
        carry = next;
    }
    if (carry) a.push_back(carry);
}

// a -= b, for a >= b.
inline void sub(big& a, const big& b) {
    uint64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint64_t rhs = (i < b.size() ? b[i] : 0U) + borrow;
        const uint64_t lhs = a[i];
        if (lhs >= rhs) {
            a[i] = (uint32_t)(lhs - rhs);
            borrow = 0;
        } else {
            a[i] = (uint32_t)(lhs + ((uint64_t)1 << 32) - rhs);
            borrow = 1;
        }
    }
    trim(a);
}

// a mod m, for m > 0. Binary long division: one bit at a time, which is
// O(bits(a) * words(m)) and runs once per RNS prime at setup.
inline big mod(const big& a, const big& m) {
    big r(1, 0);
    for (int k = bit_length(a) - 1; k >= 0; --k) {
        shl1(r);
        if (bit_at(a, k)) r[0] |= 1U;
        trim(r);
        if (cmp(r, m) >= 0) sub(r, m);
    }
    return r;
}

// 2^W - q, for q < 2^W held in L little-endian limbs. Returns a value that fits
// in 32 bits when the caller's delta check passes.
inline big pow2_minus(const uint32_t* q, int L, int W) {
    big d((size_t)L, 0);
    uint64_t carry = 1;
    for (int i = 0; i < L; ++i) {
        const uint64_t t = (uint64_t)(~q[i]) + carry;
        d[(size_t)i] = (uint32_t)t;
        carry = t >> 32;
    }
    const int rem_bits = W % 32;
    if (rem_bits != 0) d[(size_t)L - 1] &= ((1U << rem_bits) - 1U);
    trim(d);
    return d;
}

}  // namespace swi

#endif  // SWI_BIGINT_H
