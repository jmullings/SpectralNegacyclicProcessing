#include "reference.hpp"

#include <gmp.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace snp {

namespace {

// GMP's import/export with a fixed word size and little-endian order is the byte
// order the specification uses, so no limb shuffling is involved.
void import(mpz_t out, const uint32_t* words, size_t L) {
    mpz_import(out, L, /*order=*/-1, sizeof(uint32_t), /*endian=*/0,
               /*nails=*/0, words);
}

void export_words(mpz_t in, uint32_t* words, size_t L) {
    std::memset(words, 0, L * sizeof(uint32_t));
    size_t written = 0;
    mpz_export(words, &written, -1, sizeof(uint32_t), 0, 0, in);
    if (written > L) {
        throw std::runtime_error("reference: result does not fit in L words");
    }
}

}  // namespace

void reference_negacyclic(const std::vector<uint32_t>& a,
                          const std::vector<uint32_t>& b, uint32_t B, uint32_t N,
                          uint32_t L, const std::vector<uint32_t>& q,
                          std::vector<uint32_t>& c) {
    if (q.size() != L) {
        throw std::runtime_error("reference: q has " + std::to_string(q.size()) +
                                 " words, L is " + std::to_string(L));
    }
    if (N == 0 || L == 0) {
        throw std::runtime_error("reference: N and L must be positive");
    }
    const size_t plane = static_cast<size_t>(B) * N * L;
    if (a.size() != plane || b.size() != plane) {
        throw std::runtime_error("reference: operand planes are not B*N*L words");
    }

    mpz_t modulus, x, y, acc, prod;
    mpz_inits(modulus, x, y, acc, prod, nullptr);
    import(modulus, q.data(), L);

    c.assign(plane, 0);
    std::vector<uint32_t> out(static_cast<size_t>(L));

    try {
        for (uint32_t j = 0; j < B; ++j) {
            const uint32_t* aj = a.data() + static_cast<size_t>(j) * N * L;
            const uint32_t* bj = b.data() + static_cast<size_t>(j) * N * L;
            uint32_t* cj = c.data() + static_cast<size_t>(j) * N * L;

            for (uint32_t i = 0; i < N; ++i) {
                mpz_set_ui(acc, 0);
                const uint32_t* ai = aj + static_cast<size_t>(i) * L;
                import(x, ai, L);
                if (mpz_cmp(x, modulus) >= 0) {
                    throw std::runtime_error("reference: a coefficient is not in [0, q)");
                }
                for (uint32_t k = 0; k < N; ++k) {
                    // Index (i - k) mod N. The wrap is where X^N = -1 enters: a
                    // wrapped term is subtracted rather than added.
                    const bool wrapped = (k > i);
                    const uint32_t idx = wrapped ? (i + N - k) : (i - k);
                    import(y, aj + static_cast<size_t>(idx) * L, L);
                    import(x, bj + static_cast<size_t>(k) * L, L);
                    if (mpz_cmp(x, modulus) >= 0) {
                        throw std::runtime_error(
                            "reference: a coefficient is not in [0, q)");
                    }
                    mpz_mul(prod, x, y);
                    if (wrapped) {
                        mpz_sub(acc, acc, prod);
                    } else {
                        mpz_add(acc, acc, prod);
                    }
                }
                // One reduction per coefficient, not per term: mpz accumulates
                // exactly, and the modulus is applied once.
                mpz_mod(acc, acc, modulus);
                export_words(acc, out.data(), L);
                std::memcpy(cj + static_cast<size_t>(i) * L, out.data(),
                            static_cast<size_t>(L) * sizeof(uint32_t));
            }
        }
    } catch (...) {
        mpz_clears(modulus, x, y, acc, prod, nullptr);
        throw;
    }
    mpz_clears(modulus, x, y, acc, prod, nullptr);
}

}  // namespace snp
