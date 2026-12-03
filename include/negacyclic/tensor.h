// Copyright 2024 The negacyclic-batched contributors
// SPDX-License-Identifier: Apache-2.0
//
// Wire format and deterministic input generation for negacyclic-batched@1.0.0.
//
// A polynomial is L little-endian 32-bit limbs. A batch tensor is B
// consecutive polynomials, element j occupying
// [j * L, (j + 1) * L). No padding, no endianness conversion: the buffer is
// the exact little-endian byte image of the coefficients.

#ifndef NEGACYCLIC_TENSOR_H_
#define NEGACYCLIC_TENSOR_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "negacyclic/params.h"

namespace nb {

using mpz_class_ref = void;  // placeholder so the header stays GMP-free

// Reads or writes one polynomial worth of bytes.
std::size_t poly_bytes(const Problem& p);

// Fills `dst` (B * L limbs) by rejection sampling limb images below q.
//
// The byte stream is SHAKE-256 over "negacyclic-v1/<N>/<W>/<label>/<block>",
// where `label` is a caller-chosen tag (for example "A", "B" or "expected")
// and `block` counts 136-byte SHAKE outputs. Candidates are masked to W bits
// and retried until the value is below q, so the result is uniform on [0, q)
// and strictly canonical.
void generate_tensor(const Problem& p, const mpz_t q, int batch, const std::string& label,
                     std::vector<uint32_t>* dst);

// Reads B * L limbs from `path` (raw little-endian bytes).
bool read_tensor(const std::string& path, const Problem& p, int batch,
                 std::vector<uint32_t>* dst, std::string* error);

// Writes B * L limbs to `path` as raw little-endian bytes.
bool write_tensor(const std::string& path, const Problem& p, int batch,
                  const std::vector<uint32_t>& src, std::string* error);

// Canonical check: every limb image below q and every limb above L zero.
bool check_canonical(const Problem& p, const mpz_t q, int batch, const std::vector<uint32_t>& src,
                     std::string* error);

// Lowercase hex fingerprint of a tensor, used in certificates.
std::string tensor_digest(const Problem& p, int batch, const std::vector<uint32_t>& src);

}  // namespace nb

#endif  // NEGACYCLIC_TENSOR_H_
