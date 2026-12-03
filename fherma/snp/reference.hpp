// An independent reference for the specification, on the host.
//
// c[j] = a[j] * b[j] mod (X^N + 1, q), coefficients as 32-bit-limb integers,
// computed by schoolbook negacyclic convolution against GMP. It shares no code
// with src/cuda/: the engine reaches the answer through RNS transforms, this one
// through 2N multiply-accumulates per coefficient.
//
// Slow on purpose. It exists to be believed.
#ifndef SNP_REFERENCE_HPP
#define SNP_REFERENCE_HPP

#include <cstdint>
#include <vector>

namespace snp {

// Words in and out, little-endian. `c` is resized to B*N*L.
// Throws if any input word is not canonical, since a reference that accepted a
// non-canonical input could not be used to prove one.
void reference_negacyclic(const std::vector<uint32_t>& a,
                          const std::vector<uint32_t>& b, uint32_t B, uint32_t N,
                          uint32_t L, const std::vector<uint32_t>& q,
                          std::vector<uint32_t>& c);

}  // namespace snp

#endif  // SNP_REFERENCE_HPP
