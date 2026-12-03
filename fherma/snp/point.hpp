// A FHERMA testing bundle, on disk, read the way the platform's harness reads it.
//
// The layout is the one fherma/main.cpp consumes:
//
//     manifest.json    B, N, W, L, cases
//     point/q.bin      L x u32, little-endian, q in its lowest L words
//     cases/000000/    a.bin and b.bin, B*N*L u32 each, coefficient-major
//
// Nothing here needs CUDA. The engine's headers pull in cuda_runtime.h, which is
// why the engine is reached only through swi_engine.h and never included here.
#ifndef SNP_POINT_HPP
#define SNP_POINT_HPP

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace snp {

namespace fs = std::filesystem;

struct Point {
    uint32_t B = 0, N = 0, W = 0, L = 0;
    uint32_t cases = 0;
    std::vector<uint32_t> q;  // L words

    // B*N*L words: the size of every operand and answer plane.
    size_t words() const { return static_cast<size_t>(B) * N * L; }
};

// The largest prime below 2^W congruent to 1 mod 2N, which is how the
// specification derives q. Miller-Rabin rather than trial division: above about
// 48 bits the latter does not finish.
uint64_t derive_q(uint32_t n, uint32_t w);

// Throws std::runtime_error naming the file and the disagreement.
Point read_point(const fs::path& root);

struct Case {
    std::vector<uint32_t> a, b;
};

// Reads and validates both shapes. A short plane is a silently wrong answer, so
// it throws rather than returning what it read.
Case read_case(const fs::path& root, size_t index, const Point& p);

// Writes `c` to <root>/out/<index>/c.bin and returns its path.
fs::path write_answer(const fs::path& root, size_t index,
                      const std::vector<uint32_t>& c);

// Little-endian u32 words, in and out: the same bytes main.cpp reads.
std::vector<uint32_t> read_words(const fs::path& file);
void write_words(const fs::path& file, const std::vector<uint32_t>& words);

// The six-digit zero padding main.cpp uses for case directories.
std::string numbered(size_t i);

}  // namespace snp

#endif  // SNP_POINT_HPP
