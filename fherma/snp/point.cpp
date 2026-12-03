#include "point.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace snp {

namespace {

const uint64_t kBase[25] = {2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37, 41,
                            43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};

uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}

uint64_t powmod(uint64_t b, uint64_t e, uint64_t m) {
    uint64_t acc = 1 % m;
    b %= m;
    while (e) {
        if (e & 1) acc = mulmod(acc, b, m);
        b = mulmod(b, b, m);
        e >>= 1;
    }
    return acc;
}

// The first 25 prime bases are a proof, not a probabilistic test, for every
// n < 3.3e24 — far above the 2^2048 ceiling L <= 64 puts on W.
bool is_prime(uint64_t n) {
    if (n < 2) return false;
    for (int i = 0; i < 25; ++i) {
        if (n % kBase[i] == 0) return n == kBase[i];
    }
    uint64_t d = n - 1;
    int r = 0;
    while ((d & 1) == 0) { d >>= 1; ++r; }
    for (int i = 0; i < 25; ++i) {
        const uint64_t a = kBase[i] % n;
        if (a == 0) continue;
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool witness = true;
        for (int k = 1; k < r; ++k) {
            x = mulmod(x, x, n);
            if (x == n - 1) { witness = false; break; }
        }
        if (witness) return false;
    }
    return true;
}

// The manifest is a flat object of small integers, so it is read as one rather
// than by taking on a JSON dependency.
uint64_t number(const std::string& json, const std::string& key) {
    const std::string quoted = "\"" + key + "\"";
    size_t at = json.find(quoted);
    if (at == std::string::npos) {
        throw std::runtime_error("manifest.json has no \"" + key + "\"");
    }
    at = json.find(':', at + quoted.size());
    if (at == std::string::npos) {
        throw std::runtime_error("manifest.json: \"" + key + "\" has no value");
    }
    ++at;
    while (at < json.size() && (json[at] == ' ' || json[at] == '\n' ||
                                json[at] == '\t' || json[at] == '\r')) {
        ++at;
    }
    size_t end = at;
    while (end < json.size() && json[end] >= '0' && json[end] <= '9') ++end;
    if (end == at) {
        throw std::runtime_error("manifest.json: \"" + key + "\" is not an integer");
    }
    return std::stoull(json.substr(at, end - at));
}

std::string slurp(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + file.string());
    std::ostringstream buf;
    buf << in.rdbuf();
    return buf.str();
}

}  // namespace

uint64_t derive_q(uint32_t n, uint32_t w) {
    if (n == 0 || (n & (n - 1)) != 0) {
        throw std::runtime_error("N must be a power of two, got " + std::to_string(n));
    }
    if (w > 63) {
        // q must fit a u64 to be derived here at all. Above this the caller is
        // describing a wide coefficient the signature represents over many
        // limbs, which is a different derivation than this one.
        throw std::runtime_error("derive_q covers W <= 63, got " + std::to_string(w));
    }
    if (w < 27) {
        throw std::runtime_error("W=" + std::to_string(w) +
                                 " leaves no room for a prime q = 1 mod 2N below 2^W");
    }
    const uint64_t step = 2ULL * n;
    uint64_t k = ((1ULL << w) - 2) / step;
    if (k % 2 == 0) k -= 1;
    for (; k > 0; k -= 2) {
        const uint64_t cand = k * step + 1;
        if (cand >= (1ULL << w)) continue;
        if (is_prime(cand)) return cand;
    }
    throw std::runtime_error("no prime q = 1 mod 2N below 2^" + std::to_string(w));
}

Point read_point(const fs::path& root) {
    const std::string manifest = slurp(root / "manifest.json");
    Point p;
    p.B = static_cast<uint32_t>(number(manifest, "B"));
    p.N = static_cast<uint32_t>(number(manifest, "N"));
    p.W = static_cast<uint32_t>(number(manifest, "W"));
    p.L = static_cast<uint32_t>(number(manifest, "L"));
    p.cases = static_cast<uint32_t>(number(manifest, "cases"));

    if (p.L != (p.W + 31) / 32) {
        throw std::runtime_error("manifest L=" + std::to_string(p.L) +
                                 " disagrees with W=" + std::to_string(p.W));
    }
    if (p.B == 0 || p.N == 0) {
        throw std::runtime_error("manifest B and N must be positive");
    }

    p.q = read_words(root / "point" / "q.bin");
    if (p.q.size() != p.L) {
        throw std::runtime_error("q.bin holds " + std::to_string(p.q.size()) +
                                 " words, L is " + std::to_string(p.L));
    }
    return p;
}

Case read_case(const fs::path& root, size_t index, const Point& p) {
    const fs::path where = root / "cases" / numbered(index);
    Case c;
    c.a = read_words(where / "a.bin");
    c.b = read_words(where / "b.bin");
    const size_t want = p.words();
    if (c.a.size() != want) {
        throw std::runtime_error(where.string() + "/a.bin holds " +
                                 std::to_string(c.a.size()) + " words, expected " +
                                 std::to_string(want) + " (B*N*L)");
    }
    if (c.b.size() != want) {
        throw std::runtime_error(where.string() + "/b.bin holds " +
                                 std::to_string(c.b.size()) + " words, expected " +
                                 std::to_string(want) + " (B*N*L)");
    }
    return c;
}

fs::path write_answer(const fs::path& root, size_t index,
                      const std::vector<uint32_t>& c) {
    const fs::path where = root / "out" / numbered(index);
    fs::create_directories(where);
    const fs::path file = where / "c.bin";
    write_words(file, c);
    return file;
}

std::vector<uint32_t> read_words(const fs::path& file) {
    const std::string raw = slurp(file);
    if (raw.size() % sizeof(uint32_t) != 0) {
        throw std::runtime_error(file.string() + " is not a whole number of u32");
    }
    std::vector<uint32_t> words(raw.size() / sizeof(uint32_t));
    if (!words.empty()) std::memcpy(words.data(), raw.data(), raw.size());
    return words;
}

void write_words(const fs::path& file, const std::vector<uint32_t>& words) {
    std::ofstream out(file, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + file.string());
    if (!words.empty()) {
        out.write(reinterpret_cast<const char*>(words.data()),
                  static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    }
    if (!out) throw std::runtime_error("short write to " + file.string());
}

std::string numbered(size_t i) {
    std::ostringstream s;
    s << std::setw(6) << std::setfill('0') << i;
    return s.str();
}

}  // namespace snp
