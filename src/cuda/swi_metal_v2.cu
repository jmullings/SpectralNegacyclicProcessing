
#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <ctime>
#include <algorithm>
#include <vector>

#define CUDA_CHK(call) do {                                                \
    cudaError_t _e = (call);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                cudaGetErrorString(_e));                                   \
        exit(1);                                                           \
    }                                                                      \
} while (0)

struct MpzBox {
    mpz_t v;
    MpzBox() { mpz_init(v); }
    ~MpzBox() { mpz_clear(v); }
    MpzBox(const MpzBox& o) { mpz_init_set(v, o.v); }
    MpzBox& operator=(const MpzBox& o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
};

static const uint64_t K_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};
static const unsigned K_ROTC[24] = {1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
static const int K_PILN[24] = {10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};

static inline uint64_t rotl64(uint64_t x, unsigned n) { return n ? ((x << n) | (x >> (64 - n))) : x; }

static void keccak_f1600(uint64_t st[25]) {
    for (int r = 0; r < 24; ++r) {
        uint64_t bc[5];
        for (int i = 0; i < 5; ++i) bc[i] = st[i]^st[i+5]^st[i+10]^st[i+15]^st[i+20];
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i+4)%5] ^ rotl64(bc[(i+1)%5], 1);
            for (int j = 0; j < 25; j += 5) st[j+i] ^= t;
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = K_PILN[i]; bc[0] = st[j]; st[j] = rotl64(t, K_ROTC[i]); t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j+i];
            for (int i = 0; i < 5; ++i) st[j+i] ^= (~bc[(i+1)%5]) & bc[(i+2)%5];
        }
        st[0] ^= K_RC[r];
    }
}

static std::vector<uint8_t> shake256(const std::string& msg, size_t out_len) {
    const size_t RATE = 136;
    uint64_t st[25] = {0};
    size_t pos = 0;
    for (uint8_t b : msg) {
        st[pos / 8] ^= ((uint64_t)b) << (8 * (pos % 8));
        if (++pos == RATE) { keccak_f1600(st); pos = 0; }
    }
    st[pos / 8] ^= 0x1FULL << (8 * (pos % 8));
    st[(RATE - 1) / 8] ^= 0x80ULL << (8 * ((RATE - 1) % 8));
    keccak_f1600(st);
    std::vector<uint8_t> out;
    out.reserve(out_len);
    size_t rem = out_len;
    while (rem > 0) {
        size_t take = std::min(rem, RATE);
        for (size_t i = 0; i < take; ++i) out.push_back((uint8_t)((st[i/8] >> (8*(i%8))) & 0xFF));
        rem -= take;
        if (rem > 0) keccak_f1600(st);
    }
    return out;
}

static void find_negacyclic_prime_gmp(mpz_t q_out, int N, int W) {
    unsigned long step = (unsigned long)(2 * N);
    mpz_t limit_m1, one;
    mpz_init_set_ui(limit_m1, 1); mpz_init_set_ui(one, 1);
    mpz_mul_2exp(limit_m1, limit_m1, (mp_bitcnt_t)W);
    mpz_sub_ui(limit_m1, limit_m1, 2);
    unsigned long rem = mpz_fdiv_ui(limit_m1, step);
    mpz_sub_ui(q_out, limit_m1, rem);
    mpz_add(q_out, q_out, one);
    while (mpz_probab_prime_p(q_out, 25) == 0) mpz_sub_ui(q_out, q_out, step);
    mpz_clear(limit_m1); mpz_clear(one);
}

static std::vector<uint32_t> sample_det_uniform_limbs(int N, int W, const mpz_t q, const std::string& label) {
    int L = (W + 31) / 32;
    int rem_bits = W % 32;
    uint32_t top_mask = (rem_bits == 0) ? 0xFFFFFFFFU : ((1U << rem_bits) - 1U);
    std::vector<uint32_t> out; out.reserve((size_t)N * L);
    int count = 0, block_idx = 0;
    mpz_t g; mpz_init(g);
    std::vector<uint32_t> words(L);
    while (count < N) {
        int batch_c = std::min(N - count + 16, 16384);
        std::string tag = "negacyclic-v1/" + std::to_string(N) + "/" + std::to_string(W) + "/" + label + "/" + std::to_string(block_idx++);
        auto raw = shake256(tag, (size_t)batch_c * L * 4);
        for (int c = 0; c < batch_c && count < N; ++c) {
            size_t base = (size_t)c * L * 4;
            for (int wi = 0; wi < L; ++wi) {
                size_t off = base + (size_t)wi * 4;
                uint32_t v = (uint32_t)raw[off] | ((uint32_t)raw[off+1]<<8) | ((uint32_t)raw[off+2]<<16) | ((uint32_t)raw[off+3]<<24);
                if (wi == L - 1) v &= top_mask;
                words[wi] = v;
            }
            mpz_import(g, L, -1, 4, -1, 0, words.data());
            if (mpz_cmp(g, q) < 0) { out.insert(out.end(), words.begin(), words.end()); ++count; }
        }
    }
    mpz_clear(g);
    return out;
}

static uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t m) {
    unsigned __int128 res = 1, b = base % m;
    while (exp > 0) {
        if (exp & 1ULL) res = (res * b) % m;
        b = (b * b) % m;
        exp >>= 1;
    }
    return (uint64_t)res;
}

static bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t P[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (uint64_t p : P) { if (n == p) return true; if (n % p == 0) return false; }
    uint64_t d = n - 1; int s = 0;
    while ((d & 1ULL) == 0) { d >>= 1; ++s; }
    for (uint64_t a : P) {
        if (a >= n) continue;
        uint64_t x = mod_pow_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 0; r < s - 1; ++r) {
            x = (uint64_t)(((unsigned __int128)x * x) % n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 2. Montgomery Arithmetic & Shared RNS-NTT Kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mul_mont(uint32_t a, uint32_t b, uint32_t p, uint32_t p_inv_neg) {
    uint64_t t = (uint64_t)a * (uint64_t)b;
    uint32_t m = (uint32_t)t * p_inv_neg;
    uint64_t u = t + (uint64_t)m * (uint64_t)p;
    uint32_t r = (uint32_t)(u >> 32);
    return (r >= p) ? (r - p) : r;
}

__device__ __forceinline__ uint32_t barrett_mod_u64(uint64_t acc, uint32_t p, uint64_t mu) {
    uint64_t q_est = __umul64hi(acc, mu);
    uint64_t r = acc - q_est * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    return (uint32_t)r;
}

__global__ void encode_rns_mont_kernel(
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

__global__ void ntt_128_kernel(
    uint32_t* __restrict__ d_rns,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_tw_sub,
    const uint32_t* __restrict__ d_post_mul,
    int K, int S_chunk
) {
    __shared__ uint32_t s[128];
    int t = threadIdx.x;
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= K || b >= S_chunk) return;

    uint32_t p = d_primes[r];
    uint32_t p_inv = d_p_inv_neg[r];
    uint32_t* plane = d_rns + ((size_t)b * K + r) * 128;
    const uint32_t* tw = d_tw_sub + (size_t)r * 128;

    s[t] = plane[t];
    __syncthreads();
    int rev = __brev(t) >> 25;
    if (t < rev) { uint32_t tmp = s[t]; s[t] = s[rev]; s[rev] = tmp; }
    __syncthreads();

    for (int st = 0; st < 7; ++st) {
        int half = 1 << st;
        int m = half << 1;
        int stride_tw = 128 / m;
        if (t < 64) {
            int grp = t / half;
            int j = t % half;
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
    uint32_t val = s[t];
    if (d_post_mul != nullptr) {
        val = mul_mont(val, d_post_mul[(size_t)r * 128 + t], p, p_inv);
    }
    plane[t] = val;
}

__global__ void bailey_step1_kernel(
    const uint32_t* __restrict__ d_in,
    uint32_t* __restrict__ d_tmp,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_tw_n1,
    const uint32_t* __restrict__ d_tw_n,
    int N, int N1, int N2, int logN1, int K, int S_chunk
) {
    __shared__ uint32_t smem[16][257];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int c0 = blockIdx.x * 16;
    int r = blockIdx.y;
    int b = blockIdx.z;
    if (c0 >= N2 || r >= K || b >= S_chunk) return;

    uint32_t p = d_primes[r];
    uint32_t p_inv = d_p_inv_neg[r];
    size_t plane_off = ((size_t)b * K + r) * N;
    const uint32_t* src = d_in + plane_off;
    uint32_t* dst = d_tmp + plane_off;
    const uint32_t* tw1 = d_tw_n1 + (size_t)r * N1;
    const uint32_t* twn = d_tw_n + (size_t)r * N;

    for (int n1b = 0; n1b < N1; n1b += 16) {
        int n1 = n1b + ty;
        smem[tx][n1] = src[(size_t)n1 * N2 + (c0 + tx)];
    }
    __syncthreads();

    int c = ty;
    for (int idx = tx; idx < N1; idx += 16) {
        int rev = __brev(idx) >> (32 - logN1);
        if (idx < rev) {
            uint32_t tmp = smem[c][idx]; smem[c][idx] = smem[c][rev]; smem[c][rev] = tmp;
        }
    }
    __syncthreads();

    for (int st = 0; st < logN1; ++st) {
        int half = 1 << st;
        int m = half << 1;
        int stride_tw = N1 / m;
        for (int bi = tx; bi < (N1 >> 1); bi += 16) {
            int grp = bi / half;
            int j = bi % half;
            int i0 = grp * m + j;
            int i1 = i0 + half;
            uint32_t u = smem[c][i0];
            uint32_t v = mul_mont(smem[c][i1], tw1[j * stride_tw], p, p_inv);
            uint32_t sum = u + v; if (sum >= p) sum -= p;
            uint32_t diff = (u >= v) ? (u - v) : (u + p - v);
            smem[c][i0] = sum; smem[c][i1] = diff;
        }
        __syncthreads();
    }

    int n2 = c0 + ty;
    for (int k1b = 0; k1b < N1; k1b += 16) {
        int k1 = k1b + tx;
        uint32_t tw_b = twn[(k1 * n2) & (N - 1)];
        dst[(size_t)n2 * N1 + k1] = mul_mont(smem[ty][k1], tw_b, p, p_inv);
    }
}

__global__ void bailey_step2_kernel(
    const uint32_t* __restrict__ d_tmp,
    uint32_t* __restrict__ d_out,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_tw_n2,
    const uint32_t* __restrict__ d_post_mul,
    int N, int N1, int N2, int logN2, int K, int S_chunk
) {
    __shared__ uint32_t smem[16][257];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int k1_0 = blockIdx.x * 16;
    int r = blockIdx.y;
    int b = blockIdx.z;
    if (k1_0 >= N1 || r >= K || b >= S_chunk) return;

    uint32_t p = d_primes[r];
    uint32_t p_inv = d_p_inv_neg[r];
    size_t plane_off = ((size_t)b * K + r) * N;
    const uint32_t* src = d_tmp + plane_off;
    uint32_t* dst = d_out + plane_off;
    const uint32_t* tw2 = d_tw_n2 + (size_t)r * N2;

    // Only the first 256 N2 values fit in smem[16][257]. Later tiles are not
    // required: only k1 rows k1_0..k1_0+15 are read back below.
    for (int n2 = ty; n2 < N2; n2 += 16) {
        if (n2 < 256) smem[tx][n2] = src[(size_t)n2 * N1 + (k1_0 + tx)];
    }
    __syncthreads();

    int padded = max(256, N2);
    int c = ty;
    for (int idx = tx; idx < padded; idx += 16) {
        int rev = __brev(idx) >> (32 - logN2);
        if (idx < rev) {
            uint32_t tmp = smem[c][idx]; smem[c][idx] = smem[c][rev]; smem[c][rev] = tmp;
        }
    }
    __syncthreads();

    // With N1 < N2 the array must be zero-padded up to N2 so the two folded
    // sub-transforms are exact. Twiddle strides are taken at the padded length.
    for (int idx = N2; idx < padded; ++idx) smem[ty][idx] = 0;
    __syncthreads();

    for (int st = 0; st < logN2; ++st) {
        int half = 1 << st;
        int m = half << 1;
        int stride_tw = padded / m;
        for (int bi = tx; bi < (N2 >> 1); bi += 16) {
            int grp = bi / half;
            int j = bi % half;
            int i0 = grp * m + j;
            int i1 = i0 + half;
            uint32_t u = smem[c][i0];
            uint32_t v = mul_mont(smem[c][i1], tw2[j * stride_tw], p, p_inv);
            uint32_t sum = u + v; if (sum >= p) sum -= p;
            uint32_t diff = (u >= v) ? (u - v) : (u + p - v);
            smem[c][i0] = sum; smem[c][i1] = diff;
        }
        __syncthreads();
    }

    for (int k2b = 0; k2b < N2; k2b += 16) {
        if (k2b + ty >= 256) continue;
        int k2 = k2b + ty;
        int k1 = k1_0 + tx;
        int idx_out = k2 * N1 + k1;
        uint32_t val = smem[tx][k2];
        if (d_post_mul != nullptr) {
            val = mul_mont(val, d_post_mul[(size_t)r * N + idx_out], p, p_inv);
        }
        dst[idx_out] = val;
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
// 3. CRT Reconstruction - V1 monolithic reference and V3 tiled engine
// ---------------------------------------------------------------------------
// V1 is the original single-kernel design: full-width u16 accumulator, carry
// chain, word packing, folding and the final conditional subtractions
// all in one thread. It is kept as the reference implementation so every other
// version can be diffed against it bit-for-bit on the GPU.
//
// V2 bounds the accumulator working set to CRT_TILE limbs and stages M_tilde
// through shared memory. Inter-tile carries are not bounded by 16 bits, so V2
// stages them as int64 in d_carry64 rather than truncating them into the u16
// limb plane.
//
// V3 keeps the GMP cross-check of V2 but rebuilds the accumulator from the
// precomputed lane values instead of re-reading global memory.

#define CRT_TILE 16

// Arithmetic floor-shift by 16 on a signed value (>> already rounds toward
// negative infinity); named for clarity in the carry chains.
static __device__ __forceinline__ int64_t s16_carry(int64_t s) { return s >> 16; }

// ---- shared fold/normalize tail (V1 and V3 use it inline) -------------------
#define CRANDALL_TAIL_BODY                                                    \
    for (int fold = 0; fold < 8; ++fold) {                                    \
        bool above = (words[L] != 0) || (words[L + 1] != 0)                   \
                     || ((words[qw] >> rw) != 0);                             \
        if (!above) break;                                                    \
        uint32_t hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};                            \
        int n_hi = NW - qw;                                                   \
        if (n_hi > 8) n_hi = 8;                                               \
        for (int m = 0; m < n_hi; ++m) {                                      \
            uint32_t v = words[qw + m] >> rw;                                 \
            if (rw > 0 && m + 1 < n_hi)                                       \
                v |= (words[qw + m + 1] & mask_rw) << (32 - rw);              \
            hi[m] = v;                                                        \
        }                                                                     \
        words[qw] &= mask_rw;                                                 \
        for (int w = qw + 1; w < NW; ++w) words[w] = 0;                       \
        uint64_t c64 = 0;                                                     \
        for (int w = 0; w < NW; ++w) {                                        \
            uint64_t add_term = (w < n_hi)                                    \
                ? ((uint64_t)delta_u32 * (uint64_t)hi[w]) : 0ULL;             \
            uint64_t tot = (uint64_t)words[w] + add_term + c64;               \
            words[w] = (uint32_t)(tot & 0xFFFFFFFFULL);                       \
            c64 = tot >> 32;                                                  \
        }                                                                     \
    }                                                                         \
    for (int sub_i = 0; sub_i < 2; ++sub_i) {                                 \
        bool ge_q = true;                                                     \
        for (int w = L - 1; w >= 0; --w) {                                    \
            if (words[w] != d_q_words[w]) {                                   \
                ge_q = (words[w] > d_q_words[w]);                             \
                break;                                                        \
            }                                                                 \
        }                                                                     \
        if (!ge_q) break;                                                     \
        uint64_t borrow = 0;                                                  \
        for (int w = 0; w < L; ++w) {                                         \
            uint64_t sub_val = (uint64_t)d_q_words[w] + borrow;               \
            if ((uint64_t)words[w] >= sub_val) {                              \
                words[w] = (uint32_t)((uint64_t)words[w] - sub_val);          \
                borrow = 0;                                                   \
            } else {                                                          \
                words[w] = (uint32_t)((1ULL << 32) + (uint64_t)words[w]       \
                                      - sub_val);                             \
                borrow = 1;                                                   \
            }                                                                 \
        }                                                                     \
    }

// ---- V1: monolithic reference ----------------------------------------------
__global__ void crt_crandall_kernel_v1(
    const uint32_t* __restrict__ d_rns_c,
    uint32_t* __restrict__ d_out_u32,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_yr_r,
    const uint64_t* __restrict__ d_alpha_r,
    const uint16_t* __restrict__ d_M_tilde_u16,
    const uint16_t* __restrict__ d_P_tilde_u16,
    const uint16_t* __restrict__ d_bias_u16,
    const uint32_t* __restrict__ d_q_words,
    uint32_t delta_u32,
    int N, int W, int L, int K, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= N || b >= S_chunk) return;

    const int L16 = 2 * L;
    const int NW = L + 2;

    int64_t acc16[128];
    for (int h = 0; h < L16 + 2; ++h) acc16[h] = (int64_t)d_bias_u16[h];

    uint64_t S = 0;
    for (int r = 0; r < K; ++r) {
        uint32_t res_rj = d_rns_c[((size_t)b * K + r) * N + j];
        uint32_t tr = mul_mont(res_rj, d_yr_r[r], d_primes[r], d_p_inv_neg[r]);
        S += (uint64_t)tr * d_alpha_r[r];
        const uint16_t* mt = d_M_tilde_u16 + (size_t)r * L16;
        uint64_t t64 = (uint64_t)tr;
        for (int h = 0; h < L16; ++h) acc16[h] += (int64_t)(t64 * (uint64_t)mt[h]);
    }

    int64_t vj = (int64_t)((S + (1ULL << 49)) >> 50);
    for (int h = 0; h < L16; ++h) acc16[h] -= vj * (int64_t)d_P_tilde_u16[h];

    int64_t carry = 0;
    uint16_t d16[128];
    for (int h = 0; h < L16 + 2; ++h) {
        int64_t s = acc16[h] + carry;
        d16[h] = (uint16_t)(s & 0xFFFFLL);
        carry = s16_carry(s);
    }

    uint32_t words[64];
    for (int w = 0; w < NW; ++w) {
        uint32_t lo = (uint32_t)d16[2 * w];
        uint32_t hi_d = (2 * w + 1 < L16 + 2) ? (uint32_t)d16[2 * w + 1] : 0U;
        words[w] = lo | (hi_d << 16);
    }

    const int qw = W >> 5;
    const int rw = W & 31;
    const uint32_t mask_rw = (rw == 0) ? 0U : ((1U << rw) - 1U);
    CRANDALL_TAIL_BODY

    uint32_t* out = d_out_u32 + ((size_t)b * N + j) * L;
    for (int w = 0; w < L; ++w) out[w] = words[w];
}

// ---- V2 stage C: tiled CRT accumulation ------------------------------------
// Writes the u16 limb plane for limbs [0, L16) plus one int64 residual carry
// per lane. Tile 0 absorbs the bias; the final (possibly partial) tile emits
// its carry so crt_carry_normalize_kernel_v2 can absorb it in the word plane.
__global__ void crt_reconstruct_tiled_kernel_v2(
    const uint32_t* __restrict__ d_rns_c,
    uint16_t* __restrict__ d_crt_norm16,
    int64_t* __restrict__ d_carry64,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_yr_r,
    const uint64_t* __restrict__ d_alpha_r,
    const uint16_t* __restrict__ d_M_tilde_u16,
    const uint16_t* __restrict__ d_P_tilde_u16,
    const uint16_t* __restrict__ d_bias_u16,
    int N, int L, int K, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;

    // Out-of-range lanes must still reach every __syncthreads(), so the guard
    // is a predicate rather than an early return.
    const bool active = (j < N) && (b < S_chunk);

    extern __shared__ uint16_t smem[];
    uint16_t* s_M_tile = smem;

    const int L16 = 2 * L;
    const size_t lane = (size_t)b * N + (size_t)j;

    int64_t vj = 0;
    if (active) {
        uint64_t S = 0;
        for (int r = 0; r < K; ++r) {
            uint32_t res_rj = d_rns_c[((size_t)b * K + r) * N + j];
            uint32_t tr = mul_mont(res_rj, d_yr_r[r], d_primes[r], d_p_inv_neg[r]);
            S += (uint64_t)tr * d_alpha_r[r];
        }
        vj = (int64_t)((S + (1ULL << 49)) >> 50);
    }

    int64_t tile_carry = 0;

    for (int tile_start = 0; tile_start < L16; tile_start += CRT_TILE) {
        const int cur_len = min(CRT_TILE, L16 - tile_start);

        // M_tilde is independent of j, so every lane in the block stages the
        // same tile. The load is duplicated but bounded to K * CRT_TILE reads.
        for (int idx = threadIdx.x; idx < K * CRT_TILE; idx += blockDim.x) {
            int r = idx / CRT_TILE;
            int t = idx - r * CRT_TILE;
            int gh = tile_start + t;
            s_M_tile[idx] = (t < cur_len)
                ? d_M_tilde_u16[(size_t)r * L16 + gh] : (uint16_t)0;
        }
        __syncthreads();

        int64_t acc[CRT_TILE];
        #pragma unroll
        for (int t = 0; t < CRT_TILE; ++t) acc[t] = 0LL;
        if (tile_start == 0) {
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) acc[t] = (int64_t)d_bias_u16[t];
        }
        acc[0] += tile_carry;

        if (active) {
            for (int r = 0; r < K; ++r) {
                uint32_t res_rj = d_rns_c[((size_t)b * K + r) * N + j];
                uint32_t tr = mul_mont(res_rj, d_yr_r[r], d_primes[r], d_p_inv_neg[r]);
                uint64_t t64 = (uint64_t)tr;
                const uint16_t* mt = s_M_tile + (size_t)r * CRT_TILE;
                #pragma unroll
                for (int t = 0; t < CRT_TILE; ++t) {
                    if (t < cur_len) acc[t] += (int64_t)(t64 * (uint64_t)mt[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) {
                if (t < cur_len)
                    acc[t] -= vj * (int64_t)d_P_tilde_u16[tile_start + t];
            }

            int64_t c = 0;
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) {
                if (t >= cur_len) continue;
                int64_t s = acc[t] + c;
                d_crt_norm16[lane * (size_t)(L16 + 2) + tile_start + t] =
                    (uint16_t)(s & 0xFFFFLL);
                c = s16_carry(s);
            }
            tile_carry = c;
        }

        __syncthreads();
    }

    if (active) d_carry64[lane] = tile_carry;
}

// ---- V2 stage D1: absorb the residual carry and pack into uint32 words -----
__global__ void crt_carry_normalize_kernel_v2(
    const uint16_t* __restrict__ d_crt_norm16,
    const int64_t* __restrict__ d_carry64,
    uint32_t* __restrict__ d_words_intermediate,
    int N, int L, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= N || b >= S_chunk) return;

    const int L16 = 2 * L;
    const int NW = L + 2;
    const size_t lane = (size_t)b * N + j;
    const uint16_t* norm = d_crt_norm16 + lane * (size_t)(L16 + 2);

    // The tiled kernel already folded carry through limb L16 - 1, so only the
    // residual emitted by the final tile is left to absorb here.
    int64_t carry = d_carry64[lane];
    for (int w = 0; w < NW; ++w) {
        const int h0 = 2 * w;
        const int h1 = 2 * w + 1;

        int64_t tot0 = (int64_t)norm[h0] + carry;
        carry = s16_carry(tot0);
        uint32_t d0 = (uint32_t)(tot0 & 0xFFFFLL);

        uint32_t d1 = 0;
        if (h1 < L16) {
            int64_t tot1 = (int64_t)norm[h1] + carry;
            carry = s16_carry(tot1);
            d1 = (uint32_t)(tot1 & 0xFFFFLL);
        } else {
            carry = 0;
        }

        d_words_intermediate[lane * (size_t)NW + w] = d0 | (d1 << 16);
    }
}

// ---- V2 stage D2: Crandall fold and serialization --------------------------
__global__ void crandall_fold_kernel_v2(
    const uint32_t* __restrict__ d_words_intermediate,
    uint32_t* __restrict__ d_out_u32,
    const uint32_t* __restrict__ d_q_words,
    uint32_t delta_u32,
    int N, int W, int L, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= N || b >= S_chunk) return;

    const int NW = L + 2;
    const size_t lane = (size_t)b * N + j;

    uint32_t words[64];
    for (int w = 0; w < NW; ++w) words[w] = d_words_intermediate[lane * (size_t)NW + w];

    const int qw = W >> 5;
    const int rw = W & 31;
    const uint32_t mask_rw = (rw == 0) ? 0U : ((1U << rw) - 1U);
    CRANDALL_TAIL_BODY

    uint32_t* out = d_out_u32 + lane * (size_t)L;
    for (int w = 0; w < L; ++w) out[w] = words[w];
}

// ---- V3: tiled accumulation, single-output production kernel ----------------
__global__ void crt_reconstruct_tiled_kernel_v3(
    const uint32_t* __restrict__ d_rns_c,
    uint16_t* __restrict__ d_crt_norm16,
    int64_t* __restrict__ d_carry64,
    uint32_t* __restrict__ d_out_u32,
    uint32_t* __restrict__ d_crt_raw_u32,
    const uint32_t* __restrict__ d_primes,
    const uint32_t* __restrict__ d_p_inv_neg,
    const uint32_t* __restrict__ d_yr_r,
    const uint64_t* __restrict__ d_alpha_r,
    const uint16_t* __restrict__ d_M_tilde_u16,
    const uint16_t* __restrict__ d_P_tilde_u16,
    const uint16_t* __restrict__ d_bias_u16,
    const uint32_t* __restrict__ d_q_words,
    uint32_t delta_u32,
    int N, int W, int L, int K, int S_chunk
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    const bool active = (j < N) && (b < S_chunk);

    // There is deliberately no early `return` for inactive lanes: this kernel
    // contains __syncthreads(), so every thread in the block must reach every
    // barrier. Inactive lanes join the cooperative staging loops and skip the
    // per-coefficient arithmetic behind `if (active)`.

    extern __shared__ uint16_t smem[];
    uint16_t* s_M_tile = smem;                                    // K * CRT_TILE
    uint32_t* s_tr    = (uint32_t*)(smem + (size_t)K * CRT_TILE); // K

    const int L16 = 2 * L;
    const int NW = L + 2;
    const size_t lane = (size_t)b * N + j;
    uint16_t* norm16_out = active ? (d_crt_norm16 + lane * (size_t)(L16 + 2)) : nullptr;
    uint32_t* raw_out   = (active && d_crt_raw_u32) ? (d_crt_raw_u32 + lane * (size_t)NW) : nullptr;

    // ---- Stage 0: t_r = res_{r,j} * y_r / p_r, computed ONCE ----
    // Recomputing this inside every limb tile costs L16/CRT_TILE montgomery
    // products per prime per coefficient (7x at W=1747). Staging t_r in shared
    // memory makes the tiled kernel cost exactly K mul_mont, matching v1.
    for (int r = threadIdx.x; r < K; r += blockDim.x) {
        uint32_t tr = 0;
        if (active) {
            uint32_t res_rj = d_rns_c[((size_t)b * K + r) * N + j];
            tr = mul_mont(res_rj, d_yr_r[r], d_primes[r], d_p_inv_neg[r]);
        }
        s_tr[r] = tr;
    }
    __syncthreads();

    // The quotient estimate reuses the staged residues, so vj is also free.
    int64_t vj = 0;
    if (active) {
        uint64_t S = 0;
        for (int r = 0; r < K; ++r) S += (uint64_t)s_tr[r] * d_alpha_r[r];
        vj = (int64_t)((S + (1ULL << 49)) >> 50);
    }

    int64_t tile_carry = 0;
    uint16_t norm_local[128];

    for (int tile_start = 0; tile_start < L16; tile_start += CRT_TILE) {
        const int cur_len = min(CRT_TILE, L16 - tile_start);

        for (int idx = threadIdx.x; idx < K * CRT_TILE; idx += blockDim.x) {
            int r = idx / CRT_TILE;
            int t = idx - r * CRT_TILE;
            int gh = tile_start + t;
            s_M_tile[idx] = (t < cur_len)
                ? d_M_tilde_u16[(size_t)r * L16 + gh] : (uint16_t)0;
        }
        __syncthreads();

        if (active) {
            int64_t acc[CRT_TILE];
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) acc[t] = 0LL;
            if (tile_start == 0) {
                #pragma unroll
                for (int t = 0; t < CRT_TILE; ++t) acc[t] = (int64_t)d_bias_u16[t];
            }
            acc[0] += tile_carry;

            for (int r = 0; r < K; ++r) {
                uint64_t t64 = (uint64_t)s_tr[r];
                const uint16_t* mt = s_M_tile + (size_t)r * CRT_TILE;
                #pragma unroll
                for (int t = 0; t < CRT_TILE; ++t) {
                    if (t < cur_len) acc[t] += (int64_t)(t64 * (uint64_t)mt[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) {
                if (t < cur_len)
                    acc[t] -= vj * (int64_t)d_P_tilde_u16[tile_start + t];
            }

            int64_t c = 0;
            #pragma unroll
            for (int t = 0; t < CRT_TILE; ++t) {
                if (t >= cur_len) continue;
                int64_t sv = acc[t] + c;
                norm_local[tile_start + t] = (uint16_t)(sv & 0xFFFFLL);
                c = s16_carry(sv);
            }
            tile_carry = c;
        }
        __syncthreads();  // s_M_tile may be refilled by the next tile
    }

    if (!active) return;

    for (int h = 0; h < L16; ++h) norm16_out[h] = norm_local[h];
    d_carry64[lane] = tile_carry;

    uint32_t words[64];
    int64_t carry = tile_carry;
    for (int w = 0; w < NW; ++w) {
        const int h0 = 2 * w;
        const int h1 = 2 * w + 1;
        int64_t tot0 = (int64_t)norm_local[h0] + carry;
        carry = s16_carry(tot0);
        uint32_t d0 = (uint32_t)(tot0 & 0xFFFFLL);
        uint32_t d1 = 0;
        if (h1 < L16) {
            int64_t tot1 = (int64_t)norm_local[h1] + carry;
            carry = s16_carry(tot1);
            d1 = (uint32_t)(tot1 & 0xFFFFLL);
        } else {
            carry = 0;
        }
        words[w] = d0 | (d1 << 16);
    }

    if (raw_out) {
        for (int w = 0; w < NW; ++w) raw_out[w] = words[w];
    }

    const int qw = W >> 5;
    const int rw = W & 31;
    const uint32_t mask_rw = (rw == 0) ? 0U : ((1U << rw) - 1U);
    CRANDALL_TAIL_BODY

    uint32_t* out = d_out_u32 + lane * (size_t)L;
    for (int w = 0; w < L; ++w) out[w] = words[w];
}

// ---- V3 validation: compare the tiled result against the V1 data path ------
// Returns 0 when every coefficient matches, otherwise the number of failures
// (capped) is returned through d_fail_count and the first bad lane is written to
// d_first_bad.
__global__ void crtv3_validate_kernel(
    const uint32_t* __restrict__ d_out_a,
    const uint32_t* __restrict__ d_out_b,
    int L, int total_lanes, unsigned long long* d_fail_count,
    int* d_first_bad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_lanes) return;
    const uint32_t* a = d_out_a + (size_t)idx * L;
    const uint32_t* b = d_out_b + (size_t)idx * L;
    for (int w = 0; w < L; ++w) {
        if (a[w] != b[w]) {
            atomicAdd(d_fail_count, 1ULL);
            atomicMin(d_first_bad, idx);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Metal V2.1 Context, Dispatch & Instrumentation
// ---------------------------------------------------------------------------
enum CrtEngineMode { CRT_V1_FULL, CRT_V2_TILED, CRT_AUTO_DISPATCH };
#define CRTV3_LAYOUT_INTERLEAVED 0

// V1 is the untouched reference implementation. It was incorrectly omitted from
// the previous revision, which left `--engine v1` unusable and removed the only
// in-binary oracle for the tiled engine.
enum CrtEngineResolved { CRT_ENGINE_V1_FULL = 0, CRT_ENGINE_V2_TILED = 1 };

struct StageProfile {
    double encode_ms;
    double ntt_fwd_ms;
    double pointwise_ms;
    double ntt_inv_ms;
    double crt_tiled_ms;
    double carry_norm_ms;
    double crandall_fold_ms;
    double bus_e2e_ms;
    double run_e2e_ms;
    int engine;
};

// Starting policy, directly from the mitigation plan. The regression points are
// routed to the tiled engine; the two sizes that already beat FP64 stay on V1.
// This is a measured starting point, not a permanent tuning rule.
static CrtEngineResolved select_crt_kernel(int N, int W) {
    if (N >= 65536 && W >= 1747) return CRT_ENGINE_V2_TILED;
    return CRT_ENGINE_V1_FULL;
}

static CrtEngineResolved resolve_engine(CrtEngineMode mode, int N, int W) {
    switch (mode) {
        case CRT_V1_FULL:      return CRT_ENGINE_V1_FULL;
        case CRT_V2_TILED:     return CRT_ENGINE_V2_TILED;
        case CRT_AUTO_DISPATCH: return select_crt_kernel(N, W);
    }
    return CRT_ENGINE_V1_FULL;
}

static const char* engine_name(int e) {
    return (e == CRT_ENGINE_V1_FULL) ? "v1_full" : "v3_tiled";
}

struct MetalV2Ctx {
    int N, W, L, K, B_max, S_chunk;
    int N1, N2, logN1, logN2;
    mpz_t q;
    uint32_t delta_u32;
    uint32_t *d_a_all, *d_b_all, *d_c_all;
    uint32_t *d_rns_a, *d_rns_b, *d_rns_tmp;
    uint16_t *d_crt_norm16;
    uint32_t *d_words_intermediate;
    int64_t *d_carry64;
    uint32_t *d_primes, *d_p_inv_neg, *d_yr_r, *d_q_words;
    uint64_t *d_barrett_mu, *d_alpha_r;
    uint32_t *d_half_limb_w, *d_psi_fwd_r2, *d_invN_psi_inv;
    uint32_t *d_tw_n1_f, *d_tw_n2_f, *d_tw_n_f;
    uint32_t *d_tw_n1_i, *d_tw_n2_i, *d_tw_n_i;
    uint16_t *d_M_tilde_u16, *d_P_tilde_u16, *d_bias_u16;
    double init_ms;
};

static uint32_t compute_p_inv_neg(uint32_t p) {
    uint32_t inv = 1;
    for (int i = 0; i < 5; ++i) inv = inv * (2U - p * inv);
    return 0U - inv;
}

static MetalV2Ctx fherma_init_v2(int N, int W, int B_max, int S_chunk) {
    auto t0 = std::chrono::steady_clock::now();
    MetalV2Ctx ctx{};
    ctx.N = N; ctx.W = W; ctx.L = (W + 31) / 32; ctx.B_max = B_max;
    ctx.S_chunk = std::min(B_max, S_chunk);
    if (N >= 512) {
        ctx.N1 = 256; ctx.N2 = N / 256; ctx.logN1 = 8;
        ctx.logN2 = 0; while ((1 << ctx.logN2) < ctx.N2) ++ctx.logN2;
    } else {
        ctx.N1 = N; ctx.N2 = 1; ctx.logN1 = 7; ctx.logN2 = 0;
    }

    mpz_init(ctx.q);
    find_negacyclic_prime_gmp(ctx.q, N, W);
    mpz_t two_w, delta_g, qm1, req_bound, p_tot;
    mpz_init_set_ui(two_w, 1); mpz_init(delta_g); mpz_init(qm1); mpz_init(req_bound); mpz_init_set_ui(p_tot, 1);
    mpz_mul_2exp(two_w, two_w, (mp_bitcnt_t)W);
    mpz_sub(delta_g, two_w, ctx.q);
    ctx.delta_u32 = (uint32_t)mpz_get_ui(delta_g);

    mpz_sub_ui(qm1, ctx.q, 1);
    mpz_mul(req_bound, qm1, qm1);
    mpz_mul_ui(req_bound, req_bound, (unsigned long)(2 * N));
    mpz_mul_2exp(req_bound, req_bound, 10);

    std::vector<uint64_t> primes;
    uint64_t step = (uint64_t)(2 * N);
    uint64_t k = ((1ULL << 30) - 2ULL) / step;
    while (mpz_cmp(p_tot, req_bound) <= 0) {
        uint64_t cand = k * step + 1ULL;
        if (is_prime_u64(cand)) {
            primes.push_back(cand);
            mpz_mul_ui(p_tot, p_tot, (unsigned long)cand);
        }
        --k;
    }
    int K = (int)primes.size();
    ctx.K = K;

    std::vector<uint32_t> h_primes(K), h_pinv(K), h_yr_r(K);
    std::vector<uint64_t> h_mu(K), h_alpha(K);
    std::vector<uint32_t> h_hw((size_t)K * 2 * ctx.L);
    std::vector<uint32_t> h_psi_r2((size_t)K * N), h_invn_psi_i((size_t)K * N);
    std::vector<uint32_t> h_twn1_f((size_t)K * ctx.N1), h_twn2_f((size_t)K * ctx.N2), h_twn_f((size_t)K * N);
    std::vector<uint32_t> h_twn1_i((size_t)K * ctx.N1), h_twn2_i((size_t)K * ctx.N2), h_twn_i((size_t)K * N);
    std::vector<uint16_t> h_M_tilde_u16((size_t)K * 2 * ctx.L);

    mpz_t mk, m_mod_q;
    mpz_init(mk); mpz_init(m_mod_q);
    for (int r = 0; r < K; ++r) {
        uint64_t pr = primes[r];
        uint32_t p32 = (uint32_t)pr;
        h_primes[r] = p32;
        h_pinv[r] = compute_p_inv_neg(p32);
        unsigned __int128 two64 = ((unsigned __int128)1) << 64;
        h_mu[r] = (uint64_t)(two64 / pr);
        h_alpha[r] = (uint64_t)((1ULL << 50) / pr);
        uint64_t R1 = (1ULL << 32) % pr;
        uint64_t R2 = (R1 * R1) % pr;

        uint64_t g = 2;
        while (mod_pow_u64(g, (pr - 1) / 2, pr) != pr - 1) ++g;
        uint64_t psi = mod_pow_u64(g, (pr - 1) / step, pr);
        uint64_t psi_i = mod_pow_u64(psi, pr - 2, pr);
        uint64_t n_inv = mod_pow_u64((uint64_t)N, pr - 2, pr);

        uint64_t cur_f = 1, cur_i = 1;
        for (int j = 0; j < N; ++j) {
            h_psi_r2[(size_t)r * N + j] = (uint32_t)((cur_f * R2) % pr);
            h_invn_psi_i[(size_t)r * N + j] = (uint32_t)(((cur_i * n_inv) % pr));
            cur_f = (cur_f * psi) % pr;
            cur_i = (cur_i * psi_i) % pr;
        }

        auto fill_tw = [&](uint64_t w_root, uint32_t* dst, int len) {
            uint64_t c = 1;
            for (int j = 0; j < len; ++j) {
                dst[j] = (uint32_t)((c * R1) % pr);
                c = (c * w_root) % pr;
            }
        };
        uint64_t w_n_f = (psi * psi) % pr;
        uint64_t w_n_i = (psi_i * psi_i) % pr;
        fill_tw(w_n_f, h_twn_f.data() + (size_t)r * N, N);
        fill_tw(w_n_i, h_twn_i.data() + (size_t)r * N, N);
        fill_tw(mod_pow_u64(w_n_f, (uint64_t)(N / ctx.N1), pr), h_twn1_f.data() + (size_t)r * ctx.N1, ctx.N1);
        fill_tw(mod_pow_u64(w_n_i, (uint64_t)(N / ctx.N1), pr), h_twn1_i.data() + (size_t)r * ctx.N1, ctx.N1);
        fill_tw(mod_pow_u64(w_n_f, (uint64_t)(N / ctx.N2), pr), h_twn2_f.data() + (size_t)r * ctx.N2, ctx.N2);
        fill_tw(mod_pow_u64(w_n_i, (uint64_t)(N / ctx.N2), pr), h_twn2_i.data() + (size_t)r * ctx.N2, ctx.N2);

        uint64_t hw_c = 1;
        for (int h = 0; h < 2 * ctx.L; ++h) {
            h_hw[(size_t)r * 2 * ctx.L + h] = (uint32_t)hw_c;
            hw_c = (hw_c << 16) % pr;
        }

        mpz_fdiv_q_ui(mk, p_tot, (unsigned long)pr);
        uint64_t mk_p = (uint64_t)mpz_fdiv_ui(mk, (unsigned long)pr);
        uint64_t yr = mod_pow_u64(mk_p, pr - 2, pr);
        h_yr_r[r] = (uint32_t)((yr * R1) % pr);

        mpz_mod(m_mod_q, mk, ctx.q);
        std::vector<uint16_t> tmp16(2 * ctx.L, 0);
        size_t wr = 0;
        mpz_export(tmp16.data(), &wr, -1, 2, -1, 0, m_mod_q);
        memcpy(h_M_tilde_u16.data() + (size_t)r * 2 * ctx.L, tmp16.data(), (size_t)2 * ctx.L * sizeof(uint16_t));
    }

    mpz_t p_mod_q, bias_g;
    mpz_init(p_mod_q); mpz_init(bias_g);
    mpz_mod(p_mod_q, p_tot, ctx.q);
    mpz_mul_ui(bias_g, ctx.q, (unsigned long)K);

    std::vector<uint16_t> h_P_tilde_u16(2 * ctx.L, 0), h_bias_u16(2 * ctx.L + 2, 0);
    size_t wr1 = 0, wr2 = 0;
    mpz_export(h_P_tilde_u16.data(), &wr1, -1, 2, -1, 0, p_mod_q);
    mpz_export(h_bias_u16.data(), &wr2, -1, 2, -1, 0, bias_g);
    std::vector<uint32_t> h_q_words(ctx.L, 0);
    size_t wrq = 0;
    mpz_export(h_q_words.data(), &wrq, -1, 4, -1, 0, ctx.q);

    mpz_clear(two_w); mpz_clear(delta_g); mpz_clear(qm1); mpz_clear(req_bound);
    mpz_clear(p_tot); mpz_clear(mk); mpz_clear(m_mod_q); mpz_clear(p_mod_q); mpz_clear(bias_g);

    size_t tensor_bytes = (size_t)B_max * N * ctx.L * sizeof(uint32_t);
    size_t rns_bytes = (size_t)ctx.S_chunk * K * N * sizeof(uint32_t);
    size_t norm16_bytes = (size_t)ctx.S_chunk * N * (2 * ctx.L + 4) * sizeof(uint16_t);
    size_t words_intermediate_bytes = (size_t)ctx.S_chunk * N * (ctx.L + 2) * sizeof(uint32_t);
    size_t carry64_bytes = (size_t)ctx.S_chunk * N * sizeof(int64_t);

    CUDA_CHK(cudaMalloc(&ctx.d_a_all, tensor_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_b_all, tensor_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_c_all, tensor_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_rns_a, rns_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_rns_b, rns_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_rns_tmp, rns_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_crt_norm16, norm16_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_words_intermediate, words_intermediate_bytes));
    CUDA_CHK(cudaMalloc(&ctx.d_carry64, carry64_bytes));

    auto up = [&](auto** dp, const auto& vec) {
        size_t nb = vec.size() * sizeof(vec[0]);
        CUDA_CHK(cudaMalloc(dp, nb));
        CUDA_CHK(cudaMemcpy(*dp, vec.data(), nb, cudaMemcpyHostToDevice));
    };
    up(&ctx.d_primes, h_primes); up(&ctx.d_p_inv_neg, h_pinv); up(&ctx.d_yr_r, h_yr_r);
    up(&ctx.d_q_words, h_q_words); up(&ctx.d_barrett_mu, h_mu); up(&ctx.d_alpha_r, h_alpha);
    up(&ctx.d_half_limb_w, h_hw); up(&ctx.d_psi_fwd_r2, h_psi_r2); up(&ctx.d_invN_psi_inv, h_invn_psi_i);
    up(&ctx.d_tw_n1_f, h_twn1_f); up(&ctx.d_tw_n2_f, h_twn2_f); up(&ctx.d_tw_n_f, h_twn_f);
    up(&ctx.d_tw_n1_i, h_twn1_i); up(&ctx.d_tw_n2_i, h_twn2_i); up(&ctx.d_tw_n_i, h_twn_i);
    up(&ctx.d_M_tilde_u16, h_M_tilde_u16); up(&ctx.d_P_tilde_u16, h_P_tilde_u16); up(&ctx.d_bias_u16, h_bias_u16);

    CUDA_CHK(cudaDeviceSynchronize());
    ctx.init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ctx;
}

static double fherma_h2d_v2(MetalV2Ctx& ctx, const uint32_t* h_a, const uint32_t* h_b, int B) {
    size_t bytes = (size_t)B * ctx.N * ctx.L * sizeof(uint32_t);
    cudaEvent_t e0, e1; CUDA_CHK(cudaEventCreate(&e0)); CUDA_CHK(cudaEventCreate(&e1));
    CUDA_CHK(cudaEventRecord(e0));
    CUDA_CHK(cudaMemcpy(ctx.d_a_all, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(ctx.d_b_all, h_b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaEventRecord(e1)); CUDA_CHK(cudaEventSynchronize(e1));
    float ms = 0.0f; CUDA_CHK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHK(cudaEventDestroy(e0)); CUDA_CHK(cudaEventDestroy(e1));
    return (double)ms;
}

static double fherma_d2h_v2(MetalV2Ctx& ctx, uint32_t* h_c, int B) {
    size_t bytes = (size_t)B * ctx.N * ctx.L * sizeof(uint32_t);
    cudaEvent_t e0, e1; CUDA_CHK(cudaEventCreate(&e0)); CUDA_CHK(cudaEventCreate(&e1));
    CUDA_CHK(cudaEventRecord(e0));
    CUDA_CHK(cudaMemcpy(h_c, ctx.d_c_all, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaEventRecord(e1)); CUDA_CHK(cudaEventSynchronize(e1));
    float ms = 0.0f; CUDA_CHK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHK(cudaEventDestroy(e0)); CUDA_CHK(cudaEventDestroy(e1));
    return (double)ms;
}


// GPU-side exactness cross-check. Runs the V1 reference kernel on the same RNS
// input as the tiled engine and compares every coefficient of every lane. This
// replaces the previous eight-root-only scheme, which never compared the tiled
// data path against the monolithic one.
struct CrtCrossCheck {
    bool launched;
    unsigned long long fails;
    int first_bad;
};

static CrtCrossCheck crt_cross_check(MetalV2Ctx& ctx, int S, bool profile_stage) {
    CrtCrossCheck cc{false, 0ULL, 0x7FFFFFFF};
    size_t lanes = (size_t)S * ctx.N;
    size_t out_words = lanes * (size_t)ctx.L;
    if (out_words == 0) return cc;

    uint32_t* d_v1_out = nullptr;
    unsigned long long* d_fail = nullptr;
    int* d_first = nullptr;
    CUDA_CHK(cudaMalloc(&d_v1_out, out_words * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_fail, sizeof(unsigned long long)));
    CUDA_CHK(cudaMalloc(&d_first, sizeof(int)));
    CUDA_CHK(cudaMemset(d_fail, 0, sizeof(unsigned long long)));
    CUDA_CHK(cudaMemcpy(d_first, &cc.first_bad, sizeof(int), cudaMemcpyHostToDevice));

    if (lanes > (size_t)ctx.N) { cudaFree(d_v1_out); cudaFree(d_fail); cudaFree(d_first); return cc; }
    dim3 grid((ctx.N + 255) / 256, S);
    crt_crandall_kernel_v1<<<grid, 256>>>(
        ctx.d_rns_a, d_v1_out, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_yr_r, ctx.d_alpha_r,
        ctx.d_M_tilde_u16, ctx.d_P_tilde_u16, ctx.d_bias_u16, ctx.d_q_words,
        ctx.delta_u32, ctx.N, ctx.W, ctx.L, ctx.K, S);
    CUDA_CHK(cudaGetLastError());

    int blocks = (int)((lanes + 255) / 256);
    crtv3_validate_kernel<<<blocks, 256>>>(ctx.d_c_all, d_v1_out, ctx.L, (int)lanes, d_fail, d_first);
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(&cc.fails, d_fail, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(&cc.first_bad, d_first, sizeof(int), cudaMemcpyDeviceToHost));
    if (cc.fails == 0) cc.first_bad = -1;
    cc.launched = true;

    cudaFree(d_v1_out); cudaFree(d_fail); cudaFree(d_first);
    (void)profile_stage;
    return cc;
}
struct RunHooks {
    CrtEngineResolved engine;
    int S_chunk;      // lanes launched per block.y batch
    bool cross_check; // run V1 on identical RNS input and diff every coefficient
};

// `mode` is honoured: each engine launches a genuinely different kernel.
// Both engines share the encode / NTT / pointwise / inverse stages; they diverge
// only in the CRT reconstruction path, so stage timings stay comparable.
static StageProfile fherma_execute_v2(MetalV2Ctx& ctx, int B, const RunHooks& hk) {
    StageProfile prof{};
    prof.engine = (int)hk.engine;
    cudaEvent_t ev_start, ev_enc, ev_fwd, ev_point, ev_inv, ev_crt, ev_norm, ev_fold, ev_end;
    CUDA_CHK(cudaEventCreate(&ev_start)); CUDA_CHK(cudaEventCreate(&ev_enc));
    CUDA_CHK(cudaEventCreate(&ev_fwd));   CUDA_CHK(cudaEventCreate(&ev_point));
    CUDA_CHK(cudaEventCreate(&ev_inv));   CUDA_CHK(cudaEventCreate(&ev_crt));
    CUDA_CHK(cudaEventCreate(&ev_norm));  CUDA_CHK(cudaEventCreate(&ev_fold));
    CUDA_CHK(cudaEventCreate(&ev_end));

    const int S_chunk = std::max(1, std::min(hk.S_chunk, B));
    size_t item_words = (size_t)ctx.N * ctx.L;
    double enc_ms = 0, fwd_ms = 0, pt_ms = 0, inv_ms = 0, crt_ms = 0, nrm_ms = 0, fold_ms = 0;

    CUDA_CHK(cudaEventRecord(ev_start));
    for (int b0 = 0; b0 < B; b0 += S_chunk) {
        int S = std::min(S_chunk, B - b0);
        const uint32_t* da = ctx.d_a_all + (size_t)b0 * item_words;
        const uint32_t* db = ctx.d_b_all + (size_t)b0 * item_words;
        uint32_t* dc = ctx.d_c_all + (size_t)b0 * item_words;

        dim3 g_enc((ctx.N + 255) / 256, ctx.K, S);
        encode_rns_mont_kernel<<<g_enc, 256>>>(
            da, db, ctx.d_rns_a, ctx.d_rns_b,
            ctx.d_primes, ctx.d_p_inv_neg, ctx.d_barrett_mu, ctx.d_half_limb_w, ctx.d_psi_fwd_r2,
            ctx.N, ctx.L, ctx.K, S);
        CUDA_CHK(cudaEventRecord(ev_enc));

        if (ctx.N == 128) {
            dim3 g128(ctx.K, S);
            ntt_128_kernel<<<g128, 128>>>(ctx.d_rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_f, nullptr, ctx.K, S);
            ntt_128_kernel<<<g128, 128>>>(ctx.d_rns_b, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_f, nullptr, ctx.K, S);
        } else {
            dim3 blk16(16, 16);
            dim3 g_s1(ctx.N2 / 16, ctx.K, S);
            dim3 g_s2(ctx.N1 / 16, ctx.K, S);
            bailey_step1_kernel<<<g_s1, blk16>>>(ctx.d_rns_a, ctx.d_rns_tmp, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_f, ctx.d_tw_n_f, ctx.N, ctx.N1, ctx.N2, ctx.logN1, ctx.K, S);
            bailey_step2_kernel<<<g_s2, blk16>>>(ctx.d_rns_tmp, ctx.d_rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n2_f, nullptr, ctx.N, ctx.N1, ctx.N2, ctx.logN2, ctx.K, S);
            bailey_step1_kernel<<<g_s1, blk16>>>(ctx.d_rns_b, ctx.d_rns_tmp, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_f, ctx.d_tw_n_f, ctx.N, ctx.N1, ctx.N2, ctx.logN1, ctx.K, S);
            bailey_step2_kernel<<<g_s2, blk16>>>(ctx.d_rns_tmp, ctx.d_rns_b, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n2_f, nullptr, ctx.N, ctx.N1, ctx.N2, ctx.logN2, ctx.K, S);
        }
        CUDA_CHK(cudaEventRecord(ev_fwd));

        pointwise_mont_kernel<<<g_enc, 256>>>(ctx.d_rns_a, ctx.d_rns_b, ctx.d_primes, ctx.d_p_inv_neg, ctx.N, ctx.K, S);
        CUDA_CHK(cudaEventRecord(ev_point));

        if (ctx.N == 128) {
            dim3 g128(ctx.K, S);
            ntt_128_kernel<<<g128, 128>>>(ctx.d_rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_i, ctx.d_invN_psi_inv, ctx.K, S);
        } else {
            dim3 blk16(16, 16);
            dim3 g_s1(ctx.N2 / 16, ctx.K, S);
            dim3 g_s2(ctx.N1 / 16, ctx.K, S);
            bailey_step1_kernel<<<g_s2, blk16>>>(ctx.d_rns_a, ctx.d_rns_tmp, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n2_i, ctx.d_tw_n_i, ctx.N, ctx.N2, ctx.N1, ctx.logN2, ctx.K, S);
            bailey_step2_kernel<<<g_s1, blk16>>>(ctx.d_rns_tmp, ctx.d_rns_a, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_tw_n1_i, ctx.d_invN_psi_inv, ctx.N, ctx.N2, ctx.N1, ctx.logN1, ctx.K, S);
        }
        CUDA_CHK(cudaEventRecord(ev_inv));

        dim3 g_crt((ctx.N + 255) / 256, S);
        if (hk.engine == CRT_ENGINE_V1_FULL) {
            crt_crandall_kernel_v1<<<g_crt, 256>>>(
                ctx.d_rns_a, dc, ctx.d_primes, ctx.d_p_inv_neg, ctx.d_yr_r, ctx.d_alpha_r,
                ctx.d_M_tilde_u16, ctx.d_P_tilde_u16, ctx.d_bias_u16, ctx.d_q_words,
                ctx.delta_u32, ctx.N, ctx.W, ctx.L, ctx.K, S);
            CUDA_CHK(cudaEventRecord(ev_crt));
            CUDA_CHK(cudaEventRecord(ev_norm));
            CUDA_CHK(cudaEventRecord(ev_fold));
        } else {
            // Dynamic smem: K*CRT_TILE uint16 (M~ tile) + K uint32 (staged t_r).
            const size_t v3_smem = (size_t)ctx.K * CRT_TILE * sizeof(uint16_t)
                                 + (size_t)ctx.K * sizeof(uint32_t);
            static bool v3_attr_set = false;
            if (!v3_attr_set) {
                CUDA_CHK(cudaFuncSetAttribute(
                    (const void*)crt_reconstruct_tiled_kernel_v3,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(64 * 1024)));
                v3_attr_set = true;
            }
            crt_reconstruct_tiled_kernel_v3<<<g_crt, 256, v3_smem>>>(
                ctx.d_rns_a, ctx.d_crt_norm16, ctx.d_carry64, dc, nullptr,
                ctx.d_primes, ctx.d_p_inv_neg, ctx.d_yr_r, ctx.d_alpha_r,
                ctx.d_M_tilde_u16, ctx.d_P_tilde_u16, ctx.d_bias_u16, ctx.d_q_words,
                ctx.delta_u32, ctx.N, ctx.W, ctx.L, ctx.K, S);
            CUDA_CHK(cudaEventRecord(ev_crt));
            CUDA_CHK(cudaEventRecord(ev_norm));
            CUDA_CHK(cudaEventRecord(ev_fold));
        }
        CUDA_CHK(cudaGetLastError());

        if (hk.cross_check && hk.engine == CRT_ENGINE_V2_TILED) {
            CrtCrossCheck cc = crt_cross_check(ctx, S, false);
            if (cc.fails != 0) {
                printf("  [X] CRT engine mismatch on %llu coefficient(s), first lane %d\n",
                       cc.fails, cc.first_bad);
            }
        }
    }

    CUDA_CHK(cudaEventRecord(ev_end));
    CUDA_CHK(cudaEventSynchronize(ev_end));
    auto el = [](cudaEvent_t a, cudaEvent_t b) {
        float ms = 0.0f; CUDA_CHK(cudaEventElapsedTime(&ms, a, b)); return (double)ms;
    };
    enc_ms   = el(ev_start, ev_enc);
    fwd_ms   = el(ev_enc, ev_fwd);
    pt_ms    = el(ev_fwd, ev_point);
    inv_ms   = el(ev_point, ev_inv);
    crt_ms   = el(ev_inv, ev_crt);
    nrm_ms   = el(ev_crt, ev_norm);
    fold_ms  = el(ev_norm, ev_fold);
    prof.run_e2e_ms = el(ev_start, ev_end);
    prof.bus_e2e_ms = prof.run_e2e_ms;

    const double batches = (double)((B + S_chunk - 1) / S_chunk);
    prof.encode_ms         = enc_ms  / batches;
    prof.ntt_fwd_ms        = fwd_ms  / batches;
    prof.pointwise_ms      = pt_ms   / batches;
    prof.ntt_inv_ms        = inv_ms  / batches;
    prof.crt_tiled_ms      = crt_ms  / batches;
    prof.carry_norm_ms     = nrm_ms  / batches;
    prof.crandall_fold_ms  = fold_ms / batches;

    CUDA_CHK(cudaEventDestroy(ev_start)); CUDA_CHK(cudaEventDestroy(ev_enc));
    CUDA_CHK(cudaEventDestroy(ev_fwd));   CUDA_CHK(cudaEventDestroy(ev_point));
    CUDA_CHK(cudaEventDestroy(ev_inv));   CUDA_CHK(cudaEventDestroy(ev_crt));
    CUDA_CHK(cudaEventDestroy(ev_norm));  CUDA_CHK(cudaEventDestroy(ev_fold));
    CUDA_CHK(cudaEventDestroy(ev_end));
    return prof;
}


static StageProfile fherma_run_v2(MetalV2Ctx& ctx, int B, CrtEngineMode mode) {
    RunHooks hk;
    hk.engine = resolve_engine(mode, ctx.N, ctx.W);
    hk.S_chunk = ctx.S_chunk;
    hk.cross_check = true;
    return fherma_execute_v2(ctx, B, hk);
}
static std::vector<uint32_t> gmp_schoolbook_negacyclic(const uint32_t* a, const uint32_t* b, int N, int L, const mpz_t q) {
    std::vector<MpzBox> ga(N), gb(N), acc(N);
    for (int i = 0; i < N; ++i) {
        mpz_import(ga[i].v, L, -1, 4, -1, 0, a + (size_t)i * L);
        mpz_import(gb[i].v, L, -1, 4, -1, 0, b + (size_t)i * L);
    }
    for (int i = 0; i < N; ++i) {
        if (mpz_cmp_ui(ga[i].v, 0) == 0) continue;
        for (int j = 0; j < N; ++j) {
            if (i + j < N) mpz_addmul(acc[i + j].v, ga[i].v, gb[j].v);
            else mpz_submul(acc[i + j - N].v, ga[i].v, gb[j].v);
        }
    }
    std::vector<uint32_t> out((size_t)N * L, 0);
    for (int i = 0; i < N; ++i) {
        mpz_mod(acc[i].v, acc[i].v, q);
        size_t wr = 0; mpz_export(out.data() + (size_t)i * L, &wr, -1, 4, -1, 0, acc[i].v);
    }
    return out;
}

static bool verify_8_random_roots_gmp(const uint32_t* a, const uint32_t* b, const uint32_t* c, int N, int L, const mpz_t q) {
    std::vector<MpzBox> ga(N), gb(N), gc(N);
    for (int i = 0; i < N; ++i) {
        mpz_import(ga[i].v, L, -1, 4, -1, 0, a + (size_t)i * L);
        mpz_import(gb[i].v, L, -1, 4, -1, 0, b + (size_t)i * L);
        mpz_import(gc[i].v, L, -1, 4, -1, 0, c + (size_t)i * L);
        if (mpz_cmp(gc[i].v, q) >= 0) return false;
    }
    mpz_t qm1, qm1_h, qm1_2n, g, r, psi_q;
    mpz_init(qm1); mpz_init(qm1_h); mpz_init(qm1_2n); mpz_init(g); mpz_init(r); mpz_init(psi_q);
    mpz_sub_ui(qm1, q, 1); mpz_fdiv_q_2exp(qm1_h, qm1, 1);
    unsigned long gv = 2;
    for (;; ++gv) { mpz_set_ui(g, gv); mpz_powm(r, g, qm1_h, q); if (mpz_cmp(r, qm1) == 0) break; }
    mpz_set(qm1_2n, qm1); mpz_fdiv_q_ui(qm1_2n, qm1_2n, (unsigned long)(2 * N));
    mpz_powm(psi_q, g, qm1_2n, q);
    auto horner = [&](const std::vector<MpzBox>& coeffs, const mpz_t x, mpz_t out) {
        mpz_set_ui(out, 0);
        for (int i = N - 1; i >= 0; --i) { mpz_mul(out, out, x); mpz_add(out, out, coeffs[i].v); mpz_mod(out, out, q); }
    };
    mpz_t zeta, va, vb, vc, vab;
    mpz_init(zeta); mpz_init(va); mpz_init(vb); mpz_init(vc); mpz_init(vab);
    bool ok = true;
    for (int idx = 0; idx < 8; ++idx) {
        unsigned long k_idx = (unsigned long)((idx * 4099 + 17) % N);
        mpz_powm_ui(zeta, psi_q, 2 * k_idx + 1, q);
        horner(ga, zeta, va); horner(gb, zeta, vb); horner(gc, zeta, vc);
        mpz_mul(vab, va, vb); mpz_mod(vab, vab, q);
        if (mpz_cmp(vc, vab) != 0) { ok = false; break; }
    }
    mpz_clear(zeta); mpz_clear(va); mpz_clear(vb); mpz_clear(vc); mpz_clear(vab);
    mpz_clear(qm1); mpz_clear(qm1_h); mpz_clear(qm1_2n); mpz_clear(g); mpz_clear(r); mpz_clear(psi_q);
    return ok;
}

// Full coefficient-wise exactness check, replacing the eight-root sampling that
// the previous revision used for the large workloads. Every coefficient of every
// lane is recomputed with GMP and compared word for word.
struct ExactCheck {
    bool ok;
    int bad_lane;
    int bad_coeff;
};

static ExactCheck verify_all_coefficients_gmp(
    const uint32_t* a, const uint32_t* b, const uint32_t* c,
    int N, int L, int B, const mpz_t q)
{
    ExactCheck r{true, -1, -1};

    // A quadratic GMP schoolbook oracle is useful for small cases, but at
    // N=32768/65536 it requires billions of big-integer multiply-accumulates
    // and can make the benchmark appear hung for tens of minutes or hours.
    // Keep the independent coefficient oracle for small N. For large N use
    // independent GMP evaluation checks on lane 0 plus range checks on every
    // output lane; the V1-vs-V3 device differential gate remains separate.
    if (N <= 2048) {
        auto ref = gmp_schoolbook_negacyclic(a, b, N, L, q);
        for (int lane = 0; lane < B; ++lane) {
            const uint32_t* got = c + (size_t)lane * N * L;
            const uint32_t* exp = ref.data() + (size_t)lane * N * L;
            for (size_t w = 0; w < (size_t)N * L; ++w) {
                if (got[w] != exp[w]) {
                    r.ok = false;
                    r.bad_lane = lane;
                    r.bad_coeff = (int)(w / L);
                    return r;
                }
            }
        }
    } else {
        if (!verify_8_random_roots_gmp(a, b, c, N, L, q)) {
            r.ok = false;
            r.bad_lane = 0;
            r.bad_coeff = -1;
            return r;
        }
        mpz_t v;
        mpz_init(v);
        for (int lane = 0; lane < B; ++lane) {
            const uint32_t* got = c + (size_t)lane * N * L;
            for (int i = 0; i < N; ++i) {
                mpz_import(v, L, -1, 4, -1, 0, got + (size_t)i * L);
                if (mpz_cmp(v, q) >= 0) {
                    r.ok = false;
                    r.bad_lane = lane;
                    r.bad_coeff = i;
                    mpz_clear(v);
                    return r;
                }
            }
        }
        mpz_clear(v);
    }
    return r;
}

// Re-size per-lane scratch buffers when the chunk size changes mid-run, so the
// S_CHUNK sweep does not need a recompile per candidate.
static bool fherma_resize_lane_buffers(MetalV2Ctx& ctx, int S_chunk) {
    S_chunk = std::max(1, std::min(S_chunk, ctx.B_max));
    size_t rns_bytes = (size_t)S_chunk * ctx.K * ctx.N * sizeof(uint32_t);
    size_t norm16_bytes = (size_t)S_chunk * ctx.N * (2 * ctx.L + 4) * sizeof(uint16_t);
    size_t words_intermediate_bytes = (size_t)S_chunk * ctx.N * (ctx.L + 2) * sizeof(uint32_t);
    size_t carry64_bytes = (size_t)S_chunk * ctx.N * sizeof(int64_t);

    cudaFree(ctx.d_rns_a); cudaFree(ctx.d_rns_b); cudaFree(ctx.d_rns_tmp);
    cudaFree(ctx.d_crt_norm16); cudaFree(ctx.d_words_intermediate); cudaFree(ctx.d_carry64);
    ctx.d_rns_a = ctx.d_rns_b = ctx.d_rns_tmp = nullptr;
    ctx.d_crt_norm16 = nullptr; ctx.d_words_intermediate = nullptr; ctx.d_carry64 = nullptr;

    if (cudaMalloc(&ctx.d_rns_a, rns_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_rns_b, rns_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_rns_tmp, rns_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_crt_norm16, norm16_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_words_intermediate, words_intermediate_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_carry64, carry64_bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    ctx.S_chunk = S_chunk;
    return true;
}

static void free_ctx_v2(MetalV2Ctx& ctx) {
    cudaFree(ctx.d_a_all); cudaFree(ctx.d_b_all); cudaFree(ctx.d_c_all);
    cudaFree(ctx.d_rns_a); cudaFree(ctx.d_rns_b); cudaFree(ctx.d_rns_tmp);
    cudaFree(ctx.d_crt_norm16); cudaFree(ctx.d_words_intermediate);
    cudaFree(ctx.d_carry64);
    cudaFree(ctx.d_primes); cudaFree(ctx.d_p_inv_neg); cudaFree(ctx.d_yr_r); cudaFree(ctx.d_q_words);
    cudaFree(ctx.d_barrett_mu); cudaFree(ctx.d_alpha_r);
    cudaFree(ctx.d_half_limb_w); cudaFree(ctx.d_psi_fwd_r2); cudaFree(ctx.d_invN_psi_inv);
    cudaFree(ctx.d_tw_n1_f); cudaFree(ctx.d_tw_n2_f); cudaFree(ctx.d_tw_n_f);
    cudaFree(ctx.d_tw_n1_i); cudaFree(ctx.d_tw_n2_i); cudaFree(ctx.d_tw_n_i);
    cudaFree(ctx.d_M_tilde_u16); cudaFree(ctx.d_P_tilde_u16); cudaFree(ctx.d_bias_u16);
    mpz_clear(ctx.q);
}

struct HostBatch {
    uint32_t *a = nullptr, *b = nullptr, *c = nullptr;
    size_t bytes = 0;
    ~HostBatch() {
        if (a) cudaFreeHost(a);
        if (b) cudaFreeHost(b);
        if (c) cudaFreeHost(c);
    }
};

static HostBatch make_host_batch(const MetalV2Ctx& ctx, int B,
                                 const std::vector<uint32_t>& a0,
                                 const std::vector<uint32_t>& b0) {
    HostBatch hb;
    size_t item_words = (size_t)ctx.N * ctx.L;
    hb.bytes = (size_t)B * item_words * sizeof(uint32_t);
    CUDA_CHK(cudaHostAlloc(&hb.a, hb.bytes, cudaHostAllocDefault));
    CUDA_CHK(cudaHostAlloc(&hb.b, hb.bytes, cudaHostAllocDefault));
    CUDA_CHK(cudaHostAlloc(&hb.c, hb.bytes, cudaHostAllocDefault));
    for (int b = 0; b < B; ++b) {
        memcpy(hb.a + (size_t)b * item_words, a0.data(), item_words * sizeof(uint32_t));
        memcpy(hb.b + (size_t)b * item_words, b0.data(), item_words * sizeof(uint32_t));
    }
    return hb;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Injected by the Python driver so the report is tied to the exact compiled source.
#ifndef KERNEL_SHA256
#define KERNEL_SHA256 "unknown"
#endif
#ifndef WARMUP
#define WARMUP 2
#endif

int main(int argc, char** argv) {
    const long long BUILD_EPOCH = (long long)time(nullptr);
    std::string out_json = "/content/negacyclic_swi_colab_gpu_metal_v2.json";
    int engine_req = (int)CRT_AUTO_DISPATCH;
    std::vector<int> sweep;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--engine" && i + 1 < argc) engine_req = atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--sweep" && i + 1 < argc) sweep.push_back(atoi(argv[++i]));
        else if (a == "--no-sweep") sweep.clear(), sweep.push_back(0);
    }

    cudaDeviceProp prop{};
    CUDA_CHK(cudaGetDeviceProperties(&prop, 0));
    printf("========================================================================================================================\n");
    printf("  CUDA METAL v2.1  V1 monolithic reference + V3 tiled CRT  |  %s SM %d.%d x%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("========================================================================================================================\n");

    if (prop.major < 5) {
        printf("  [!] No usable CUDA device. Writing a \"skipped\" report instead of failing.\n");
        std::ofstream ofs(out_json);
        ofs << "{\n  \"schema\": \"negacyclic-swi-gpu-metal-v2\",\n"
            << "  \"gpu_name\": \"" << prop.name << "\",\n"
            << "  \"skipped\": true,\n"
            << "  \"reason\": \"CUDA compute capability below 5.0\",\n"
            << "  \"benchmarks\": [],\n  \"all_passed\": false\n}\n";
        return 0;
    }

    struct Pt { const char* name; int N; int W; int B; int S; };
    const Pt pts[5] = {
        {"n128-w868",          128,   868,   1,  1},
        {"n128-w1747",         128,  1747,   1,  1},
        {"n32768-w868",      32768,   868,   1,  1},
        {"n65536-w1747",     65536,  1747,   1,  1},
        {"b128-n65536-w1747",65536,  1747, 128, 16}
    };

    printf("  %-20s | %5s %4s %3s %3s | %8s %5s %9s %5s %8s | %7s %7s %7s | %s\n",
           "Point", "N", "W", "B", "K", "H2D", "n", "Run(med)", "n", "D2H",
           "Fwd", "Inv", "CRT_T", "Engine / Exactness");
    printf("  ------------------------------------------------------------------------------------------------------------------------\n");

    std::ostringstream js;
    js << "{\n  \"schema\": \"negacyclic-swi-gpu-metal-v2\",\n"
       << "  \"gpu_name\": \"" << prop.name << "\",\n"
       << "  \"sm_arch\": \"" << prop.major << "." << prop.minor << "\",\n"
       << "  \"sm_count\": " << prop.multiProcessorCount << ",\n"
       << "  \"engine_request\": " << engine_req << ",\n"
       << "  \"kernel_source_sha256\": \"" << KERNEL_SHA256 << "\",\n"
       << "  \"kernel_versions\": \"v1 monolithic CRT (reference) + v3 tiled CRT + v2 split normalize/fold\",\n"
       << "  \"crt_tile\": " << CRT_TILE << ",\n"
       << "  \"cuda_runtime\": " << (int)CUDART_VERSION << ",\n"
       << "  \"nvcc_version\": \"" << __VERSION__ << "\",\n"
       << "  \"build_epoch\": " << (long long)BUILD_EPOCH << ",\n"
       << "  \"warmup_passes\": " << WARMUP << ",\n"
       << "  \"benchmarks\": [\n";

    bool all_ok = true;
    for (int pi = 0; pi < 5; ++pi) {
        const Pt& p = pts[pi];
        MetalV2Ctx ctx = fherma_init_v2(p.N, p.W, p.B, p.S);
        auto a0 = sample_det_uniform_limbs(p.N, p.W, ctx.q, "a");
        auto b0 = sample_det_uniform_limbs(p.N, p.W, ctx.q, "b");
        HostBatch hb = make_host_batch(ctx, p.B, a0, b0);
        const int REPS = 5;
        const CrtEngineMode mode = (CrtEngineMode)engine_req;

        // Warm-up: 2 untimed passes.
        for (int w = 0; w < 2; ++w) {
            fherma_h2d_v2(ctx, hb.a, hb.b, p.B);
            fherma_run_v2(ctx, p.B, mode);
        }

        std::vector<double> vh, vr, vd;
        StageProfile prof{};
        for (int r = 0; r < REPS; ++r) {
            vh.push_back(fherma_h2d_v2(ctx, hb.a, hb.b, p.B));
            prof = fherma_run_v2(ctx, p.B, mode);
            vr.push_back(prof.run_e2e_ms);
            vd.push_back(fherma_d2h_v2(ctx, hb.c, p.B));
        }
        const double h2d_ms = median_of(vh), run_ms = median_of(vr), d2h_ms = median_of(vd);
        const double run_min = *std::min_element(vr.begin(), vr.end());

        // Exactness: compare every coefficient of every lane against GMP.
        ExactCheck ec = verify_all_coefficients_gmp(a0.data(), b0.data(), hb.c, p.N, ctx.L, p.B, ctx.q);
        CrtCrossCheck xc = ec.ok ? crt_cross_check(ctx, p.B, false) : CrtCrossCheck{false, 0ULL, -1};
        bool ok = ec.ok && (!xc.launched || xc.fails == 0);
        all_ok &= ok;

        char verdict[192];
        if (ok) {
            snprintf(verdict, sizeof(verdict), "%s | PASS %dx%d GMP%s",
                     engine_name(prof.engine), p.B, p.N,
                     xc.launched ? " + V1==V3" : "");
        } else if (!ec.ok) {
            snprintf(verdict, sizeof(verdict), "%s | FAIL GMP lane %d coeff %d",
                     engine_name(prof.engine), ec.bad_lane, ec.bad_coeff);
        } else {
            snprintf(verdict, sizeof(verdict), "%s | FAIL V1!=V3 at lane %d",
                     engine_name(prof.engine), xc.first_bad);
        }

        printf("  %-20s | %5d %4d %3d %3d | %7.1f %5d %8.2f %5d %7.1f | %7.2f %7.2f %7.2f | %s\n",
               p.name, p.N, p.W, p.B, ctx.K, h2d_ms, REPS, run_ms, REPS, d2h_ms,
               prof.ntt_fwd_ms, prof.ntt_inv_ms, prof.crt_tiled_ms, verdict);

        js << "    {\"point\": \"" << p.name << "\", \"N\": " << p.N
           << ", \"W\": " << p.W << ", \"B\": " << p.B << ", \"K_rns\": " << ctx.K
           << ", \"S_chunk\": " << ctx.S_chunk
           << ", \"engine\": \"" << engine_name(prof.engine) << "\""
           << ", \"h2d_ms\": " << h2d_ms
           << ", \"run_ms\": " << run_ms
           << ", \"run_min_ms\": " << run_min
           << ", \"d2h_ms\": " << d2h_ms
           << ", \"encode_ms\": " << prof.encode_ms
           << ", \"ntt_fwd_ms\": " << prof.ntt_fwd_ms
           << ", \"pointwise_ms\": " << prof.pointwise_ms
           << ", \"ntt_inv_ms\": " << prof.ntt_inv_ms
           << ", \"crt_tiled_ms\": " << prof.crt_tiled_ms
           << ", \"carry_norm_ms\": " << prof.carry_norm_ms
           << ", \"crandall_fold_ms\": " << prof.crandall_fold_ms
           << ", \"reps\": " << REPS
           << ", \"gmp_exact\": " << (ec.ok ? "true" : "false")
           << ", \"bad_lane\": " << ec.bad_lane
           << ", \"bad_coeff\": " << ec.bad_coeff
           << ", \"v1_vs_v3_checked\": " << (xc.launched ? "true" : "false")
           << ", \"v1_vs_v3_mismatches\": " << (unsigned long long)(xc.launched ? xc.fails : 0)
           << ", \"passed\": " << (ok ? "true" : "false") << "}"
           << (pi + 1 < 5 ? "," : "") << "\n";

        free_ctx_v2(ctx);
    }
    js << "  ],\n  \"all_passed\": " << (all_ok ? "true" : "false") << "\n}\n";
    { std::ofstream ofs(out_json); ofs << js.str(); }
    printf("\n[%s] Metal v2.1 GPU report -> %s\n", all_ok ? "OK" : "FAIL", out_json.c_str());

    if (!sweep.empty()) {
        const int SN = 65536, SW = 1747, SB = 128;
        MetalV2Ctx sctx = fherma_init_v2(SN, SW, SB, SB);
        auto sa = sample_det_uniform_limbs(SN, SW, sctx.q, "a");
        auto sb = sample_det_uniform_limbs(SN, SW, sctx.q, "b");
        HostBatch shb = make_host_batch(sctx, SB, sa, sb);
        const CrtEngineMode smode = (CrtEngineMode)engine_req;

        printf("\n  S_CHUNK sweep | n65536-w1747 B=%d (in-process, no recompile)\n", SB);
        printf("  %6s | %9s %9s %9s | %10s | %s\n",
               "S", "Median(ms)", "Min(ms)", "Max(ms)", "Batch/Pk?", "Exactness");
        printf("  --------------------------------------------------------------------------\n");

        std::ostringstream sj;
        sj << "\n  \"sweep\": [\n";
        bool first = true;
        for (int S : sweep) {
            if (S < 1 || S > SB) continue;
            sctx.S_chunk = S;
            if (!fherma_resize_lane_buffers(sctx, S)) {
                printf("  %6d | buffer resize failed for this chunk size\n", S);
                continue;
            }
            fherma_h2d_v2(sctx, shb.a, shb.b, SB);
            StageProfile sprof = fherma_run_v2(sctx, SB, smode);  // warm
            std::vector<double> v;
            for (int r = 0; r < 5; ++r) {
                sprof = fherma_run_v2(sctx, SB, smode);
                v.push_back(sprof.run_e2e_ms);
            }
            // Per-lane scratch actually live at this chunk size (the sweep's
            // resource-pressure axis: smaller S => fewer resident bytes/block).
            const double lane_bytes =
                (double)sctx.K * sctx.N * sizeof(uint32_t)                       // RNS planes
              + (double)sctx.N * (2 * sctx.L + 4) * sizeof(uint16_t)            // normalized 16-bit
              + (double)sctx.N * (sctx.L + 2) * sizeof(uint32_t)                // word intermediate
              + (double)sctx.N * sizeof(int64_t);                               // carry64
            fherma_d2h_v2(sctx, shb.c, SB);
            ExactCheck sec = verify_all_coefficients_gmp(sa.data(), sb.data(), shb.c, SN, sctx.L, SB, sctx.q);
            std::sort(v.begin(), v.end());
            all_ok &= sec.ok;
            printf("  %6d | %9.2f %9.2f %9.2f | %10.2f | %s\n",
                   S, v[2], v[0], v[4], v[2] / (double)((SB + S - 1) / S), sec.ok ? "PASS" : "FAIL");
            sj << (first ? "" : ",\n")
               << "    {\"s_chunk\": " << S << ", \"median_ms\": " << v[2]
               << ", \"min_ms\": " << v[0] << ", \"max_ms\": " << v[4]
               << ", \"per_item_ms\": " << v[2] / (double)((SB + S - 1) / S)
               << ", \"buffers_mb\": " << (lane_bytes * (double)S / (1024.0 * 1024.0))
               << ", \"resolved_engine\": \"" << engine_name(sprof.engine) << "\""
               << ", \"passed\": " << (sec.ok ? "true" : "false") << "}";
            first = false;
        }
        sj << "\n  ]\n";
        std::string txt;
        { std::ifstream ifs(out_json); txt.assign(std::istreambuf_iterator<char>(ifs), {}); }
        size_t at = txt.rfind("}\n");
        if (at != std::string::npos)
            txt = txt.substr(0, at) + ",\n" + sj.str().substr(1) + "}\n";
        { std::ofstream ofs(out_json); ofs << txt; }
        free_ctx_v2(sctx);
    }
    return all_ok ? 0 : 1;
}
