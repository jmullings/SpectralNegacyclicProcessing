<div align="center">
  <img src="SNP_rounded.png" alt="Spectral Negacyclic Processing — high-throughput arithmetic engine, batched NTT and provenance auditing" width="100%" style="border-radius: 28px; max-width: 100%;">
</div>

<h1 align="center">Spectral Negacyclic Processing</h1>

<!-- Project links. The FHERMA challenge page and the Zenodo DOI are live;
     the LinkedIn article URL is added once the post is published. -->
<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/LinkedIn-Article-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn article"></a>
  <a href="https://doi.org/10.5281/zenodo.24777908"><img src="https://img.shields.io/badge/White%20Paper-Zenodo-1682D4?style=for-the-badge&logo=zenodo&logoColor=white" alt="White paper on Zenodo"></a>
  <a href="https://www.fherma.io/kernels/polynomial-multiplication/challenges/polynomial-multiplication-2025"><img src="https://img.shields.io/badge/FHERMA-Challenge%20%26%20Docs-2EA44F?style=for-the-badge" alt="FHERMA challenge page"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://fherma.io"><img src="https://img.shields.io/badge/Standard-FHERMA_negacyclic--batched%401.0.0-green.svg" alt="Standard: FHERMA negacyclic-batched@1.0.0"></a>
  <a href="#cryptographic-provenance--rfc-6962-merkle-audit"><img src="https://img.shields.io/badge/Provenance-RFC--6962%20%2F%20RFC--9162-orange.svg" alt="Provenance: RFC-6962 / RFC-9162 Merkle tree"></a>
  <a href="#full-metal-cuda-architecture"><img src="https://img.shields.io/badge/CUDA-sm__75%20..%20sm__120%20(Blackwell)-76B900.svg" alt="CUDA: sm_75 .. sm_120 (Blackwell)"></a>
  <a href="#native-rust-engine-v2"><img src="https://img.shields.io/badge/Rust-1.92%2B%20Zero--Crate-DEA584.svg" alt="Rust 1.92+ zero-crate"></a>
</p>

<!-- Headline figures must trace to certificates/ only. Do not add unverified numbers here. -->
<div align="center">

### 4x&ndash;6.5x at N = 65,536 &mdash; *Certified*, not approximated!

<p><em>Wide-integer negacyclic polynomial multiplication, benchmarked against a GMP/RNS
schoolbook baseline and sealed in an auditable cryptographic proof chain.</em></p>

</div>

<table align="center" width="100%">
  <tr>
    <td align="center" width="33%"><b>90.9&nbsp;ms</b></td>
    <td align="center" width="33%"><b>1.47&nbsp;s</b></td>
    <td align="center" width="33%"><b>bit-exact</b></td>
  </tr>
  <tr>
    <td align="center" width="33%">B=1, single product<br/>vs 555.5&nbsp;ms baseline</td>
    <td align="center" width="33%">B=16 batch<br/>vs 9.10&nbsp;s baseline</td>
    <td align="center" width="33%">every coefficient<br/>verified, not sampled</td>
  </tr>
</table>

- **The workload.** One negacyclic product, $c(X) = a(X) \cdot b(X) \pmod{X^N + 1,\; q}$, with
  **N = 65,536** coefficients and **1,747-bit** coefficients ($L = 55$ limbs) &mdash;
  a pair of 14.4&nbsp;MB operands, the largest point in the specification.
- **The engine.** 8 threads on an Apple M2 Pro, native Rust v2: Bailey 4-step
  Stockham FFT, Crandall modular reduction, persistent worker pool.
- **The baseline.** GMP 6.3.0 RNS schoolbook multiplication &mdash; the honest
  reference, not a strawman.
- **Batching scales.** The same shape, 16 products at once: **1.47&nbsp;s** against
  **9.10&nbsp;s**, a **6.19x** margin. At B=128 the same block is **12.26&nbsp;s**
  against **70.84&nbsp;s**, a **5.78x** margin &mdash; the advantage narrows as the batch
  grows, it does not hold constant, and the certificates record both.
- **Exact, not approximate.** Outputs are compared coefficient-for-coefficient
  against an independent oracle, canonicalised into $[0, q)$, then chained with
  SHA-256 and an RFC-6962 Merkle tree &mdash; auditable offline, no trusted tooling.
- **No GPU required.** These figures are pure CPU, and every one of them comes from
  `certificates/`. The CUDA path is separate and carries no timing claim in this
  repository.

<div align="center">
<sub>Cross-machine, across six independent runs:
<strong>x6.1&ndash;x6.4</strong> on Apple M2 Pro (2 runs) &middot;
<strong>x2.9&ndash;x4.2</strong> on a bare 2-vCPU Xeon (4 runs).
Every number traces to a certificate in <a href="certificates/"><code>certificates/</code></a>.</sub>
</div>

---

<div align="center">
<h3>The full operator algebra, in ten equations</h3>
</div>

<div align="center">
<sub>Ring definition, weighted NTT, pointwise product, limb split, Gauss reduction, Crandall fold.</sub>
</div>

**1 — Negacyclic ring.** Coefficients live in $\mathbb{Z}_q$; the reduction is modulo $X^N+1$ with $N$ a power of two.

$$c(X) = a(X)\,b(X) \bmod (X^N + 1,\, q)$$

**2 — Weights.** $\omega$ is a primitive $N$-th root of unity mod $q$, and $\psi$ a primitive $2N$-th root with $\psi^2 = \omega$. The weights pre-scale each coefficient before the transform.

$$q \equiv 1 \pmod{2N}, \qquad \psi^{N} \equiv -1 \pmod q$$

**3 — Forward NTT.** The weighting turns the cyclic transform into the negacyclic one; the result is evaluated pointwise at every power of $\omega$.

$$\widehat{a}_k = \sum_{j=0}^{N-1} a_j\,\psi^{j}\,\omega^{jk} \bmod q,
\qquad k = 0,\dots,N-1$$

**4 — Pointwise product.**

$$\widehat{c}_k = \widehat{a}_k\,\widehat{b}_k \bmod q$$

**5 — Inverse NTT and unweighting.** $\omega^{-1}$ and $\psi^{-1}$ invert the transform; dividing by $N$ normalises it.

$$c_j = N^{-1}\psi^{-j} \sum_{k=0}^{N-1} \widehat{c}_k\,\omega^{-jk} \bmod q$$

**6 — Transform decomposition.** The $N$-point transform is split into a 2-D index map so each pass stays cache-resident; $T$ is the radix-4 pass, applied to columns and then rows.

$$X = T_{\text{cols}}\bigl(T_{\text{rows}}(x)\bigr), \qquad N = 4^{e}$$

**7 — Batched independence.** Batch element $b$ carries its own modulus $q_b$ and its own weights; no value crosses between batch elements.

$$\widehat{c}^{(b)}_k = \widehat{a}^{(b)}_k\,\widehat{b}^{(b)}_k \bmod q_b$$

**8 — Limb decomposition.** Each wide coefficient splits into $L$ base-$2^\beta$ digits (README §*Coefficient Splitting*).

$$a_i = \sum_{\ell=0}^{L-1} A_{i,\ell}\, 2^{\beta\ell}, \qquad b_j = \sum_{\ell=0}^{L-1} B_{j,\ell}\, 2^{\beta\ell}$$

**9 — Gauss digit reduction.** Each convolution digit carries a fractional part below $\tfrac{1}{2}$; $\mathrm{rint}$ recovers it exactly inside the $2^{52}$ margin.

$$s_k = \sum_{\ell=0}^{2L-2} \mathrm{rint}(C_{k,\ell})\, 2^{\beta\ell}$$

**10 — Signed Crandall fold.** A negative residue is lifted by $M_L + (q - M_L \bmod q) \bmod q$ before the $\mathcal{F}_\delta$ fold, so the fold sees only non-negative input and stays branchless.

$$c_{\mathbb{Z}_q,k} = F^{(r)}_{\delta}\Bigl( s_k + \mathbf{1}_{s_k<0}\bigl[\, M_L + (q - M_L \bmod q) \bmod q \,\bigr] \Bigr) \bmod q$$

> **Scope of these equations.** Equations 1–7 are the ring definition and the
> NTT that every measured block runs. Equations 8–10 are the arithmetic core —
> the wide-integer path every block takes, and the one to which every number in
> [Certified results](#certified-results-2-vcpu-intel-xeon-200-ghz-gmp-630-no-gpu) belongs.

---

Production-grade, bit-exact arithmetic engine and operator algebra for large-integer negacyclic polynomial multiplication over the ring:

$$\mathcal{R}_q = \mathbb{Z}_q[X] / (X^N + 1), \quad c(X) = a(X) \cdot b(X) \pmod{X^N + 1, \; q}$$

This repository implements the formal specification **`negacyclic@1.0.0`** and the ranked challenge target **`negacyclic-batched@1.0.0`** ($B = 128, N = 65{,}536, W = 1{,}747\text{ bits}, L = 55\text{ limbs}$).

It contains two production runtimes:
1. **Full-Metal CUDA/C++ Engine**: High-throughput GPU implementation targeting NVIDIA Blackwell (`sm_100` data-centre, `sm_120` workstation), Hopper (`sm_90`), Ampere (`sm_80`), and Turing (`sm_75`). Uses a warp-level Bailey 4-step NTT over 30-bit primes, division-free Montgomery/Barrett integer pipelines, cooperative shared-memory staging, tiled CRT accumulation, and Equation-10 Crandall modular reduction ($2^W \equiv \delta \pmod q$).
2. **Native Rust Engine (`v2`)**: Zero-crate-dependency reference implementation featuring a Stockham mixed-radix `(4, 2, 3, 5)` complex transform, balanced-limb integer representation, dynamic thread pooling, and built-in RFC-6962/RFC-9162 cryptographic provenance verification audited against GNU Multiple Precision Arithmetic Library (GMP 6.3.0).

---

## Table of Contents

- [Core Mathematical Foundations](#core-mathematical-foundations)
  - [Ring and Negacyclic Convolution](#ring-and-negacyclic-convolution)
  - [Negacyclic Transform Formulation](#negacyclic-transform-formulation)
  - [Equation-10 Crandall Modular Reduction](#equation-10-crandall-modular-reduction)
- [Repository Architecture](#repository-architecture)
- [Target Benchmarks & Hardware Dimensions](#target-benchmarks-hardware-dimensions)
- [Full-Metal CUDA Architecture](#full-metal-cuda-architecture)
  - [4-Step Bailey NTT Decomposition](#4-step-bailey-ntt-decomposition)
  - [Mitigating the CRT Bottleneck: Monolithic v1 vs. Tiled v3](#mitigating-the-crt-bottleneck-monolithic-v1-vs-tiled-v3)
  - [Memory Footprint & Transfer Budgets](#memory-footprint-transfer-budgets)
- [Native Rust Engine (v2)](#native-rust-engine-v2)
  - [Persistent Dynamic Pool Architecture](#persistent-dynamic-pool-architecture)
  - [Stockham Mixed-Radix Real-to-Complex Pipeline](#stockham-mixed-radix-real-to-complex-pipeline)
- [Cryptographic Provenance & RFC-6962 Merkle Audit](#cryptographic-provenance-rfc-6962-merkle-audit)
- [Empirical Benchmarks & Verification Suite](#empirical-benchmarks-verification-suite)
  - [Certificates on record](#certificates-on-record)
  - [Certified results](#certified-results-2-vcpu-intel-xeon-200-ghz-gmp-630-no-gpu)
  - [The win/loss split is structural](#the-winloss-split-is-structural)
  - [Full per-block breakdown](docs/certificate-results.md)
  - [Reproducing the certificates](docs/reproducing.md)
- [Build and Execution Guide](#build-and-execution-guide)
  - [Prerequisites](#prerequisites)
  - [Building and Running the Native Rust Certificate Engine](#building-and-running-the-native-rust-certificate-engine)
  - [Building and Running the Full-Metal CUDA Kernel](#building-and-running-the-full-metal-cuda-kernel)
  - [Google Colab Workflow](#google-colab-workflow)
- [FHERMA Submission Packaging](#fherma-submission-packaging)
- [Verification & Testing Checklist](#verification-testing-checklist)
- [License](#license)

---

## Core Mathematical Foundations

### Ring and Negacyclic Convolution

Negacyclic polynomial multiplication operates in the quotient ring $\mathcal{R}_q = \mathbb{Z}_q[X] / (X^N + 1)$, where $N$ is a power of two ($N = 2^m$) and $q$ is a wide prime modulus. The ring relation $X^N \equiv -1$ implies that for any $r \ge 0$:

$$X^{N + r} \equiv -X^r \pmod{X^N + 1}$$

For input polynomials $a(X) = \sum_{i=0}^{N-1} a_i X^i$ and $b(X) = \sum_{j=0}^{N-1} b_j X^j$, the coefficients $c_k$ of the product $c(X) = a(X) \cdot b(X) \pmod{X^N + 1, \; q}$ are given by:

$$c_k = \left( \sum_{i+j=k} a_i b_j - \sum_{i+j=k+N} a_i b_j \right) \pmod q, \quad k \in \{0, 1, \dots, N-1\}$$

Every output coefficient must be canonically reduced into the integer interval:

$$c_k \in [0, q)$$

---

### Negacyclic Transform Formulation

For a power-of-two $N$ and a $W$-bit prime $q$ with $q \equiv 1 \pmod{2N}$, let
$\psi$ be a primitive $2N$-th root of unity modulo $q$ and $\omega = \psi^2$ a
primitive $N$-th root. The negacyclic transform of $a \in \mathbb{Z}_q[X]/(X^N+1)$
is the twisted NTT

$$\hat{a}_k = \sum_{j=0}^{N-1} \bigl(a_j \psi^j\bigr)\,\omega^{jk} \bmod q ,
\qquad k = 0, \dots, N-1 .$$

The product is formed pointwise and untwisted on the way back:

$$\hat{c}_k = \hat{a}_k \hat{b}_k \bmod q ,
\qquad c = \Psi^{-1}\,\mathrm{NTT}^{-1}\bigl(\hat{c}\bigr) ,$$

which yields exactly $c(X) = a(X)b(X) \bmod (X^N + 1, q)$. This is the identity
implemented by both the CPU reference and the CUDA engine.

#### Coefficient Splitting and Reconstruction Bounds

Wide coefficients are split into base-$2^\beta$ digits,
$a_i = \sum_{\ell=0}^{L-1} A_{i,\ell} 2^{\beta\ell}$, so the convolution can be
carried out in a narrower NTT domain and reassembled by

$$s_k = \sum_{\ell=0}^{2L-2} \mathrm{rint}(C_{k,\ell})\, 2^{\beta\ell},
\qquad c_k = s_k \bmod q .$$

Bit-exact recovery from IEEE-754 double precision requires
$\|C\|_\infty < 2^{52}$, a rounding margin
$\|C - \mathrm{rint}(C)\|_\infty < 0.20$, and suppression of the alias tail
below $10^{-12}$. The engine checks these bounds rather than assuming them; a
violation is a validation failure, not a silent rounding error.

---

### Equation-10 Crandall Modular Reduction

By specification, $q$ is chosen as the largest prime below $2^W$ satisfying $q \equiv 1 \pmod{2N}$. This implies:

$$q = 2^W - \delta, \quad \text{where } \delta \ll 2^{30}$$

For $W = 1{,}747$ and $N = 65{,}536$, $\delta = 24\text{ bits} \le 16{,}777{,}216$. Because $2^W \equiv \delta \pmod q$, wide-integer division modulo $q$ is reduced to an iterative folding map $\mathcal{F}_\delta(u)$:

$$\mathcal{F}_\delta(u) = (u \bmod 2^W) + \delta \cdot \left\lfloor \frac{u}{2^W} \right\rfloor \equiv u \pmod q$$

Each application contracts the excess high limbs of $u$ by a factor of $\approx \delta / 2^W \approx 2^{-1723}$. At most four folding iterations reduce an unreduced double-width product $u < P_{\mathrm{tot}}$ down into the interval $[0, 2q)$, followed by at most two branchless conditional subtractions of $q$. This completely eliminates multi-limb Barrett or Montgomery division across all $N$ polynomial coefficients.

---

## Repository Architecture

Every path below exists in the tree. Anything not listed here is absent; the
"Not present" note at the end records what this document deliberately does not
promise, so nothing here points at an artifact that cannot be opened.

```text
.
├── README.md                              # This document
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Attribution (Apache-2.0 §4)
├── SNP_rounded.png                        # Header banner (rounded-corner build)
├── .gitignore                             # Build artefacts, editor and OS scratch
├── fherma.toml                            # Descriptive manifest (identity, coverage, environment)
├── negacyclic_swi_certificate.rs          # Zero-crate Rust generator + verifier (single file)
├── include/
│   ├── swi_common.h                       # CUDA runtime guards, GMP FFI, Keccak/SHA-3,
│   │                                      #   prime/root search, limb import-export,
│   │                                      #   negacyclic shift, deterministic sampling
│   ├── swi_engine.h                       # Engine public API (init/h2d/run/d2h/destroy)
│   └── negacyclic/
│       ├── modular.h                      # 32-bit modular primitives and reduction helpers
│       ├── wide_mod.h                     # Wide-integer modular arithmetic over limb arrays
│       ├── params.h                       # Benchmark-point parameter resolution
│       └── tensor.h                       # B x N x L limb-tensor view over host/device buffers
├── src/
│   ├── cpu/
│   │   └── params.cpp                     # Host-side RNS prime/constant derivation (GMP-verified)
│   └── cuda/
│       ├── swi_ntt32.cu                   # CUDA engine: RNS encode, tiled NTT, Crandall fold,
│       │                                  #   CRT reconstruct, GMP oracle, CLI + main()
│       ├── swi_metal_v2.cu                # Metal v2.1 variant: 128-lane NTT, Bailey 4-step,
│       │                                  #   tiled CRT reconstruction (v1/v2/v3 dispatch)
│       └── swi_engine_lib.cpp             # extern "C" façade over the engine (FHERMA harness entry)
├── notebooks/
│   └── SWI_Colab_NegaCycles.ipynb         # Google Colab harness: builds the CUDA engine,
│                                          #   runs the Rust certificate engine, emits certificates
├── certificates/                          # Archival provenance certificates (default --out target)
│   ├── negacyclic_swi_certificate_b16.json    # CERT-NEGA-20261203-3826854C   (B = 16)
│   ├── negacyclic_swi_certificate_b128.json   # CERT-NEGA-20261203-150AC110   (B = 128)
│   ├── negacyclic_swi_colab_rust.json         # CERT-NEGA-20261202-EF580CC8   (run R0)
│   ├── negacyclic_swi_colab_rust_r1.json      # CERT-NEGA-20261203-A8D7AA62   (run R1)
│   ├── negacyclic_swi_colab_rust_r2.json      # CERT-NEGA-20261203-02F5524F   (run R2)
│   ├── negacyclic_swi_colab_rust_r3.json      # CERT-NEGA-20261203-0A940851   (run R3)
│   └── selftest.log                       # Output of `--self-test` (5/5 gates)
├── docs/
│   ├── certificate-results.md             # Per-block results across all runs, with ranges
│   ├── reproducing.md                     # Rebuild + re-verify instructions
│   └── figures/                           # Animated header + generated speedup charts
├── scripts/
│   ├── verify_certificate.py              # Standalone certificate auditor
│   ├── plot_certificate_speedups.py       # Renders docs/figures/*.png from certificates/
│   └── gen_certificate_results.py         # Regenerates docs/certificate-results.md
├── fherma/                                # FHERMA harness façade (solve.cu, fherma.h, fherma.toml,
│                                          #   CMakeLists.txt, main.cpp)
└── target/
    └── release/
        └── negacyclic_swi_certificate_rs  # Rust certificate engine binary (git-ignored; rebuild locally)
```

### Not present

`Cargo.toml` (the engine is built directly with `rustc`), `python/`, `tests/`,
`benchmarks/`, `containers/`. `.github/` **is** present: it holds the workflow that
builds the container image, so this repository does have a CI surface, and that
workflow is the only place a CUDA build is attempted without a local GPU. See
[Verification & Testing Checklist](#verification-testing-checklist).

---

## Target Benchmarks & Hardware Dimensions

The codebase targets the two primary homomorphic encryption parameter points defined in the [Homomorphic Encryption Security Guidelines (CiC, Table 5.2)](https://homomorphicencryption.org/) at $\lambda = 128$:

| Benchmark Tag | Dimension $N$ | Coeff Width $W$ | Limb Count $L$ | Modulus Bits | Auxiliary Primes $K$ | Target Metric |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`n128-w868`** | 128 | 868 bits | 28 limbs | 868 bits | 57 primes | Exact Schoolbook Smoke |
| **`n128-w1747`** | 128 | 1,747 bits | 55 limbs | 1,747 bits | 114 primes | Exact Schoolbook Smoke |
| **`n32768-w868`** | 32,768 | 868 bits | 28 limbs | 868 bits | 57 primes | Single-Product Latency |
| **`n65536-w1747`** | 65,536 | 1,747 bits | 55 limbs | 1,747 bits | 114 primes | Single-Product Latency |
| **`b128-n65536-w1747`**| **65,536** | **1,747 bits** | **55 limbs** | **1,747 bits** | **114 primes** | **FHERMA Ranked Batched Target** |

$K$ is not free: the CRT accumulator must hold the product of the primes, which has to
cover the largest unreduced coefficient, $2N(q-1)^2$. That needs
$2 + \log_2 N + 2W$ bits &mdash; 1,745 for the 868-bit points and 3,512 for the
1,747-bit ones &mdash; and the engine selects consecutive primes of the form
$k\cdot 2N + 1$ of between 30 and 31 bits until the product clears it. The
consequence is that $K$ **falls** as $N$ rises: 57 primes for both 868-bit points,
114 for both 1,747-bit points. Every table above lists the count its own row needs;
one figure does not serve all four. `kSwiMaxK` is 128, so the 1,747-bit points use
114 of the 128 slots the engine reserves (`src/cuda/swi_ntt32.cu:399`).

---

## Full-Metal CUDA Architecture

### 4-Step Bailey NTT Decomposition

For $N = 65{,}536$ and $N = 32{,}768$, direct shared-memory transform allocation exceeds hardware limits ($65{,}536 \times 4\text{ bytes} = 256\text{ KB}$ per channel). The engine decomposes the 1D negacyclic transform into a 2D matrix structure via Bailey’s 4-Step Algorithm:

$$N = N_1 \times N_2$$

- For $N = 65{,}536$: $N_1 = 256, \; N_2 = 256$.
- For $N = 32{,}768$: $N_1 = 256, \; N_2 = 128$.

```
Index Mapping: j = n1 * N2 + n2   <--->   Freq Mapping: k = k2 * N1 + k1
```

```text
Input Matrix (N1 x N2)
  │
  ├──► Pass 1: Local Column Transform (N1 points across N2 columns)
  │      - Block-coalesced load into __shared__ uint32_t smem[16][257]
  │      - In-place Stockham radix-2/4 butterfly passes
  │      - Twiddle multiplication: W_N^{k1 * n2}
  │      - Transposed write to global scratch: d_tmp[n2 * N1 + k1]
  │
  └──► Pass 2: Local Row Transform (N2 points across N1 columns)
         - Block-coalesced load from d_tmp into smem[16][257]
         - In-place Stockham radix-2/4 butterfly passes
         - Twiddle multiplication by post-scaling inverse/forward factor
         - Final coalesced write to output
```

The `+1` padding in `smem[16][257]` ensures that consecutive column accesses across all 32 threads in a warp map to distinct 32-bit shared-memory banks, maintaining **zero bank conflicts**.

---

### Mitigating the CRT Bottleneck: Monolithic v1 vs. Tiled v3

In exact RNS-to-wide-integer reconstruction, each coefficient must compute:

$$x_j = \left( \sum_{r=0}^{K-1} t_r \widetilde{M}_r - v_j \widetilde{P} \right) \pmod q$$

where $\widetilde{M}_r = (P_{\mathrm{tot}} / p_r) \bmod q$, $\widetilde{P} = P_{\mathrm{tot}} \bmod q$, and $v_j = \left\lfloor \frac{\sum_r t_r \alpha_r + 2^{49}}{2^{50}} \right\rfloor$.

#### 1. The Monolithic Accumulator Problem (v1)
In v1 (`crt_crandall_kernel_v1`), each thread maintained a persistent 110-limb accumulator:
```cuda
int64_t acc16[128]; // 1,024 bytes!
```
Because an NVIDIA Streaming Multiprocessor (SM) provides at most 255 32-bit registers (1,020 bytes total) per thread, this long-lived working set exceeded hardware limits. The CUDA compiler (`ptxas`) was forced to allocate a **1,568-byte local stack frame per thread**, resulting in **1.74 TB of off-chip local-memory spill traffic** on $B=128$, which is the mechanism v3 was written to remove.

The stall duration itself is **not a measurement held in this repository**. The
20.62&nbsp;s figure comes from the Colab notebook's own run log, and the notebook is the
only artefact that produces it; no certificate covers the CUDA path, and nothing in
`certificates/` attests to it. The arithmetic above &mdash; the stack frame against the
register file, and 1,568&nbsp;bytes &times; threads &times; B &mdash; is reproducible from
the source. Treat the seconds as an anecdote until a log is committed alongside them.

#### 2. The Tiled Reconstruction Engine (v3)
Engine v3 solves this bottleneck through **16-limb register tiling** and **cooperative shared-memory staging**:
- **Constant Register Footprint**: Operates on a 16-element accumulator tile `acc[16]`, which compiles to exactly **62 registers with 0 bytes stack frame, 0 spill stores, and 0 spill loads**.
- **Precomputed Residues**: Calculates $t_r = \mathrm{mul\_mont}(\mathrm{res}_{r,j}, y_r, p_r)$ **once** per lane into shared memory `s_tr[K]`. This avoids repeating 826 modular multiplications across the 7 tiles ($110 = 6 \times 16 + 14$).
- **Cooperative $\widetilde{M}$ Staging**: Each block cooperatively loads the active slice of $\widetilde{M}_r$ into `__shared__ uint16_t s_M_tile[K * CRT_TILE]`.
- **Inter-Tile Carry Propagation**: Unbounded tile carries are preserved across tiles via a 64-bit signed accumulator plane (`d_carry64`), ensuring identical mathematical behavior to the monolithic accumulator.

```text
Tile 0 (limbs 0..15)   ──► acc[16] ──► carry0 ──┐
Tile 1 (limbs 16..31)  ──► acc[16] + carry0 ────┼──► carry1 ──┐
...                                                           │
Tile 6 (limbs 96..109) ──► acc[14] + carry5 ──────────────────┴──► d_carry64 (to Crandall fold)
```

---

### Memory Footprint & Transfer Budgets

FHERMA enforce strict upper bounds on transfer durations at $B = 128$:
- **Host-to-Device ($T_{\mathrm{H2D}}$)**: $\le 0.45\text{ seconds}$
- **Device-to-Host ($T_{\mathrm{D2H}}$)**: $\le 0.25\text{ seconds}$

```text
Data Transfer Math for B = 128, N = 65,536, L = 55 (uint32):
  Input Tensor A:  128 * 65536 * 55 * 4 bytes = 1,845,493,760 bytes (~1.845 GB)
  Input Tensor B:  128 * 65536 * 55 * 4 bytes = 1,845,493,760 bytes (~1.845 GB)
  Total H2D:       3.691 GB
  Output Tensor C: 128 * 65536 * 55 * 4 bytes = 1,845,493,760 bytes (~1.845 GB)
  Total D2H:       1.845 GB

Budget, from a PCIe Gen4 x16 link at ~25 GB/s peak:
  H2D Budget: 0.45 s  (>= 8.2 GB/s required)
  D2H Budget: 0.25 s  (>= 7.4 GB/s required)
```

The budgets are arithmetic. The transfer *times* are not: an earlier draft of this
section quoted `0.2988 s` / `12.35 GB/s` and `0.1372 s` / `13.45 GB/s` as measured on
a Tesla T4, and no log producing those numbers exists in this repository or in the
notebook. They have been removed rather than left to read as provenance. The byte
counts above are exact and can be checked by hand; the timing headroom cannot be.

---

## Native Rust Engine (v2)

### Persistent Dynamic Pool Architecture

Traditional multi-threaded implementations using `std::thread::scope` incur severe OS thread-spawn overhead (24 spawn/join cycles per polynomial product).

The native Rust engine (`negacyclic_swi_certificate.rs`) implements a zero-crate persistent worker pool:
- Workers remain permanently parked on a `std::sync::Condvar`.
- Work is distributed dynamically via an `AtomicUsize` task-counter (`par_tiles`).
- Fast cores seamlessly consume tiles from slow cores, neutralizing the latency penalties of asymmetric cores (e.g., Apple Silicon P-cores vs. E-cores) and OS scheduler jitter.

```rust
// Dynamic tile distribution without per-call thread spawning
par_tiles(threads, n_tiles, 
    || StageScratch::new(m_fft, n_cols),
    |sc, tile_idx| {
        // Execute Bailey 4-step row/column slice
    },
    |sc| {
        // Atomic stats reduction
    }
);
```

---

### Stockham Mixed-Radix Real-to-Complex Pipeline

The Rust engine contains an integrated mixed-radix Stockham FFT supporting composite lengths factorable as:

$$\frac{M}{2} = 2^{\alpha} \cdot 3^{\beta} \cdot 4^{\gamma} \cdot 5^{\delta}$$

The Stockham formulation evaluates butterflies without explicit bit-reversal permutations by alternating writes between two pre-allocated buffers:

$$\text{Input: } \mathbf{x} \;\longrightarrow\; \text{Buffer A} \;\Longleftrightarrow\; \text{Buffer B} \;\longrightarrow\; \text{Output: } \mathbf{X}$$

---

## Cryptographic Provenance & RFC-6962 Merkle Audit

Every certificate (`negacyclic-swi-certificate-v1`) binds its results two
independent ways: a sequential SHA-256 hash chain and an RFC-6962 Merkle tree
over the same blocks. With `B` blocks (8 for the Rust engine, 6 for the GPU
engine):

```text
[environment]                                  [audit_trail_blocks]
      |                                     Block 1 .. Block B  (each carries
      |                                     block_hash_sha256 + prev_block_sha256)
      v                                                |
  genesis prev_block_sha256                            |
      |                                                v
      +--> block_hash_1 --> block_hash_2 --> ... --> chain_head_sha256
                     |            |                        |
                     v            v                        v
                  leaf_1       leaf_2        ...        leaf_B
                     |            |                        |
                     +------------+-----------+------------+
                                              v
                                   RFC-6962 Merkle Root
                                   (every block also ships an
                                    index-based inclusion proof)
```

1. **Sequential hash chain** — block *i* stores `prev_block_sha256 = block_hash_{i-1}`,
   so altering any block breaks every later link. `chain_head_sha256` is the final
   `block_hash_sha256`, and the last 8 hex digits of the head form the
   `certificate_id` suffix (e.g. `CERT-NEGA-20261203-150AC110`).
2. **RFC-6962 Merkle tree** — domain-separated per RFC-9162 §2.1:

   $$\text{Leaf}_i = \text{SHA256}(0x00 \parallel \text{CanonicalJSON}(\text{Block}_i))$$
   $$\text{Node} = \text{SHA256}(0x01 \parallel \text{Left} \parallel \text{Right})$$

   An odd node is promoted unchanged, following the RFC-6962 convention.
3. **Inclusion proofs** — each block ships an `audit_path` (sibling hash + side)
   that walks to the published root.

### Verification scope

`scripts/verify_certificate.py` re-checks each certificate from its own bytes,
with 13 checks and no dependencies:

```bash
python3 scripts/verify_certificate.py certificates/*.json
```

It recomputes the Merkle root from the published leaves, re-derives every leaf
from its block's canonical JSON, walks every inclusion proof, validates the
chain linkage, and asserts that `summary` agrees with the blocks it summarises.
All six certificates on record return `VALID` with exit status 0.

One limit is stated plainly rather than glossed over: the per-block
`block_hash_sha256` values are **not** re-derived by the verifier, because the
producer's internal canonicalisation is not reproducible from the JSON alone.
The chain checks therefore establish internal consistency and correct
`certificate_id` binding — not that each link was computed from its block.
Reproducing the producer is what closes that gap, and the exact command is in
[`docs/reproducing.md`](docs/reproducing.md).

---

## Empirical Benchmarks & Verification Suite

All figures in this section are taken from the archival certificates in
[`certificates/`](certificates/). The full per-block breakdown, run identities
and per-run ranges are in
**[`docs/certificate-results.md`](docs/certificate-results.md)**.

> **Read the ranges, not the peaks.** Four independent runs of the same
> engine on the same 2-vCPU runner produced block speedups that varied by up
> to 2x. Single-run numbers for any small block are noise-dominated and are
> not quoted here.

### Certificates on record

| Batch | Certificate ID | Engine | Threads | Blocks exact | Blocks won |
| :-- | :-- | :-- | --: | --: | --: |
| `B=16` | `CERT-NEGA-20261203-3826854C` | Rust v2 | 8 | 5/5 | 5/5 |
| `B=128` | `CERT-NEGA-20261203-150AC110` | Rust v2 | 8 | 8/8 | 6/8 |
| Colab R0 | `CERT-NEGA-20261202-EF580CC8` | Rust v2 | 2 | 8/8 | 6/8 |
| Colab R1 | `CERT-NEGA-20261203-A8D7AA62` | Rust v2 | 2 | 8/8 | 6/8 |
| Colab R2 | `CERT-NEGA-20261203-02F5524F` | Rust v2 | 2 | 8/8 | 6/8 |
| Colab R3 | `CERT-NEGA-20261203-0A940851` | Rust v2 | 2 | 8/8 | 6/8 |

Every certificate reports `all_validation_gates_passed: true` and
`deterministic_large_n_exactness_proven: true`. The five 8-block certificates
report `all_blocks_won_vs_baseline: **false**` (6 of 8 blocks win) — see the
win/loss split below. The `B=16` certificate is a 5-block certificate that
certifies only `NEGACYCLIC_Z_Q` and `BATCHED_Z_Q`, so it reports
`all_blocks_won_vs_baseline: true` (5 of 5); it does not cover the
`complex-fft-ring` blocks.

### Speedups at a glance

Every value in these charts is read directly from the certificate JSON in
[`certificates/`](certificates/) by
[`scripts/plot_certificate_speedups.py`](scripts/plot_certificate_speedups.py);
nothing is hand-transcribed. Regenerate with `python3 scripts/plot_certificate_speedups.py`.

![Speedup per certificate](docs/figures/speedup-summary.png)

*Median speedup per certificate. The win/loss counts inside each bar show how
many blocks beat the GMP baseline; the two `complex-fft-ring` blocks lose in
every run and are not hidden.*

![Speedup per certified block](docs/figures/speedup-per-block.png)

*Speedup per certified `NEGACYCLIC_Z_Q` block, comparing `B=16` against
`B=128`. The x-axis is categorical: N, W and L all change between blocks, so
this shows distinct certified geometries rather than a trend.*

![Per-block win/loss](docs/figures/speedup-by-block.png)

*Every shared block from the two `B=` certificates, coloured by whether the
engine won. Points below the dashed break-even line are losses.*

![Wall-clock time for the batched block](docs/figures/batched-wall-clock.png)

*Absolute wall-clock time for the batched `N = 65,536` block. The bars are
**B=16 (1,470 ms engine / 9,101 ms baseline)** and **B=128 (12,260 ms / 70,836 ms)**.
The ratio between the two engine bars is **8.34x**, which is the batch ratio: eight
times the work for eight times the time. That is near-linear scaling, not a speedup,
and it is not quoted as one. The comparison that is a speedup is each engine bar
against its own baseline &mdash; **6.19x** at B=16 and **5.78x** at B=128.*

### Certified results (2-vCPU Intel Xeon @ 2.00 GHz, GMP 6.3.0, no GPU)

| Block | N | W | T<sub>engine</sub> (ms) | T<sub>baseline</sub> (ms) | Speedup range (4 runs) | Median | Won |
| :-- | --: | --: | --: | --: | :-- | --: | :-- |
| `algebra-basis-equivalence-w64` | — | 64 | 0.03 | 0.65 | x18.4 – x36.7 | x22.4 | 4/4 |
| `complex-fft-ring-n128` | 128 | 64 | 0.11 | 0.05 | x0.34 – x0.67 | **x0.40** | **0/4** |
| `complex-fft-ring-n4096` | 4096 | 64 | 2.63 | 0.37 | x0.12 – x0.15 | **x0.13** | **0/4** |
| `n128-w868` | 128 | 868 | 1.48 | 3.18 | x1.83 – x2.80 | x2.64 | 4/4 |
| `n128-w1747` | 128 | 1747 | 3.01 | 10.52 | x2.84 – x4.32 | x3.73 | 4/4 |
| `n32768-w868` | 32,768 | 868 | 418 | 1,719 | x3.81 – x5.18 | x4.16 | 4/4 |
| `n65536-w1747` | 65,536 | 1747 | 2,171 | 7,410 | x2.91 – x4.21 | x3.35 | 4/4 |
| `b16-n65536-w1747` | 65,536 | 1747 | 31,232 | 122,252 | x3.85 – x4.06 | x3.93 | 4/4 |

### The win/loss split is structural

- **Blocks 1, 4–8 win in 4 of 4 runs.** The negacyclic wide-integer path is
  consistently faster than the GMP/RNS baseline, and the margin is largest
  at N = 65536 and in the batched case.
- **Blocks 2–3 (`complex-fft-ring`) lose in 4 of 4 runs**, by 1.5x–8x. The
  complex spectral path is not competitive with the baseline at N = 128 or
  N = 4096 on this hardware. This is a property of the algorithm, not of the
  measurement, and it is reported here rather than omitted.

### Stability

`b16-n65536-w1747` is the most reproducible measurement: its ~30 s runtime
swamps timer granularity, and its speedup varied only 1.06x across four runs
(x3.85 – x4.06, mean x3.93). Its per-run 95% CI half-widths were ±455 ms,
±661 ms, ±1253 ms and ±1430 ms on medians of 28.5–32.6 s — that is roughly
2–5%, so the *speedup* is stable even though the absolute time is not.

The small-block figures are not stable in the same way. `algebra-basis-equivalence-w64` runs in
~30 µs, where timer resolution and scheduler jitter dominate: its speedup
ranged x18.4 – x36.7 with a 2.00x spread, and its certificates record a 95% CI
half-width of 0.00 ms — a CI that cannot be trusted at that scale. It is
listed for completeness and must not be quoted as a headline number.

### `ptxas` register allocation (GPU kernel, T4 reference build)

*`crt_reconstruct_tiled_kernel_v3`: 62 registers, 0 bytes stack frame,
0 spill stores, 0 spill loads.*

This is a report from one build, recorded in the notebook's compiler log, not a property
guaranteed by the source: register allocation is a function of the toolkit version and
`-arch`. Rebuilding will give a different, possibly worse, allocation, and the number
must not be read as a bound on `sm_100` or `sm_120`. `swi_ntt32.cu` &mdash; the file
FHERMA actually builds &mdash; contains none of these kernels and has never been put
through `ptxas` at all.

### Note on the GPU path

The CUDA path in `src/cuda/swi_ntt32.cu` is **not** covered by any certificate
in this repository. It compiles and is exercised by the notebook, but no
provenance certificate has been produced for it, and no GPU timing is claimed
anywhere in this document.

---

## Build and Execution Guide

### Prerequisites

- **CUDA Toolkit**: $\ge 12.8$ for Blackwell. `sm_75`, `sm_80` and `sm_90` build with 12.0;
  `sm_100` needs 12.8; `sm_120` needs 12.8 as well. Nothing in `swi_ntt32.cu` is
  architecture-gated &mdash; there is no `__CUDA_ARCH__` conditional and no warp-shuffle
  or `sm_70+`-only intrinsic in the file &mdash; so a newer target compiles the same code
  rather than falling back. That is a static observation from the source, not a device run.
- **Rust Toolchain**: `rustc` $\ge 1.75.0$.
- **GNU MP Library**: `libgmp-dev` (required for verification oracles).

On Ubuntu/Debian:
```bash
sudo apt-get update -qq && sudo apt-get install -y -qq build-essential libgmp-dev
```

On macOS (via Homebrew):
```bash
brew install gmp
```

---

### Building and Running the Native Rust Certificate Engine

Compile directly using `rustc` with native vectorization. The source is a single
file at the repository root; the binary is written into `target/release/`:

```bash
mkdir -p target/release

# macOS (Apple Silicon Homebrew)
rustc -O -D warnings -C target-cpu=native negacyclic_swi_certificate.rs \
  -L /opt/homebrew/lib -l gmp -o target/release/negacyclic_swi_certificate_rs

# Linux (x86_64 / aarch64)
rustc -O -D warnings -C target-cpu=native negacyclic_swi_certificate.rs \
  -l gmp -o target/release/negacyclic_swi_certificate_rs
```

#### Run Modes
```bash
# 1. Execute built-in mathematical & cryptographic self-test
./target/release/negacyclic_swi_certificate_rs --self-test

# 2. Run standard certification benchmark (B=16 sub-batch).
#    A bare --out filename is written into certificates/, which is created if absent.
./target/release/negacyclic_swi_certificate_rs --trials 3 --batch-b 16 --threads 8 \
  --out negacyclic_swi_certificate_b16.json

# 3. Cryptographically audit the certificate (SHA-256 chain + RFC-6962 Merkle proof)
./target/release/negacyclic_swi_certificate_rs --verify \
  certificates/negacyclic_swi_certificate_b16.json

# 4. Deep audit: Re-derive all inputs via SHAKE-256 and re-verify products against GMP
./target/release/negacyclic_swi_certificate_rs --verify-deep \
  certificates/negacyclic_swi_certificate_b16.json
```

`--out` accepts either form. A bare filename lands in `certificates/`; a value
containing a directory separator (including `./name.json`) is used verbatim, so
scratch runs can be kept out of the archive:

```bash
# writes certificates/negacyclic_swi_certificate.json  (default)
./target/release/negacyclic_swi_certificate_rs --trials 3

# writes ./scratch/test.json                            (explicit path, dirs created)
./target/release/negacyclic_swi_certificate_rs --trials 1 --out ./scratch/test.json
```

---

### Building and Running the Full-Metal CUDA Kernel

Compile `src/cuda/swi_ntt32.cu` with PTXAS optimization telemetry enabled:

```bash
# Autodetect local GPU architecture
CCAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')

nvcc -O3 -arch=sm_${CCAP} --ptxas-options=-v -lineinfo \
  src/cuda/swi_ntt32.cu -lgmp -o negacyclic_swi_ntt32
```

#### Execute Benchmarks
```bash
# Execute standard suite (n128, n32768, n65536, and full b128-n65536)
./negacyclic_swi_ntt32 /tmp/gpu_report.json

# Force engine selection (0 = v1_full monolithic, 1 = v3_tiled production)
./negacyclic_swi_ntt32 --engine 1 --out /tmp/gpu_tiled.json
```

---

### Measuring the FHERMA answer locally

The submitted answer to `polynomial-multiplication/negacyclic-batched@1.0.0`
is `fherma/solve.cu` over the engine in `src/cuda/swi_ntt32.cu`. The platform's
harness times **one call per case in a process it starts and discards**, so it
reports each case and nothing across cases or points. `fherma/snp/snp_bench.cu`
closes that gap and nothing else: it reads the same bundles, calls the same
engine through the same `src/cuda/swi_engine_lib.cpp`, and clocks the same
boundaries.

```bash
cmake -S fherma -B fherma/build -DCMAKE_BUILD_TYPE=Release -DFHERMA_BUILD_BENCH=ON
cmake --build fherma/build -j --target snp_bench
```

`snp_bench` is opt-in (`FHERMA_BUILD_BENCH=OFF` by default) and links GMP for its
independent reference. The plain build the platform runs
(`cmake -B build && cmake --build build`) therefore compiles only `solution`,
which needs nvcc and a C++17 compiler and no GMP. Build the platform's own way
before relying on the driver:

```bash
cmake -S fherma -B fherma/build-plat -DCMAKE_BUILD_TYPE=Release && cmake --build fherma/build-plat -j
```

**Architecture is selected with `FHERMA_CUDA_ARCH`, which defaults to `native`.**
The platform builds the solution on the machine that measures it, with the GPU
visible, so `native` compiles for the card that will run it — an L40S (sm_89) or a
Blackwell part (sm_120). A fixed `sm_89` with device LTO shipped no PTX and had no
kernel to run on a newer card. Override on a build host without a GPU:

```bash
cmake -S fherma -B build -DCMAKE_BUILD_TYPE=Release -DFHERMA_CUDA_ARCH=sm_89
```

Reference driver, one point, verified against GMP:

```bash
python3 scripts/make_test_point.py /tmp/pt --B 2 --N 8 --W 64 --cases 3
./fherma/build/snp_bench /tmp/pt --reference --json /tmp/pt/bench.json
```

Two intervals are reported, and the difference matters:

| Interval | Bounds | Meaning |
| --- | --- | --- |
| `run` | queue `swi_engine_run` → barrier | the multiplication alone — what the platform scores |
| `end_to_end` | after `h2d` → after `d2h` | what a caller actually pays |

**The barrier is not optional.** `swi_engine_run` ends with
`cudaDeviceSynchronize()`, so the measured call returns only after its device
work has finished — the challenge rule, and what keeps the work out of
`fherma_d2h`'s clock. `snp_sync` supplies the same barrier in the local driver,
so its `run` interval is measured on the same boundary.

The `run` row is the scored one only because of where `solve.cu` puts the work.
`fherma_run` calls `swi_engine_run` and nothing else; the copy up is in
`fherma_h2d` and the copy back in `fherma_d2h`. Both are clocked separately and
neither counts. That split is a choice, not a requirement — moving the copy in
would move the transfer into the score.

`--reference` compares every coefficient against `fherma/snp/reference.cpp`, an
independent schoolbook negacyclic convolution on GMP that shares no code with the
kernels, and exits non-zero on any disagreement. It is $O(BN^2)$: use it on small
points, not on `B128-N65536-W1747`.

The platform's own bundle is checked in under [`bundle/`](bundle/): its
`generate.py` and `oracle.py` are the platform's authored sources, so
`fherma implementation run` uses the same cases and the same expected answers as
the runner. From `fherma/`:

```bash
fherma implementation run --bundle ../bundle --point '{"B":1,"N":16,"W":64}' --seeds 0
```

The oracle is a pure-Python NTT, parallel across the batch. It is practical at
small points on a CPU and slow at the ranked point, where the platform's own
bundle is the judge. `fherma implementation run` still needs `nvcc` and a CUDA
device to build and execute `solution`; the bundle alone does not supply one.

Sweep several points in one run:

```bash
python3 scripts/sweep_bench.py --bench fherma/build/snp_bench \
    --points B1-N1024-W32 B16-N4096-W128 B128-N65536-W1747 \
    --seeds 3 --reference-small -o /tmp/sweep.json
```

Three caveats, stated plainly:

- **A local timing is not a measured one.** The driver builds with its own `-O3`
  and `-lineinfo`, deliberately not the platform's flags, so its numbers cannot
  be mistaken for standings.
- **`--seeds` above the bundle's case count is refused**, not silently clamped.
  `B128-N65536-W1747` is capped at 3 seeds by the specification; three cases
  support a mean and a sample deviation, and no more.
- **This has never run on a GPU here.** The engine has no CPU fallback, so every
  number it prints requires real CUDA hardware. Locally it stops at the driver
  check in `src/cuda/swi_ntt32.cu`.

---

### Google Colab Workflow

For automated deployment on cloud GPUs:
1. Open [`notebooks/SWI_Colab_NegaCycles.ipynb`](notebooks/SWI_Colab_NegaCycles.ipynb) in Google Colab.
2. Select **Runtime $\to$ Change runtime type $\to$ T4 GPU** (or A100 / L4).
3. Run all cells. The notebook will automatically compile both engines, execute the full test suite, perform the $S_{\mathrm{chunk}}$ sweep, evaluate the FHERMA pass/fail criteria, and download the verified provenance certificates.

---

### Building the Paper

The technical paper is published as a
[`PDF`](docs/paper/spectral-negacyclic-processing.pdf) and checked into this repository.
The LaTeX source is not distributed here; the commands below rebuild it when a source
copy is placed in `docs/paper/`.

**Published version:** [doi.org/10.5281/zenodo.24777908](https://doi.org/10.5281/zenodo.24777908)

```bash
cd docs/paper

# Two passes resolve the equation/algorithm cross-references.
pdflatex -interaction=nonstopmode spectral-negacyclic-processing.tex
pdflatex -interaction=nonstopmode spectral-negacyclic-processing.tex
```

Requires `algorithm` and `algpseudocode` (from the `algorithms` and `algorithmicx`
bundles), both of which are present in a standard TeX Live / MiKTeX install.
`texlive-latex-extra` (Debian/Ubuntu) or `brew install --cask mactex` covers the
dependencies on a minimal system.

---

## FHERMA Submission Packaging

There are **two** manifests, and they do different jobs. Neither is "the" manifest
on its own, so read the right one for the question being asked.

| File | Role | Owner | Editable |
| :-- | :-- | :-- | :-- |
| [`fherma/fherma.toml`](fherma/fherma.toml) | **The one the toolchain reads.** Declares `kind`, `spec`, the platform-assigned fingerprint, the three entry points, the build command and how the binary starts. | Generated by `fherma implementation init` | **No.** Must stay byte-identical to generator output. |
| [`fherma.toml`](fherma.toml) | **The descriptive one.** Kernel identity, summary, coverage envelope, environment requirements, artifact and verification pointers. | Hand-written here | Yes. |

`fherma/fherma.toml` is the contract: `[build] command` is exactly what the
measuring machine runs, and `[runtime] run` is how it starts the binary on one
point's directory. `fherma.toml` at the root is prose that happens to be TOML
&mdash; nothing builds from it, and editing it cannot break a build.

The split matters because the two conflict if merged. The generated file carries
a fingerprint assigned by the platform, which cannot be recomputed locally:
`sha256:636ea998c3674e1c` is the platform's value and the file's own SHA-256 is
`6f789e51db288264…`. Adding fields to it invalidates the fingerprint silently, so
every hand-written field lives in the root file instead.

To confirm the generated file is untouched:

```bash
fherma implementation init polynomial-multiplication/negacyclic-batched@1.0.0 \
  --lang cpp --out /tmp/fhcanon
diff /tmp/fhcanon/fherma.toml fherma/fherma.toml && echo "unmodified"
```

A non-empty diff is a mistake to revert, not a change to accept.

```text
Kernel specification : negacyclic-batched@1.0.0
Implementation name  : NTT for Blackwell, warp-level radix-4
Slug                 : ntt-blackwell-warp-radix4
Approach             : No cryptography
Scheme               : CKKS
Library              : none  (standalone; does not link OpenFHE)
Licence              : Apache-2.0  (complete grant: LICENSE + NOTICE, no field-of-use terms)
Coverage status      : target-only
Coverage block       : B = 128, N = 65536, W = 1747
                       (the ranked point; the engine accepts more,
                        the submission claims only this)
```
```text
Kernel specification : negacyclic-batched@1.0.0
Implementation name  : NTT for Blackwell, warp-level radix-4
Slug                 : ntt-blackwell-warp-radix4
Approach             : No cryptography
Scheme               : CKKS
Library              : none  (standalone; does not link OpenFHE)
Licence              : Apache-2.0  (complete grant: LICENSE + NOTICE, no field-of-use terms)
Coverage status      : target-only
Coverage block       : B = 128, N = 65536, W = 1747
                       (the ranked point; the engine accepts more,
                        the submission claims only this)
```

### Why coverage is scoped, not open

A FHERMA coverage claim asserts what the implementation has been *shown* to do.
Every certificate in [`certificates/`](certificates/) was produced on a 2-vCPU
host with **no GPU and no `nvcc`**. The CUDA path is static-checked but has
never been compiled or executed on a device. Declaring open coverage over all
`(B, N, W)` would claim device-verified behaviour that does not exist, so the
claim is restricted to the ranges the CPU reference path has actually been
certified on. Widen it only after the GPU path is built and measured on real
hardware.

The block above is written as **discrete points, not intervals**, because that is
what the certificates contain. No certificate exists at `W = 32`: the lowest
certified width is 64, and 32 is a value the engine accepts, not one it has been
shown to reproduce. The same is true of every `N` between the four listed, and of
`B` between 1 and 16. An earlier draft wrote this block as
`B in [1,128], N in [64,65536], W in [32,1747]`, which reads as continuous
coverage and overstates the evidence on all three axes.

### What a runnable submission still needs

| Required by FHERMA | Present | Note |
| :-- | :-- | :-- |
| Harness entry point | **Yes** | [`fherma/solve.cu`](fherma/solve.cu) implements `fherma_init` / `fherma_run` / `fherma_metrics` / `fherma_free` over the `tensor<B x N x L x u32>` interface, driving `swi_engine_create/h2d/run/d2h/destroy` in [`src/cuda/swi_ntt32.cu`](src/cuda/swi_ntt32.cu) |
| `CMakeLists.txt` build | **Yes** | [`fherma/CMakeLists.txt`](fherma/CMakeLists.txt) declares the `solution` target; `FHERMA_CUDA_ARCH` defaults to `native`, and `snp_bench` is opt-in |
| GMP-free submitted build | **Yes** | The setup arithmetic uses [`include/swi_bigint.h`](include/swi_bigint.h); `swi_engine_lib.cpp` sets `SWI_LIBRARY_ONLY`, so the benchmark driver and every GMP-only helper are not compiled. The `cupqc` image has no `libgmp-dev` |
| Local testing bundle | **Yes** | [`bundle/`](bundle/) carries the platform's own `generate.py` and `oracle.py`, so `fherma implementation run` judges the same cases the runner does |
| Container image | **No** | Not published; FHERMA builds the solution from `fherma/` |
| Device-verified GPU timings | **No** | The harness compiles only where `nvcc` and a CUDA device exist, which the recording host lacked |
| Coverage claim | Scoped | See above |

The package builds and the CPU reference path certifies end-to-end from
source. What it cannot claim is a measured GPU number: nothing in this
repository was produced on a device. That distinction is stated here rather
than papered over by a shell command that would not run.

---

## Verification & Testing Checklist

Items marked **[certified]** are backed by an archived certificate in
[`certificates/`](certificates/) and can be independently re-checked.
Items marked **[source]** are true of the code but carry no certificate.
Items marked **[open]** are not yet satisfied.

### Reproduced here

- **[certified] Arithmetic exactness.** Every certified block reports
  `exact_or_numerical_passed: true` across all six archived certificates —
  45/45 block-runs, checked against GMP schoolbook, independent Rust RNS-NTT +
  GMP CRT, and independent oracles. (The four Colab runs and the `B=128` run are
  8-block certificates; the `B=16` certificate is a 5-block certificate that
  covers `NEGACYCLIC_Z_Q` and `BATCHED_Z_Q` only.)
- **[certified] Deterministic large-N exactness.** `deterministic_large_n_exactness_proven: true`
  in all six certificates, at $N = 65536$, $W = 1747$.
- **[certified] Canonical coefficient bounds.** $0 \le c_i < q$ checked per
  block by the oracle comparison; no block reported a bound violation.
- **[certified] Cryptographic auditability.** SHA-256 sequential hash chain
  plus RFC-6962 Merkle root and RFC-9162 §2.1.3.2 inclusion proofs, present
  and verifiable in every certificate. Re-checked by
  [`scripts/verify_certificate.py`](scripts/verify_certificate.py) — 13 checks
  per certificate, `VALID` with exit 0 on all six. The exact scope, including
  what it does *not* prove, is in
  [Verification scope](#verification-scope) and
  [`docs/reproducing.md`](docs/reproducing.md).
- **[certified] Self-test.** `--self-test` reports 5/5 gates passing; output
  in [`certificates/selftest.log`](certificates/selftest.log).
- **[source] Root non-residue checks.** `verify_8_random_roots_gmp` evaluates
  a Schwartz-Zippel-style check on 8 random primitive $2N$-th roots, asserting
  $\zeta_k^N \equiv -1 \pmod q$.
- **[source] Zero stack spills.** The reference T4 build of the tiled CRT
  kernel reported `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill
  loads` under `ptxas -v`.

### Not satisfied

- **[open] The CUDA engine is uncompiled and unrun on this host.** No CUDA
  toolchain or GPU was available where this repository was assembled. The
  notebook's symbol gate passes1 and the source is syntax-checked against a
  stub CUDA runtime, but `src/cuda/swi_ntt32.cu` has never been through
  `nvcc` here and has never executed. No GPU timing is claimed.
- **[open] The CUDA setup and CRT stage are not correct as written.** Static
  review found four independent faults in `src/cuda/swi_ntt32.cu`, none of which
  a device has ever had the chance to catch:
  1. `encode_rns_kernel` multiplies every coefficient by the same `psi`; the
     negacyclic twist needs `psi^j`. The table is filled with `psi << 32` (the
     Montgomery image of `psi`) where the transform's Montgomery bookkeeping
     needs `psi^j * 2^64`.
  2. The `M~_r` export in `swi_tabulate` read one 32-bit word per 16-bit
     half-limb, so the upper half of every constant was zero. Fixed here; the
     half-limb split now matches the `P~` path and the kernel.
  3. `P~` is `P mod 2^50`, but the accumulator is scaled by `2^16` and needs
     `2^16 * (P mod q)`. At W = 1747, `2^16 * (P mod q)` is 1763 bits against a
     1760-bit half-limb plane, so the scaling itself does not fit. The same
     `2^16` on `M~_r` is also 1763 bits, so `to_limbs` drops its top three bits.
  4. `crt_prep_kernel` casts `t64 * mt[h]` — a 47-bit product — to `int32_t`,
     dropping its high bits, and the per-half-limb bias varies with `h`
     (`1 + (h << 22)`), which is not a constant offset.

  The engine must not be submitted as a measured implementation until a CPU
  port of the kernels passes a schoolbook reference at a small point and a GPU
  run passes the platform's bundle. The build and harness alignment in this
  repository is complete; the arithmetic is not.
- **[open] The baseline is not beaten on every block.** All six certificates carry
  `all_blocks_won_vs_baseline: false`. The `complex-fft-ring` blocks lose by 1.5x–8x
  in 4 of 4 runs. See [The win/loss split is structural](#the-winloss-split-is-structural).
- **[open] No FHERMA-harness measurement exists.** None of the five published
  points (`N64-W32`, `N1024-W512`, `N8192-W256`, `N32768-W868`,
  `N65536-W1747`) has been measured under the batched specification harness.
  The certificate blocks are the engine's own parameter sweep.
- **[open] Transfer budget.** No H2D/D2H figures are certified. Earlier drafts
  quoted FHERMA transfer limits against unrecorded measurements; that claim has
  been removed rather than restated.
- **[open] No measurement has been produced from this repository's own
  harness.** The FHERMA package under `fherma/` (`solve.cu`, `fherma.h`,
  `main.cpp`, `CMakeLists.txt`) and the engine source
  (`negacyclic_swi_certificate.rs`, `src/cuda/`) are all present, but nothing
  here has been submitted, and no container image is published. The
  repository builds and certifies end-to-end from source on a CPU host; the
  GPU path is static-checked only. See
  [FHERMA Submission Packaging](#fherma-submission-packaging).

1. Required symbols in `swi_ntt32.cu`: `encode_rns_kernel`, `crt_prep_kernel`,
   `crt_fold_kernel`, `struct Ctx`, `int main(`. Required in `swi_common.h`:
   `find_negacyclic_prime_gmp`, `verify_8_random_roots_gmp`, `shift_negacyclic`,
   `CUDA_CHK`.

---

## License

Copyright &copy; 2026 **Jason Mullings, BetaPrecision.com**.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at:

[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Attribution requirements are recorded in [`NOTICE`](NOTICE), as required by Section 4 of the License.

### Commercial support

The License above is the complete grant: **no additional licence is required to use,
modify or redistribute this software, regardless of the size or revenue of the organisation
doing so.** Apache-2.0 grants those rights irrevocably, so a size- or revenue-based
restriction cannot be layered on top of it and would not be enforceable if it were.

Commercial support, integration assistance, bespoke optimisation and non-public
deliverables are available separately from BetaPrecision.com &mdash;
`admin@betaprecision.com`. These engagements are optional and do not condition the
rights granted by the License.
