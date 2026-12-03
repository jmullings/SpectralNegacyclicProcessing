# Reproducing the certificates

The certificates under [`../certificates/`](../certificates/) were produced by
the Rust reference engine. This page gives the exact commands, the
environment they ran in, and — importantly — what can and cannot be
reproduced from the artefacts in this repository.

## 1. Verify what is already committed

No toolchain beyond Python 3 is required.

```bash
python3 scripts/verify_certificate.py certificates/*.json
```

Expected: 13 `[PASS]` lines per certificate and exit status 0.

```bash
python3 scripts/gen_certificate_results.py > docs/certificate-results.md
```

This regenerates [`certificate-results.md`](certificate-results.md) — every
figure in it is read out of a certificate, so if the archive changes, the
document changes with it. Nothing in that document is hand-transcribed.

## 2. The self-test

```bash
./target/release/negacyclic_swi_certificate_rs --self-test
```

Five harness-level gates: the SHA-256 / SHAKE-256 NIST vectors, exactness of
`WideIntNegacyclicOp` against the GMP schoolbook reference across
`N = 64..128, W = 128..1747`, the Bailey 4-step `ColPlan` against the RNS-NTT
oracle, the RNS-NTT oracle against GMP, and an end-to-end
generate → audit → tamper-reject cycle. Log committed at
[`../certificates/selftest.log`](../certificates/selftest.log).

## 3. Producing a new certificate

`--out` with a bare filename writes into [`../certificates/`](../certificates/);
the directory is created if absent. Pass a path with a directory separator to
put an output anywhere else.

```bash
# single-ring reference (B = 1)
./target/release/negacyclic_swi_certificate_rs --trials 3 \
    --out negacyclic_swi_colab_rust.json

# batched (B = 16 / B = 128)
./target/release/negacyclic_swi_certificate_rs --trials 3 --batch-b 16 \
    --out negacyclic_swi_certificate_b16.json
./target/release/negacyclic_swi_certificate_rs --trials 3 --batch-b 128 --threads 8 \
    --out negacyclic_swi_certificate_b128.json
```

Newly generated certificates carry five blocks
(4 × `NEGACYCLIC_Z_Q` + 1 × `BATCHED_Z_Q`). The six archived certificates are
older eight-block runs that additionally carry `COMPLEX_FFT_RING` and
`FIELD_ALGEBRA_BASIS`; the auditor accepts both forms.

Then verify the result, shallow and deep:

```bash
./target/release/negacyclic_swi_certificate_rs --verify \
    certificates/negacyclic_swi_certificate_b16.json
./target/release/negacyclic_swi_certificate_rs --verify-deep \
    certificates/negacyclic_swi_certificate_b16.json
```

## 4. Environment

Recorded verbatim in each certificate's `environment` block and reproduced in
[`certificate-results.md`](certificate-results.md#runner).

The Colab runner is **2 vCPUs, no GPU**. The figures are therefore
CPU-reference numbers on a small machine; they are not a Blackwell
measurement.

## 5. What is not reproducible here

| Gap | Why | Status |
| :-- | :-- | :-- |
| The `negacyclic_swi_certificate_rs` binary is not committed | It is a 734 KB stripped Mach-O arm64 build, and `target/` is git-ignored | Rebuild from [`../negacyclic_swi_certificate.rs`](../negacyclic_swi_certificate.rs) with the `rustc` line in the [README](../README.md#building-and-running-the-native-rust-certificate-engine); build output then lives in `target/release/` |
| `block_hash_sha256` re-derivation | The producer's internal canonicalisation is not reproducible from the certificate JSON alone | Chain + Merkle linkage *are* verified; per-link re-derivation is not. See the scope note in the [README](../README.md#verification-scope) |
| Randomised inputs | `input_a_sha256` / `input_b_sha256` are committed per block, but the generator is seeded inside the binary | Input digests recorded; regeneration requires the binary |
| CUDA / Blackwell timings | No `nvcc` and no GPU on the recording host | **No timing in this repository covers the CUDA path.** [`../src/cuda/swi_ntt32.cu`](../src/cuda/swi_ntt32.cu) is static-checked only |

The honest summary: the *arithmetic results* are exactly reproducible and
independently checkable, the *certificates* are internally consistent and
cryptographically linked, and the *binary* is reproducible from the single
committed `.rs` source. The *GPU path* is not — there is no `nvcc` and no
device on the recording host. That last gap is the one that matters for a
FHERMA measurement, and it is why the coverage claim in
[`../fherma.toml`](../fherma.toml) is scoped rather than open. That file is the
descriptive manifest; the build and run contract lives separately in
[`../fherma/fherma.toml`](../fherma/fherma.toml), which is generated and must not be
edited.
