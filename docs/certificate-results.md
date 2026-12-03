# Certificate Results

Generated from the archival certificates committed under [`certificates/`](../certificates/).
Every figure below is read directly out of a certificate; nothing is transcribed by hand.

Regenerate and re-verify with:

```bash
python3 scripts/verify_certificate.py certificates/*.json
python3 scripts/gen_certificate_results.py > docs/certificate-results.md
python3 scripts/plot_certificate_speedups.py        # -> docs/figures/*.png
```

## Charts

All four charts are generated from the certificate JSON by
[`scripts/plot_certificate_speedups.py`](../scripts/plot_certificate_speedups.py).

| Figure | What it shows |
| :-- | :-- |
| [`speedup-summary.png`](figures/speedup-summary.png) | Median speedup per certificate, with win/loss counts |
| [`speedup-per-block.png`](figures/speedup-per-block.png) | Speedup per certified block, `B=16` vs `B=128` |
| [`speedup-by-block.png`](figures/speedup-by-block.png) | Every shared block, coloured by win or loss |
| [`batched-wall-clock.png`](figures/batched-wall-clock.png) | Absolute wall-clock for the batched N=65,536 block |

![Speedup per certificate](figures/speedup-summary.png)
![Speedup per certified block](figures/speedup-per-block.png)
![Per-block win/loss](figures/speedup-by-block.png)
![Batched wall-clock](figures/batched-wall-clock.png)

## Certificates on record

| Run | File | Certificate ID | Blocks | Exact | Won | Max speedup |
| :-- | :-- | :-- | --: | --: | --: | --: |
| R0 | `negacyclic_swi_colab_rust.json` | `CERT-NEGA-20261202-EF580CC8` | 8 | 8/8 | 6/8 | x23.301 |
| R1 | `negacyclic_swi_colab_rust_r1.json` | `CERT-NEGA-20261203-A8D7AA62` | 8 | 8/8 | 6/8 | x36.698 |
| R2 | `negacyclic_swi_colab_rust_r2.json` | `CERT-NEGA-20261203-02F5524F` | 8 | 8/8 | 6/8 | x18.357 |
| R3 | `negacyclic_swi_colab_rust_r3.json` | `CERT-NEGA-20261203-0A940851` | 8 | 8/8 | 6/8 | x21.439 |
| B=16 | `negacyclic_swi_certificate_b16.json` | `CERT-NEGA-20261203-3826854C` | 5 | 5/5 | 5/5 | x7.000 |
| B=128 | `negacyclic_swi_certificate_b128.json` | `CERT-NEGA-20261203-150AC110` | 8 | 8/8 | 6/8 | x54.117 |

Every certificate reports `all_validation_gates_passed: true` and
`deterministic_large_n_exactness_proven: true`.

`R0`, `R1`, `R2`, `R3`, `B=128` report `all_blocks_won_vs_baseline: false` (6 of 8 blocks win — see below).
`B=16` is a 5-block certificate covering only `NEGACYCLIC_Z_Q`, `BATCHED_Z_Q`, so it reports
`all_blocks_won_vs_baseline: true` (5 of 5); it does not cover the
`complex-fft-ring` blocks.

## Cross-run speedup (four Colab runs, identical 2-vCPU runner)

Speedups are `baseline / engine`, so **> 1 means the Rust engine is faster**.

| Block | N | W | L | R0 | R1 | R2 | R3 | min | median | max | spread |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `algebra-basis-equivalence-w64` | 9 | 64 | 1 | 23.301 | 36.698 | 18.357 | 21.439 | 18.357 | **22.370** | 36.698 | 2.00x |
| `complex-fft-ring-n128` | 128 | 64 | 2 | 0.666 | 0.396 | 0.395 | 0.341 | 0.341 | **0.396** | 0.666 | 1.95x |
| `complex-fft-ring-n4096` | 4096 | 64 | 2 | 0.135 | 0.119 | 0.120 | 0.147 | 0.119 | **0.128** | 0.147 | 1.24x |
| `n128-w868` | 128 | 868 | 28 | 1.832 | 2.716 | 2.796 | 2.558 | 1.832 | **2.637** | 2.796 | 1.53x |
| `n128-w1747` | 128 | 1747 | 55 | 2.844 | 3.595 | 3.866 | 4.320 | 2.844 | **3.731** | 4.320 | 1.52x |
| `n32768-w868` | 32768 | 868 | 28 | 5.181 | 3.810 | 4.174 | 4.147 | 3.810 | **4.161** | 5.181 | 1.36x |
| `n65536-w1747` | 65536 | 1747 | 55 | 3.451 | 3.099 | 4.205 | 2.908 | 2.908 | **3.275** | 4.205 | 1.45x |
| `b16-n65536-w1747` | 65536 | 1747 | 55 | 3.951 | 3.877 | 4.064 | 3.846 | 3.846 | **3.914** | 4.064 | 1.06x |

Quote the **median and the spread**, never the maximum. The spread reaches
2.00x on the microsecond-scale block, so a single run's peak is not a
repeatable result.

## Absolute timings (median across the four runs)

| Block | T_engine (ms) | T_baseline (ms) | 95% CI half-width per run (ms) |
| :-- | --: | --: | :-- |
| `algebra-basis-equivalence-w64` | 0.03 | 0.65 | ±0, ±0.024, ±0.001, ±0 |
| `complex-fft-ring-n128` | 0.11 | 0.05 | ±0.029, ±0.436, ±0.023, ±0.003 |
| `complex-fft-ring-n4096` | 2.63 | 0.37 | ±0.656, ±0.375, ±1.29, ±0.126 |
| `n128-w868` | 1.48 | 3.18 | ±0.425, ±0.204, ±0.135, ±0.042 |
| `n128-w1747` | 3.01 | 10.52 | ±0.29, ±0.314, ±0.109, ±0.168 |
| `n32768-w868` | 418.45 | 1,719.04 | ±17.8, ±50.1, ±45.5, ±21.6 |
| `n65536-w1747` | 2,170.52 | 7,410.21 | ±1.03e+03, ±1.47e+03, ±1.55e+03, ±1.38e+03 |
| `b16-n65536-w1747` | 31,232.13 | 122,252.36 | ±1.43e+03, ±1.25e+03, ±661, ±455 |

The `algebra-basis-equivalence-w64` block measures ~30 µs and records a 95% CI
half-width of 0.000 ms in two of the four runs. A zero-width CI at that
scale means the timer cannot resolve the variance, not that there is none.

## Win / loss split

| Block | R0 | R1 | R2 | R3 | Verdict |
| :-- | :-: | :-: | :-: | :-: | :-- |
| `algebra-basis-equivalence-w64` | ✓ | ✓ | ✓ | ✓ | wins |
| `complex-fft-ring-n128` | ✗ | ✗ | ✗ | ✗ | **loses every run** |
| `complex-fft-ring-n4096` | ✗ | ✗ | ✗ | ✗ | **loses every run** |
| `n128-w868` | ✓ | ✓ | ✓ | ✓ | wins |
| `n128-w1747` | ✓ | ✓ | ✓ | ✓ | wins |
| `n32768-w868` | ✓ | ✓ | ✓ | ✓ | wins |
| `n65536-w1747` | ✓ | ✓ | ✓ | ✓ | wins |
| `b16-n65536-w1747` | ✓ | ✓ | ✓ | ✓ | wins |

- **Blocks 1, 4, 5, 6, 7, 8 win in 4 of 4 runs.**
- **Blocks 2 and 3 (`complex-fft-ring-n128`, `complex-fft-ring-n4096`) lose in
  4 of 4 runs**, by 1.5x–8.4x. The complex spectral path is slower
  than the GMP baseline at both sizes on this runner. This is a property
  of the algorithm on this hardware, and it is reported rather than
  omitted.

## Runner

```
backend: rust-negacyclic-v2 (Bailey-4Step Stockham-235 + Pool + Crandall Mod-q)
batch_b: 16
gmp_version: GMP 6.3.0
hostname: c4d83b56594e
logical_cpus: 2
machine_architecture: x86_64
platform: linux-x86_64-6.6.159+
processor: Intel(R) Xeon(R) CPU @ 2.00GHz
rust_compiler: rustc 1.100.1 (20ddd0171 2026-11-25)
threads: 2
trials_per_block: 3
```

No GPU is present on this runner. **No timing in this document, and no
certificate in this repository, covers the CUDA path.** See
[`../src/cuda/swi_ntt32.cu`](../src/cuda/swi_ntt32.cu), which is
static-checked but neither `nvcc`-compiled nor executed on a device.

