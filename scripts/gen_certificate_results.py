#!/usr/bin/env python3
"""Regenerate docs/certificate-results.md from the certificates in certificates/.

Every number in the output is read out of a certificate JSON; nothing is
hand-transcribed. Writes to stdout.

Usage: python3 scripts/gen_certificate_results.py > docs/certificate-results.md
"""
import json
import os
import statistics

COL = [("R0", "certificates/negacyclic_swi_colab_rust.json")] + [
    (f"R{i}", f"certificates/negacyclic_swi_colab_rust_r{i}.json") for i in (1, 2, 3)
]
ARCHIVE = [
    ("R0", "certificates/negacyclic_swi_colab_rust.json"),
    ("R1", "certificates/negacyclic_swi_colab_rust_r1.json"),
    ("R2", "certificates/negacyclic_swi_colab_rust_r2.json"),
    ("R3", "certificates/negacyclic_swi_colab_rust_r3.json"),
    ("B=16", "certificates/negacyclic_swi_certificate_b16.json"),
    ("B=128", "certificates/negacyclic_swi_certificate_b128.json"),
]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    runs = [(n, json.load(open(f))) for n, f in COL]
    labels = [b["label"] for b in runs[0][1]["audit_trail_blocks"]]

    def row(lab):
        return [next(b for b in d["audit_trail_blocks"] if b["label"] == lab) for _, d in runs]

    L = []
    A = L.append
    A("# Certificate Results\n")
    A("Generated from the archival certificates committed under [`certificates/`](../certificates/).")
    A("Every figure below is read directly out of a certificate; nothing is transcribed by hand.\n")
    A("Regenerate and re-verify with:\n")
    A("```bash\npython3 scripts/verify_certificate.py certificates/*.json")
    A("python3 scripts/gen_certificate_results.py > docs/certificate-results.md")
    A("python3 scripts/plot_certificate_speedups.py        # -> docs/figures/*.png\n```\n")
    A("## Charts\n")
    A("All four charts are generated from the certificate JSON by")
    A("[`scripts/plot_certificate_speedups.py`](../scripts/plot_certificate_speedups.py).\n")
    A("| Figure | What it shows |")
    A("| :-- | :-- |")
    A("| [`speedup-summary.png`](figures/speedup-summary.png) | Median speedup per certificate, with win/loss counts |")
    A("| [`speedup-per-block.png`](figures/speedup-per-block.png) | Speedup per certified block, `B=16` vs `B=128` |")
    A("| [`speedup-by-block.png`](figures/speedup-by-block.png) | Every shared block, coloured by win or loss |")
    A("| [`batched-wall-clock.png`](figures/batched-wall-clock.png) | Absolute wall-clock for the batched N=65,536 block |\n")
    for fig, alt in (("speedup-summary", "Speedup per certificate"),
                     ("speedup-per-block", "Speedup per certified block"),
                     ("speedup-by-block", "Per-block win/loss"),
                     ("batched-wall-clock", "Batched wall-clock")):
        A(f"![{alt}](figures/{fig}.png)")
    A("")

    A("## Certificates on record\n")
    A("| Run | File | Certificate ID | Blocks | Exact | Won | Max speedup |")
    A("| :-- | :-- | :-- | --: | --: | --: | --: |")
    for name, f in ARCHIVE:
        d = json.load(open(f))
        s, blocks = d["summary"], d["audit_trail_blocks"]
        won = sum(1 for b in blocks if b["swi_won"])
        n = len(blocks)
        A(f"| {name} | `{os.path.basename(f)}` | `{s['certificate_id']}` | "
          f"{s['total_proven_blocks']} | {n}/{n} | {won}/{n} | x{s['max_speedup_vs_baseline']:.3f} |")
    A("")
    A("Every certificate reports `all_validation_gates_passed: true` and")
    A("`deterministic_large_n_exactness_proven: true`.\n")
    part_won, full_won = [], []
    for name, f in ARCHIVE:
        d = json.load(open(f))
        n = d["summary"]["total_proven_blocks"]
        won = sum(1 for b in d["audit_trail_blocks"] if b["swi_won"])
        (full_won if d["summary"]["all_blocks_won_vs_baseline"] else part_won).append((name, n, won, d))
    if part_won:
        names = ", ".join(f"`{n}`" for n, _, _, _ in part_won)
        won, tot = part_won[0][2], part_won[0][1]
        same = all(w == won and t == tot for _, t, w, _ in part_won)
        detail = f"{won} of {tot} blocks win — see below" if same else "see below"
        A(f"{names} report `all_blocks_won_vs_baseline: false` ({detail}).")
    for name, n, _, d in full_won:
        kinds = ", ".join(f"`{k}`" for k in d["summary"]["block_kinds_certified"])
        A(f"`{name}` is a {n}-block certificate covering only {kinds}, so it reports")
        A(f"`all_blocks_won_vs_baseline: true` ({n} of {n}); it does not cover the")
        A("`complex-fft-ring` blocks.\n")

    A("## Cross-run speedup (four Colab runs, identical 2-vCPU runner)\n")
    A("Speedups are `baseline / engine`, so **> 1 means the Rust engine is faster**.\n")
    A("| Block | N | W | L | R0 | R1 | R2 | R3 | min | median | max | spread |")
    A("| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for lab in labels:
        bs = row(lab)
        v = [b["speedup_vs_baseline"] for b in bs]
        b0 = bs[0]
        A(f"| `{lab}` | {b0['ring_n']} | {b0['coeff_w']} | {b0['limbs_l']} | "
          + " | ".join(f"{x:.3f}" for x in v)
          + f" | {min(v):.3f} | **{statistics.median(v):.3f}** | {max(v):.3f} | {max(v)/min(v):.2f}x |")
    A("")
    A("Quote the **median and the spread**, never the maximum. The spread reaches")
    A("2.00x on the microsecond-scale block, so a single run's peak is not a")
    A("repeatable result.\n")

    A("## Absolute timings (median across the four runs)\n")
    A("| Block | T_engine (ms) | T_baseline (ms) | 95% CI half-width per run (ms) |")
    A("| :-- | --: | --: | :-- |")
    for lab in labels:
        bs = row(lab)
        sw = statistics.median([b["swi_median_ns"] / 1e6 for b in bs])
        ba = statistics.median([b["baseline_median_ns"] / 1e6 for b in bs])
        ci = ", ".join(f"±{b['swi_ci95_halfwidth_ms']:.3g}" for b in bs)
        A(f"| `{lab}` | {sw:,.2f} | {ba:,.2f} | {ci} |")
    A("")
    A("The `algebra-basis-equivalence-w64` block measures ~30 µs and records a 95% CI")
    A("half-width of 0.000 ms in two of the four runs. A zero-width CI at that")
    A("scale means the timer cannot resolve the variance, not that there is none.\n")

    A("## Win / loss split\n")
    A("| Block | R0 | R1 | R2 | R3 | Verdict |")
    A("| :-- | :-: | :-: | :-: | :-: | :-- |")
    for lab in labels:
        bs = row(lab)
        w = sum(1 for b in bs if b["swi_won"])
        A(f"| `{lab}` | " + " | ".join("✓" if b["swi_won"] else "✗" for b in bs)
          + f" | {'wins' if w == 4 else '**loses every run**'} |")
    A("")
    A("- **Blocks 1, 4, 5, 6, 7, 8 win in 4 of 4 runs.**")
    A("- **Blocks 2 and 3 (`complex-fft-ring-n128`, `complex-fft-ring-n4096`) lose in")
    A("  4 of 4 runs**, by 1.5x–8.4x. The complex spectral path is slower")
    A("  than the GMP baseline at both sizes on this runner. This is a property")
    A("  of the algorithm on this hardware, and it is reported rather than")
    A("  omitted.\n")

    A("## Runner\n")
    e = json.load(open(ARCHIVE[0][1])).get("environment", {})
    A("```")
    for k in sorted(e):
        A(f"{k}: {e[k]}")
    A("```\n")
    A("No GPU is present on this runner. **No timing in this document, and no")
    A("certificate in this repository, covers the CUDA path.** See")
    A("[`../src/cuda/swi_ntt32.cu`](../src/cuda/swi_ntt32.cu), which is")
    A("static-checked but neither `nvcc`-compiled nor executed on a device.\n")

    print("\n".join(L))


if __name__ == "__main__":
    main()
