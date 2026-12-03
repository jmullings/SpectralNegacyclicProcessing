#!/usr/bin/env python3
"""Render speedup charts from the certificates in certificates/.

Every plotted value is read out of a certificate JSON; nothing is
hand-transcribed. Writes PNGs into docs/figures/.

Usage: python3 scripts/plot_certificate_speedups.py
"""
import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Colour-blind-safe palette (Okabe-Ito).
WIN = "#0072B2"
LOSS = "#D55E00"
NEUTRAL = "#6E7B8B"
GRID = "#D8DEE6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#4A5568",
    "axes.labelcolor": "#1A2433",
    "text.color": "#1A2433",
    "xtick.color": "#4A5568",
    "ytick.color": "#4A5568",
    "figure.dpi": 160,
    "savefig.dpi": 160,
})


def load():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    certs = []
    for path in sorted(glob.glob("certificates/*.json")):
        certs.append((os.path.basename(path), json.load(open(path))))
    if not certs:
        raise SystemExit("no certificates found")
    return root, certs


def style(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_speedup_by_block(certs):
    """Grouped bars: speedup per block, across the two B= certificates.

    Restricted to the blocks the B=16 and B=128 certificates share, so the
    comparison is like-for-like. The complex-fft-ring blocks are included
    because they lose, and hiding a loss would be dishonest.
    """
    runs = [(n, d) for n, d in certs if "certificate_b" in n]
    runs.sort(key=lambda kv: kv[1]["environment"]["batch_b"])
    shared = [b["label"] for b in runs[0][1]["audit_trail_blocks"]]
    for name, d in runs[1:]:
        labels = {b["label"] for b in d["audit_trail_blocks"]}
        shared = [lab for lab in shared if lab in labels]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    n_runs = len(runs)
    width = 0.8 / n_runs
    x = range(len(shared))
    shades = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7"]

    for i, (name, d) in enumerate(runs):
        by = {b["label"]: b for b in d["audit_trail_blocks"]}
        vals, cols = [], []
        for lab in shared:
            b = by[lab]
            vals.append(b["speedup_vs_baseline"])
            cols.append(WIN if b["swi_won"] else LOSS)
        offs = [xi + (i - (n_runs - 1) / 2) * width for xi in x]
        bars = ax.bar(offs, vals, width * 0.92, label=f"B = {d['environment']['batch_b']}",
                      color=cols, edgecolor="white", linewidth=0.6, alpha=1.0 - 0.35 * i)
        for bar, v in zip(bars, vals):
            ax.annotate(f"x{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8, fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")

    ax.axhline(1.0, color="#1A2433", linewidth=1.2, linestyle="--", zorder=3)
    ax.annotate("break-even (GMP baseline)", (len(shared) - 0.5, 1.0), ha="right", va="bottom",
                fontsize=8.5, color="#1A2433", xytext=(-6, 4), textcoords="offset points")

    ax.set_xticks(list(x))
    ax.set_xticklabels(shared, rotation=18, ha="right")
    ax.set_ylabel("Speedup vs GMP 6.3.0 schoolbook  (×, higher is better)")
    ax.set_ylim(0, max(b["speedup_vs_baseline"] for _, d in runs
                       for b in d["audit_trail_blocks"] if b["label"] in shared) * 1.22)
    ax.set_title("Negacyclic multiplication: measured speedup per certified block",
                 fontsize=12.5, fontweight="bold", pad=14, loc="left")
    style(ax)

    handles = [Patch(color=shades[0], label=f"B = {runs[0][1]['environment']['batch_b']}"),
               Patch(color=shades[1], label=f"B = {runs[1][1]['environment']['batch_b']}"),
               Patch(color=WIN, alpha=0.55, label="won (faster than baseline)"),
               Patch(color=LOSS, alpha=0.55, label="lost (slower than baseline)")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", ncol=2)

    fig.text(0.108, 0.015,
             "Source: certificates/negacyclic_swi_certificate_b16.json, "
             "certificates/negacyclic_swi_certificate_b128.json. Every value read from the certificate.",
             fontsize=7.2, color="#6E7B8B")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_scaling(certs):
    """Speedup per certified block, left-to-right as certificate block order.

    A speedup-versus-N line is not honest here: N, W and L all vary between
    blocks, so a line through them would suggest a functional relationship the
    data does not support. Each bar is one certified block instead.
    """
    runs = [(n, d) for n, d in certs if "certificate_b" in n]
    runs.sort(key=lambda kv: kv[1]["environment"]["batch_b"])
    blocks = [b for b in runs[0][1]["audit_trail_blocks"] if b["kind"] == "NEGACYCLIC_Z_Q"]

    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    x = range(len(blocks))
    w = 0.38
    shades = ["#56B4E9", "#0072B2"]

    for i, (name, d) in enumerate(runs):
        by_id = {b["block_id"]: b for b in d["audit_trail_blocks"]}
        vals = [by_id[b["block_id"]]["speedup_vs_baseline"] for b in blocks]
        offs = [xi + (i - 0.5) * w for xi in x]
        bars = ax.bar(offs, vals, w * 0.94, color=shades[i],
                      label=f"B = {d['environment']['batch_b']}",
                      edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.annotate(f"x{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")

    ax.axhline(1.0, color="#1A2433", linewidth=1.2, linestyle="--", zorder=3)
    ax.annotate("break-even", (len(blocks) - 0.55, 1.0), ha="right", va="bottom",
                fontsize=8.5, color="#1A2433", xytext=(-2, 4), textcoords="offset points")

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"N={b['ring_n']:,}\nW={b['coeff_w']:,}  L={b['limbs_l']}"
                        for b in blocks], fontsize=8.5)
    ax.set_ylabel("Speedup vs GMP schoolbook  (×)")
    ax.set_ylim(0, max(b["speedup_vs_baseline"] for _, d in runs
                       for b in d["audit_trail_blocks"]
                       if b["kind"] == "NEGACYCLIC_Z_Q") * 1.20)
    ax.set_title("Speedup per certified block, by transform geometry",
                 fontsize=12.5, fontweight="bold", pad=14, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    fig.text(0.105, 0.015,
             "Each bar is one NEGACYCLIC_Z_Q block. N, coefficient width W and limb count L all "
             "vary, so the axes are categorical, not a trend. Values read from certificates.",
             fontsize=7.2, color="#6E7B8B")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return fig


def fig_batch(certs):
    """Absolute wall-clock: engine vs baseline for the batched block."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    rows = []
    for name, d in certs:
        for b in d["audit_trail_blocks"]:
            if b["label"].startswith("b") and "n65536" in b["label"]:
                rows.append((d["environment"]["batch_b"], b, name))
    rows.sort(key=lambda r: (r[0], r[2]))
    if not rows:
        return None
    x = range(len(rows))
    eng = [r[1]["swi_ms"] for r in rows]
    base = [r[1]["baseline_ms"] for r in rows]
    w = 0.36
    b1 = ax.bar([xi - w / 2 for xi in x], base, w, label="GMP schoolbook baseline",
                color="#9AA5B4", edgecolor="white")
    b2 = ax.bar([xi + w / 2 for xi in x], eng, w, label="Spectral negacyclic engine",
                color=WIN, edgecolor="white")
    for bars, vals in ((b1, base), (b2, eng)):
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:,.0f} ms", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7.5, xytext=(0, 3),
                        textcoords="offset points")
    for xi, (_, b, _) in zip(x, rows):
        ax.annotate(f"x{b['speedup_vs_baseline']:.2f}", (xi, max(b["baseline_ms"], b["swi_ms"])),
                    ha="center", va="bottom", fontsize=11, fontweight="bold", color=LOSS,
                    xytext=(0, 17), textcoords="offset points")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"B={r[0]}\nN=65,536, W=1,747" for r in rows], fontsize=8.5)
    ax.set_ylabel("Wall-clock time (ms)")
    ax.set_title("Batched multiplication: N = 65,536, 1,747-bit coefficients",
                 fontsize=12.5, fontweight="bold", pad=14, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.108, 0.015,
             "Red figure above each pair is the certified speedup. Values read from certificates.",
             fontsize=7.2, color="#6E7B8B")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_summary(certs):
    """Single-panel headline: median speedup per certificate, won/lost split."""
    names, meds, won, lost = [], [], [], []
    for name, d in certs:
        blocks = [b for b in d["audit_trail_blocks"] if b["kind"] != "ALGEBRA_BASIS"]
        sp = [b["speedup_vs_baseline"] for b in blocks]
        tag = name.replace("negacyclic_swi_", "").replace(".json", "")
        if "b16" in name:
            tag = "B=16 (5-block)"
        elif "b128" in name:
            tag = "B=128 (8-block)"
        names.append(tag)
        meds.append(statistics.median(sp))
        won.append(sum(1 for b in blocks if b["swi_won"]))
        lost.append(sum(1 for b in blocks if not b["swi_won"]))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = range(len(names))
    cols = [WIN if m >= 1 else LOSS for m in meds]
    bars = ax.bar(list(x), meds, 0.55, color=cols, edgecolor="white", linewidth=0.6)
    for bar, v, wc, lc in zip(bars, meds, won, lost):
        ax.annotate(f"x{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), ha="center",
                    va="bottom", fontsize=10, fontweight="bold", xytext=(0, 4),
                    textcoords="offset points")
        ax.annotate(f"{wc}W / {lc}L", (bar.get_x() + bar.get_width() / 2, 0.06),
                    ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold")
    ax.axhline(1.0, color="#1A2433", linewidth=1.2, linestyle="--")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=14, ha="right", fontsize=9)
    ax.set_ylabel("Median certified speedup  (×)")
    ax.set_title("Median speedup per certificate — wins and losses both shown",
                 fontsize=12.5, fontweight="bold", pad=14, loc="left")
    style(ax)
    ax.legend(handles=[Patch(color=WIN, label="median ≥ baseline"),
                       Patch(color=LOSS, label="median < baseline")],
              frameon=False, fontsize=8.5, loc="upper right")
    fig.text(0.108, 0.015,
             "Median over NEGACYCLIC_Z_Q and BATCHED_Z_Q blocks; algebra-basis and "
             "complex-fft-ring excluded. W/L counts within each certificate.",
             fontsize=7.2, color="#6E7B8B")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def main():
    root, certs = load()
    out = os.path.join(root, "docs", "figures")
    os.makedirs(out, exist_ok=True)
    made = []
    for name, fn in (("speedup-by-block", fig_speedup_by_block),
                     ("speedup-per-block", fig_scaling),
                     ("batched-wall-clock", fig_batch),
                     ("speedup-summary", fig_summary)):
        fig = fn(certs)
        if fig is None:
            continue
        path = os.path.join(out, f"{name}.png")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        made.append(path)
    for p in made:
        print(f"wrote {os.path.relpath(p, root)}")


if __name__ == "__main__":
    main()
