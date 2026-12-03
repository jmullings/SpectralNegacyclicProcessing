"""Run snp_bench across several points and collect the JSON into one table.

    python3 scripts/sweep_bench.py --bench build/snp_bench \\
        --points B1-N1024-W32 B16-N4096-W128 B128-N65536-W1747 \\
        --seeds 3 --reference-small --root /tmp/snp_sweep -o /tmp/snp_sweep/sweep.json

Each point is a B-N-W triple. Bundles are generated with
scripts/make_test_point.py, which also derives q the way the specification
does, and are cached under --root so re-running measures the same bytes.

`--reference-small` verifies against the GMP oracle only for points whose
schoolbook cost stays bounded; the oracle is O(B*N^2) and the real point is
minutes per case, not milliseconds.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GENERATOR = os.path.join(HERE, "make_test_point.py")


def parse_point(text):
    fields = {}
    for part in text.split("-"):
        key, value = part[:1], part[1:]
        if key not in ("B", "N", "W") or not value.isdigit():
            raise ValueError(
                f"cannot read point {text!r}; expected B-N-W, e.g. B16-N4096-W128")
        fields[key] = int(value)
    missing = {"B", "N", "W"} - set(fields)
    if missing:
        raise ValueError(f"point {text!r} is missing {sorted(missing)}")
    return fields


def bundle(point, cases, root):
    name = "B{}-N{}-W{}".format(point["B"], point["N"], point["W"])
    where = os.path.join(root, name)
    manifest = os.path.join(where, "manifest.json")
    want = {"B": point["B"], "N": point["N"], "W": point["W"], "cases": cases}
    if os.path.exists(manifest):
        with open(manifest) as fh:
            have = json.load(fh)
        if all(have.get(k) == v for k, v in want.items()):
            return where
        shutil.rmtree(where)
    os.makedirs(os.path.dirname(where) or ".", exist_ok=True)
    subprocess.run(
        [sys.executable, GENERATOR, where,
         "--B", str(point["B"]), "--N", str(point["N"]),
         "--W", str(point["W"]), "--cases", str(cases)],
        check=True, stdout=subprocess.DEVNULL)
    return where


def oracle_cost(point, cases):
    return point["B"] * point["N"] * point["N"] * cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="path to the snp_bench binary")
    ap.add_argument("--points", nargs="+", required=True, help="B-N-W triples")
    ap.add_argument("--seeds", type=int, default=3, help="cases per point")
    ap.add_argument("--reference-small", action="store_true",
                    help="verify with the GMP oracle where it is affordable")
    ap.add_argument("--oracle-budget", type=float, default=2e7,
                    help="skip the oracle above this B*N^2*cases product")
    ap.add_argument("--root", default="/tmp/snp_sweep")
    ap.add_argument("-o", "--out", help="write the combined JSON here")
    args = ap.parse_args()

    if not os.path.exists(args.bench):
        sys.exit(f"sweep: no bench binary at {args.bench}")

    os.makedirs(args.root, exist_ok=True)
    results, failed = [], 0

    for text in args.points:
        point = parse_point(text)
        where = bundle(point, args.seeds, args.root)
        cost = oracle_cost(point, args.seeds)
        verify = args.reference_small and cost <= args.oracle_budget

        cmd = [args.bench, where, "--json", os.path.join(where, "bench.json")]
        if verify:
            cmd.append("--reference")

        note = "" if verify else " (oracle skipped: cost {:.1e})".format(cost)
        print(f"== {text}{note}", flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            failed += 1
            print(f"   exit {proc.returncode}", flush=True)

        report = os.path.join(where, "bench.json")
        if os.path.exists(report):
            with open(report) as fh:
                entry = json.load(fh)
            entry["point"] = text
            entry["oracle_used"] = verify
            entry["exit"] = proc.returncode
            results.append(entry)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
            fh.write("\n")
        print(f"\nsweep: wrote {args.out}")

    print(f"\n{'point':<20}{'run mean (ms)':>14}{'run sd':>10}{'end mean':>12}{'K':>5}{'oracle':>9}")
    for entry in results:
        summary = entry["summary"]
        print(f"{entry['point']:<20}"
              f"{summary['run_mean_s'] * 1e3:>14.4f}"
              f"{summary['run_sd_s'] * 1e3:>10.4f}"
              f"{summary['end_to_end_mean_s'] * 1e3:>12.4f}"
              f"{entry['rns_limbs']:>5}"
              f"{'yes' if entry['oracle_used'] else 'no':>9}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
