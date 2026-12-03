"""Generate a synthetic negacyclic-batched point for local smoke testing.

Writes the directory layout fherma/main.cpp expects:

    <out>/manifest.json
    <out>/point/q.bin               L x u32, little-endian
    <out>/cases/000000/{a,b}.bin    B x N x L x u32 each

    python3 scripts/make_test_point.py <out> [--B 1] [--N 8] [--W 64]

The point is small on purpose. It exercises context setup, the harness's
tensor loading and the kernel launch path; it is not a correctness
benchmark. Coefficients are deterministic pseudorandom in [0, q).

q is the largest prime below 2**W congruent to 1 mod 2N, matching the
specification's derivation.
"""

import argparse
import json
import os
import struct


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d >>= 1
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def derive_q(n, w):
    q = (1 << w) - 1
    if q % 2 == 0:
        q -= 1
    while not (is_prime(q) and (q - 1) % (2 * n) == 0):
        q -= 2
    return q


def pack(values, l):
    words = []
    for x in values:
        for k in range(l):
            words.append((x >> (32 * k)) & 0xFFFFFFFF)
    return struct.pack(f"<{len(words)}I", *words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--cases", type=int, default=1)
    args = ap.parse_args()

    n, w, b = args.N, args.W, args.B
    if n & (n - 1):
        raise SystemExit(f"N must be a power of two, got {n}")
    l = (w + 31) // 32
    q = derive_q(n, w)
    print(f"q={q} (W={w}, N={n}, L={l}, B={b}, cases={args.cases})")

    os.makedirs(os.path.join(args.out, "point"), exist_ok=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"B": b, "N": n, "W": w, "L": l, "cases": args.cases}, f)

    with open(os.path.join(args.out, "point", "q.bin"), "wb") as f:
        f.write(pack([q], l))

    for c in range(args.cases):
        case = os.path.join(args.out, "cases", f"{c:06d}")
        os.makedirs(case, exist_ok=True)
        for name, seed in (("a", 1 + 2 * c), ("b", 2 + 2 * c)):
            vals = [
                (seed + 7 * i + 3 * j) % q
                for j in range(b)
                for i in range(n)
            ]
            with open(os.path.join(case, f"{name}.bin"), "wb") as f:
                f.write(pack(vals, l))


if __name__ == "__main__":
    main()
