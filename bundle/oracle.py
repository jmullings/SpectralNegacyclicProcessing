"""The oracle: the right answer, in cleartext.

The product of two polynomials in Z_q[X]/(X**N + 1) — negacyclic, so a term that
would land at degree N or above wraps round with its sign flipped, because X**N
is -1 in this ring. The coefficients are exact integers reduced modulo q. A
batch is B of those products, independent of one another.

At the sizes this kernel is measured on, N is large, and a schoolbook or a
big-integer convolution would take far longer than the answer is worth. The
modulus is 1 mod 2N by construction, so a negacyclic number-theoretic transform
exists over it: three transforms and a pointwise product, in N log N rather than
N squared. The transform is developed against a schoolbook reference at small N
in the test suite, so it can be trusted at large N where the reference cannot
run. It is the one in the single-product specification, unchanged — the batched
answers were checked against that specification's own settled results before
this was used for anything.

Two things are arranged around it. The ring's tables — the roots of unity, the
powers of psi, the twiddles — depend on (N, q) and on nothing else, so they are
built once for the batch rather than once per product. And the products are
independent, so they are worked out in parallel: one process per core, each
handed one pair as bytes and returning its answer as bytes. The arithmetic is
the same arithmetic in either case, and the answers are reassembled in index
order, so the result does not depend on how many cores the machine had.
"""
import array
import os
from multiprocessing import Pool

from fherma import Inputs, Outputs, Point, Tensor, encode, unpack_one

#: The `array` code for a `u32`, in the width this platform agrees on.
CODE = "I" if array.array("I").itemsize == 4 else "L"

#: What a worker is told once, rather than with every pair it is handed.
_WORK = None


def oracle(p: Point, seed: int, inp: Inputs) -> Outputs:
    q = unpack_one(p.q)
    size = p.N * p.L * 4
    a, b = memoryview(encode(inp.a)), memoryview(encode(inp.b))

    def tasks():
        # A generator, so only the pairs in flight are held as bytes: the whole
        # batch at once would be the inputs a second time over.
        for j in range(p.B):
            at = slice(j * size, (j + 1) * size)
            yield j, bytes(a[at]), bytes(b[at])

    workers = min(p.B, os.cpu_count() or 1)
    if workers > 1:
        with Pool(workers, _enter, (q, p.N, p.L)) as pool:
            answers = list(pool.imap_unordered(_answer, tasks(), chunksize=1))
    else:
        _enter(q, p.N, p.L)
        answers = [_answer(one) for one in tasks()]

    words = array.array(CODE)
    for _, raw in sorted(answers):
        words.frombytes(raw)
    return Outputs(c=Tensor((p.B, p.N, p.L), words, "u32"))


def _enter(q: int, n: int, limbs: int) -> None:
    """A worker's one-time setup: the ring, and the shape of a coefficient."""
    global _WORK
    _WORK = (q, n, limbs, _ring(q, n))


def _answer(task):
    """One pair, bytes in and bytes out, with its place in the batch."""
    index, raw_a, raw_b = task
    q, n, limbs, ring = _WORK
    size = limbs * 4
    a = [int.from_bytes(raw_a[i * size : (i + 1) * size], "little") for i in range(n)]
    b = [int.from_bytes(raw_b[i * size : (i + 1) * size], "little") for i in range(n)]
    c = _product(a, b, q, ring)
    return index, b"".join(value.to_bytes(size, "little") for value in c)


def _ring(q: int, n: int) -> dict:
    """Everything that depends on the ring and not on the operands.

    psi is a primitive 2N-th root of unity; the powers of psi and of its inverse
    turn a negacyclic product into a cyclic one; the twiddle tables are for the
    forward and inverse transforms of length N. All of it is the same for every
    product in a batch, and at B = 128 building it per product would be most of
    a minute spent on tables that are already there.
    """
    psi = _root_of_unity(q, n)
    psi_inv = pow(psi, q - 2, q)
    omega = psi * psi % q                                # a primitive N-th root

    pw = [1] * n
    iw = [1] * n
    for i in range(1, n):
        pw[i] = pw[i - 1] * psi % q
        iw[i] = iw[i - 1] * psi_inv % q

    return {
        "pw": pw,
        "iw": iw,
        "n_inv": pow(n, q - 2, q),
        "forward": _twiddles(n, q, omega),
        "inverse": _twiddles(n, q, pow(omega, q - 2, q)),
    }


def _product(a: list, b: list, q: int, ring: dict) -> list:
    """One negacyclic product, given the ring's tables."""
    n = len(a)
    pw, iw, n_inv = ring["pw"], ring["iw"], ring["n_inv"]
    forward, inverse = ring["forward"], ring["inverse"]

    fa = _ntt([a[i] * pw[i] % q for i in range(n)], q, forward)
    fb = _ntt([b[i] * pw[i] % q for i in range(n)], q, forward)
    fc = [fa[i] * fb[i] % q for i in range(n)]
    c = _ntt(fc, q, inverse)
    return [(c[i] * n_inv % q) * iw[i] % q for i in range(n)]


# ── the transform ─────────────────────────────────────────────────────────────
def _bit_reverse(a: list) -> None:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def _twiddles(n: int, q: int, root: int) -> list:
    """One table of twiddle factors per stage, so the butterflies only index."""
    tables = []
    length = 2
    while length <= n:
        half = length >> 1
        step = pow(root, n // length, q)
        table = [1] * half
        for k in range(1, half):
            table[k] = table[k - 1] * step % q
        tables.append(table)
        length <<= 1
    return tables


def _ntt(a: list, q: int, tables: list) -> list:
    """In-place iterative Cooley–Tukey, natural order in, natural order out."""
    n = len(a)
    _bit_reverse(a)
    length = 2
    stage = 0
    while length <= n:
        half = length >> 1
        table = tables[stage]
        for start in range(0, n, length):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * table[k] % q
                a[start + k] = (u + v) % q
                a[start + k + half] = (u - v) % q
        length <<= 1
        stage += 1
    return a


def _root_of_unity(q: int, n: int) -> int:
    """A primitive 2N-th root of unity mod q: psi with psi**N = -1.

    q is 1 mod 2N, so a quadratic non-residue raised to (q-1)/(2N) has order
    exactly 2N. Deterministic — the first non-residue is taken — so the oracle
    and any solution agree on the transform, not only on the ring.
    """
    exponent = (q - 1) // (2 * n)
    g = 2
    while True:
        if pow(g, (q - 1) // 2, q) == q - 1:            # a quadratic non-residue
            psi = pow(g, exponent, q)
            if pow(psi, n, q) == q - 1:
                return psi
        g += 1
