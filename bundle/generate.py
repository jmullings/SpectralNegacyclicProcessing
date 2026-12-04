"""The generator: where test data comes from.

It receives the point and a seed and returns values. It never opens a file — the
runner serialises what it returns — so there is no byte order to get wrong.

A case at a batched point is two tensors of more than a gigabyte each, which
rules out drawing coefficients one at a time: at thirty-two bytes a hash the
stream alone would run for hours. So the stream's bytes are the tensor. `Blocks`
yields a megabyte a call, the limbs of a coefficient are exactly its bytes with
the low end first, and what is left to do is mask each coefficient down to the
W bits the point asked for and replace the few that land at or above q.

`a` is drawn to completion, redraws included, before `b` is started. That is
what makes the order of the stream written down rather than incidental: the same
point and seed give the same two tensors, byte for byte, anywhere.
"""
import array

from fherma import Blocks, Inputs, Point, Tensor, unpack_one

#: The `array` code for a `u32`, in the width this platform agrees on.
CODE = "I" if array.array("I").itemsize == 4 else "L"


def generate(p: Point, seed: int) -> Inputs:
    q = unpack_one(p.q)
    stream = Blocks(seed)
    return Inputs(a=_operand(p, q, stream), b=_operand(p, q, stream))


def _operand(p: Point, q: int, stream: Blocks) -> Tensor:
    """B polynomials of N coefficients, each coefficient uniform on [0, q)."""
    size = p.L * 4                                  # bytes in one coefficient
    count = p.B * p.N
    mask = (1 << ((p.W - 1) % 32 + 1)) - 1          # bits the top limb keeps

    words = array.array(CODE)
    words.frombytes(stream.bytes(count * size))

    # Every coefficient is now below 2**W. The top limb is the only one that
    # could be carrying bits the point did not ask for, and it is reached by a
    # stride rather than a loop over all of them.
    words[p.L - 1 :: p.L] = array.array(
        CODE, [word & mask for word in words[p.L - 1 :: p.L]]
    )

    # 2**W - q is a few million against a modulus of hundreds of bits, so this
    # finds nothing — about one coefficient in 2**1723 at the largest point. It
    # is here because "finds nothing in practice" is not a property: a
    # coefficient at or above q is outside the ring, and a solution reducing it
    # one way while the oracle reduced it another would be a disagreement
    # neither of them is wrong about.
    #
    # Two passes, so that sixteen million exact comparisons are not needed to
    # establish that none of them matters. A value at or above q must have a
    # top limb at or above q's top limb, so the first pass is sound for any q —
    # it cannot miss one — and it reads a strided slice rather than every byte.
    # What it finds, a handful a tensor, is then compared exactly.
    head = q >> (32 * (p.L - 1))
    view = memoryview(words).cast("B")
    for index, word in enumerate(words[p.L - 1 :: p.L]):
        if word < head:
            continue
        if int.from_bytes(view[index * size : (index + 1) * size], "little") >= q:
            _redraw(words, index, p, q, stream, mask)

    return Tensor((p.B, p.N, p.L), words, "u32")


def _redraw(words, index: int, p: Point, q: int, stream: Blocks, mask: int) -> None:
    """A fresh coefficient for one position, from where the stream now stands.

    Positions are redrawn in increasing order of index, and the bytes come from
    the same stream the tensor came from, continuing past it. Both are needed
    for the draw to be reproducible.
    """
    while True:
        fresh = array.array(CODE)
        fresh.frombytes(stream.bytes(p.L * 4))
        fresh[p.L - 1] &= mask
        if int.from_bytes(memoryview(fresh).cast("B"), "little") < q:
            words[index * p.L : (index + 1) * p.L] = fresh
            return
