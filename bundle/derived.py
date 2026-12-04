"""The derived parameters: each computed once, before generate and oracle.

A getter per parameter the signature marks derived. `L` folds from the
signature; `q` is the rule the specification states — the largest prime below
2**W that is 1 mod 2N, which is what makes a length-N negacyclic transform
exist over it. Both are deterministic and depend on the point alone, so the
generator, the oracle and every runner agree on the ring.
"""
from fherma import Tensor, ntt_prime, pack, pack_one


def L(W) -> int:
    """L: u32 = W + 31 / 32

    Folded from the signature — leave it as is.
    """
    return ((W + 31) // 32)


def q(N, W, *, L) -> "Tensor":
    """q: tensor<L x u32>, from (N, W).

    The largest prime below 2**W with q = 1 (mod 2N). `ntt_prime` searches the
    residues that already satisfy the congruence, so only primality is left to
    test. The result is packed as one coefficient of L little-endian u32 limbs.
    """
    return pack_one(ntt_prime(N, W), L, "u32")
