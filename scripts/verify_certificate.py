#!/usr/bin/env python3
"""Independently verify a negacyclic-swi-certificate-v1 file.

Checks, using only the certificate itself:
  1. schema / provenance_standard identity
  2. RFC-6962 Merkle root recomputed from leaf hashes
  3. every inclusion proof walks to the claimed root
  4. SHA-256 prev_block_sha256 chain links blocks in order
  5. chain_head_sha256 == final block hash
  6. certificate_id embeds the chain head prefix
  7. summary invariants agree with the blocks they summarise
  8. each published leaf hash is re-derived from its block's canonical JSON

Scope note: check 8 proves leaf(i) = SHA256(0x00 || canonical_json(block_i)),
so the Merkle tree is anchored to the block contents. The per-block
`block_hash_sha256` values (check 4) are NOT re-derived here — the producer
uses an internal canonicalisation that is not reproducible from the JSON
alone. Checks 4-6 therefore prove the chain is internally consistent and
correctly referenced by the certificate_id; they do not prove each link was
computed from its block. Re-running the producer is what establishes that.

Usage:  python3 scripts/verify_certificate.py certificates/<file>.json [...]
Exit:   0 all checks pass, 1 otherwise.
"""
import hashlib
import json
import sys

SCHEMA = "negacyclic-swi-certificate-v1"
STANDARD = "SHA256-HashChain+RFC-6962-Merkle-Tree"


def _h(b):
    return hashlib.sha256(b).digest()


def verify(path):
    d = json.load(open(path))
    s, mt = d["summary"], d["rfc6962_merkle_tree"]
    blocks = d["audit_trail_blocks"]
    fails = []

    def chk(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    print(path)
    chk("schema", d.get("schema") == SCHEMA, d.get("schema", "missing"))
    chk("provenance_standard", d.get("provenance_standard") == STANDARD)

    # 2. Merkle root from the published leaves, RFC-6962 §2.1 node = 0x01||L||R
    leaves = [bytes.fromhex(p["leaf_hash_sha256"]) for p in mt["inclusion_proofs"]]
    lvl = leaves[:]
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            nxt.append(_h(b"\x01" + lvl[i] + lvl[i + 1]) if i + 1 < len(lvl) else lvl[i])
        lvl = nxt
    chk("merkle root recomputed", lvl[0].hex() == mt["merkle_root"], lvl[0].hex()[:16] + "…")
    chk("root == summary", mt["merkle_root"] == s["rfc6962_merkle_root"])

    # 3. inclusion proofs
    bad = []
    for p in mt["inclusion_proofs"]:
        node = bytes.fromhex(p["leaf_hash_sha256"])
        for step in p["audit_path"]:
            sib = bytes.fromhex(step["hash"])
            node = _h(b"\x01" + (sib + node if step["side"] == "left" else node + sib))
        if node.hex() != mt["merkle_root"]:
            bad.append(p["block_id"])
    chk(f"{len(mt['inclusion_proofs'])} inclusion proofs", not bad, f"bad blocks {bad}" if bad else "")

    # 4. hash chain
    broken = [b["block_id"] for i, b in enumerate(blocks) if i and b["prev_block_sha256"] != blocks[i - 1]["block_hash_sha256"]]
    chk(f"{len(blocks)}-block hash chain", not broken, f"broken at {broken}" if broken else "")

    # 5/6. head
    chk("chain_head == final block", s["chain_head_sha256"] == blocks[-1]["block_hash_sha256"])
    chk("certificate_id embeds head", s["certificate_id"].split("-")[-1].upper() == s["chain_head_sha256"][:8].upper(), s["certificate_id"])

    # 7. summary invariants
    won = sum(1 for b in blocks if b["swi_won"])
    chk("block count", s["total_proven_blocks"] == len(blocks), f"{s['total_proven_blocks']} vs {len(blocks)}")
    chk("all_blocks_won matches", s["all_blocks_won_vs_baseline"] == (won == len(blocks)), f"{won}/{len(blocks)} won")
    chk("gates match", s["all_validation_gates_passed"] == all(b["exact_or_numerical_passed"] for b in blocks))
    chk("max_speedup matches", abs(s["max_speedup_vs_baseline"] - max(b["speedup_vs_baseline"] for b in blocks)) < 1e-9, f"{s['max_speedup_vs_baseline']}")

    # 8. re-derive each leaf from its block's canonical JSON (RFC-6962 §2.1 leaf prefix 0x00)
    by_id = {b["block_id"]: b for b in blocks}
    wrong = []
    for p in mt["inclusion_proofs"]:
        blk = by_id.get(p["block_id"])
        canon = json.dumps(blk, sort_keys=True, separators=(",", ":")).encode()
        if _h(b"\x00" + canon).hex() != p["leaf_hash_sha256"]:
            wrong.append(p["block_id"])
    chk("leaves re-derived from blocks", not wrong, f"mismatch {wrong}" if wrong else "")

    print(f"  -> {'VALID' if not fails else 'INVALID: ' + ', '.join(fails)}\n")
    return not fails


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(0 if all([verify(p) for p in sys.argv[1:]]) else 1)
