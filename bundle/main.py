"""GENERATED from polymul/negacyclic-batched@1.0.0. Do not edit.

The bundle's command line.

    python main.py make   <dir> --point '{"N": 1024}' --seeds 0-7
    python main.py verify <dir>
    python main.py info

`make` writes the point, the cases and the expected results — `--results` names
which of them to work out, for a caller that already holds the rest. `verify` reads what
a solution left in out/ and writes a verdict for each case. `info` says what the
arguments are called and how big they are, so a runner need not read a README.

Nothing here is measured and nothing holds state between calls, so there is no
protocol to keep: the arguments are the whole contract. That is what lets a
bundle written in another language stand in for this one unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fherma import SPEC, Inputs, Outputs, Point, Tensor, Verdict, decode, encode
import derived
from generate import generate

try:
    from oracle import oracle
except ImportError:  # absent where the platform judges by a reference implementation
    oracle = None

try:
    from verify import verify
except ImportError:  # optional, and its absence is a rule of its own
    verify = None

#: The results compared when the bundle carries no verifier.
RESULTS = ("c",)

#: What this bundle is, for a reader that would rather not import it. Every
#: dimension is a name from the point or a number, so a caller holding the point
#: can work out the size of any file without opening it.
CONTRACT = {'spec': 'polymul/negacyclic-batched@1.0.0', 'point': [{'name': 'B', 'type': 'u32'}, {'name': 'N', 'type': 'u32'}, {'name': 'W', 'type': 'u32'}], 'derived': [{'name': 'L', 'type': 'u32', 'rule': 'W + 31 / 32'}, {'name': 'q', 'type': 'tensor<L x u32>', 'from': ['N', 'W']}], 'inputs': [{'name': 'a', 'file': 'a.bin', 'dims': ['B', 'N', 'L'], 'elem': 'u32', 'bytes_per_element': 4}, {'name': 'b', 'file': 'b.bin', 'dims': ['B', 'N', 'L'], 'elem': 'u32', 'bytes_per_element': 4}], 'results': [{'name': 'c', 'file': 'c.bin', 'dims': ['B', 'N', 'L'], 'elem': 'u32', 'bytes_per_element': 4}]}

LAYOUT = """The directory make and verify work in:

  <dir>/manifest.json          the point, and how many cases
  <dir>/cases/000000/*.bin     one file per argument       written by make
  <dir>/expected/000000/*.bin  one file per result         written by make
  <dir>/out/000000/*.bin       one file per result         written by the solution
  <dir>/verdicts.json          one verdict per case        written by verify

Raw, little-endian, row-major, no header. No shape is recorded anywhere: every
length follows from the point. `expected` sits beside `cases` rather than inside
it, so a runner can hand a solution the one and not the other."""


# ── the point ─────────────────────────────────────────────────────────────
#: Derived tensors, written to point/ for a reader that cannot run the getters.
POINT_TENSORS = [{'name': 'q', 'file': 'point/q.bin', 'dims': ['L'], 'elem': 'u32'}]


def resolve(free: dict) -> Point:
    """The point, with every derived parameter computed once.

    Free parameters come straight from the point; each derived one is handed the
    parameters it named and run in dependency order, so a getter always sees
    values already settled. The getters are deterministic, so a verifier calls
    this again rather than read anything back.
    """
    B = free["B"]
    N = free["N"]
    W = free["W"]
    L = derived.L(W)
    q = derived.q(N, W, L=L)
    return Point(B=B, N=N, W=W, L=L, q=q)


def _write_point(point_dir: Path, p: Point) -> None:
    """The derived tensors, for a solution that reads them at init in another
    language. A Python verifier ignores them and resolves the point afresh."""
    _write(point_dir / "q.bin", encode(p.q))


# ── the layout ──────────────────────────────────────────────────────────────
# One file per binding, named after it: raw, little-endian, row-major, no
# header. No shape is written down anywhere — every length follows from the
# point, and both sides work them out from the same signature. That is what
# keeps a thousand cases costing a thousand reads rather than a thousand parses.
def _write_inputs(case: Path, inp: Inputs) -> None:
    _write(case / "a.bin", encode(inp.a))
    _write(case / "b.bin", encode(inp.b))


def _write_outputs(case: Path, out: Outputs) -> None:
    _write(case / "c.bin", encode(out.c))


def _read_inputs(p: Point, case: Path) -> Inputs:
    return Inputs(
        a=decode(_read(case / "a.bin"), (p.B, p.N, p.L), "u32"),
        b=decode(_read(case / "b.bin"), (p.B, p.N, p.L), "u32"),
    )


def _read_outputs(p: Point, case: Path) -> Outputs:
    return Outputs(
        c=decode(_read(case / "c.bin"), (p.B, p.N, p.L), "u32"),
    )


def _write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def _read(path: Path) -> bytes:
    return path.read_bytes()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


# ── make ────────────────────────────────────────────────────────────────────
def make(root: Path, point: dict, seeds: list, results=None) -> None:
    """Every case of one point, and the right result of each.

    `expected` sits beside `cases` rather than inside it, so that a runner can
    hand a solution the one directory and not the other. The right result is
    then not hidden from it — it is absent.

    `results` says which of them to work out: `None` for all of them, or the
    seeds to do and no others. The result of a case depends on the point and
    the seed and nothing else, so a caller that already holds some of them —
    the platform keeps their digests — has no reason to pay for those again,
    and at large points the oracle costs more than the measurement it serves.
    """
    p = resolve(point)

    for index, seed in enumerate(seeds):
        name = f"{index:06d}"
        inp = generate(p, seed)
        _write_inputs(root / "cases" / name, inp)
        # No oracle: the expected output is the reference implementation's,
        # kept by the platform and compared by the runner. Nothing to write.
        if oracle is not None and (results is None or seed in results):
            _write_outputs(root / "expected" / name, oracle(p, seed, inp))

    # The derived tensors, once, beside the cases — a solution in another
    # language reads its modulus here at init.
    _write_point(root / "point", p)

    # Last, so that a run cut short leaves a directory that reads as unfinished
    # rather than as one with fewer cases than it was asked for.
    _write_json(root / "manifest.json",
                {"point": point, "derived": {"L": p.L}, "cases": len(seeds)})


# ── verify ──────────────────────────────────────────────────────────────────
def check(root: Path) -> None:
    """A verdict per case, including the cases that produced nothing.

    It exits 0 whatever the verdicts are: a failing case is a result, and a
    runner that treated it as an error could not tell it apart from a bundle
    that would not run.
    """
    manifest = json.loads((root / "manifest.json").read_text())
    p = resolve(manifest["point"])
    total = int(manifest["cases"])

    cases = []
    for index in range(total):
        name = f"{index:06d}"
        record = {"i": index}

        try:
            got = _read_outputs(p, root / "out" / name)
        except FileNotFoundError:
            cases.append({**record, "passed": False, "note": "nothing was written"})
            continue
        except ValueError as wrong:
            cases.append({**record, "passed": False, "note": str(wrong)})
            continue

        if oracle is None and not (root / "expected" / name).is_dir():
            # Judged by the platform against the reference's digest, not here:
            # neither passed nor failed, and said so rather than counted lost.
            note = "judged against the reference by the platform"
            cases.append({**record, "passed": None, "note": note})
            continue

        inp = _read_inputs(p, root / "cases" / name)
        exp = _read_outputs(p, root / "expected" / name)

        try:
            verdict = _verdict(p, inp, exp, got)
        except Exception as failure:
            cases.append({
                **record,
                "passed": False,
                "error": f"{type(failure).__name__}: {failure}",
            })
            continue

        cases.append({
            **record,
            "passed": bool(verdict.passed),
            "metrics": verdict.metrics,
        })

    _write_json(root / "verdicts.json", {"cases": cases})
    print(f"{sum(1 for case in cases if case['passed'])}/{total} passed", file=sys.stderr)


def _verdict(p: Point, inp: Inputs, exp: Outputs, got: Outputs) -> Verdict:
    """The author's rule where there is one, exact equality where there is not.

    A bundle may ship without a verifier, and one that ships with the stub
    unwritten is the same situation. Exact equality is the only rule this side
    can reach for unaided; anything with a tolerance has to be written down.
    """
    if verify is not None:
        try:
            return verify(p, inp, exp, got)
        except NotImplementedError:
            pass

    same = all(_equal(getattr(exp, name), getattr(got, name)) for name in RESULTS)
    return Verdict(passed=same, metrics={"rule": "exact"})


def _equal(want, have) -> bool:
    if isinstance(want, Tensor):
        return (
            isinstance(have, Tensor)
            and want.shape == have.shape
            and want.data == have.data
        )
    return want == have


# ── info ────────────────────────────────────────────────────────────────────
def info() -> None:
    """What this bundle is, as JSON, without importing it.

    A runner needs the argument names and their sizes to lay out a directory or
    to check one, and reading them out of a README is not something to write.
    """
    known = dict(CONTRACT)
    known["point_tensors"] = POINT_TENSORS
    # Whether a verifier is *written* cannot be known without calling it: the
    # scaffold's stub imports cleanly and raises. This says only that there is
    # a module with the function in it.
    known["verifier"] = verify is not None
    print(json.dumps(known, indent=2))


# ── the command line ────────────────────────────────────────────────────────
def _seeds(text: str) -> list:
    """`0-7`, or `0,3,5`, or a mix of the two."""
    seeds = []
    for piece in text.split(","):
        piece = piece.strip()
        if "-" in piece:
            low, _, high = piece.partition("-")
            seeds.extend(range(int(low), int(high) + 1))
        elif piece:
            seeds.append(int(piece))
    return seeds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="bundle",
        description=f"The testing bundle for {SPEC}.",
        epilog=LAYOUT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    maker = commands.add_parser(
        "make",
        help="write the cases and the expected results",
        description="Call the generator and the oracle at one point, once per seed.",
        epilog=LAYOUT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    maker.add_argument("dir", type=Path, help="the directory to fill")
    maker.add_argument("--point", required=True, help='the point as JSON: {"N": 1024}')
    maker.add_argument("--seeds", required=True, help="0-7, or 0,3,5, or a mix")
    maker.add_argument(
        "--results",
        default=None,
        help=(
            "which expected results to work out: every one by default, "
            "`none` for the cases alone, or the seeds to do — `3,7` or `0-4`"
        ),
    )

    checker = commands.add_parser(
        "verify",
        help="judge what a solution left in out/",
        description=(
            "One verdict per case, including the cases that produced nothing. "
            "Exits 0 whatever the verdicts are: a failing case is a result."
        ),
        epilog=LAYOUT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    checker.add_argument("dir", type=Path, help="a directory make has filled")

    commands.add_parser(
        "info",
        help="what this bundle is, as JSON",
        description=(
            "The arguments, their shapes and their element types, so a caller "
            "holding the point can size any file without opening it."
        ),
    )

    args = parser.parse_args(argv)
    if args.command == "make":
        wanted = None
        if args.results is not None:
            wanted = set() if args.results in ("none", "") else set(_seeds(args.results))
        make(args.dir, json.loads(args.point), _seeds(args.seeds), results=wanted)
    elif args.command == "verify":
        check(args.dir)
    else:
        info()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
