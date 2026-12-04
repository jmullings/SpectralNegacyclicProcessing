# polymul/negacyclic-batched@1.0.0

B independent negacyclic products in one call

## What to write

Two functions, in `generate.py` and `oracle.py`, and a getter per derived parameter in `derived.py`. Their shapes are fixed for every kernel in the catalogue; the types
in `fherma.py` were derived from this specification's signature, so there is
nothing to declare.

```python
generate(p: Point, seed: int)                            -> Inputs
oracle  (p: Point, seed: int, inp: Inputs)               -> Outputs
verify  (p: Point, inp: Inputs, exp: Outputs, got: Outputs) -> Verdict   # optional
```

## Derived parameters

| parameter | as data | how |
| --- | --- | --- |
| `L` | `u32` | `= W + 31 / 32` — folded, already written |
| `q` | `tensor<L x u32>` | from (N, W) — a getter to fill |

Write `q` in `derived.py`. Each runs once per point, before the generator and the oracle, and its value must follow from its arguments alone — the same at every runner.


## Inputs

| argument | as data |
| --- | --- |
| `%a` | `tensor<B x N x L x u32>` |
| `%b` | `tensor<B x N x L x u32>` |

## Results

| result | as data |
| --- | --- |
| `%c` | `tensor<B x N x L x u32>` |

Where the signature hides a value, it is cleartext here: the generator and the
oracle work before encryption and after decryption.

## What the bundle already does

`main.py` was generated too, and it is how a runner calls the three functions.

```
python main.py make   <dir> --point '{…}' --seeds 0-7
python main.py verify <dir>
python main.py info
python main.py --help
```

`make` fills the directory: `manifest.json` with the point, `cases/000000/` with
one file per argument, `expected/000000/` with the results. `verify` reads what a
solution left in `out/` and writes `verdicts.json`, one verdict per case.

No shape is written down anywhere. Every length follows from the point, so a
solution in another language reads a case with two opens and no parsing. `info`
prints the argument names and their dimensions, which is where that information
lives instead.

Without a verifier the rule is exact equality. Write one when the result is not
unique, or when a tolerance is the point.

## Then

```
fherma testing inspect
fherma testing run generator --point '{…}' --twice
fherma testing submit
```
