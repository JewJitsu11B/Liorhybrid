# custodes (Rust)

A command-line tool and libraries for proof-carrying verification: untrusted code proposes, the Lean
kernel decides, and release gates fail closed. Every command exits **0 accept, 1 reject, 2 error**,
so it drops into any CI system; anything but 0 should block a release. `--json` prints one JSON
object per command.

## Install

Prebuilt binaries (Linux, macOS, Windows) are attached to GitHub releases tagged `custodes-v*`, and
`pip install custodes` installs the same binary from a prebuilt wheel (no Rust compiler needed).
From source:

```sh
cargo install --git https://github.com/JewJitsu11B/custodes custodes-cli   # installs `custodes`
```

`cert validate` and `cert recheck` need nothing else. `cert check` and `gate` drive a custodes
checkout (a clone of https://github.com/JewJitsu11B/custodes) and need
[elan](https://github.com/leanprover/elan) and Python 3 with `sympy==1.14.0`; build the Lean
project once with `cd lean && lake exe cache get && lake build`.

## Commands

```text
custodes cert validate FILE   schema, exact encodings and sha256 (no Lean needed)
custodes cert recheck FILE    independent exact re-check in Rust (advisory, never a certification)
custodes cert check FILE      the Lean kernel checks it; prints the checked declaration and its axioms
custodes gate GN [ARGS...]    run release gate G1..G8, e.g. custodes gate G4 --target targets/custodes.toml
custodes example torus        SU(2) Wilson loops on the 3x3 torus, computed from the Lean data
```

The custodes checkout is found from `--root DIR`, `$CUSTODES_ROOT`, or by searching upwards from the
current directory.

## In CI (GitHub Actions)

```yaml
- name: Install custodes
  run: cargo install --locked --git https://github.com/JewJitsu11B/custodes custodes-cli
- name: Validate certificates
  run: for f in certs/*.json; do custodes --json cert validate "$f"; done
- name: Kernel-check certificates           # needs elan and the custodes Lean project built
  run: for f in certs/*.json; do custodes --root path/to/custodes --json cert check "$f"; done
```

A shell loop stops at the first failure only with `set -e` (the GitHub default for `bash`).

## Libraries

| crate | role | trusted? |
|---|---|---|
| `custodes-core` | exact ℚ and ℚ(i), matrices, groups, SU(n), nerves, cocycles, holonomy | no: proposes |
| `custodes-cert` | the `custodes.cert/1` format; byte-identical canonical JSON and sha256 to the Python producer | no: structure only |
| `custodes-check` | `Candidate<T>` → `Certified<T>`; only `LeanKernel` can mint `Certified`, enforced by the type system | the Lean kernel decides |
| `custodes-cli` | the `custodes` binary | driver |

```rust
use custodes_check::{Candidate, Checker, LeanKernel, Unitary};
let checked = LeanKernel::new("path/to/custodes").check(Candidate(Unitary(matrix)))?;
println!("{} {:?}", checked.receipt().lean_decl, checked.receipt().axioms);
```

`LiftingProblem` states the general shape: given `p: B → C` and `h: A → C`, search for `f` with
`p ∘ f = h` or for an obstruction. Search results are `Candidate`s; both outcomes must be certified
before use, and an `Unknown` search proves nothing.

## What it does not do

* It does not decide whether a certified statement is the one you meant. A person reads the
  statement; gate G4 pins it once reviewed, so later changes force fresh review.
* `LeanKernel` currently renders certificates through the custodes Python emitter
  (`python3 -m custodes_cert.run`) before the kernel checks them. The renderer is a driver, not a
  judge; porting it to Rust will remove the Python dependency without changing the API.
* `ExactRecheck` covers `QI.unitary` so far; other specs report `Unsupported` (exit 2).

## Tests

```sh
cargo test -- --nocapture   # prints PASS=n FAIL=m; includes planted failures that must be caught
```

The tests read the Python example certificates and the Lean sources of this repository, check
byte-compatibility of the certificate format, recompute the torus Wilson loops (6/5, 6/5, −14/25 for
g₁; 6/5, 6/5, 2 for g₂), and check that tampered or non-canonical inputs are refused.

## Licence

PolyForm Noncommercial 1.0.0: free for noncommercial research use; commercial use is not licensed
(terms to be determined). See [`../LICENSE.md`](../LICENSE.md). The crates are not on crates.io yet
(`publish = false`).
