# Liorhybrid

## Standard checks

Seven tools are standard for all math code and software code in this repository:

| Tool | Function |
|---|---|
| mypy | static type checker |
| pyright | second static type checker, stricter inference |
| beartype | runtime type checking of annotations |
| jaxtyping | runtime tensor shape and dtype checking |
| SymPy | exact symbolic verification |
| Lean 4 + Mathlib | machine-checked proofs |
| PhysLean | Lean physics library (built as a dependency of `canonicalization/lean`) |

Run them with one command before committing any change to math or software code:

```
python scripts/check.py            # all checks
python scripts/check.py math       # types, SymPy suite, Lean source scan + build
python scripts/check.py software   # types, pytest under beartype + jaxtyping, SymPy suite
```

- Type checks (mypy, pyright) run on the Python files changed relative to `origin/main`,
  plus uncommitted and untracked files. `--all-files` checks the whole repository. New and
  changed code must pass both with zero errors.
- Runtime checks run the tests that import a changed package, with every function in that
  package wrapped by jaxtyping and beartype (`--jaxtyping-packages=<pkg>,beartype.beartype`).
  Use jaxtyping annotations (`Float[Tensor, "batch dim"]`) on tensor-valued functions.
- SymPy: every `canonicalization/python/check_*.py` and `media/self_attention/checks/check_*.py` and `media/exceptional_chain/checks/check_*.py` must exit 0. A new derivation or identity
  gets an exact SymPy check in the same style (labelled checks, non-zero exit on failure).
- Lean: `lake build CalChecks` in `canonicalization/lean` must succeed with no `sorry` warning.
  CalChecks must contain no `sorry`, `admit`, `native_decide` or `axiom` declarations; the
  scan ignores comments. `lean4/ProofHierarchy.lean` is not built and is only reported (WARN).
- `--no-lean` skips the Lean build when iterating quickly; the source scan still runs.

The environment setup script installs all seven (pyright through pip, Lean through elan,
Mathlib through `lake exe cache get`, PhysLean through `lake build`).
