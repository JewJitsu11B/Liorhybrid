# Z3: third independent decision procedure

`tools/independent/z3_certs.py` decides three kinds of claim with Z3 (z3-solver 5.5.0.0) over exact
rationals. It decides the CLAIM itself, never re-checks a witness, and shares no code with
`python/custodes_cert` or `rust/`: certificates are read as JSON only.

## What is decided, and how

| family | claim | Z3 query (unsat = claim holds) | witness read? |
|---|---|---|---|
| `Q.unique_solve` | `A x = b` and every `y` with `A y = b` equals `x` | `Or(A x != b, exists y: A y = b and y != x)`, QF_LRA | no (`B` ignored) |
| `Q.posdef` | Mathlib `PosDef`: `A` symmetric and `x^T A x > 0` for all `x != 0` | `Or(not symmetric, exists x != 0: x^T A x <= 0)`, QF_NRA (nlsat, complete) | no (`L`, `dv` ignored) |
| `QI.posdef` | `A` Hermitian and `z* A z > 0` for all `z != 0` | as above with `z = u + i v`, `Re(conj(z_i) A_ij z_j)` expanded algebraically over `(u, v)` | no |
| Farkas (Marginal.lean) | `not exists q >= 0: margMat q = p` | `exists q >= 0: M q = p`, QF_LRA | no (`y` never looked up) |
| `Q.mod_conditional`, `Q.mod_contrast` (F4) | the stated verdict (accept / reject / abstain) is the one the data force, for one stratum against `tau` or for the contrast of two strata | two QF_LRA queries over nonnegative real responses, admissible (agreeing with the data, nonexpansive along every finite distance): one at or below `tau` (`g1 x <= g2 x + tau` for the contrast), one at or above; accept = first unsat, reject = second unsat, abstain = both sat; metric and consistency checked exactly first | no (`L`, `U` never read; a bound corruption is the kernel's and `check_kan_bounds.py`'s to catch) |

Posdef has a second exact procedure in the same run: Sylvester's criterion (every leading principal
minor of the symmetric matrix, or of the 2n x 2n real form `[[R, -I], [I, R]]` of the Hermitian one,
is > 0) by Fraction elimination written in this file. If nlsat and Sylvester disagree the run is an
internal error (exit 2).

Farkas systems come from `lean/Custodes/Algebra/Marginal.lean`: every `theorem ... : checkFarkas
(margMat k c ctx) p y = true` is parsed (`checkGlobal` theorems too, which must be sat), the matrix
is rebuilt from `margMat`'s definition (row `4*context + outcome`, column = assignment bits), and the
parse is guarded so a theorem that fails to parse is an error, not a silent skip. The 200 seeded
trials of `python/check_marginal.py` (whose feasibility verdicts rest on a floating-point LP) are
regenerated from that script's recipe, pinned by text, and decided exactly: every acyclic trial must
glue (sat; the model is re-checked with Fractions), and the claim "the cyclic cover has non-gluing
families" is decided (137 of 200 are infeasible).

## Inputs

- `python/examples/*.json`, `python/custodes_cert/selftest_certs/*.json` (in-scope families only)
- the certificates G5 generates in memory (`targets/custodes.toml` `[certs] generate`), obtained by a
  subprocess that prints them as JSON
- `lean/Custodes/Algebra/Marginal.lean`, `python/check_marginal.py`

Hash (`sha256`) integrity is G5's job and is not checked here.

## Refusals

Any other family (`Q.inverse`, `Q.det`, `Q.nullity`, `Q.singular`, `QI.unitary`, `QI.spin`,
`Fin.monoid`, unknown) is refused with `out_of_scope: spec_id ... is not a Z3 family`. A JSON float
anywhere is refused with `float_in_certificate`. A refusal of a certificate passed with `--cert` is a
FAIL (exit 1).

## Planted faults

`fixtures/z3/faults.toml` lists 18 faults that corrupt the claim (wrong solution, non-unique
solution, indefinite, semidefinite, non-symmetric, non-Hermitian, a feasible system claimed
infeasible, an infeasible one claimed feasible, a planted `Marginal.lean` copy, G5's own fixtures);
every out-of-scope certificate in `python/examples` is added as a refusal fault (8 more). Each must
be caught.

## Running

```bash
~/.venvs/custodes/bin/python tools/independent/z3_certs.py [--result FILE] [--verbose]
~/.venvs/custodes/bin/python tools/independent/z3_certs.py --cert FILE [--cert FILE ...]
```

One worker thread per family (at most 3), each with its own `z3.Context`; contexts are never shared.
The GIL must be off after `import z3` (checked at start, exit 2 otherwise, and again at the end). Prints a final
`PASS=n FAIL=m`. Exit 0 only if every genuine claim is confirmed and every fault is caught.
