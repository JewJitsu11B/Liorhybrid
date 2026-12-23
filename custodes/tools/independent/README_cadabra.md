# Independent tensor-identity check with Cadabra

`tools/independent/cadabra_tensors.py` re-derives with Cadabra (2.4.5, Ubuntu package `cadabra2`) the tensor
identities that the Lean algebra files state, claim by claim, and requires five planted faults to be caught.

## Pieces

| file | runs in | role |
|---|---|---|
| `tools/independent/cadabra_tensors.py` | 3.14t venv | reads matrices and stated values from the Lean files as text, writes each claim as Cadabra input, sends all of them as one JSON request to the worker, compares; never imports Cadabra |
| `tools/independent/cadabra/run.sh` | bash | runs the worker with the system `python3.12` under `env -i` and `python -I`: no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV, user site or venv PATH entry can reach it; sympy (needed by `evaluate`) from the folder `build_env.sh` makes from the hashed lock `requirements-py312.txt` |
| `tools/independent/cadabra/cadabra_worker.py` | python3.12 + cadabra2 | one fresh Cadabra scope per claim; declares the properties and applies the algorithms the request names (both from a fixed allow-list); reads nothing from the repo |
| `tools/independent/fixtures/cadabra/*.json` | data | planted faults: `{id, claim, replace: [old, new], count, describe}`, a text edit of one claim's Cadabra input; `count` is the exact number of replacements, so a fault that no longer applies is reported as not caught instead of passing silently |

## Run

```bash
sudo apt-get install -y cadabra2 libgmpxx4ldbl     # once (needs sudo); tools/setup_env.sh then runs cadabra/build_env.sh
~/.venvs/custodes/bin/python tools/independent/cadabra_tensors.py --result /tmp/cadabra.json
```

Output: one `PASS`/`FAIL` line per claim (with every file:line that states it) and per planted fault, then
`PASS=n FAIL=m`; exit 0 iff `FAIL=0`. `--result FILE` writes the tool step result JSON of
`docs/plans/ALL_GREEN_PLAN.md`: `"tool": "cadabra"`, `"interpreter": "cadabra"`, the dpkg version of the
package that owns the imported `cadabra2` module (`2.4.5.4-0ubuntu1`), scope files = the five Lean files and
the two worker scripts with sha256, family `tensor_identities`, items = the 23 claim ids.
Measured (2026-12-15): 23 claims and 5 faults, PASS=28 FAIL=0, 1.4 s wall, peak RSS 61 MB (two worker
processes, one for the claims and one for the faults). `--no-faults` skips the faults.

Two Cadabra traps this design avoids, both silent: two index sets in one scope must have different `name=`
(else both take the first set's values), and `evaluate` does not expand `KroneckerDelta` or `EpsilonTensor`
(delta, epsilon and the metric are given as component rules). A fresh scope per claim keeps one claim's
index sets out of the next.

## Claims

Symbolic: abstract indices, `substitute`, `eliminate_kronecker`, `rename_dummies`, `canonicalise`,
`sort_product`, `collect_terms` must reduce (left - right) to 0. Components: `evaluate` with the entries read
from the Lean text as exact rationals in Q(i); every component of (left - right) must be 0.

| id | source | how |
|---|---|---|
| `killing_closed_gl2`, `killing_closed_gl3` | `Killing.lean` `kill_closed_two`, `kill_closed_three`, `def adMat` | symbolic, indices over 0..n-1; tr(adMat X adMat Y) with the coefficients read from the statement |
| `kron_ptrace2`, `kron_ptrace1` | `Kronecker.lean` `ptrace2_kronecker`, `ptrace1_kronecker` | symbolic, general index range |
| `kron_ptrace2_vecJ`, `kron_ptrace1_vecJ`, `kron_mulvec_vecJ`, `kron_closure` | `Kronecker.lean` `ptrace2_vecJ`, `ptrace1_vecJ`, `kronecker_mulVec_vecJ`, `closure_kronecker` | symbolic; conjugate entries are a separate tensor |
| `pauli_product` | `Pauli.lean` `σx_sq` .. `σz_σx` | components: sigma_a sigma_b = delta_ab 1 + i eps_abc sigma_c |
| `quat_product` | `Pauli.lean` `e1_sq` .. `e3_e1` | components, e_a = (-i) sigma_a as defined there |
| `cl3_clifford_relation` | `Cl3.lean` `gen_sq`, `gen_anticomm`, `bladeM` | symbolic, from the Pauli product rule and eps antisymmetry |
| `cl3_pseudoscalar_sq` | `Cl3.lean` `pseudoscalar_sq`, `bladeM` (blade 7 = σx σy σz) | components |
| `pauli_killing`, `gm_killing` | `Killing.lean` `pauli_killing`, `gm_killing` | components through adMat (not through the closed form); stated values read from the statement |
| `gm_trace_pairs` | `Killing.lean` `gm_trace_pairs` | components, Gell-Mann matrices with lambda_8' = diag(1, 1, -2) |
| `pauli_expand` | `Lorentz.lean` `pauli_expand` | components, X with symbolic entries |
| `det_herm`, `det_carrier` | `Lorentz.lean` `det_herm`, `Pauli.lean` `det_carrier` | components, x and Z symbolic; det of 2x2 as 1/2 eps eps M M |
| `congr_herm` | `Lorentz.lean` `congr_herm`, `lorentzOf` | components, M, M-dagger and x symbolic |
| `lorentz_boost_cert`, `lorentz_rotZ_cert`, `lorentz_rotY_cert` | `Lorentz.lean` `boost_cert`, `rotZ_cert`, `rotY_cert`, `checkSpin` | Lambda = 1/2 tr(sigma'_m M sigma'_n M-dagger), det M = 1, Lambda^T eta Lambda = eta, det Lambda = 1, M herm(x) M-dagger = herm(Lambda x) |
| `lorentz_boost_wrong` | `Lorentz.lean` `boost_wrong` | the theorem states a mismatch: the Lambda residual must be nonzero |

Not checked here: Lambda_00 > 0 (an order condition, not an identity); `pauli_hermitian` (needs complex
conjugation of a symbol); octonions, Hodge and Betti numbers (not tensor identities); Wilson loops and gauge
covariance (already `cadabra/confirm_nonabelian.py`). The repo states no epsilon identities of its own, so
none are invented here.

## Planted faults (measured)

| fixture | edit | Cadabra then says |
|---|---|---|
| `pauli_product_wrong_sign.json` | `- I E^{a b c}` to `+ I E^{a b c}` | 12 nonzero components (+-2, +-2i) |
| `cl3_epsilon_symmetric.json` | eps declared `Symmetric` instead of `AntiSymmetric` | residual `2I E^{a b c} S^{c}_{r t}` |
| `kron_mulvec_index_order.json` | (A ⊗ B)(i,j)(k,l) = A_ik B_lj | residual `A_{i k} B_{l j} J_{k l} - A_{i k} B_{j l} J_{k l}` |
| `killing_gl2_dropped_term.json` | the `- 2 tr X tr Y` term dropped | residual `-2 X^{i}_{i} Y^{j}_{j}` |
| `pauli_sigma_y_entry.json` | sigma_y (0,1) = +i | nonzero components, e.g. sigma_y sigma_y = -1 on the diagonal |

`tests/test_cadabra_step.py` runs the whole step (and requires the five faults caught), then runs it on a copy
of the Lean files with sigma_y corrupted in `Pauli.lean` itself and requires exit 1, with `pauli_product`,
`quat_product`, `pauli_killing` and `det_herm` failing and the claims that do not use sigma_y still passing.

## Independence, and its limit

Cadabra shares no code with Lean, Mathlib or the repo's Python: it builds its own expression trees, index
canonicalisation and component evaluation (via sympy in its own python3.12). The matrices and
stated values are read from the Lean text as it is now, so a changed entry or coefficient is checked, not
assumed. The limit: the translation of each Lean definition (adMat, ptrace, vecJ, herm, lorentzOf, the
Kronecker product) into index notation is written by hand in `cadabra_tensors.py`, next to the Lean line it
transcribes; Cadabra checks the identity for that transcription. The Clifford relation is derived from the
Pauli product rule, which is itself checked in components (`pauli_product`).
