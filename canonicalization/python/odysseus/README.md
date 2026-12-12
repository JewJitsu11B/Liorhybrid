# Odysseus battery: extended tools

Environment: `python3 -m venv --system-site-packages xv && . xv/bin/activate && pip install -r requirements.txt`
(`passagemath-standard` provides SageMath; `cadabra2` ships a wheel.)

| Tool | What it checks here | Command |
|---|---|---|
| Hypothesis | property tests of the reversion lemma (blade lemma on random non-orthogonal vectors, boost invariance, decay-branch scalar closure) | `python3 -m pytest -q test_reversion_core.py` |
| Z3 | satisfiability: no Hermitian H with H^2 = -1; decay-branch purity sat/unsat per arm; U(2) compact vs U(1,1) noncompact; blade norms positive iff all generator squares +1 | `python3 -I check_odysseus.py` |
| python-flint / Arb | certified ball enclosures: cosh^2-sinh^2=1, boost unbounded, e2 rev(e2) = -1, purity formula | same |
| SageMath | independent Clifford algebra: reversion norm signs of Cl(3,0) and Cl(1,2); B rev(B) over QQ[c,s] | same |
| Cadabra | index symmetry: symmetric pairing kills antisymmetric part; reversion symmetry of vectors and bivectors | same |
| Pint | dimensional homogeneity: H/tau_E and S/hbar dimensionless; H/hbar and exp of a dimensioned quantity rejected | same |
| CrossHair | contracts in `reversion_core.py` (`rev_sign`, `blade_norm`, `signature_counts`, `reversion_positive`) | `crosshair check --analysis_kind=PEP316 reversion_core.<fn>` |
| Mutmut | mutation testing of `reversion_core.py` against the Hypothesis suite | `mutmut run` (config in `setup.cfg`) |

Static and runtime typing: `mypy --python-executable <venv python> --strict --follow-imports=silent
[--ignore-missing-imports for check_odysseus.py] <file>`; `pyright --pythonpath <venv python> <file>`.
`reversion_core.py` has no decorators (Mutmut skips decorated functions); beartype and jaxtyping
are applied to all of it by `jaxtyping.install_import_hook` in the tests.

Mutation survivors (12 of 124) are equivalent mutants: `//` to `/` in a parity test (`rev_sign`),
`range(4)` to `range(5)` and `>`/`<` to `>=`/`<=` over norms that are always +-1 (`signature_counts`),
and `dtype=None` where float promotes to complex anyway (`vec`, `boost`, `units_*`).
