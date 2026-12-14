# Mutation testing (mutmut 3.10.0)

Mutants are mutmut 3.10's operators applied to the whole module (module-level code included), generated
by mutmut's own engine and run on a scratch copy of this directory, never in the repository. A mutant is killed
when the script prints a FAIL line, exits nonzero, or no longer prints `PASS n / FAIL 0`. Survivors were read one
by one and classed as equivalent, label/printing only, or a real gap; every real gap was fixed by
strengthening the check, and the fix was re-tested against the surviving mutants.

## Fast check scripts
All mutants were run. The vacuous checks found were fixed in su3_closure, check_games, linalg_check,
partial_check, check_category, clash_split, clifford_exact, clifford_fermion, bloch_check and oy_check; every
script now exits 1 on any FAIL. The fixed checks killed the surviving mutants re-tested against them.

## Slow check scripts (seeded random samples where marked, seed 20261212)

| script | mutants run | score before fixes |
|---|---|---|
| semigroup/continuous_check.py | 658 of 896 (sample) | 80.7% |
| semigroup/binary_check.py | 588 of 588 | 78.1% |
| su3/colour_check.py | 582 of 777 (sample) | 88.3% |
| physlean/physlean_check.py | 822 of 1134 (sample) | 85.8% |
| semigroup/gen_certificates.py | 1129 of 1523 (sample) | 80.9% |
| su3/inertia_check.py | 821 of 821 | 81.9% |
| trilemma_test.py | 851 of 851 | 75.4% |

Fixed: binary_check (Table 2, Proposition 5.6, all four regimes, the 4,185,097 count, the Prop 5.5(a) word),
inertia_check (Prop 7.5 normalisation, Prop 3.13(b) null boundary, Remark 3.14 parametrisation), trilemma_test,
physlean_check and colour_check (positive and negative controls), continuous_check (Model II against an
independent formula). Open: gen_certificates.verify() has no negative control (the certificates are checked by
the Lean kernel); 144 gen_certificates mutants only change generated Lean files and were not compiled.

## falsify/z3
Rerun under beartype with bytecode disabled, on the sources after the earlier fixes (negative-control self-test in
zcommon, pinned check counts, failing missing witnesses, corrupted-witness controls). All mutants of zcommon (1501,
judged by nlemma_z3 and oy_z3), nlemma_z3 (817) and oy_z3 (796); samples of helly_z3 (60), games_z3 (40) and appc_z3
(40), seed 20261213. 3254 run; 464 survive. Of these, 296 are label-only, 162 are equivalent and 6 exposed three real
gaps, now fixed:
- nlemma_z3, Proposition 2.13 R2_j. The refutation could be made vacuous: a ForAll body of None becomes
  ForAll(x, False), and `!= j` → `== j` still gives a true statement. A non-vacuity condition is now folded into
  the existing check: the quantifier and its body, the n − 1 remaining constraints, and that they are satisfiable
  without sat_j and unsatisfiable with it.
- helly_z3, Example 2.17. The interval endpoints were not pinned: `<=` → `<` and 3/5 → 4/5 survived. The Z3 and
  Python encodings must now agree at the endpoints j + 1 ± 3/5, and the endpoints must be closed.
- appc_z3, the tensor bound. `(1, 2)` → `(2, 2)` dropped the |X| = 1 cases, and the PASS pin did not see it
  because duplicate cases keep the count. The exact case set (60 cases) is now checked; PASS 214 → 215.

All six mutants fail on the fixed sources, and output is otherwise unchanged. The equivalent classes are:
- negative or positive controls replaced by another instance of the same polarity;
- z3 timeouts and the case-insensitive "timeout" parameter name;
- branches reached only after a FAIL;
- `range(0, n)` → `range(n)`;
- the ring orientation `i + 1` → `i - 1` and `x + v` → `x - v` (mod 2) in Proposition 2.13;
- bounds that only grow, such as `m * mp > 6` → `> 7`;
- `//` → `/` on an exact multiple;
- extra empty combinations;
- `if __name__ == "__main__"` under the harness, which calls main() itself; a plain run prints no PASS line.

## falsify/pint
All mutants were run, under beartype, with bytecode disabled. lightcone_pint: 4672 mutants, 530 survive;
flows_pint: 2861 mutants, 287 survive. Every survivor is label-only (check messages: lightcone 404, flows 121)
or equivalent (negative-control values or dimensions replaced by other values that are still wrong, and
equivalent unit spellings). The hardening also corrected the proton rest-energy constant
(93827208816/100000 keV); the paper does not state this value.

## falsify/cadabra
Bytecode disabled; all mutants of cdbcommon, cadabra_exterior and cadabra_clifford, and a 60-mutant sample of
cadabra_epsilon (seed 20261213). The baseline run left 31 of 75 (cdbcommon), 140 of 937 (exterior), 186 of 1166
(clifford) and 13 of 60 (epsilon) alive. Real gaps fixed:
- unexercised bookkeeping and exit status; now covered by a harness self-test and child-process exit tests;
- negative controls (Def. 7.1, Gamma, Klein, Plücker, det-2) that did not bite; they now check exact residuals;
- unpinned ranges and case counts; the PASS totals and the loop case counts are now pinned;
- `and` conjunctions, now split into separate checks;
- the Hodge pair loop, which a mutant could empty;
- an EpsilonTensor property that masked the explicit eps rules.

On the final sources: cdbcommon 76 of 410, exterior 111 of 1180, clifford 113 of 1284 and epsilon 3 of 60
survive. Every one is label-only (177) or equivalent (126). The equivalent classes are:
- Cadabra option arguments that `components()` ignores;
- sympy shape spellings;
- comparisons whose equality case cannot occur;
- fallbacks reached only after a FAIL;
- ranges that add no subsets;
- equally valid instances;
- unused names;
- child-process options.

PASS counts: exterior 340, clifford 194, epsilon 183.

## falsify/crosshair
Mutants of helpers.py (633), nl_contracts.py (1104) and nl_controls.py (242), judged first by the concrete runs of
`nl_contracts.main()` and `nl_controls.main()`, then by CrossHair itself (`run_crosshair.analyse`, same flags and
time limits) on the survivors in `c_*`, `n_*` and contract-used `spec_*` functions: a seeded sample of 185 of 248
before hardening, all 18 after.

Real gaps found and fixed:
- helpers.py: a type-guard `and`→`or` made every guard vacuous; `load_defs` could run extra assignments, lose
  its missing-name error, or load from the wrong module. Now checked (wrong-signature rejection, LookupError,
  pinned namespace keys, `__module__`).
- nl_contracts.py: 178 mutants in `spec_*` functions were never executed concretely, and CrossHair does not
  finish several posts (it survived 24 of 26 sampled `spec_oy_successors` mutants). `main()` now evaluates every
  `pre`/`post` line of every contract on 6,603 inputs (exhaustive where small, else seeded), with a pinned count
  and digest, plus hand-computed values for every `spec_*`. The Proposition 8.3 payoffs are now pinned to
  Definition 8.2 and Table 4. Conjunctions split into separate facts.
- nl_controls.py: the `n_ring_even` body could change while the control stayed false; each control's body is
  now compared with the true statement on the contract's inputs, and its failure count is pinned.
- run_crosshair.py: `smoke()` checked only the return code; it now requires the exact PASS line and empty stderr.

Final survivors (fresh mutation run on the hardened sources): helpers 60/633, nl_contracts 234, nl_controls 42.
None is a gap: they are message-only, killed by `run_crosshair.py`'s side-effect or smoke checks, or equivalent:
`sys.path` index, type aliases used only in annotations (mypy rejects these), UTF-8 mode, diagnostics on the
failure path, Python 3.13 AST defaults, failure-only counters, test inputs whose fact still holds, symmetries
(b ↦ −b, ring orientation, −υ ≡ υ mod 2), bound slack (mask widths, ranges), unreachable code, and inputs outside
a contract's precondition. All 18 symbolic candidates after hardening survive CrossHair and are in these classes.

PASS counts: nl_contracts 137, nl_controls 27, run_crosshair 28 (19 contracts, 5 controls, 4 harness checks).

## Stale bytecode
The mutation harnesses that import a mutant through importlib under beartype (falsify/z3, falsify/cadabra and
falsify/pint) wrote `.pyc` files. A mutant of the same size written within the same second as the previous one
then reused the previous mutant's bytecode. This gives false survivors and false kills. Those three sets were
rerun with bytecode disabled (`PYTHONDONTWRITEBYTECODE=1`, or `sys.dont_write_bytecode`), and the numbers above
are from those reruns. The fast- and slow-script tables were produced by a harness that compiles the mutated
source and executes it in memory, so they are not affected.

## Not yet done
Full-spectrum testing (every mutant of every script) is planned on larger hardware.
