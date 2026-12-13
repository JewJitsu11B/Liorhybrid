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
zcommon, nlemma_z3 and oy_z3: all mutants; helly_z3 60, appc_z3 40, games_z3 40 (seed 20261213).
1399 run; 360 survived; re-run under beartype 290 survived. After the fixes (negative-control self-test in
zcommon, pinned check counts, failing missing witnesses, corrupted-witness controls) 236 of the 290 are killed;
the other 54 are 28 label/string mutants and 26 equivalent mutants.

## Not yet done
Full-spectrum testing (every mutant of every script) is planned on larger hardware.
