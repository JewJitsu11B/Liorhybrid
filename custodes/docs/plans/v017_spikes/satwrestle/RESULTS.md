# SAT solver contest for F3b (2026-12-16)

Question: which SAT tooling should produce the unsatisfiability proofs for the Arrow certificates, judged by
what the owned Lean RUP checker (`../Rup.lean`) has to digest. Outcome: the decisive winner is the DRAT route
through drat-trim, 10 to 33% smaller than CaDiCaL's own LRAT on every instance. CaDiCaL and Kissat feeding
drat-trim are a dead heat (identical cores; under 0.1% apart, in both directions), so the solver choice stays
with the owner's pick: CaDiCaL 3.1.1 plus drat-trim, pinned in `tools/sat/pins.toml`.

## Contestants

All built from upstream source; each clone checked against the commit of its tag before building.

| Contestant | Source | Proof route |
| --- | --- | --- |
| CaDiCaL 3.1.1, own LRAT | `arminbiere/cadical` rel-3.1.1, `601d873c` | `--lrat=true --binary=false` |
| CaDiCaL 3.1.1 + drat-trim | as above, plus `marijnheule/drat-trim` `2e3b2dc0` | DRAT, converted and trimmed by `drat-trim -L` |
| Kissat 4.0.5 + drat-trim | `arminbiere/kissat` rel-4.0.5, `33c079a7`, plus drat-trim | DRAT, converted and trimmed by `drat-trim -L` |

Instances: the Arrow CNF from `../arrow_cnf.py` (Tang and Lin 2009, citation unvalidated) for 2 and 3 voters,
3 alternatives, IIA written over all agreeing pairs ("all") and chained ("chain"). Five seeds each: 60 bouts.
Control: with IIA dropped, both solvers answer SATISFIABLE (exit 10).

## Scoring

`lrat_score.py` is an independent LRAT checker sharing no code with any solver. It re-checks every addition
by unit propagation over its hints, flags RAT steps, requires the empty clause, and trims the proof to the
steps the empty clause depends on. Sabotage check before the run: the scorer accepts a real CaDiCaL proof and
rejects (a) the same proof with one hint removed ("no conflict") and (b) the proof against a satisfiable CNF.

Result: all 60 proofs are valid RUP; no RAT step anywhere; every seed gave the same proof size (the instances
are solved almost at once, so the seed has nothing to change).

| Instance | Clauses | CaDiCaL LRAT core | CaDiCaL + drat-trim core | Kissat + drat-trim core | Widest clause |
| --- | ---: | --- | --- | --- | ---: |
| 2 voters, chain | 320 | 57 steps, 337 hints | 4 steps, 234 hints | 4 steps, 233 hints | 54 |
| 2 voters, all | 992 | 57 steps, 338 hints | 4 steps, 231 hints | 4 steps, 231 hints | 54 |
| 3 voters, chain | 1,845 | 490 steps, 2,988 hints | 6 steps, 2,013 hints | 6 steps, 2,013 hints | 486 |
| 3 voters, all | 17,445 | 490 steps, 3,022 hints | 6 steps, 2,018 hints | 6 steps, 2,018 hints | 486 |

Solve time: under 0.06 s for every bout.

## Tie-breaker round (`tiebreak.sh`)

The first round left the two drat-trim routes level, so a second round added harder instances with 4
alternatives and a finer cost: literal visits, the total length of every hint clause the checker reads (a
closer proxy for kernel work than the hint count). 105 bouts, 5 seeds each; all valid RUP, no RAT step.

| Instance | Clauses | CaDiCaL LRAT | CaDiCaL + drat-trim | Kissat + drat-trim |
| --- | ---: | --- | --- | --- |
| 2 voters, 3 alts, chain | 320 | 57 steps, 776 visits | 4 steps, 675 visits | 4 steps, 674 visits |
| 2 voters, 3 alts, all | 992 | 57 steps, 778 visits | 4 steps, 671 visits | 4 steps, 670 visits |
| 3 voters, 3 alts, chain | 1,845 | 490 steps, 7,780 visits | 6 steps, 6,974 visits | 6 steps, 6,974 visits |
| 3 voters, 3 alts, all | 17,445 | 490 steps, 7,868 visits | 6 steps, 7,003 visits | 6 steps, 7,003 visits |
| 2 voters, 4 alts, chain | 22,418 | 1,731 steps, 24,587 visits | 4 steps, 21,284 visits | 4 steps, 21,299 visits |
| 2 voters, 4 alts, all | 509,762 | 1,731 steps, 25,179 visits | 4 steps, 21,668 visits | 4 steps, 21,667 visits |
| 3 voters, 4 alts, chain | 518,307 | 62,212 steps, 984,830 visits | 6 steps, 880,755 visits | 6 steps, 880,755 visits |

Every solve plus trim took under 0.5 s. The seeds changed nothing. The two drat-trim routes produce the same
core because drat-trim, not the solver, shapes it: each proof derives one wide clause and then the empty
clause. The widest clause grows with the instance (54, 486, 1,728, 62,208 literals), which is the kernel's
real cost driver.

## Referee: the Lean kernel

`lrat_to_lean.py` writes the full CNF and the trimmed proof as a module checked by
`theorem cnf_unsat : Unsat cnf := check_sound cnf proof (by decide +kernel)`; `referee.sh` compiles it under
an 8 GB memory cap.

| Instance | All three contestants |
| --- | --- |
| 2 voters, chain | pass, about 10 s, 1.15 to 1.23 GB peak, axioms `propext, Classical.choice, Quot.sound` |
| 2 voters, all | pass, about 9 to 10 s, 1.64 to 1.69 GB peak, same three axioms |
| 3 voters, chain | fail. Default `maxHeartbeats` (200000) runs out while elaborating the literal lists. With the limit lifted: two runs killed by the 8 GB cap after 781 s (OOM), the third stopped by hand |
| 3 voters, all | fail as above with the default limit; the rematch was stopped by hand |

## Conclusions

- The two-voter Arrow base case is in reach of the prototype checker as it stands: under 10 s in the kernel,
  standard axioms only. The k = 10 stress probe (1,024 steps, did not finish) overstated the cost; real proofs
  of this CNF are short.
- The three-voter instance is out of reach of the prototype: its proof has few steps but clauses 486 literals
  wide, and the list-based lookup and `contains` cost blow up. That is work item 3 of the plan (indexed
  database, `Nat`-encoded literals, chunked proofs), now measured on the real target instead of a synthetic one.
- drat-trim's trimmed proofs beat CaDiCaL's own LRAT on every instance: 30% fewer hints and 13% fewer literal
  visits on the base case, 10 to 33% on the larger ones. That is the decisive result.
- CaDiCaL and Kissat in front of drat-trim cannot be separated: same core on all 7 instances, visits within
  0.1% and split either way. Pinned: CaDiCaL 3.1.1 (DRAT) plus drat-trim `2e3b2dc0`. Kissat 4.0.5 is an
  equivalent second producer and is not pinned.
- Lifting `maxHeartbeats` was needed only for the 3-voter files; whether a generated certificate may set it is
  a G2 policy question to settle before the Arrow certificate ships.
