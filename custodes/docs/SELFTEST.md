# The Custodiet Scientiam self-test

One command checks that an installed copy of Custodiet Scientiam works, and shows exactly what it catches and
what it does not:

```
pip install custodiet-scientiam
custodiet selftest
```

(`custodiet --selftest` does the same thing.) It takes about 300 seconds (12 threads, Lean included) and writes a report,
`custodiet-selftest-report.md`, in the folder it was run from. The report starts with one sentence that says
whether everything worked.

The first half of this page explains the idea in plain English. The second half is the exact protocol.

---

## Part 1: the idea, in plain English

### What the tool is for

Custodiet Scientiam checks mathematical results. A result comes in a small file called a **certificate**.
The certificate states a claim ("this matrix has determinant 4", "these two matrices are inverses of each
other") together with the evidence for it. The tool's job is to accept certificates whose claim is true
and refuse everything else.

A checker like this can fail in two ways:

- **It lets a wrong answer through.** This is the dangerous one. People trust the result because a checker
  said yes.
- **It raises a false alarm.** It refuses something that was correct. Annoying, and if it happens often,
  people stop listening.

The self-test measures both.

### How the test works: a taste test with planted mistakes

Think of a teacher who wants to know whether a new grader can be trusted. The teacher takes 53 answer sheets known to be perfect. Then the teacher makes many copies and plants one mistake in each copy:
a wrong number here, a smudged digit there, a missing line, a page stapled in the wrong order. The grader
gets all of them, mixed together, without being told which is which.

A good grader passes the 53 perfect sheets and fails every sheet with a planted mistake. Any sheet it gets
wrong shows exactly where the grader is weak.

The self-test does exactly this. The 53 perfect sheets are 53 correct certificates that ship inside the package (group **A**). The planted mistakes are 3,585 damaged copies (group **B**). Comparing how the
tool treats A and B is why this is called an **A/B test**.

### The kinds of planted mistakes

| kind | everyday version | example |
|---|---|---|
| integrity | someone changed a number and did not cover their tracks | a 4 became a 5, and the file's seal no longer matches |
| numeric | a number is wrong, and the seal was redone so it looks official | the determinant says 5 instead of 4 |
| type | the right kind of thing is replaced by the wrong kind | a number replaced by "nothing" or by "true" |
| encoding | the number is written in a sloppy or impossible way | "2/4" instead of "1/2", or "1/0" |
| shape | rows or columns missing, extra, or uneven | a 3 by 3 table with only 2 rows |
| schema | the paperwork is wrong | an unknown kind of claim, or a missing seal |
| semantic | everything looks tidy, but the claim is different | two rows of a matrix swapped; the two players' payoff tables of a game swapped |

### The seal is not a lock

Every certificate carries a **fingerprint** (a sha256 hash): a short code computed from its contents. If
someone edits the file and forgets to update the fingerprint, the tool notices at once. But the recipe for
the fingerprint is public, so a careful cheater simply recomputes it. The fingerprint protects against
accidents, not against cheating.

That is why almost every planted mistake in the test **also gets a fresh, valid fingerprint**. The tool
cannot rely on the seal. It has to actually read the certificate.

### Three layers of checking

The tool checks a certificate in up to three layers. Each one is a deeper look.

1. **validate: is the form right?** Like checking that a tax return has every box filled, in ink, with
   numbers that are numbers. It reads every entry, checks it is written exactly and correctly, checks that
   every table has the right size, and that nothing is missing or extra. It does **not** check the
   arithmetic. This layer is always available.
2. **recheck: a quick second opinion.** A small, independent calculator redoes the arithmetic for the kinds
   of claims it knows (only one kind so far). It is advisory: it can raise a flag but never gives the final
   approval.
3. **check: the real proof check.** The claim is handed to the **Lean** proof checker, a program that
   accepts only what it can prove step by step. This is the layer that catches a wrong number in a tidy
   certificate. It needs a copy of the project's source with Lean set up, so a plain `pip install` does not
   have it. The self-test uses it automatically when it is there and says plainly when it is not.

### What "pass" means

The self-test knows what each layer is **supposed** to do, and checks that it does:

- The 53 correct certificates must be accepted.
- Anything with the wrong **form** must be refused by `validate`.
- Anything with the wrong **mathematics** must be refused by `check`, when `check` is available.

If all of that holds, the report says **SELFTEST PASS**. If anything does not, it says **SELFTEST FAIL**
and lists, for each problem, **where** it happened (which layer, which certificate, which planted mistake)
and **why** (the tool's own explanation).

### A few "mistakes" that are not really mistakes

Some planted changes happen to leave a true statement. Swap a matrix with its inverse and they are still
inverses of each other. Swap two rows of a "rotation" matrix and it is still a rotation. Swap the two
players' payoff tables of a symmetric game and it is the same game. The test knows
these cases and expects the tool to accept them; refusing them would be a false alarm. The report lists
them at the end with the reason each one is still true.

### Reading the report

- **Bottom line**: one sentence, pass or fail.
- **Where and why things went wrong**: empty when everything worked.
- **Install checks**: the command runs, the pieces are installed, and whether the Lean layer ran.
- **False accepts and false rejects, per layer**: the two failure counts from above, layer by layer.
- **Caught, by family**: how many of each kind of planted mistake each layer caught.

After a run with only `pip install`, the report says that some certificates with wrong numbers
passed `validate`. That is expected: those can only be caught by the Lean layer, and the report says how to
turn it on.

---

**Which Python.** The self-test first says which Python it is running on. On a standard build or on
3.13t it recommends 3.14t (the free-threaded build, which runs exact arithmetic on several cores) and, in
an interactive terminal, offers to set one up. It never changes the current environment; `custodiet pyenv`
does the same on its own.

## Part 2: the protocol, precisely

### Command

```
custodiet [--root DIR] selftest [--out DIR] [--jobs N] [--kernel | --no-kernel] [--quiet]
custodiet --selftest [same options]
python -m custodes_cert.selftest [--exe PATH] [same options]
```

`custodiet selftest` runs `python -m custodes_cert.selftest` with the Python the command was installed
into, and passes `--exe` (itself) and `--root` along.

| option | meaning |
|---|---|
| `--out DIR` | where the report goes (default: current directory) |
| `--jobs N` | parallel checks (default: min(12, number of CPUs)) |
| `--kernel` | require the Lean layer; exit 2 if it is unavailable |
| `--no-kernel` | skip the Lean layer |
| `--root DIR` | the checkout for the Lean layer (default: `$CUSTODES_ROOT`, else searched upwards from the current directory) |
| `--quiet` | print only the bottom line |

Pip cannot run code during an install, so "on install" means running it right after:
`pip install custodiet-scientiam && custodiet selftest`.

### Steps

1. **Install checks.** `custodiet --help` runs and identifies itself; the `custodes` alias is installed;
   `custodes_cert` imports; every bundled certificate is present; whether python-flint is installed
   (informational).
2. **Kernel detection.** The Lean layer runs when a checkout is found whose `lean/` project has been built
   (`lean/.lake/build` exists) and `lake` is available. Otherwise it is skipped and the reason is recorded.
3. **A side.** The 53 certificates in `custodes_cert/selftest_certs/`, one per spec id except `Q.det`
   (twice, one pivoted). Matrices and algebra (copies of `python/examples/`): `Q.det`, `Q.inverse`,
   `Q.unique_solve`, `Q.posdef`, `Q.nullity`, `Q.singular`, `QI.unitary`, `QI.posdef`, `QI.spin`,
   `Fin.monoid`. Linear programs (F1): `Q.lp_optimal`, `Q.lp_infeasible`, `Q.lp_unbounded`. Finite games
   (F2): `Q.game_pure_nash`, `Q.game_no_pure_nash`, `Q.game_mixed_nash`, `Q.game_eps_nash`,
   `Q.game_dominated`, `Q.game_undominated`, `Q.game_pareto_efficient`, `Q.game_pareto_dominated`,
   `Q.game_zero_sum_value`, `Q.game_correlated`, `Q.game_not_correlated`, `Q.game_interval_accept`,
   `Q.game_interval_reject`, `Q.game_interval_abstain`; evolutionary stability and potentials: `Q.game_ess`,
   `Q.game_not_ess`, `Q.game_potential`, `Q.game_no_potential`. Smallest contradictory sets of constraints:
   `Q.lp_iis`. Coalitions: `Q.coop_core_member`, `Q.coop_core_empty`. Moderation: `Q.mod_conditional`,
   `Q.mod_contrast`. Voting: `Q.vote_condorcet_winner`, `Q.vote_no_condorcet`, `Q.vote_plurality`,
   `Q.vote_copeland`, `Q.vote_borda`, `Q.vote_manipulable`, `Q.vote_not_manipulable`. Probabilities from
   marginals: `Q.marg_upper`, `Q.marg_lower`, `Q.marg_verdict`, `Q.marg_nonidentified`, `Q.marg_no_joint`.
   Boolean refutations: `B.sat_unsat`, `B.arrow_base`. Imaging: `Q.img_stack`, `Q.img_grid`.
4. **B side.** For each A certificate, deterministic corruptions in seven families:
   - *integrity*: one value +1, sha256 left stale.
   - *numeric*: first and last entry of each data field +1; a nonzero entry negated; a nonzero entry halved.
   - *type*: an entry replaced by a JSON number, the float string "0.5", null, true, a nested list.
   - *encoding*: "2/4", "-0", "+1", "1/0", "01", " 1", "1/-2".
   - *shape*: last row or column dropped, a row added, one row shortened, emptied, transposed; vectors
     shortened, lengthened, emptied.
   - *schema*: schema "custodes.cert/2", field changed, unknown spec_id, a required data key removed, an
     extra data key added, the sha256 key removed.
   - *semantic*: two rows swapped, two data fields swapped, spec_id relabelled to a related spec; for games,
     the two players' payoff tables swapped and the payoff matrix transposed.

   Every B except *integrity* and the missing-sha256 case has its sha256 recomputed with the public rule
   `sha256(canonical({schema, spec_id, field, data}))`.
5. **Layers.** Each certificate is run through `custodiet --json cert validate`, `cert recheck`, and (when
   available) `cert check`. Exit 0 is accept; 1 or 2 is refuse.
6. **Ground truth.** A certificate *should be accepted* if it is an A certificate or a B corruption that
   still states a true, well-formed claim (the list `STILL_TRUE` in `selftest.py`, 135 entries, each with
   the reason it stays true: for example matrix and inverse swapped, rows of a singular or unitary matrix
   swapped, the payoff tables of a symmetric game swapped). Everything else *should be refused*.
7. **Design expectations, per layer.**
   - `validate` must accept every should-accept certificate and refuse every *integrity*, *type*,
     *encoding*, *shape* (except transposed) and *schema* corruption. It is not expected to catch wrong
     numbers in a well-formed certificate.
   - `recheck` is advisory. It must never contradict an A certificate; otherwise its verdicts are reported,
     not judged. It reports "no verdict" for spec ids it does not cover.
   - `check` must accept every should-accept certificate and refuse every should-refuse one.
8. **Outcome.** Any result that differs from the design expectation is a *problem*, recorded with layer,
   certificate, corruption, expected, got, and the tool's message. Exit 0 if there are no problems, 1 if
   there are, 2 on a setup error.

### What `validate` checks (since 0.1.3)

After the envelope (schema `custodes.cert/1`, field in Q/QI/Fin/B, no further key, no floats anywhere, sha256 matches),
`validate` checks the data against its spec:

- the spec id is known and its field matches;
- exactly the required data keys are present (only `Q.det` has an optional key, `swaps`);
- every scalar is a canonical exact rational (`"p"` or `"p/q"`, lowest terms, q > 1) or Gaussian rational
  pair;
- every matrix and vector has the shape the spec demands, matrices are nonempty and never ragged;
- structural side conditions: `L` unit lower triangular (`Q.det`, `Q.posdef`, `QI.posdef`), `U` upper
  triangular (`Q.det`), swaps `[i, j]` with `0 <= i < j < n`, `k + r = n` (`Q.nullity`), `x` nonzero
  (`Q.singular`), monoid table entries and identity in range (`Fin.monoid`).

`recheck` and `check` both run `validate` first, so these checks apply to every layer.

### Output files

- `custodiet-selftest-report.md`: the human report.
- `custodiet-selftest-results.json`: every verdict for every certificate, the install checks, the list of
  problems, and a summary.

### Reference run

On a Linux machine with the Lean project built, the main branch with F1 and F2 runs 3,638 certificates through all three layers in about 300 seconds with 12 jobs: 0 of 3,450 wrong certificates through, 0 false alarms on 188 correct ones. These numbers are kept current by `tools/doc_stats.py`, which the runner's `docstats` step runs after every self-test.
