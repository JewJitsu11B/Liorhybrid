# Custodiet Scientiam

*Quis custodiet ipsos custodes?* A verification control plane for machine-checked science.

Adversarial release assurance, policy enforcement, multi-route verification and bounded inference.
*Custodiet scientiam*: it will guard knowledge. Formerly named custodes; that name survives in internal
identifiers (the `custodes/` folder in Liorhybrid, the `custodes-*` crates, `import custodes_cert`,
`CUSTODES_ROOT`), and `custodes` still works as a command alias. Brand notes: [`docs/brand/BRAND.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/brand/BRAND.md).

A verification stack and SOP for proof-carrying scientific computation.
Python computes, a Lean kernel certifies, and every gate in the pipeline is tested against planted
violations.

*How these documents are written. The field manual, the novelty review and this page were compiled by an AI assistant (Claude, Anthropic) at the author's direction, from the project's code, run records and earlier editions. The prose is not the evidence: proofs are re-checked by Lean's kernel and an independent checker, computations are re-run by the gates, and quoted counts come from run records, signed ones for the release runs, which govern wherever the text disagrees with them.*

Status: Phase 0 (gates) and Phase 1 (exact certificates; the algebras of the target) in place, plus two
certificate families merged for v0.1.6: F1 linear programs (optimum, infeasibility, unboundedness, each with a
witness) and F2 finite games (14 claim kinds, from Nash equilibria to interval games that abstain). G3
replays the library and every certificate in the target's certificate folders, with their closures, in Lean's
`leanchecker` and the independent kernel nanoda, side by side, and only with binaries whose sha256 matches the pins
for the toolchain; a warm run takes signed certificates of earlier replays instead.
v0.1.8 (released 17 December 2026) hardens the trust chain without adding a family: signed tool certificates,
run reports, receipts and declaration certificates; owner-signed challenge statements that G4 compares with the
proofs; a sandbox for builds and producers; and an attack catalog of 31 entries, every one refused for its
named reason.
v0.1.9 (released 24 December 2026) adds an independent Rust re-check for every one of the 52 claim specs, a check at
publication, and new content: how a sign is read, when a signal can carry information, how faithfully an image is
converted, and seven ideas of legal procedure with their exact counterparts. Its signed release run passed before it
was published: 32 of 32 deciding steps, 32 of 32 cataloged attacks refused, and none of 3,450 wrong certificates let
through by the self-test. G3 took its verdict in that run from signed certificates of earlier kernel runs; a cold
release run is planned for v0.2.
Plan: [`docs/PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/PLAN.md). Reports: [`docs/P0_REPORT.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/P0_REPORT.md), [`docs/P1_REPORT.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/P1_REPORT.md).

```
source ~/.venvs/custodes/bin/activate   # the full environment (Python 3.14t); see "Full environment" below
python3 custodes/run_gates.py      # G0 first, then each target's declared gates (G1–G7), then G8 on any tool run certificates
(cd custodes/python && python3 -m custodes_cert.run examples/det.json)   # one certificate → ACCEPT/REJECT/ERROR
```

The nine gates (details in [`docs/PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/PLAN.md)):

| Gate | Name |
|---|---|
| G0 | Meta-gate (the gates on the gates) |
| G1 | Forbidden-token scan |
| G2 | Axiom audit |
| G3 | Independent replay |
| G4 | Statement registry |
| G5 | Certificate acceptance and corruption suite |
| G6 | Python checks |
| G7 | Reproducibility pins |
| G8 | Tool scope (each tool run checked exactly what it claims) |

## Install and first run

The commands below run as written, in this order, in a Linux or macOS shell (on Windows, in WSL). Steps 1 to 4
need no clone and no Lean; step 5 needs a network connection, once.

**1. Install** into a fresh virtual environment (the `custodiet` command and the `custodes_cert` Python package):

```
python3 -m venv ~/.venvs/custodiet
. ~/.venvs/custodiet/bin/activate
pip install custodiet-scientiam
```

**2. Check the install** with the self-test (without Lean it checks the form layers only; see below):

```
custodiet selftest
```

**3. Make a workspace and run it.** A workspace is a folder that `custodiet run` and `custodiet gui` use as they
would a clone: `custodiet.toml`, `steps.toml` (the checks a pip install can run) and `targets/`, which holds the
certificates to check (two examples to start with). `custodiet run` reads TOML, so it needs Python 3.11 or newer.

```
custodiet workspace init ~/custodiet-work
cd ~/custodiet-work
custodiet run --ci
```

Until Lean is set up, the two Lean steps (`kernel`, `selftest_kernel`) are SKIP with the line `set up with:
custodiet setup lean`, and the run exits 3: passed with skips. A skipped step is never a passed step.

**4. The desktop window** (optional; needs Tk), from inside the workspace:

```
custodiet gui
```

In a Python without Tk it prints one line naming what to install (Debian and Ubuntu: `sudo apt-get install
python3-tk`) and exits 2.

**5. Set up Lean, online once:**

```
custodiet setup lean
custodiet setup status
```

`setup lean` installs elan, the pinned Lean toolchain (v4.35.0) and the Mathlib build cache, and builds the
Custodes library, all into `~/.cache/custodiet/lean` (or `$CUSTODIET_LEAN_HOME`). The Lean sources come from this
version's release archive on GitHub (`--source` takes a clone or an archive instead), and every file is checked
against the sha256 manifest shipped in the package before anything is built. The build of the whole library takes
a while; `setup status` exits 0 once it is ready. elan's installer is a shell script, so this step runs on Linux
and macOS (on Windows, in WSL).

**6. Run the Lean steps and the full self-test:**

```
custodiet run --ci
custodiet selftest --kernel
```

The workspace's Lean steps now run (exit 0 when every step passes), and `custodiet cert check FILE` uses the same
Lean. `custodiet selftest --kernel` exits 2, naming exactly what is missing, when the Lean is not ready.

Optional: `pip install "custodiet-scientiam[fast]"` also installs python-flint, for faster exact linear algebra.
Wheels are prebuilt for Linux (x86_64, aarch64) and Windows (x64), so no Rust compiler is needed.
macOS is not prebuilt yet: there pip builds from source, which needs a Rust toolchain, and the program's step decisions
are not compared on this platform before a release (they are for each prebuilt wheel). For an unreleased commit, build from source
(needs a Rust toolchain): `pip install "git+https://github.com/JewJitsu11B/custodiet-scientiam"`. Rust users can
instead run `cargo install --git https://github.com/JewJitsu11B/custodiet-scientiam custodes-cli`.

### Checking an install: the self-test

```
custodiet selftest          # or: custodiet --selftest
```

Run this right after installing (pip itself cannot run anything during an install). It is a full-system
A/B test: it takes 53 certificates known to be correct (11 of exact algebra, 4 linear programs, 18 finite games, 7 of voting, 5 marginal problems, 2 of coalitions, 2 of moderation, 2 SAT refutations, 2 of imaging) and 3,585 copies of them with planted mistakes (wrong numbers, wrong types, sloppy encodings,
wrong shapes, broken paperwork, swapped rows, swapped or transposed payoff tables), most of them
with a freshly recomputed fingerprint so the tool cannot rely on it, and runs them all through every
checking layer available. Some minutes later (with 12 jobs and Lean: about 300 seconds in the project's own battery, 727 in a clean install where other steps ran beside it) it writes
`custodiet-selftest-report.md`, which says in
plain English whether everything behaved as designed, how many wrong certificates got through and how
many false alarms it raised, and, for anything that went wrong, where and why. The Lean layer is used
automatically when it runs inside a clone with Lean built, or after `custodiet setup lean`; otherwise the
report says it was skipped and how to turn it on.

What the self-test does, explained for everyone, with the exact protocol after:
[`docs/SELFTEST.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/SELFTEST.md) ([PDF](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/SELFTEST.pdf)).

### Which Python: 3.14t recommended

`custodiet` runs on any Python 3.10 or newer. Exact arithmetic on big certificates is CPU-bound, though,
and only the free-threaded build (3.14t, no GIL) runs it on several cores at once, so 3.14t is
recommended for everyone:

| Python build | result |
|---|---|
| standard build (3.10 to 3.14) | everything works, one core at a time |
| 3.13t | multithreaded, but the pinned numpy 2.5.3, scipy 1.18.1 and hypothesis 6.173.2 have no 3.13t builds, so the full checks cannot be installed |
| 3.14t | everything works, multithreaded |

```
custodiet pyenv          # says which case applies; offers to set up a 3.14t environment (asks first)
custodiet pyenv --yes    # set it up without asking (needs python3.14t installed)
```

It never changes the current environment: it creates a new one (default `~/.venvs/custodiet-314t`) and
prints how to switch. `custodiet selftest` runs the same check first. Getting python3.14t itself:
Ubuntu `sudo apt-get install python3.14-nogil` (deadsnakes PPA); Windows `py install 3.14t`; macOS the
python.org installer with "Free-threaded Python" selected.

### Full environment: gates, re-checks, advanced self-test

The pip install is enough to validate certificates and run the basic self-test. Running the gates, the
Python re-checks, the Physlib cross-check, Cadabra and the advanced self-test needs a clone and one
setup script:

```
sudo apt-get install -y cadabra2 libgmpxx4ldbl     # once; the only step that needs sudo
bash tools/setup_env.sh                            # from custodes/; idempotent, rerun any time
source ~/.venvs/custodes/bin/activate              # in every new shell
```

**Python 3.14t (the free-threaded build) is mandatory** for this environment: the script refuses any
other interpreter and fails if the GIL is switched back on after the pinned packages load. It needs
`python3.14t` (Ubuntu: `python3.14-nogil` from the deadsnakes PPA), elan for Lean, and a Rust toolchain.
It installs:

| what | where | pinned by |
|---|---|---|
| sympy 1.14.0, mpmath 1.3.0, python-flint 0.9.0, hypothesis 6.173.2, numpy 2.5.3, scipy 1.18.1, and `custodiet` built from the checkout | `~/.venvs/custodes` (override with `CUSTODES_VENV`) | [`tools/requirements-full.txt`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/tools/requirements-full.txt), checked against `targets/custodes.toml`; installed from [`tools/requirements-lock.txt`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/tools/requirements-lock.txt) (every transitive package, exact version and sha256) |
| Lean 4 v4.35.0 with Mathlib, the Custodes library | `lean/.lake` | `lean/lean-toolchain`, `lean/lake-manifest.json` |
| leanexport, leanchecker, nanoda_bin (G3 replay) | ship with the Lean toolchain | `lean/lean-toolchain`; `lean`, `leanchecker` and `nanoda_bin` also by sha256 in [`gates/replay/binaries.toml`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/gates/replay/binaries.toml), checked by G3 before any replay |
| Physlib at commit 8c87bdf, the PhysCheck project | `physcheck/.lake` | `physcheck/lakefile.toml` |
| Cadabra2 2.4.5 and sympy for its Python 3.12 module | system package; sympy and mpmath in `~/.cache/custodes/cadabra-py312-<key>` | Ubuntu 24.04 package; [`tools/independent/cadabra/requirements-py312.txt`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/tools/independent/cadabra/requirements-py312.txt) (exact versions and sha256) |

Heavy builds run under a 40 GB memory cap with at most 12 threads.

### What a pip install covers

A pip install covers `custodiet cert validate` and `custodiet cert recheck`, which need nothing else.
`validate` checks the form of a certificate: its fingerprint, then every entry against its spec (known
spec, exact keys, canonical exact numbers, shapes, triangular factors). It does not check the
mathematics; that is the Lean kernel's job.
A workspace (`custodiet workspace init`) runs those checks, the self-test, and after `custodiet setup lean`
the kernel checks (`custodiet cert check` uses that Lean as well). The gates (`custodiet gate ...`) and the
full step registry still need a clone of this repository with its Lean project built (`cd lean && lake exe
cache get && lake build`, via [elan](https://github.com/leanprover/elan)); point at it with `--root DIR` or
`CUSTODES_ROOT`, or run from inside it. Releases: [`.github/workflows/pypi.yml`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/.github/workflows/pypi.yml).

License: PolyForm Noncommercial 1.0.0, noncommercial research use only; commercial terms to be
determined. See [`LICENSE.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/LICENSE.md).

## Roadmap

As of 2026-12-24, in the labels of FM 3-21.LEAN rev. 20, the edition for v0.1.9 ([`docs/manual/FM_3-21_LEAN_rev20.pdf`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/manual/FM_3-21_LEAN_rev20.pdf); earlier editions listed in [`docs/manual/README.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/manual/README.md)): *verified* means in the main branch with the checks named for it run; *in progress* means begun, measured in a development copy or a prototype; *future work* means planned, with nothing claimed. Plans are specifications, not results; a release ships only what its battery certifies.

| Release | Focus | Status | Plan |
| --- | --- | --- | --- |
| v0.1.5 | Gates G0-G8, 11 claim kinds, the advanced self-test | released (tagged 2026-12-15, on PyPI since 2026-12-16) | |
| v0.1.6 | New certificate families: F1 linear programs, F2 finite games (Nash, dominance, Pareto, correlated equilibria, zero-sum values, interval games with accept / reject / abstain); pinned, hash-locked dependencies | released (pull request 62, on PyPI) | [`V0.1.6_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.1.6_PLAN.md) |
| v0.1.8 | Hardening, no new family: a second export path for G3 (nanoda pinned by hash), trusted challenge statements with a sandboxed producer, signed run certificates, the gate decision policy proved in Lean, an attack-catalog harness | released 2026-12-17 (pull request 63, on PyPI): ssh-keygen signing with battery, release and owner keys; G3 path B and the export-to-.olean cross-check; signed reuse of G3 verdicts (never in release runs, REUSED never PASS); bubblewrap sandbox; 83 of 83 challenge statements proved as stated against the owner-signed lock; on-demand certification of imported declarations; release decision compiled from Lean; attack catalog 31 of 31 refused. Release battery: cold, release key, 25/25 steps PASS | [`V0.1.8_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.1.8_PLAN.md) |
| v0.1.8.1 | Operation Catch Up (decided 2026-12-17: the v0.1.7 families merged in). Release tooling: a runner preflight of signing permissions and key-file form before any heavy step; a record-only step kind so the advanced self-test on the papers runs inside each release battery without blocking it (zero paper failures is the v0.2 line); declared timeouts for every long step; the release principal checked in code; an incident log; the papers' baseline fixes. Families: F3 collective decision, F3b social-choice impossibility by SAT (LRAT checked in Lean), coalitions, minimal infeasibility, F4 moderation, marginal problems (certified bounds on joint quantities from given marginals) | released 2026-12-18 (pull request 79, on PyPI): all 18 build steps in the main branch (pull requests 73, 75, 76, 77, 78); Arrow's base case for three voters and three alternatives closed in Lean (`ArrowBase.arrow_3x3`, standard axioms only); the release key's fingerprint pinned outside every checkout; a pass ledger of signed verdicts (never read or written in release runs or G0); the papers' self-test record-only in every battery. The owner's signed release run, after publication, was refused (G8, one tool certificate) | [`V0.1.8.1_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.1.8.1_PLAN.md) |
| v0.1.8.3 | A plain install that works without a clone, and a G3 that checks each declaration once | released 2026-12-19 (on PyPI), on the owner's sign-off, not on a release battery. It supersedes v0.1.8.2, published in error the same day and withdrawn | |
| v0.1.9 | The checking chain repaired (a Rust re-check for every spec, reuse keys that follow the real imports, a check at publication, a ledger that records an override before it runs), and new content. Semiotics: local-to-global readings, readings carried along histories, signaling games, exposure effects, evolution and networks. Imaging fidelity: error bounds and budgets for a chain of stages, tiles and pyramid levels, pairwise registrations, a synthetic corpus of 13 entries. Seven ideas of legal procedure and their exact counterparts | released 2026-12-24 (on PyPI): signed release run on commit `6cd8b6d`, warm, 32 of 32 deciding steps PASS, before publication. Certificates hold only under the stated constraints. The persuasion examples are constructed; no published claim is judged. No real slide was used. The legal modules are not legal advice | [`FM rev. 20`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/manual/FM_3-21_LEAN_rev20.pdf) |
| v0.1.9.1 | Repairs found by reading v0.1.9 after its release, and more of the decisions about a run moved into Lean. G3 compares the export with the .olean files roughly 20 times faster on large modules (one run each, under unequal load): the digest program is compiled with optimization and printed the same bytes on every module compared | next release | |
| v0.1.10 | The rest of the Cert Library of Alexandria (a first interface, `custodiet api`, ships in v0.1.9; planned: stored certificates addressable by content), abduction as a certified step | future work | [`docs/plans/versions/v0.1.10`](https://github.com/JewJitsu11B/custodiet-scientiam/tree/main/docs/plans/versions/v0.1.10) |
| v0.2 | Public alpha, a milestone, not a date. Graduation requires (each may ship earlier): every attack in a published catalog refused for its named reason; paper review (an arXiv ID or PDF in, every claim reported as verified, refuted, not extracted or out of scope); local files in the GUI; clean install; hosted CI green | goal | [`V0.2_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.2_PLAN.md) |
| after F3b | Certificate composition: a verified result becomes an admissible input to a later computation, keeping its assumptions, dependencies, scope and provenance. Scope never widens, assumptions accumulate, trust is the weakest link, provenance is transitive | future work | [`V0.2_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.2_PLAN.md) |
| after v0.2 | F5 nonlinear optimization and dynamics (duality gaps, sum-of-squares with abstention, branch-and-bound with interval leaves, Lyapunov and barrier certificates; a KKT point is never cited as a global optimum), entropy bounds, causal families re-checked from DoWOPRCalc | future work | [`V0.2_PLAN.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/plans/V0.2_PLAN.md) |

## Releasing

Publishing rests on a signed release decision, and the files that were checked are the files that are published:

1. Bump `version` in `pyproject.toml` and merge it to `main` (the version is static there since v0.1.8.1, because a
   four-part version such as 0.1.8.1 is not valid in Cargo; `rust/Cargo.toml` keeps the three-part crate version). The
   `pypi` workflow sees a version without a tag and builds and smoke-tests the wheels and the source archive. A build
   publishes nothing.
2. The release battery runs on that commit with those files. Its receipt, signed with the release key, records the
   commit, the decision and the sha256 of every file.
3. `tools/release_attach.py` checks them again and creates the GitHub release `v<version>` with the receipt, the
   report, their signatures and the files.
4. The published release starts the workflow again. It verifies the signatures, the commit, the decision and every
   file, waits for the maintainer's approval on the `pypi` environment, and uploads only those files.

A release may instead carry the owner's signed-off manifest; it is then recorded as OWNER-SIGNED, never as PASS
(v0.1.8.3). A release with neither is refused. Details:
[`.github/workflows/pypi.yml`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/.github/workflows/pypi.yml).

## Repository status

This folder is self-contained and is meant to become its own repository. It currently lives inside
Liorhybrid, which is also its first target. To extract it with its history:

```
git subtree split --prefix=custodes -b custodes-main
git push <new-remote> custodes-main:main
```

Nothing in this folder may reference a path outside it. Targets are described in `targets/*.toml`.

The standalone mirror is [JewJitsu11B/custodiet-scientiam](https://github.com/JewJitsu11B/custodiet-scientiam). Liorhybrid is
the source of truth: a GitHub Action (`.github/workflows/custodes-mirror.yml` in Liorhybrid) pushes
`git subtree split --prefix=custodes` to the mirror's `main` on every change, fast-forward only. Make
changes in Liorhybrid, not in the mirror; a commit made directly in the mirror stops the sync.

In the standalone mirror, name the target explicitly, since the default also runs the Liorhybrid
target, which needs the Liorhybrid tree around it:

```
python3 run_gates.py targets/custodes.toml
```

Repository map and feature audit (`REPO_MAP.md`, `FEATURES_AND_FIXTURES.md`, each with a PDF): generated, not committed. CI builds them from every commit
on main, states that commit in each file, and attaches them to the workflow run (artifact `generated-docs-<sha>`, workflow
[`generated-docs`](https://github.com/JewJitsu11B/custodiet-scientiam/actions/workflows/generated-docs.yml)) and to each
[release](https://github.com/JewJitsu11B/custodiet-scientiam/releases). Locally: `python3 tools/repo_map/repo_map.py . --mode git` and `python3 tools/audit/feature_audit.py`. Paper and
verification standard: [`docs/paper_standard/PAPER_STANDARD.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/docs/paper_standard/PAPER_STANDARD.md),
a copy of Liorhybrid's. Plain-language introduction: [`ELI15.md`](https://github.com/JewJitsu11B/custodiet-scientiam/blob/main/ELI15.md).
