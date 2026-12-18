# Incident log plan: recording errors for periodic process analysis

DRAFT, pending audits and checks. Requested by Sam on 2026-12-17 ("create a plan to log errors so that periodic
analysis may be done for process redesign"). Nothing here is built yet.

## Purpose

The gates catch errors in the mathematics. Nothing yet catches errors in the process that runs the gates: jobs
that never start, results invalidated by another job, a tool's behaviour misread, a test that writes where it
should not. These cost time and, worse, can leave a result that looks valid and is not. The incident log records
each such error in one structured form so that they can be counted, grouped and traced to causes, and the
process redesigned where the same cause keeps recurring.

It is the process counterpart of the timing ledger (`python/custodes_cert/timings.py`): the ledger says how long
things take, the incident log says what went wrong and why. Neither is evidence for a gate.

## What counts as an incident

Any event in which the process, rather than the mathematics, produced a wrong, lost, misleading or wasted
result:

- a job that did not run, or ran with the wrong inputs (environment, path, interpreter, worktree);
- a result invalidated by something outside the check (another job, a kill, a cap, a stale artefact);
- a tool's semantics misread, so the check did not test what it was believed to test;
- a test or tool writing outside its own area (shared caches, real ledgers, other worktrees);
- a breach of a standing rule (writing style, approvals, keys, locks), whoever caught it;
- a diagnosis that was wrong and was acted upon.

A gate that correctly rejects a wrong proof is not an incident; it is the system working.

## Record (schema `custodes.incident/1`, one JSON line each)

| field | content |
|---|---|
| `id` | `INC-YYYYMMDD-NN` |
| `time`, `detected` | when it happened (best estimate) and when it was noticed; the gap is the detection lag |
| `reporter` | who recorded it: integrating session, a track, an automatic capture |
| `phase` | launch, build, gate, test, integration, documents, release |
| `category` | from the taxonomy below; exactly one primary |
| `what` | what happened, in one or two sentences, stated as fact |
| `impact` | results invalidated (named), time lost (seconds, from the timing ledger where possible), other tracks affected |
| `cause` | the root cause, reached by asking why until the answer is a process decision, not a person |
| `fix` | what was done about this occurrence |
| `prevention` | the rule, check or test added so it cannot recur, or `none` with the reason |
| `recurs` | ids of earlier incidents with the same cause |
| `refs` | commits, logs, ledger rows |

Location: `~/.cache/custodes/incidents/incidents.jsonl`, outside every checkout, like the timing ledger; the
periodic reports are committed (`docs/process/`), so the analysis is versioned while raw local paths stay local.

## Taxonomy (first cut; revised at each review)

| code | category |
|---|---|
| E-ENV | environment: PATH, PYTHONPATH, interpreter, venv, worktree |
| E-LAUNCH | job launch and detach: did not start, died on launch, ran twice |
| E-INTERF | interference between jobs or tracks: kills, shared files, lock misuse |
| E-RES | resources: memory caps, disk, timeouts |
| E-SEM | tool semantics misread: a check that does not check what it is believed to |
| E-ISO | isolation: tests or tools writing to real shared state |
| E-STALE | stale artefacts: old scripts, caches, builds, documents |
| E-DIAG | wrong diagnosis acted upon |
| E-DOC | documents out of step with what was run |
| E-RULE | breach of a standing rule |
| E-TOOL | a helper written for the work (merge resolver, script) did the wrong thing (added in wave 3) |
| E-TEST | a test that is wrong or unsafe: asserts the wrong thing, or acts on real keys or files (added in wave 3) |

## Capture

- **Automatic** (no judgement needed):
  - the runner records a step whose status is ERROR or that was killed by a signal;
  - `tools/timed.sh` records an exit other than 0 or 1;
  - detached jobs are launched through one wrapper that writes a start line, so a job with no start line after
    launch is recorded as E-LAUNCH;
  - the timing ledger's checkpoints flag a series whose 5-run mean moved more than a set percentage.

  Automatic records are drafts: `cause` and `prevention` stay empty until a person or the integrating session
  fills them.
- **Manual:** `python -m custodes_cert.incidents add`, prompting for the fields above.
- **Tracks:** each agent track lists its incidents in its report; the integrating session writes them to the
  log (one writer, as with the citation ledger).

## Periodic analysis

Cadence: every 10 incidents, matching the timing ledger's checkpoint cadence, and at every integration check.
`python -m custodes_cert.incidents report` produces:

1. counts by category and by phase, and their change since the last report;
2. recurrence: incidents whose cause matches an earlier one, with the prevention that failed to hold;
3. detection lag: median and worst, by category (a long lag means a missing automatic capture);
4. cost: time lost, from the timing ledger rows each incident references; results invalidated;
5. prevention effectiveness: for each rule or check added, whether its category recurred afterwards.

Each report ends with redesign proposals, each with pros, cons and alternatives, for the author to approve. The
report is a PDF with the DRAFT stamp until approved, written for other readers.

## Resolution lifecycle

An incident travels one path from error to closure, and every step of it leaves a line in the log, so its status
is always derived and never stored: (1) an error occurs in a run or in `tools/timed.sh`; (2) the automatic capture
writes a draft incident with `cause` and `prevention` empty; (3) the coordinator, the log's one writer, fills the
cause (`incidents resolve ... --cause`, or a manual line); (4) the fix is committed with the trailer
`Fixes-Incident: INC-YYYYMMDD-NN` (one per incident; the opt-in `commit-msg` hook from `tools/install_hooks.sh`
refuses an id that is not in the log); (5) the change is merged to `main`; (6) at the next run the runner's
preflight runs `incidents sync` against the checkout's `origin/main`, which writes one `fixed` line
(schema `custodes.incident-resolution/1`) per incident and commit, with the commit sha and the PR number where the
merge names it, idempotently and without ever failing the run; (7) the next PASS of the same step, in the runner or
for the same `timed.sh` series, writes a `verified` line with the evidence `run <run_id> step <step> PASS` (a
planted-fault run never does), and an ERROR of that step after verification writes `reopened`; (8) once verified
with `cause` and `prevention` both known the incident is closed; (9) the status is communicated in three places:
the run report's notes carry the line `incidents: N total, a open, b fixed, c verified, d closed` with the ids the
run verified or reopened, the periodic report (every 10th incident, and `incidents report`) has a lifecycle section
listing every incident not closed with its age and its detection-to-fix lag, and the field manual quotes the
counts. `incidents open` and `incidents status --brief` give the same view on demand.

Three separate properties hold for the lifecycle (STRUCTURES_PLAN.md S2, "Stateful components"). **Order:** the
transitions are path-dependent; the status depends on the order of the lines, not only on their set, as the table
below states. **Sufficiency:** the derived status, with the cause and prevention, is sufficient for routing (what
to fix and what to verify next); it is lossy with respect to history, since different paths can end in the same
status. **Auditability:** the append-only lines are the history and are kept for accountability; no line is ever
edited, compacted or dropped to save space. Which pairs of events commute, applied to one incident in either order
from any status (tested in `tests/test_incident_resolution.py`, with a sabotage that sorts events by kind):

| pair | commute | one order | other order |
|---|---|---|---|
| fixed, verified (for example a `fixed` from sync and a `verified` from a run) | yes | verified, or closed with cause and prevention | the same |
| fixed, fixed | yes | fixed (or the status already reached) | the same |
| verified, verified | yes | verified or closed | the same |
| reopened, reopened | yes | reopened | the same |
| verified, reopened (a PASS, then the same step ERRORs again) | no | verified then reopened: reopened | reopened then verified: verified |
| fixed, reopened | no | fixed then reopened: reopened | reopened then fixed: fixed |

## Options considered

| option | pros | cons |
|---|---|---|
| **Structured JSON log plus generated reports (recommended)** | countable, machine-analysable, mirrors the timing ledger, automatic capture possible | needs a small tool and a schema to maintain |
| Free-text log (a Markdown diary) | no tooling, quick to write | cannot be counted or trended; categories drift |
| GitHub issues per incident | visible, linkable, searchable | public by default; slow to write; no automatic capture; leaks local paths |
| Memory files only | already exists | one fact per file, no aggregate analysis, not shared with other readers |

## Build steps (after IC 4; small, no Lean)

1. `python/custodes_cert/incidents.py`: schema, `add`, `report`, `trend`; tests including a sabotage that drops a
   category from the counts.
2. Automatic capture in the runner and `tools/timed.sh`; a launch wrapper `tools/launch.sh` (systemd-run, start
   line, PATH set), replacing ad hoc `setsid nohup`.
3. Seed the log with the incidents below; first report after seeding.
4. A paragraph in the field manual describing the log (no values), as for the timing ledger.

## Seed incidents (2026-12-16 and 17)

| id | category | what | cause | prevention |
|---|---|---|---|---|
| INC-20261216-01 | E-INTERF | The step 1 to 3 G3 job ran outside the heavy-job lock and was killed under contention. | Launched without `flock`. | Lock rule in every brief; heavy jobs only under the lock. |
| INC-20261217-01 | E-SEM | G3 path B called leanchecker once per module; on aggregate modules this replayed every module under the prefix in parallel (over 40 GB), and every module more than once. Diagnosed first as a cap too small. | leanchecker's default mode expands a name by prefix (`LeanChecker.lean`, `checkOlean`); not read before use. | One prefix call with LEAN_NUM_THREADS and a `--verbose` coverage check; tests. |
| INC-20261217-02 | E-DIAG | The rc -9 kill was treated as a memory-cap size problem and a measurement was queued to choose a larger cap (about 1 h of lock time). | Symptom fixed before the tool's semantics were checked. | Read a tool's source or documentation before tuning a limit around it. |
| INC-20261217-03 | E-LAUNCH | Two detached jobs (integration check, Library requeue) died on launch; time waiting for them was waiting for nothing. | `setsid nohup` from `wsl.exe` no longer survives the call returning; no start-line check. | systemd-run units; launch wrapper with a start line (build step 2). |
| INC-20261217-04 | E-ENV | The Library's certification and indexing steps imported the installed package, failed with "No module named", and the job reported done. | PYTHONPATH not set to the branch's `python/`. | Import check at the top of every job script; requeued with PYTHONPATH. |
| INC-20261217-05 | E-ISO | The runner's tests wrote toy rows (`step:a`, `step:b`, ...) into the real timing ledger. | The runner hook writes to the default ledger; tests had no isolation. | Autouse test fixture giving each test its own ledger; checked that none reach the real one. |
| INC-20261217-06 | E-STALE | A refused script write left an older script of the same name, which was then run: it killed s5's G3 library replay by name pattern and started a stray battery and pytest. s5's release result invalidated. | Write and run in one batch; reused generic script name; pattern kill in the old script. | Never run a script whose write failed; unique names; no pattern kills. |

## Open questions for the author

- Whether incidents from agent tracks should name the track (useful for analysis, but the report is for other
  readers).
- Whether the periodic report should go into the field manual's checks section or stay a separate document.
