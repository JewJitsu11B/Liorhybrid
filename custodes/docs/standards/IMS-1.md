---
title: "IMS-1: Custodes Incident Management Standard, version 1.0"
subtitle: "DRAFT, pending audits and checks. Companion to CCS-1."
date: "19 December 2026, MST"
---

# 1. Purpose and relation to CCS-1

| Standard | Governing question |
|:-|:-|
| CCS-1 | How can the system change without compromising established knowledge? |
| IMS-1 | How can the system respond to failures without creating additional failures? |

IMS-1 adapts the Incident Command System (ICS), as used in the National Incident Management System and by fire and EMS services, to the operation of automated agents.

Ordinary administration governs routine work. Incident command governs exceptional work. Constitutional constraints hold throughout, and IMS-1 cannot suspend them (section 10).

Normative keywords follow RFC 2119 and RFC 8174, as in CCS-1. Requirements are numbered and testable. A conforming implementation passes a positive test and a sabotage test for each requirement it claims.

# 2. Terms

| Term | Definition |
|:-|:-|
| Incident | An unplanned event that stops, endangers or degrades planned work: a failed run, a resource exhaustion, a false verdict, a data-integrity threat |
| Incident Commander (IC) | The single coordinator accountable for the incident |
| Operational period | A bounded interval of work governed by one Incident Action Plan |
| Incident Action Plan (IAP) | The machine-readable plan for one operational period |
| Assignment | One unit of work given to one agent, under one supervisor |
| Reservation | A held claim on resources (threads, memory, disk, exclusive files), granted atomically before launch |
| Closure | The verified end of an incident |
| Standing policy | Rules under which routine actions proceed without a person (CCS-1 classes C0 to C2) |

# 3. Command (CMD)

- **IMS-CMD-1, unity of command.** Every agent MUST report to exactly one supervisor, and every incident MUST have exactly one IC.
- **IMS-CMD-2, single writer.** Write authority over a file, branch or record store MUST belong to exactly one assignment at a time.
- **IMS-CMD-3, transfer of command.** A change of IC (session handoff, context summary) MUST carry a standard briefing record (the 201 equivalent): objectives, current actions, resources held, hazards, and open decisions.
- **IMS-CMD-4, span of control.** A supervisor SHOULD direct no more than 5 concurrent assignments. Beyond that, a supervisory layer (a division lead) MUST be added. The limit of 5 is a starting policy, not an established optimum, and is revised from after-action data.
- **IMS-CMD-5, separation.** Span of control limits coordination load. It MUST be managed separately from computational capacity, which is governed by RES.

# 4. Incident typing and activation (TYPE)

| Type | Description | Functions activated |
|:-|:-|:-|
| 5 | One check fails; one agent fixes it; no shared resource | IC only; activity log |
| 4 | Several checks or one shared resource affected | IC, Safety, activity logs, IAP |
| 3 | Release path affected, or several agents involved | IC, Safety, Planning, Logistics, IAP per period |
| 2 | Release blocked, or a resource exhausted, or work invalidated across components | All Type 3 functions plus Finance (cost accounting) and a mandatory after-action review |
| 1 | Threat to evidence integrity (false verdict, compromised record or key) | All functions; constitutional safeguards reviewed; owner notified |

- **IMS-TYPE-1.** Every incident MUST be typed at opening, from measured facts: steps affected, resources affected, release status, and evidence exposure.
- **IMS-TYPE-2, automatic escalation.** The type MUST be re-evaluated at each operational period and on every new failure. Escalation activates the functions of the new type automatically.
- **IMS-TYPE-3, automatic demobilization.** When the conditions of a type no longer hold, the functions it added MUST stand down automatically, and their resources MUST be released.

# 5. Functions (FUNC)

- **IMS-FUNC-1, Safety.** Safety guards MUST refuse an unsafe action before it takes effect, and MUST be able to stop any running assignment. Examples: the disk hold, the memory budget, the key-compatibility screen, the load cap during a release. A guard that reports after the damage does not conform.
- **IMS-FUNC-2, Planning.** Planning MUST maintain the situation status (steps, counts as n of m, forecasts) and produce the IAP.
- **IMS-FUNC-3, Logistics.** Logistics MUST hold the resource inventory (disk, memory, threads, worktrees, environments) and grant reservations.
- **IMS-FUNC-4, Operations.** Operations executes assignments, and only within an IAP.
- **IMS-FUNC-5, Finance.** Finance MUST record the time and compute each incident cost, including recomputation caused by the incident.
- **IMS-FUNC-6, Liaison.** Decisions reserved to the owner (CCS-1 class C3, constitutional matters) MUST go through Liaison. All other decisions follow standing policy and MUST NOT be referred to the owner.

# 6. Incident Action Plan (IAP)

- **IMS-IAP-1.** Type 4 and above MUST have an IAP before any assignment launches. A launch without one MUST be refused.
- **IMS-IAP-2.** An IAP MUST be machine-readable, and MUST state:
  - the objectives;
  - the assignments, with supervisor, inputs, outputs and write authority;
  - the dependencies between assignments;
  - the reservations requested;
  - what each assignment invalidates, under CCS-1 change classes;
  - forecast time;
  - the decisions reserved to the owner, asked once.
- **IMS-IAP-3, validation before execution.** Before any assignment launches, the IAP MUST be checked mechanically for:
  - circular dependencies, for example a fix that waits on the release it is needed for;
  - conflicting assignments;
  - resource overcommitment against capacity;
  - overlapping write authority.
  An IAP that fails any check MUST NOT execute.
- **IMS-IAP-4.** Each operational period ends with a status record. A new period begins with a revised IAP, and IAPs are not improvised per message.

# 7. Resources (RES)

- **IMS-RES-1, atomic reservation.** An agent MUST reserve its threads, memory, disk and exclusive locks before launch, through a single atomic grant. Observing free capacity is not a reservation: five agents that each see enough memory do not together have enough.
- **IMS-RES-2, typed resources.** Each kind of job MUST carry a declared resource type (for example, a Lean build at 20 to 40 GB, or a document build at under 1 GB), refined from measured peaks.
- **IMS-RES-3, release.** Reservations MUST be released on completion, failure or demobilization, and an orphaned reservation MUST be detected.
- **IMS-RES-4, priority.** A reservation for the release path MUST pre-empt lower-priority work by holding new grants. Running work is shed only through IMS-FUNC-1.

# 8. Accountability (ACCT)

- **IMS-ACCT-1, check-in.** Every agent MUST register its assignment, worktree, progress file and silence threshold before work. No unregistered background work is permitted.
- **IMS-ACCT-2, activity log** (the 214 equivalent). Every assignment MUST append timestamped progress lines in a standard format.
- **IMS-ACCT-3, silence.** An assignment silent past its threshold MUST be checked by measurement (process samples, new files), not by inference.

# 9. Closure and review (CLOSE)

- **IMS-CLOSE-1, independent closure.** The assignment that repaired an incident MUST NOT declare it resolved. Closure requires verification by an independent check: a different agent, or a mechanical test that the repairing agent did not write in the same assignment.
- **IMS-CLOSE-2, closure evidence.** Closure MUST cite the verifying run, its context, and the CCS-1 verdicts it produced.
- **IMS-CLOSE-3, after-action review.** Type 1 and Type 2 incidents MUST produce an after-action review: what was planned, what happened, why, and what changes. Every 10 incidents of any type MUST produce a pattern review.
- **IMS-CLOSE-4, demobilization.** Closure MUST release reservations, stop agents, and move worktrees into the lifecycle (retired, then reclaimed only with authorization).

# 10. Bounded emergency authority (BOUND)

- **IMS-BOUND-1.** Incident command MUST NOT suspend verification requirements: no check is skipped, softened or treated as passed to recover faster.
- **IMS-BOUND-2.** Incident command MUST NOT alter historical evidence: signed records are never rewritten or deleted.
- **IMS-BOUND-3.** Incident command MUST NOT override constitutional safeguards: reserved owner authority, key custody, the no-fitted-parameters rule, and the CCS-1 fail-closed rules.
- **IMS-BOUND-4.** Any request to do so is itself a Type 1 incident.

# 11. Conformance

- **Levels:**
  - **M1, Accountable:** CMD, ACCT, RES-1.
  - **M2, Planned:** M1 plus IAP, TYPE, FUNC.
  - **M3, Closed-loop:** M2 plus CLOSE, BOUND.
- **Manifests:** each orchestrator declares its level in a conformance manifest, and CI runs a test and a sabotage for each requirement it claims, as in CCS-1.
- **Example sabotages:**
  - an IAP with a cycle executes;
  - two agents both obtain the last 20 GB;
  - a repairing agent closes its own incident;
  - an incident-mode run skips a check.

# 12. Adoption

**In force immediately, as standing operating rules.** None of these is a prerequisite for v0.1.8.2:

1. **Span of control:** at most 5 concurrent assignments under one coordinator (IMS-CMD-4).
2. **IAP before launch:** a written plan before any Type 4 or higher launch, covering invalidation, competition for resources, forecast time and owner decisions (IMS-IAP-1). Validation is by hand until IAP-3 is built.
3. **Safety guards refuse before damage:** the disk hold, the memory budget and the release load cap stay mandatory (IMS-FUNC-1). The disk check is not yet an atomic reservation; RES-1 closes that.

**Phased tooling, after the v0.1.8.2 tag:**

| Phase | Scope |
|:-|:-|
| 1 | IAP schema plus the validator (cycles, conflicts, overcommitment, write overlap); atomic reservations covering disk alongside memory and threads |
| 2 | Incident typing with automatic escalation and demobilization; standard 201 and 214 records; independent closure |
| 3 | After-action review generation from the incident log; conformance manifests and the test suite |
| 4 | Frozen at v0.2 alongside CCS-1 |

# 13. Alternatives considered

| Alternative | Reason not chosen |
|:-|:-|
| Rules only, no tooling | Tonight showed rules followed by memory fail under load |
| Full tooling before any adoption | Delays the three safeguards that would have prevented tonight's incident |
| Fold into CCS-1 | Different question; mixing change management and incident response blurs both |
| A permanent incident structure | Command functions activate by type and stand down automatically |
