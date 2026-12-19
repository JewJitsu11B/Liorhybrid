---
title: "CCS-1: Custodes Compatibility Standard, version 1.0"
subtitle: "DRAFT, pending audits and checks"
date: "19 December 2026, MST"
---

# 1. Purpose and model

CCS-1 sets the requirements every Custodes component must meet so that verified results stay reusable across changes to code, tools, formats and key schemes. It is modeled on industry interface standards (USB, IETF RFCs, POSIX):

- **Normative text.** The requirements are numbered and testable.
- **Conformance levels.** A component claims a level and must pass that level's tests.
- **A conformance test suite.** Every requirement has at least one test and one sabotage test.
- **Versioned specification.** The standard itself carries a version and a change process.
- **Declared conformance.** Each component publishes a machine-readable claim, and CI checks the claim.

The goal is the one stated in the release plan: automatic reuse where justified, automatic recomputation where necessary, automatic reporting of both, with no person administering routine cases.

# 2. Normative language

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are used as in RFC 2119 and RFC 8174, and only when they appear in capitals.

# 3. Terms

| Term | Definition |
|---|---|
| Verdict | The outcome of a check: PASS, FAIL, ERROR, INCONCLUSIVE, REUSED, SKIP |
| Input | Anything whose change can change a verdict: code, binary, dependency, configuration, data, environment variable, policy |
| Identity | The content hash of an input (sha256 unless stated otherwise) |
| Key | A composite hash over the identities of exactly the inputs a verdict depends on, plus the key-scheme version |
| Key scheme | The rule that selects the inputs and combines them into a key; it carries a version |
| Record | A signed, stored verdict together with its key and its input manifest |
| Input manifest | The list of (input name, role, identity, schema version) that a record was computed from |
| Schema | The format of a record or other stored artifact; it carries a version |
| Adapter | Code that reads an older schema version into the current one |
| Compatibility rule | A rule that decides whether a record made under one key scheme is valid evidence under another |
| Producer, consumer | The component that writes a record, and the component that reads it |
| Context | Commit, tree hash, environment identity and ledger head |

# 4. Identity (ID)

- **CCS-ID-1.** Identity MUST be established by content hash, never by a name, path or version string.
- **CCS-ID-2.** Executables MUST be identified by the content hash of the binary actually invoked, resolved by absolute path.
- **CCS-ID-3.** An installed package MUST be identified by the content of its installed files, for example verified against its RECORD hashes, and not by its reported version.
- **CCS-ID-4.** Version numbers MUST be used only to interpret formats and releases, never as identity.

# 5. Keys (KEY)

- **CCS-KEY-1.** A key MUST cover every input that can change the verdict, including indirect ones:
  - transitively reached code;
  - external executables;
  - dynamic imports;
  - configuration and data files;
  - environment variables.
- **CCS-KEY-2.** A key SHOULD NOT cover inputs that cannot change the verdict. Over-broad keys are a conformance defect (over-invalidation), not a safe default.
- **CCS-KEY-3.** Every key MUST include its key-scheme version.
- **CCS-KEY-4.** An exclusion from a key MUST be listed on a reviewed allowlist with a reason.
- **CCS-KEY-5.** A key computation that cannot resolve an input MUST fail closed: it falls back to a broader key or to recomputation, and MUST NOT produce a narrower key.

# 6. Records (REC)

- **CCS-REC-1.** Every record MUST carry:
  - its schema version;
  - its key-scheme version;
  - its full input manifest;
  - its context;
  - a signature.
- **CCS-REC-2.** Records MUST be append-only. A conforming component MUST NOT rewrite or delete a signed record.
- **CCS-REC-3.** A record of a REUSED or INCONCLUSIVE verdict MUST NOT be stored or reported as PASS.

# 7. Compatibility (COMPAT)

- **CCS-COMPAT-1.** A consumer MUST accept a record made under an older key scheme when, and only when:
  - (a) its signature, chain, signer set with revocation, checkpoints and liveness verify; and
  - (b) every input of the current key is present in the record's manifest with an identical identity.
- **CCS-COMPAT-2.** When the record's manifest lacks an input that the current key requires, the consumer MUST fail closed and recompute automatically.
- **CCS-COMPAT-3.** Compatibility MUST NOT widen reuse: it accepts only what the current key itself would accept.
- **CCS-COMPAT-4.** Compatibility MUST be evaluated at read time, and MUST NOT require writing to the record store.
- **CCS-COMPAT-5.** A verdict accepted through compatibility MUST be reported as REUSED, naming the source record.

# 8. Schema versioning (SCHEMA)

- **CCS-SCHEMA-1.** Schema versions MUST follow MAJOR.MINOR:
  - a MINOR change adds optional fields that old readers can ignore;
  - a MAJOR change requires an adapter.
- **CCS-SCHEMA-2.** A consumer MUST read every schema version registered in the schema registry, through adapters.
- **CCS-SCHEMA-3.** Every schema version MUST have a frozen fixture corpus of real records (read-only copies), and every change MUST be tested against it.
- **CCS-SCHEMA-4.** A schema version MUST NOT be removed from the registry while any reachable record uses it.

# 9. Change classes (CHG)

Every change to a key scheme, schema or input set falls into one class. CI determines the class mechanically, and the author does not choose it.

| Class | Meaning | Requirement |
|---|---|---|
| C0, neutral | No key and no schema changes | None |
| C1, compatible | Keys or schema change, and an adapter or compatibility rule keeps every old record reachable | The rule or adapter ships in the same change |
| C2, invalidating | Some old records become unreachable and their work is recomputed | Authorized automatically by standing policy; recorded as an invalidation event with its forecast |
| C3, policy | A change to this standard or to the invalidation policy | Requires the owner's approval |

- **CCS-CHG-1.** A C1 or C2 change MUST be detected by CI before merge.
- **CCS-CHG-2.** C2 MUST NOT require a person.
- **CCS-CHG-3.** Only C3 MUST require the owner.

# 10. Forecast and reporting (FCST)

- **CCS-FCST-1.** Every run report MUST list, for each step, whether it was reused, reused by compatibility, or recomputed, with the reason and the time spent.
- **CCS-FCST-2.** A forecast MUST be bound to its context, and MUST be marked stale in any other context.
- **CCS-FCST-3.** Forecasts are informational. They MUST NOT gate a run.
- **CCS-FCST-4.** Every PR's CI MUST report its forecast delta: what would be recomputed, and the estimated time.

# 11. Verdict integrity (VER)

- **CCS-VER-1.** An unfinished check (budget exhausted, timeout, condition not analyzed) MUST be reported as INCONCLUSIVE, naming what did not finish, and MUST NOT be PASS.
- **CCS-VER-2.** A planted fault not reached MUST be reported as "not reached", never as caught.
- **CCS-VER-3.** A release MUST NOT treat REUSED, INCONCLUSIVE or SKIP as PASS.

# 12. Conformance levels

| Level | Name | Requirements | Typical components |
|---|---|---|---|
| L1 | Identity | ID, KEY, VER | Any check that produces a verdict |
| L2 | Durable | L1 plus REC, SCHEMA | Anything that stores or reads records |
| L3 | Compatible | L2 plus COMPAT, CHG, FCST | Anything whose records are reused across releases (G3, self-test, mutmut cache, audit cache, declaration ledger, Library) |

- **CCS-CONF-1.** Every component MUST declare its level in a conformance manifest (`conformance/<component>.toml`) listing the requirement ids it claims and their test ids.
- **CCS-CONF-2.** CI MUST run the conformance suite for every declared requirement, and MUST fail when a claim lacks a passing test or a caught sabotage.
- **CCS-CONF-3.** A component without a manifest is non-conforming. Its records MUST NOT be reused across key-scheme versions.

# 13. Conformance test suite

Each requirement id maps to at least:

- **A positive test,** showing the required behavior.
- **A sabotage,** a deliberate defect the suite must catch. For example:
  - CCS-COMPAT-2: a record missing one input is offered; the suite fails if it is reused.
  - CCS-KEY-1: an unmapped file read is added to a cached region; the suite fails if it is not detected.
  - CCS-VER-1: a timeout is turned into PASS; the suite fails if it is accepted.
- **Golden keys, where keys are involved.** These detect changes to key generation for the tested inputs only. They MUST NOT be cited as evidence of complete dependency coverage, which the differential and transitive-dependency tests provide.

The suite is versioned with the standard. A suite version names the CCS version it tests.

# 14. Registries

- **Schema registry:** every schema, its versions, and their adapters.
- **Key-scheme registry:** every key scheme, its versions, its input selection rule, and its compatibility rules to earlier versions.
- **Allowlist registry:** key exclusions, with their reasons and reviewers.
- **Invalidation log:** C2 events, with forecast and actual cost.

Registries are append-only and signed, like records.

# 15. Governance

- **CCS-GOV-1.** CCS changes follow the same MAJOR.MINOR rule. A MINOR revision adds requirements at SHOULD strength or clarifies text. A MAJOR revision adds MUST requirements, and components get one release cycle to conform.
- **CCS-GOV-2.** Every CCS change is class C3 and requires the owner.
- **CCS-GOV-3.** Routine operation under CCS (C0 to C2) MUST NOT require any person.

# 16. Adoption path

| Phase | Scope | When |
|---|---|---|
| 1 | L1 and L3 requirements already being built for v0.1.8.2: screen hook, read-time compatibility, forecast, R4, R5, INCONCLUSIVE outcome | v0.1.8.2 |
| 2 | Conformance manifests, the conformance suite runner, the registries, the change classes in CI, input manifests on new records (D to G) | right after the v0.1.8.2 tag |
| 3 | Every component declares a level; non-conforming records lose cross-version reuse | v0.1.9 |
| 4 | CCS-1.0 frozen; conformance is a release requirement | v0.2 |

# 17. Alternatives considered

| Alternative | Reason not chosen |
|---|---|
| Informal guidelines in a plans document | Not testable; drifts; this is the failure that led to tonight's incident |
| Version numbers as identity | Misses content changes under the same version, and forces recomputation across identical code |
| Conformance by review only | Depends on a person; CCS-CONF-2 makes it mechanical |
| One level for all components | Imposes record and compatibility machinery on checks that never store results |
