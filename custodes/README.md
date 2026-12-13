# custodes

*Quis custodiet ipsos custodes?* A verification stack and SOP for proof-carrying scientific computation.
Python computes, a Lean kernel certifies, and every gate in the pipeline is tested against planted
violations.

Status: Phase 0 (gates) and Phase 1 (exact certificates; the algebras of the target) in place. Every
accepted proof, with its closure, is replayed by Lean's kernel and the independent kernel nanoda (G3).
Plan: [`docs/PLAN.md`](docs/PLAN.md). Reports: [`docs/P0_REPORT.md`](docs/P0_REPORT.md), [`docs/P1_REPORT.md`](docs/P1_REPORT.md).

```
python3 custodes/run_gates.py      # G8 first, then each target's declared gates (G1–G7)
(cd custodes/python && python3 -m custodes_cert.run examples/det.json)   # one certificate → ACCEPT/REJECT/ERROR
```

## Repository status

This folder is self-contained and is meant to become its own repository. It currently lives inside
Liorhybrid, which is also its first target. To extract it with its history:

```
git subtree split --prefix=custodes -b custodes-main
git push <new-remote> custodes-main:main
```

Nothing in this folder may reference a path outside it. Targets are described in `targets/*.toml`.
