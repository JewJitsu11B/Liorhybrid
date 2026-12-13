# custodes

*Quis custodiet ipsos custodes?* A verification stack and SOP for proof-carrying scientific computation.
Python computes, a Lean kernel certifies, and every gate in the pipeline is tested against planted
violations.

Status: plan only. See [`docs/PLAN.md`](docs/PLAN.md).

## Repository status

This folder is self-contained and is meant to become its own repository. It currently lives inside
Liorhybrid, which is also its first target. To extract it with its history:

```
git subtree split --prefix=custodes -b custodes-main
git push <new-remote> custodes-main:main
```

Nothing in this folder may reference a path outside it. Targets are described in `targets/*.toml`.
