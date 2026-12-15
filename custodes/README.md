# Custodiet Scientiam

*Quis custodiet ipsos custodes?* A proof-carrying verification stack for scientific reasoning.
*Custodiet scientiam*: it will guard knowledge. Formerly named custodes; that name survives in internal
identifiers (the `custodes/` folder in Liorhybrid, the `custodes-*` crates, `import custodes_cert`,
`CUSTODES_ROOT`), and `custodes` still works as a command alias. Brand notes: [`docs/brand/BRAND.md`](docs/brand/BRAND.md).

A verification stack and SOP for proof-carrying scientific computation.
Python computes, a Lean kernel certifies, and every gate in the pipeline is tested against planted
violations.

Status: Phase 0 (gates) and Phase 1 (exact certificates; the algebras of the target) in place. Every
accepted proof, with its closure, is replayed by Lean's kernel and the independent kernel nanoda (G3).
Plan: [`docs/PLAN.md`](docs/PLAN.md). Reports: [`docs/P0_REPORT.md`](docs/P0_REPORT.md), [`docs/P1_REPORT.md`](docs/P1_REPORT.md).

```
python3 custodes/run_gates.py      # G8 first, then each target's declared gates (G1–G7)
(cd custodes/python && python3 -m custodes_cert.run examples/det.json)   # one certificate → ACCEPT/REJECT/ERROR
```

The eight gates (details in [`docs/PLAN.md`](docs/PLAN.md)):

| Gate | Name |
|---|---|
| G1 | Forbidden-token scan |
| G2 | Axiom audit |
| G3 | Independent replay |
| G4 | Statement registry |
| G5 | Certificate acceptance and corruption suite |
| G6 | Python checks |
| G7 | Reproducibility pins |
| G8 | Meta-gate (the gates on the gates) |

## Install

```
pip install custodiet-scientiam            # the `custodiet` command + the custodes_cert Python package
pip install "custodiet-scientiam[fast]"    # also python-flint, for faster exact linear algebra
```

Wheels are prebuilt for Linux (x86_64, aarch64) and Windows (x64), so no Rust compiler is needed.
macOS is not prebuilt yet: there pip builds from source, which needs a Rust toolchain. Before the first PyPI release, or for an unreleased commit, build from source
(needs a Rust toolchain): `pip install "git+https://github.com/JewJitsu11B/custodiet-scientiam"`. Rust users can
instead run `cargo install --git https://github.com/JewJitsu11B/custodiet-scientiam custodes-cli`.

A pip install covers `custodiet cert validate` and `custodiet cert recheck`, which need nothing else.
Kernel checks (`custodiet cert check`, `custodiet gate ...`, `python -m custodes_cert.run`) also need a
clone of this repository with its Lean project built (`cd lean && lake exe cache get && lake build`,
via [elan](https://github.com/leanprover/elan)); point at it with `--root DIR` or `CUSTODES_ROOT`, or
run from inside it. Releases: [`.github/workflows/pypi.yml`](.github/workflows/pypi.yml).

Licence: PolyForm Noncommercial 1.0.0, noncommercial research use only; commercial terms to be
determined. See [`LICENSE.md`](LICENSE.md).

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

Repository map: [`REPO_MAP.md`](REPO_MAP.md) ([PDF](REPO_MAP.pdf)), kept current by a pre-commit hook
(enable once per clone with `git config core.hooksPath .githooks`) and checked in CI. Paper and
verification standard: [`docs/paper_standard/PAPER_STANDARD.md`](docs/paper_standard/PAPER_STANDARD.md),
a copy of Liorhybrid's. Plain-language introduction: [`ELI15.md`](ELI15.md).
