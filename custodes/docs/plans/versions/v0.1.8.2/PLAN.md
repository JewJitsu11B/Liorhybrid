# Plan: v0.1.8.2, a pip install that works without a clone (draft, 18 December 2026)

DRAFT, pending audits and checks. Sam, 2026-12-18: "We'll fix obvious issues first. No point testing for what is
res ipsa loquitur", then "Then run the install test." Order: v0.1.8.1 release-ready, then this point release, then
the fresh-install test as its last check, then v0.1.9 step 0.

## Evidence (stopped install test, 18 December 2026, 07:10 MST, `~/installtest-20261218/logs`)
- Works: `pip install custodiet-scientiam` 0.1.8 from a wheel in about 3 s (Linux x86_64 and aarch64, Windows),
  `pip check` clean; `custodiet --version`, `--help`, `custodiet api specs --json` (27 specs) work.
- Obvious: every command beyond the API needs a checkout holding `gates/` and `lean/` (`--root`,
  `$CUSTODES_ROOT`, or an upward search); the PyPI page's README links are relative (`REPO_MAP.md`,
  `docs/paper_standard/...`, `ELI15.md`) and do not resolve on PyPI; `gui.py` imports `tkinter` at module top.

## Scope: the obvious fixes only (LOCAL_WORKBENCH_PLAN phase 1, cut down)
1. **README links.** Absolute GitHub links for every relative link in the README that becomes the PyPI page; a
   test that fails on any relative link in the packaged long description.
2. **Lazy Tk.** `tkinter` imported inside `main()` and `App`; without Tk, one line naming the package
   (`python3-tk` on Debian and Ubuntu) and exit 2 with that reason, no traceback; `runner` and `api` never import
   it (a test imports both with `tkinter` blocked).
3. **Workspace without a clone.** `custodiet workspace init [DIR]`: writes `custodiet.toml`, `targets/` and a user
   step registry from package data (`custodes_cert/data/`), holding the steps that need no Lean. `find_root`
   accepts a workspace as well as a checkout. Lean steps in a workspace SKIP with their setup line; SKIP is never
   PASS. `custodiet gui` and `custodiet run` work in a workspace.
4. **Lean setup in one command.** `custodiet setup lean`: elan, the pinned toolchain, and `lake exe cache get`,
   online once, into `~/.cache/custodiet/lean`; afterwards a workspace's Lean steps find it. The air-gapped bundle
   (`custodiet bundle`) is NOT in this release (open decision D6 of the workbench plan; default: later).
5. **Self-test from an install.** `custodiet selftest --kernel` uses the Lean set up by item 4 when no checkout
   is present, or states exactly what is missing.
6. **Install docs.** One "Install and first run" section in the README matching items 1 to 5, in order, each
   command copy-pasteable; the same text is what the install test follows.

Not in scope: the target picker, papers as a target, local files, ports (workbench phases 2 to 4).

## Checks
- G0 with new cases: a workspace where a Lean step reports PASS without Lean must be refused; a SKIP counted as
  PASS must be refused; a no-Tk import must not traceback.
- Full pytest, mypy strict, pyright strict, cargo test (if the CLI changes), the feature audit regenerated.
- Wheel contents test: package data present in the built wheel; `steps.toml` of the checkout unchanged.
- Release as for v0.1.8.1: preflight, full battery, release key (Sam).

## Then: the fresh-install test (last check of v0.1.8.2)
Brief: `~/v018-briefs/wave3/INSTALLTEST_BRIEF.md`, run against the v0.1.8.2 wheel (from TestPyPI or the built
wheel before upload, then PyPI after release), with a separate HOME, following only the public README. Findings
classed as documentation, packaging, environment, defect, or works as documented. The 07:10 partial run's
folder is removed before the rerun.
