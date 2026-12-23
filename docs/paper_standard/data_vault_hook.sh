#!/usr/bin/env bash
# Claude Code hook: PostToolUse on Bash. When a command runs a test, check or analysis
# (check_*.py, pipeline.py, run_battery.sh, pytest, ...), record every data file it names in
# data/vault/MANIFEST.jsonl and preserve it by tier (A: in repo; B: pending private store).
# Never blocks: always exits 0. SOP: docs/paper_standard/DATA_SOP.md
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
python3 "$ROOT/tools/data_vault/vault.py" hook 2>>"$ROOT/data/vault/hook_errors.log" || true
exit 0
