#!/bin/bash
# Clippy tool step. Usage: rust/fixtures/clippy_step.sh --result FILE
# Runs `cargo clippy --locked --all-targets -- -D warnings` on the rust/ workspace with the pinned toolchain,
# then the planted fault (run_clippy_fault.sh), and writes the tool step result JSON
# (docs/plans/ALL_GREEN_PLAN.md, "Tool step result format") to FILE.
# scope_actual.files is derived, not listed: every workspace member's targets from `cargo metadata`, every .rs
# file under each target's source directory. It is cross-checked against the dep-info files rustc wrote during
# this very run (the files actually compiled); any difference is reported as a failure.
# Exit: 0 clean and fault caught, 1 lint findings or fault missed, 2 could not run.
set -u
RESULT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --result) RESULT="${2:-}"; shift 2 ;;
    *) echo "usage: $0 --result FILE" >&2; exit 2 ;;
  esac
done
[ -n "$RESULT" ] || { echo "usage: $0 --result FILE" >&2; exit 2; }
case "$RESULT" in /*) ;; *) RESULT="$PWD/$RESULT" ;; esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/.." && pwd)"   # rust/
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
PY="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}"
cd "$WS" || exit 2

VERSION="$(cargo clippy --version 2>/dev/null)" || { echo "clippy not installed for this toolchain" >&2; exit 2; }
cargo metadata --locked --no-deps --format-version 1 >"$WORK/metadata.json" || exit 2
# A private target dir so every crate is checked now and its dep-info is from this run.
CARGO_TARGET_DIR="$WORK/target" cargo clippy --locked --all-targets --message-format=json -- -D warnings \
  >"$WORK/clippy.jsonl" 2>"$WORK/clippy.stderr"
CLIPPY_RC=$?
bash "$HERE/run_clippy_fault.sh" >"$WORK/fault.txt" 2>&1   # via bash: an execute bit lost in a checkout must not hide the fault
FAULT_RC=$?

"$PY" - "$WORK" "$WS" "$RESULT" "$VERSION" "$CLIPPY_RC" "$FAULT_RC" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path

work, ws, result, version, clippy_rc, fault_rc = sys.argv[1:7]
work, ws = Path(work), Path(ws)
clippy_rc, fault_rc = int(clippy_rc), int(fault_rc)
repo = ws.parent

meta = json.loads((work / "metadata.json").read_text())
members = set(meta["workspace_members"])
in_scope, items = set(), []
for pkg in meta["packages"]:
    if pkg["id"] not in members:
        continue
    items.append(pkg["name"])
    for t in pkg["targets"]:
        src_dir = Path(t["src_path"]).parent
        in_scope.update(p.resolve() for p in src_dir.rglob("*.rs") if "target" not in p.relative_to(ws).parts)

# Files rustc actually compiled in this run: dep-info (*.d) under the private target dir.
compiled = set()
for d in (work / "target").rglob("*.d"):
    for line in d.read_text().splitlines():
        if ":" not in line or line.startswith("#"):
            continue
        for tok in line.split(":", 1)[1].split():
            p = Path(tok.replace("\\ ", " "))
            p = (p if p.is_absolute() else ws / p).resolve()   # cargo 1.100 writes workspace-relative paths
            if p.suffix == ".rs" and ws.resolve() in p.parents:
                compiled.add(p)

files_with_findings, findings = set(), []
for line in (work / "clippy.jsonl").read_text().splitlines():
    try:
        m = json.loads(line)
    except json.JSONDecodeError:
        continue
    if m.get("reason") != "compiler-message":
        continue
    msg = m["message"]
    if msg.get("level") not in ("warning", "error") or not msg.get("spans"):
        continue
    sp = next((s for s in msg["spans"] if s.get("is_primary")), msg["spans"][0])
    p = Path(sp["file_name"])
    p = (p if p.is_absolute() else ws / p).resolve()   # span file names are workspace-relative
    files_with_findings.add(p)
    code = (msg.get("code") or {}).get("code", "")
    findings.append(f"{p.relative_to(repo)}:{sp['line_start']} {code} {msg['message']}")

rel = lambda p: str(p.relative_to(repo))
files = {rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(in_scope)}
missing = sorted(rel(p) for p in in_scope - compiled)   # in a source dir but never compiled
extra = sorted(rel(p) for p in compiled - in_scope)     # compiled but outside the derived scope
checked = len(in_scope & compiled)
fail = len(files_with_findings) + len(missing) + len(extra)

fault_txt = (work / "fault.txt").read_text()
tail = " | ".join(l.strip() for l in fault_txt.splitlines()[-4:] if l.strip())[:400] or "no output"
fline = next((l for l in fault_txt.splitlines() if l.startswith("FAULT ")),
             f"FAULT clippy_needless_return caught=false why=no FAULT line (exit {fault_rc}): {tail}")
caught = fault_rc == 0 and " caught=true " in fline
why = fline.split(" why=", 1)[1] if " why=" in fline else fline

out = {
    "tool": "clippy",
    "version": version,
    "command": ["cargo", "clippy", "--locked", "--all-targets", "--", "-D", "warnings"],
    # family "clippy::default": every warn-by-default lint, made an error by -D warnings (the command above).
    # items: the workspace crates linted, from `cargo metadata` (declared in steps.toml, a fixed short list).
    "scope_actual": {"files": files, "families": ["clippy::default"], "items": sorted(items)},
    "coverage": {"checked": checked, "in_scope": len(in_scope)},
    # pass: in-scope files compiled with no finding; fail: files with a finding, plus scope mismatches.
    "result": {"pass": len((in_scope & compiled) - files_with_findings), "fail": fail, "exit": clippy_rc},
    "faults": [{"id": "clippy_needless_return", "caught": caught, "why": why}],
}
if findings or missing or extra:
    out["details"] = {"findings": findings, "not_compiled": missing, "outside_scope": extra}
Path(result).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
print(f"clippy step: {version}; files {checked}/{len(in_scope)}; findings {len(findings)}; exit {clippy_rc}; "
      f"fault caught={caught}; result -> {result}")
ok = clippy_rc == 0 and fail == 0 and checked == len(in_scope) and caught
sys.exit(0 if ok else 1)
PYEOF
