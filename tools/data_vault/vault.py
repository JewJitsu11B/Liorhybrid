#!/usr/bin/env python3
"""Data vault: record and preserve every data file used by a test, check or analysis.

Usage
  vault.py hook                      PostToolUse hook mode: reads the hook JSON on stdin
  vault.py register PATH... [--tier A|B|C] [--purpose TEXT] [--source URL]
  vault.py status                    list tier-B payloads not yet pushed to the private store
  vault.py push                      encrypt pending tier-B payloads and push them (needs config)
  vault.py verify                    re-hash every tier-A blob against the manifest
  vault.py restore SHA256 DEST       restore a tier-A blob (tier B: decrypt with your age key)

Tiers (SOP: docs/paper_standard/DATA_SOP.md)
  A  synthetic data, fixtures, aggregates. Stored in this repo, content-addressed: data/vault/A/<sha>.
  B  anything with third-party text or identifiers (scraped posts, coder files, ids). Never stored
     in this repo, which is public. Encrypted with age to the configured recipients and pushed
     to the configured private store. Unknown paths default to B (fail closed).
  C  open third-party datasets. Manifest records source, upstream commit and hashes; no copy.
Repo-tracked files are recorded as 'tracked' (git already preserves them).

The manifest data/vault/MANIFEST.jsonl is append-only and committed. It holds hashes, sizes, row
counts, field names, commands and git commits, never content.
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VAULT = ROOT / "data" / "vault"
MANIFEST = VAULT / "MANIFEST.jsonl"
CONFIG = VAULT / "config.toml"
DATA_EXT = {".jsonl", ".json", ".csv", ".tsv", ".toml", ".xlsx", ".xls", ".parquet", ".txt", ".zip",
            ".pkl", ".npy", ".npz", ".gz", ".bz2", ".xz", ".tar", ".sqlite", ".db", ".arrow", ".feather"}
MAX_A_BYTES = 50 * 1024 * 1024


def load_config() -> dict[str, Any]:
    return tomllib.loads(CONFIG.read_text()) if CONFIG.exists() else {}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(p: Path) -> dict[str, Any]:
    """Rows and field names for line-oriented formats; never content."""
    out: dict[str, Any] = {}
    try:
        if p.suffix == ".jsonl":
            n, keys = 0, set()
            with p.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.strip():
                        n += 1
                        if n <= 50:
                            try:
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    keys |= set(obj)
                            except json.JSONDecodeError:
                                pass
            out = {"rows": n, "fields": sorted(keys)}
        elif p.suffix in (".csv", ".tsv"):
            with p.open(encoding="utf-8", errors="replace") as f:
                header = f.readline().rstrip("\n")
                n = sum(1 for _ in f)
            sep = "\t" if p.suffix == ".tsv" else ","
            out = {"rows": n, "fields": header.split(sep)[:200]}
    except OSError:
        pass
    return out


def tier_for(p: Path) -> str:
    cfg = load_config()
    try:
        rel = p.resolve().relative_to(ROOT)
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(rel)],
                                 capture_output=True).returncode == 0
        if tracked:
            return "tracked"
    except ValueError:
        pass
    s = str(p.resolve())
    for rule in cfg.get("rules", []):
        if any(fnmatch.fnmatch(s, pat) for pat in rule["patterns"]):
            return str(rule["tier"])
    return "B"


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


def known() -> dict[str, dict[str, Any]]:
    """Latest manifest record per sha256."""
    out: dict[str, dict[str, Any]] = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["sha256"]] = r
    return out


def append(rec: dict[str, Any]) -> None:
    VAULT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def register(p: Path, tier: str | None = None, command: str = "", purpose: str = "", source: str = "") -> dict[str, Any]:
    p = p.resolve()
    digest = sha256(p)
    t = tier or tier_for(p)
    prev = known().get(digest)
    stored = prev.get("stored", "") if prev else ""
    if t == "A":
        size = p.stat().st_size
        if size > MAX_A_BYTES:
            t, stored = "B", "PENDING (tier A over size cap; treat as B or use LFS)"
        else:
            dest = VAULT / "A" / digest[:2] / (digest + p.suffix)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
            stored = f"repo:{dest.relative_to(ROOT)}"
    elif t == "B":
        stored = stored if stored.startswith("private:") else "PENDING"
    elif t == "C":
        stored = "external (re-fetch from source)"
    elif t == "tracked":
        stored = f"git:{p.relative_to(ROOT)}"
    rec = {"event": "use", "sha256": digest, "bytes": p.stat().st_size, "path": str(p), "tier": t, "stored": stored,
           "command": command[:500], "purpose": purpose, "source": source, "git_head": git_head(),
           "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **describe(p)}
    append(rec)
    return rec


RUNNER = re.compile(r"^(check_\w+|test_\w+|pipeline(_run)?|coverage_sim|build_benchmark|scrape|make_\w+|locality)\.py$"
                    r"|^run_battery\.sh$")
PYTHONS = re.compile(r"^python(\d(\.\d+)?)?$")
SHELLS = {"bash", "sh", "zsh"}
WRAPPERS = {"time", "nohup", "nice", "env", "exec", "command"}
PY_FLAGS_WITH_ARG = {"-X", "-W", "-c"}
# Directory arguments are scanned one level deep for these only; configs, logs and reports are not data.
DIR_SCAN_EXT = DATA_EXT - {".txt", ".toml", ".zip", ".gz", ".bz2", ".xz", ".tar"}
NOT_DATA = {"pyrightconfig.json", "package.json", "package-lock.json", "tsconfig.json", "BATTERY_REPORT.txt"}
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\b", re.S)


def _tokens(cmd: str) -> list[str]:
    """Shell tokens with control operators as separate tokens. Heredoc bodies are dropped first."""
    cmd = HEREDOC.sub(" ", cmd).replace("\n", " ; ")
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        return list(lex)
    except ValueError:  # unbalanced quotes: fall back to a plain split that still isolates operators
        return re.sub(r"(&&|\|\||[;|()<>])", r" \1 ", cmd).split()


def _is_runner(words: list[str]) -> bool:
    """True when this simple command executes a test, check or analysis runner (not merely names one)."""
    w = list(words)
    while w and (re.match(r"^[A-Za-z_]\w*=", w[0]) or w[0] in WRAPPERS):
        w.pop(0)
    if w and w[0] == "timeout":
        w = w[1:]
        while w and w[0].startswith("-"):
            w.pop(0)
        w = w[1:]  # the duration
    if not w:
        return False
    head = os.path.basename(w[0])
    if head == "pytest" or RUNNER.match(head):
        return True
    if PYTHONS.match(head) or head in SHELLS:
        k = 1
        while k < len(w) and w[k].startswith("-") and w[k] != "-":
            if PYTHONS.match(head) and w[k] == "-m":
                return k + 1 < len(w) and w[k + 1].split(".")[0] == "pytest"
            k += 2 if w[k] in PY_FLAGS_WITH_ARG else 1
        return k < len(w) and bool(RUNNER.match(os.path.basename(w[k])))
    return False


def paths_in_command(cmd: str, cwd: str) -> list[Path]:
    """Existing data files named by the pipelines of `cmd` that execute a runner.

    The command is split into pipelines at && || ; and newlines. A pipeline counts when one of its
    commands is a runner; then every file named anywhere in that pipeline counts (inputs piped in,
    arguments, redirect targets). `cd DIR` is followed so relative paths resolve as the shell does.
    """
    toks = _tokens(cmd)
    pipelines: list[list[list[str]]] = [[[]]]
    for t in toks:
        if t in ("&&", "||", ";", "&", "(", ")"):
            pipelines.append([[]])
        elif t == "|":
            pipelines[-1].append([])
        elif t in ("<", ">", ">>", "2>", "&>", ">&", "<<<"):
            continue
        else:
            pipelines[-1][-1].append(t)
    out: list[Path] = []
    for pl in pipelines:
        cmds = [c for c in pl if c]
        if len(cmds) == 1 and cmds[0][0] == "cd" and len(cmds[0]) > 1:
            d = Path(cmds[0][1]) if os.path.isabs(cmds[0][1]) else Path(cwd) / cmds[0][1]
            if d.is_dir():
                cwd = str(d)
            continue
        if not any(_is_runner(c) for c in cmds):
            continue
        for tok in (t for c in cmds for t in c):
            for part in ([tok] + tok.split("=", 1)[1:] if not tok.startswith("-") or "=" in tok else []):
                if not part or part.startswith("-"):
                    continue
                cand = Path(part) if os.path.isabs(part) else Path(cwd) / part
                try:
                    if cand.is_file() and cand.suffix in DATA_EXT and cand.name not in NOT_DATA:
                        out.append(cand)
                    elif cand.is_dir() and cand.resolve() != ROOT:
                        out += [f for f in sorted(cand.iterdir())
                                if f.is_file() and f.suffix in DIR_SCAN_EXT and f.name not in NOT_DATA][:200]
                except OSError:
                    continue
    seen: set[Path] = set()
    uniq = []
    for q in out:
        r = q.resolve()
        if r not in seen and not str(r).startswith(str(VAULT)):
            seen.add(r)
            uniq.append(r)
    return uniq


def hook() -> int:
    data = json.loads(sys.stdin.read() or "{}")
    cmd = (data.get("tool_input") or {}).get("command", "")
    if not cmd:
        return 0
    cwd = data.get("cwd") or os.getcwd()
    recs = [register(p, command=cmd) for p in paths_in_command(cmd, cwd)]
    pending = [r for r in recs if r["stored"].startswith("PENDING")]
    if pending:
        # Exit 0: never block work. The message reaches the session as hook output.
        print(json.dumps({"systemMessage": f"data vault: recorded {len(recs)} file(s); {len(pending)} tier-B "
                                           f"payload(s) PENDING private storage (see vault.py status)."}))
    return 0


def status() -> int:
    pend = {s: r for s, r in known().items() if str(r.get("stored", "")).startswith("PENDING")}
    for s, r in pend.items():
        print(f"{s[:16]}  {r['bytes']:>10}  {r.get('rows', '')!s:>7}  {r['path']}")
    print(f"{len(pend)} tier-B payload(s) pending private storage")
    return 0


def push() -> int:
    cfg = load_config()
    recips = [x for x in cfg.get("age_recipients", []) if x.startswith("age1")]
    store = cfg.get("private_store", "")
    if not recips or not store:
        print("push: configure age_recipients and private_store in data/vault/config.toml first (SOP section 4)")
        return 1
    store_dir = Path(os.path.expanduser(store))
    if not (store_dir / ".git").exists():
        print(f"push: private_store {store_dir} is not a git checkout of the private data repo")
        return 1
    n = 0
    for s, r in known().items():
        if not str(r.get("stored", "")).startswith("PENDING"):
            continue
        src = Path(r["path"])
        if not src.exists() or sha256(src) != s:
            print(f"push: {s[:16]} source missing or changed; re-register it"); continue
        dest = store_dir / "B" / s[:2] / f"{s}{src.suffix}.age"
        dest.parent.mkdir(parents=True, exist_ok=True)
        args = ["age", "-e", "-o", str(dest)] + sum((["-r", x] for x in recips), []) + [str(src)]
        subprocess.run(args, check=True)
        append({**r, "event": "stored", "stored": f"private:B/{s[:2]}/{dest.name}",
                "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        n += 1
    if n:
        subprocess.run(["git", "-C", str(store_dir), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(store_dir), "commit", "-q", "-m", f"vault: {n} encrypted payload(s)"], check=True)
        subprocess.run(["git", "-C", str(store_dir), "push", "-q"], check=False)
    print(f"push: {n} payload(s) encrypted and committed to the private store")
    return 0


def verify() -> int:
    bad = 0
    for s, r in known().items():
        st = str(r.get("stored", ""))
        if st.startswith("repo:"):
            p = ROOT / st[5:]
            if not p.exists() or sha256(p) != s:
                print(f"verify: MISMATCH {s[:16]} {p}"); bad += 1
    print(f"verify: {'OK' if not bad else f'{bad} mismatch(es)'}")
    return 1 if bad else 0


def restore(s: str, dest: str) -> int:
    for k, r in known().items():
        if k.startswith(s) and str(r.get("stored", "")).startswith("repo:"):
            shutil.copy2(ROOT / r["stored"][5:], dest)
            print(f"restored {k[:16]} -> {dest}")
            return 0
    print("restore: not a tier-A blob here; tier B: age -d -i <your key> <private store>/B/..")
    return 1


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__); return 2
    cmd = argv[0]
    if cmd == "hook":
        return hook()
    if cmd == "register":
        tier = purpose = source = None
        paths: list[str] = []
        it = iter(argv[1:])
        for a in it:
            if a == "--tier": tier = next(it)
            elif a == "--purpose": purpose = next(it)
            elif a == "--source": source = next(it)
            else: paths.append(a)
        for p in paths:
            r = register(Path(p), tier, "manual register", purpose or "", source or "")
            print(f"{r['tier']}  {r['stored']}  {r['sha256'][:16]}  {r['path']}")
        return 0
    if cmd == "status": return status()
    if cmd == "push": return push()
    if cmd == "verify": return verify()
    if cmd == "restore": return restore(argv[1], argv[2])
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
