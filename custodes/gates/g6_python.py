"""G6: run every Python check of the target in an isolated copy and require a clean result.

A script passes only if: exit code 0; its summary line is recognised; passed == total and
failed == 0 (and nothing "not ported"); and no line reports an individual FAIL.
An unrecognised summary is a failure: the gate cannot tell success from silence.

Left out, with a note: a transient sabotage copy (tools/sabotage_tmp.py) that a fault tool running beside this
gate writes into the folder for a moment. Both must hold: the name follows the convention in full, and git
ignores the file. A tracked file of that name, or any file outside a git checkout, is run.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import GateError, Report, Table, load_target, main_wrapper, target_arg  # noqa: E402

# (regex, kind). Groups give passed/failed/total; the PAPER_STANDARD format is first.
SUMMARIES = [
    (re.compile(r"^\s*PASS\s*=\s*(\d+)\s+FAIL\s*=\s*(\d+)\s*$"), "standard"),
    (re.compile(r"^\s*(\d+) passed, (\d+) failed(?:, (\d+) not ported)?, (\d+) total\s*$"), "pft"),
    (re.compile(r"^\s*(\d+) of (\d+) pass(?:ed)?\s*$"), "kofn"),
]
INDIVIDUAL_FAIL = re.compile(r"\bFAIL\b(?!\s*=\s*0\b)")
# <base>_<tag>_sabotage_tmp, the suffix last (tools/sabotage_tmp.py; tests/test_partition_sabotage_copies.py)
SABOTAGE_COPY = re.compile(r".+_[^_]+_sabotage_tmp")


def is_transient_copy(p: Path) -> bool:
    """True if `p` is named as a sabotage copy and git ignores it. The file may be gone already. A tracked file is
    never ignored; no git, or no checkout, means False, so the script is run."""
    if not SABOTAGE_COPY.fullmatch(p.stem):
        return False
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}   # not a calling hook's repository
    try:
        r = subprocess.run(["git", "-C", str(p.parent), "check-ignore", "-q", "--", p.name],
                           capture_output=True, timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def parse_summary(out: str) -> tuple[int, int, int, str, int] | None:
    """Return (passed, failed, total, kind) from the LAST recognised summary line, or None."""
    found: tuple[int, int, int, str, int] | None = None
    for line in out.splitlines():
        for rx, kind in SUMMARIES:
            m = rx.match(line)
            if not m:
                continue
            g = m.groups()
            if kind == "standard":
                p, f = int(g[0]), int(g[1]); found = (p, f, p + f, kind, 0)
            elif kind == "pft":
                p, f, np_, tot = int(g[0]), int(g[1]), int(g[2] or 0), int(g[3])
                found = (p, f, tot, kind, np_)
            else:
                p, tot = int(g[0]), int(g[1]); found = (p, tot - p, tot, kind, 0)
    return found


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G6")
    py: Table | None = t.cfg.get("python")
    if not py:
        raise GateError("target has no [python] section")
    src = t.root / py["dir"]
    timeout = int(py.get("timeout_s", 900))
    checks: list[str] = py["checks"]
    found = sorted({p for pat in checks for p in src.glob(pat)})
    transient = [p for p in found if is_transient_copy(p)]
    scripts = [p for p in found if p not in transient]
    if transient:
        rep.note(f"transient sabotage copies, ignored by git, not run: {', '.join(p.name for p in transient)}")
    if not scripts:
        rep.fail(f"no scripts match {py['checks']} in {py['dir']}")
    to_run = {s.name for s in scripts}

    def copies(_: str | os.PathLike[str], names: list[str]) -> list[str]:
        """Sabotage copies are not copied: one may be deleted between the listing and the copy."""
        return [n for n in names if "_sabotage_tmp" in n and n not in to_run]

    nonstandard: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "py"
        shutil.copytree(src, work, ignore=copies)   # never write into the originals
        for s in scripts:
            name = s.name
            try:
                # CUSTODES_TARGET_ROOT lets a check read (never write) target artifacts it
                # re-verifies, e.g. matrices in a generated Lean file
                env = dict(os.environ, CUSTODES_TARGET_ROOT=str(t.root))
                r = subprocess.run([sys.executable, name], cwd=work, capture_output=True,
                                   text=True, timeout=timeout, env=env)
            except subprocess.TimeoutExpired:
                rep.fail(f"{name}: timeout after {timeout}s"); continue
            out = r.stdout + r.stderr
            if r.returncode != 0:
                rep.fail(f"{name}: exit code {r.returncode}; tail: {out.strip()[-300:]!r}")
                continue
            summ = parse_summary(out)
            if summ is None:
                rep.fail(f"{name}: no recognised summary line (expected `PASS=n FAIL=0`)")
                continue
            p, f, tot, kind, notported = summ
            fails = [l for l in out.splitlines() if INDIVIDUAL_FAIL.search(l)]
            if f != 0 or p != tot or notported or tot == 0:
                rep.fail(f"{name}: passed={p} failed={f} total={tot} not_ported={notported}")
            elif fails:
                rep.fail(f"{name}: summary says {p}/{tot} but a line reports FAIL: {fails[0][:200]!r}")
            else:
                rep.note(f"{name}: {p}/{tot} passed")
            if kind != "standard":
                nonstandard.append(name)
    if nonstandard:
        rep.note(f"{len(nonstandard)} script(s) do not print the PAPER_STANDARD §7 line "
                 f"`PASS=n FAIL=m`: {', '.join(nonstandard)}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G6", gate)
