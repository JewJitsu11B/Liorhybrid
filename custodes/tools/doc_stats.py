"""Keep the self-test statistics in the documents in step with the last self-test run.

The documents (README.md, docs/SELFTEST.md) state how many certificates the self-test bundles, how many
corrupted copies it plants and what the reference run measured. Those numbers change whenever a family adds
certificates or corruptions; typed by hand, they go stale (they did: README and SELFTEST.md said 11 and
about 750 long after the self-test had 28 and 1,901). This tool reads the numbers from the self-test's own
results file and from the bundled certificate folder, never from memory, and compares them with every place
tools/doc_stats.toml lists.

    python tools/doc_stats.py            check only: exit 1 and list every stale number
    python tools/doc_stats.py --fix      rewrite the stale passages, then rebuild docs/SELFTEST.pdf if it changed

The runner runs it with --fix as the step `docstats`, after the self-test, so a battery leaves the documents
current and the change shows in `git diff` for review. Guards (exit 1, nothing written):
  * the results file must come from a passing self-test of the current bundle: its count of known-correct
    certificates must equal the number of bundled certificates on disk, so a stale results file is refused;
  * a guarded count may only grow: if the bundle or the corruption pool shrank, that is a finding to
    investigate, not a number to copy into the documents.
Exit codes: 0 current (or fixed), 1 stale or refused, 2 setup error (no results file, no pdflatex when the PDF
must be rebuilt).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gates.common import toml_loads  # noqa: E402

CERTS = ROOT / "python" / "custodes_cert" / "selftest_certs"


def num(n: int) -> str:
    return f"{n:,}"


def stats(results: Path) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(results.read_text(encoding="utf-8"))
    s: dict[str, Any] = d["summary"]
    rows: list[dict[str, Any]] = d["results"]
    bundled = sorted(p.stem for p in CERTS.glob("*.json"))
    a_rows = [r for r in rows if r.get("family") == "A"]
    if not s.get("passed"):
        raise SystemExit(f"refused: the self-test in {results} did not pass ({s.get('bottom_line')})")
    if int(s["layers"]["check"]["false_accepts"]) or int(s["layers"]["check"]["false_rejects"]):
        raise SystemExit(f"refused: the self-test in {results} reports false accepts or rejects")
    if len(a_rows) != len(bundled):
        raise SystemExit(f"refused: {results} has {len(a_rows)} known-correct certificates but {len(bundled)} are bundled "
                         f"in {CERTS.relative_to(ROOT)}; rerun the self-test (`python -m custodes_cert.selftest`) first")
    lp = sum(1 for b in bundled if b.startswith("lp_"))
    games = sum(1 for b in bundled if b.startswith("game_"))
    total, accept, refuse = int(s["certificates"]), int(s["should_accept"]), int(s["should_refuse"])
    chk = s["layers"]["check"]
    return {
        "bundled": len(bundled), "bundled_lp": lp, "bundled_games": games, "bundled_core": len(bundled) - lp - games,
        "corrupted": total - len(bundled), "total": total, "should_accept": accept, "should_refuse": refuse,
        "still_true": accept - len(bundled), "false_accepts": int(chk["false_accepts"]),
        "false_rejects": int(chk["false_rejects"]), "seconds10": int(round(float(s["seconds"]) / 10) * 10),
    }


def render(template: str, st: dict[str, Any]) -> str:
    return template.format(**{k: num(v) if isinstance(v, int) else v for k, v in st.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--fix", action="store_true", help="rewrite stale passages (and rebuild the PDF)")
    ap.add_argument("--results", type=Path, default=ROOT / "custodiet-selftest-results.json",
                    help="the self-test results file (default: the one the runner's self-test step writes)")
    ap.add_argument("--config", type=Path, default=ROOT / "tools" / "doc_stats.toml")
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"setup error: {a.results} not found; run the self-test first")
        return 2
    try:
        st = stats(a.results)
    except SystemExit as refused:
        print(refused)
        return 1
    cfg = toml_loads(a.config.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = cfg["entry"]
    texts: dict[str, str] = {}
    stale: list[str] = []
    for e in entries:
        f: str = e["file"]
        t = texts.setdefault(f, (ROOT / f).read_text(encoding="utf-8"))
        ms = list(re.finditer(e["pattern"], t))
        if len(ms) != 1:
            print(f"setup error: {f}: pattern {e['id']} matches {len(ms)} times, expected exactly once")
            return 2
        m = ms[0]
        want = render(e["template"], st)
        if m.group(0) == want:
            continue
        guard: str | None = e.get("guard")
        if guard and "n" in m.groupdict():
            old = int(m.group("n").replace(",", ""))
            if st[guard] < old:
                print(f"refused: {f} [{e['id']}]: {guard} would fall from {old:,} to {st[guard]:,}; a shrinking "
                      "self-test is a finding, not a statistic. Nothing written.")
                return 1
        stale.append(f"{f} [{e['id']}]: {m.group(0)!r} -> {want!r}")
        texts[f] = t[:m.start()] + want + t[m.end():]
    if not stale:
        print(f"docstats: current ({len(entries)} passages; {st['bundled']} bundled, {st['corrupted']:,} corrupted, "
              f"0 of {st['should_refuse']:,} through)")
        return 0
    for s_ in stale:
        print(("FIXED " if a.fix else "STALE ") + s_)
    if not a.fix:
        print("docstats: stale; run `python tools/doc_stats.py --fix`")
        return 1
    for f, t in texts.items():
        if (ROOT / f).read_text(encoding="utf-8") != t:
            (ROOT / f).write_text(t, encoding="utf-8")
    pdfs: list[dict[str, str]] = cfg.get("pdf", [])
    changed = {s_.split(" [", 1)[0] for s_ in stale}
    for p in pdfs:
        if p["source"] not in changed:
            continue
        if shutil.which("pdflatex") is None:
            print(f"setup error: {p['source']} changed but pdflatex is missing, so {p['out']} is now stale")
            return 2
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "md2pdf.py"), str(ROOT / p["source"]),
                            str(ROOT / p["out"]), p["title"]], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"error: rebuilding {p['out']} failed: {(r.stdout + r.stderr).strip()[-400:]}")
            return 1
        print(f"FIXED {p['out']} rebuilt")
    print(f"docstats: {len(stale)} passage(s) updated; review with `git diff`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
