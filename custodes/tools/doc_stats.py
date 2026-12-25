"""Keep the self-test statistics in the documents in step with the last self-test run.

The documents (README.md, docs/SELFTEST.md) state how many certificates the self-test bundles, how many
corrupted copies it plants and what the reference run measured. Those numbers change whenever a family adds
certificates or corruptions; typed by hand, they go stale (they did: README and SELFTEST.md said 11 and
about 750 long after the self-test had 28 and 1,901). This tool reads the numbers from the self-test's own
results file and from the bundled certificate folder, never from memory, and compares them with every place
tools/doc_stats.toml lists.

    python tools/doc_stats.py            check only: exit 1 and list every stale number
    python tools/doc_stats.py --static   the same without a results file, in under a second: the counts come from the
                                         bundled certificates and the self-test's own list of corrupted copies, a
                                         measured time or date is not judged, and a tracked document that names
                                         another version than pyproject.toml's as the current one is stale too (the
                                         preflight of a release run asks this, before any step)
    python tools/doc_stats.py --fix      rewrite the stale passages, rebuild what depends on them, refresh copies

What depends on a passage is declared in tools/doc_stats.toml: a [[pdf]] is rebuilt from Markdown
(tools/md2pdf.py); a [[paper]] (a draft of the field manual or the novelty review) is a LaTeX source whose PDF
and Markdown edition tools/tex2md.py rebuilds. A released edition (docs/manual/errata/released.toml) is never a
target: it is frozen and corrected only through tools/errata.py, so an [[entry]] file or [[paper]] src under a
released edition's src or released_src is refused when the config is loaded (exit 2). A [[mirror]] is a copy kept
elsewhere (the papers and the Mathifesto in the
project's top folder), checked on every run and refreshed by --fix, with relative links in a Markdown copy
re-pointed so they still resolve. A passage marked `dated` (one that states the date of a measurement) is
rewritten only together with a changed number in the same file, so a rerun on a later day with the same
numbers changes nothing.

The runner runs it with --fix as the step `docstats`, after the self-test, so a battery leaves the documents
current and the change shows in `git diff` for review. Guards (exit 1, nothing written):
  * the results file must come from a passing self-test of the current bundle: its count of known-correct
    certificates must equal the number of bundled certificates on disk, so a stale results file is refused;
  * a guarded count may only grow: if the bundle or the corruption pool shrank, that is a finding to
    investigate, not a number to copy into the documents.
Exit codes: 0 current (or fixed), 1 stale or refused, 2 setup error (a config targeting a released edition, no
results file, or a tool missing that a rebuild needs: pdflatex, lualatex, bibtex, pandoc, poppler).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gates.common import toml_loads  # noqa: E402

CERTS = ROOT / "python" / "custodes_cert" / "selftest_certs"
RELEASED = ROOT / "docs" / "manual" / "errata" / "released.toml"

# The family of a bundled certificate, read from its file name. A name that fits none is refused, so a new family is
# named in the documents and never counted as algebra.
ALGEBRA = frozenset({"det", "det_pivot", "inverse", "monoid_z4", "nullity_hodge", "posdef", "posdef_qi", "singular",
                     "spin_boost", "unique_solve", "unitary"})
FAMILY_PREFIXES = (("lp", "lp_"), ("games", "game_"), ("voting", "vote_"), ("marginal", "marg_"),
                   ("coalitions", "coop_"), ("moderation", "mod_"), ("sat", "sat_"), ("sat", "arrow_"),
                   ("imaging", "img_"))


MEASURED = "\0"   # stands for a time or a date that only a run can give; matches any text in its place
# a document that says which version is the current one: a row of a release table, or a sentence
_V = r"\**`?v?(?P<v>\d+(?:\.\d+){2,3})`?\**"
_NEW = r"(?:current|latest|newest)"
_REL = rf"{_NEW}\s+(?:(?:PyPI|published|public)\s+)?(?:version|release)\b"
# whose version it is: this package's, never "the latest release of ruff"
_OURS = r"(?:\s+(?:on\s+(?:PyPI|GitHub)|of\s+(?:the\s+package|this\s+package|Custod\w+(?:\s+Scientiam)?)))*"
_CELL = rf"[ \t*_]*(?:the\s+)?(?:{_REL}|{_NEW}){_OURS}[ \t*_:]*"
CURRENT = tuple(re.compile(p, re.I | re.M) for p in (
    rf"^\|\s*{_V}\s*\|[^\n]*\((?:[^()\n]*,\s*)?current\)",
    rf"{_V}(?:\s+\([^)]*\))?\s+is\s+(?:now\s+|still\s+|currently\s+)?(?:the\s+)?{_NEW}\b",
    rf"\b{_REL}{_OURS}[\s,:(*_\[]*(?:is\s+|of\s+)?(?:now\s+)?{_V}",
    rf"\b{_NEW}[ \t*_]*:[ \t*_\[]*{_V}",
    rf"{_V},\s+(?:now\s+|still\s+)?(?:the\s+)?{_REL}(?!\s+(?:until|then|before|at\s+(?:the|that)\s+time)\b)",
    rf"{_V}\s*\((?:[^()\n]*,\s*)?(?:the\s+)?(?:{_REL}|{_NEW})(?:,[^()\n]*)?\)",
    rf"\|{_CELL}\|[ \t]*{_V}[ \t]*\|",
    rf"^[ \t]*\|[ \t]*{_V}[ \t]*\|(?:[^\n]*\|)?{_CELL}\|"))


def num(n: int) -> str:
    return f"{n:,}"


def families(names: list[str]) -> dict[str, int]:
    """How many of the bundled certificates belong to each family."""
    out = {"algebra": 0, **{f: 0 for f, _ in FAMILY_PREFIXES}}
    unknown: list[str] = []
    for n in names:
        fam = "algebra" if n in ALGEBRA else next((f for f, p in FAMILY_PREFIXES if n.startswith(p)), None)
        if fam is None:
            unknown.append(n)
        else:
            out[fam] += 1
    if unknown:
        raise SystemExit(f"refused: bundled certificates of no known family: {', '.join(unknown)}; name the family in "
                         "tools/doc_stats.py and in the README entry of tools/doc_stats.toml")
    return out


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
    total, accept, refuse = int(s["certificates"]), int(s["should_accept"]), int(s["should_refuse"])
    chk = s["layers"]["check"]
    return {
        "bundled": len(bundled), **{f"bundled_{f}": n for f, n in families(bundled).items()},
        "corrupted": total - len(bundled), "total": total, "should_accept": accept, "should_refuse": refuse,
        "still_true": accept - len(bundled), "false_accepts": int(chk["false_accepts"]),
        "false_rejects": int(chk["false_rejects"]), "seconds10": int(round(float(s["seconds"]) / 10) * 10),
        # LaTeX spellings (thousands separator {,}) and the date of the run, from the results file
        "should_refuse_tex": num(refuse).replace(",", "{,}"), "corrupted_tex": num(total - len(bundled)).replace(",", "{,}"),
        "date_short": time.strftime("%-d %b", time.gmtime(results.stat().st_mtime)),
        "date_med": time.strftime("%-d %b %Y", time.gmtime(results.stat().st_mtime)),
        "date_long": time.strftime("%-d %B %Y", time.gmtime(results.stat().st_mtime)),
    }


def static_stats() -> dict[str, Any]:
    """The counts of `stats` without a run: the bundle on disk, the corrupted copies the self-test makes of it, and
    those it lists as still true. What only a run can say (its time, its date) is MEASURED."""
    sys.path.insert(0, str(ROOT / "python"))
    from custodes_cert import selftest
    names = sorted(CERTS.glob("*.json"))
    if not names:
        raise SystemExit(f"refused: no bundled certificate in {CERTS}")
    copies = still = 0
    for p in names:
        for _, label, _ in selftest.variants(json.loads(p.read_text(encoding="utf-8"))):
            copies += 1
            still += selftest.still_true(p.stem, label) is not None
    n, refuse = len(names), copies - still
    return {"bundled": n, **{f"bundled_{f}": k for f, k in families([p.stem for p in names]).items()},
            "corrupted": copies, "total": n + copies, "should_accept": n + still, "should_refuse": refuse,
            "still_true": still, "false_accepts": 0, "false_rejects": 0, "seconds10": MEASURED,
            "should_refuse_tex": num(refuse).replace(",", "{,}"), "corrupted_tex": num(copies).replace(",", "{,}"),
            "date_short": MEASURED, "date_med": MEASURED, "date_long": MEASURED}


def same_counts(template: str, st: dict[str, Any], text: str) -> bool:
    """Whether `text` is the passage with the right counts, whatever it says about the time or date of the run."""
    want = render(template, {**st, "seconds10": MEASURED, "date_short": MEASURED, "date_med": MEASURED,
                             "date_long": MEASURED})
    return re.fullmatch(re.escape(want).replace(re.escape(MEASURED), r"[\w ,]+?"),
                        re.sub(r"\s+", " ", text)) is not None


def version_problems(root: Path, skip: list[str]) -> list[str]:
    """Tracked Markdown files that name a version as the current one which pyproject.toml does not have. `skip` holds
    the folders whose texts speak for their own date (released editions, plans, drafts) and copies of them."""
    m = re.search(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    if m is None:
        raise ConfigError(f"setup error: no version in {root / 'pyproject.toml'}")
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "*.md"], capture_output=True, text=True,
                       check=False)
    if r.returncode != 0 or not r.stdout:
        raise ConfigError(f"setup error: git lists no document in {root}: {r.stderr.strip()[-200:]}")
    out: list[str] = []
    for f in r.stdout.split("\0"):
        if not f or any(f == s or f.startswith(s.rstrip("/") + "/") for s in skip) or not (root / f).is_file():
            continue
        t = (root / f).read_text(encoding="utf-8", errors="replace")
        for line, v in sorted({(t.count("\n", 0, x.start("v")) + 1, x["v"]) for p in CURRENT for x in p.finditer(t)}):
            if v != m[1]:
                out.append(f"{f}:{line} names {v} as the current version; pyproject.toml has {m[1]}")
    return out


class ConfigError(Exception):
    """The config cannot be used as written (exit 2, a setup error)."""


def released_folders(registry: Path = RELEASED) -> list[tuple[str, str]]:
    """(folder, edition) for every released edition's `src` and `released_src` in the errata registry."""
    if not registry.is_file():
        raise ConfigError(f"setup error: {registry} not found; docstats cannot tell which editions are released")
    eds: list[dict[str, Any]] = toml_loads(registry.read_text(encoding="utf-8")).get("edition", [])
    out: list[tuple[str, str]] = []
    for ed in eds:
        for key in ("src", "released_src"):
            folder = ed.get(key)
            if isinstance(folder, str) and folder:
                out.append((posixpath.normpath(folder), str(ed.get("paper", "?"))))
    return out


def _within(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + "/")


def released_targets(cfg: dict[str, Any], registry: Path = RELEASED) -> list[str]:
    """Every [[entry]] file and [[paper]] src of `cfg` that lies under (or contains) a released edition."""
    folders = released_folders(registry)
    bad: list[str] = []
    targets = [str(e.get("file", "")) for e in cfg.get("entry", [])] + \
              [str(p.get("src", "")) for p in cfg.get("paper", [])]
    for t in targets:
        n = posixpath.normpath(t.replace("\\", "/"))
        if any(_within(n, f) or _within(f, n) for f, _ in folders):
            bad.append(t)
    return sorted(set(bad))


def load_config(config: Path, registry: Path = RELEASED) -> dict[str, Any]:
    """Read the docstats config; refuse one that would edit or rebuild a released edition.

    Released editions (docs/manual/errata/released.toml) are frozen: a wrong number in one is corrected through
    tools/errata.py (docs/ERRATA_SOP.md), and the living document is the next draft. An [[entry]] or [[paper]]
    on a released edition is a setup error, so the config cannot reintroduce the edit (pull request 79).
    """
    cfg: dict[str, Any] = toml_loads(config.read_text(encoding="utf-8"))
    bad = released_targets(cfg, registry)
    if bad:
        raise ConfigError("\n".join(f"docstats: {b} is a released edition; correct it through tools/errata.py"
                                    for b in bad))
    return cfg


def render(template: str, st: dict[str, Any]) -> str:
    return template.format(**{k: num(v) if isinstance(v, int) else v for k, v in st.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--fix", action="store_true", help="rewrite stale passages (and rebuild the PDF)")
    ap.add_argument("--results", type=Path, default=ROOT / "custodiet-selftest-results.json",
                    help="the self-test results file (default: the one the runner's self-test step writes)")
    ap.add_argument("--config", type=Path, default=ROOT / "tools" / "doc_stats.toml")
    ap.add_argument("--static", action="store_true",
                    help="check the counts against the bundle, without a self-test run, and the version named as current")
    a = ap.parse_args(argv)
    if a.static and a.fix:
        ap.error("--static only checks; --fix needs the results file of a self-test run")
    old_version: list[str] = []
    try:
        cfg = load_config(a.config)
        if a.static:
            skip = [str(x) for x in cfg.get("versions", {}).get("skip", [])]
            old_version = version_problems(ROOT, skip + [m_["dst"] for m_ in cfg.get("mirror", [])])
    except ConfigError as bad_config:
        print(bad_config)
        return 2
    if not a.static and not a.results.exists():
        print(f"setup error: {a.results} not found; run the self-test first")
        return 2
    try:
        st = static_stats() if a.static else stats(a.results)
    except SystemExit as refused:
        print(refused)
        return 1
    entries: list[dict[str, Any]] = cfg["entry"]
    texts: dict[str, str] = {}
    stale: list[str] = []
    stale_files: set[str] = set()
    # undated passages first: a dated passage changes only with a number in the same file
    for e in sorted(entries, key=lambda e: bool(e.get("dated"))):
        f: str = e["file"]
        t = texts.setdefault(f, (ROOT / f).read_text(encoding="utf-8"))
        ms = list(re.finditer(e["pattern"], t))
        if len(ms) != 1:
            print(f"setup error: {f}: pattern {e['id']} matches {len(ms)} times, expected exactly once")
            return 2
        m = ms[0]
        want = render(e["template"], st)
        # a time or a date alone never makes a passage stale (a static check knows neither); a wrong count beside it does
        if m.group(0) == want or ((a.static or (e.get("dated") and f not in stale_files))
                                  and same_counts(e["template"], st, m.group(0))):
            continue
        want = want.replace(MEASURED, "...")
        guard: str | None = e.get("guard")
        if guard and "n" in m.groupdict():
            old = int(m.group("n").replace(",", "").replace("{", "").replace("}", ""))
            if st[guard] < old:
                print(f"refused: {f} [{e['id']}]: {guard} would fall from {old:,} to {st[guard]:,}; a shrinking "
                      "self-test is a finding, not a statistic. Nothing written.")
                return 1
        stale.append(f"{f} [{e['id']}]: {m.group(0)!r} -> {want!r}")
        stale_files.add(f)
        texts[f] = t[:m.start()] + want + t[m.end():]
    mirrors: list[dict[str, str]] = cfg.get("mirror", [])
    for s_ in old_version + stale:
        print(("FIXED " if a.fix else "STALE ") + s_)
    if stale and not a.fix:
        print("docstats: stale; run `python tools/doc_stats.py --fix`")
        return 1
    if old_version:
        print("docstats: a document names another version than pyproject.toml's as the current one; edit the text")
        return 1
    if stale:
        for f, t in texts.items():
            if (ROOT / f).read_text(encoding="utf-8") != t:
                (ROOT / f).write_text(t, encoding="utf-8")
        rc = rebuild(cfg, stale_files, a.config)
        if rc:
            return rc
    # mirrors: checked on every run, refreshed by --fix (after any rebuild above)
    off = [m_ for m_ in mirrors
           if not (ROOT / m_["dst"]).exists() or (ROOT / m_["dst"]).read_bytes() != mirror_text(m_)]
    for m_ in off:
        print(("FIXED " if a.fix else "STALE ") + f"copy {m_['dst']} differs from {m_['src']}")
        if a.fix:
            (ROOT / m_["dst"]).write_bytes(mirror_text(m_))
    if off and not a.fix:
        print("docstats: stale copies; run `python tools/doc_stats.py --fix`")
        return 1
    if not stale and not off:
        print(f"docstats: current ({len(entries)} passages, {len(mirrors)} copies; {st['bundled']} bundled, "
              f"{st['corrupted']:,} corrupted, 0 of {st['should_refuse']:,} through)")
        return 0
    print(f"docstats: {len(stale)} passage(s) and {len(off)} copies updated; review with `git diff`")
    return 0


def mirror_text(m: dict[str, str]) -> bytes:
    """The bytes the copy must hold: the source, with relative links re-pointed when it is Markdown."""
    src = ROOT / m["src"]
    data = src.read_bytes()
    if not m["src"].endswith(".md"):
        return data
    prefix = Path(os.path.relpath(src.parent, (ROOT / m["dst"]).parent)).as_posix()
    if prefix == ".":
        return data

    def fix(t: str) -> str:
        if re.match(r"([a-z][a-z0-9+.-]*:|#|/)", t):
            return t
        return f"{prefix}/{t}"
    text = data.decode("utf-8")
    text = re.sub(r"(\]\()([^)\s]+)", lambda mm: mm.group(1) + fix(mm.group(2)), text)
    text = re.sub(r'((?:src|href)=")([^"]+)', lambda mm: mm.group(1) + fix(mm.group(2)), text)
    return text.encode("utf-8")


def rebuild(cfg: dict[str, Any], changed: set[str], config: Path = ROOT / "tools" / "doc_stats.toml") -> int:
    """Rebuild every [[pdf]] and [[paper]] whose source changed (a [[paper]] from its recipe in `config`)."""
    for p in cfg.get("pdf", []):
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
    for p in cfg.get("paper", []):
        if not any(f.startswith(p["src"] + "/") for f in changed):
            continue
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "tex2md.py"), "--paper", p["id"],
                            "--config", str(config)], capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            print(f"{'setup error' if r.returncode == 2 else 'error'}: rebuilding {p['pdf']} and {p['md']} failed: "
                  f"{out[-400:]}")
            return r.returncode
        print(f"FIXED {p['pdf']} and {p['md']} rebuilt ({out[-200:]})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
