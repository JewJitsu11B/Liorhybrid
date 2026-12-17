"""Guard: the user-facing documents are current for a deployed version.

    python tools/release_docs_check.py --version 0.1.8

Exit 0 when every check passes, 1 otherwise (each failure printed). Checks:
- docs/status/docs_version.txt holds the version;
- README.md and ELI15.md mention the version;
- the current FM 3-21.LEAN and novelty review editions (highest revision / version present as Markdown) mention the
  version and carry no DRAFT stamp or "pending audits and checks";
- docs/manual/README.md lists both current editions.
Used by .github/workflows/custodes-release-docs.yml after the automated update, and runnable by hand.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs" / "manual"


def _latest(pattern: str, key: str) -> Path | None:
    found = []
    for p in MANUAL.glob(pattern):
        m = re.search(key, p.name)
        if m:
            found.append((tuple(int(x) for x in m.group(1).split(".")), p))
    return max(found)[1] if found else None


def problems(version: str, root: Path = ROOT) -> list[str]:
    out: list[str] = []
    vfile = root / "docs" / "status" / "docs_version.txt"
    if not vfile.is_file() or vfile.read_text(encoding="utf-8").strip() != version:
        out.append(f"{vfile.relative_to(root)} does not hold {version}")
    for rel in ("README.md", "ELI15.md"):
        p = root / rel
        if not p.is_file() or version not in p.read_text(encoding="utf-8"):
            out.append(f"{rel} does not mention {version}")
    fm = _latest("FM_3-21_LEAN_rev*.md", r"rev(\d+)\.md$")
    nv = _latest("custodiet_novelty_review_v*.md", r"_v(\d+(?:\.\d+)*)\.md$")
    index = (MANUAL / "README.md").read_text(encoding="utf-8") if (MANUAL / "README.md").is_file() else ""
    editions: list[tuple[str, Path | None]] = [("FM 3-21.LEAN", fm), ("novelty review", nv)]
    for label, ed in editions:
        if ed is None:
            out.append(f"no {label} Markdown edition found")
            continue
        text = ed.read_text(encoding="utf-8")
        if version not in text:
            out.append(f"{ed.name} (current {label}) does not mention {version}")
        if re.search(r"pending audits and checks|\bDRAFT\b", text):
            out.append(f"{ed.name} (current {label}) still carries a DRAFT stamp")
        if ed.name not in index:
            out.append(f"docs/manual/README.md does not list {ed.name}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args(argv)
    bad = problems(a.version)
    for b in bad:
        print(f"FAIL  release docs: {b}")
    print(f"release docs {a.version}: {'current' if not bad else f'{len(bad)} problem(s)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
