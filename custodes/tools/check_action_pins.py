"""Refuse GitHub Actions workflows that run code the repository has not fixed by content (pinning audit items 1, 6).

    python3 tools/check_action_pins.py [DIR ...]      # default: .github/workflows

Every `uses:` in every *.yml / *.yaml file of each DIR must name a 40-hex commit (`owner/repo@<sha>`, with an
optional path), a local action or reusable workflow (`./...`), or a container image by digest
(`docker://...@sha256:<64 hex>`). A branch or a tag can be moved after review, a commit cannot. Runner labels
ending in `-latest` are refused too: they move on GitHub's schedule (use `ubuntu-24.04`, `macos-15`,
`windows-2025`). Comments are ignored.

Exit 0 when every file passes, 1 with one line per finding, 2 when a DIR does not exist.
Standard library only, Python 3.10 syntax; runs on a bare CI runner."""
from __future__ import annotations

import re
import sys
from pathlib import Path

# a `uses` key at the start of a line, after "- ", or inside a flow mapping ({...}), quoted or not; the value may be
# missing on the line (YAML allows it on the next one), which is refused because it cannot be read here
USES = re.compile(r"""(?:^\s*(?:-\s+)*|[{,]\s*)(?:["']uses["']\s*:|uses\s*:(?=\s|$))\s*["']?([^"'\s#,}]*)""")
SHA_REF = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[^@]+)?@[0-9a-f]{40}$")
DOCKER_DIGEST = re.compile(r"^docker://[^@]+@sha256:[0-9a-f]{64}$")
LATEST = re.compile(r"\b(?:ubuntu|macos|windows)-latest\b")


def uncomment(line: str) -> str:
    """The line without a trailing YAML comment (a `#` at the start or after whitespace)."""
    m = re.search(r"(^|\s)#", line)
    return line[: m.start()] if m else line


def check_ref(ref: str) -> str | None:
    """Why `ref` (the value of a `uses:`) is not pinned by content, or None."""
    if ref.startswith("./"):
        return None
    if ref.startswith("docker://"):
        return None if DOCKER_DIGEST.match(ref) else "a container image not pinned by sha256 digest"
    if SHA_REF.match(ref):
        return None
    if "@" not in ref:
        return "no ref at all"
    return f"ref {ref.rsplit('@', 1)[1]!r} is not a 40-hex commit"


def check_file(path: Path) -> list[str]:
    out: list[str] = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = uncomment(raw)
        for m in USES.finditer(line):
            why = check_ref(m.group(1))
            if why is not None:
                out.append(f"{path}:{n}: uses {m.group(1)}: {why}")
        lm = LATEST.search(line)
        if lm:
            out.append(f"{path}:{n}: runner {lm.group(0)} moves on GitHub's schedule; name a fixed image")
    return out


def main(argv: list[str] | None = None) -> int:
    dirs = [Path(d) for d in (argv if argv is not None else sys.argv[1:])] or [Path(".github/workflows")]
    findings: list[str] = []
    files = 0
    for d in dirs:
        if not d.is_dir():
            print(f"error: {d} is not a folder")
            return 2
        for p in sorted([*d.glob("*.yml"), *d.glob("*.yaml")]):
            files += 1
            findings += check_file(p)
    for f in findings:
        print(f"FAIL  {f}")
    print(f"action pins: {files} workflow files, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
