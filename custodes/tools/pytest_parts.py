"""Split the pytest suite into parts of about equal measured time (v0.1.8.2, optimization F2).

The suite (tests/test_*.py, minus the lean_kernel tests, which every part deselects) runs as N runner steps at
once instead of one process; no new dependency (pytest-xdist is not installed, and nothing is installed into the
venv). The partition is computed, never stored: from the current file list and the measured seconds per file in
tools/pytest_durations.json, longest file first onto the part with the least time so far (ties: the lower part,
then the file name), so every file is in exactly one part, a new file joins a part at the median measured time,
and the beartype step can recompute the partition to check that the parts together ran the whole suite.

As a script: python tools/pytest_parts.py [N] prints each part's files and estimated seconds."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
DURATIONS = ROOT / "tools" / "pytest_durations.json"
PARTS = 6        # as many as steps.toml has steps beartype_partK (tests/test_pytest_parts.py compares them)


def test_files(root: Path = ROOT) -> list[str]:
    """Every test file of the suite, as tests/<name> (POSIX), sorted."""
    return sorted(f"tests/{p.name}" for p in (root / "tests").glob("test_*.py"))


def durations(root: Path = ROOT) -> dict[str, float]:
    p = root / "tools" / "pytest_durations.json"
    if not p.is_file():
        return {}
    raw: object = json.loads(p.read_text(encoding="utf-8")).get("seconds", {})
    if not isinstance(raw, dict):
        return {}
    table = cast("dict[object, object]", raw)
    return {str(k): float(v) for k, v in table.items() if isinstance(v, (int, float))}


def partition(n: int, root: Path = ROOT) -> list[list[str]]:
    """The suite's files in n parts, longest measured time first onto the least-loaded part."""
    if n < 1:
        raise ValueError("n must be at least 1")
    files = test_files(root)
    secs = durations(root)
    known = [secs[f] for f in files if f in secs]
    default = statistics.median(known) if known else 1.0
    weight = {f: secs.get(f, default) for f in files}
    parts: list[list[str]] = [[] for _ in range(n)]
    load = [0.0] * n
    for f in sorted(files, key=lambda x: (-weight[x], x)):
        i = min(range(n), key=lambda j: (load[j], j))
        parts[i].append(f)
        load[i] += weight[f]
    return [sorted(p) for p in parts]


def estimate(n: int, root: Path = ROOT) -> list[float]:
    secs = durations(root)
    known = list(secs.values())
    default = statistics.median(known) if known else 1.0
    return [round(sum(secs.get(f, default) for f in p), 1) for p in partition(n, root)]


def parse_part(spec: str) -> tuple[int, int]:
    """'K/N' -> (K, N), 1 <= K <= N."""
    k_s, _, n_s = spec.partition("/")
    k, n = int(k_s), int(n_s)
    if not 1 <= k <= n:
        raise ValueError(f"part {spec!r}: need 1 <= K <= N")
    return k, n


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    n = int(args[0]) if args else PARTS
    for i, (p, s) in enumerate(zip(partition(n), estimate(n)), 1):
        print(f"part {i}/{n}: {len(p)} files, about {s:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
