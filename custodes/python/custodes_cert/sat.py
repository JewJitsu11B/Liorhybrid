"""Untrusted producer for the Boolean certificates (family F3b, field `B`).

Reads DIMACS and LRAT text, runs the pinned SAT tooling (CaDiCaL 3.1.1 writing DRAT, drat-trim `2e3b2dc0`
converting it to LRAT; `tools/sat/pins.toml`) and trims a proof to the steps the empty clause depends on.
Nothing here is trusted: the Lean kernel checks every step of whatever is emitted (`Rup.check`), and
`python/check_sat.py` re-checks the proof with its own unit propagation. The pins make a run reproducible,
not sound.

Binaries: `$CUSTODES_SAT_BIN` if set, else `~/.cache/custodes/sat/bin` (where `tools/sat/build_solvers.sh`
puts them). Deletion lines of the LRAT are dropped (keeping more clauses available as hints is sound).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

Clause = list[int]
Step = tuple[int, Clause, list[int]]


class SatToolError(RuntimeError):
    """The SAT tooling is missing or did not produce a refutation."""


def read_dimacs(text: str) -> tuple[int, list[Clause]]:
    """(nvars from the `p cnf` header, clauses). A clause ends at its 0."""
    nvars = -1
    out: list[Clause] = []
    cur: Clause = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("c"):
            continue
        if s.startswith("p"):
            t = s.split()
            if len(t) != 4 or t[1] != "cnf":
                raise ValueError(f"bad DIMACS header {s!r}")
            nvars = int(t[2])
            continue
        for tok in s.split():
            v = int(tok)
            if v == 0:
                out.append(cur)
                cur = []
            else:
                cur.append(v)
    if cur:
        raise ValueError("the last clause has no terminating 0")
    if nvars < 0:
        raise ValueError("no `p cnf` header")
    return nvars, out


def write_dimacs(nvars: int, clauses: list[Clause], comments: list[str] | None = None) -> str:
    out = [f"c {c}" for c in comments or []]
    out.append(f"p cnf {nvars} {len(clauses)}")
    out.extend(" ".join(map(str, c)) + " 0" for c in clauses)
    return "\n".join(out) + "\n"


def read_lrat(text: str, nclauses: int, trim: bool = True) -> list[Step]:
    """The addition steps up to the first empty clause, deletions dropped; with `trim`, only the steps the
    empty clause depends on (through hints), in id order."""
    steps: dict[int, tuple[Clause, list[int]]] = {}
    order: list[int] = []
    empty = None
    for line in text.splitlines():
        t = line.split()
        if not t or t[1] == "d":
            continue
        nums = [int(x) for x in t[1:]]
        z = nums.index(0)
        sid = int(t[0])
        if sid in steps:
            raise ValueError(f"step id {sid} appears twice")
        steps[sid] = (nums[:z], nums[z + 1:-1])
        order.append(sid)
        if z == 0:
            empty = sid
            break
    if empty is None:
        raise ValueError("the LRAT text derives no empty clause")
    if not trim:
        return [(s, *steps[s]) for s in order]
    core: set[int] = set()
    stack = [empty]
    while stack:
        s = stack.pop()
        if s in core or s not in steps:
            continue
        core.add(s)
        stack.extend(h for h in steps[s][1] if h > nclauses)
    return [(s, *steps[s]) for s in sorted(core)]


def sat_bin() -> Path:
    env = os.environ.get("CUSTODES_SAT_BIN")
    return Path(env) if env else Path.home() / ".cache" / "custodes" / "sat" / "bin"


def solve(nvars: int, clauses: list[Clause], bindir: Path | None = None, timeout: int = 600) -> list[Step]:
    """Refute the CNF with the pinned producer and return the trimmed LRAT steps."""
    return read_lrat(solve_text(nvars, clauses, bindir, timeout), len(clauses))


def solve_text(nvars: int, clauses: list[Clause], bindir: Path | None = None, timeout: int = 600) -> str:
    """Refute the CNF with the pinned producer and return drat-trim's LRAT text. Raises SatToolError when a
    tool is missing, the CNF is satisfiable, or no proof comes out."""
    b = bindir or sat_bin()
    cad, dt = b / "cadical", b / "drat-trim"
    for t in (cad, dt):
        if not t.is_file() or not os.access(t, os.X_OK):
            raise SatToolError(f"{t} not found (build it with tools/sat/build_solvers.sh, or set CUSTODES_SAT_BIN)")
    with tempfile.TemporaryDirectory(prefix="custodes-sat-") as td:
        d = Path(td)
        (d / "f.cnf").write_text(write_dimacs(nvars, clauses))
        r = subprocess.run([str(cad), "--binary=false", "-q", str(d / "f.cnf"), str(d / "f.drat")],
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode == 10:
            raise SatToolError("the CNF is satisfiable (CaDiCaL exit 10)")
        if r.returncode != 20:
            raise SatToolError(f"CaDiCaL exit {r.returncode}: {r.stdout[-300:]}{r.stderr[-300:]}")
        r = subprocess.run([str(dt), str(d / "f.cnf"), str(d / "f.drat"), "-L", str(d / "f.lrat")],
                           capture_output=True, text=True, timeout=timeout)
        if "s VERIFIED" not in r.stdout or not (d / "f.lrat").exists():
            raise SatToolError(f"drat-trim did not verify: {r.stdout[-300:]}")
        return (d / "f.lrat").read_text()


def have_tools(bindir: Path | None = None) -> bool:
    b = bindir or sat_bin()
    return all((b / t).is_file() for t in ("cadical", "drat-trim"))


def satisfies(true_vars: set[int], clauses: list[Clause]) -> bool:
    """The assignment making exactly `true_vars` true satisfies every clause (evaluation only)."""
    return all(any((x in true_vars) if x > 0 else (-x not in true_vars) for x in c) for c in clauses)
