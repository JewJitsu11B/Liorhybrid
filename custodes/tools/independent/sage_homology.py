#!/usr/bin/env python3
"""Independent homology check of the repo's simplicial and Delta-complexes, computed by SageMath.

Runs in the project's 3.14t venv and never imports Sage. It reads the complexes from the repo's own
files as text, sends each one as JSON on stdin to tools/independent/sage_worker.py running under
tools/sage/sage.sh -python (SageMath 10.10 from the pinned micromamba env), and compares Sage's
groups with the groups the repo claims, each claim located at its file:line.

Complexes (all re-read from file text; nothing from the repo is imported):
  smith_chain      Delta-complex RP2, boundary maps bd1, bd2 (python/check_smith.py)
  smith_cochain_py Delta-complex RP2, coboundaries d0, d1 (python/check_smith.py)
  smith_cochain_lean  the same coboundaries as stated in lean/Custodes/Matrix/Smith.lean
  rp2_simplicial   6-vertex RP2, triangle list (lean/Custodes/Matrix/RP2Simplicial.lean)
  cp2              Kuhnel-Banchoff CP2, 36 facets (lean/Custodes/Topology/CP2/Data.lean)
  hp2              Brehm-Kuhnel HP2, 490 facets (python/data/hp2_cert.json)
Mod 2 groups are not claimed by the repo; they are derived from the integer claims by universal
coefficients and checked because the RP2 torsion is a mod 2 phenomenon.

Planted faults (tools/independent/fixtures/sage/*.json) mutate one complex each; every fault must
make at least one claim disagree (or Sage must reject the data), else the fault counts as FAIL.

Usage: sage_homology.py [--result FILE] [--no-hp2] [--no-faults]
Prints one line per claim and fault, then PASS=<n> FAIL=<m>; exit 0 iff FAIL=0.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, TypedDict

if sys.version_info >= (3, 13):     # sys._is_gil_enabled exists from 3.13 (the type target is 3.10)
    assert not sys._is_gil_enabled(), "expected the free-threaded build with the GIL off"

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ else HERE.parents[1]
SAGE_SH = HERE.parent / "sage" / "sage.sh"
WORKER = HERE / "sage_worker.py"
FIXTURES = HERE / "fixtures" / "sage"

F_SMITH_PY = "python/check_smith.py"
F_SMITH_LEAN = "lean/Custodes/Matrix/Smith.lean"
F_RP2S = "lean/Custodes/Matrix/RP2Simplicial.lean"
F_RP2S_PY = "python/check_rp2_simplicial.py"
F_CP2 = "lean/Custodes/Topology/CP2/Data.lean"
F_HP2 = "python/data/hp2_cert.json"
F_PROJ_PY = "python/check_projplanes.py"
F_TEX = "docs/explainer/gluing_obstructions.tex"

class Tally:
    npass = 0
    nfail = 0


TALLY = Tally()
READ: dict[str, str] = {}


def ok(cond: bool, msg: str) -> bool:
    if cond:
        TALLY.npass += 1
        print(f"PASS {msg}")
    else:
        TALLY.nfail += 1
        print(f"FAIL {msg}")
    return cond


def text(rel: str) -> str:
    if rel not in READ:
        READ[rel] = (ROOT / rel).read_text(encoding="utf-8")
    return READ[rel]


def line_of(rel: str, pattern: str) -> int | None:
    """1-based line of the first match of `pattern` (regex) in file `rel`, or None."""
    for i, ln in enumerate(text(rel).splitlines(), 1):
        if re.search(pattern, ln):
            return i
    return None


# ---------------------------------------------------------------- extraction (text only)
def smith_py_matrices() -> dict[str, list[list[int]]]:
    """d0, d1, bd1, bd2 from the `name = sp.Matrix([...])` lines of check_smith.py."""
    out: dict[str, list[list[int]]] = {}
    for name in ("d0", "d1", "bd1", "bd2"):
        m = re.search(rf"^[ \t]*{name} = sp\.Matrix\((\[.*?\])\)", text(F_SMITH_PY), re.M)
        if m is None:
            raise ValueError(f"{F_SMITH_PY}: no `{name} = sp.Matrix(...)` line")
        out[name] = [[int(x) for x in row] for row in ast.literal_eval(m.group(1))]
    return out


def lean_matrix(rel: str, name: str) -> list[list[int]]:
    m = re.search(rf"def {name} : Matrix \(Fin (\d+)\) \(Fin (\d+)\) ℤ := !!\[(.*?)\]", text(rel))
    if m is None:
        raise ValueError(f"{rel}: no matrix {name}")
    r, c = int(m.group(1)), int(m.group(2))
    rows = [[int(x) for x in row.split(",")] for row in m.group(3).split(";")]
    if len(rows) != r or any(len(row) != c for row in rows):
        raise ValueError(f"{rel}: {name} is not {r}x{c}")
    return rows


def rp2_triangles() -> list[list[int]]:
    m = re.search(r"Triangles \(sorted\): (.*?)\.\n", text(F_RP2S))
    if m is None:
        raise ValueError(f"{F_RP2S}: no `Triangles (sorted):` line")
    return [list(t) for t in ast.literal_eval("[" + m.group(1) + "]")]


def cp2_facets() -> list[list[int]]:
    m = re.search(r"^def facets : List \(List ℕ\) := (\[.*\])$", text(F_CP2), re.M)
    if m is None:
        raise ValueError(f"{F_CP2}: no `def facets` line")
    return [list(f) for f in ast.literal_eval(m.group(1))]


def hp2_facets() -> list[list[int]]:
    return [list(f) for f in json.loads(text(F_HP2))["facets"]]


# ---------------------------------------------------------------- claims
class Group(TypedDict):
    rank: int
    torsion: list[int]


class Claim(TypedDict):
    complex: str
    kind: str
    deg: int
    want: Group
    src: tuple[str, str]
    note: str
    id: str
    at: str | None


_ComplexBase = TypedDict("_ComplexBase", {"kind": str, "from": str})     # "from" is a keyword


class Complex(_ComplexBase, total=False):
    facets: list[list[int]]
    degree: int
    differentials: dict[str, list[list[int]]]


Z: Group = {"rank": 1, "torsion": []}
Z0: Group = {"rank": 0, "torsion": []}
Z2: Group = {"rank": 0, "torsion": [2]}
F2: Group = {"rank": 1, "torsion": []}


def claims() -> list[Claim]:
    """Each claim: complex, group kind, degree, expected group, and where the repo states it.
    `src` is (file, regex locating the statement); its line is looked up in the current file text,
    so a claim whose statement has disappeared fails instead of passing silently."""
    C: list[Claim] = []

    def add(cx: str, kind: str, deg: int, want: Group, src: tuple[str, str], note: str = "") -> None:
        C.append({"complex": cx, "kind": kind, "deg": deg, "want": want, "src": src, "note": note,
                  "id": "", "at": None})     # id is set below, at in main()

    # Delta-complex RP2: H^1 = 0 and H^2 = Z/2 (Smith.lean), H_1 = Z/2 (check_smith.py)
    for cx in ("smith_chain",):
        add(cx, "homology_ZZ", 1, Z2, (F_SMITH_PY, r"rp2: H₁ torsion = \[2\]"))
        add(cx, "cohomology_ZZ", 1, Z0, (F_SMITH_LEAN, r"^theorem rp2_H1_zero"))
        add(cx, "cohomology_ZZ", 2, Z2, (F_SMITH_LEAN, r"^theorem rp2_H2_torsion :"))
        for k in range(3):
            add(cx, "homology_GF2", k, F2, (F_SMITH_LEAN, r"^theorem rp2_H2_torsion :"),
                "derived by universal coefficients")
    for cx in ("smith_cochain_py", "smith_cochain_lean"):
        # these are cochain complexes, so Sage's `homology` of them is the cohomology claimed
        add(cx, "homology_ZZ", 1, Z0, (F_SMITH_LEAN, r"^theorem rp2_H1_zero"))
        add(cx, "homology_ZZ", 2, Z2, (F_SMITH_LEAN, r"^theorem rp2_H2_torsion :"))
    # simplicial RP2
    cx = "rp2_simplicial"
    add(cx, "cohomology_ZZ", 0, Z, (F_RP2S_PY, r"connected \(H⁰ = ℤ"))
    add(cx, "cohomology_ZZ", 1, Z0, (F_RP2S, r"^theorem rp2s_H1_zero"))
    add(cx, "cohomology_ZZ", 2, Z2, (F_RP2S, r"^theorem rp2s_H2_torsion"))
    add(cx, "homology_ZZ", 1, Z2, (F_RP2S_PY, r"H₁ = ℤ/2 \(SNF of ∂₂\)"))
    add(cx, "homology_ZZ", 2, Z0, (F_RP2S_PY, r"H₂\(ℤ\) = 0"))
    for k in range(3):
        add(cx, "homology_GF2", k, F2, (F_RP2S, r"^theorem rp2s_H2_torsion"), "derived by universal coefficients")
        add(cx, "cohomology_GF2", k, F2, (F_RP2S, r"^theorem rp2s_H2_torsion"), "derived by universal coefficients")
    # CP2: H^0..H^4 = Z,0,Z,0,Z (Lean, one theorem per degree); integral homology free, Betti 1,0,1,0,1
    for k, g in enumerate([Z, Z0, Z, Z0, Z]):
        add("cp2", "cohomology_ZZ", k, g, (f"lean/Custodes/Topology/CP2/Deg{k}.lean", rf"^theorem cp2_H{k} :"))
        add("cp2", "homology_ZZ", k, g, (F_PROJ_PY, r"b == \[1, 0, 1, 0, 1\] and free"))
    # HP2: integral homology free with Betti 1,0,0,0,1,0,0,0,1 (Python only); the paper states the groups
    for k in range(9):
        g = Z if k in (0, 4, 8) else Z0
        add("hp2", "homology_ZZ", k, g, (F_PROJ_PY, r"betti == \[1, 0, 0, 0, 1, 0, 0, 0, 1\] and free"))
        add("hp2", "cohomology_ZZ", k, g, (F_TEX, r"The groups, \$\\mathbb\{Z\}\$ in degrees 0, 4, 8"))
    for c in C:
        c["id"] = f"{c['complex']}:{c['kind']}:{c['deg']}"
    return C


# complex id (complexes() below) -> the scope family it belongs to (steps.toml sage_homology families).
# A complex missing here is a KeyError when it runs: a new complex must be given a family deliberately.
FAMILY_OF_COMPLEX = {"smith_chain": "smith_rp2_delta", "smith_cochain_py": "smith_rp2_delta",
                     "smith_cochain_lean": "smith_rp2_delta", "rp2_simplicial": "rp2_simplicial",
                     "cp2": "cp2", "hp2": "hp2"}


def complexes() -> dict[str, Complex]:
    sm = smith_py_matrices()
    # line numbers computed outside the f-strings: a backslash inside an f-string expression is a
    # SyntaxError before Python 3.12
    bd1_at, bd2_at = line_of(F_SMITH_PY, r'^\s*bd1 = '), line_of(F_SMITH_PY, r'^\s*bd2 = ')
    d0_at, d1_at = line_of(F_SMITH_PY, r'^\s*d0 = '), line_of(F_SMITH_PY, r'^\s*d1 = ')
    tri_at = line_of(F_RP2S, r'^Triangles \(sorted\)')
    return {
        "smith_chain": {"kind": "chain", "degree": -1, "differentials": {"1": sm["bd1"], "2": sm["bd2"]},
                        "from": f"{F_SMITH_PY}:{bd1_at}-{bd2_at}"},
        "smith_cochain_py": {"kind": "chain", "degree": 1, "differentials": {"0": sm["d0"], "1": sm["d1"]},
                             "from": f"{F_SMITH_PY}:{d0_at}-{d1_at}"},
        "smith_cochain_lean": {"kind": "chain", "degree": 1,
                               "differentials": {"0": lean_matrix(F_SMITH_LEAN, "rp2δ0"),
                                                 "1": lean_matrix(F_SMITH_LEAN, "rp2δ1")},
                               "from": f"{F_SMITH_LEAN}:{line_of(F_SMITH_LEAN, r'^def rp2δ0 ')}-"
                                       f"{line_of(F_SMITH_LEAN, r'^def rp2δ1 ')}"},
        "rp2_simplicial": {"kind": "simplicial", "facets": rp2_triangles(),
                           "from": f"{F_RP2S}:{tri_at}"},
        "cp2": {"kind": "simplicial", "facets": cp2_facets(),
                "from": f"{F_CP2}:{line_of(F_CP2, r'^def facets ')}"},
        "hp2": {"kind": "simplicial", "facets": hp2_facets(), "from": f"{F_HP2} key facets"},
    }


# ---------------------------------------------------------------- Sage
def sage_cmd() -> list[str]:
    cmd = ["bash", str(SAGE_SH), "-python", str(WORKER)]
    sr = shutil.which("systemd-run")
    if sr and subprocess.run([sr, "--user", "--scope", "-q", "true"], capture_output=True).returncode == 0:
        cmd = [sr, "--user", "--scope", "-q", "-p", "MemoryMax=40G", "--"] + cmd
    return cmd


CMD: list[str] = []

# The worker's reply and the fault fixtures are JSON read from another process / a data file:
# json.loads types them as Any, and their fields are used as the formats in sage_worker.py and
# README_sage.md describe.
Reply = dict[str, Any]
Fault = dict[str, Any]


def run_sage(cid: str, cx: Complex, wants: list[str]) -> Reply:
    req: dict[str, object] = {"id": cid, "kind": cx["kind"], "want": wants}
    if "facets" in cx:
        req["facets"] = cx["facets"]
    if "degree" in cx:
        req["degree"] = cx["degree"]
    if "differentials" in cx:
        req["differentials"] = cx["differentials"]
    t = time.time()
    p = subprocess.run(CMD, input=json.dumps(req), capture_output=True, text=True)
    wall = time.time() - t
    if p.returncode != 0 or not p.stdout.strip():
        return {"id": cid, "error": f"worker exit {p.returncode}: {p.stderr.strip()[-400:]}", "groups": {},
                "wall": wall, "sage_version": None}
    rep: Reply = json.loads(p.stdout.strip().splitlines()[-1])
    rep["wall"] = wall
    return rep


def compare(cl: list[Claim], rep: Reply) -> list[tuple[Claim, bool, Group | None]]:
    out: list[tuple[Claim, bool, Group | None]] = []
    for c in cl:
        got: Group | None = rep.get("groups", {}).get(c["kind"], {}).get(str(c["deg"]),
                                                                       Z0 if not rep.get("error") else None)
        out.append((c, rep.get("error") is None and got == c["want"], got))
    return out


def fmt(g: Group | None, kind: str = "ZZ") -> str:
    if g is None:
        return "none"
    base = "F2" if kind.endswith("GF2") else "Z"
    parts = ([base] * g["rank"] if g["rank"] <= 1 else [f"{base}^{g['rank']}"]) + [f"Z/{t}" for t in g["torsion"]]
    return " + ".join(parts) or "0"


def facets_of(cx: Complex) -> list[list[int]]:
    if "facets" not in cx:
        raise KeyError("facets")
    return cx["facets"]


def differentials_of(cx: Complex) -> dict[str, list[list[int]]]:
    if "differentials" not in cx:
        raise KeyError("differentials")
    return cx["differentials"]


def apply_fault(cx_in: Complex, f: Fault) -> Complex:
    cx: Complex = json.loads(json.dumps(cx_in))     # a deep copy: same keys and value types
    if f["op"] == "replace_facet":
        facets_of(cx)[f["index"]] = f["with"]
    elif f["op"] == "drop_facet":
        del facets_of(cx)[f["index"]]
    elif f["op"] == "flip_entry":
        M = differentials_of(cx)[f["matrix"]]
        M[f["row"]][f["col"]] = -M[f["row"]][f["col"]]
    else:
        raise ValueError(f"unknown fault op {f['op']}")
    return cx


def sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--result", help="write the tool step result JSON here")
    ap.add_argument("--no-hp2", action="store_true", help="skip HP2 (its claims stay in scope, unchecked)")
    ap.add_argument("--no-faults", action="store_true")
    a = ap.parse_args()
    CMD[:] = sage_cmd()

    CL = claims()
    CX = complexes()
    version: str | None = None
    checked = 0
    ran: list[str] = []   # the complexes Sage actually computed: scope_actual.families
    for c in CL:  # every claim must still be stated where we say it is
        ln = line_of(c["src"][0], c["src"][1])
        c["at"] = f"{c['src'][0]}:{ln}" if ln else None

    for cid, cx in CX.items():
        if cid == "hp2" and a.no_hp2:
            print(f"SKIP hp2 (--no-hp2): {sum(1 for c in CL if c['complex'] == 'hp2')} claims unchecked")
            continue
        cl = [c for c in CL if c["complex"] == cid]
        wants = sorted({c["kind"] for c in cl})
        rep = run_sage(cid, cx, wants)
        ran.append(FAMILY_OF_COMPLEX[cid])
        version = version or rep.get("sage_version")
        print(f"# {cid} from {cx['from']}: f-vector {rep.get('f_vector')}, sage {rep.get('seconds')} s, "
              f"wall {rep['wall']:.1f} s, peak RSS {rep.get('peak_rss_kb')} kB"
              + (f", ERROR {rep['error']}" if rep.get("error") else ""))
        for c, good, got in compare(cl, rep):
            checked += 1
            src = c["at"] or f"{c['src'][0]} (statement NOT FOUND)"
            note = f" [{c['note']}]" if c["note"] else ""
            ok(good and c["at"] is not None,
               f"{c['id']}: sage {fmt(got, c['kind'])}, repo claims {fmt(c['want'], c['kind'])} at {src}{note}")

    faults: list[dict[str, object]] = []
    if not a.no_faults:
        for fp in sorted(FIXTURES.glob("*.json")):
            f: Fault = json.loads(fp.read_text())
            cl = [c for c in CL if c["complex"] == f["target"]]
            bad = apply_fault(CX[f["target"]], f)
            rep = run_sage(f["id"], bad, sorted({c["kind"] for c in cl}))
            res = compare(cl, rep)
            diffs = [f"{c['id']} sage {fmt(got, c['kind'])} vs claim {fmt(c['want'], c['kind'])}"
                     for c, good, got in res if not good]
            caught = bool(rep.get("error")) or bool(diffs)
            why = rep["error"] if rep.get("error") else "; ".join(diffs[:4]) + (" ..." if len(diffs) > 4 else "")
            ok(caught, f"fault {f['id']} ({fp.name}: {f['describe']}): "
                       f"{'caught' if caught else 'NOT caught'}: {why or 'all claims still agree'}")
            faults.append({"id": f["id"], "caught": caught, "why": why or "all claims still agree"})

    print(f"PASS={TALLY.npass} FAIL={TALLY.nfail}")
    if a.result:
        files = sorted({F_SMITH_PY, F_SMITH_LEAN, F_RP2S, F_RP2S_PY, F_CP2, F_HP2, F_PROJ_PY, F_TEX}
                       | {c["src"][0] for c in CL})
        result = {"tool": "sage", "interpreter": "sage", "version": version,
               "command": [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:],
               # families: the complexes actually computed (--no-hp2 drops hp2, which G8 then reports as
               # narrowed scope). The individual homology claims are counted in coverage, never listed as
               # scope items: G8 compares items as declared scope.
               "scope_actual": {"files": {f: sha256(f) for f in files},
                                "families": sorted(set(ran))},
               "coverage": {"checked": checked, "in_scope": len(CL)},
               "result": {"pass": TALLY.npass, "fail": TALLY.nfail, "exit": 0 if TALLY.nfail == 0 else 1},
               "faults": faults}
        Path(a.result).write_text(json.dumps(result, indent=1) + "\n")
    return 0 if TALLY.nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
