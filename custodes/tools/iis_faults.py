#!/usr/bin/env python3
"""Run the minimal-infeasibility corpus and its planted faults through every layer, and the sabotage checks.

    python tools/iis_faults.py [--lean] [--sabotage]

Without flags (seconds, no Lean): every corpus certificate decodes and passes python/check_lp.py; every
planted fault in python/faults/iis/faults.toml is refused by each Python layer it names, for its named
reason (schema: the SchemaError text; recheck: a FAIL line of check_lp.py).

--lean   also runs the Lean kernel (custodes_cert.run, decide +kernel on the emitted file, axiom audit):
         every corpus certificate must be ACCEPTed and every fault that names "kernel" REJECTed.
--sabotage
         proves the checks can fail. Each check is copied to a *_sabotage_tmp file with one condition
         weakened, the faults are run against the copy, and the copy must ACCEPT the fault aimed at that
         condition (so the fault suite catches the sabotage); the copy is then deleted. Covered: the re-check's
         strict b.y < 0, Farkas support, y^T A >= 0, kept-row and x >= 0 point checks; the decoder's row range;
         with --lean also the Lean checker without the deletion points (the G0 case "an IIS checker that skips
         the minimality points"), without the support check, and without the sign of y.

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "python"
sys.path.insert(0, str(PY))
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402  (unique names for the sabotage copies)
from custodes_cert import run as crun, schema, specs  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("iis_faults.py needs Python 3.11+ (tomllib)")

CORPUS = PY / "corpus" / "iis"
FAULTS = PY / "faults" / "iis"
sbt.refuse_in(ROOT)
npass = nfail = 0


def ok(name: str, cond: bool, detail: str = "") -> None:
    global npass, nfail
    if cond:
        npass += 1
        print(f"ok   {name}")
    else:
        nfail += 1
        print(f"FAIL {name}{': ' + detail if detail else ''}")


def recheck(script: Path, files: list[Path]) -> tuple[int, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, str(script), *map(str, files)], capture_output=True, text=True, env=env,
                       timeout=600)
    return r.returncode, r.stdout + r.stderr


def schema_error(cert: dict[str, Any]) -> str | None:
    """The decoder's refusal message, or None when the data decodes."""
    try:
        specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
    except schema.SchemaError as e:
        return str(e)
    return None


def load_faults() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = toml_loads((FAULTS / "faults.toml").read_text(encoding="utf-8"))["fault"]
    return out


def python_layers() -> None:
    corpus = sorted(CORPUS.glob("*.json"))
    ok(f"corpus: {len(corpus)} certificates", len(corpus) >= 8)
    for p in corpus:
        c = json.loads(p.read_text(encoding="utf-8"))
        err = schema_error(c)
        ok(f"corpus {p.stem}: decodes", err is None, err or "")
        ok(f"corpus {p.stem}: sidecar present", p.with_name(p.stem + ".meta.toml").is_file())
    rc, out = recheck(PY / "check_lp.py", corpus)
    ok("corpus: check_lp.py passes every certificate", rc == 0 and " FAIL=0" in out, out.strip()[-300:])
    for f in load_faults():
        p = FAULTS / f["file"]
        c = json.loads(p.read_text(encoding="utf-8"))
        ok(f"fault {f['id']}: sha256 is current (the corruption, not tampering, must be caught)",
           schema.digest(c) == c["sha256"])
        err = schema_error(c)
        if "schema" in f["refused_by"]:
            ok(f"fault {f['id']}: schema refuses ({f['reason_schema']!r})",
               err is not None and f["reason_schema"] in err, str(err))
        else:
            ok(f"fault {f['id']}: decodes, so the value corruption reaches the kernel", err is None, str(err))
        if "recheck" in f["refused_by"]:
            rc, out = recheck(PY / "check_lp.py", [p])
            hit = any(ln.startswith("FAIL") and f["reason_recheck"] in ln for ln in out.splitlines())
            ok(f"fault {f['id']}: check_lp.py refuses ({f['reason_recheck']!r})", rc == 1 and hit, out.strip())


def lean_layer() -> None:
    for p in sorted(CORPUS.glob("*.json")):
        t0 = time.time()
        v = crun.run_cert(json.loads(p.read_text(encoding="utf-8")), timeout=900)
        ok(f"kernel corpus {p.stem}: ACCEPT ({time.time() - t0:.1f} s, axioms {v.get('axioms')})",
           v["verdict"] == "ACCEPT", str(v.get("reason")))
    for f in load_faults():
        if "kernel" not in f["refused_by"]:
            continue
        t0 = time.time()
        v = crun.run_cert(json.loads((FAULTS / f["file"]).read_text(encoding="utf-8")), timeout=900)
        ok(f"kernel fault {f['id']}: REJECT ({time.time() - t0:.1f} s)", v["verdict"] == "REJECT",
           f"{v['verdict']}: {str(v.get('reason'))[:300]}")


# ---------------------------------------------------------------- sabotage
RECHECK_SABOTAGE: list[tuple[str, str, str, str]] = [
    # (label, original text, weakened text, the fault the weakened copy must now ACCEPT)
    ("strict b.y < 0 weakened to <=", "bool(dot(b, y) < 0)))\n    praw", "bool(dot(b, y) <= 0)))\n    praw",
     "iis_farkas_tie_zero"),
    ("Farkas support check dropped", "all(y[i] == 0 for i in range(m) if i not in R)))", "True))",
     "iis_farkas_outside_rows"),
    ("Farkas y^T A >= 0 dropped", "all(t >= 0 for t in yA)))\n    out.append((f\"{tag}: Farkas b.y",
     "True))\n    out.append((f\"{tag}: Farkas b.y", "iis_bad_farkas"),
    ("kept-row check of the points dropped", "len(x) == n and all(dot(A[i], x) <= b[i] for i in R if i != r)))",
     "True))", "iis_point_violates_kept"),
    ("x >= 0 check of the points dropped", "len(x) == n and all(t >= 0 for t in x)))", "True))",
     "iis_point_negative"),
]


def sabotage_recheck() -> None:
    src = (PY / "check_lp.py").read_text(encoding="utf-8")
    faults = load_faults()
    for label, old, new, must_pass in RECHECK_SABOTAGE:
        ok(f"sabotage [{label}]: the target text is present exactly once", src.count(old) == 1)
        tmp = sbt.outside("check_lp")
        try:
            tmp.write_text(sbt.stub(src.replace(old, new), PY / "check_lp.py"), encoding="utf-8", newline="\n")
            leaked: list[str] = []
            for f in faults:
                if "recheck" not in f["refused_by"]:
                    continue
                rc, _ = recheck(tmp, [FAULTS / f["file"]])
                if rc == 0:
                    leaked.append(str(f["id"]))
            ok(f"sabotage [{label}]: caught, the weakened re-check accepts {leaked} (expected {must_pass})",
               must_pass in leaked)
        finally:
            tmp.unlink(missing_ok=True)
        ok(f"sabotage [{label}]: temporary copy deleted", not tmp.exists())


def sabotage_schema() -> None:
    from custodes_cert import iis_specs
    orig = iis_specs.decode_rows
    path = sbt.outside("iis_specs")
    fault = FAULTS / "iis_row_out_of_range.json"
    try:
        src = (PY / "custodes_cert" / "iis_specs.py").read_text(encoding="utf-8")
        old = "not 0 <= r < m:"
        ok("sabotage [decoder row range]: target text present once", src.count(old) == 1)
        path.write_text(src.replace(old, "not 0 <= r < 1 << 30:"), encoding="utf-8", newline="\n")
        ns: dict[str, Any] = {"__name__": "custodes_cert." + sbt.stem("iis_specs"), "__package__": "custodes_cert"}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)  # noqa: S102
        iis_specs.decode_rows = ns["decode_rows"]   # the decoder in use for this check only
        ok("sabotage [decoder row range]: caught, the weakened decoder accepts iis_row_out_of_range",
           schema_error(json.loads(fault.read_text(encoding="utf-8"))) is None)
    finally:
        iis_specs.decode_rows = orig
        path.unlink(missing_ok=True)
    ok("sabotage [decoder row range]: temporary copy deleted and decoder restored",
       not path.exists() and schema_error(json.loads(fault.read_text(encoding="utf-8"))) is not None)


# Each sabotaged checker is checkIIS with one conjunct removed; it must accept the targeted fault while the real
# checkIIS refuses the same data, in the same file.
LEAN_SABOTAGE_HEAD = """import Custodes
open Matrix Custodes Custodes.IIS
/-- SABOTAGE: checkIIS without the deletion points (minimality unchecked). -/
def sabNoPoints {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (_pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup ∧ ∀ i : Fin m, (i : ℕ) ∉ rows → y i = 0) && LP.checkInfeasible A b y
/-- SABOTAGE: checkIIS without the support of y inside the rows. -/
def sabNoSupport {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup) && LP.checkInfeasible A b y && checkPoints A b (rowSet rows) rows pts
/-- SABOTAGE: checkIIS without y ≥ 0. -/
def sabNoSign {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup ∧ ∀ i : Fin m, (i : ℕ) ∉ rows → y i = 0) &&
    decide ((∀ j, 0 ≤ (y ᵥ* A) j) ∧ y ⬝ᵥ b < 0) && checkPoints A b (rowSet rows) rows pts
"""
LEAN_SABOTAGE: list[tuple[str, str]] = [("sabNoPoints", "iis_not_minimal"),
                                        ("sabNoSupport", "iis_farkas_outside_rows"),
                                        ("sabNoSign", "iis_negative_farkas_feasible")]


def _lean_case(k: int, fn: str, fid: str) -> str:
    from custodes_cert import iis_specs
    sp = iis_specs.QLpIis()
    defs = sp.lean_defs(sp.decode(json.loads((FAULTS / f"{fid}.json").read_text(encoding="utf-8"))["data"]))
    ns = f"Case{k}"
    return (f"\nnamespace {ns}\n" + "\n".join(defs) +
            f"\ntheorem sab : {fn} A b rows y pts = true := by decide +kernel\n"
            f"theorem real : checkIIS A b rows y pts = false := by decide +kernel\nend {ns}\n")


def sabotage_lean() -> None:
    src = LEAN_SABOTAGE_HEAD + "".join(_lean_case(k, fn, fid) for k, (fn, fid) in enumerate(LEAN_SABOTAGE))
    f = ROOT / ".work" / "certs" / sbt.name("IIS", ".lean")
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        f.write_text(src, encoding="utf-8", newline="\n")
        r = subprocess.run(crun.lean_cmd() + [str(f)], cwd=ROOT / "lean", capture_output=True, text=True,
                           timeout=900)
        log = r.stdout + r.stderr
        ok("sabotage [Lean: no deletion points, no support check, no sign of y]: caught, each weakened checker "
           f"accepts its fault ({', '.join(fid for _, fid in LEAN_SABOTAGE)}) while checkIIS refuses it",
           r.returncode == 0 and "error" not in log, log[:600])
    finally:
        f.unlink(missing_ok=True)
    ok("sabotage [Lean]: temporary file deleted", not f.exists())


def main(argv: list[str]) -> int:
    t0 = time.time()
    python_layers()
    if "--lean" in argv:
        lean_layer()
    if "--sabotage" in argv:
        sabotage_recheck()
        sabotage_schema()
        if "--lean" in argv:
            sabotage_lean()
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
