#!/usr/bin/env python3
"""Run the coalition corpus and its planted faults through every layer, and the sabotage checks.

    python tools/coop_faults.py [--lean] [--sabotage]

Without flags (seconds, no Lean): every corpus certificate decodes and passes python/check_core.py; every
planted fault in python/faults/coop/faults.toml is refused by each Python layer it names, for its named
reason (schema: the SchemaError text; recheck: a FAIL line of check_core.py).

--lean   also runs the Lean kernel (custodes_cert.run, decide +kernel on the emitted file, axiom audit):
         every corpus certificate must be ACCEPTed and every fault that names "kernel" REJECTed.
--sabotage
         proves the checks can fail. Each check is copied to a *_sabotage_tmp file with one condition
         weakened, the faults are run against the copy, and the copy must ACCEPT the fault aimed at that
         condition (so the fault suite catches the sabotage); the copy is then deleted. Covered: the re-check's
         strict gap, coverage, sign and blocking checks; the decoder's mask range; with --lean also the Lean
         checker's strict gap (a sabotaged copy of checkBalanced with <= in place of <).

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
        raise SystemExit("coop_faults.py needs Python 3.11+ (tomllib)")

CORPUS = PY / "corpus" / "coop"
FAULTS = PY / "faults" / "coop"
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
    ok(f"corpus: {len(corpus)} certificates", len(corpus) >= 7)
    for p in corpus:
        c = json.loads(p.read_text(encoding="utf-8"))
        err = schema_error(c)
        ok(f"corpus {p.stem}: decodes", err is None, err or "")
        ok(f"corpus {p.stem}: sidecar present", p.with_name(p.stem + ".meta.toml").is_file())
    rc, out = recheck(PY / "check_core.py", corpus)
    ok("corpus: check_core.py passes every certificate", rc == 0 and " FAIL=0" in out, out.strip()[-300:])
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
            rc, out = recheck(PY / "check_core.py", [p])
            hit = any(ln.startswith("FAIL") and f["reason_recheck"] in ln for ln in out.splitlines())
            ok(f"fault {f['id']}: check_core.py refuses ({f['reason_recheck']!r})", rc == 1 and hit, out.strip())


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
    ("strict gap weakened to >=", "bool(gap > v[N]))", "bool(gap >= v[N]))", "coop_tie_true_claim"),
    ("coverage check dropped", "all(t == 1 for t in cover))", "True)", "coop_cover_twice"),
    ("sign check dropped", "all(w >= 0 for _, w in lam))", "True)", "coop_negative_weight"),
    ("blocking check dropped", "not blocked)", "True)", "coop_alloc_blocked"),
    ("efficiency check dropped", "total(x) == v[N])", "True)", "coop_alloc_over"),
]


def sabotage_recheck() -> None:
    src = (PY / "check_core.py").read_text(encoding="utf-8")
    faults = load_faults()
    for label, old, new, must_pass in RECHECK_SABOTAGE:
        ok(f"sabotage [{label}]: the target text is present exactly once", src.count(old) == 1)
        tmp = sbt.outside("check_core")
        try:
            tmp.write_text(sbt.stub(src.replace(old, new), PY / "check_core.py"), encoding="utf-8", newline="\n")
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
    from custodes_cert import coop_specs
    orig = coop_specs.decode_lambda
    path = sbt.outside("coop_specs")
    try:
        src = (PY / "custodes_cert" / "coop_specs.py").read_text(encoding="utf-8")
        old = 'm = int_in(p[0], f"lambda[{k}] mask", 1, 1 << n)'
        ok("sabotage [decoder mask range]: target text present once", src.count(old) == 1)
        path.write_text(src.replace(old, 'm = int_in(p[0], f"lambda[{k}] mask", 0, 1 << 30)'), encoding="utf-8",
                        newline="\n")
        ns: dict[str, Any] = {"__name__": "custodes_cert." + sbt.stem("coop_specs"), "__package__": "custodes_cert"}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)  # noqa: S102
        coop_specs.decode_lambda = ns["decode_lambda"]   # the decoder in use for this check only
        c = json.loads((FAULTS / "coop_mask_out_of_range.json").read_text(encoding="utf-8"))
        ok("sabotage [decoder mask range]: caught, the weakened decoder accepts coop_mask_out_of_range",
           schema_error(c) is None)
    finally:
        coop_specs.decode_lambda = orig
        path.unlink(missing_ok=True)
    ok("sabotage [decoder mask range]: temporary copy deleted and decoder restored",
       not path.exists() and schema_error(json.loads((FAULTS / "coop_mask_out_of_range.json").read_text())) is not None)


LEAN_SABOTAGE = """import Custodes
open Custodes.Games Finset
/-- SABOTAGE: checkBalanced with the strict gap weakened to <=. -/
def checkBalancedSab {{n : ℕ}} (v lam : Finset (Fin n) → ℚ) : Bool :=
  decide (v ∅ = 0 ∧ Balanced lam ∧ v univ ≤ ∑ S, lam S * v S)
def v : Finset (Fin {n}) → ℚ := ofMasks {vs}
def lam : Finset (Fin {n}) → ℚ := lamOfList [{lam}]
theorem sab : checkBalancedSab v lam = true := by decide +kernel
theorem real : checkBalanced v lam = false := by decide +kernel
"""


def sabotage_lean() -> None:
    c = json.loads((FAULTS / "coop_tie_no_gap.json").read_text(encoding="utf-8"))
    d = c["data"]
    src = LEAN_SABOTAGE.format(n=d["n"], vs="[" + ", ".join(d["v"]) + "]",
                               lam=", ".join(f"({m}, {w})" for m, w in d["lambda"]))
    f = ROOT / ".work" / "certs" / sbt.name("Core", ".lean")
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        f.write_text(src, encoding="utf-8", newline="\n")
        r = subprocess.run(crun.lean_cmd() + [str(f)], cwd=ROOT / "lean", capture_output=True, text=True,
                           timeout=900)
        log = r.stdout + r.stderr
        ok("sabotage [Lean strict gap weakened to <=]: caught, the weakened checker accepts coop_tie_no_gap "
           "while checkBalanced refuses it", r.returncode == 0 and "error" not in log, log[:400])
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
