#!/usr/bin/env python3
"""Run the F0 and Q.marg_lower planted faults through every layer, check their condition tags, and the sabotage.

    python tools/f0_faults.py [--lean] [--sabotage] [--only ID[,ID...]]

Without flags (seconds, no Lean): every fault in python/faults/f0/faults.toml and python/faults/marginal/
faults.toml has a current sha256 (re-sealed, so only the mathematics can refuse it); a fault naming "schema" is
refused by the decoder for its named reason, any other fault decodes; a fault naming "recheck" is refused by
its Python re-check (python/check_certs.py, python/check_marginal.py --certs) with a FAIL line holding the named
reason. The condition tags (python/faults/conditions.toml) are checked against tools/condition_eval.py: each
math fault breaks exactly the conditions its tag names, and each base certificate it was made from breaks none.

--lean      also the kernel route (custodes_cert.run: decide +kernel on the emitted file): every fault naming
            "kernel" is REJECTed; every schema fault is an ERROR whose reason starts with "schema:".
--sabotage  each re-check is copied to a *_sabotage_tmp file outside the checkout (tools/sabotage_tmp.py) with
            one condition weakened; the copy must accept the fault aimed at that condition (so the fault suite
            catches the sabotage); the copy is deleted. With --lean also two Lean checkers: checkMonoid without the right identity law and
            checkKernel without x != 0, each shown to accept its fault while the real checker refuses it.

Every fault is put to every re-check that names it, one at a time, each time by a script run from its first line in
a fresh namespace; the runs share this process, so sympy and numpy are loaded once and not once per fault. For each
script one refusal is also taken from a process of its own, and the two answers must be the same.

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "python"
sys.path.insert(0, str(PY))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from custodes_cert import emit, run as crun, schema, specs  # noqa: E402
from custodes_cert import api  # noqa: E402  (importing it registers every family's specs)
from tools import fault_conditions  # noqa: E402
from tools.condition_eval import SPECS as EVAL_SPECS, broken  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402  (names and place of the sabotage copies)

sbt.refuse_in(ROOT)

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("f0_faults.py needs Python 3.11+ (tomllib)")

SOURCES = ["python/faults/f0/faults.toml", "python/faults/marginal/faults.toml", "python/faults/alone/faults.toml",
           "python/faults/evolution/faults.toml",
           "python/faults/imaging/faults.toml"]
RECHECK_ARGS = {v: list(api.PY_RECHECK_ARGS[k]) for k, v in api.PY_RECHECKS.items() if k in api.PY_RECHECK_ARGS}
npass = nfail = 0


def ok(name: str, cond: bool, detail: str = "") -> None:
    global npass, nfail
    if cond:
        npass += 1
        print(f"ok   {name}")
    else:
        nfail += 1
        print(f"FAIL {name}{': ' + detail if detail else ''}")


def recheck_args(script: Path) -> list[str]:
    return RECHECK_ARGS.get(script.name.replace(f"_{sbt.tag()}_sabotage_tmp", ""), [])


def recheck_process(script: Path, file: Path) -> tuple[int, str]:
    """(exit code, output) of the re-check `script` on `file`, in a process of its own."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, str(script), *recheck_args(script), str(file)], capture_output=True, text=True,
                       env=env, timeout=600, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


@functools.lru_cache(maxsize=None)
def code_of(script: Path, _written: int) -> CodeType:
    return compile(script.read_bytes(), str(script), "exec", dont_inherit=True)


def recheck(script: Path, file: Path) -> tuple[int, str]:
    """What `recheck_process` answers, without a new interpreter: the script runs from its first line as __main__ in
    a fresh namespace, with its own argv and first sys.path entry; an exception is exit code 1 and its traceback."""
    main_mod = ModuleType("__main__")
    main_mod.__file__ = str(script)
    saved = sys.modules["__main__"], sys.argv, sys.path
    out, rc = io.StringIO(), 0
    sys.modules["__main__"], sys.argv = main_mod, [str(script), *recheck_args(script), str(file)]
    sys.path = [str(script.parent), *sys.path]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                exec(code_of(script, script.stat().st_mtime_ns), main_mod.__dict__)
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else int(e.code is not None)
            except Exception:
                rc = 1
                traceback.print_exc()
    finally:
        sys.modules["__main__"], sys.argv, sys.path = saved
    return rc, out.getvalue()


def recheck_script(spec_id: str) -> Path:
    """The Python re-check of the spec's family: check_certs.py for F0, else api.PY_RECHECKS."""
    fam = api.family(spec_id)
    return PY / ("check_certs.py" if fam == "F0" else api.PY_RECHECKS[fam])


def schema_error(cert: dict[str, Any]) -> str | None:
    try:
        specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
    except schema.SchemaError as e:
        return str(e)
    return None


def load_faults() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for src in SOURCES:
        for f in toml_loads((ROOT / src).read_text(encoding="utf-8"))["fault"]:
            out.append((src, f))
    return out


def cert_of(src: str, f: dict[str, Any]) -> dict[str, Any]:
    c: dict[str, Any] = json.loads(((ROOT / src).parent / f["file"]).read_text(encoding="utf-8"))
    return c


BASES = ["python/examples/inverse.json", "python/examples/det.json", "python/examples/det_pivot.json",
         "python/examples/nullity_hodge.json", "python/examples/unitary.json", "python/examples/spin_boost.json",
         "python/examples/monoid_z4.json", "python/examples/singular.json",
         "python/corpus/marginal/sixty_forty_lower.json", "python/corpus/marginal/three_margins_lower.json",
         "python/corpus/marginal/xor_lower.json"]


def python_layers() -> None:
    compared: set[str] = set()      # the scripts whose in-process answer was held against a process of its own
    specs_decl, tags = fault_conditions.load(ROOT)
    tag_of = {(t["source"], t["fault"]): t for t in tags}
    for b in BASES:
        c = json.loads((ROOT / b).read_text(encoding="utf-8"))
        ok(f"evaluator: base {b} breaks no condition", broken(c) == set(), str(broken(c)))
    for src, f in load_faults():
        c = cert_of(src, f)
        fid = f["id"]
        ok(f"fault {fid}: sha256 is current (the corruption, not tampering, must be caught)",
           schema.digest(c) == c["sha256"])
        err = schema_error(c)
        t = tag_of.get((src, fid))
        ok(f"fault {fid}: tagged in conditions.toml", t is not None)
        decl = {x["name"]: x for x in specs_decl.get(f["spec_id"], {}).get("condition", [])}
        if "schema" in f["refused_by"]:
            ok(f"fault {fid}: schema refuses ({f['reason_schema']!r})",
               err is not None and f["reason_schema"] in err, str(err))
            if t is not None:
                ok(f"fault {fid}: its tag names form conditions only", bool(t["breaks"]) and
                   all(decl.get(n, {}).get("kind") == "form" for n in t["breaks"]), str(t["breaks"]))
        else:
            ok(f"fault {fid}: decodes, so the value corruption reaches the kernel", err is None, str(err))
            got = broken(c) if c["spec_id"] in EVAL_SPECS else None
            if t is not None and got is not None:
                ok(f"fault {fid}: breaks exactly its tagged conditions {sorted(t['breaks'])}",
                   got == set(t["breaks"]), f"evaluator finds {sorted(got)}")
        if "recheck" in f["refused_by"]:
            script = recheck_script(f["spec_id"])
            rc, out = recheck(script, (ROOT / src).parent / f["file"])
            if script.name not in compared:
                compared.add(script.name)
                alone = recheck_process(script, (ROOT / src).parent / f["file"])
                ok(f"{script.name}: the same answer in a process of its own ({fid})", alone == (rc, out),
                   f"{alone} against {(rc, out)}"[:600])
            fails = [ln for ln in out.splitlines() if ln.startswith("FAIL")]
            hit = any(f["reason_recheck"] in ln for ln in fails)
            ok(f"fault {fid}: {script.name} refuses ({f['reason_recheck']!r})", rc == 1 and hit,
               out.strip()[-300:])
            print(f"     {fid} recheck lines: {fails[:3]}")


def lean_layer(only: set[str]) -> None:
    for src, f in load_faults():
        if only and f["id"] not in only:
            continue
        c = cert_of(src, f)
        t0 = time.time()
        v = crun.run_cert(c, timeout=900)
        dt = time.time() - t0
        if "kernel" in f["refused_by"]:
            # The kernel's own refusal of `Eq.refl true : check = true` ("(kernel) application type mismatch") is
            # a REJECT when the kernel then proves the negation (custodes_cert.run.settle_failure).
            ok(f"kernel fault {f['id']}: REJECT ({dt:.1f} s) [{v.get('cause', '')}]",
               v["verdict"] == "REJECT", f"{v['verdict']}: {str(v.get('reason'))[:300]}")
        elif "schema" in f["refused_by"]:
            ok(f"kernel route {f['id']}: ERROR before the kernel ({dt:.1f} s)",
               v["verdict"] == "ERROR" and str(v.get("reason", "")).startswith("schema:"), str(v.get("reason")))


# ---------------------------------------------------------------- sabotage
# (label, script, [(original text, weakened text)], the fault the weakened copy must now accept)
RECHECK_SABOTAGE: list[tuple[str, str, list[tuple[str, str]], str]] = [
    ("inverse: A B = 1 not tested", "check_certs.py",
     [("Am * B == sp.eye(Am.rows))", "True)"), ("B == Am.inv())", "True)")], "f0_inv_entry_off"),
    # the claim and the witness both compare d (the witness through prod U_ii), so both are weakened
    ("det: d not compared", "check_certs.py", [('.det(method="bareiss") == q(d["d"]))', ' is not None)'),
                                               ('* prod_u == q(d["d"]))', '* prod_u is not None)')], "f0_det_d_off"),
    # k and r are compared by the claim and by the witness k + r = n; a fault whose N, P, Q, R are all sound
    ("nullity: k and r not compared", "check_certs.py",
     [('len(Am.nullspace()) == d["k"])', "True)"), ('Am.rank() == d["r"])', "True)"), ("k + r == n)", "True)")],
     "f0_null_dims_short"),
    ("unitary: A A^H not tested", "check_certs.py",
     [("sp.simplify(Am * Am.H - sp.eye(Am.rows)) == sp.zeros(Am.rows))", "True)")], "f0_unit_row_doubled"),
    ("spin: Lambda from M with M^H on the left", "check_certs.py",
     [("(SIG[m] * M * SIG[n] * M.H)", "(SIG[m] * M.H * SIG[n] * M)")], "f0_spin_lambda_of_inverse"),
    ("spin: det M not tested", "check_certs.py", [("sp.simplify(M.det()) == 1)", "True)")], "f0_spin_det_minus_one"),
    ("monoid: right identity dropped", "check_certs.py", [("T[e][a] == a == T[a][e]", "T[e][a] == a")],
     "f0_mon_right_zero"),
    ("monoid: associativity dropped", "check_certs.py",
     [("all(T[T[a][b]][c] == T[a][T[b][c]] for a in range(n) for b in range(n) for c in range(n))", "True")],
     "f0_mon_not_assoc"),
    ("singular: x != 0 dropped", "check_certs.py", [("any(v != 0 for v in x))", "True)")], "f0_sing_x_zero"),
    ("singular: A x = 0 dropped", "check_certs.py", [("Am * x == sp.zeros(Am.rows, 1))", "True)")],
     "f0_sing_wrong_vector"),
    # v0.1.9 step 0 integration, D4: the witness re-checks of check_certs.py
    ("witness: L unit lower not tested", "check_certs.py",
     [("    n = Lm.rows\n    return all(", "    n = Lm.rows\n    return True or all(")], "f0_pd_l_diag_two"),
    ("witness: L U = P A not tested", "check_certs.py", [("Lm * Um == PA)", "True)")], "f0_det_lu_true_claim"),
    ("witness: A = L D L^H not tested", "check_certs.py",
     [("sp.expand(Lm * sp.diag(*dv) * Lm.H - a0) == sp.zeros(a0.rows, a0.cols))", "True)")], "f0_pd_ldl_mismatch"),
    ("witness: B A = 1 not tested", "check_certs.py", [("Bm * Am == sp.eye(Am.cols))", "True)")],
     "f0_us_b_not_left_inverse"),
    ("witness: P N = 1 not tested", "check_certs.py", [("P * N == sp.eye(k))", "True)")], "f0_null_pn_scaled"),
    ("marg_lower: dual value not compared", "check_marginal.py", [("if dot(y, q) != got:", "if False:")],
     "marg_lower_dual_suboptimal"),
    ("marg_lower: dual feasibility not tested", "check_marginal.py", [("if not dual_ok:", "if False:")],
     "marg_lower_dual_infeasible"),
    ("marg_lower: attainer value not compared", "check_marginal.py", [("if dot(cf, p) != got:", "if False:")],
     "marg_lower_attain_not_optimal"),
]


def sabotage_recheck() -> None:
    faults = load_faults()
    for label, script, edits, must_pass in RECHECK_SABOTAGE:
        src = (PY / script).read_text(encoding="utf-8")
        ok(f"sabotage [{label}]: every target text is present exactly once", all(src.count(o) == 1 for o, _ in edits))
        tmp = sbt.outside(script.removesuffix(".py"))
        weak = src
        for o, nw in edits:
            weak = weak.replace(o, nw)
        try:
            tmp.write_text(sbt.stub(weak, PY / script), encoding="utf-8", newline="\n")
            leaked: list[str] = []
            for s, f in faults:
                if "recheck" not in f["refused_by"] or recheck_script(f["spec_id"]).name != script:
                    continue
                rc, _ = recheck(tmp, (ROOT / s).parent / f["file"])
                if rc == 0:
                    leaked.append(str(f["id"]))
            ok(f"sabotage [{label}]: caught, the weakened re-check accepts {leaked} (expected {must_pass})",
               must_pass in leaked)
        finally:
            tmp.unlink(missing_ok=True)
        ok(f"sabotage [{label}]: temporary copy deleted", not tmp.exists())


LEAN_SABOTAGE = {
    "f0_mon_right_zero": """import Custodes
open Custodes.Finite
/-- SABOTAGE: checkMonoid without the right identity law. -/
def checkMonoidSab {{n : ℕ}} (T : Fin n → Fin n → Fin n) (e : Fin n) : Bool :=
  decide ((∀ abc : Fin n × Fin n × Fin n, T (T abc.1 abc.2.1) abc.2.2 = T abc.1 (T abc.2.1 abc.2.2))
    ∧ ∀ a : Fin n, T e a = a)
{defs}
theorem sab : checkMonoidSab T e = true := by decide +kernel
theorem real : checkMonoid T e = false := by decide +kernel
""",
    "f0_sing_x_zero": """import Custodes
open Custodes.Cert Matrix
/-- SABOTAGE: checkKernel without x != 0. -/
def checkKernelSab {{n : ℕ}} (A : Matrix (Fin n) (Fin n) ℚ) (x : Fin n → ℚ) : Bool := decide (A *ᵥ x = 0)
{defs}
theorem sab : checkKernelSab A x = true := by decide +kernel
theorem real : checkKernel A x = false := by decide +kernel
""",
}


def sabotage_lean() -> None:
    faults = {f["id"]: (s, f) for s, f in load_faults()}
    for fid, tmpl in LEAN_SABOTAGE.items():
        s, f = faults[fid]
        c = cert_of(s, f)
        sp_ = cast("specs.TypedSpec[Any]", specs.get(c["spec_id"]))
        defs = "\n".join(sp_.lean_defs(sp_.decode(c["data"])))
        src = tmpl.format(defs=defs)
        path = ROOT / ".work" / "certs" / sbt.name(f"F0_{fid}", ".lean")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.write_text(src, encoding="utf-8", newline="\n")
            t0 = time.time()
            r = subprocess.run(crun.lean_cmd() + [str(path)], cwd=ROOT / "lean", capture_output=True, text=True,
                               timeout=900)
            log = r.stdout + r.stderr
            ok(f"sabotage [Lean, {fid}]: caught, the weakened checker accepts it while the real one refuses it "
               f"({time.time() - t0:.1f} s)", r.returncode == 0 and "error" not in log, log[:600])
        finally:
            path.unlink(missing_ok=True)
        ok(f"sabotage [Lean, {fid}]: temporary file deleted", not path.exists())


LSHAPE = "theorem lshape : shapeLU L U dU = true := by decide +kernel"


def sabotage_emitter() -> None:
    """D3: the Q.det intlist route without its shapeLU check on the stated L must let f0_det_l_diag_ignored through
    (the elimination rows alone never read L's diagonal), while the real emitted file is refused by the kernel."""
    faults = {f["id"]: (s, f) for s, f in load_faults()}
    s, f = faults["f0_det_l_diag_ignored"]
    c = cert_of(s, f)
    src, result = emit.emit(c, None, "intlist", None)
    ok("sabotage [emitter, det intlist without shapeLU]: the check is emitted exactly once", src.count(LSHAPE) == 1)
    path = ROOT / ".work" / "certs" / sbt.name("F0_det_intlist_no_lshape", ".lean")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(src.replace(LSHAPE, "") + f"\n#print axioms {result}\n", encoding="utf-8", newline="\n")
        t0 = time.time()
        r = subprocess.run(crun.lean_cmd() + [str(path)], cwd=ROOT / "lean", capture_output=True, text=True,
                           timeout=900)
        log = r.stdout + r.stderr
        ok(f"sabotage [emitter, det intlist without shapeLU]: caught, the weakened route accepts "
           f"f0_det_l_diag_ignored ({time.time() - t0:.1f} s)", r.returncode == 0 and "error" not in log, log[:600])
    finally:
        path.unlink(missing_ok=True)
    ok("sabotage [emitter, det intlist without shapeLU]: temporary file deleted", not path.exists())


def main(argv: list[str]) -> int:
    t0 = time.time()
    only: set[str] = set()
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    python_layers()
    if "--lean" in argv:
        lean_layer(only)
    if "--sabotage" in argv:
        sabotage_recheck()
        if "--lean" in argv:
            sabotage_lean()
            sabotage_emitter()
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
