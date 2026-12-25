#!/usr/bin/env python3
"""Run the Boolean-certificate corpus (family F3b, field B), its planted faults, the heartbeat rule of G2 and the
Arrow scope rule through every layer, and the sabotage checks.

    python tools/sat_faults.py [--part python|g2] [--lean] [--sabotage]

Without flags (seconds): every corpus certificate decodes and has a sidecar; python/check_sat.py passes the
corpus (the satisfiable CNFs must be refused there, and their recorded assignments satisfy them); Z3
(tools/independent/z3_certs.py --cert) confirms every ACCEPT certificate and refutes every satisfiable one; every
planted fault in python/faults/sat/faults.toml is refused by each Python layer it names, for its named reason
(schema: the SchemaError text; recheck: a FAIL line of check_sat.py; z3: REFUTED or REFUSED), and a fault that
does not name "schema" must decode, so that its corruption reaches the kernel. The heartbeat rule of G2
(gates/g2_axioms.py, decision 4) is run on planted Lean files: a raise above the ceiling, an undeclared raise, a
value that differs from the declaration, a raise in a module that names no generator, an unlimited raise (0), each
refused for its named reason, and a declared raise within the ceiling passes. The Arrow scope rule
(specs_sat.scope_violations) flags a text citing a B.arrow_base certificate as Arrow's theorem without the reduction,
and passes the permitted citations.

G2 asks Lean where each word of a planted file stands (gates/lean_text.py), so the heartbeat rule needs the Lean
toolchain. --part g2 runs that rule alone, --part python all the rest, which needs no Lean; without --part both run.

--lean   also runs the Lean kernel (custodes_cert.run): every corpus certificate ACCEPTed, every satisfiable one and
         every fault that names "kernel" REJECTed.
--sabotage
         proves the checks can fail: each check is copied to a *_sabotage_tmp file with one condition weakened, and
         the copy must let the fault aimed at that condition through; the copy is then deleted. Covered: the
         re-check (conflict required, empty clause required, literal 0 in a step, ids increasing), the decoder
         (literal 0, ids increasing), Z3 (the unsat test), the heartbeat rule (ceiling, undeclared raise,
         generator), the scope rule; with --lean also the Lean checker (the empty-clause requirement dropped).

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "python"
Z3 = ROOT / "tools" / "independent" / "z3_certs.py"
G2 = ROOT / "gates" / "g2_axioms.py"
sys.path.insert(0, str(PY))
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402  (unique names for the sabotage copies)
from custodes_cert import run as crun, schema, specs, specs_sat  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("sat_faults.py needs Python 3.11+ (tomllib)")

CORPUS = PY / "corpus" / "sat"
SATIS = CORPUS / "satisfiable"
FAULTS = PY / "faults" / "sat"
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


def sub(args: list[str]) -> tuple[int, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=900, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def z3_verdicts(script: Path, files: list[Path]) -> dict[str, str]:
    """file stem -> CONFIRMED | REFUTED | REFUSED, from z3_certs.py --cert."""
    args = [str(script)]
    for f in files:
        args += ["--cert", str(f)]
    _, out = sub(args)
    got: dict[str, str] = {}
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] in ("CONFIRMED", "REFUTED", "REFUSED"):
            got[Path(parts[2]).stem] = parts[0]
    return got


def schema_error(cert: dict[str, Any]) -> str | None:
    try:
        specs.get(cert["spec_id"]).render(cert["data"], None, "auto")
    except schema.SchemaError as e:
        return str(e)
    return None


def load_faults() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = toml_loads((FAULTS / "faults.toml").read_text(encoding="utf-8"))["fault"]
    return out


def load(p: Path) -> dict[str, Any]:
    c: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    return c


def python_layers() -> None:
    corpus = sorted(CORPUS.glob("*.json"))
    satis = sorted(SATIS.glob("*.json"))
    ok(f"corpus: {len(corpus)} certificates, {len(satis)} satisfiable", len(corpus) == 4 and len(satis) == 4)
    for p in corpus + satis:
        c = load(p)
        err = schema_error(c)
        ok(f"corpus {p.stem}: decodes", err is None, err or "")
        side = p.with_name(p.stem + ".meta.toml")
        ok(f"corpus {p.stem}: sidecar present", side.is_file())
        meta = toml_loads(side.read_text(encoding="utf-8")) if side.is_file() else {}
        want = "REJECT" if p.parent == SATIS else "ACCEPT"
        ok(f"corpus {p.stem}: sidecar expects {want}", meta.get("expected") == want, str(meta.get("expected")))
    rc, out = sub([str(PY / "check_sat.py")])
    ok("corpus: check_sat.py passes (ACCEPTs accepted, satisfiable refused, assignments satisfy)",
       rc == 0 and " FAIL=0" in out, out.strip()[-300:])
    zv = z3_verdicts(Z3, corpus + satis)
    ok("corpus: Z3 confirms every ACCEPT certificate", all(zv.get(p.stem) == "CONFIRMED" for p in corpus), str(zv))
    ok("corpus: Z3 refutes every satisfiable CNF", all(zv.get(p.stem) == "REFUTED" for p in satis), str(zv))
    faults = load_faults()
    zf = z3_verdicts(Z3, [FAULTS / f["file"] for f in faults if "z3" in f["refused_by"]])
    for f in faults:
        p = FAULTS / f["file"]
        c = load(p)
        ok(f"fault {f['id']}: sha256 is current (the corruption, not tampering, must be caught)",
           schema.digest(c) == c["sha256"])
        err = schema_error(c)
        if "schema" in f["refused_by"]:
            ok(f"fault {f['id']}: schema refuses ({f['reason_schema']!r})",
               err is not None and f["reason_schema"] in err, str(err))
        else:
            ok(f"fault {f['id']}: decodes, so the corruption reaches the kernel", err is None, str(err))
        if "recheck" in f["refused_by"]:
            rc, out = sub([str(PY / "check_sat.py"), str(p)])
            hit = any(ln.startswith("FAIL") and f["reason_recheck"] in ln for ln in out.splitlines())
            ok(f"fault {f['id']}: check_sat.py refuses ({f['reason_recheck']!r})", rc == 1 and hit, out.strip())
        if "z3" in f["refused_by"]:
            ok(f"fault {f['id']}: Z3 {f['reason_z3']}", zf.get(p.stem) == f["reason_z3"], str(zf.get(p.stem)))


def lean_layer() -> None:
    for p in sorted(CORPUS.glob("*.json")):
        t0 = time.time()
        v = crun.run_cert(load(p), timeout=1800)
        ok(f"kernel corpus {p.stem}: ACCEPT ({time.time() - t0:.1f} s, axioms {v.get('axioms')})",
           v["verdict"] == "ACCEPT", f"{v['verdict']}: {str(v.get('reason'))[:400]}")
    for p in sorted(SATIS.glob("*.json")):
        t0 = time.time()
        v = crun.run_cert(load(p), timeout=1800)
        ok(f"kernel satisfiable {p.stem}: REJECT ({time.time() - t0:.1f} s)", v["verdict"] == "REJECT",
           f"{v['verdict']}: {str(v.get('reason'))[:400]}")
    for f in load_faults():
        if "kernel" not in f["refused_by"]:
            continue
        t0 = time.time()
        v = crun.run_cert(load(FAULTS / f["file"]), timeout=1800)
        ok(f"kernel fault {f['id']}: REJECT ({time.time() - t0:.1f} s)", v["verdict"] == "REJECT",
           f"{v['verdict']}: {str(v.get('reason'))[:400]}")


# ---------------------------------------------------------------- heartbeat rule (G2) and scope rule (G8)

def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HB_CASES: list[tuple[str, str, str | None, str | None]] = [
    # (name, the module text, its sidecar or None, the rule that must refuse it or None for a pass)
    ("declared_within", "set_option maxHeartbeats 300000 in\ntheorem t : True := trivial\n",
     'generated_by = "tools/sat/arrow_lean.py"\nmax_heartbeats = 300000\n', None),
    ("above_ceiling", "set_option maxHeartbeats 800000 in\ntheorem t : True := trivial\n",
     'generated_by = "tools/sat/arrow_lean.py"\nmax_heartbeats = 800000\n', "heartbeats-above-ceiling"),
    ("undeclared", "set_option maxHeartbeats 300000 in\ntheorem t : True := trivial\n", None,
     "heartbeats-undeclared"),
    ("undeclared_in_sidecar", "set_option maxHeartbeats 300000\ntheorem t : True := trivial\n",
     'generated_by = "tools/sat/arrow_lean.py"\n', "heartbeats-undeclared"),
    ("mismatch", "set_option maxHeartbeats 350000 in\ntheorem t : True := trivial\n",
     'generated_by = "tools/sat/arrow_lean.py"\nmax_heartbeats = 300000\n', "heartbeats-mismatch"),
    ("unlimited", "set_option maxHeartbeats 0\ntheorem t : True := trivial\n",
     'generated_by = "tools/sat/arrow_lean.py"\nmax_heartbeats = 0\n', "heartbeats-above-ceiling"),
    ("hand_written", "set_option maxHeartbeats 300000 in\ntheorem t : True := trivial\n",
     "max_heartbeats = 300000\n", "heartbeats-not-generated"),
    ("in_comment_only", "-- set_option maxHeartbeats 900000\n/- set_option maxHeartbeats 0 -/\ntheorem t : True := trivial\n",
     None, None),
]


def heartbeat_run(mod: ModuleType) -> dict[str, list[str]]:
    """case -> the failures the module's heartbeat rule reports for it."""
    ceiling = mod.load_heartbeat_policy()
    out: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="s14-hb-") as td:
        d = Path(td)
        (d / "tools" / "sat").mkdir(parents=True)
        (d / "tools" / "sat" / "arrow_lean.py").write_text("# stand-in generator\n")
        for name, text, side, _ in HB_CASES:
            f = d / f"{name}.lean"
            f.write_text(text)
            if side is not None:
                (d / f"{name}.meta.toml").write_text(side)
            fails, _notes = mod.heartbeat_findings([f], d, ceiling, ROOT / "lean")
            out[name] = list(fails)
    return out


def heartbeat_layer() -> None:
    mod = load_module(G2, "g2_axioms_s14")
    ceiling = mod.load_heartbeat_policy()
    ok(f"heartbeat policy: ceiling {ceiling} above the default 200000 and at most 4 x the largest measured "
       f"instance rounded up", 200000 < ceiling <= 400000)
    got = heartbeat_run(mod)
    for name, _t, _s, rule in HB_CASES:
        fails = got[name]
        if rule is None:
            ok(f"heartbeat case {name}: passes", not fails, "; ".join(fails))
        else:
            ok(f"heartbeat case {name}: refused as {rule}", any(x.startswith(rule + ":") for x in fails),
               "; ".join(fails) or "no failure")
    # the shipped generated modules: sidecars present, no raise
    lean = ROOT / "lean" / "Custodes" / "Social"
    fails, _ = mod.heartbeat_findings(sorted(lean.glob("*.lean")), ROOT, ceiling)
    ok("heartbeat rule on lean/Custodes/Social: no finding", not fails, "; ".join(fails))


SCOPE_CASES: list[tuple[str, str, bool]] = [
    ("as_theorem", "The certificate B.arrow_base for arrow_3x3 proves Arrow's impossibility theorem.", True),
    ("as_theorem_library", "By ArrowBase.arrow_2x3 we have Arrow's theorem for every number of voters.", True),
    ("finite_instance", "The B.arrow_base certificate arrow_3x3 states that no social welfare function for 3 voters "
                        "and 3 alternatives satisfies Pareto, IIA and non-dictatorship.", False),
    ("with_reduction", "With the reduction of Tang and Lin (2009), arrow_2x3 gives Arrow's theorem; the reduction is "
                       "cited, not certified.", False),
    ("no_certificate", "Arrow's theorem (Arrow 1951) is a classic.", False),
    ("two_paragraphs", "Arrow's theorem is classic.\n\nThe certificate arrow_3x3 is finite.", False),
]


def scope_layer(fn: Callable[[str], list[str]] | None = None) -> dict[str, bool]:
    f = fn or specs_sat.scope_violations
    res = {name: bool(f(text)) for name, text, _ in SCOPE_CASES}
    if fn is None:
        for name, _t, bad in SCOPE_CASES:
            ok(f"scope case {name}: {'flagged arrow-base-scope' if bad else 'passes'}", res[name] == bad,
               str(f(_t)))
        for sid in ("B.sat_unsat", "B.arrow_base"):
            ok(f"scope text declared for {sid}", bool(specs_sat.SCOPE.get(sid)))
    return res


# ---------------------------------------------------------------- sabotage

def sabotage_copy(src_path: Path, label: str, old: str, new: str, tmp: Path, run_one: Callable[[Path], list[str]],
                  must_pass: str, layer: str) -> None:
    src = src_path.read_text(encoding="utf-8")
    ok(f"sabotage [{label}]: the target text is present exactly once", src.count(old) == 1)
    try:
        tmp.write_text(sbt.stub(src.replace(old, new), src_path), encoding="utf-8", newline="\n")
        leaked = run_one(tmp)
        ok(f"sabotage [{label}]: caught, the weakened {layer} lets {must_pass} through (got {leaked})",
           must_pass in leaked)
    finally:
        tmp.unlink(missing_ok=True)
    ok(f"sabotage [{label}]: temporary copy deleted", not tmp.exists())


RECHECK_SABOTAGE: list[tuple[str, str, str, str]] = [
    ("conflict requirement dropped", "        if not conflict:\n", "        if False:\n", "sat_hint_short"),
    ("empty clause requirement dropped", "    if not empty:\n", "    if False:\n", "sat_no_empty"),
    ("literal 0 in a step accepted", "            if not is_int(x) or x == 0:\n                return f\"form: literal 0",
     "            if not is_int(x):\n                return f\"form: literal 0", "sat_step_literal_zero"),
    ("ids need not increase", "        if s[0] <= last:\n", "        if s[0] < last:\n", "sat_id_reused"),
]


def sabotage_recheck() -> None:
    faults = [f for f in load_faults() if "recheck" in f["refused_by"]]

    def run_one(tmp: Path) -> list[str]:
        return [str(f["id"]) for f in faults if sub([str(tmp), str(FAULTS / f["file"])])[0] == 0]

    for label, old, new, must_pass in RECHECK_SABOTAGE:
        sabotage_copy(PY / "check_sat.py", label, old, new, sbt.outside("check_sat"), run_one, must_pass,
                      "re-check")


def sabotage_schema() -> None:
    cases = [("decoder literal 0 accepted", "        if x == 0:\n            raise SchemaError(f\"{what}: literal 0",
              "        if False:\n            raise SchemaError(f\"{what}: literal 0", "_clause", "sat_literal_zero"),
             ("decoder ids need not increase", "sid <= prev:", "sid < prev:", "_lrat", "sat_id_reused")]
    src = (PY / "custodes_cert" / "specs_sat.py").read_text(encoding="utf-8")
    for label, old, new, fn, fid in cases:
        path = sbt.outside("specs_sat")
        orig = getattr(specs_sat, fn)
        ok(f"sabotage [{label}]: target text present once", src.count(old) == 1)
        try:
            path.write_text(src.replace(old, new).replace("_specs.SPECS.update(SPECS)", "").replace(
                "_specs.PRODUCERS.update(PRODUCERS)", ""), encoding="utf-8", newline="\n")
            ns: dict[str, Any] = {"__name__": "custodes_cert." + sbt.stem("specs_sat"), "__package__": "custodes_cert"}
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)  # noqa: S102
            setattr(specs_sat, fn, ns[fn])   # the decoder in use for this check only
            ok(f"sabotage [{label}]: caught, the weakened decoder accepts {fid}",
               schema_error(load(FAULTS / f"{fid}.json")) is None)
        finally:
            setattr(specs_sat, fn, orig)
            path.unlink(missing_ok=True)
        ok(f"sabotage [{label}]: temporary copy deleted and decoder restored",
           not path.exists() and schema_error(load(FAULTS / f"{fid}.json")) is not None)


def sabotage_z3() -> None:
    faults = [f for f in load_faults() if f.get("reason_z3") == "REFUTED"]

    def run_one(tmp: Path) -> list[str]:
        got = z3_verdicts(tmp, [FAULTS / f["file"] for f in faults])
        return [str(f["id"]) for f in faults if got.get(f["id"]) == "CONFIRMED"]

    sabotage_copy(Z3, "Z3 sat taken as unsat", "    if r == z3.unsat:\n        return True, f\"unsat: no assignment",
                  "    if r in (z3.unsat, z3.sat):\n        return True, f\"unsat: no assignment",
                  sbt.outside("z3_certs"), run_one, "sat_input_deleted", "Z3")


HB_SABOTAGE: list[tuple[str, str, str, str]] = [
    ("heartbeat ceiling not compared", "    notes: list[str] = []\n    for p in files:\n",
     "    notes: list[str] = []\n    ceiling = 10 ** 12\n    for p in files:\n", "above_ceiling"),
    ("undeclared raise not refused", "                fails.append(f\"heartbeats-undeclared:",
     "                (lambda *_a: None)(f\"heartbeats-undeclared:", "undeclared"),
    ("generator not required", "            if not (isinstance(gen, str) and gen and (root / gen).is_file()):\n",
     "            if False:\n", "hand_written"),
]


def sabotage_heartbeats() -> None:
    def run_one(tmp: Path) -> list[str]:
        mod = load_module(tmp, sbt.stem("g2_axioms"))
        got = heartbeat_run(mod)
        # the case passes under the weakened rule when the rule it targets no longer fires
        want = {n: r for n, _t, _s, r in HB_CASES}
        return [n for n, fails in got.items() if want[n] is not None
                and not any(x.startswith(str(want[n]) + ":") for x in fails)]

    for label, old, new, must_pass in HB_SABOTAGE:
        sabotage_copy(G2, label, old, new, sbt.outside("g2_axioms"), run_one, must_pass,
                      "heartbeat rule")


def sabotage_scope() -> None:
    src = (PY / "custodes_cert" / "specs_sat.py").read_text(encoding="utf-8")
    old = "if _CITES_CERT.search(para) and _AS_THEOREM.search(para) and not _REDUCTION.search(para):"
    new = "if _CITES_CERT.search(para) and False and not _REDUCTION.search(para):"
    path = sbt.outside("specs_sat")
    ok("sabotage [scope rule: theorem wording ignored]: target text present once", src.count(old) == 1)
    try:
        path.write_text(src.replace(old, new).replace("_specs.SPECS.update(SPECS)", "").replace(
            "_specs.PRODUCERS.update(PRODUCERS)", ""), encoding="utf-8", newline="\n")
        ns: dict[str, Any] = {"__name__": "custodes_cert." + sbt.stem("specs_sat"), "__package__": "custodes_cert"}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)  # noqa: S102
        res = scope_layer(ns["scope_violations"])
        ok("sabotage [scope rule: theorem wording ignored]: caught, as_theorem passes the weakened rule",
           not res["as_theorem"])
    finally:
        path.unlink(missing_ok=True)
    ok("sabotage [scope rule]: temporary copy deleted", not path.exists())


LEAN_SABOTAGE = """import Custodes
open Custodes.Social.Rup
noncomputable section
/-- SABOTAGE: the empty-clause requirement dropped from the checker. -/
def sabotaged (f : List Clause) (s : List Step) : Bool := stepsOk (initDB f) s
{defs}
theorem sab : sabotaged (ofDimacs f) proof = true := by decide +kernel
theorem real : check (ofDimacs f) proof = false := by decide +kernel
end
"""


def sabotage_lean() -> None:
    c = load(FAULTS / "sat_no_empty.json")
    defs = "\n".join(specs_sat.BSatUnsat().lean_defs(specs_sat.BSatUnsat().decode(c["data"])))
    f = ROOT / ".work" / "certs" / sbt.name("Sat", ".lean")
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        f.write_text(LEAN_SABOTAGE.format(defs=defs), encoding="utf-8", newline="\n")
        r = subprocess.run(crun.lean_cmd() + [str(f)], cwd=ROOT / "lean", capture_output=True, text=True,
                           timeout=900)
        log = r.stdout + r.stderr
        ok("sabotage [Lean empty clause requirement dropped]: caught, the weakened checker accepts sat_no_empty "
           "while Rup.check refuses it", r.returncode == 0 and "error" not in log, log[:400])
    finally:
        f.unlink(missing_ok=True)
    ok("sabotage [Lean]: temporary file deleted", not f.exists())


def main(argv: list[str]) -> int:
    t0 = time.time()
    os.environ |= {"CUSTODES_COLD": "1", "CUSTODES_RECEIPT_WRITE": "0"}      # as in G0: no planted fault is signed
    parts = sbt.parts(argv)
    if "python" in parts:
        python_layers()
        scope_layer()
    if "g2" in parts:
        heartbeat_layer()
    if "--lean" in argv:
        lean_layer()
    if "--sabotage" in argv:
        if "python" in parts:
            sabotage_recheck()
            sabotage_schema()
            sabotage_z3()
            sabotage_scope()
        if "g2" in parts:
            sabotage_heartbeats()
        if "--lean" in argv:
            sabotage_lean()
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
