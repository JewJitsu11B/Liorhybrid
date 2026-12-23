#!/usr/bin/env python3
"""Run the collective-decision corpus (family F3) and its planted faults through every layer, and the
sabotage checks.

    python tools/voting_faults.py [--lean] [--sabotage]

Without flags (seconds, no Lean): every corpus certificate decodes, has a sidecar, passes
python/check_voting.py and is confirmed by Z3 (tools/independent/z3_certs.py --cert); every planted fault in
python/faults/voting/faults.toml is refused by each Python layer it names, for its named reason (schema: the
SchemaError text; recheck: a FAIL line of check_voting.py; z3: REFUTED or REFUSED), and a fault that does not
name "schema" must decode, so that its corruption reaches the kernel.

--lean   also runs the Lean kernel (custodes_cert.run, decide +kernel on the emitted file, axiom audit):
         every corpus certificate must be ACCEPTed and every fault that names "kernel" REJECTed.
--sabotage
         proves the checks can fail. Each check is copied to a *_sabotage_tmp file with one condition
         weakened, the faults are run against the copy, and the copy must ACCEPT the fault aimed at that
         condition; the copy is then deleted. Covered: the re-check (defeater distinct, defeater beats or ties,
         completeness of the defeaters, strict majority, exact winner set, misreport gain, exhaustive search,
         ballot validity), the decoder (alternative range, repeated defeater key), Z3 (strict majority, the
         non-winner branch of the winner set); with --lean also the Lean checkers (strict majority, the
         self-defeater test, ballot validity), each a sabotaged copy beside the real checker in one file.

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
Z3 = ROOT / "tools" / "independent" / "z3_certs.py"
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
        raise SystemExit("voting_faults.py needs Python 3.11+ (tomllib)")

CORPUS = PY / "corpus" / "voting"
FAULTS = PY / "faults" / "voting"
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
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=600, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def recheck(script: Path, files: list[Path]) -> tuple[int, str]:
    return sub([str(script), *map(str, files)])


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
    ok(f"corpus: {len(corpus)} certificates", len(corpus) >= 9)
    for p in corpus:
        c = json.loads(p.read_text(encoding="utf-8"))
        err = schema_error(c)
        ok(f"corpus {p.stem}: decodes", err is None, err or "")
        ok(f"corpus {p.stem}: sidecar present", p.with_name(p.stem + ".meta.toml").is_file())
    rc, out = recheck(PY / "check_voting.py", corpus)
    ok("corpus: check_voting.py passes every certificate", rc == 0 and " FAIL=0" in out, out.strip()[-300:])
    zv = z3_verdicts(Z3, corpus)
    ok("corpus: Z3 confirms every certificate", all(zv.get(p.stem) == "CONFIRMED" for p in corpus), str(zv))
    faults = load_faults()
    zf = z3_verdicts(Z3, [FAULTS / f["file"] for f in faults if "z3" in f["refused_by"]])
    for f in faults:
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
            rc, out = recheck(PY / "check_voting.py", [p])
            hit = any(ln.startswith("FAIL") and f["reason_recheck"] in ln for ln in out.splitlines())
            ok(f"fault {f['id']}: check_voting.py refuses ({f['reason_recheck']!r})", rc == 1 and hit, out.strip())
        if "z3" in f["refused_by"]:
            ok(f"fault {f['id']}: Z3 {f['reason_z3']}", zf.get(p.stem) == f["reason_z3"], str(zf.get(p.stem)))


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
    ("defeater distinct from its alternative dropped", "differs from it\", e != a)", "differs from it\", True)",
     "vote_self_defeater"),
    ("defeater beats-or-ties test dropped", "T[e][a] >= T[a][e])", "True)", "vote_losing_defeater"),
    ("defeater completeness dropped", "(missing: {missing})\", not missing)", "(missing: {missing})\", True)",
     "vote_defeater_missing"),
    ("strict majority weakened to >=", "T[a][b] > T[b][a] for b", "T[a][b] >= T[b][a] for b",
     "vote_condorcet_tie_claimed"),
    ("exact winner set weakened to a subset", "sorted(claimed) == exact and", "set(claimed) <= set(exact) and",
     "vote_plurality_one_of_tie"),
    ("misreport gain dropped", "a_ranking(m, n) and gains(rule, j, order, ranks, n, i, m))", "a_ranking(m, n))",
     "vote_misreport_no_change"),
    ("exhaustive search cut to one ballot", "for p in itertools.permutations(range(n))]",
     "for p in itertools.permutations(range(n))][:1]", "vote_not_manipulable_false"),
    ("ballot validity dropped", "bad = [k for k, b in enumerate(ballots) if not a_ranking(b, n)]", "bad = []",
     "vote_ballot_repeat"),
]


def sabotage_copy(src_path: Path, label: str, old: str, new: str, tmp: Path, run_one: Any, must_pass: str,
                  layer: str) -> None:
    src = src_path.read_text(encoding="utf-8")
    ok(f"sabotage [{label}]: the target text is present exactly once", src.count(old) == 1)
    try:
        tmp.write_text(sbt.stub(src.replace(old, new), src_path), encoding="utf-8", newline="\n")
        leaked = run_one(tmp)
        ok(f"sabotage [{label}]: caught, the weakened {layer} accepts {leaked} (expected {must_pass})",
           must_pass in leaked)
    finally:
        tmp.unlink(missing_ok=True)
    ok(f"sabotage [{label}]: temporary copy deleted", not tmp.exists())


def sabotage_recheck() -> None:
    faults = [f for f in load_faults() if "recheck" in f["refused_by"]]

    def run_one(tmp: Path) -> list[str]:
        return [str(f["id"]) for f in faults if recheck(tmp, [FAULTS / f["file"]])[0] == 0]

    for label, old, new, must_pass in RECHECK_SABOTAGE:
        sabotage_copy(PY / "check_voting.py", label, old, new, sbt.outside("check_voting"), run_one,
                      must_pass, "re-check")


Z3_SABOTAGE: list[tuple[str, str, str, str]] = [
    ("Z3 strict majority weakened (ties beat)", "ctx) <= 0)\n    if check(sv) == z3.unsat:\n        return True, f\"unsat: {x} beats",
     "ctx) < 0)\n    if check(sv) == z3.unsat:\n        return True, f\"unsat: {x} beats", "vote_condorcet_tie_claimed"),
    ("Z3 winner set: non-winner branch dropped",
     "z3.Or(z3.And(in_w, sy > sz), z3.And(z3.Not(in_w), zand([t <= sz for t in s], ctx)))",
     "z3.And(in_w, sy > sz)", "vote_plurality_one_of_tie"),
]


def sabotage_z3() -> None:
    faults = [f for f in load_faults() if "z3" in f["refused_by"]]

    def run_one(tmp: Path) -> list[str]:
        got = z3_verdicts(tmp, [FAULTS / f["file"] for f in faults])
        return [str(f["id"]) for f in faults if got.get(f["id"]) == "CONFIRMED"]

    for label, old, new, must_pass in Z3_SABOTAGE:
        sabotage_copy(Z3, label, old, new, sbt.outside("z3_certs"), run_one, must_pass, "Z3")


def sabotage_schema() -> None:
    from custodes_cert import specs_voting
    cases = [("decoder alternative range widened", 'out = [_int(a, f"{what} entry", 0, n - 1) for a in v]',
              'out = [_int(a, f"{what} entry", 0, 99) for a in v]', "_alts", "vote_alt_out_of_range"),
             ("decoder repeated defeater key allowed", "if len(set(xs)) != len(xs):", "if False:", "_defeaters",
              "vote_defeater_key_repeated")]
    src = (PY / "custodes_cert" / "specs_voting.py").read_text(encoding="utf-8")
    for label, old, new, fn, fid in cases:
        path = sbt.outside("specs_voting")
        orig = getattr(specs_voting, fn)
        ok(f"sabotage [{label}]: target text present once", src.count(old) == 1)
        try:
            path.write_text(src.replace(old, new).replace("_specs.SPECS.update(SPECS)", "").replace(
                "_specs.PRODUCERS.update(PRODUCERS)", ""), encoding="utf-8", newline="\n")
            ns: dict[str, Any] = {"__name__": "custodes_cert." + sbt.stem("specs_voting"), "__package__": "custodes_cert"}
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)  # noqa: S102
            setattr(specs_voting, fn, ns[fn])   # the decoder in use for this check only
            c = json.loads((FAULTS / f"{fid}.json").read_text(encoding="utf-8"))
            ok(f"sabotage [{label}]: caught, the weakened decoder accepts {fid}", schema_error(c) is None)
        finally:
            setattr(specs_voting, fn, orig)
            path.unlink(missing_ok=True)
        c = json.loads((FAULTS / f"{fid}.json").read_text(encoding="utf-8"))
        ok(f"sabotage [{label}]: temporary copy deleted and decoder restored",
           not path.exists() and schema_error(c) is not None)


LEAN_SABOTAGE = """import Custodes
open Custodes.Social.Voting
/-- SABOTAGE: {label}. -/
def sabotaged {sig} :=
  {body}
def P : Profile {n} := {profile}
theorem sab : sabotaged {args} = true := by decide +kernel
theorem real : {real} {args} = false := by decide +kernel
"""

LEAN_CASES = [
    ("strict majority weakened to <=", "vote_condorcet_tie_claimed", "(P : Profile n) (x : Fin n) : Bool",
     "validB P && (List.finRange n).all fun y => y == x || decide (0 ≤ margin P x y)", "checkCondorcetWinner",
     "P {x}"),
    ("self-defeater test dropped", "vote_self_defeater", "(P : Profile n) (w : Fin n → Fin n) : Bool",
     "validB P && (List.finRange n).all fun x => decide (margin P x (w x) ≤ 0)", "checkNoCondorcet",
     "P (defeatersOfList {pairs})"),
    ("ballot validity dropped", "vote_ballot_repeat", "(P : Profile n) (x : Fin n) : Bool",
     "(List.finRange n).all fun y => y == x || decide (0 < margin P x y)", "checkCondorcetWinner", "P {x}"),
]


def sabotage_lean() -> None:
    for label, fid, sig, body, real, args in LEAN_CASES:
        d = json.loads((FAULTS / f"{fid}.json").read_text(encoding="utf-8"))["data"]
        prof = "[" + ", ".join("[" + ", ".join(map(str, b)) + "]" for b in d["ballots"]) + "]"
        pairs = "[" + ", ".join(f"({a}, {b})" for a, b in d.get("defeaters", [])) + "]"
        a = args.format(x=f"({d.get('x', 0)} : Fin {d['n']})", pairs=pairs)
        src = LEAN_SABOTAGE.format(label=label, sig="{n : Nat} " + sig, body=body, n=d["n"], profile=prof,
                                   args=a, real=real)
        f = ROOT / ".work" / "certs" / sbt.name("Voting", ".lean")
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            f.write_text(src, encoding="utf-8", newline="\n")
            r = subprocess.run(crun.lean_cmd() + [str(f)], cwd=ROOT / "lean", capture_output=True, text=True,
                               timeout=900)
            log = r.stdout + r.stderr
            ok(f"sabotage [Lean {label}]: caught, the weakened checker accepts {fid} while {real} refuses it",
               r.returncode == 0 and "error" not in log, log[:400])
        finally:
            f.unlink(missing_ok=True)
        ok(f"sabotage [Lean {label}]: temporary file deleted", not f.exists())


def main(argv: list[str]) -> int:
    t0 = time.time()
    python_layers()
    if "--lean" in argv:
        lean_layer()
    if "--sabotage" in argv:
        sabotage_recheck()
        sabotage_schema()
        sabotage_z3()
        if "--lean" in argv:
            sabotage_lean()
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
