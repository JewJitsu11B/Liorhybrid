"""FAMCHECK: a family's Lean checker on its planted faults, as a gate G0 can test (v0.1.8.1 step 18).

Usage: python3 gates/famcheck_check.py --case CASE/case.toml

G5 runs the shipped checkers. This gate runs a NAMED checker, shipped or planted, so G0 can prove that a checker
with one condition removed (an IIS checker that skips the deletion points, a marginal-bound checker that skips
the attaining joint, a core checker whose gap is not strict, a Condorcet checker that takes a tie for a win) is
seen letting a planted fault through. Each certificate is emitted exactly as `custodes_cert.run` emits it; the
`theorem cert` line has the shipped checker's name replaced by the case's checker, and the `result` theorem is
dropped (it is the shipped checker's soundness, not the case's). The kernel decides the line (`decide +kernel`):
proved means the checker accepts; the checker refuses when the kernel evaluated the line to false, established as
`custodes_cert.run` establishes a REJECT (settle_failure, with a second question to the kernel where Lean's text
leaves the value open); any other Lean error is a case that could not run.

    [famcheck]
    real = "Custodes.IIS.checkIIS"        # the name the emitted `theorem cert` line calls
    checker = "FamSab.sabNoPoints"        # the checker under test (the same name for the shipped checker)
    lean = "checker.lean"                 # optional: Lean definitions inserted before the certificate
    [[cert]]
    file = "certs/iis_not_minimal.json"
    expect = "refuse"                     # refuse | accept
    patch = [["(2, [], [1])", "(2, [], [3]), (3, [], [2])"]]   # optional: edits of the emitted Lean source

`real` and `checker` are matched as a prefix of the cert line, so a case may also swap a generator the checker
is applied to (real = "Custodes.Social.Rup.check (Custodes.Social.Arrow.arrowCNF", checker =
"Custodes.Social.Rup.check (FamSab.cnfOneCycle"): a sabotaged generator must make the genuine proof fail.

Exit 0 every certificate got its expected answer, 1 a checker refused a genuine certificate or let a planted
one through (named per certificate), 2 the case could not run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import emit, run as crun  # noqa: E402

ANCHOR = "open scoped ComplexOrder\n"


def case_source(cert: object, real: str, checker: str, defs: str, patch: list[list[str]] | None = None) -> str:
    """The emitted file of `cert`, its checker swapped and its `result` theorem dropped. The kernel either
    proves `theorem cert : checker ... = true` (the checker accepts) or evaluates it to false (it refuses, exactly
    as G5 and custodes_cert.run count a REJECT); a check the kernel does not evaluate is neither.

    `patch` ([old, new] pairs, each `old` present exactly once) edits the emitted data before the swap. It puts a
    fault the decoder refuses by form (a hint naming a later clause) in front of the kernel, so that the case
    tests the Lean checker's own refusal, not the decoder's."""
    src, _ = emit.emit(cert, None, "auto")
    for pair in patch or []:
        if len(pair) != 2 or src.count(pair[0]) != 1:
            raise GateError(f"patch {pair!r}: the text to replace must occur exactly once in the emitted file")
        src = src.replace(pair[0], pair[1])
    head, sep, rest = src.partition("\ntheorem cert : ")
    if not sep:
        raise GateError("the emitted file has no `theorem cert` line")
    line, _, tail = rest.partition("\n")
    if not line.startswith(real + " ") or not line.endswith("= true := by decide +kernel"):
        raise GateError(f"the emitted cert line does not call {real}: {line[:160]!r}")
    stmt = checker + line[len(real):-len("= true := by decide +kernel")] + "= true"
    # keep every scope closer from the first `end` line on (a bare `end` closes a `noncomputable section`)
    after = tail.split("\n")
    k = next((i for i, ln in enumerate(after) if ln == "end" or ln.startswith("end ")), len(after))
    end = "\n".join(after[k:])
    if ANCHOR not in head:
        raise GateError("the emitted file has no `open scoped ComplexOrder` line to insert the checker after")
    head = head.replace(ANCHOR, ANCHOR + "\n" + defs + "\n", 1)
    return f"{head}{sep}{stmt} := by decide +kernel\n{end.lstrip(chr(10))}"


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case = Path(a.case).resolve()
    cfg: Table = toml_loads(case.read_text()).get("famcheck", {})
    certs: list[Table] = toml_loads(case.read_text()).get("cert", [])
    if not cfg.get("real") or not cfg.get("checker") or not certs:
        raise GateError("case needs [famcheck] real, checker and at least one [[cert]]")
    defs = (case.parent / cfg["lean"]).read_text() if cfg.get("lean") else ""
    rep = Report("FAMCHECK")
    with tempfile.TemporaryDirectory(prefix="famcheck-") as td:
        for e in certs:
            p = case.parent / e["file"]
            if e.get("expect") not in ("refuse", "accept"):
                raise GateError(f"{p.name}: expect must be refuse or accept")
            want = e["expect"] == "accept"
            patch: list[list[str]] = e.get("patch", [])
            src = case_source(json.loads(p.read_text()), cfg["real"], cfg["checker"], defs, patch)
            f = Path(td) / f"{p.stem}{'_patched' if patch else ''}.lean"
            f.write_text(src, encoding="utf-8")
            try:
                r = subprocess.run(crun.lean_cmd() + [str(f)], cwd=CUSTODES / "lean", capture_output=True,
                                   text=True, timeout=900)
            except subprocess.TimeoutExpired as ex:
                raise GateError(f"{p.name}: Lean timed out") from ex
            log = r.stdout + r.stderr
            errs = [ln for ln in log.splitlines() if ": error" in ln]
            accepted = r.returncode == 0 and not errs
            if not accepted:
                v = crun.settle_failure(src, f, log, r.returncode, 900, CUSTODES / "lean")
                if v["verdict"] != "REJECT":
                    raise GateError(f"{p.name}: Lean error that is not a decision ({v['cause']}): "
                                    f"{(errs or [log])[0][:300]}")
            if accepted == want:
                rep.note(f"{p.name}: {cfg['checker']} {'accepts' if want else 'refuses'} it, as expected")
            elif want:
                rep.fail(f"{p.name}: {cfg['checker']} refuses a genuine certificate")
            else:
                rep.fail(f"{p.name}: {cfg['checker']} lets a planted fault through (theorem cert proved)")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("FAMCHECK", gate)
