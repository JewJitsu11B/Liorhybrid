"""G0: the gates on the gates.

For every gate in gates.toml: the fixture directory must hold at least one `fail` case and at
least one `pass` case; the gate must exit 1 (REJECT, not 2 = internal error) on every fail case
and 0 on every pass case; and every expected line must appear in its output, so that a case
cannot be "caught" for the wrong reason. A gate that has never been seen failing is untested.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import GATES, Report, Table, main_wrapper, toml_loads  # noqa: E402

# G0 is always cold: no gate it tests may reuse a verdict from a receipt (speed section, A30).
os.environ["CUSTODES_COLD"] = "1"
os.environ["CUSTODES_RECEIPT_WRITE"] = "0"     # a cold run stores receipts; planted faults must not
# G0 runs planted faults: a planted timeout or crash is not a process error, so nothing it starts writes to the
# incident log (A5). A real failure of G0 itself is still captured by the runner that ran G0.
os.environ["CUSTODES_INCIDENTS"] = "off"

# (case directory, its expected kind or None, the exit code or None, problems)
CaseResult = tuple[Path, str | None, int | None, list[str]]


def run_case(script: Path, arg: str, case: Path, case_file: str) -> CaseResult:
    exp = (case / "expect").read_text().splitlines() if (case / "expect").exists() else []
    if not exp or exp[0] not in ("fail", "pass"):
        return case, None, None, ["bad or missing `expect` file"]
    want_code = 1 if exp[0] == "fail" else 0
    try:
        r = subprocess.run([sys.executable, str(script), arg, str(case / case_file)],
                           capture_output=True, text=True, timeout=3600)
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return case, exp[0], None, ["timeout"]
    problems: list[str] = []
    if code != want_code:
        problems.append(f"exit code {code}, expected {want_code}; tail: {out.strip()[-400:]!r}")
    for line in exp[1:]:
        if line and line not in out:
            problems.append(f"expected substring not in output: {line!r}")
    return case, exp[0], code, problems


# (gate id, gate script, its case argument, case directory, case file)
Job = tuple[str, Path, str, Path, str]


def run_job(j: Job) -> tuple[str, Path, str | None, int | None, list[str]]:
    return (j[0], *run_case(j[1], j[2], j[3], j[4]))


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default=str(GATES / "gates.toml"))
    a = ap.parse_args()
    gfile = Path(a.gates).resolve()
    rep = Report("G0")
    cfg = toml_loads(gfile.read_text())
    gates: list[Table] = cfg.get("gate", [])
    if not gates:
        rep.fail(f"{gfile.name} lists no gates")
    jobs: list[Job] = []
    for g in gates:
        script = (gfile.parent / g["script"]).resolve()
        fdir = (gfile.parent / g["fixtures"]).resolve()
        if not script.exists():
            rep.fail(f"{g['id']}: script {g['script']} missing"); continue
        # directories starting with "_" hold helpers (e.g. a dummy gate), not cases
        cases = sorted(p for p in fdir.iterdir() if p.is_dir() and not p.name.startswith("_")) if fdir.is_dir() else []
        kinds = [((c / "expect").read_text().split("\n", 1)[0] if (c / "expect").exists() else "?") for c in cases]
        if "fail" not in kinds:
            rep.fail(f"{g['id']}: no must-fail fixture; this gate has never been seen failing")
        if "pass" not in kinds:
            rep.fail(f"{g['id']}: no must-pass fixture; a gate that always fails is not tested either")
        for c in cases:
            jobs.append((g["id"], script, g.get("arg", "--target"), c, g.get("case_file", "target.toml")))
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_job, jobs))
    counts: dict[str, list[int]] = {}
    for gid, case, _kind, _code, problems in results:
        c = counts.setdefault(gid, [0, 0])
        c[0] += 1
        if problems:
            for p in problems:
                rep.fail(f"{gid} fixture {case.name}: {p}")
        else:
            c[1] += 1
    for gid, (n, ok) in counts.items():
        rep.note(f"{gid}: {ok}/{n} fixtures behaved as expected")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G0", gate)
