"""G2: axiom audit over every declaration of the target, plus build coverage.

Authoritative for axioms: a Lean metaprogram walks every non-internal constant defined in the
target's modules and collects its axioms (Lean.collectAxioms). It also reports, without failing,
statements whose conclusion is `True` (vacuous); G4 fails if a paper cites one.

Coverage: every .lean file under the target root must be either a module of a declared library
(and actually imported by that library's root) or a declared standalone file. Anything else is an
orphan: never built, so nothing in it is checked.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, GateError, Report, Table, all_lean_files,  # noqa: E402
                          glob_files, lib_modules, load_target, main_wrapper, run_audit,
                          run_audit_file, target_arg)


def check_decls(rep: Report, decls: list[Table], where: str) -> None:
    for d in decls:
        bad = set(d["axioms"]) - ALLOWED_AXIOMS
        if bad:
            rep.fail(f"{where}: {d['name']} depends on non-standard axioms {sorted(bad)}")
        if d["kind"] == "axiom":
            rep.fail(f"{where}: {d['name']} is an `axiom` declaration")
        for flag in ("unsafe", "partial", "implemented_by", "extern"):
            if d.get(flag):
                rep.fail(f"{where}: {d['name']} is {flag}")
        if d.get("vacuous"):
            rep.note(f"VACUOUS {where}: {d['name']} : {d['pp']}")


def audit_ok(rep: Report, res: Table, where: str) -> bool:
    if res["lean_errors"] or not res["ended"] or res["returncode"] != 0:
        rep.fail(f"{where}: Lean did not complete the audit cleanly "
                 f"(rc={res['returncode']}, errors={len(res['lean_errors'])}): "
                 + "; ".join(res["lean_errors"][:3]))
        return False
    return True


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G2")
    lean = t.lean()
    mode: str = lean.get("mode", "project")
    total_decls = total_thms = 0

    res = run_audit(t)
    where = "project" if mode == "project" else "fixture"
    if audit_ok(rep, res, where):
        check_decls(rep, res["decls"], where)
        total_decls += len(res["decls"])
        total_thms += sum(d["kind"] == "theorem" for d in res["decls"])

    if mode == "project":
        proj = t.root / lean["project"]
        mods = lib_modules(t)
        seen: set[str] = set(res["modules"])
        for m, p in mods.items():
            if m not in seen:
                rep.fail(f"unbuilt: {p.relative_to(t.root)} is in library dir but module {m} "
                         f"is not imported by its library root")
        standalone: list[Path] = glob_files(t.root, lean.get("standalone", []))
        # templates: metaprogram fragments spliced into generated files; declared, never built alone
        templates = set(glob_files(t.root, lean.get("templates", [])))
        if templates:
            rep.note(f"declared templates (not built standalone): "
                     f"{sorted(str(p.relative_to(t.root)) for p in templates)}")
        known = set(mods.values()) | set(standalone) | templates
        for p in all_lean_files(t):
            if p not in known:
                rep.fail(f"orphan: {p.relative_to(t.root)} belongs to no library and is not "
                         f"declared standalone; it is never built")

        def one(p: Path) -> tuple[Path, Table | None, GateError | None]:
            try:
                return p, run_audit_file([p], proj), None
            except GateError as e:
                return p, None, e
        with ThreadPoolExecutor(max_workers=4) as ex:
            for p, r, err in ex.map(one, standalone):
                w = str(p.relative_to(t.root))
                if err is not None or r is None:   # one() gives exactly one of r and err
                    rep.fail(f"{w}: {err}")
                    continue
                if audit_ok(rep, r, w):
                    check_decls(rep, r["decls"], w)
                    total_decls += len(r["decls"])
                    total_thms += sum(d["kind"] == "theorem" for d in r["decls"])
        rep.note(f"library modules: {len(mods)}; standalone files: {len(standalone)}")

    rep.note(f"audited {total_decls} declarations, of which {total_thms} theorems; "
             f"allowed axioms {sorted(ALLOWED_AXIOMS)}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G2", gate)
