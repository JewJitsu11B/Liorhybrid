"""G4: statement registry. Paper tag -> Lean declaration -> statement fingerprint.

Every `\\lean{name}` in the target's papers must resolve to exactly one declaration (a target
declaration wins over an outside one, e.g. Mathlib). The registry records, per tag, the resolved
declaration and three fingerprints of its statement: the kernel Expr hash (catches changes the
pretty-printer hides, such as implicit arguments), a hash of every target definition the statement
unfolds to (catches a change of meaning behind an unchanged name, e.g. a local `def Separated`), and
sha256 of the pretty-printed statement (for review). CI fails when a cited statement changes, disappears, becomes ambiguous, or is vacuous
(conclusion `True`), unless the registry is updated in the same commit (`--seed`, then review the diff).

Satisfiable hypotheses: a cited declaration with at least one binder must come with a witness that
its hypotheses can be met, so that `∀ x, P x → Q x` with unsatisfiable `P` is not accepted. The
resolver builds sat(d), the existential closure of d's binders (data/instance binders become `∃`,
Prop binders become `∧`-conjuncts, a Prop binder that later binders depend on becomes `∃ h : P`; see
resolve_body.lean), and the target must contain a constant named `<d>_sat` (same namespace as d,
last component suffixed `_sat`) whose type is definitionally equal to sat(d) and whose axioms are
within {propext, Classical.choice, Quot.sound}. Missing witness, wrong type or bad axioms -> FAIL;
declarations without binders are exempt.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table, Target,  # noqa: E402
                          glob_files, load_target, main_wrapper, run, toml_loads)

TAG = re.compile(r"\\lean\{([^{}]+)\}(\$\\([a-zA-Z]+)\$)?")
# A Greek letter typeset in math mode right after the tag is part of the name:
# \lean{uniq_alpha_dot}$\sigma$ cites `uniq_alpha_dotσ` (pdflatex cannot \detokenize σ).
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "zeta": "ζ",
         "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ",
         "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ",
         "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Lambda": "Λ",
         "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}


def paper_tags(t: Target, papers: list[Path]) -> dict[str, list[str]]:
    """tag -> list of 'paper:line' locations."""
    out: dict[str, list[str]] = {}
    for p in papers:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            for m in TAG.finditer(line):
                tag = m.group(1).strip().replace("\\_", "_")
                if m.group(3):
                    if m.group(3) not in GREEK:
                        raise GateError(f"{p.name}:{i}: unknown math suffix \\{m.group(3)} after \\lean{{{tag}}}")
                    tag += GREEK[m.group(3)]
                if tag == "#1":
                    continue                      # the macro definition itself
                out.setdefault(tag, []).append(f"{os.path.relpath(p, t.root)}:{i}")
    return out


def split_tags(t: Target, pcfg: Table, papers: list[Path], tags: dict[str, list[str]],
               rep: Report) -> dict[str, list[str]]:
    """A paper may cite declarations of more than one target (e.g. a Lake project that depends on a
    library the main target must not build). Each tag is gated by exactly one target:
    * `only_prefix = "P."`: this target checks only tags starting with `P.`;
    * `delegate = [{ prefix = "P.", target = "x.toml" }]`: tags starting with `P.` are checked by the
      named target, which must exist, declare `only_prefix = "P."` and cover these same papers.
    Fails closed: a delegate that does not take the tags back is a FAIL, not a skip."""
    only: str | None = pcfg.get("only_prefix")
    if only is not None:
        return {k: v for k, v in tags.items() if k.startswith(only)}
    out = dict(tags)
    delegates: list[Table] = pcfg.get("delegate", [])
    for d in delegates:
        pre: str = d["prefix"]
        dpath = t.rel_to_cfg(d["target"])
        mine = sorted(k for k in tags if k.startswith(pre))
        if not dpath.exists():
            rep.fail(f"delegate target {dpath} for prefix {pre!r} does not exist"); continue
        dt = load_target(str(dpath))
        dp: Table = dt.cfg.get("papers", {})
        if dp.get("only_prefix") != pre:
            rep.fail(f"delegate target {dpath.name} does not declare only_prefix = {pre!r}"); continue
        dpapers = {p.resolve() for p in glob_files(dt.root, dp.get("tex", []))}
        missing = [p for p in papers if p.resolve() not in dpapers]
        if missing:
            rep.fail(f"delegate target {dpath.name} does not cover {', '.join(map(str, missing))}"); continue
        for k in mine:
            out.pop(k)
        rep.note(f"{len(mine)} tags with prefix {pre!r} delegated to target {dt.cfg.get('name')}: "
                 + ", ".join(mine))
    return out


def resolve(t: Target, tags: list[str]) -> list[Table]:
    lean = t.lean()
    body = (GATES / "resolve_body.lean").read_text()
    tag_list = "[" + ", ".join(json.dumps(x) for x in sorted(tags)) + "]"
    if lean.get("mode", "project") == "project":
        lib_list: list[Table] = lean.get("libs", [])
        libs: list[str] = [lib["name"] for lib in lib_list]
        cwd = t.root / lean["project"]
        b = run(["lake", "build", *libs], cwd, 3600)
        if b.returncode != 0:
            raise GateError("lake build failed")
        head = "import Lean\n" + "".join(f"import {n}\n" for n in libs)
        roots = "[" + ", ".join(f"`{n}" for n in libs) + "]"
        # Libraries whose declarations enter deps_hash; defaults to the target's own libs. A target
        # built on another project's library (physcheck on Custodes) lists it so that changes to
        # those definitions also change the fingerprint. `roots` (what counts as in-target) is not
        # affected.
        hash_roots: list[str] = lean.get("hash_roots", libs)
        hroots = "[" + ", ".join(f"`{n}" for n in hash_roots) + "]"
    else:
        cwd = CUSTODES / "lean"
        files: list[str] = lean["files"]
        head = "import Lean\n" + "\n".join((t.root / f).read_text(encoding="utf-8") for f in files) + "\n\n"
        roots = "[]"
        hroots = "[]"
    src = (head + body.replace("{{TAGS}}", tag_list).replace("{{HASH_ROOTS}}", hroots)
           .replace("{{ROOTS}}", roots))
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "CustodesResolve.lean"
        f.write_text(src, encoding="utf-8")
        r = run(["lake", "env", "lean", str(f)], cwd, 1800)
    out = r.stdout + r.stderr
    if r.returncode != 0 or "CUSTODES_END" not in out:
        raise GateError("resolver did not complete:\n" + out[-2000:])
    return [json.loads(l.split("\t", 1)[1]) for l in out.splitlines() if l.startswith("CUSTODES\t")]


def pick(matches: list[Table]) -> tuple[Table | None, str]:
    """Unique match, preferring declarations inside the target. Returns (entry|None, reason)."""
    real = [m for m in matches if m.get("name")]
    if not real:
        return None, "unresolved: no declaration with this name"
    inside = [m for m in real if m["in_target"]]
    pool = inside or real
    if len(pool) > 1:
        return None, "ambiguous: " + ", ".join(m["name"] for m in pool)
    return pool[0], ""


def check_witness(rep: Report, tag: str, loc: str, m: Table, warn_missing: bool = False) -> None:
    """Hypotheses must be jointly satisfiable. resolve_body.lean builds sat(d), the existential
    closure of d's binders (data/instance binders -> ∃, Prop binders -> conjuncts), and checks the
    witness `<d>_sat` against it with isDefEq. Declarations with no binders are exempt; propositions
    with no hypothesis conjunct over Nonempty types are discharged by a kernel-checked term ("auto").
    With `[papers] vacuity = "warn"` in the target, a MISSING witness is reported as a note instead of
    a failure (a staged rollout); a wrong witness or a disallowed axiom always fails."""
    st = m.get("witness_status")
    if st is None:
        raise GateError(f"resolver gave no witness status for {m['name']}")
    if st in ("exempt", "auto"):
        return
    head = f"\\lean{{{tag}}} at {loc}: {m['name']} has {m['binders']} binder(s)"
    if st == "missing":
        (rep.note if warn_missing else rep.fail)(f"{head} but no satisfiability witness; add\n"
                 f"        theorem {m['witness']} : {m['sat']}")
    elif st == "type_mismatch":
        rep.fail(f"{head}; witness {m['witness']} has the wrong type\n"
                 f"        expected: {m['sat']}\n        found:    {m['witness_type']}")
    elif st == "ok":
        bad = sorted(set(m["witness_axioms"]) - ALLOWED_AXIOMS)
        if bad:
            rep.fail(f"{head}; witness {m['witness']} depends on disallowed axioms: {', '.join(bad)}")
    else:
        raise GateError(f"unknown witness status {st!r} for {m['name']}")


def fingerprint(m: Table) -> dict[str, str]:
    return {"decl": m["name"], "module": m["module"], "expr_hash": m["hash"], "deps_hash": m["deps_hash"],
            "pp_sha256": hashlib.sha256(m["pp"].encode()).hexdigest(), "statement": m["pp"]}


def toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)      # JSON string escapes are valid TOML basic strings


def write_registry(path: Path, entries: dict[str, dict[str, str]]) -> None:
    lines = ["# custodes G4 statement registry. Generated by g4_registry.py --seed; review diffs.", ""]
    for tag in sorted(entries):
        e = entries[tag]
        lines += ["[[entry]]", f"tag = {toml_str(tag)}"]
        lines += [f"{k} = {toml_str(e[k])}" for k in ("decl", "module", "expr_hash", "deps_hash", "pp_sha256", "statement")]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", action="store_true", help="(re)write the registry from current state")
    a = ap.parse_args()
    t = load_target(a.target)
    rep = Report("G4")
    pcfg = t.cfg.get("papers")
    if not pcfg:
        raise GateError("target has no [papers] section")
    vac_mode = pcfg.get("vacuity", "fail")
    if vac_mode not in ("fail", "warn"):
        raise GateError(f"[papers] vacuity must be \"fail\" or \"warn\", got {vac_mode!r}")
    papers = glob_files(t.root, pcfg["tex"])
    tags = paper_tags(t, papers)
    tags = split_tags(t, pcfg, papers, tags, rep)
    reg_path = t.rel_to_cfg(pcfg["registry"])
    results = resolve(t, list(tags)) if tags else []
    by_tag: dict[str, list[Table]] = {}
    for res in results:
        by_tag.setdefault(res["tag"], []).append(res)

    current: dict[str, dict[str, str]] = {}
    for tag, locs in sorted(tags.items()):
        m, why = pick(by_tag.get(tag, []))
        if m is None:
            rep.fail(f"\\lean{{{tag}}} at {locs[0]}: {why}"); continue
        if m["vacuous"]:
            rep.fail(f"\\lean{{{tag}}} at {locs[0]}: cites a vacuous statement {m['name']} : {m['pp']}")
        check_witness(rep, tag, locs[0], m, warn_missing=vac_mode == "warn")
        if not m["in_target"]:
            rep.note(f"\\lean{{{tag}}} resolves outside the target: {m['name']} ({m['module']})")
        current[tag] = fingerprint(m)

    if a.seed:
        write_registry(reg_path, current)
        rep.note(f"seeded {reg_path.name} with {len(current)} entries")
        return rep.finish()

    if not reg_path.exists():
        rep.fail(f"registry {reg_path} missing; run with --seed and review")
        return rep.finish()
    reg: dict[str, Table] = {e["tag"]: e for e in toml_loads(reg_path.read_text(encoding="utf-8")).get("entry", [])}
    for tag, cur in current.items():
        old = reg.get(tag)
        if old is None:
            rep.fail(f"\\lean{{{tag}}}: cited but not in registry"); continue
        if old["decl"] != cur["decl"]:
            rep.fail(f"\\lean{{{tag}}}: now resolves to {cur['decl']}, registry says {old['decl']}")
        if "deps_hash" not in old:
            rep.fail(f"\\lean{{{tag}}}: registry entry has no deps_hash (older format); re-seed and review")
        elif old["deps_hash"] != cur["deps_hash"]:
            rep.fail(f"\\lean{{{tag}}}: a target definition that {cur['decl']} unfolds to changed "
                     "(statement text unchanged); review its meaning, then re-seed")
        if old["expr_hash"] != cur["expr_hash"] or old["pp_sha256"] != cur["pp_sha256"]:
            rep.fail(f"\\lean{{{tag}}}: statement of {cur['decl']} changed\n"
                     f"        registry: {old['statement']}\n        now:      {cur['statement']}")
    for tag in sorted(set(reg) - set(tags)):
        rep.fail(f"registry entry {tag!r} is no longer cited by any paper (stale)")
    rep.note(f"{len(tags)} distinct tags in {len(papers)} papers; {len(reg)} registry entries")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G4", gate)
