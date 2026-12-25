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

Trusted challenge statements (v0.1.8 step 3; decision 4: the comparator is built into G4). A target
may declare `[challenges] dir = "..."`: Lean files holding the statements only (theorems proved by
`sorry`, plus the definitions they mention), written by the statement owner, and a lock file
(`challenges.lock` in that folder) recording the sha256 of each challenge file and, per challenge
theorem, a sha256 digest of its exact statement and of every definition it reaches (challenge_body.lean
serializes them structurally). G4 builds the challenge files alone as their own library (v0.1.8 step 6: file
`X.lean` is module `Challenge.X`, compiled with only its own imports, as the library module it mirrors is;
the lock records each file's module), and
checks they still match the lock; then, in the solution (the target's build), every challenge name
must be a constant with the identical statement over identical definitions, whose axioms are within
{propext, Classical.choice, Quot.sound}. `--propose-lock` writes `challenges.lock.proposed` and never
the lock itself: only the statement owner replaces the lock and signs it. Once the target root has
keys/allowed_signers (v0.1.8 step 4), challenges.lock.sig must verify over the lock's bytes in namespace
custodes.challenge-lock/1 by a key allowed that namespace (the owner's, never the battery key):
`python -m custodes_cert.sign sign --kind challenge-lock --key OWNER_KEY challenges.lock`.

Registry derived from the lock (v0.1.8 step 6.4, attack A21). With `[challenges]`, every cited declaration must
be a challenge of the lock and its registry entry must record the lock's digest for it (`challenge_digest`);
otherwise "registry differs from signed challenge lock". `--seed` then writes `<registry>.proposed` only,
taking each `challenge_digest` from the lock, so a re-seed in the same commit as a weakened statement changes
nothing G4 accepts. Targets without `[challenges]` keep the old `--seed` (rewrites the registry).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table, Target,  # noqa: E402
                          glob_files, lean_env, load_target, main_wrapper, run, toml_loads)

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import sign  # noqa: E402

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


class LeanCtx:
    """Where and how the target's Lean environment is elaborated (built once per G4 run)."""
    def __init__(self, cwd: Path, head: str, roots: str, hroots: str, hash_roots: list[str], own_libs: list[str],
                 file_mode: bool) -> None:
        self.cwd, self.head, self.roots, self.hroots = cwd, head, roots, hroots
        self.hash_roots, self.own_libs, self.file_mode = hash_roots, own_libs, file_mode


def lean_ctx(t: Target) -> LeanCtx:
    lean = t.lean()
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
        return LeanCtx(cwd, head, roots, hroots, hash_roots, libs, False)
    cwd = CUSTODES / "lean"
    files: list[str] = lean["files"]
    head = "import Lean\n" + "\n".join((t.root / f).read_text(encoding="utf-8") for f in files) + "\n\n"
    return LeanCtx(cwd, head, "[]", "[]", [], [], True)


def resolve(c: LeanCtx, tags: list[str]) -> list[Table]:
    body = (GATES / "resolve_body.lean").read_text()
    tag_list = "[" + ", ".join(json.dumps(x) for x in sorted(tags)) + "]"
    cwd, head, roots, hroots = c.cwd, c.head, c.roots, c.hroots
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


# ---------------------------------------------------------------- trusted challenge statements

LOCK_HEADER = ("# custodes challenge lock: the statements a solution must prove, as the statement owner wrote them.\n"
               "# Written by g4_registry.py --propose-lock as challenges.lock.proposed; the owner reviews it and\n"
               "# replaces challenges.lock with it (from v0.1.8 step 4 the lock is also signed).\n")
_IMPORT = re.compile(r"^\s*import\s+(.+)$")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def challenge_names(files: list[Path]) -> list[str]:
    """Theorem names the challenge files state (`theorem NAME` at the start of a line, namespaces not
    supported: a challenge names its theorem in full)."""
    out: list[str] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(?:protected\s+)?theorem\s+([^\s:({\[]+)", line)
            if m:
                out.append(m.group(1))
    return out


def run_challenge_body(cwd: Path, head: str, names: list[str], roots: list[str], main: bool,
                       lean_path: str | None = None) -> dict[str, Table]:
    """Run the comparator after `head`. With `lean_path` (a built challenge library on it) Lean runs directly
    with that LEAN_PATH; otherwise inside `lake env` of `cwd`."""
    body = (GATES / "challenge_body.lean").read_text(encoding="utf-8")
    src = (head + "\n" + body.replace("{{NAMES}}", "[" + ", ".join(f"`{n}" for n in names) + "]")
           .replace("{{ROOTS}}", "[" + ", ".join(f"`{r}" for r in roots) + "]")
           .replace("{{MAIN}}", "true" if main else "false"))
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "CustodesChallenge.lean"
        f.write_text(src, encoding="utf-8")
        r = run(["lake", "env", "lean", str(f)], cwd, 3600) if lean_path is None else \
            run_lean(["lean", str(f)], cwd, lean_path, 3600)
    out = r.stdout + r.stderr
    if r.returncode != 0 or "CUSTODES_CHAL_END" not in out:
        raise GateError("challenge comparator did not complete:\n" + out[-2000:])
    rows = [json.loads(l.split("\t", 1)[1]) for l in out.splitlines() if l.startswith("CUSTODES_CHAL\t")]
    return {str(x["name"]): x for x in rows}


def digest(x: Table) -> tuple[str, str, dict[str, str]]:
    """(whole digest, statement digest, {definition: digest}) of one challenge row."""
    # universe parameters are serialized by position; their number is part of the statement
    stmt = _sha(json.dumps({"level_params": len(x["level_params"]), "statement": x["statement"]}, sort_keys=True))
    defs = {str(n): _sha(s) for n, s in x["deps"]}
    whole = _sha(json.dumps({"statement": stmt, "defs": sorted(defs.items())}, sort_keys=True))
    return whole, stmt, defs


# The challenge library (v0.1.8 step 6, Sam's decision "a", 2026-12-17). The challenge folder of a target is built
# as its own Lean library, one module per file: `<dir>/X.lean` is module `Challenge.X`, compiled with only its
# own imports (Mathlib modules, and `Challenge.Y` for another challenge file), exactly as the library module it
# mirrors is compiled with only its imports. One concatenated file instead would let Lean reuse a matcher or an
# abstracted proof made earlier in the same file (`step.match_1` where the library makes `stepQ.match_1`) and
# would hoist every module's imports over every other (a different instance found), so the comparator, which
# compares names exactly, would see differences that are not in the statements.
CHALLENGE_ROOT = "Challenge"
_MODULE_STEM = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def run_lean(cmd: list[str], cwd: Path, lean_path: str, timeout: int) -> subprocess.CompletedProcess[str]:
    env = lean_env()
    env["LEAN_PATH"] = lean_path
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env,
                              stdin=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired as e:
        raise GateError(f"timeout after {timeout}s: {' '.join(cmd)}") from e


def lake_lean_path(cwd: Path) -> str:
    """The LEAN_PATH `lake env` gives in the target's Lean project (Mathlib and the other dependencies)."""
    r = run(["lake", "env", "printenv", "LEAN_PATH"], cwd, 600)
    if r.returncode != 0 or not r.stdout.strip():
        raise GateError("could not read LEAN_PATH from lake env:\n" + (r.stdout + r.stderr)[-1000:])
    return r.stdout.strip()


def challenge_module(f: Path) -> str:
    if not _MODULE_STEM.match(f.stem):
        raise GateError(f"challenge file {f.name}: its name must be a Lean identifier (it is module "
                        f"{CHALLENGE_ROOT}.<name>)")
    return f"{CHALLENGE_ROOT}.{f.stem}"


def challenge_imports(c: LeanCtx, files: list[Path], root: Path) -> dict[str, tuple[Path, list[str]]]:
    """module -> (file, the challenge modules it imports). A challenge may not import the target's own
    libraries (it would then take its definitions from the solution); a `Challenge.X` import must be a file
    of the folder."""
    mods = {challenge_module(f): f for f in files}
    out: dict[str, tuple[Path, list[str]]] = {}
    for mod, f in mods.items():
        deps: list[str] = []
        for line in f.read_text(encoding="utf-8").splitlines():
            m = _IMPORT.match(line)
            if m:
                for imp in m.group(1).split():
                    if any(imp == lib or imp.startswith(lib + ".") for lib in c.own_libs):
                        raise GateError(f"challenge {os.path.relpath(f, root)} imports {imp}, a module of the "
                                        "target itself; a challenge must state its definitions independently")
                    if imp == CHALLENGE_ROOT or imp.startswith(CHALLENGE_ROOT + "."):
                        if imp not in mods:
                            raise GateError(f"challenge {f.name} imports {imp}, which is not a file of the "
                                            "challenge folder")
                        deps.append(imp)
            elif line.strip() and not line.lstrip().startswith("--"):
                break                                       # Lean takes imports only before anything else
        out[mod] = (f, deps)
    return out


def build_challenge_lib(c: LeanCtx, files: list[Path], root: Path, out: Path,
                        jobs: int = 4) -> tuple[str, list[str], float]:
    """Compile every challenge file as its own module into `out` (dependencies first, up to `jobs` at once).
    Returns (LEAN_PATH with the built modules on it, the modules in build order, seconds)."""
    graph = challenge_imports(c, files, root)
    src_root = out / "src"
    olean_root = out / "lib"
    (src_root / CHALLENGE_ROOT).mkdir(parents=True)
    (olean_root / CHALLENGE_ROOT).mkdir(parents=True)
    lean_path = lake_lean_path(c.cwd) + ":" + str(olean_root)
    order: list[str] = []
    done: set[str] = set()
    t0 = time.monotonic()

    def build(mod: str) -> tuple[str, subprocess.CompletedProcess[str]]:
        f, _ = graph[mod]
        stem = mod.split(".", 1)[1]
        src = src_root / CHALLENGE_ROOT / f"{stem}.lean"
        shutil.copyfile(f, src)
        o = olean_root / CHALLENGE_ROOT
        return mod, run_lean(["lean", "-R", str(src_root), "-o", str(o / f"{stem}.olean"), "-i",
                              str(o / f"{stem}.ilean"), str(src)], c.cwd, lean_path, 3600)

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        while len(done) < len(graph):
            ready = sorted(m for m, (_, deps) in graph.items() if m not in done and all(d in done for d in deps))
            if not ready:
                raise GateError("challenge files import each other in a cycle: "
                                + ", ".join(sorted(set(graph) - done)))
            for mod, r in ex.map(build, ready):
                if r.returncode != 0:
                    raise GateError(f"challenge module {mod} ({graph[mod][0].name}) did not build:\n"
                                    + (r.stdout + r.stderr)[-2000:])
                done.add(mod)
                order.append(mod)
    return lean_path, order, time.monotonic() - t0


def check_challenges(t: Target, c: LeanCtx, ccfg: Table, rep: Report, propose: bool) -> None:
    cdir = t.rel_to_cfg(ccfg["dir"])
    files = sorted(cdir.glob("*.lean"))
    if not files:
        rep.fail(f"[challenges] dir {cdir} holds no .lean challenge files"); return
    lock_path = cdir / ccfg.get("lock", "challenges.lock")
    names = challenge_names(files)
    # an unnamed instance gets a name generated from the module it is in, so the same instance would be
    # named differently in the challenge and in the solution: challenge files must name every instance
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.match(r"^\s*(?:@\[[^\]]*\]\s*)?(?:scoped\s+|local\s+)?instance\s*(?:\(priority\s*:=[^)]*\)\s*)?[:{\[(]", line):
                rep.fail(f"challenge {f.name}:{i}: unnamed instance; name it (instance instName : ...)")
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        rep.fail("a challenge theorem is stated twice: " + ", ".join(twice)); return
    if not names:
        rep.fail(f"challenge files in {cdir} state no theorem"); return
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="custodes-challenge-lib-") as td:
        lean_path, mods, secs = build_challenge_lib(c, files, t.root, Path(td))
        rep.note(f"challenge library: {len(mods)} module(s) built in {secs:.1f} s")
        head = "import Lean\n" + "".join(f"import {m}\n" for m in mods)
        chal = run_challenge_body(c.cwd, head, names, [CHALLENGE_ROOT], False, lean_path=lean_path)
    fsha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    fmod = {f.name: challenge_module(f) for f in files}
    if propose:
        lines = [LOCK_HEADER, "version = 1", ""]
        for name, h in fsha.items():
            lines += ["[[file]]", f"path = {toml_str(name)}", f"module = {toml_str(fmod[name])}",
                      f"sha256 = {toml_str(h)}", ""]
        for n in names:
            x = chal[n]
            if not x["found"]:
                raise GateError(f"challenge {n} did not elaborate")
            whole, stmt, defs = digest(x)
            lines += ["[[challenge]]", f"name = {toml_str(n)}", f"digest = {toml_str(whole)}",
                      f"statement_digest = {toml_str(stmt)}", f"statement = {toml_str(str(x['pp']))}",
                      "defs = [" + ", ".join(toml_str(f"{k} {v}") for k, v in sorted(defs.items())) + "]", ""]
        out = lock_path.with_name(lock_path.name + ".proposed")
        out.write_text("\n".join(lines), encoding="utf-8")
        rep.note(f"proposed {out.name} for {len(names)} challenge(s); the statement owner reviews it and replaces "
                 f"{lock_path.name} with it")
        return
    if not lock_path.is_file():
        rep.fail(f"challenge lock {lock_path} missing; run --propose-lock and have the statement owner review it")
        return
    if sign.enabled(t.root):
        sv = sign.verify(lock_path, t.root, "challenge-lock")
        if not sv.ok:
            rep.fail(f"challenge lock {sv.reason}")   # e.g. "challenge lock signature invalid: ..."
            return
        rep.note(f"challenge lock {lock_path.name} signed by {sv.principal}")
    else:
        rep.note(f"challenge lock {lock_path.name} is not signed yet: signing is not enabled "
                 f"(no {sign.ALLOWED_REL.as_posix()})")
    lock = toml_loads(lock_path.read_text(encoding="utf-8"))
    locked_files: dict[str, str] = {str(e["path"]): str(e["sha256"]) for e in lock.get("file", [])}
    for name in sorted(set(fsha) | set(locked_files)):
        if name not in locked_files:
            rep.fail(f"challenge file not in the lock: {name}")
        elif name not in fsha:
            rep.fail(f"the lock names a challenge file that is missing: {name}")
        elif fsha[name] != locked_files[name]:
            rep.fail(f"challenge file changed since the lock: {name}")
    for e in lock.get("file", []):     # a lock from before the challenge library has no module: path decides it
        if "module" in e and str(e["path"]) in fmod and str(e["module"]) != fmod[str(e["path"])]:
            rep.fail(f"challenge file {e['path']} builds as module {fmod[str(e['path'])]}, the lock says "
                     f"{e['module']}")
    locked: dict[str, Table] = {str(e["name"]): e for e in lock.get("challenge", [])}
    for n in sorted(set(names) - set(locked)):
        rep.fail(f"challenge {n} is stated in the challenge files but not in the lock")
    for n in sorted(set(locked) - set(names)):
        rep.fail(f"the lock names challenge {n}, which no challenge file states")
    for n in names:
        if n in locked and (not chal[n]["found"] or digest(chal[n])[0] != locked[n]["digest"]):
            rep.fail(f"challenge lock does not describe the challenge files: {n}")
    sol = run_challenge_body(c.cwd, c.head, sorted(locked), c.hash_roots, c.file_mode)
    ok = 0
    for n in sorted(locked):
        e = locked[n]
        got = sol.get(n)
        if got is None or not got["found"]:
            rep.fail(f"challenge not proved: {n} (no constant of that name in the solution)"); continue
        whole, stmt, defs = digest(got)
        if whole == e["digest"]:
            bad = sorted(set(map(str, got["axioms"])) - ALLOWED_AXIOMS)
            if bad:
                rep.fail(f"challenge {n}: the proof depends on disallowed axioms: {', '.join(bad)}"); continue
            ok += 1; continue
        if stmt != e["statement_digest"]:
            rep.fail(f"statement differs from challenge: {n}\n        challenge: {e['statement']}\n"
                     f"        solution:  {got['pp']}"); continue
        want = dict(str(d).split(" ", 1) for d in e["defs"])
        changed = sorted(k for k in set(want) | set(defs) if want.get(k) != defs.get(k))
        if not changed:   # statement and every definition agree with the lock's parts, the whole does not
            rep.fail(f"challenge lock is inconsistent for {n}: its digest does not combine its own parts"); continue
        rep.fail(f"challenge definition changed: {', '.join(changed)} (used by {n})")
    rep.note(f"challenges: {ok} of {len(locked)} proved as stated ({time.monotonic() - t0:.1f} s, "
             f"{len(files)} challenge file(s))")


# ---------------------------------------------------------------- the registry, derived from the lock (A21)
#
# With [challenges], the registry is derived from the challenge lock: every cited declaration must be a challenge
# the lock states, and its registry entry records the lock's digest for it (`challenge_digest`). `--seed` then
# only proposes (writes `<registry>.proposed`, taking `challenge_digest` from the lock, never from the solution),
# so re-seeding cannot change what G4 accepts: a registry re-derived from a weakened solution differs from the
# lock, and a registry that copies the lock still meets the comparator, which holds the solution to the lock.

REGISTRY_VS_LOCK = "registry differs from signed challenge lock"


def locked_challenges(t: Target, ccfg: Table) -> dict[str, Table] | None:
    """The lock's challenges by name, or None when there is no lock or its signature is not accepted (in both
    cases check_challenges has already reported a finding). The signature is verified again here rather than
    passed out of check_challenges, so that its lock-signature block stays as step 4 wrote it."""
    lock_path = t.rel_to_cfg(ccfg["dir"]) / ccfg.get("lock", "challenges.lock")
    if not lock_path.is_file():
        return None
    if sign.enabled(t.root) and not sign.verify(lock_path, t.root, "challenge-lock").ok:
        return None
    lock = toml_loads(lock_path.read_text(encoding="utf-8"))
    return {str(e["name"]): e for e in lock.get("challenge", [])}


def lock_digest_for(locked: dict[str, Table], decl: str) -> str | None:
    e = locked.get(decl)
    return None if e is None else str(e["digest"])


def check_registry_against_lock(rep: Report, current: dict[str, dict[str, str]], reg: dict[str, Table],
                                locked: dict[str, Table]) -> None:
    for tag, cur in sorted(current.items()):
        want = lock_digest_for(locked, cur["decl"])
        if want is None:
            rep.fail(f"{REGISTRY_VS_LOCK}: \\lean{{{tag}}} cites {cur['decl']}, which the lock does not state; "
                     "add a challenge for it and have the statement owner sign the new lock")
            continue
        old = reg.get(tag)
        if old is None:
            continue                                   # reported as "cited but not in registry"
        got = old.get("challenge_digest")
        if got != want:
            rep.fail(f"{REGISTRY_VS_LOCK}: \\lean{{{tag}}} ({cur['decl']}): the registry records "
                     f"{got or 'no challenge digest'}, the lock {want}")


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
        if "challenge_digest" in e:
            lines.append(f"challenge_digest = {toml_str(e['challenge_digest'])}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", action="store_true", help="(re)write the registry from current state")
    ap.add_argument("--propose-lock", action="store_true",
                    help="write challenges.lock.proposed for the statement owner to review (never the lock)")
    a = ap.parse_args()
    t = load_target(a.target)
    rep = Report("G4")
    ccfg: Table | None = t.cfg.get("challenges")
    if a.propose_lock:
        if not ccfg:
            raise GateError("target has no [challenges] section")
        check_challenges(t, lean_ctx(t), ccfg, rep, propose=True)
        return rep.finish()
    pcfg = t.cfg.get("papers")
    if not pcfg:
        raise GateError("target has no [papers] section")
    vac_mode = pcfg.get("vacuity", "fail")
    if vac_mode not in ("fail", "warn"):
        raise GateError(f"[papers] vacuity must be \"fail\" or \"warn\", got {vac_mode!r}")
    papers = glob_files(t.root, pcfg["tex"])
    tags = paper_tags(t, papers)
    t.refuse_empty(rep, "papers", len(papers), f"no papers match {pcfg['tex']}")
    tags = split_tags(t, pcfg, papers, tags, rep)
    if papers:                      # after the split: what counts is what this target checks itself
        t.refuse_empty(rep, "tags", len(tags), "no \\lean tags for this target in the papers: no statement was checked")
    reg_path = t.rel_to_cfg(pcfg["registry"])
    ctx = lean_ctx(t) if tags or ccfg else None
    results = resolve(ctx, list(tags)) if ctx is not None and tags else []
    locked: dict[str, Table] | None = None
    if ctx is not None and ccfg:
        check_challenges(t, ctx, ccfg, rep, propose=False)
        locked = locked_challenges(t, ccfg)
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
        if not ccfg:
            write_registry(reg_path, current)
            rep.note(f"seeded {reg_path.name} with {len(current)} entries")
            return rep.finish()
        # derived from the lock: propose only, and take each challenge digest from the lock
        if locked is not None:
            for tag, cur in sorted(current.items()):
                want = lock_digest_for(locked, cur["decl"])
                if want is None:
                    rep.fail(f"\\lean{{{tag}}} cites {cur['decl']}, which the challenge lock does not state; the "
                             "registry is derived from the lock, so add a challenge for it")
                else:
                    cur["challenge_digest"] = want
        out = reg_path.with_name(reg_path.name + ".proposed")
        write_registry(out, current)
        rep.note(f"proposed {out.name} with {len(current)} entries; {reg_path.name} is unchanged (the registry is "
                 "derived from the challenge lock; review the proposal and replace the registry with it)")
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
    if locked is not None:
        check_registry_against_lock(rep, current, reg, locked)
    rep.note(f"{len(tags)} distinct tags in {len(papers)} papers; {len(reg)} registry entries")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G4", gate)
