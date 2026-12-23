"""Compare what certificates declare under the narrow import header of emit.py and under the whole library.

Each source is compiled twice, with its own import lines and with `import Custodes` in their place. Verdict and output
(warnings, printed axioms, error messages) must agree, line numbers aside. For the accepted ones a Lean program
(SAME_DECLS) then reads both compiled files and compares every declaration: kind, type, value, and for every constant
used the module it comes from. What could not be compared is never called equal: a run without a source, a Lean
process that ended without a verdict (library not built, killed), a source that must be accepted and is not (WANT).

Lean cannot import two modules that define one name, and one certificate emitted under two engines does that
(run-7c1dae6480: stopped after 181 s of compiling). So the sources are split into groups without a common name, read
from the emitted text; check_plan refuses, by name, a plan with a clash, a missing or a repeated source. Both happen
before Lean starts. A source whose declarations cannot be read this way is refused, never guessed.

    python tools/header_compare.py --plan [SET ...]          the groups only, no Lean
    python tools/header_compare.py --work DIR [SET ...]      the comparison (compiles every source twice)

SET: examples bundled corpus engines refused famcheck (default: all). Exit: 0 equal, 1 a difference, 2 refused or
not finished."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "python")) if p not in sys.path]
from custodes_cert import certbatch, emit, heartbeats, run, schema  # noqa: E402
from gates import famcheck_check, g3_replay  # noqa: E402
from gates.common import GateError, toml_loads  # noqa: E402

LEAN = ROOT / "lean"
SETS = ("examples", "bundled", "corpus", "engines", "refused", "famcheck")
# the verdict every source of a set must have under both headers; the other sets hold accepted and rejected ones
WANT = {"examples": "ACCEPT", "bundled": "ACCEPT", "engines": "ACCEPT", "refused": "REJECT"}

# `dir` comes first on the search path, so no other folder can stand in for it. The declarations of a module are read
# from its own file, not looked up in the environment: Lean loads two modules that prove one theorem name with the same
# type and keeps one of the proofs (`subsumesInfo`, Lean/Environment.lean), so a lookup may answer for the other module.
SAME_DECLS = """import Lean
open Lean

def load (dir : System.FilePath) (ms : Array Name) : IO Environment := do
  initSearchPath (← findSysroot) [dir]
  importModules (ms.map ({ module := · })) {} (loadExts := false)

def own (env : Environment) (m : Name) : Array ConstantInfo :=
  ((env.getModuleIdx? m).map fun i => env.header.moduleData[i.toNat]!.constants).getD #[]

def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "theorem" | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot" | .inductInfo _ => "inductive" | .ctorInfo _ => "ctor" | .recInfo _ => "rec"

def value (c : ConstantInfo) : Option Expr := c.value? (allowOpaque := true)

def main (args : List String) : IO Unit := do
  let ms := (args.drop 2).toArray.map String.toName
  let ea ← load args[0]! ms
  let eb ← load args[1]! ms
  for m in ms do
    let as := own ea m
    let bs := own eb m
    let home (env : Environment) (cs : Array ConstantInfo) (n : Name) : Option Name :=
      if cs.any (·.name == n) then some m
      else (env.getModuleIdxFor? n).map fun i => env.header.moduleNames[i.toNat]!
    let same (a b : ConstantInfo) : Bool :=
      kind a == kind b && a.levelParams == b.levelParams && a.type.equal b.type &&
      (match value a, value b with | some x, some y => x.equal y | none, none => true | _, _ => false) &&
      (a.type.getUsedConstants ++ ((value a).map (·.getUsedConstants)).getD #[]).all fun u =>
        (home ea as u).isSome && home ea as u == home eb bs u
    let ok := !as.isEmpty && as.size == bs.size && as.all fun a =>
      match bs.find? (·.name == a.name) with | some b => same a b | none => false
    IO.println s!"{m} {if ok then "same" else "DIFFERENT"} {as.size}"
"""


class PlanError(ValueError):
    """The comparison is refused before Lean starts."""


# ------------------------------------------------------------------------------------------- the names a source defines

_DEFINES = frozenset(("def", "theorem", "abbrev"))
_SCOPES = frozenset(("namespace", "section", "end"))
_NEUTRAL = frozenset(("import", "set_option", "open", "noncomputable", "#print"))
# Words that add something to the environment this reader does not name, wherever they stand (`open A in instance`,
# `noncomputable instance`): no emitted source holds one.
_UNKNOWN = frozenset(("instance", "inductive", "structure", "class", "axiom", "opaque", "lemma", "mutual", "macro",
                      "macro_rules", "syntax", "notation", "infix", "infixl", "infixr", "prefix", "postfix", "elab",
                      "elab_rules", "initialize", "builtin_initialize", "private", "protected", "unsafe", "partial",
                      "deriving", "example", "alias", "export", "irreducible_def", "simproc", "run_cmd", "run_elab"))
_NAME = re.compile(r"[^\W\d][\w'!?]*(?:\.[^\W\d][\w'!?]*)*")


def defined_names(text: str) -> frozenset[str]:
    """The full names of the declarations in an emitted source, comments left out. A line that begins with a command
    this reader does not know, or a word of _UNKNOWN anywhere, is refused: what it defines is not known, so no group
    could be shown free of clashes."""
    lines = text.split("\n")
    words = list(certbatch.header_tokens(text))
    scopes: list[str] = []                          # one entry per open namespace ("" for a section)
    out: set[str] = set()
    seen = -1
    for k, (line, word) in enumerate(words):
        first, seen = line != seen, line
        if word in _UNKNOWN or (first and lines[line].startswith(word) and word not in _DEFINES | _SCOPES | _NEUTRAL):
            raise PlanError(f"line {line + 1}: cannot tell what `{word}` defines")
        if word not in _DEFINES | _SCOPES:
            continue
        after = words[k + 1] if k + 1 < len(words) else (-1, "")
        m = _NAME.match(after[1])
        if word in _DEFINES or word == "namespace":
            if m is None or m.group().startswith("_root_"):
                raise PlanError(f"line {line + 1}: `{word}` without a name that can be read")
            if word == "namespace":
                scopes.append(m.group())
            else:
                out.add(".".join([*filter(None, scopes), m.group()]))
        elif word == "section":
            scopes.append("")
        elif not scopes:
            raise PlanError(f"line {line + 1}: `end` closes nothing")
        else:
            scopes.pop()
    if scopes:
        raise PlanError("a namespace or section is not closed")
    return frozenset(out)


def names_of(sources: Mapping[str, str]) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for mod, text in sources.items():
        try:
            out[mod] = defined_names(text)
        except PlanError as e:
            raise PlanError(f"{mod}: {e}") from e
    return out


# ------------------------------------------------------------------------------------------------------------ the plan

def groups(sources: Mapping[str, str]) -> list[list[str]]:
    """The sources (module name -> text) in groups without a common name: first fit, in the order given."""
    out: list[tuple[set[str], list[str]]] = []
    for mod, names in names_of(sources).items():
        for taken, members in out:
            if taken.isdisjoint(names):
                taken |= names
                members.append(mod)
                break
        else:
            out.append((set(names), [mod]))
    return [members for _, members in out]


def check_plan(plan: Sequence[Sequence[str]], sources: Mapping[str, str]) -> None:
    """Refuse a plan Lean could not load, or one that does not hold every source exactly once, or holds none."""
    if not sources:
        raise PlanError("no source to compare")
    placed = [m for g in plan for m in g]
    wrong = sorted({m for m in placed if placed.count(m) > 1 or m not in sources} | (sources.keys() - set(placed)))
    if wrong:
        raise PlanError(f"not in exactly one group: {', '.join(wrong)}")
    names = names_of(sources)
    for g in plan:
        owner: dict[str, str] = {}
        for mod in g:
            for n in sorted(names[mod]):
                if n in owner:
                    raise PlanError(f"{owner[n]} and {mod} both define {n}: they cannot be loaded together")
                owner[n] = mod


def with_modules(labeled: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Module name -> text for (label, text) pairs. The name holds the place in the list, so two sources never share
    one file, also when their labels are equal (every refused fixture of G5 is called bad.json)."""
    return {f"C{i}_" + re.sub(r"[^A-Za-z0-9]+", "_", label): text for i, (label, text) in enumerate(labeled)}


def distinct(labeled: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Each text once, under its first label: several sets hold the same certificate."""
    first: dict[str, str] = {}
    for label, text in labeled:
        first.setdefault(text, label)
    return [(label, text) for text, label in first.items()]


# --------------------------------------------------------------------------------------------------------- the sources

def _load(p: Path) -> dict[str, object]:
    c: object = json.loads(p.read_text(encoding="utf-8"))
    return {str(k): v for k, v in c.items()} if schema.is_obj(c) else {}


def certificate(p: Path, band: int | None = None, engine: str = "auto") -> tuple[str, str]:
    """(label, emitted source with its axioms printed) of one certificate file."""
    src, result = emit.emit(_load(p), band, engine, heartbeats.declared(p))
    where = p.relative_to(ROOT).with_suffix("") if p.is_relative_to(ROOT) else Path(p.stem)
    return f"{where} {engine} {band}", f"{src}\n#print axioms {result}\n"


def _certs(d: Path) -> list[Path]:
    return [p for p in sorted(d.rglob("*.json")) if "spec_id" in _load(p)]


def _famcheck() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for t in sorted((ROOT / "gates/fixtures/famcheck").glob("*/*.toml")):
        table = toml_loads(t.read_text(encoding="utf-8"))
        cfg = table.get("famcheck")
        if cfg is None:
            continue
        defs = (t.parent / cfg["lean"]).read_text(encoding="utf-8") if cfg.get("lean") else ""
        for i, e in enumerate(table["cert"]):
            out.append((f"famcheck {t.parent.name} {i}", famcheck_check.case_source(
                _load(t.parent / e["file"]), cfg["real"], cfg["checker"], defs, e.get("patch"))))
    return out


def labeled_sources(name: str) -> list[tuple[str, str]]:
    """The (label, source) pairs of one of SETS."""
    py = ROOT / "python"
    if name in ("examples", "corpus"):
        return [certificate(p, run.auto_band(_load(p))) for p in _certs(py / name)]
    if name == "bundled":
        return [certificate(p) for p in _certs(py / "custodes_cert/selftest_certs")]
    if name == "engines":
        return [certificate(p, b, "matrix") for p in _certs(py / "examples") if p.stem != "det_pivot" for b in (None, 1)]
    if name == "refused":
        return [certificate(p) for d in sorted((ROOT / "gates/fixtures/g5").glob("fail_*_kernel_rejects"))
                for p in _certs(d)]
    if name == "famcheck":
        return _famcheck()
    raise PlanError(f"no such set: {name}")


# ------------------------------------------------------------------------------------------------ the comparison (Lean)

def whole_library(src: str) -> str:
    """The source with `import Custodes` in place of its own import lines."""
    head, sep, rest = src.partition("\n\n/-! GENERATED")
    if not sep or not all(ln.startswith("import Custodes.") for ln in head.split("\n")):
        raise PlanError("not an emitted source: no import lines followed by the GENERATED line")
    return f"import Custodes{sep}{rest}"


def lean(*args: str) -> tuple[int, str]:
    env = {**os.environ, "LEAN_PATH": g3_replay.lean_path(LEAN, None), "LEAN_NUM_THREADS": "2"}
    r = subprocess.run(["lake", "env", "lean", *args], cwd=LEAN, env=env, capture_output=True, text=True,
                       timeout=3000, check=False)
    return r.returncode, r.stdout + r.stderr


def outcome(rc: int, log: str) -> tuple[str, str]:
    """What must be equal under both headers: the verdict and all that Lean says. The headers differ in length, so the
    line number of a message is left out. A refusal whose text leaves the value of the check open is a REJECT here:
    the two answers are compared, no verdict is given (run.settle_failure asks the kernel again for that)."""
    verdict = "ACCEPT" if rc == 0 else run.classify_failure(log, rc)[0]
    return "REJECT" if verdict == run.UNSETTLED else verdict, re.sub(r"(\.lean):\d+:(?=\d+: )", r"\1:", log)


def compare(pairs: Mapping[str, tuple[str, str]], work: Path, plan: Sequence[Sequence[str]] | None = None,
            say: Callable[[str], None] = print, want: Mapping[str, str] | None = None) -> list[str]:
    """Compile both sides of each module (name -> narrow source, wide source) and return the differences, and what
    could not be compared. `want`: module -> the verdict it must have. The plan is made and checked before the first
    Lean process starts. `work` must be new or empty: a file of an earlier run could be read for one of this run."""
    sides = [{m: p[i] for m, p in pairs.items()} for i in (0, 1)]
    plan = groups(sides[0]) if plan is None else plan
    for side in sides:
        check_plan(plan, side)
    if work.exists() and any(work.iterdir()):
        raise PlanError(f"{work} is not empty")
    say(f"{len(pairs)} sources in {len(plan)} groups")

    def compiled(job: tuple[str, int]) -> tuple[str, str]:
        mod, i = job
        d = work / str(i)
        (d / f"{mod}.lean").write_text(pairs[mod][i], encoding="utf-8")
        rc, log = lean(f"--root={d}", str(d / f"{mod}.lean"), "-o", str(d / f"{mod}.olean"))
        if rc == 0 and not (d / f"{mod}.olean").is_file():
            raise RuntimeError(f"{mod}: Lean ended with 0 and wrote no .olean file: {log[-1500:]}")
        return outcome(rc, log.replace(str(d), ""))

    for i in (0, 1):
        (work / str(i)).mkdir(parents=True, exist_ok=True)
    jobs = [(m, i) for m in pairs for i in (0, 1)]
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        said = dict(zip(jobs, ex.map(compiled, jobs)))
    out: list[str] = []
    accepted: list[str] = []
    for m in pairs:
        a, b = said[m, 0], said[m, 1]
        if a != b:
            out.append(f"{m}: {a} | {b}")
        elif a[0] == "ERROR":
            out.append(f"{m}: not compared, no verdict under either header: {a[1].strip()[-300:]}")
        elif a[0] != (need := (want or {}).get(m, a[0])):
            out.append(f"{m}: {a[0]} under both headers, not {need}")
        if a[0] == b[0] == "ACCEPT":
            accepted.append(m)
        elif a == b:
            say(f"{m}: {a[0]} under both headers: {next(iter(a[1].strip().splitlines()), '')}")
    program = work / "same.lean"
    program.write_text(SAME_DECLS, encoding="utf-8")
    count = 0
    for g in plan:
        ms = [m for m in g if m in accepted]
        if not ms:
            continue
        rc, log = lean("--run", str(program), str(work / "0"), str(work / "1"), *ms)
        told = {m: (word, int(n)) for m, word, n in re.findall(r"^(\S+) (same|DIFFERENT) (\d+)$", log, re.M)}
        if rc != 0 or told.keys() != set(ms):
            raise RuntimeError(f"comparing the declarations failed: {log[-1500:]}")
        count += sum(n for _, n in told.values())
        out += [f"{m}: declarations differ" for m in ms if told[m][0] != "same"]
    say(f"{len(accepted)} accepted, their {count} declarations compared; {len(pairs) - len(accepted)} not accepted "
        f"under both headers; {len(out)} differences")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("sets", nargs="*", metavar="SET", help=" ".join(SETS))
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--plan", action="store_true", help="print the groups; no Lean")
    how.add_argument("--work", type=Path, help="folder for the compiled files")
    a = ap.parse_args(argv)
    try:
        chosen = {name: labeled_sources(name) for name in a.sets or SETS}
        if empty := [name for name, found in chosen.items() if not found]:
            raise PlanError(f"no source in: {', '.join(empty)}")
        sources = with_modules(distinct(s for found in chosen.values() for s in found))
        verdict = {text: WANT[name] for name in reversed(chosen) if name in WANT for _, text in chosen[name]}
        if a.plan:
            plan = groups(sources)
            check_plan(plan, sources)
            for i, g in enumerate(plan):
                print(f"group {i}: {len(g)} sources: {' '.join(g)}")
            return 0
        differ = compare({m: (s, whole_library(s)) for m, s in sources.items()}, a.work.resolve(),
                         want={m: verdict[s] for m, s in sources.items() if s in verdict})
    except PlanError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (GateError, OSError, RuntimeError, subprocess.SubprocessError) as e:
        print(f"not finished: {e}", file=sys.stderr)
        return 2
    print("\n".join(differ) if differ else "no difference")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
