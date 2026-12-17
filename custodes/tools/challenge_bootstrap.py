"""Bootstrap the challenge files of a target from its current library (v0.1.8 step 6.5). One-time tool.

The challenge files are the statement owner's text: what the solution must prove. To lock the statements the
custodes registry cites TODAY, this tool writes them from the library as it stands, so the first lock records
the present statements and not a retyped approximation. Its output is a PROPOSAL: the statement owner reads
the files, runs `gates/g4_registry.py --propose-lock`, reviews the proposed lock and signs it. Running this tool
again on a weakened library proposes the weakened statements; nothing it writes is accepted without the
owner's signature, which is why the tool may live in the checkout.

What it writes into the output folder (`challenges/<target>/`), which G4 builds as its own Lean library (file
`X.lean` is module `Challenge.X`, compiled with only its own imports):
* one file per library module in the transitive import closure of the cited declarations
  (`Custodes_Algebra_Octonion.lean` mirrors `Custodes.Algebra.Octonion`): the module's text with its imports in
  their order, an import of a library module rewritten to the mirroring challenge module (a challenge may not
  import the target), every `theorem`/`lemma` proof replaced by `sorry` and the keyword written `lemma` (so
  that it is not itself a challenge), `example`s and `#` commands removed, every unnamed instance named by its
  full generated name (`instance _root_.Full.Name`), and each cited theorem renamed `<name>_challenge_stmt`;
* `Statements.lean`: one challenge per cited declaration, stated at top level under its full name with the
  type of the renamed statement: `theorem Full.Name : type_of% @Full.Name_challenge_stmt := sorry`.

Instance names are read from Lean itself: the tool builds the challenge library once (without the target's
library) and asks it which instances each line declared.

Usage: python3 tools/challenge_bootstrap.py --root . --registry registry/custodes.toml --out challenges/custodes
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates import g4_registry as g4  # noqa: E402
from gates.common import toml_loads  # noqa: E402

SUFFIX = "_challenge_stmt"
THM = re.compile(r"^((?:@\[[^\]]*\]\s*)*)((?:(?:private|protected|noncomputable|nonrec)\s+)*)(theorem|lemma)(\s+)(\S+)")
INST = re.compile(r"^((?:@\[[^\]]*\]\s*)*(?:(?:noncomputable|scoped|local|private|protected)\s+)*instance\b"
                  r"(?:\s*\(priority\s*:=[^)]*\))?)(\s*)(?=[:{\[(])")
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)*(?:(?:noncomputable|private|protected|scoped|local)\s+)*"
                  r"(?:def|abbrev|theorem|lemma|structure|inductive|class|instance|opaque|axiom)\b")
OPEN_NS = re.compile(r"^namespace\s+(\S+)")
OPEN_SEC = re.compile(r"^(?:noncomputable\s+)?section\b\s*(\S*)")
END = re.compile(r"^end\b\s*(\S*)")
BRACKETS = {"(": ")", "[": "]", "{": "}", "⟨": "⟩", "⦃": "⦄"}


def module_path(src: Path, mod: str) -> Path:
    return src / (mod.replace(".", "/") + ".lean")


def imports_of(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^import\s+(.+)$", line)
        if m:
            out += m.group(1).split()
    return out


def closure(src: Path, lib: str, mods: list[str]) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []

    def visit(m: str) -> None:
        if m in seen or not (m == lib or m.startswith(lib + ".")):
            return
        seen.add(m)
        for i in imports_of(module_path(src, m).read_text(encoding="utf-8")):
            visit(i)
        order.append(m)

    for m in mods:
        visit(m)
    return order


def chunks(lines: list[str]) -> list[list[str]]:
    """Top-level commands: a new one starts at a non-blank line in column 0 outside a block comment that is not
    a continuation (`|` alternatives, termination clauses, closing brackets)."""
    out: list[list[str]] = []
    depth = 0
    for line in lines:
        starts = (depth == 0 and line[:1] not in ("", " ", "\t", "|", ")", "]", "}", "⟩")
                  and not line.startswith(("termination_by", "decreasing_by", "where")))
        if starts or not out:
            out.append([line])
        else:
            out[-1].append(line)
        depth += len(re.findall(r"/-", line)) - len(re.findall(r"-/", line))
        depth = max(depth, 0)
    return out


def cut_proof(text: str) -> str:
    """The theorem's signature followed by `:= sorry`: everything from the first `:=` (or first line starting
    with `|`) at bracket depth 0, outside comments and strings, is the proof."""
    stack: list[str] = []
    pending_let = 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/-", i):
            d, i = 1, i + 2
            while i < n and d:
                if text.startswith("/-", i):
                    d, i = d + 1, i + 2
                elif text.startswith("-/", i):
                    d, i = d - 1, i + 2
                else:
                    i += 1
            continue
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if c in BRACKETS:
            stack.append(BRACKETS[c])
        elif stack and c == stack[-1]:
            stack.pop()
        elif not stack and re.match(r"(?:let|have)\s", text[i:i + 5]) and (i == 0 or not (text[i - 1].isalnum()
                                                                                    or text[i - 1] in "_.'")):
            pending_let += 1                   # a `let x := v` in the statement: its `:=` is not the proof
        elif not stack and text.startswith(":=", i):
            if pending_let:
                pending_let -= 1
                i += 2
                continue
            return text[:i].rstrip() + " := sorry\n"
        elif not stack and c == "\n" and re.match(r"[ \t]*\|\s", text[i + 1:i + 40]):   # match alternatives
            return text[:i].rstrip() + " := sorry\n"
        i += 1
    raise ValueError("no proof found in:\n" + text[:400])


def transform(text: str, cited: set[str]) -> tuple[str, list[str], list[str]]:
    """(body, the module's imports in order, cited names found)."""
    lines = text.splitlines()
    body = [ln for ln in lines if not re.match(r"^import\s", ln)]
    ns: list[tuple[str, str]] = []          # ("ns" | "sec", name)
    out: list[str] = []
    found: list[str] = []
    for ch in chunks(body):
        head = ch[0]
        if head.startswith(("example", "#")) or re.match(r"^(?:@\[[^\]]*\]\s*)*example\b", head):
            continue
        m = THM.match(head)
        if m:
            name = m.group(5)
            cur = ".".join(n for k, n in ns if k == "ns" and n)
            full = name[len("_root_."):] if name.startswith("_root_.") else (f"{cur}.{name}" if cur else name)
            if full in cited:
                found.append(full)
                name = name + SUFFIX
            rest = "\n".join(ch)[m.end():]
            new_head = f"{m.group(1)}{m.group(2)}lemma{m.group(4)}{name}"
            out.append(cut_proof(new_head + rest).rstrip("\n"))
            continue
        if (mm := OPEN_NS.match(head)):
            ns.append(("ns", mm.group(1)))
        elif (mm := OPEN_SEC.match(head)) and not head.startswith("section_"):
            ns.append(("sec", mm.group(1)))
        elif END.match(head) and ns:
            ns.pop()
        out.extend(ch)
    return "\n".join(out) + "\n", imports_of(text), found


def stem_of(mod: str) -> str:
    """File stem of the challenge module mirroring library module `mod` (module Challenge.<stem>)."""
    return mod.replace(".", "_")


# Every instance the challenge library declares, with its module and line (declaration ranges are stored in
# the .olean files).
PROBE = """
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let mods := env.header.moduleNames
  for (n, _) in env.constants.map₁.toList do
    if let some i := env.getModuleIdxFor? n then
      let m := mods[i.toNat]!
      if (`Challenge).isPrefixOf m && m != `Challenge then
        if (← liftTermElabM (Meta.isInstance n)) then
          if let some r ← findDeclarationRanges? n then
            IO.println s!"CHALINST\\t{m}\\t{r.range.pos.line}\\t{n}"
  IO.println "CHALINST_END"
"""


def name_instances(files: list[Path], ctx: g4.LeanCtx, root: Path) -> tuple[int, float]:
    """Build the challenge library, ask it which instances each file declares, and write their generated names
    into the unnamed `instance` lines. Returns (instances named, build seconds)."""
    with tempfile.TemporaryDirectory(prefix="challenge-bootstrap-") as td:
        lean_path, mods, secs = g4.build_challenge_lib(ctx, files, root, Path(td))
        src = Path(td) / "Probe.lean"
        src.write_text("import Lean\n" + "".join(f"import {m}\n" for m in mods) + PROBE, encoding="utf-8")
        r = g4.run_lean(["lean", str(src)], ctx.cwd, lean_path, 3600)
    out = r.stdout + r.stderr
    if r.returncode != 0 or "CHALINST_END" not in out:
        raise RuntimeError("instance probe did not complete:\n" + out[-4000:])
    by_file: dict[Path, dict[int, str]] = {}
    file_of = {g4.challenge_module(f): f for f in files}
    for ln in out.splitlines():
        if ln.startswith("CHALINST\t"):
            _, mod, line_s, name = ln.split("\t")
            by_file.setdefault(file_of[mod], {})[int(line_s)] = name
    named = 0
    for f, at in by_file.items():
        lines = f.read_text(encoding="utf-8").splitlines()
        for ln_no, name in at.items():
            # the range may start at a doc comment or attribute above the `instance` line: look forward, but
            # stop at the first other declaration (a derived instance has no `instance` line of its own)
            for i in range(ln_no - 1, min(ln_no + 20, len(lines))):
                m = INST.match(lines[i])
                if m:
                    lines[i] = lines[i][:m.end(1)] + f" _root_.{name} " + lines[i][m.end():]
                    named += 1
                    break
                if i > ln_no - 1 and DECL.match(lines[i]):
                    break
        f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return named, secs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--registry", default="registry/custodes.toml")
    ap.add_argument("--lib", default="Custodes")
    ap.add_argument("--src", default="lean", help="the library's source folder, relative to the root")
    ap.add_argument("--out", default="challenges/custodes")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    src = root / a.src
    reg: list[dict[str, object]] = toml_loads((root / a.registry).read_text(encoding="utf-8")).get("entry", [])
    cited = {str(e["decl"]) for e in reg}
    mods = sorted({str(e["module"]) for e in reg})
    order = closure(src, a.lib, mods)
    out = root / a.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.lean"):
        old.unlink()
    files: list[Path] = []
    found_all: list[str] = []
    holds_cited: list[str] = []
    for mod in order:
        text = module_path(src, mod).read_text(encoding="utf-8")
        body, imps, found = transform(text, cited)
        found_all += found
        if found:
            holds_cited.append(mod)
        own = [i for i in imps if i == a.lib or i.startswith(a.lib + ".")]
        if any(i not in order for i in own):
            raise SystemExit(f"{mod} imports a library module outside the closure: {own}")
        hdr = "".join(f"import {g4.CHALLENGE_ROOT}.{stem_of(i)}\n" if i in own else f"import {i}\n" for i in imps)
        f = out / f"{stem_of(mod)}.lean"
        f.write_text(hdr + f"-- Challenge definitions mirroring {mod}, bootstrapped from the library by "
                     "tools/challenge_bootstrap.py:\n-- proofs replaced by sorry, theorems written as lemma, "
                     "cited theorems renamed *" + SUFFIX + ".\n" + body, encoding="utf-8", newline="\n")
        files.append(f)
    missing = sorted(cited - set(found_all))
    if missing:
        raise SystemExit("cited declarations not found as theorems in the closure: " + ", ".join(missing))
    stm = [f"import {g4.CHALLENGE_ROOT}.{stem_of(m)}" for m in holds_cited]
    stm += ["-- The challenges: every declaration registry/custodes.toml cites, stated under its full name with the",
            "-- statement written at its *" + SUFFIX + " lemma in the module it is imported from.", ""]
    for n in sorted(cited):
        stm.append(f"theorem {n} : type_of% @{n}{SUFFIX} := sorry")
        stm.append("")
    (out / "Statements.lean").write_text("\n".join(stm), encoding="utf-8", newline="\n")
    files.append(out / "Statements.lean")
    ctx = g4.LeanCtx(root / "lean", "", "", "", [a.lib], [a.lib], False)
    named, secs = name_instances(files, ctx, root)
    print(json.dumps({"modules": len(order), "challenges": len(cited), "instances_named": named,
                      "files": len(files), "library_build_s": round(secs, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
