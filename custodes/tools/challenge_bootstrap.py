"""Bootstrap the challenge files of a target from its current library (v0.1.8 step 6.5). One-time tool.

The challenge files are the statement owner's text: what the solution must prove. To lock the statements the
custodes registry cites TODAY, this tool writes them from the library as it stands, so the first lock records
the present statements and not a retyped approximation. Its output is a PROPOSAL: the statement owner reads
the files, runs `gates/g4_registry.py --propose-lock`, reviews the proposed lock and signs it. Running this tool
again on a weakened library proposes the weakened statements; nothing it writes is accepted without the
owner's signature, which is why the tool may live in the checkout.

What it writes into the output folder (`challenges/<target>/`):
* one file per library module in the transitive import closure of the cited declarations, in import order
  (`NN_<Module>.lean`): the module's text with its Mathlib imports, its imports of the library dropped (a
  challenge may not import the target), every `theorem`/`lemma` proof replaced by `sorry` and the keyword
  written `lemma` (so that it is not itself a challenge), `example`s and `#` commands removed, every unnamed
  instance named by its full generated name (`instance _root_.Full.Name`), each cited theorem renamed
  `<name>_challenge_stmt`, and the module wrapped in its own `section` so that its `open`s and `variable`s do
  not leak into the next file;
* `ZZ_Statements.lean`: one challenge per cited declaration, stated at top level under its full name with the
  type of the renamed statement: `theorem Full.Name : type_of% @Full.Name_challenge_stmt := sorry`.

Instance names are read from Lean itself: the tool elaborates the files once (without the library) and asks
the environment which instances each line declared.

Usage: python3 tools/challenge_bootstrap.py --root . --registry registry/custodes.toml --out challenges/custodes
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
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
    """(body, Mathlib-side imports, cited names found)."""
    lines = text.splitlines()
    ext = [m for m in imports_of(text)]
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
    for kind, name in reversed(ns):
        out.append(f"end {name}" if kind == "ns" or name else "end")
    return "\n".join(out) + "\n", [i for i in ext], found


def lean_run(lean_dir: Path, src: str, timeout: int) -> str:
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.elan' / 'bin'}:{env.get('PATH', '')}"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ChallengeProbe.lean"
        f.write_text(src, encoding="utf-8")
        r = subprocess.run(["lake", "env", "lean", str(f)], cwd=lean_dir, capture_output=True, text=True,
                           timeout=timeout, env=env, check=False)
    return r.stdout + r.stderr


PROBE = """
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  for (n, _) in env.constants.map₂.toList do
    if (← liftTermElabM (Meta.isInstance n)) then
      if let some r ← findDeclarationRanges? n then
        IO.println s!"CHALINST\\t{r.range.pos.line}\\t{n}"
  IO.println "CHALINST_END"
"""


def env_source(files: list[Path]) -> tuple[str, list[tuple[Path, int, int]]]:
    """The challenge files as one Lean source, as gates/g4_registry.challenge_env builds it, and for each file
    (path, first line of its body in the source, line of the body's first line in the file)."""
    imports: list[str] = []
    bodies: list[tuple[Path, int, str]] = []
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            m = re.match(r"^\s*import\s+(.+)$", line)
            if m:
                imports += m.group(1).split()
            elif line.strip() and not line.lstrip().startswith("--"):
                bodies.append((f, i, "\n".join(lines[i:])))
                break
    head = "import Lean\n" + "".join(f"import {m}\n" for m in dict.fromkeys(imports)) + "\n"
    src = head
    where: list[tuple[Path, int, int]] = []
    for k, (f, first, body) in enumerate(bodies):
        if k:
            src += "\n\n"
        where.append((f, src.count("\n") + 1, first + 1))
        src += body
    return src + "\n", where


def name_instances(files: list[Path], lean_dir: Path) -> int:
    src, where = env_source(files)
    out = lean_run(lean_dir, src + PROBE, 3600)
    if "CHALINST_END" not in out:
        raise RuntimeError("instance probe did not complete:\n" + out[-4000:])
    errs = [ln for ln in out.splitlines() if ": error" in ln]
    if errs:
        raise RuntimeError("challenge files do not elaborate:\n" + "\n".join(errs[:40]))
    by_file: dict[Path, dict[int, str]] = {}
    for ln in out.splitlines():
        if ln.startswith("CHALINST\t"):
            _, line_s, name = ln.split("\t")
            line = int(line_s)
            for f, start, first in reversed(where):
                if line >= start:
                    by_file.setdefault(f, {})[line - start + first] = name
                    break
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
    return named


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
    for k, mod in enumerate(order):
        text = module_path(src, mod).read_text(encoding="utf-8")
        body, imps, found = transform(text, cited)
        found_all += found
        ext = [i for i in imps if not (i == a.lib or i.startswith(a.lib + "."))]
        f = out / f"{k:02d}_{mod.replace('.', '_')}.lean"
        hdr = "".join(f"import {i}\n" for i in ext)
        f.write_text(hdr + f"-- Challenge definitions from {mod} (bootstrapped from the library by "
                     "tools/challenge_bootstrap.py;\n-- proofs replaced by sorry, theorems written as lemma, "
                     "cited theorems renamed *" + SUFFIX + ").\n"
                     f"section\n{body}end\n", encoding="utf-8", newline="\n")
        files.append(f)
    missing = sorted(cited - set(found_all))
    if missing:
        raise SystemExit("cited declarations not found as theorems in the closure: " + ", ".join(missing))
    stm = ["-- The challenges: every declaration registry/custodes.toml cites, stated under its full name with the",
           "-- statement written at its *" + SUFFIX + " lemma in the files before this one.", ""]
    for n in sorted(cited):
        stm.append(f"theorem {n} : type_of% @{n}{SUFFIX} := sorry")
        stm.append("")
    (out / "ZZ_Statements.lean").write_text("\n".join(stm), encoding="utf-8", newline="\n")
    files.append(out / "ZZ_Statements.lean")
    named = name_instances(files, root / "lean")
    print(json.dumps({"modules": len(order), "challenges": len(cited), "instances_named": named,
                      "files": len(files)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
