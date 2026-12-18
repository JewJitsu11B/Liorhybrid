"""Write a Lean module that has the kernel check an LRAT refutation with `Custodes.Social.Rup`.

Usage:
  rup_lean.py --cnf F.cnf --lrat F.lrat --module NAME --out DIR [--chunk-steps S] [--int]
              [--heartbeats N] [--fault KIND]
  rup_lean.py --complete K --module NAME --out DIR [...]

The proof is trimmed to the steps the empty clause depends on. Trimming and every other step here is
untrusted preprocessing: the kernel checks whatever is emitted, and the theorem is stated over the full
input CNF. Literals are written as `Nat` codes (`2 v`, `2 v + 1`); with `--int` the CNF is written in
DIMACS `Int` literals and converted by `ofDimacs` inside the kernel (for measuring that path).

`--chunk-steps S` checks the steps in chunks of S, one `decide +kernel` theorem per chunk, composed by
`stepsOk_append_of`. Without it one theorem checks the whole proof.

`--fault KIND` plants a corruption and states that the checker refuses it (`check ... = false`):
  hint    the last hint of the last step is dropped (no conflict),
  clause  the first literal of the first non-empty step clause is flipped,
  input   the first input clause the proof uses as a hint is deleted (CNF weakened),
  empty   the step deriving the empty clause is removed,
  asis    nothing is changed (for a proof attached to a different, satisfiable CNF).

`--heartbeats N` writes `set_option maxHeartbeats N`; the default writes no option, so the toolchain's
default limit applies (whether a certificate may lift it is an open G2 policy decision).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

Clause = list[int]
Step = tuple[int, Clause, list[int]]


def read_cnf(path: Path) -> list[Clause]:
    out: list[Clause] = []
    cur: Clause = []
    for line in path.read_text().splitlines():
        if line[:1] in ("c", "p") or not line.strip():
            continue
        for tok in line.split():
            v = int(tok)
            if v == 0:
                out.append(cur)
                cur = []
            else:
                cur.append(v)
    return out


def read_lrat(path: Path, nclauses: int) -> list[Step]:
    steps: dict[int, tuple[Clause, list[int]]] = {}
    empty = None
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[1] == "d":
            continue
        nums = [int(x) for x in t[1:]]
        z = nums.index(0)
        sid = int(t[0])
        steps[sid] = (nums[:z], nums[z + 1:-1])
        if z == 0:
            empty = sid
            break
    if empty is None:
        raise SystemExit("rup_lean: the LRAT file derives no empty clause")
    core: set[int] = set()
    stack = [empty]
    while stack:
        s = stack.pop()
        if s in core or s not in steps:
            continue
        core.add(s)
        stack.extend(h for h in steps[s][1] if h > nclauses)
    return [(s, *steps[s]) for s in sorted(core)]


def complete(k: int) -> tuple[list[Clause], list[Step]]:
    """All 2^k full clauses over k variables and their level-by-level resolution refutation."""
    clauses: list[Clause] = []
    ids: dict[tuple[int, ...], int] = {}
    for signs in itertools.product((1, -1), repeat=k):
        c = tuple(s * (v + 1) for v, s in enumerate(signs))
        clauses.append(list(c))
        ids[c] = len(clauses)
    steps: list[Step] = []
    nxt = len(clauses) + 1
    level = dict(ids)
    for v in range(k, 0, -1):
        new: dict[tuple[int, ...], int] = {}
        for c, cid in level.items():
            if c[-1] == v:
                base = c[:-1]
                steps.append((nxt, list(base), [cid, level[base + (-v,)]]))
                new[base] = nxt
                nxt += 1
        level = new
    return clauses, steps


def code(lit: int) -> int:
    return 2 * lit if lit > 0 else 2 * (-lit) + 1


def plant(kind: str, cnf: list[Clause], proof: list[Step]) -> tuple[list[Clause], list[Step]]:
    cnf = [list(c) for c in cnf]
    proof = [(i, list(c), list(h)) for i, c, h in proof]
    if kind == "hint":
        i, c, h = proof[-1]
        proof[-1] = (i, c, h[:-1])
    elif kind == "clause":
        j = next(n for n, s in enumerate(proof) if s[1])
        i, c, h = proof[j]
        proof[j] = (i, [-c[0]] + c[1:], h)
    elif kind == "input":
        used = next(h for _, _, hs in proof for h in hs if h <= len(cnf))
        del cnf[used - 1]
    elif kind == "empty":
        proof = [s for s in proof if s[1]]
    elif kind == "asis":
        pass
    else:
        raise SystemExit(f"rup_lean: unknown fault {kind}")
    return cnf, proof


LONG = 128


class Emitter:
    """Writes `def`s so that no single definition holds more than `LONG` elements. A long list becomes
    sub-definitions joined by `concat` (`List.flatten` written with recursors, so the kernel reduces it
    by iota), in a tree when there are many. Measured reasons: one list
    literal of about 1,700 elements, or one definition of a few thousand elements even when split
    inside, exceeds the default `maxRecDepth`; and `f0 ++ f1 ++ ...` nests to the left, so the kernel
    re-walks every earlier part for each later one (8.7 GB on 545 parts)."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.n = 0

    def fresh(self, base: str) -> str:
        self.n += 1
        return f"{base}_{self.n}"

    def emit(self, name: str, typ: str, items: list[str], size: int = LONG) -> None:
        if len(items) <= size:
            self.lines.append(f"def {name} : {typ} := [" + ", ".join(items) + "]")
            return
        subs: list[str] = []
        for j in range(0, len(items), size):
            subs.append(self.fresh(name))
            self.lines.append(f"def {subs[-1]} : {typ} := [" + ", ".join(items[j:j + size]) + "]")
        self.join(name, typ, subs)

    def join(self, name: str, typ: str, subs: list[str]) -> None:
        while len(subs) > LONG:
            groups: list[str] = []
            for j in range(0, len(subs), LONG):
                groups.append(self.fresh(name + "_g"))
                self.lines.append(f"def {groups[-1]} : {typ} := concat [" + ", ".join(subs[j:j + LONG]) + "]")
            subs = groups
        self.lines.append(f"def {name} : {typ} := concat [" + ", ".join(subs) + "]")

    def value(self, base: str, typ: str, xs: list[int]) -> str:
        """A short list inline; a long one as its own definitions, referenced by name."""
        if len(xs) <= LONG:
            return "[" + ", ".join(map(str, xs)) + "]"
        name = self.fresh(base)
        self.emit(name, typ, [str(x) for x in xs])
        return name


def render(cnf: list[Clause], proof: list[Step], mod: str, chunk_steps: int | None, use_int: bool,
           heartbeats: int | None, expect_false: bool, part_size: int = 32) -> str:
    ns = f"W1s3.{mod}"
    head = ["import Custodes.Social.Rup", ""]
    if heartbeats is not None:
        head.append(f"set_option maxHeartbeats {heartbeats}")
    head += ["", f"namespace {ns}", "open Custodes.Social.Rup", "",
             "-- data joined by `concat` (kernel-only, see Rup.lean): no compiled code", "noncomputable section", ""]
    e = Emitter()
    ctyp = "List Int" if use_int else "Clause"
    items = [e.value("w", ctyp, c if use_int else [code(x) for x in c]) for c in cnf]
    e.emit("cnfZ" if use_int else "cnf", f"List ({ctyp})", items, part_size)
    if use_int:
        e.lines.append("def cnf : List Clause := ofDimacs cnfZ")
    sn: list[str] = []
    for n, (a, c, h) in enumerate(proof):
        sn.append(f"s{n}")
        cl = e.value(f"sc{n}", "Clause", [code(x) for x in c])
        hs = e.value(f"sh{n}", "List Nat", h)
        e.lines.append(f"def s{n} : Step := ({a}, {cl}, {hs})")
    e.lines.append("")
    lines = head + e.lines
    if expect_false:
        e.lines = []
        e.emit("proof", "List Step", sn)
        lines += e.lines
        lines.append("theorem refused : check cnf proof = false := by decide +kernel")
        lines += ["", "end", "", f"end {ns}", "", f"#print axioms {ns}.refused", ""]
        return "\n".join(lines)
    size = chunk_steps or max(1, len(sn))
    chunks = [sn[i:i + size] for i in range(0, len(sn), size)]
    if len(chunks) == 1:
        e.lines = []
        e.emit("proof", "List Step", sn)
        lines += e.lines
        lines.append("theorem cnf_unsat : Unsat cnf := check_sound cnf proof (by decide +kernel)")
    else:
        db = "initDB cnf"
        for n, ch in enumerate(chunks):
            e.lines = []
            e.emit(f"p{n}", "List Step", ch)
            lines += e.lines
            lines.append(f"theorem c{n} : stepsOk ({db}) p{n} = true := by decide +kernel")
            db = f"addAll ({db}) p{n}"
        # c0 ... c_{m-1} compose right-nested: p0 ++ (p1 ++ (... ++ p_{m-1}))
        m = len(chunks)
        body = f"c{m - 1}"
        whole = f"p{m - 1}"
        for n in range(m - 2, -1, -1):
            body = f"(stepsOk_append_of c{n} {body})"
            whole = f"p{n} ++ ({whole})" if n < m - 2 else f"p{n} ++ {whole}"
        lines.append(f"def proof : List Step := {whole}")
        lines.append(f"theorem cnf_unsat : Unsat cnf := unsat_of_steps (steps := proof) {body} "
                     "(by decide +kernel)")
    if use_int:
        lines.append("theorem cnf_unsatZ : UnsatZ cnfZ := unsatZ_of_unsat cnf_unsat")
    lines += ["", "end", "", f"end {ns}", "", f"#print axioms {ns}.cnf_unsat", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cnf", type=Path)
    ap.add_argument("--lrat", type=Path)
    ap.add_argument("--complete", type=int)
    ap.add_argument("--module", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk-steps", type=int)
    ap.add_argument("--int", action="store_true")
    ap.add_argument("--heartbeats", type=int)
    ap.add_argument("--part-size", type=int, default=32, help="input clauses per `def` (default 32)")
    ap.add_argument("--fault", choices=["hint", "clause", "input", "empty", "asis"])
    a = ap.parse_args()
    if a.complete is not None:
        cnf, proof = complete(a.complete)
    elif a.cnf is not None and a.lrat is not None:
        cnf = read_cnf(a.cnf)
        proof = read_lrat(a.lrat, len(cnf))
    else:
        raise SystemExit("rup_lean: give --complete K, or --cnf and --lrat")
    if a.fault:
        cnf, proof = plant(a.fault, cnf, proof)
    text = render(cnf, proof, a.module, a.chunk_steps, a.int, a.heartbeats, a.fault is not None, a.part_size)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{a.module}.lean"
    out.write_text(text)
    width = max((len(c) for _, c, _ in proof), default=0)
    print(f"{a.module}: {len(cnf)} input clauses, {len(proof)} steps, {sum(len(h) for _, _, h in proof)} hints, "
          f"widest step clause {width} -> {out}")


if __name__ == "__main__":
    main()
