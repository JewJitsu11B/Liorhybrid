"""Independent exact check of the kernel-checked ℍP² ring certificate (lean/Custodes/Topology/HP2*).

Parses the Lean sources (not the JSON the generator read) and re-checks, with its own code, every
claim the kernel checks: F has ±1 on 490 distinct strictly increasing 9-element facets and is a
cycle; x4 is a cocycle on every 5-simplex of the complex; z4 is a cycle made of faces of facets;
<x4, z4> = 1; each chunk's cup value stated in Chunk*.lean is the Alexander–Whitney value, and
they add up to -1. Also confirms the f-vector (15, 105, 455, 1365, 3003, 4515, 4230, 2205, 490).
Prints PASS/FAIL counts.
"""
import itertools
import os
import re
from collections import defaultdict
from pathlib import Path

Simplex = tuple[int, ...]
Chain = list[tuple[Simplex, int]]

ROOT = Path(os.environ.get("CUSTODES_TARGET_ROOT", Path(__file__).resolve().parent.parent))
D = ROOT / "lean/Custodes/Topology/HP2"
npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


def lean_int(t: str) -> int:
    m = re.fullmatch(r"\(\.ofNat (\d+)\)|\(\.negSucc (\d+)\)", t.strip())
    if m is None:
        raise ValueError(f"not a Lean Int literal: {t!r}")
    return int(m.group(1)) if m.group(1) else -int(m.group(2)) - 1


def chain(src: str, name: str) -> Chain:
    m = re.search(r"def " + name + r" : Chain := \[(.*?)\]\n", src, re.S)
    if m is None:
        raise ValueError(f"no chain {name} in the Lean source")
    return [(tuple(map(int, s.split(","))), lean_int(v))
            for s, v in re.findall(r"\(\[([\d, ]+)\], (\([^)]*\))\)", m.group(1))]


def bnd(c: Chain) -> defaultdict[Simplex, int]:
    out: defaultdict[Simplex, int] = defaultdict(int)
    for s, v in c:
        for j in range(len(s)):
            out[s[:j] + s[j + 1:]] += (-1) ** j * v
    return out


def main() -> None:
    src = (D / "Data.lean").read_text()
    nch = len(re.findall(r"^def F\d+ : Chain", src, re.M))
    chunks = [chain(src, f"F{i}") for i in range(nch)]
    F = [p for c in chunks for p in c]
    x4 = dict(chain(src, "x4"))
    z4 = chain(src, "z4")
    ok(re.search(r"def F : Chain :=\s*" + r" \+\+\s*".join(f"F{i}" for i in range(nch)) + r"\s*\n", src) is not None,
       "F is the concatenation of the chunks in order")
    facets = [s for s, _ in F]
    ok(len(facets) == 490 and len(set(facets)) == 490, "490 distinct facets")
    ok(all(len(s) == 9 and list(s) == sorted(set(s)) for s in facets), "facets strictly increasing, 9 vertices")
    ok(all(v in (1, -1) for _, v in F), "F coefficients ±1")


    ok(all(v == 0 for v in bnd(F).values()), "F is a cycle")
    ok(all(v == 0 for v in bnd(z4).values()), "z4 is a cycle")
    ok(all(any(set(s) <= set(f) for f in facets) for s, _ in z4), "z4 simplices lie in facets")
    ok(sum(v * x4.get(s, 0) for s, v in z4) == 1, "<x4, z4> = 1")
    # pseudomanifold: every 7-face in exactly two facets
    cnt: defaultdict[Simplex, int] = defaultdict(int)
    for f in facets:
        for j in range(9):
            cnt[f[:j] + f[j + 1:]] += 1
    ok(set(cnt.values()) == {2}, "every 7-face in exactly two facets")
    # f-vector
    faces: list[set[Simplex]] = [set() for _ in range(9)]
    for f in facets:
        for k in range(9):
            faces[k].update(itertools.combinations(f, k + 1))
    ok([len(s) for s in faces] == [15, 105, 455, 1365, 3003, 4515, 4230, 2205, 490], "f-vector")
    # cocycle on every 5-simplex of the complex
    for sig in faces[5]:
        ok(sum((-1) ** j * x4.get(sig[:j] + sig[j + 1:], 0) for j in range(6)) == 0, f"x4 cocycle at {sig}")
    # chunk cup values as stated in Chunk*.lean
    stated: dict[int, int] = {}
    for p in sorted(D.glob("Chunk*.lean")):
        for i, v in re.findall(r"theorem cup(\d+) : cupPair x4 F\d+ 4 = (-?\d+)", p.read_text()):
            stated[int(i)] = int(v)
    ok(sorted(stated) == list(range(nch)), "a cup theorem for every chunk")
    for i, c in enumerate(chunks):
        val = sum(v * x4.get(s[:5], 0) * x4.get(s[4:], 0) for s, v in c)
        ok(stated.get(i) == val, f"cup value of chunk {i}")
    ok(sum(stated.values()) == -1, "<x4 ⌣ x4, F> = -1")
    ok(all(re.search(rf"theorem cocycle{i} : cocycleCheck \(F{i}\.map Prod\.fst\) x4 4 = true",
                     "".join(p.read_text() for p in D.glob("Chunk*.lean"))) for i in range(nch)),
       "a cocycle theorem for every chunk")
    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
