#!/usr/bin/env python3
"""Independent re-check of the coalition certificates (TU games, the core), in sympy, sharing no code with
custodes_cert (neither the producer custodes_cert.coop, which solves the balancedness LP by the F1 simplex,
nor the spec decoders) and none with the Lean checker (lean/Custodes/Games/Core.lean).

A game is n players and a table v of 2^n rationals indexed by bitmask (bit i set when player i is in the
coalition). Each claim is first DECIDED WITHOUT READING THE WITNESS, from v alone:

  the balancedness LP   max sum_S lam_S v(S)  over  lam >= 0,  sum_{S contains i} lam_S = 1 (every player i),
  S ranging over the nonempty coalitions, is a bounded polytope (each lam_S <= 1) containing lam_N = 1, so its
  maximum is attained at a vertex. A vertex has a basis of n coalitions whose incidence columns are linearly
  independent; every such choice is solved by Cramer's rule and kept when its weights are >= 0. By the
  Bondareva-Shapley theorem the core is nonempty exactly when the maximum equals v(N). Exponential in the
  number of coalitions, which is the point: a slow, obviously correct second route, for the corpus.

Then the witness is checked against the definitions:

  Q.coop_core_member  v(empty) = 0; the core is nonempty (witness not read); x has n entries, sum x = v(N),
                      and x(S) >= v(S) for every coalition S
  Q.coop_core_empty   v(empty) = 0; the core is empty (witness not read); lambda's masks are distinct and in
                      [1, 2^n), weights >= 0, every player covered with total weight 1, and the strict gap
                      sum lam_S v(S) > v(N)

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_core.py [certificate.json ...]     (default: python/corpus/coop/*.json)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import sympy as sp

MAX_N = 8
MAX_BASES = 200_000   # refuse games whose vertex enumeration would not finish in reasonable time
npass = nfail = 0


def ok(name: str, cond: object) -> None:
    """cond is a bool or a sympy relation between rationals, which always decides."""
    global npass, nfail
    if bool(cond):
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def rat(s: object) -> sp.Expr:
    if not isinstance(s, str):
        raise ValueError(f"not a rational string: {s!r}")
    return sp.Rational(s)


def has(mask: int, i: int) -> bool:
    return bool((mask // 2 ** i) % 2)   # arithmetic, not the producer's shifts


def total(terms: Iterable[sp.Expr]) -> sp.Expr:
    return sum(terms, sp.Integer(0))


def balanced_max(n: int, v: list[sp.Expr]) -> sp.Expr:
    """The maximum of sum lam_S v(S) over the balanced weights, by vertex enumeration."""
    coal = list(range(1, 2 ** n))
    if math.comb(len(coal), n) > MAX_BASES:
        raise ValueError(f"too large for vertex enumeration: C({len(coal)}, {n}) bases")
    best: sp.Expr | None = None
    for basis in itertools.combinations(coal, n):
        M = sp.Matrix([[1 if has(basis[k], i) else 0 for k in range(n)] for i in range(n)])
        D = M.det()
        if D == 0:
            continue
        lam: list[sp.Expr] = []
        for k in range(n):                      # Cramer's rule: column k replaced by the all-ones rhs
            Mk = M.copy()
            for i in range(n):
                Mk[i, k] = 1
            lam.append(Mk.det() / D)
        if all(w >= 0 for w in lam):
            val = total(w * v[S] for w, S in zip(lam, basis, strict=True))
            if best is None or val > best:
                best = val
    if best is None:
        raise ValueError("no vertex found (impossible: the singletons form one)")
    return best


def is_mask(m: object, top: int) -> bool:
    return isinstance(m, int) and not isinstance(m, bool) and 1 <= m <= top


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check(path: Path) -> None:
    c: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    s, d, tag = c["spec_id"], c["data"], path.stem
    n = d["n"]
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_N:
        ok(f"{tag}: n is an integer in [1, {MAX_N}]", False)
        return
    raw_v: object = d["v"]
    if not isinstance(raw_v, list) or len(cast("list[object]", raw_v)) != 2 ** n:
        ok(f"{tag}: v has 2^n = {2 ** n} entries", False)
        return
    ok(f"{tag}: v has 2^n = {2 ** n} entries", True)
    v = [rat(t) for t in cast("list[object]", raw_v)]
    N = int(2 ** n) - 1
    ok(f"{tag}: v(empty coalition) = 0", v[0] == 0)
    opt = balanced_max(n, v)
    if s == "Q.coop_core_member":
        x = [rat(t) for t in cast("list[object]", d["x"])]
        ok(f"{tag}: the core is nonempty: balanced maximum {opt} = v(N) (witness not read)", bool(opt == v[N]))
        ok(f"{tag}: x has n entries", len(x) == n)
        if len(x) != n:
            return
        ok(f"{tag}: efficiency: sum x = v(N)", bool(total(x) == v[N]))
        blocked = [S for S in range(2 ** n) if total(x[i] for i in range(n) if has(S, i)) < v[S]]
        ok(f"{tag}: no coalition blocks x (blocking: {blocked})", not blocked)
    elif s == "Q.coop_core_empty":
        pairs = cast("list[list[object]]", d["lambda"])
        ok(f"{tag}: the core is empty: balanced maximum {opt} > v(N) = {v[N]} (witness not read)", bool(opt > v[N]))
        masks: list[object] = [p[0] for p in pairs]
        ok(f"{tag}: lambda masks are integers in [1, 2^n)", all(is_mask(m, N) for m in masks))
        ok(f"{tag}: lambda masks are distinct", len({repr(m) for m in masks}) == len(masks))
        if not all(is_mask(m, N) for m in masks):
            return
        lam = [(cast(int, p[0]), rat(p[1])) for p in pairs]
        ok(f"{tag}: lambda weights >= 0", all(w >= 0 for _, w in lam))
        cover = [total(w for m, w in lam if has(m, i)) for i in range(n)]
        ok(f"{tag}: balanced: every player's coalitions weigh 1 (got {cover})", all(t == 1 for t in cover))
        gap = total(w * v[m] for m, w in lam)
        ok(f"{tag}: strict gap: sum lam v = {gap} > v(N) = {v[N]}", bool(gap > v[N]))
    else:
        ok(f"{tag}: known coalition spec {s}", False)


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((Path(__file__).parent / "corpus" / "coop").glob("*.json"))
    for p in paths:
        try:
            check(p)
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
            ok(f"{p.stem}: well-formed ({type(e).__name__}: {e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
