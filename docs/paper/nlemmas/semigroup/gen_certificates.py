"""Emit the Lean certificate files MonoidCounts_<regime>.lean for Table 2.

For each regime r the script enumerates M_r (total maps) and M_r^∂ (partial maps) exactly as
binary_check.py does, and writes the certificate data (element codes, BFS parents, left/right
multiplication tables, J-class labels, witnesses and down-sets) into a Lean file that also
inlines the hand-written framework MonoidCertCore.lean.  Every claim is re-checked by the Lean
kernel; this script only *finds* the certificates (and re-checks them itself before writing).

Run: python3 -I gen_certificates.py [regime ...]   (regimes: oneIgn oneEnf twoIgn twoEnf)
"""
import os
import sys
from collections import deque
from collections.abc import Sequence
from typing import Literal, TypedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import binary_check as bc  # noqa: E402

Pt = tuple[int, ...]   # a map on points 0..n-1 (for partial maps, point n = ⊥)


class MonoidData(TypedDict):
    St: list[bc.State]
    gens: list[Pt]
    npts: int
    B: int
    L: list[Pt]
    codes: list[int]
    par: list[int]
    pg: list[int]
    dep: list[int]
    R: list[list[int]]
    Lf: list[list[int]]
    gcodes: list[int]
    N: int
    i0: int
    index: dict[Pt, int]


class JData(TypedDict):
    K: int
    cl: list[int]
    rep: list[int]
    ws: list[int]
    wt: list[int]
    us: list[int]
    ut: list[int]
    down: list[int]


GENS: list[str] = bc.GENS
REG: dict[str, bc.Regime] = {"oneIgn": (True, False), "oneEnf": (True, True), "twoIgn": (False, False), "twoEnf": (False, True)}
LEAN_R: dict[str, str] = {"oneIgn": "⟨true, false⟩", "oneEnf": "⟨true, true⟩", "twoIgn": "⟨false, false⟩", "twoEnf": "⟨false, true⟩"}
EXPECT: dict[str, tuple[int, int, int, int, int]] = {  # Table 2: |M|, idempotents, J-classes, |minimal ideal|, |M^∂|
    "oneIgn": (1106, 202, 10, 7, 381), "oneEnf": (17063, 1480, 59, 7, 391),
    "twoIgn": (172, 54, 8, 8, 172), "twoEnf": (725, 91, 30, 8, 200)}
CHUNK: int = 16
PASS: int = 0
FAIL: int = 0


def check(c: bool, msg: str) -> None:
    global PASS, FAIL
    if c:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


def bits(x: int) -> int:
    return max(1, int(x).bit_length())


def total_map(f: bc.Map) -> Pt:
    """a total map (no ⊥ entries) as a tuple of ints"""
    out: list[int] = []
    for v in f:
        assert v is not None
        out.append(v)
    return tuple(out)


def gen_tuples(regime: bc.Regime, partial: bool) -> tuple[list[bc.State], list[Pt]]:
    """generator maps as tuples on points 0..n-1 (and n = ⊥ for partial)"""
    St, G = bc.gen_maps(regime, partial)
    n = len(St)
    # state order of binary_check = 8S+4D+2H+g restricted to feasible states
    for k, s in enumerate(St):
        assert 8 * s[0] + 4 * s[1] + 2 * s[2] + s[3] == k
    out: list[Pt] = []
    for a in GENS:
        f = G[a]
        assert len(f) == n
        if partial:
            out.append(tuple(n if v is None else v for v in f) + (n,))
        else:
            out.append(total_map(f))
    return St, out


def comp(f: Pt, h: Pt) -> Pt:  # apply f then h  (= h ∘ f, Mathlib product h * f)
    return tuple(h[x] for x in f)


def enumerate_monoid(gens: Sequence[Pt]) -> tuple[list[Pt], list[int], list[int], list[int]]:
    npts = len(gens[0])
    e = tuple(range(npts))
    idx: dict[Pt, int] = {e: 0}
    L: list[Pt] = [e]
    par: list[int] = [0]
    pg: list[int] = [0]
    dep: list[int] = [0]
    q = deque([e])
    while q:
        f = q.popleft()
        for k, g in enumerate(gens):
            h = comp(f, g)
            if h not in idx:
                idx[h] = len(L)
                L.append(h)
                par.append(idx[f])
                pg.append(k)
                dep.append(dep[idx[f]] + 1)
                q.append(h)
    return L, par, pg, dep


def code_of(f: Pt, B: int) -> int:
    return sum(v * B ** x for x, v in enumerate(f))


def build(regime: bc.Regime, partial: bool) -> MonoidData:
    St, gens = gen_tuples(regime, partial)
    npts = len(gens[0])
    B = 32 if partial else 16
    L0, par0, pg0, dep0 = enumerate_monoid(gens)
    codes0 = [code_of(f, B) for f in L0]
    order = sorted(range(len(L0)), key=lambda i: codes0[i])
    pos = {old: new for new, old in enumerate(order)}
    L = [L0[o] for o in order]
    codes = [codes0[o] for o in order]
    par = [pos[par0[o]] for o in order]
    pg = [pg0[o] for o in order]
    dep = [dep0[o] for o in order]
    index = {f: i for i, f in enumerate(L)}
    N = len(L)
    R = [[index[comp(L[i], g)] for g in gens] for i in range(N)]        # g * L[i]
    Lf = [[index[comp(g, L[i])] for g in gens] for i in range(N)]       # L[i] * g
    gcodes = [code_of(g, B) for g in gens]
    return MonoidData(St=St, gens=gens, npts=npts, B=B, L=L, codes=codes, par=par, pg=pg, dep=dep,
                R=R, Lf=Lf, gcodes=gcodes, N=N, i0=index[tuple(range(npts))], index=index)


def unopt(xs: list[int | None]) -> list[int]:
    """the list with every entry checked to be set"""
    out: list[int] = []
    for x in xs:
        assert x is not None
        out.append(x)
    return out


def jclasses(D: MonoidData) -> JData:
    """J-classes (SCCs of the two-sided Cayley graph), reps, witnesses, down-sets."""
    N, R, Lf, L, index = D["N"], D["R"], D["Lf"], D["L"], D["index"]
    m = len(D["gens"])
    succ = [list(set(R[i] + Lf[i])) for i in range(N)]
    # iterative Tarjan
    sys.setrecursionlimit(10000)
    idxc: list[int | None] = [None] * N; low = [0] * N; on = [False] * N; st: list[int] = []
    comps: list[list[int]] = []; c = 0
    for v0 in range(N):
        if idxc[v0] is not None:
            continue
        work: list[tuple[int, int]] = [(v0, 0)]
        idxc[v0] = low[v0] = c; c += 1; st.append(v0); on[v0] = True
        while work:
            v, pi = work[-1]
            if pi < len(succ[v]):
                work[-1] = (v, pi + 1)
                w = succ[v][pi]
                iw = idxc[w]
                if iw is None:
                    idxc[w] = low[w] = c; c += 1; st.append(w); on[w] = True
                    work.append((w, 0))
                elif on[w]:
                    low[v] = min(low[v], iw)
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == idxc[v]:
                    comp_: list[int] = []
                    while True:
                        w = st.pop(); on[w] = False; comp_.append(w)
                        if w == v:
                            break
                    comps.append(sorted(comp_))
    comps.sort(key=lambda cc: cc[0])
    K = len(comps)
    cl = [0] * N
    for k, cc in enumerate(comps):
        for i in cc:
            cl[i] = k
    rep = [cc[0] for cc in comps]
    i0 = D["i0"]
    # witnesses  i = ws * rep * wt  and  rep = us * i * ut  (Mathlib products)
    ws: list[int | None] = [None] * N; wt: list[int | None] = [None] * N
    us: list[int | None] = [None] * N; ut: list[int | None] = [None] * N
    pred: list[list[tuple[int, str, int]]] = [[] for _ in range(N)]
    for h in range(N):
        for k in range(m):
            pred[R[h][k]].append((h, "L", k))   # R[h][k] = g_k * h
            pred[Lf[h][k]].append((h, "R", k))  # Lf[h][k] = h * g_k
    for k, cc in enumerate(comps):
        r = rep[k]
        ws[r], wt[r] = i0, i0
        q = deque([r])
        while q:
            y = q.popleft()
            wsy, wty = ws[y], wt[y]
            assert wsy is not None and wty is not None
            for kk in range(m):
                z = R[y][kk]          # z = g * y = (g*ws) * r * wt
                if cl[z] == k and ws[z] is None:
                    ws[z], wt[z] = R[wsy][kk], wty; q.append(z)
                z = Lf[y][kk]         # z = y * g = ws * r * (wt*g)
                if cl[z] == k and ws[z] is None:
                    ws[z], wt[z] = wsy, Lf[wty][kk]; q.append(z)
        us[r], ut[r] = i0, i0
        q = deque([r])
        while q:
            y = q.popleft()
            usy, uty = us[y], ut[y]
            assert usy is not None and uty is not None
            for (h, side, kk) in pred[y]:
                if cl[h] != k or us[h] is not None:
                    continue
                if side == "L":   # y = g*h, r = us_y * g * h * ut_y
                    us[h], ut[h] = Lf[usy][kk], uty
                else:             # y = h*g, r = us_y * h * g * ut_y
                    us[h], ut[h] = usy, R[uty][kk]
                q.append(h)
    assert all(x is not None for x in ws + wt + us + ut)
    # down sets on classes
    csucc: list[set[int]] = [set() for _ in range(K)]
    for i in range(N):
        for j in succ[i]:
            csucc[cl[i]].add(cl[j])
    down: list[int] = []
    for k in range(K):
        seen = {k}; stack = [k]
        while stack:
            a = stack.pop()
            for b in csucc[a]:
                if b not in seen:
                    seen.add(b); stack.append(b)
        down.append(sum(1 << b for b in seen))
    return JData(K=K, cl=cl, rep=rep, ws=unopt(ws), wt=unopt(wt), us=unopt(us), ut=unopt(ut), down=down)


def fld(B: int, c: int, x: int) -> int:
    return c // B ** x % B


def verify(D: MonoidData, J: JData | None, n: int) -> None:
    """mirror of the Lean checkers"""
    B, N, codes, m = D["B"], D["N"], D["codes"], len(D["gens"])
    gc = D["gcodes"]

    def valid(c: int) -> bool:
        return all(fld(B, c, x) < n for x in range(n)) and c < B ** n

    def compok(c3: int, c2: int, c1: int) -> bool:
        return all(fld(B, c3, x) == fld(B, c2, fld(B, c1, x)) for x in range(n))

    def comp3(c: int, c1: int, c2: int, c3: int) -> bool:
        return all(fld(B, c, x) == fld(B, c1, fld(B, c2, fld(B, c3, x))) for x in range(n))

    ok = all(valid(g) for g in gc) and all(fld(B, codes[D["i0"]], x) == x for x in range(n))
    for i in range(N):
        c = codes[i]
        ok &= valid(c)
        if i + 1 < N:
            ok &= c < codes[i + 1]
        if D["dep"][i] == 0:
            ok &= all(fld(B, c, x) == x for x in range(n))
        else:
            p = D["par"][i]
            ok &= D["dep"][p] < D["dep"][i] and compok(c, gc[D["pg"][i]], codes[p])
        for k in range(m):
            ok &= compok(codes[D["R"][i][k]], gc[k], c)
    check(ok, "Tab check")
    if J is None:
        return
    cl, down, rep = J["cl"], J["down"], J["rep"]
    ok = True
    for i in range(N):
        c = codes[i]
        for k in range(m):
            ok &= compok(codes[D["Lf"][i][k]], c, gc[k])
            ok &= (down[cl[D["R"][i][k]]] & down[cl[i]]) == down[cl[D["R"][i][k]]]
            ok &= (down[cl[D["Lf"][i][k]]] & down[cl[i]]) == down[cl[D["Lf"][i][k]]]
        r = rep[cl[i]]
        ok &= comp3(c, codes[J["ws"][i]], codes[r], codes[J["wt"][i]])
        ok &= comp3(codes[r], codes[J["us"][i]], c, codes[J["ut"][i]])
    for k in range(J["K"]):
        ok &= cl[rep[k]] == k and (down[k] >> k) & 1 == 1
        for k2 in range(J["K"]):
            if (down[k] >> k2) & 1:
                ok &= (down[k2] & down[k]) == down[k2]
            if k != k2:
                ok &= not ((down[k] >> k2) & 1 and (down[k2] >> k) & 1)
    check(ok, "JTab check")


def lean_tree(names: list[str]) -> str:
    if len(names) == 1:
        return f".leaf {names[0]}"
    return f"(.node ({lean_tree(names[0::2])}) ({lean_tree(names[1::2])}))"


def emit_table(pfx: str, records: list[int], W: int) -> str:
    """records -> leaf defs + tree + record accessor; returns Lean text"""
    out: list[str] = []
    names: list[str] = []
    for ci in range(0, len(records), CHUNK):
        v = 0
        for j, rec in enumerate(records[ci:ci + CHUNK]):
            assert rec < 1 << W
            v |= rec << (W * j)
        nm = f"{pfx}leaf{ci // CHUNK}"
        names.append(nm)
        out.append(f"def {nm} : ℕ := 0x{v:x}")
    out.append(f"def {pfx}tree : BT := {lean_tree(names)}")
    out.append(f"def {pfx}rec (i : ℕ) : ℕ :=\n  Nat.land (Nat.shiftRight ({pfx}tree.get (Nat.div i {CHUNK})) (Nat.mul {W} (Nat.mod i {CHUNK}))) {(1 << W) - 1}")
    return "\n".join(out) + "\n"


def gc_def(name: str, gcodes: list[int]) -> str:
    s = f"def {name} : ℕ → ℕ\n"
    for k, c in enumerate(gcodes):
        s += f"  | {k} => {c}\n"
    s += "  | _ => 0\n"
    return s


class Layout:
    def __init__(self) -> None:
        self.off: int = 0
        self.fields: dict[str, tuple[int, int]] = {}

    def add(self, name: str, w: int, count: int = 1) -> None:
        self.fields[name] = (self.off, w)
        self.off += w * count


def acc(pfx: str, lay: Layout, name: str, arg: str = "i", k: str | None = None) -> str:
    o, w = lay.fields[name]
    if k is None:
        return f"Nat.land (Nat.shiftRight ({pfx}rec {arg}) {o}) {(1 << w) - 1}"
    return f"Nat.land (Nat.shiftRight ({pfx}rec {arg}) (Nat.add {o} (Nat.mul {w} {k}))) {(1 << w) - 1}"


def total_section(name: str, D: MonoidData, J: JData) -> tuple[str, int]:
    n, B, N = D["npts"], D["B"], D["N"]
    w = bits(N - 1)
    lay = Layout()
    lay.add("code", n * bits(B - 1))
    lay.add("dep", bits(max(D["dep"])))
    lay.add("par", w)
    lay.add("pg", 4)
    lay.add("R", w, 9)
    lay.add("Lf", w, 9)
    lay.add("cl", bits(J["K"] - 1))
    for f in ("ws", "wt", "us", "ut"):
        lay.add(f, w)
    W = lay.off
    recs: list[int] = []
    for i in range(N):
        vals = dict(code=D["codes"][i], dep=D["dep"][i], par=D["par"][i], pg=D["pg"][i],
                    cl=J["cl"][i], ws=J["ws"][i], wt=J["wt"][i], us=J["us"][i], ut=J["ut"][i])
        r = 0
        for f, v in vals.items():
            o, fw = lay.fields[f]
            assert v < 1 << fw
            r |= v << o
        tables: tuple[Literal["R"], Literal["Lf"]] = ("R", "Lf")
        for tf in tables:
            o, fw = lay.fields[tf]
            for k in range(9):
                r |= D[tf][i][k] << (o + fw * k)
        recs.append(r)
    K = J["K"]
    reps = sum(v << (w * k) for k, v in enumerate(J["rep"]))
    downs = sum(v << (K * k) for k, v in enumerate(J["down"]))
    p = "t"
    s = "/-! ### Total maps: certificate data -/\n\n"
    s += emit_table(p, recs, W)
    s += gc_def("tgc", D["gcodes"])
    s += f"def treps : ℕ := 0x{reps:x}\ndef tdowns : ℕ := 0x{downs:x}\n\n"
    s += f"""/-- certificate for `M r`: {N} elements, {K} `J`-classes -/
def T : JTab where
  N := {N}
  m := 9
  i0 := {D['i0']}
  code i := {acc(p, lay, 'code')}
  dep i := {acc(p, lay, 'dep')}
  par i := {acc(p, lay, 'par')}
  pg i := {acc(p, lay, 'pg')}
  R i k := {acc(p, lay, 'R', k='k')}
  gc := tgc
  Lf i k := {acc(p, lay, 'Lf', k='k')}
  K := {K}
  cl i := {acc(p, lay, 'cl')}
  rep k := Nat.land (Nat.shiftRight treps (Nat.mul {w} k)) {(1 << w) - 1}
  down k := Nat.land (Nat.shiftRight tdowns (Nat.mul {K} k)) {(1 << K) - 1}
  ws i := {acc(p, lay, 'ws')}
  wt i := {acc(p, lay, 'wt')}
  us i := {acc(p, lay, 'us')}
  ut i := {acc(p, lay, 'ut')}

"""
    return s, W


def partial_section(D: MonoidData) -> tuple[str, int]:
    n, B, N = D["npts"], D["B"], D["N"]
    w = bits(N - 1)
    lay = Layout()
    lay.add("code", n * bits(B - 1))
    lay.add("dep", bits(max(D["dep"])))
    lay.add("par", w)
    lay.add("pg", 4)
    lay.add("R", w, 9)
    W = lay.off
    recs: list[int] = []
    for i in range(N):
        r = 0
        for f, v in dict(code=D["codes"][i], dep=D["dep"][i], par=D["par"][i], pg=D["pg"][i]).items():
            o, fw = lay.fields[f]
            assert v < 1 << fw
            r |= v << o
        o, fw = lay.fields["R"]
        for k in range(9):
            r |= D["R"][i][k] << (o + fw * k)
        recs.append(r)
    p = "p"
    s = "/-! ### Partial maps: certificate data -/\n\n"
    s += emit_table(p, recs, W)
    s += gc_def("pgc", D["gcodes"])
    s += f"""
/-- certificate for `MP r`: {N} elements -/
def TP : Tab where
  N := {N}
  m := 9
  i0 := {D['i0']}
  code i := {acc(p, lay, 'code')}
  dep i := {acc(p, lay, 'dep')}
  par i := {acc(p, lay, 'par')}
  pg i := {acc(p, lay, 'pg')}
  R i k := {acc(p, lay, 'R', k='k')}
  gc := pgc

"""
    return s, W


PIECE: int = 1500


def pieces(N: int, L: int, name: str, p: str) -> str:
    """split the kernel loop `allLt N p` into theorems over ranges of length ≤ L
    (independent theorems are checked in parallel)"""
    if N <= L:
        return f"theorem {name} : allLt {N} ({p}) = true := by decide +kernel\n"
    out: list[str] = []
    starts = list(range(0, N, L))
    for j, a in enumerate(starts):
        b = min(L, N - a)
        out.append(f"theorem {name}_{j} : allLt {b} (fun k => {p} ({a} + k)) = true := by decide +kernel")
    out.append(f"theorem {name} : allLt {N} ({p}) = true := by")
    out.append(f"  have h0 : allLt 0 ({p}) = true := rfl")
    for j, a in enumerate(starts):
        b = min(L, N - a)
        out.append(f"  have h{j + 1} : allLt {a + b} ({p}) = true := allLt_add (a := {a}) (b := {b}) h{j} {name}_{j}")
    out.append(f"  exact h{len(starts)}")
    return "\n".join(out) + "\n"


def core_text() -> str:
    src = open(os.path.join(HERE, "MonoidCertCore.lean"), encoding="utf-8").read()
    lines = src.split("\n")
    assert lines[0] == "import Mathlib"
    return "\n".join(lines[1:])


def emit(rname: str) -> None:
    regime = REG[rname]
    exp = EXPECT[rname]
    D = build(regime, False)
    J = jclasses(D)
    n = D["npts"]
    verify(D, J, n)
    DP = build(regime, True)
    verify(DP, None, DP["npts"])
    idem = sum(1 for f in D["L"] if comp(f, f) == f)
    consts: dict[int, int] = {}
    for i, f in enumerate(D["L"]):
        if len(set(f)) == 1:
            consts[f[0]] = i
    g0 = [v for v in range(n) if v % 2 == 0]
    check(sorted(consts) == g0, f"{rname}: constants are exactly the g=0 states")
    got = (D["N"], idem, J["K"], len(consts), DP["N"])
    check(got == exp, f"{rname}: Table 2 {got} vs {exp}")
    cidx = sum(consts.get(v, 0) << (16 * v) for v in range(n))
    r = LEAN_R[rname]
    tsec, WT = total_section(rname, D, J)
    psec, WP = partial_section(DP)
    out: list[str] = []
    out.append("import Mathlib\n")
    out.append(f"-- GENERATED by gen_certificates.py ({rname}); do not edit by hand.\n")
    out.append(core_text())
    out.append(f"""
/-! # Table 2, regime `{rname}` = `{r}` (one-state = {str(regime[0]).lower()}, guard enforced = {str(regime[1]).lower()}) -/

namespace Trilemma.{rname}
open MonCert Trilemma

/-- the regime -/
abbrev r : Regime := {r}

""")
    out.append(tsec)
    out.append(f"def cidx (v : ℕ) : ℕ := Nat.land (Nat.shiftRight 0x{cidx:x} (Nat.mul 16 v)) 65535\n\n")
    out.append(psec)
    I, J_, K, C, P = exp
    N = D["N"]
    out.append(f"""/-! ### Kernel checks -/

{pieces(N, PIECE, "T_el", "T.toTab.elemOK (nOf r) 4")}
{pieces(N, PIECE, "T_jel", "T.elemOK (nOf r) 4")}
theorem T_head : allLt T.m (fun k => validB (nOf r) 4 (T.gc k)) = true ∧ Nat.blt T.i0 T.N = true ∧
    isIdB (nOf r) 4 (T.code T.i0) = true := by decide +kernel
theorem T_cls : allLt T.K T.classOK = true := by decide +kernel
theorem T_OK : T.OK (nOf r) 4 = true := Tab.OK_of T_head T_el
theorem T_OKJ : T.OKJ (nOf r) 4 = true := JTab.OKJ_of T_jel T_cls
theorem T_gens_pt : allLt T.m (fun k => agree (dec (eΩ r) 4 (T.gc k)) (genMap r (genOf k))) = true := by
  decide +kernel
theorem T_idem : countLt T.N (fun i => compB (nOf r) 4 (T.code i) (T.code i) (T.code i)) = {J_} := by
  decide +kernel
theorem T_const : allLt (nOf r) (fun v => !(Nat.beq (v % 2) 0) ||
    (Nat.blt (cidx v) T.N && isConstB (nOf r) 4 (T.code (cidx v)) v)) = true := by
  decide +kernel
theorem TP_OK : TP.OK (nOf r + 1) 5 = true := by decide +kernel
theorem TP_gens_pt :
    allLt TP.m (fun k => agree (dec (eP r) 5 (TP.gc k)) (genMapP r (genOf k))) = true := by
  decide +kernel

theorem T_gens : ∀ k < T.m, dec (eΩ r) 4 (T.gc k) = genMap r (genOf k) :=
  fun k hk => agree_eq (allLt_iff.1 T_gens_pt k hk)
theorem TP_gens : ∀ k < TP.m, dec (eP r) 5 (TP.gc k) = genMapP r (genOf k) :=
  fun k hk => agree_eq (allLt_iff.1 TP_gens_pt k hk)

theorem M_eq : M r = Submonoid.closure (genSet T.m (fun k => genMap r (genOf k))) := by
  rw [show T.m = 9 from rfl, genSet_eq]
theorem MP_eq : MP r = Submonoid.closure (genSet TP.m (fun k => genMapP r (genOf k))) := by
  rw [show TP.m = 9 from rfl, genSet_eq]

/-! ### Table 2 entries -/

/-- Table 2, `|M_r| = {I}`. -/
theorem card_M : Nat.card (M r) = {I} := by
  rw [M_eq]; exact T.toTab.card T_OK T_gens

/-- Table 2, idempotents of `M_r`: {J_}. -/
theorem card_idempotents : Nat.card {{f : M r // IsIdempotentElem f}} = {J_} := by
  rw [M_eq, T.toTab.card_idem T_OK T_gens]; exact T_idem

/-- Table 2, number of `J`-classes of `M_r` (`f ~ h ↔ M f M = M h M`): {K}. -/
theorem card_Jclasses : Nat.card (Quotient (Jsetoid (M r))) = {K} := by
  rw [M_eq]; exact T.card_J T_OK T_OKJ T_gens

theorem const_mem : ∀ c : Ω r, c.1.g = false → (fun _ => c : Function.End (Ω r)) ∈ M r := by
  intro c hc
  have hv : (eΩ r c).1 % 2 = 0 := g_idx r c hc
  have h := allLt_iff.1 T_const _ (eΩ r c).2
  rw [hv] at h
  simp only [Nat.beq_refl, Bool.not_true, Bool.false_or, Bool.and_eq_true, Nat.blt_eq] at h
  have hd := dec_const (e := eΩ r) (T.toTab.OK_valid T_OK h.1) (eΩ r c).2 h.2
  simp only [Fin.eta, Equiv.symm_apply_apply] at hd
  rw [M_eq, ← hd]
  exact T.toTab.mem T_OK T_gens _ h.1

/-- Table 2, minimal ideal: the constant maps onto the {C} states of `Ω_s` with `g = 0`; they
form a two-sided ideal contained in every nonempty two-sided ideal, and they are all the
constant maps in `M_r`. -/
theorem minimal_ideal :
    IsTwoSidedIdeal (Kset r) ∧ (Kset r).Nonempty ∧
    (∀ I : Set (M r), IsTwoSidedIdeal I → I.Nonempty → Kset r ⊆ I) ∧
    (∀ f : M r, (∃ c : Ω r, f.1 = fun _ => c) ↔ f ∈ Kset r) ∧
    Nat.card (Kset r) = {C} := by
  refine ⟨(minIdeal r const_mem).1, (minIdeal r const_mem).2.1, (minIdeal r const_mem).2.2.1,
    (minIdeal r const_mem).2.2.2, ?_⟩
  rw [card_Kset r const_mem, Nat.card_eq_fintype_card]
  decide

/-- Definition 5.3: the minimal ideal `Kset r` is a single `J`-class of `M_r` (any two of its
elements are `J`-related, and every element `J`-related to one of them lies in it). -/
theorem minimal_ideal_single_J :
    (∀ f ∈ Kset r, ∀ g ∈ Kset r, Quotient.mk (Jsetoid (M r)) f = Quotient.mk _ g) ∧
    (∀ f ∈ Kset r, ∀ h : M r, Quotient.mk (Jsetoid (M r)) h = Quotient.mk _ f ↔ h ∈ Kset r) :=
  ⟨fun _ hf _ hg => Kset_J r hf hg, fun _ hf h => Kset_Jclass r const_mem hf h⟩

/-- Table 2, `|M_r^∂| = {P}`. -/
theorem card_MP : Nat.card (MP r) = {P} := by
  rw [MP_eq]; exact TP.card TP_OK TP_gens

/-- Table 2, `|M_r^∂| = {P}`, for the monoid of partial maps `Ω_s ⇀ Ω_s` (Kleisli monoid of
`Ω r → Option (Ω r)`) generated by the partial moves; `MPk_equiv r : MPk r ≃* MP r`. -/
theorem card_MPk : Nat.card (MPk r) = {P} := by
  rw [card_MPk_eq]; exact card_MP

/-- The partial-map monoid generated by the partial moves is isomorphic to `MP r`. -/
theorem MPk_iso : Nonempty (MPk r ≃* MP r) := ⟨MPk_equiv r⟩

end Trilemma.{rname}

#print axioms Trilemma.{rname}.card_M
#print axioms Trilemma.{rname}.card_idempotents
#print axioms Trilemma.{rname}.card_Jclasses
#print axioms Trilemma.{rname}.minimal_ideal
#print axioms Trilemma.{rname}.card_MP
#print axioms Trilemma.{rname}.minimal_ideal_single_J
#print axioms Trilemma.{rname}.card_MPk
#print axioms Trilemma.{rname}.MPk_iso
#print axioms Trilemma.Kset_J
#print axioms Trilemma.Kset_Jclass
#print axioms Trilemma.card_MPk_eq
#print axioms Trilemma.MPk_equiv
#print axioms Trilemma.genMapP_eq
#print axioms MonCert.PMap.toEnd_injective
""")
    path = os.path.join(HERE, f"MonoidCounts_{rname}.lean")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(out))
    print(f"{rname}: N={D['N']} idem={idem} K={J['K']} consts={len(consts)} NP={DP['N']} "
          f"maxdep={max(D['dep'])}/{max(DP['dep'])} recW={WT}/{WP} -> {path} "
          f"({os.path.getsize(path)} bytes)")


def main() -> None:
    names = sys.argv[1:] or list(REG)
    for nm in names:
        emit(nm)
    print(f"PASS={PASS} FAIL={FAIL}")


if __name__ == "__main__":
    main()
