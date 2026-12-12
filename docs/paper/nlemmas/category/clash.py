import itertools, importlib.util, sys, io, contextlib
from collections.abc import Callable, Sequence
from typing import Optional

PMap = tuple[Optional[int], ...]  # partial map on the 16 states (None = undefined)
spec=importlib.util.spec_from_file_location("cc",__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"check_category.py"))
assert spec is not None and spec.loader is not None
cc=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cc)
ok: int = 0
bad: int = 0


def chk(name: str, cond: bool) -> None:
    global ok, bad
    print(("PASS " if cond else "FAIL ") + name)
    ok += cond
    bad += not cond


for grd in (0,):
    _,_g1,_n1,_c1,_id1=cc.MON[(1,grd)]; _,_g2,_n2,_c2,_id2=cc.MON[(0,grd)]
    g1: list[PMap]=_g1; n1: list[tuple[str, object]]=_n1; c1: Callable[[PMap, PMap], PMap]=_c1; id1: PMap=_id1
    g2: list[PMap]=_g2; n2: list[tuple[str, object]]=_n2; c2: Callable[[PMap, PMap], PMap]=_c2; id2: PMap=_id2
    nonperm: list[int]=[k for k,n in enumerate(n1) if n[0]!='perm']
    def ev(gs: Sequence[PMap], comp: Callable[[PMap, PMap], PMap], ident: PMap, w: tuple[int, ...]) -> PMap:
        f=ident
        for k in w: f=comp(f,gs[k])
        return f
    found: Optional[tuple[list[tuple[str, object]], list[tuple[str, object]]]]=None
    for L in range(1,5):
        for w in itertools.product(nonperm,repeat=L):
            for L2 in range(0,L+1):
                for w2 in itertools.product(nonperm,repeat=L2):
                    if ev(g1,c1,id1,w)==ev(g1,c1,id1,w2) and ev(g2,c2,id2,w)!=ev(g2,c2,id2,w2):
                        found=([n1[k] for k in w],[n1[k] for k in w2]); break
                if found: break
            if found: break
        if found: break
    print(found)

# Proposition 6.5's example, for both guard settings: clr1;set1;set2 = set1;set2;clr3 in the one-state monoid,
# not in the two-state monoid (word positions are 0-based move indices: clr_0 = clr1, set_0 = set1, ...)
chk("search finds the paper's example clr1;set1;set2 = set1;set2;clr3 first (guard ignored)",
    found == ([('clr', 0), ('set', 0), ('set', 1)], [('set', 0), ('set', 1), ('clr', 2)]))
for grd in (0, 1):
    _, h1, m1, k1, i1 = cc.MON[(1, grd)]; _, h2, m2, k2, i2 = cc.MON[(0, grd)]
    def word(names: Sequence[tuple[str, object]], ms: list[tuple[str, object]]) -> tuple[int, ...]:
        return tuple(ms.index(nm) for nm in names)
    lhs = [('clr', 0), ('set', 0), ('set', 1)]; rhs = [('set', 0), ('set', 1), ('clr', 2)]
    eq1 = ev(h1, k1, i1, word(lhs, m1)) == ev(h1, k1, i1, word(rhs, m1))
    eq2 = ev(h2, k2, i2, word(lhs, m2)) == ev(h2, k2, i2, word(rhs, m2))
    chk(f"grd={grd}: clr1;set1;set2 = set1;set2;clr3 holds in the one-state monoid", eq1)
    chk(f"grd={grd}: clr1;set1;set2 = set1;set2;clr3 fails in the two-state monoid", not eq2)
print(f"PASS {ok} / FAIL {bad}")
sys.exit(1 if bad else 0)
