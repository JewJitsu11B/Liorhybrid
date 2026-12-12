import itertools, importlib.util, sys, io, contextlib
from collections.abc import Callable, Sequence
from typing import Optional

PMap = tuple[Optional[int], ...]  # partial map on the 16 states (None = undefined)
spec=importlib.util.spec_from_file_location("cc",__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"check_category.py"))
assert spec is not None and spec.loader is not None
cc=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cc)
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
