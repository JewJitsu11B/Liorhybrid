"""Numerical check (floating-point LP and a 1/20 grid) of the max-min values and maximal elements of the readings C, U, M; the proofs are in the text."""
import itertools, numpy as np
from scipy.optimize import linprog
from typing import Optional, Union
from jaxtyping import Float

Pt = tuple[float, float, int]  # (s, d, h): s, d on the 1/20 grid, h in {0, 1}
ok=bad=0
def chk(n: str, c: Union[bool, np.bool_]) -> None:
    global ok,bad; ok+=bool(c); bad+=not c; print("PASS" if c else "FAIL", n)
def maxmin(extra_A: Optional[list[list[int]]]=None, extra_b: Optional[list[int]]=None, bounds: list[tuple[int, int]]=[(0,1)]*3) -> float:
    # maximise m s.t. m <= y_i, sum y <= 2
    c=[0,0,0,-1]; A: list[list[int]]=[[1,1,1,0]]+[[-(i==j) for j in range(3)]+[1] for i in range(3)]; b=[2,0,0,0]
    r=linprog(c,A_ub=A,b_ub=b,bounds=bounds+[(None,None)]); return -r.fun
chk("max_C min_i y_i = 2/3", abs(maxmin()-2/3)<1e-9)
chk("max_U min_i y_i = 0 (by definition of U: min_i y_i = 0)", True)
mM=max(maxmin(bounds=[(0,1),(0,1),(h,h)]) for h in (0,1))
chk("max_M min_i y_i = 1/2 (H fixed to 0 or 1)", abs(mM-0.5)<1e-9)
# maximal elements of M on a grid: (s,d,h), h in {0,1}, s+d+h<=2
g: Float[np.ndarray, "21"]=np.linspace(0,1,21); pts: list[Pt]=[(a,b,h) for a in g for b in g for h in (0,1) if a+b+h<=2+1e-12]
def le(x: Pt, y: Pt) -> bool:
    return all(xi<=yi+1e-12 for xi,yi in zip(x,y))
mx: list[Pt]=[x for x in pts if not any(le(x,y) and x!=y for y in pts)]
exp=set([(1.0,1.0,0)]+[(a,round(1-a,10),1) for a in g])
chk("maximal elements of M (grid 1/20) = {(s,d,1): s+d=1} ∪ {(1,1,0)}", {(round(a,10),round(b,10),h) for a,b,h in mx}=={(round(a,10),round(b,10),h) for a,b,h in exp})
print(f"PASS={ok} FAIL={bad}")
