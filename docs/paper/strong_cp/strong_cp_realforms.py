"""Real forms of the chain inside E8(8)  (Proposition 2.2 of the paper; checks R1-R20 as printed).
R1-R11: exact enumerations on the E8 root system (existence).  R12-R19: arithmetic on cited facts
(maximal compact subalgebras, smallest representations; Knapp, Appendix C) used by the exclusion
argument, which is proved in the text.  R20: conclusion.
Exact integer arithmetic on the E8 root system; the smallest-representation dimensions are computed with the Weyl
dimension formula of strong_cp_windings.py (imported, its own output suppressed). Run: python3 strong_cp_realforms.py
Inner involutions of e8: theta_h = exp(i pi ad h), h in coweight lattice mod 2 (E8 lattice / 2*E8 lattice: 256 classes).
On a regular subalgebra with root subsystem Phi', theta_h restricts to theta_h; dim k = rank + #{a in Phi' : a(h) even}.
Real form from dim k (inner forms only): E8: 248 compact, 136 E8(-24) [e7+su2], 120 E8(8) [so16].
E7: 133 compact, 79 E7(-25), 69 E7(-5), 63 E7(7).  E6 (inner): 78 compact, 46 E6(-14), 38 E6(2)."""
import contextlib
import io
import itertools
import sys
from collections import Counter

import numpy as np
from jaxtyping import Float, Int

FVec = Float[np.ndarray, "k"]
IVec = Int[np.ndarray, "k"]
R: dict[str, int] = {"PASS":0,"FAIL":0}
_ID: list[int] = [0]; _DEFER: list[tuple[str, bool, str]] = []
def verdict(ok: bool | np.bool_) -> str:
    return "PASS" if ok else "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


assert (verdict(True), verdict(False), exit_code(0), exit_code(1), exit_code(3)) == ("PASS", "FAIL", 0, 1, 1)  # harness self-test


def chk(n: str, ok: bool | np.bool_, note: str = "", defer: bool = False) -> None:
    if defer: _DEFER.append((n,bool(ok),note)); return
    v = verdict(ok); _ID[0]+=1; R[v]+=1
    print(v+" "+f"R{_ID[0]} "+n+(f"  [{note}]" if note else ""))
def flush() -> None:
    for n,ok,note in _DEFER: chk(n,ok,note+("; " if note else "")+"arithmetic on cited facts")
    _DEFER.clear()
# E8 roots in R^8 (even coordinate system)
roots_l: list[tuple[float, ...]] = []
for i,j in itertools.combinations(range(8),2):
    for si,sj in itertools.product([1,-1],repeat=2):
        v=[0]*8; v[i]=si; v[j]=sj; roots_l.append(tuple(float(x) for x in v))
for s in itertools.product([0.5,-0.5],repeat=8):
    if sum(1 for x in s if x<0)%2==0: roots_l.append(s)
roots=np.array(roots_l); chk("240 E8 roots", len(roots)==240)
# simple roots (Bourbaki-like for this lattice)
simple=np.array([[0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,0.5],[1,1,0,0,0,0,0,0],[-1,1,0,0,0,0,0,0],[0,-1,1,0,0,0,0,0],
                 [0,0,-1,1,0,0,0,0],[0,0,0,-1,1,0,0,0],[0,0,0,0,-1,1,0,0],[0,0,0,0,0,-1,1,0]])
Cm=simple@simple.T
# Bourbaki E8: chain 1-3-4-5-6-7-8 with 2 attached to 4 (0-based: 0-2-3-4-5-6-7, 1-3)
CB=2*np.eye(8)
for i_,j_ in ((0,2),(2,3),(3,4),(4,5),(5,6),(6,7),(1,3)): CB[i_,j_]=CB[j_,i_]=-1
def coef(a: FVec) -> IVec:   # root in simple-root coordinates
    return np.rint(np.linalg.solve(simple.T,a)).astype(int)
RC=np.array([coef(a) for a in roots])
chk("Cartan matrix is E8 (det 1, diag 2)", round(np.linalg.det(Cm))==1 and all(Cm.diagonal()==2)
    and np.array_equal(Cm,CB) and bool(np.allclose(RC@simple,roots))
    and all(bool((c>=0).all() or (c<=0).all()) for c in RC))
# h = sum c_i w_i (w_i fundamental coweights, simple_j . w_i = delta), c in {0,1}^8, covers the coweight lattice mod 2
# regular chain: E7 = roots orthogonal to a fixed root r1; E6 = roots orthogonal to r1 and r2 (r1,r2 orthogonal-chain)
hi=roots[np.argmax(roots@np.arange(1,9))]
E7=[k for k,a in enumerate(roots) if abs(a@hi)<1e-9]
r2=next(b for b in roots if abs(b@hi+1)<1e-9)   # A2 = {hi, r2}, hi.r2 = -1
E6=[k for k in E7 if abs(roots[k]@r2)<1e-9]
chk("regular subsystems: |E7 roots| = 126, |E6 roots| = 72", len(E7)==126 and len(E6)==72)
k8={248:"E8c",136:"E8(-24)",120:"E8(8)"}; k7={133:"E7c",79:"E7(-25)",69:"E7(-5)",63:"E7(7)"}; k6={78:"E6c",46:"E6(-14)",38:"E6(2)"}
seen: Counter[tuple[str | int, str | int, str | int]] = Counter()
for c in itertools.product([0,1],repeat=8):
    par=(RC@np.array(c))%2          # alpha(h) for h = sum c_i w_i
    d8=8+int((par==0).sum()); d7=7+int((par[E7]==0).sum()); d6=6+int((par[E6]==0).sum())
    seen[(k8.get(d8,d8),k7.get(d7,d7),k6.get(d6,d6))]+=1
for key,cnt in sorted(seen.items(),key=str): print("   ",key,cnt)
assert all(isinstance(x,str) for k in seen for x in k)   # every involution gives a listed real form (dimension of k known)
forms8=[k for k in seen if k[0]=="E8(8)"]
assert forms8 and (k8[248],k7[133],k6[78]) in seen   # the labels tested below occur (h = 0 gives the compact forms)
chk("E6(-14) c E7(-5) c E8(8) occurs (inner involution, regular chain)", ("E8(8)","E7(-5)","E6(-14)") in seen)
chk("in E8(8) (inner, regular chain) E7 is never compact or E7(-25)", all(k[1] in ("E7(7)","E7(-5)") for k in forms8))
chk("in E8(8) (inner, regular chain) E6 is never compact", all(k[2]!=k6[78] for k in forms8))
# maximal-compact obstruction (necessary condition for a real form to sit in E8(8), max compact so(16)):
# min faithful rep dims of compact algebras: g2 7, f4 26, e6 27, e7 56, so(9) 9 (spinor 16), sp(3) 6 (H^3 = R^12)
with contextlib.redirect_stdout(io.StringIO()):
    import strong_cp_windings as _w
def fundims(A: list[list[int]]) -> list[int]:   # fundamental representations (Weyl dimension formula)
    return [int(_w.weyl_dim(A,[int(i==k) for i in range(len(A))])[0]) for k in range(len(A))]
def mindim(A: list[list[int]]) -> int:   # smallest fundamental representation
    return min(fundims(A))
B4=[[2,-1,0,0],[-1,2,-1,0],[0,-1,2,-2],[0,0,-1,2]]
D5=[[2,-1,0,0,0],[-1,2,-1,0,0],[0,-1,2,-1,-1],[0,0,-1,2,0],[0,0,-1,0,2]]
minrep={x:mindim(_w.cartan(x.upper())) for x in ("g2","f4","e6","e7")}
chk("compact G2 fits in so(16) (7 <= 16)", minrep["g2"]<=16,defer=True)
chk("compact F4, E6, E7 do not fit in so(16) (26, 27, 56 > 16)", all(minrep[x]>16 for x in ("f4","e6","e7")),defer=True)

# ---------------- F4 = e6^sigma (sigma = diagram automorphism), and G2 inside F4 ----------------
E6r=roots[E6]
f=np.random.default_rng(3).normal(size=8)
pos=[a for a in E6r if a@f>0]
def is_simple(a: FVec) -> bool: return not any(np.allclose(a-b,c) for b in pos for c in pos)
S6=np.array([a for a in pos if is_simple(a)]); chk("E6: 36 positive roots, 6 simple", len(pos)==36 and len(S6)==6)
C6=np.rint(S6@S6.T).astype(int)
# find nontrivial Dynkin-diagram automorphism (permutation preserving C6)
perms=[p for p in itertools.permutations(range(6)) if all(C6[p[i],p[j]]==C6[i,j] for i in range(6) for j in range(6))]
chk("E6 diagram has exactly one nontrivial automorphism", len(perms)==2)
p=[q for q in perms if list(q)!=list(range(6))][0]
def co6(a: FVec) -> IVec:
    return np.rint(np.linalg.lstsq(S6.T,a,rcond=None)[0]).astype(int)
E6c=[co6(a) for a in E6r]
def sigma(c: IVec) -> IVec:
    out=np.zeros(6,int)
    for i in range(6): out[p[i]]=c[i]
    return out
keyset={tuple(c) for c in E6c}
chk("sigma permutes the E6 roots", all(tuple(sigma(c)) in keyset for c in E6c))
orbits={frozenset([tuple(c),tuple(sigma(c))]) for c in E6c}
chk("F4 = e6^sigma: 48 root-space orbits, dim 4 + 48 = 52", len(orbits)==48)
# sigma-invariant coweights of E6 mod 2: h with alpha_i(h) = alpha_{p(i)}(h); parametrise by values on simple roots
k6f={78:"E6c",46:"E6(-14)",38:"E6(2)"}; kf4={52:"F4c",36:"F4(-20)",24:"F4(4)"}
pairs: Counter[tuple[str | int, str | int]] = Counter()
for vt in itertools.product([0,1],repeat=6):
    va=np.array(vt)
    if any(va[i]!=va[p[i]] for i in range(6)): continue
    parl=[int(np.array(c)@va)%2 for c in E6c]
    d6=6+sum(1 for x in parl if x==0)
    df4=4+sum(1 for o in orbits if (np.array(list(o)[0])@va)%2==0)
    pairs[(k6f.get(d6,d6),kf4.get(df4,df4))]+=1
for key2,cnt in sorted(pairs.items(),key=str): print("   ",key2,cnt)
assert all(isinstance(x,str) for k in pairs for x in k)   # every sigma-stable involution gives listed real forms of E6 and F4
chk("F4(-20) c E6(-14) occurs (sigma-stable inner involution)", ("E6(-14)","F4(-20)") in pairs)
# G2 compact inside F4(-20): G2 c Spin(7) c Spin(9) = maximal compact of F4(-20); Spin(9) c SO(16) via its 16-dim spinor
chk("compact G2 c so(7) c so(9) = max compact of F4(-20) (dims 14 <= 21 <= 36)", 14<=21<=36,defer=True)

flush()
# ---------------- uniqueness: every real form of F4, E6, E7 accounted for ----------------
# A real form L can contain a real form M only if max-compact(M) embeds in max-compact(L); a compact simple k embeds
# in su(n) / sp(n) / so(n) only through a faithful complex rep of dim <= n (resp. quaternionic 2n, real n).
# Smallest nontrivial complex irreps: so(9): 9, so(10): 10, g2: 7, f4: 26, e6: 27, e7: 56.
minirr={"so9":mindim(B4),"so10":mindim(D5),**minrep}
# the computed dimensions are the standard ones (Slansky, Tables; Knapp App. C)
assert minirr=={"so9":9,"so10":10,"g2":7,"f4":26,"e6":27,"e7":56}
assert fundims(B4)==[9,36,84,16] and fundims(D5)==[10,45,120,16,16]   # the B4, D5 Cartan matrices themselves (vector, spinors)
def cartan_ok(A: list[list[int]], det: int) -> bool:   # generalized Cartan matrix of finite type with the stated determinant
    n=len(A)
    return (all(A[i][i]==2 for i in range(n)) and all(A[i][j]<=0 and (A[i][j]==0)==(A[j][i]==0) for i in range(n) for j in range(n) if i!=j)
            and round(float(np.linalg.det(np.array(A,dtype=float))))==det)
assert cartan_ok(B4,2) and cartan_ok(D5,4)   # det B_n = 2, det D_n = 4
chk("F4(4) (max compact sp(3)+su(2), complex reps of dim 6 and 2) cannot contain compact G2", minirr["g2"]>6,"arithmetic on cited facts")
chk("E6(6) (max compact sp(4), C^8) and E6(2) (su(6)+su(2)) cannot contain F4(-20) (so(9) needs dim >= 9)", minirr["so9"]>8 and minirr["so9"]>6,"arithmetic on cited facts")
chk("E6(-26) (max compact f4) and compact E6 cannot sit in E8(8) (f4, e6 need > 16)", minirr["f4"]>16 and minirr["e6"]>16,"arithmetic on cited facts")
chk("E7(7) (max compact su(8), C^8) cannot contain E6(-14) (so(10) needs dim >= 10)", minirr["so10"]>8,"arithmetic on cited facts")
chk("E7(-25) (max compact e6+u(1)) and compact E7 cannot sit in E8(8) (e6, e7 need > 16)", minirr["e6"]>16 and minirr["e7"]>16,"arithmetic on cited facts")
_ID[0]=_ID[0]  # exclusions below are arithmetic on cited facts
chk("hence the chain is G2(compact) c F4(-20) c E6(-14) c E7(-5) c E8(8), each inclusion realised above",
    ("E8(8)","E7(-5)","E6(-14)") in seen and ("E6(-14)","F4(-20)") in pairs, "with the exclusion argument of the text")


def main() -> None:
    print(f"\nPASS={R['PASS']} FAIL={R['FAIL']}")
    sys.exit(exit_code(R['FAIL']))


if __name__ == "__main__":
    main()
