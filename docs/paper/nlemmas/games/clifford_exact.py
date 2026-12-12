# Exact (integer / sympy) cross-check of the claims formalised in games/Clifford.lean
import itertools, sympy as sp
from collections.abc import Callable
from functools import partial

Blade = frozenset[int]  # a subset of {0,1,2}, indexing a basis vector of the exterior algebra
ok=bad=0
def chk(n: str, c: bool) -> None:
    global ok,bad; print(("PASS " if c else "FAIL ")+n); ok+=bool(c); bad+=(not c)
subs: list[Blade]=[frozenset(s) for k in range(4) for s in itertools.combinations(range(3),k)]
idx: dict[Blade, int]={s:i for i,s in enumerate(subs)}
def eps(Z: Blade, i: int) -> int:
    return (-1)**sum(1 for z in Z if z<i)
def M(fn: Callable[[Blade, Blade], int]) -> sp.Matrix: return sp.Matrix(8,8,lambda r,s:fn(subs[r],subs[s]))
def cd_entry(R: Blade, S: Blade, i: int) -> int: return eps(S,i) if i not in S and R==S|{i} else 0
def c_entry(R: Blade, S: Blade, i: int) -> int: return eps(S,i) if i in S and R==S-{i} else 0
def L_entry(R: Blade, S: Blade, i: int) -> int: return eps(S,i) if R==S^{i} else 0
cd=[M(partial(cd_entry, i=i)) for i in range(3)]
c=[M(partial(c_entry, i=i)) for i in range(3)]
L=[M(partial(L_entry, i=i)) for i in range(3)]
I8=sp.eye(8); Z=sp.zeros(8)
E=[cd[i]+c[i] for i in range(3)]; F=[cd[i]-c[i] for i in range(3)]; nu=[cd[i]*c[i] for i in range(3)]
R3=range(3)
chk("7.2a CAR", all(c[i]*c[j]+c[j]*c[i]==Z and cd[i]*cd[j]+cd[j]*cd[i]==Z and c[i]*cd[j]+cd[j]*c[i]==(I8 if i==j else Z) for i in R3 for j in R3))
chk("7.2a transpose", all(cd[i]==c[i].T for i in R3))
chk("7.2b ehat=L, ehat^2=1", all(E[i]==L[i] and E[i]**2==I8 for i in R3))
def sup(A: sp.Matrix) -> set[tuple[Blade, Blade]]:
    return {(subs[r],subs[s]) for r in range(8) for s in range(8) if A[r,s]!=0}
chk("7.2b support flip", all(sup(E[i])=={(S^{i},S) for S in subs} for i in R3))
chk("7.2c supports", all(sup(cd[i])=={(S|{i},S) for S in subs if i not in S} and sup(c[i])=={(S-{i},S) for S in subs if i in S} for i in R3))
chk("7.2d nu idem, N=|Z|", all(n*n==n for n in nu) and sum(nu,Z)==sp.diag(*[len(s) for s in subs]))
def P(pi: tuple[int, ...]) -> sp.Matrix: return M(lambda R,S: 1 if R==frozenset(pi[a] for a in S) else 0)
N=sum(nu,Z); chk("7.2d perms commute with N", all(P(pi)*N==N*P(pi) for pi in itertools.permutations(range(3))))
PI=list(itertools.permutations(range(3)))
chk("7.2d N = diag(|Z|) on the subset basis (N is the object the perms commute with)", N==sp.diag(*[len(s) for s in subs]) and N!=Z)
chk("7.2d each P(π) is a permutation matrix: 0/1 entries, P Pᵀ = I, one 1 per column (6 perms)",
    len(PI)==6 and all(all(x in (0,1) for x in P(pi).flat()) and P(pi)*P(pi).T==I8 and sp.ones(1,8)*P(pi)==sp.ones(1,8) for pi in PI))
chk("7.2d P(π) e_Z = e_π(Z) (sends blade Z to the subset π(Z)), and π ↦ P(π) is injective",
    all(P(pi)[idx[frozenset(pi[a] for a in S)],idx[S]]==1 for pi in PI for S in subs) and len({tuple(P(pi).flat()) for pi in PI})==6)
chk("7.3a relations", all(E[i]*E[j]+E[j]*E[i]==(2*I8 if i==j else Z) and F[i]*F[j]+F[j]*F[i]==(-2*I8 if i==j else Z) and E[i]*F[j]+F[j]*E[i]==Z for i in R3 for j in R3))
def prod(l: list[sp.Matrix]) -> sp.Matrix: 
    A=I8
    for x in l: A=A*x
    return A
eS=[prod([E[i] for i in sorted(S)]) for S in subs]; fT=[prod([F[i] for i in sorted(T)]) for T in subs]
W=sp.Matrix([(a*b).flat() for a in eS for b in fT])
chk("7.3a 64 products: W W^T = 8 I (rank 64)", W*W.T==8*sp.eye(64) and W.rank()==64)
We=sp.Matrix([a.flat() for a in eS])
chk("7.3b rank 8, c_i, c_i† not in span", We.rank()==8 and all(We.col_join(sp.Matrix([X.flat()])).rank()==9 for X in c+cd))
Ip=E[0]*E[1]*E[2]
chk("7.3c I central in ê-algebra, I^2=-1, support complement", all(Ip*E[i]==E[i]*Ip for i in R3) and Ip**2==-I8 and sup(Ip)=={(frozenset(range(3))-S,S) for S in subs})
def B(a: sp.Matrix, b: sp.Matrix) -> sp.Expr:
    return sp.Rational(1,2)*(a*b+b*a).trace()/8
G=E+F; gram=sp.Matrix(6,6,lambda k,l:B(G[k],G[l]))
chk("7.5 Gram on ê,f = diag(1,1,1,-1,-1,-1)", gram==sp.diag(1,1,1,-1,-1,-1))
chk("7.5 B(c_i,c_j†)=½δ, B(c,c)=B(c†,c†)=0", all(B(c[i],cd[j])==(sp.Rational(1,2) if i==j else 0) and B(c[i],c[j])==0 and B(cd[i],cd[j])==0 for i in R3 for j in R3))
chk("7.5 six c,c† independent", sp.Matrix([X.flat() for X in c+cd]).rank()==6)
print(f"PASS={ok} FAIL={bad}")
raise SystemExit(1 if bad else 0)
