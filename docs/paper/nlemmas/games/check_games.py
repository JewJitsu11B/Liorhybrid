from fractions import Fraction as Fr
import itertools, sympy as sp
from typing import Optional, TypeVar, Union, overload

Num = Union[int, sp.Expr]  # payoffs are integers, or sympy expressions in symbolic levels
ok=0; bad=0
def chk(name: str, cond: bool) -> None:
    global ok, bad
    print(("PASS " if cond else "FAIL ")+name); ok+=cond; bad+=(not cond)
covered: set[tuple[str, int, int]]=set()  # (loop, parameters) instances actually checked
# Trilemma (weakest link): H=1,B=2,S=3
@overload
def pi(you: int, m: int) -> int: ...
@overload
def pi(you: Num, m: Num) -> Num: ...
def pi(you: Num, m: Num) -> Num:
    return 3*m-2*you+1
T: dict[tuple[int, int], int]={(y,o):pi(y,min(y,o)) for y in (1,2,3) for o in (1,2,3)}
poster: dict[tuple[int, int], int]={(1,1):2,(1,2):2,(1,3):2,(2,1):0,(2,2):3,(2,3):3,(3,1):-2,(3,2):1,(3,3):4}
chk("table matches formula", T==poster)
ne=[(a,b) for a in (1,2,3) for b in (1,2,3) if T[a,b]>=max(T[x,b] for x in (1,2,3)) and T[b,a]>=max(T[x,a] for x in (1,2,3))]
chk("pure NE = diagonal", ne==[(1,1),(2,2),(3,3)])
chk("Hare payoff constant", len({T[1,o] for o in (1,2,3)})==1)
p=sp.symbols('p')
for a,b in [(1,2),(2,3),(1,3)]:
    th=sp.solve(sp.Eq(p*T[b,b]+(1-p)*T[b,a], p*T[a,b]+(1-p)*T[a,a]),p)[0]
    chk(f"2x2 threshold {a}->{b} = 2/3", th==sp.Rational(2,3))
    loss_hi=T[b,b]-T[a,b]; loss_lo=T[a,a]-T[b,a]
    chk(f"lower {a} risk-dominates {b} (Nash product {loss_lo}^2 > {loss_hi}^2)", loss_lo>loss_hi)
    covered.add(("pair",a,b))
for n in range(2,8):
    q=sp.Rational(2,3)**sp.Rational(1,n-1)
    k=sp.symbols('k'); exp_climb=q**(n-1)*(k+2)+(1-q**(n-1))*(k-1)
    chk(f"n={n}: indifference at p*=(2/3)^(1/(n-1))", sp.simplify(exp_climb-(k+1))==0)
    covered.add(("indiff",n,0))
chk("n=3 threshold ~ 0.8165", abs(float(sp.sqrt(sp.Rational(2,3)))-0.8165)<1e-4)
uni={y:Fr(sum(T[y,o] for o in (1,2,3)),3) for y in (1,2,3)}
print("  uniform-belief payoffs:", uni)
# not stated in the paper; pinned to the row means of Table 4 (Hare (2+2+2)/3, Boar (0+3+3)/3, Stag (−2+1+4)/3)
chk("uniform-belief payoffs = row means of Table 4: Hare 2, Boar 2, Stag 1", uni=={1:Fr(2),2:Fr(2),3:Fr(1)})
# min as a monoid: identity Stag(3), zero Hare(1)
X=(1,2,3)
chk("min associative/commutative/idempotent", all(min(a,min(b,c))==min(min(a,b),c) for a,b,c in itertools.product(X,repeat=3)))
chk("Stag is identity, Hare is zero", all(min(3,a)==a and min(1,a)==1 for a in X))
# Dilemma (Definition 8.2, conformity game): D = Dissent, C = Conform; Dl[(row, col)] = (row payoff, column payoff)
Dl={('D','D'):(4,4),('D','C'):(-3,2),('C','D'):(2,-3),('C','C'):(1,1)}
A2=('D','C')
def u(a: str, b: str) -> int: return Dl[(a,b)][0]
chk("Dl is symmetric: column payoff at (a,b) = u(b,a)", all(Dl[(a,b)][1]==u(b,a) for a in A2 for b in A2))
chk("Dl row payoffs = Definition 8.2: u(D,D)=4, u(D,C)=−3, u(C,D)=2, u(C,C)=1", (u('D','D'),u('D','C'),u('C','D'),u('C','C'))==(4,-3,2,1))
# p = probability that the partner dissents (Remark 8.6)
U_D=sp.expand(p*u('D','D')+(1-p)*u('D','C')); U_C=sp.expand(p*u('C','D')+(1-p)*u('C','C'))
chk("dilemma U_D=7p-3, U_C=p+1 (expected payoffs computed from Dl)", U_D==7*p-3 and U_C==p+1)
th=sp.solve(sp.Eq(U_D,U_C),p)
chk("dilemma threshold 2/3 (unique root of U_D = U_C, from Dl)", th==[sp.Rational(2,3)])
chk("dilemma: Dissent strictly better iff p > 2/3 (sign of U_D − U_C at 0, 2/3±1/100, 1)",
    all((sp.sign((U_D-U_C).subs(p,q0))>0)==(q0>sp.Rational(2,3)) for q0 in (sp.Integer(0),sp.Rational(2,3)-sp.Rational(1,100),sp.Rational(2,3),sp.Rational(2,3)+sp.Rational(1,100),sp.Integer(1))))
d_=(u('D','D')-u('C','D'))+(u('C','C')-u('D','C'))
chk("Remark 8.6 / Prop 2.11 (a=D, b=C): d = (4−2)+(1−(−3)) = 6 > 0, threshold (u_CC−u_DC)/d = 2/3", d_==6 and Fr(u('C','C')-u('D','C'),d_)==Fr(2,3))
loss_C=u('C','C')-u('D','C'); loss_D=u('D','D')-u('C','D')
chk("(C,C) risk dominant: 1-(-3) > 4-2 (deviation losses computed from Dl: 4 and 2)", loss_C==4 and loss_D==2 and loss_C>loss_D)
chk("dilemma is NOT weakest-link: conformer's payoff depends on partner (1 vs 2)", Dl[('C','C')][0]!=Dl[('C','D')][0])
# sigma_u of Definition 2.3, computed from a payoff function
H_=TypeVar("H_",int,str)
def sigma(A: tuple[H_, ...], U: dict[tuple[H_, H_], int]) -> dict[H_, frozenset[str]]:
    ne_=[a for a in A if all(U[c,a]<=U[a,a] for c in A)]
    eff={a for a in ne_ if all(U[a,a]>=U[b,b] for b in ne_)}
    mm={a:min(U[a,b] for b in A) for a in A}
    safe={a for a in A if all(mm[a]>=mm[c] for c in A)}
    return {a:frozenset(({"eff"} if a in eff else set())|({"safe"} if a in safe else set())) for a in A}
sgC=sigma(A2,{kk:vv[0] for kk,vv in Dl.items()})
chk("Prop 8.3(a) from Dl: σ(Dissent) = {eff}, σ(Conform) = {safe}", sgC=={'D':frozenset({"eff"}),'C':frozenset({"safe"})})
sgW=sigma((1,2,3),T)
chk("Prop 8.3(b) from T: σ(Stag) = {eff}, σ(Hare) = {safe}, σ(Boar) = ∅", sgW=={3:frozenset({"eff"}),1:frozenset({"safe"}),2:frozenset()})
# {Hare, Stag} restriction, taken from the trilemma table T
sub={(a,b):T[a,b] for a in (1,3) for b in (1,3)}
chk("{Hare,Stag} restriction of T = Table 4 entries {(H,H):2,(H,S):2,(S,H):−2,(S,S):4}", sub=={(1,1):2,(1,3):2,(3,1):-2,(3,3):4})
chk("restriction: Hare's payoff constant (2 = 2)", sub[1,1]==sub[1,3])
chk("conformity: neither strategy has constant payoff (C: 2 ≠ 1, D: 4 ≠ −3)", u('C','D')!=u('C','C') and u('D','D')!=u('D','C'))
al,be=sp.symbols('alpha beta')
def affine_match(f: dict[str, int]) -> list[dict[sp.Symbol, sp.Expr]]:
    eqs=[sp.Eq(al*u(a,b)+be, sub[f[a],f[b]]) for a in A2 for b in A2]
    return [so for so in sp.solve(eqs,[al,be],dict=True) if so[al].is_positive]
chk("dilemma != Hare/Stag restriction of trilemma (no relabelling + positive affine map α·u+β, α>0, matches)",
    all(affine_match(f)==[] for f in ({'D':1,'C':3},{'D':3,'C':1})))

# --- added after audit: exact population minimum and derivation of the n-player threshold ---
Am=sp.Matrix(3,3,lambda i,j: pi(i+1,min(i+1,j+1)))
best: Optional[tuple[sp.Expr, tuple[sp.Expr, ...]]]=None
for k in (1,2,3):
    for S in itertools.combinations(range(3),k):
        xs=sp.symbols('x0:%d'%k); lam=sp.Symbol('lam')
        x=sp.zeros(3,1)
        for a,i in enumerate(S): x[i]=xs[a]
        f=(x.T*Am*x)[0]; L=f-lam*(sum(xs)-1)
        sols=sp.solve([sp.diff(L,v) for v in xs]+[sum(xs)-1],list(xs)+[lam],dict=True)
        for so in sols:
            vals=[so[v] for v in xs]
            if all(v>=0 for v in vals):
                fv=sp.nsimplify(f.subs(so))
                if best is None or fv<best[0]: best=(fv,tuple(x.subs(so)))
assert best is not None
chk(f"exact min of xᵀAx on the simplex = {best[0]} at {best[1]} (KKT over all faces)", best[0]==sp.Rational(4,3) and best[1]==(sp.Rational(2,3),0,sp.Rational(1,3)))
p_,L_=sp.symbols('p L',positive=True)
for m in range(1,7):
    climb=p_**m*pi(L_+1,L_+1)+(1-p_**m)*pi(L_+1,L_); stay=pi(L_,L_)
    chk(f"n={m+1}: E[climb]−E[stay] = 3(p^{m} − 2/3) under independent partners", sp.simplify(climb-stay-3*(p_**m-sp.Rational(2,3)))==0)
    covered.add(("climb",m+1,0))
exp_cov={("pair",1,2),("pair",2,3),("pair",1,3)}|{("indiff",n,0) for n in range(2,8)}|{("climb",n,0) for n in range(2,8)}
chk("loop coverage: pairs {1→2, 2→3, 1→3}, indifference n=2..7, climb n=2..7 all checked", covered==exp_cov)
print(f"PASS={ok} FAIL={bad}")
raise SystemExit(1 if bad else 0)
