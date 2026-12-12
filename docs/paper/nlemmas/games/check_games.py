from fractions import Fraction as Fr
import itertools, sympy as sp
from typing import Optional, Union, overload

Num = Union[int, sp.Expr]  # payoffs are integers, or sympy expressions in symbolic levels
ok=0; bad=0
def chk(name: str, cond: bool) -> None:
    global ok, bad
    print(("PASS " if cond else "FAIL ")+name); ok+=cond; bad+=(not cond)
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
for n in range(2,8):
    q=sp.Rational(2,3)**sp.Rational(1,n-1)
    k=sp.symbols('k'); exp_climb=q**(n-1)*(k+2)+(1-q**(n-1))*(k-1)
    chk(f"n={n}: indifference at p*=(2/3)^(1/(n-1))", sp.simplify(exp_climb-(k+1))==0)
chk("n=3 threshold ~ 0.8165", abs(float(sp.sqrt(sp.Rational(2,3)))-0.8165)<1e-4)
uni={y:Fr(sum(T[y,o] for o in (1,2,3)),3) for y in (1,2,3)}
print("  uniform-belief payoffs:", uni)
# min as a monoid: identity Stag(3), zero Hare(1)
X=(1,2,3)
chk("min associative/commutative/idempotent", all(min(a,min(b,c))==min(min(a,b),c) for a,b,c in itertools.product(X,repeat=3)))
chk("Stag is identity, Hare is zero", all(min(3,a)==a and min(1,a)==1 for a in X))
# Dilemma
Dl={('D','D'):(4,4),('D','C'):(-3,2),('C','D'):(2,-3),('C','C'):(1,1)}
th=sp.solve(sp.Eq(4*p-3*(1-p), 2*p+1*(1-p)),p)[0]
chk("dilemma threshold 2/3", th==sp.Rational(2,3))
chk("dilemma U_D=7p-3, U_C=p+1", sp.expand(4*p-3*(1-p))==7*p-3 and sp.expand(2*p+(1-p))==p+1)
chk("(C,C) risk dominant: 1-(-3) > 4-2", (1-(-3))>(4-2))
chk("dilemma is NOT weakest-link: conformer's payoff depends on partner (1 vs 2)", Dl[('C','C')][0]!=Dl[('C','D')][0])
sub={(a,b):T[a,b] for a in (1,3) for b in (1,3)}
chk("dilemma != Hare/Stag restriction of trilemma", sub!={(1,1):1,(1,3):2,(3,1):-3,(3,3):4})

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
print(f"PASS={ok} FAIL={bad}")
