import itertools, numpy as np, sympy as sp
from scipy.stats import unitary_group
ok: int = 0
bad: int = 0
def chk(n: str, c: bool | np.bool_) -> None:
    global ok,bad; print(("PASS " if c else "FAIL ")+n); ok+=bool(c); bad+=(not c)
I2,I3=sp.eye(2),sp.eye(3)
s1=sp.Matrix([[0,1],[1,0]]); s2=sp.Matrix([[0,-sp.I],[sp.I,0]]); s3=sp.Matrix([[1,0],[0,-1]])
t,x,y,z=sp.symbols('t x y z',real=True)
chk("Herm(2): det(t1+x.σ) = t²−|x|² (quadratic, Minkowski)", sp.expand((t*I2+x*s1+y*s2+z*s3).det())==sp.expand(t**2-x**2-y**2-z**2))
# Gell-Mann
L=[sp.zeros(3) for _ in range(8)]
L[0][0,1]=L[0][1,0]=1; L[1][0,1]=-sp.I; L[1][1,0]=sp.I; L[2][0,0]=1; L[2][1,1]=-1
L[3][0,2]=L[3][2,0]=1; L[4][0,2]=-sp.I; L[4][2,0]=sp.I; L[5][1,2]=L[5][2,1]=1
L[6][1,2]=-sp.I; L[6][2,1]=sp.I; L[7]=sp.diag(1,1,-2)/sp.sqrt(3)
xs=sp.symbols('x1:9',real=True)
M=t*I3+sum((xs[a]*L[a] for a in range(8)),sp.zeros(3))
d3=sp.Poly(sp.expand(M.det()),t,*xs)
chk("Herm(3): det is a homogeneous CUBIC (no Minkowski metric)", d3.is_homogeneous and d3.total_degree()==3)
# the Gell-Mann list itself: Hermitian, traceless, tr(λa λb) = 2δab (so (t; x) are coordinates of Herm(3))
chk("Gell-Mann: each λa Hermitian", all(La.H==La for La in L))
chk("Gell-Mann: each λa traceless", all(sp.simplify(La.trace())==0 for La in L))
chk("Gell-Mann: tr(λa λb) = 2δab (64 pairs)", all(sp.simplify((L[a2]*L[b2]).trace()-(2 if a2==b2 else 0))==0 for a2 in range(8) for b2 in range(8)))
# pin the cubic: det(tI + Σxλ) = t³ − t·Σx² + det(Σxλ), and the t-free part det(Σxλ) is a nonzero cubic in x
X8: sp.Matrix=M-t*I3; c3=sp.expand(X8.det())
chk("Herm(3): det(tI+Σxλ) = t³ − t·Σx² + det(Σxλ)", sp.expand(M.det()-(t**3-t*sum(xa**2 for xa in xs)+c3))==0)
chk("Herm(3): det(Σxλ) is a nonzero homogeneous cubic in x", c3!=0 and sp.Poly(c3,*xs).is_homogeneous and sp.Poly(c3,*xs).total_degree()==3)
# Bloch body is not a ball: unit Bloch vector along +λ8 is not a state
def rho(n: list[int]) -> sp.Matrix: return (I3+sp.sqrt(3)*sum((n[a]*L[a] for a in range(8)),sp.zeros(3)))/3
e8=[0]*7+[1]; e8m=[0]*7+[-1]
chk("unit n = +λ8 gives eigenvalue −1/3 (not a state)", min(rho(e8).eigenvals())==sp.Rational(-1,3))
chk("unit n = −λ8 gives a pure state diag(0,0,1)", rho(e8m)==sp.diag(0,0,1))
# Rank-one carrier J = δ ∈ C^3: Born weights with E_i = e_i e_i† are |δ_i|²/‖δ‖² (moment map)
a=sp.symbols('a1:4',real=True); b=sp.symbols('b1:4',real=True)
d=sp.Matrix([a[i]+sp.I*b[i] for i in range(3)])
C=d*d.H; tr=sp.simplify(C.trace())
w=[sp.simplify(C[i,i]/tr) for i in range(3)]
chk("rank-1 closure: p_i = |δ_i|²/‖δ‖² (the moment map; simplex)", all(sp.simplify(w[i]-(a[i]**2+b[i]**2)/sum(a[k]**2+b[k]**2 for k in range(3)))==0 for i in range(3)))
chk("rank-1 closure: weights sum to 1", sp.simplify(sp.sympify(sum(w)-1))==0)
# off-diagonal coherences carry relative phase; diagonal E_m are blind to them
th=sp.symbols('theta',real=True)
dp=sp.Matrix([1,sp.exp(sp.I*th),0])/sp.sqrt(2); Cp=dp*dp.H
chk("relative phase invisible on diagonal, visible off-diagonal", Cp[0,0]==sp.Rational(1,2) and sp.simplify(Cp[0,1]-sp.exp(-sp.I*th)/2)==0)
CpExp=sp.Matrix([[sp.Rational(1,2),sp.exp(-sp.I*th)/2,0],[sp.exp(sp.I*th)/2,sp.Rational(1,2),0],[0,0,0]])
chk("Cp = dp dp† entrywise (third component 0, diagonal (½,½,0) independent of θ)", sp.simplify(Cp-CpExp)==sp.zeros(3))
chk("Cp has rank 1 and trace 1", Cp.rank(simplify=True)==1 and sp.simplify(Cp.trace())==1)
# numeric invariances
rng=np.random.default_rng(1)
J=rng.normal(size=(3,2))+1j*rng.normal(size=(3,2)); X=J@J.conj().T
U2=unitary_group.rvs(2,random_state=2); U3=unitary_group.rvs(3,random_state=3)
chk("right U(k) invariance: (JU)(JU)† = JJ†", np.allclose((J@U2)@(J@U2).conj().T,X))
Y=U3@X@U3.conj().T
chk("left SU(3): spectrum (tr, tr X², det) invariant", np.allclose([np.trace(Y),np.trace(Y@Y),np.linalg.det(Y)],[np.trace(X),np.trace(X@X),np.linalg.det(X)]))
G=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); Z=G@X@G.conj().T
ev=np.linalg.eigvalsh(Z); ev0=np.linalg.eigvalsh(X)
chk("left GL(3,C) congruence: stays PSD, rank kept (2), spectrum changes", ev.min()>-1e-9 and np.sum(ev>1e-9)==2 and not np.allclose(ev/ev.sum(),ev0/ev0.sum()))
# Weyl group S3: permutation conjugation permutes the diagonal (Born weights)
D=np.diag([0.5,0.3,0.2])
perms=list(itertools.permutations(range(3)))
okw=all(np.allclose(np.diag((P:=np.eye(3)[list(p)])@D@P.T),np.diag(D)[list(p)]) for p in perms)
chk("Weyl group of SU(3) = S3 permutes Born weights (the trilemma rows)", okw and len(perms)==6)
# unique SU(3)-fixed state = I/3 = barycenter (⅓,⅓,⅓) of the deficit simplex
fixed=all(np.allclose(U@(np.eye(3)/3)@U.conj().T,np.eye(3)/3) for U in unitary_group.rvs(3,size=20,random_state=4))
moved=not np.allclose(U3@D@U3.conj().T,D)
chk("I/3 is SU(3)-fixed; a non-scalar state is moved", fixed and moved)
# resolution: tr(JJ†) = 0 iff J = 0; normalized closure undefined there
chk("tr(JJ†) = ‖J‖_F² (total deficit); = 0 only for J = 0", np.isclose(np.trace(X).real,np.linalg.norm(J)**2))
# purity range (genuine check)
v=rng.normal(size=3)+1j*rng.normal(size=3); R1=np.outer(v,v.conj()); R1/=np.trace(R1)
chk("purity tr ρ² = 1/3 at I/3 and = 1 for rank-one closure",
    np.isclose(np.trace((np.eye(3)/3)@(np.eye(3)/3)),1/3) and np.isclose(np.trace(R1@R1).real,1))
print(f"PASS={ok} FAIL={bad}")
raise SystemExit(1 if bad else 0)
