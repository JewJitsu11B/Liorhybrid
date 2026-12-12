# Exact sympy cross-check for games/Clifford2.lean
import sympy as sp, itertools


def entry(A: sp.Matrix, i: int, j: int) -> sp.Expr:
    """the (i, j) entry of a sympy matrix, narrowed to a scalar expression."""
    e = A[i, j]
    assert isinstance(e, sp.Expr)
    return e


ok=bad=0
def chk(n: str, c: bool) -> None:
    global ok,bad; print(("PASS " if c else "FAIL ")+n); ok+=bool(c); bad+=(not c)
I=sp.I; E=sp.eye(2); Z=sp.zeros(2)
s: list[sp.Matrix]=[sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-I],[I,0]]),sp.Matrix([[1,0],[0,-1]])]
chk("Pauli anticomm {s_k,s_l}=2δ", all(s[k]*s[l]+s[l]*s[k]==(2*E if k==l else Z) for k in range(3) for l in range(3)))
chk("s1 s2 s3 = i·1", s[0]*s[1]*s[2]==I*E)
w=s[0]*s[1]*s[2]
# real rank of the 8 products (Cl(3,0) image) = 8 = dim_R M2(C)
prods: list[sp.Matrix]=[E]+[s[k] for k in range(3)]+[s[a]*s[b] for a,b in [(0,1),(0,2),(1,2)]]+[w]
def vec(A: sp.Matrix) -> list[sp.Expr]:
    return [x for z in A for x in (sp.re(z),sp.im(z))]
chk("8 ordered products real-independent (rank 8)", sp.Matrix([vec(A) for A in prods]).rank()==8)
m=sp.symbols('m0:8',real=True); M=sp.Matrix([[m[0]+I*m[1],m[2]+I*m[3]],[m[4]+I*m[5],m[6]+I*m[7]]])
M00,M01,M10,M11=entry(M,0,0),entry(M,0,1),entry(M,1,0),entry(M,1,1)
a0=(M00+M11)/2; a1=(M01+M10)/2; a2=I*(M01-M10)/2; a3=(M00-M11)/2
pre=sum((sp.re(a)*X+sp.im(a)*w*X for a,X in [(a0,E),(a1,s[0]),(a2,s[1]),(a3,s[2])]),Z)
chk("explicit Cl(3,0) preimage maps to M", sp.simplify(pre-M)==Z)
qi=sp.Matrix([[0,-I],[-I,0]]); qj=sp.Matrix([[0,-1],[1,0]]); qk=sp.Matrix([[-I,0],[0,I]])
chk("quaternion basis i²=j²=-1, ij=k, ji=-k", qi*qi==-E and qj*qj==-E and qi*qj==qk and qj*qi==-qk)
preT=a0*E+I*a1*qi+I*a2*qj+I*a3*qk
chk("explicit C⊗H preimage maps to M", sp.simplify(preT-M)==Z)
chk("I central in M2(C), I²=-1", all(w*X==X*w for X in s) and w*w==-E)
print(f"PASS={ok} FAIL={bad}")
