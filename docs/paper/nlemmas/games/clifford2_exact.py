# Exact sympy cross-check for games/Clifford2.lean
import sympy as sp, itertools
ok=bad=0
def chk(n,c):
    global ok,bad; print(("PASS " if c else "FAIL ")+n); ok+=bool(c); bad+=(not c)
I=sp.I; E=sp.eye(2); Z=sp.zeros(2)
s=[sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-I],[I,0]]),sp.Matrix([[1,0],[0,-1]])]
chk("Pauli anticomm {s_k,s_l}=2δ", all(s[k]*s[l]+s[l]*s[k]==(2*E if k==l else Z) for k in range(3) for l in range(3)))
chk("s1 s2 s3 = i·1", s[0]*s[1]*s[2]==I*E)
w=s[0]*s[1]*s[2]
# real rank of the 8 products (Cl(3,0) image) = 8 = dim_R M2(C)
prods=[E]+[s[k] for k in range(3)]+[s[a]*s[b] for a,b in [(0,1),(0,2),(1,2)]]+[w]
vec=lambda A:[x for z in A for x in (sp.re(z),sp.im(z))]
chk("8 ordered products real-independent (rank 8)", sp.Matrix([vec(A) for A in prods]).rank()==8)
m=sp.symbols('m0:8',real=True); M=sp.Matrix([[m[0]+I*m[1],m[2]+I*m[3]],[m[4]+I*m[5],m[6]+I*m[7]]])
a0=(M[0,0]+M[1,1])/2; a1=(M[0,1]+M[1,0])/2; a2=I*(M[0,1]-M[1,0])/2; a3=(M[0,0]-M[1,1])/2
pre=sum((sp.re(a)*X+sp.im(a)*w*X for a,X in [(a0,E),(a1,s[0]),(a2,s[1]),(a3,s[2])]),Z)
chk("explicit Cl(3,0) preimage maps to M", sp.simplify(pre-M)==Z)
qi=sp.Matrix([[0,-I],[-I,0]]); qj=sp.Matrix([[0,-1],[1,0]]); qk=sp.Matrix([[-I,0],[0,I]])
chk("quaternion basis i²=j²=-1, ij=k, ji=-k", qi*qi==-E and qj*qj==-E and qi*qj==qk and qj*qi==-qk)
preT=a0*E+I*a1*qi+I*a2*qj+I*a3*qk
chk("explicit C⊗H preimage maps to M", sp.simplify(preT-M)==Z)
chk("I central in M2(C), I²=-1", all(w*X==X*w for X in s) and w*w==-E)
print(f"PASS={ok} FAIL={bad}")
