import itertools, numpy as np
from typing import Union
from jaxtyping import Float

Blade = frozenset[int]  # a subset of {0,1,2}, indexing a basis blade of Cl(3,0) / Λ R^3
Op = Float[np.ndarray, "8 8"]  # a real linear operator on Λ R^3 in the blade basis
ok=bad=0
def chk(n: str, c: Union[bool, np.bool_]) -> None:
    global ok,bad; print(("PASS " if c else "FAIL ")+n); ok+=bool(c); bad+=(not c)
subs: list[Blade]=[frozenset(s) for k in range(4) for s in itertools.combinations(range(3),k)]  # blades, grade order
idx: dict[Blade, int]={s:i for i,s in enumerate(subs)}
def blade_mul(A: Blade, B: Blade) -> tuple[int, Blade]:  # e_A e_B in Cl(3,0): sign * e_{A xor B}
    seq=sorted(A)+sorted(B); sign=1
    for i in range(len(seq)):
        for j in range(len(seq)-1-i):
            if seq[j]>seq[j+1]: seq[j],seq[j+1]=seq[j+1],seq[j]; sign=-sign
    out: list[int]=[]; 
    for x in seq:
        if out and out[-1]==x: out.pop()          # e_i e_i = +1
        else: out.append(x)
    return sign, frozenset(out)
def L(i: int) -> Op:  # left geometric multiplication by e_i, 8x8
    M=np.zeros((8,8))
    for B in subs:
        s,C=blade_mul(frozenset([i]),B); M[idx[C],idx[B]]=s
    return M
def wedge(i: int) -> Op:  # e_i ∧ : add i if absent (creation)
    M=np.zeros((8,8))
    for B in subs:
        if i not in B: s,C=blade_mul(frozenset([i]),B); M[idx[C],idx[B]]=s
    return M
def contr(i: int) -> Op:  # e_i ⌋ : remove i if present (annihilation)
    M=np.zeros((8,8))
    for B in subs:
        if i in B: s,C=blade_mul(frozenset([i]),B); M[idx[C],idx[B]]=s
    return M
E: list[Op]=[L(i) for i in range(3)]; A: list[Op]=[contr(i) for i in range(3)]; Ad: list[Op]=[wedge(i) for i in range(3)]
I8: Op=np.eye(8)
chk("geometric = wedge + contraction: e_i x = e_i∧x + e_i⌋x", all(np.allclose(E[i],Ad[i]+A[i]) for i in range(3)))
chk("Clifford: e_i e_j + e_j e_i = 2δ_ij", all(np.allclose(E[i]@E[j]+E[j]@E[i],2*(i==j)*I8) for i in range(3) for j in range(3)))
chk("contraction = adjoint of wedge", all(np.allclose(A[i],Ad[i].T) for i in range(3)))
chk("CAR: {c_i, c_j†} = δ_ij", all(np.allclose(A[i]@Ad[j]+Ad[j]@A[i],(i==j)*I8) for i in range(3) for j in range(3)))
chk("nilpotent: c_i² = 0, (c_i†)² = 0", all(np.allclose(A[i]@A[i],0) and np.allclose(Ad[i]@Ad[i],0) for i in range(3)))
chk("e_i invertible (e_i² = 1); c_i, c_i† singular", all(np.allclose(E[i]@E[i],I8) and abs(np.linalg.det(A[i]))<1e-12 for i in range(3)))
n: list[Op]=[Ad[i]@A[i] for i in range(3)]
chk("number ops n_i = c_i†c_i idempotent, Σn_i = grade", all(np.allclose(m@m,m) for m in n) and np.allclose(sum(n),np.diag([len(s) for s in subs])))
F: list[Op]=[Ad[i]-A[i] for i in range(3)]
chk("f_i = c_i† − c_i: f_i² = −1, anticommute with all e_j", all(np.allclose(F[i]@F[i],-I8) and all(np.allclose(F[i]@E[j]+E[j]@F[i],0) for j in range(3)) for i in range(3)))
# words in the 6 generators span all of M8 -> Cl(3,3) = End(Λ R^3)
gens: list[Op]=E+F; mats: list[Op]=[I8]
for k in range(1,7):
    for c in itertools.combinations(range(6),k):
        M=I8
        for g in c: M=M@gens[g]
        mats.append(M)
rank=np.linalg.matrix_rank(np.array([m.ravel() for m in mats]))
chk(f"Cl(3,3) words span End(ΛR³) = M_8(R): rank {rank} = 64", rank==64)
rank3=np.linalg.matrix_rank(np.array([m.ravel() for k in range(4) for c in itertools.combinations(range(3),k) for m in [np.linalg.multi_dot([I8,I8]+[E[g] for g in c])]]))
chk(f"left-mult Cl(3,0) alone spans only {rank3} dims (the biquaternions, dim 8)", rank3==8)
# supports of c_i, c_i† are the partial maps of the semigroup model (deficit picture: blade = set of deficits)
def support(M: Op) -> dict[Blade, Blade]: return {subs[j]:subs[i] for i,j in zip(*np.nonzero(M))}
chk("support(c_i†) = 'sacrifice i' partial map (defined iff i not yet a deficit)",
    all(support(Ad[i])=={B:B|{i} for B in subs if i not in B} for i in range(3)))
chk("support(c_i) = 'resolve i' partial map (defined iff i is a deficit)",
    all(support(A[i])=={B:B-{i} for B in subs if i in B} for i in range(3)))
chk("support(e_i) = bit flip XOR {i} (the B3 resolving move)",
    all(support(E[i])=={B:B^{i} for B in subs} for i in range(3)))
def P(T: object) -> Op: return np.diag([1.0 if len(s)<=2 else 0 for s in subs])  # unused
I: Op=E[0]@E[1]@E[2]
chk("pseudoscalar I = e1e2e3: I² = −1, central", np.allclose(I@I,-I8) and all(np.allclose(I@E[i],E[i]@I) for i in range(3)))
chk("I maps grade k to 3−k (complement = δ = 𝟙 − v)", all(support(I)[s]==frozenset(range(3))-s for s in subs))

# --- added after audit: complete CAR, Cl(3,3) relations, non-membership, S3 commutes with N ---
chk("{c_i,c_j} = 0 and {c_i†,c_j†} = 0 for all i,j", all(np.allclose(A[i]@A[j]+A[j]@A[i],0) and np.allclose(Ad[i]@Ad[j]+Ad[j]@Ad[i],0) for i in range(3) for j in range(3)))
chk("{c_i,c_j†} = [i=j]·1 and c_i† = c_iᵀ", all(np.allclose(A[i]@Ad[j]+Ad[j]@A[i],(i==j)*I8) and np.allclose(Ad[i],A[i].T) for i in range(3) for j in range(3)))
chk("{f_i,f_j} = −2[i=j]·1 (Cl(0,3) relations)", all(np.allclose(F[i]@F[j]+F[j]@F[i],-2*(i==j)*I8) for i in range(3) for j in range(3)))
chk("{e_i,e_j} = 2[i=j]·1 (Cl(3,0) relations)", all(np.allclose(E[i]@E[j]+E[j]@E[i],2*(i==j)*I8) for i in range(3) for j in range(3)))
L30=np.array([np.linalg.multi_dot([I8,I8]+[E[g] for g in c]).ravel() for k in range(4) for c in itertools.combinations(range(3),k)])
chk("c_i ∉ L(Cl(3,0)) and c_i† ∉ L(Cl(3,0)) (rank 8 → 9)", all(np.linalg.matrix_rank(np.vstack([L30,M.ravel()]))==9 for M in A+Ad))
Nop=sum(Ad[i]@A[i] for i in range(3))
chk("N = Σ ν_i is diagonal with entry |A| on blade e_A", np.allclose(Nop,np.diag([len(s) for s in subs])))
def perm_op(pi: tuple[int, ...]) -> Op:
    M=np.zeros((8,8))
    for s in subs: M[idx[frozenset(pi[a] for a in s)],idx[s]]=1
    return M
chk("every coordinate permutation (unsigned, on the subset basis) commutes with N", all(np.allclose(perm_op(pi)@Nop,Nop@perm_op(pi)) for pi in itertools.permutations(range(3))))
chk("each perm_op(π) is orthogonal (M Mᵀ = I) with 0/1 entries, one 1 per column (6 perms)",
    all(np.allclose(perm_op(pi)@perm_op(pi).T,I8) and set(np.unique(perm_op(pi)).tolist())=={0.0,1.0} and np.allclose(perm_op(pi).sum(axis=0),1)
        for pi in itertools.permutations(range(3))))
print(f"PASS={ok} FAIL={bad}")
raise SystemExit(1 if bad else 0)
