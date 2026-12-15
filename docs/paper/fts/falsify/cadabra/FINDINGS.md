# Cadabra falsification: Field Theoretic Self-Attention (Matrix_5, Category_3)

Run: `cd docs/paper/fts/falsify/cadabra && PYTHONDONTWRITEBYTECODE=1 python3 cadabra_fts.py`, with the cadabra2 2.6.1
python module loaded through `cdbcommon.py`, as in nlemmas. It takes about 1.5 s.

Result: `PASS 86 / FAIL 0`. The count is pinned (EXPECTED_PASSES = 86; 85 before the W4 conjunction was split into two checks by the mutation pass), and a different count is itself a FAIL.

Method:
- Index types:
  - Space indices i..n, range 1..3.
  - Spinor indices a..f, range 1..2.
  - Spacetime indices p..v, range 1..4, with 4 = time.
- Every identity is written with abstract indices and component rules (sigma, s = (sigma, 1), sb = (-sigma, 1), e_p,
  eps, eta, delta). Cadabra contracts it, and the check passes iff every component of the residual is 0.
- Every identity has a negative control (`rejects`) that changes one sign or constant and must leave a nonzero
  residual.
- E1 is checked abstractly with Cadabra's `epsilon_to_delta`, without component rules.

Salvo:

| File | mypy | pyright | beartype |
|---|---|---|---|
| cadabra_fts.py | 0 | 0 | rc 0 under bt_run |
| cdbcommon.py | 0 | 0 | (imported by cadabra_fts) |

- The bt_run stdout is byte-identical to the plain run.
- `cadabra2.pyi` is the stub copied from nlemmas.
- No numpy is used, so jaxtyping does not apply.
- Hand-break: a scratch copy with P1's 2δ changed to 3δ prints a FAIL with the nonzero residual, the count check FAILs,
  and rc is 1.

## Findings
None of the tensor-index identities in either edition is false.
- **Observer frame:** the observer-frame issue F-H1 (hypothesis/FINDINGS.md) is not an index identity. The u = 1
  identities used there (L1, L2, P5) hold.
- **Implementation detail:** Cadabra reads `^` as a superscript index, so integer powers in substituted scalars are
  printed as products (`_CdbPrinter`). Symbols that Cadabra creates are not declared real, so W1 needs `realify`. These
  are properties of the tool, not of the paper.

## Identities checked (M = Matrix_5, C = Category_3)
### Pauli and Clifford (M p.9-10 / C p.9)
- P1: σ_jσ_k + σ_kσ_j = 2δ_jk·1.
- P2: σ_jσ_k = δ_jk + iε_jkl σ_l.
- P2: ε_jkl σ_jσ_kσ_l = 6i·1, so I = σ_xσ_yσ_z = i·1.
- P3: e_j e_k = −δ_jk + ε_jkl e_l, with e_j = −iσ_j (quaternion units).
- P4: tr(σ_iσ_jσ_k) = 2iε_ijk.
- P5: (v·σ)^2 = |v|^2·1.
- Channel table e_p.

### ε (abstract)
- ε_ijk ε_ilm = δ_jl δ_km − δ_jm δ_kl.
- ε_ijk ε_ijl = 2δ_kl.
- ε_ijk ε_ijk = 6.

### Minkowski and Lorentz (M p.5-6, 9 / C p.5, 8)
- L1: ½ tr(s_p sb_q) = η_pq, which is <X,Y> = ½ tr(X adj Y).
- L2: ½ ε_ac ε_bd s_p,ab s_q,cd = η_pq, so det X = η(x,x).
- L2: adj s_p = ε s_p^T ε^{-1} = sb_p.
- L2: X adj X = det X·1.
- L3: G ε G^T = (det G) ε for a symbolic G.
- L4: Λ^p_q = ½ tr(sb_p G s_q G^dag). Cadabra's own contraction is cross-checked against the sympy trace.
- L4: η Λ Λ = |det G|^2 η, the conformal factor.

### Channels, cup–cap and Bell (M p.11-12, 17 / C p.10-11, 16)
- C1: ½ ε ε e_p e_q = δ_pq, so det J = Σ Z_a^2.
- C1: ½ tr(e_p e_q^dag) = δ_pq (orthonormal).
- C2: Σ_p (e_p)_ac (e_p)_bd = 2 ε_ab ε_cd.
- B1, for the singlet ρ = ¼(1⊗1 + Σ e_j⊗e_j):
  - Correlations E_jk = −δ_jk.
  - Marginals are 0.
  - tr ρ = 1.

### Killing form (M p.15-16 / C p.14-15)
- K1: κ_pq = f_prs f_qsr = 4 tr(T'_p T'_q), and the centre is in the kernel.
- K2, the three readouts:
  - det X = ¼(tr X)^2 + ⅛ κ(iX, iX).
  - On su(2), det A = |y|^2 = −⅛ κ(A, A) = −½ tr A^2.
- K3: the real Killing form 8 Re tr has Gram diag(−16×3, +16×3) and inertia (3, 3). Rotations are negative and boosts
  positive.

### Wedge (Category edition)
- W1: W = ¼(U adj V − V adj U) is traceless.
- W1: tr(WW) is real.
- W1: −det h = ¼ κ_R(W, W). The negative control uses ⅛.
- W4: the [corrected] null-plane countermodel gives −det h = 0 and q(a, b) = −b^2.

## Not checked here
- Identities with no index structure: scalar inequalities and Bell bounds. These are in z3 and hypothesis.
- Statements about derivatives and fields (Stokes, holonomy as a path integral): the papers cite them and do not derive
  them as index identities.
