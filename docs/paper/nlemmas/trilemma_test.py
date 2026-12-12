import itertools
import numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group, special_ortho_group
from collections.abc import Callable
from typing import Union
from jaxtyping import Complex, Float, Inexact, Int, Real

Bits = tuple[int, ...]                       # a point of the cube {0,1}^3
B3El = tuple[tuple[int, ...], tuple[int, ...]]  # (coordinate permutation, bit flips)
Truth = Union[bool, np.bool_]

rng = np.random.default_rng(0)
cube: list[Int[np.ndarray, "3"]] = [np.array(v) for v in itertools.product([0, 1], repeat=3)]


def key(v: Real[np.ndarray, "3"]) -> Bits:
    return tuple(int(round(x)) for x in v)


F: set[Bits] = {(0, 1, 1), (1, 0, 1), (1, 1, 0)}          # poster's rows
TOP: Bits = (1, 1, 1)                                  # two-state target
NGE1: set[Bits] = {key(v) for v in cube} - {TOP}            # banner: "at least one" sacrificed

print("=" * 70)
print("BINARY (no partial satisfaction)")
print("=" * 70)

# B1: hyperoctahedral group B3 acting on the cube: permute coords, flip bits
B3: list[B3El] = []
for perm in itertools.permutations(range(3)):
    for flips in itertools.product([0, 1], repeat=3):
        B3.append((perm, flips))


def act(g: B3El, v: Bits) -> Bits:
    return tuple((v[g[0][i]] + g[1][i]) % 2 for i in range(3))


def N(v: Bits) -> int:                           # deficit number
    return 3 - sum(v)



stabF = [g for g in B3 if {act(g, v) for v in F} == F]
stabN = [g for g in B3 if all(N(act(g, v)) == N(v) for v in map(key, cube))]
stabB = [g for g in B3 if {act(g, v) for v in NGE1} == NGE1]
resolvers = [g for g in B3 if any(act(g, v) == TOP for v in F)]
print(f"|B3| = {len(B3)}")
print(f"elements preserving the 3 poster rows       : {len(stabF)}")
print(f"elements preserving deficit number N        : {len(stabN)}")
print(f"elements preserving 'N >= 1' (banner)       : {len(stabB)}")
print(f"elements sending some row to (1,1,1)        : {len(resolvers)}"
      f"  (all contain a bit flip: {all(any(g[1]) for g in resolvers)})")

# B2: irreversible moves: set_i (resolve i), clear_i (sacrifice i)
def setb(i: int) -> Callable[[Bits], Bits]:
    def f(v: Bits) -> Bits: return tuple(1 if j == i else v[j] for j in range(3))
    return f
def clrb(i: int) -> Callable[[Bits], Bits]:
    def f(v: Bits) -> Bits: return tuple(0 if j == i else v[j] for j in range(3))
    return f
ops: dict[str, Callable[[Bits], Bits]] = {f"set{i}": setb(i) for i in range(3)} | {f"clr{i}": clrb(i) for i in range(3)}
pts: list[Bits] = [key(v) for v in cube]
inj = {n: len({f(v) for v in pts}) == 8 for n, f in ops.items()}
noncomm = [(a, b) for a, b in itertools.combinations(ops, 2)
           if any(ops[a](ops[b](v)) != ops[b](ops[a](v)) for v in pts)]
print(f"any set/clear move invertible?              : {any(inj.values())}")
print(f"non-commuting pairs among them              : {noncomm}")

print()
print("=" * 70)
print("PARTIAL SATISFACTION (x in [0,1]^3)")
print("=" * 70)

# P1: two ways to extend the poster to partial satisfaction
def inC(x: Float[np.ndarray, "3"]) -> Truth:  # convex budget
    return np.all((x >= -1e-12) & (x <= 1 + 1e-12)) and x.sum() <= 2 + 1e-12
def inU(x: Float[np.ndarray, "3"]) -> Truth:  # someone fully sacrificed
    return np.all((x >= -1e-12) & (x <= 1 + 1e-12)) and x.min() <= 1e-12
bary: Float[np.ndarray, "3"] = np.full(3, 2 / 3)
print("Extension C (convex budget S+D+H <= 2):")
print(f"  (1,1,1) feasible? {inC(np.ones(3))}   barycenter (2/3,2/3,2/3) feasible? {inC(bary)}")
print(f"  best guaranteed level max(min(S,D,H)) = 2/3")
print("Extension U (at least one constraint fully sacrificed):")
print(f"  (1,1,1) feasible? {inU(np.ones(3))}   barycenter feasible? {inU(bary)}")
print(f"  best guaranteed level max(min(S,D,H)) = 0")

# P2: affine symmetry group of polytope C (vertices = 7 cube corners)
V: Float[np.ndarray, "7 3"] = np.array([v for v in cube if key(v) != TOP], float)
base = [0, 1, 2, 4]  # (0,0,0),(0,0,1),(0,1,0),(1,0,0): affinely independent
Vh: Float[np.ndarray, "7 4"] = np.hstack([V, np.ones((7, 1))])
count = 0
for perm in itertools.permutations(range(7)):
    M = np.linalg.solve(Vh[base], Vh[list(perm)][base])   # affine map as 4x4
    if np.allclose(Vh @ M, Vh[list(perm)]):
        count += 1
print(f"affine symmetries of polytope C             : {count}  (finite -> no Lie group)")

# P3: maps preserving the deficit simplex are semigroups, not groups
Q: Float[np.ndarray, "3 3"] = rng.random((3, 3)); np.fill_diagonal(Q, 0); Q -= np.diag(Q.sum(0))   # Markov generator
fwd: Float[np.ndarray, "3 3"] = expm(0.5 * Q); bwd: Float[np.ndarray, "3 3"] = expm(-0.5 * Q)
print(f"Markov flow exp(+tQ): entries >= 0? {np.all(fwd >= -1e-12)}, columns sum 1? "
      f"{np.allclose(fwd.sum(0), 1)}")
print(f"its inverse exp(-tQ): entries >= 0? {np.all(bwd >= -1e-12)}  "
      f"(min entry {bwd.min():.3f})  -> forward-only")

# P4: which encodings keep SO(3)/SU(3) orbits inside the simplex?
e1: Complex[np.ndarray, "3"] = np.array([1, 0, 0], complex)
K = 20000
lin_out = sum(not (np.all((R @ np.real(e1)) >= -1e-12) and np.isclose((R @ np.real(e1)).sum(), 1))
              for R in special_ortho_group.rvs(3, size=K, random_state=1))
dq_so: Float[np.ndarray, "n 3"] = np.array([(R @ np.real(e1)) ** 2 for R in special_ortho_group.rvs(3, size=K, random_state=2)])
dq_su: Float[np.ndarray, "n 3"] = np.array([np.abs(U @ e1) ** 2 for U in unitary_group.rvs(3, size=K, random_state=3)])
print(f"SO(3), linear encoding d=δ   : {lin_out / K:.1%} of orbit leaves the simplex")
for name, d in [("SO(3), d=δ²  ", dq_so), ("SU(3), d=|δ|²", dq_su)]:
    ok = np.all(d >= 0) and np.allclose(d.sum(1), 1)
    H, *_ = np.histogram2d(d[:, 0], d[:, 1], bins=10, range=[[0, 1], [0, 1]])
    cells = sum(H[i, j] > 0 for i in range(10) for j in range(10) if i + j <= 8)
    print(f"{name}: stays in simplex? {ok}; interior cells hit {cells}/45")

# P5: can anything but phase tell SO(3) from SU(3)?  Bargmann 3-point invariant
def barg(a: Inexact[np.ndarray, "3"], b: Inexact[np.ndarray, "3"], c: Inexact[np.ndarray, "3"]) -> float: return np.angle(np.vdot(a, b) * np.vdot(b, c) * np.vdot(c, a))
r: list[Float[np.ndarray, "3"]] = [special_ortho_group.rvs(3, random_state=10 + i) @ np.real(e1) for i in range(3 * 2000)]
c: list[Complex[np.ndarray, "3"]] = [unitary_group.rvs(3, random_state=10 + i) @ e1 for i in range(3 * 2000)]
br: Float[np.ndarray, "2000"] = np.array([barg(*r[3 * i:3 * i + 3]) for i in range(2000)])
bc: Float[np.ndarray, "2000"] = np.array([barg(*c[3 * i:3 * i + 3]) for i in range(2000)])
print(f"geometric phase, real states : distinct values {sorted(set(np.round(np.abs(br), 6)))}")
print(f"geometric phase, complex     : spread over (-π,π], std {bc.std():.2f}, "
      f"{len(set(np.round(bc, 2)))} distinct values")
z = c[0]; zp = np.abs(z)                         # same magnitudes, phases stripped
print(f"same d for complex state and its phase-stripped twin? {np.allclose(np.abs(z)**2, zp**2)}")

# P6: SE(3)
t: Float[np.ndarray, "n 3"] = rng.uniform(-1, 1, (K, 3))
start: Float[np.ndarray, "3"] = np.array([0, 1, 1.0])
print(f"SE(3) random translations leaving the cube   : {np.mean([not np.all((start+x>=0)&(start+x<=1)) for x in t]):.1%}")
print(f"translation by (1,0,0) maps row 1 to (1,1,1) : {key(start + [1,0,0]) == TOP}")

# P7: mixed: H binary threshold (no partial crimes), S,D partial, convex budget
print("Mixed (H binary, S and D partial, budget S+D+H <= 2):")
print(f"  with H=1: S+D <= 1, best guaranteed max(min(S,D)) = 1/2;  (1,1,1) feasible? {inC(np.ones(3))}")
