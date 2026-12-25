"""Spec registry. Each spec_id fixes: the data layout, the Lean checker call, the soundness term,
and the Mathlib statement of `result`. Only the data varies; it is emitted as literals, so the
kernel checks exactly the numbers in the certificate (binding by construction)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction as F
from typing import Generic, TypedDict, TypeGuard, TypeVar

from . import exact, games, lp, schema
from .schema import GI, Cert, QMat, SchemaError, dec_mat, is_list, is_obj, dec_q, dec_qi, dec_vec, enc_q, enc_qi

T = TypeVar("T")
GMat = list[list[GI]]
Data = Mapping[str, object]   # a certificate's `data` object, entries not yet checked
Produced = dict[str, object]  # a certificate's `data` object as a producer writes it


# ---------- Lean literals ----------
def lq(x: F) -> str:
    s = enc_q(x)
    return f"({s} : ℚ)" if x < 0 else s


def lqi(z: GI) -> str:
    return f"QI.mk ({enc_q(z[0])}) ({enc_q(z[1])})"


def lvec(v: Sequence[T], lit: Callable[[T], str]) -> str:
    return "![" + ", ".join(lit(x) for x in v) + "]"


def lmat(M: Sequence[Sequence[T]], lit: Callable[[T], str], cols: int) -> str:
    if not M:
        return "Matrix.of ![]"
    return "Matrix.of ![" + ", ".join(lvec(r, lit) if r else "![]" for r in M) + "]"


def mtype(r: int, c: int, K: str) -> str:
    return f"Matrix (Fin {r}) (Fin {c}) {K}"


def lidx(k: int) -> str:
    """The literal of an index: Lean refuses one out of range, where a bare numeral would be read modulo n."""
    return f"⟨{k}, by decide⟩"


def as_written(name: str, typ: str, raw_typ: str, raw: str, ok: str, make: str, arg: str) -> list[str]:
    """The definition of `name` from data as written: the plain list, the kernel's test on it (`ok`), and the object,
    which `make` builds only from a proof of that test. So Lean itself refuses a list of the wrong length or an
    entry out of range, whatever the decoder here let through."""
    return [f"def {name}_t : {raw_typ} := {raw}",
            f"theorem {name}_ok : {ok} {arg} {name}_t = true := by decide +kernel",
            f"def {name} : {typ} := {make} {arg} {name}_t {name}_ok"]


# The keys of each spec's `data`: (required, optional), the one place that names them. `check_data_keys` refuses every
# other key, on every route that renders a certificate (TypedSpec.render: emit.emit and api._validate). A key nobody
# reads is a value the author believes is checked: `counts` misspelled as `count` was emitted, and the kernel accepted
# the claim without the counts. rust/custodes-cert/src/spec.rs (check_data) has the same lists in Rust;
# tests/test_data_keys.py compares the two.
_KEYS: dict[str, tuple[str, str]] = {
    "Q.unique_solve": ("A B x b", ""),
    "Q.inverse": ("A B", ""),
    "Q.det": ("A L U d", "swaps"),
    "Q.posdef": ("A L dv", ""),
    "Q.nullity": ("A N P Q R k r", ""),
    "Q.singular": ("A x", ""),
    "QI.unitary": ("A", ""),
    "QI.posdef": ("A L dv", ""),
    "QI.spin": ("M L", ""),
    "Fin.monoid": ("T e", ""),
    "Q.lp_optimal": ("A b c x y v", ""),
    "Q.lp_infeasible": ("A b y", ""),
    "Q.lp_unbounded": ("A b c x r", ""),
    "Q.lp_iis": ("A b rows farkas points", ""),
    "Q.game_pure_nash": ("s u p", ""),
    "Q.game_no_pure_nash": ("s u", ""),
    "Q.game_mixed_nash": ("s u sigma", ""),
    "Q.game_eps_nash": ("s u sigma eps", ""),
    "Q.game_dominated": ("s u i a mu", ""),
    "Q.game_undominated": ("s u i a beta", ""),
    "Q.game_pareto_efficient": ("s u p", ""),
    "Q.game_pareto_dominated": ("s u p q", ""),
    "Q.game_correlated": ("s u pi", ""),
    "Q.game_not_correlated": ("s u pi", ""),
    "Q.game_zero_sum_value": ("s u sigma v", ""),
    "Q.game_interval_accept": ("s lo hi p", ""),
    "Q.game_interval_reject": ("s lo hi p", ""),
    "Q.game_interval_abstain": ("s lo hi p u_yes u_no", ""),
    "Q.game_ess": ("A x B L dv", ""),
    "Q.game_not_ess": ("A x y", ""),
    "Q.game_potential": ("s u pot p", ""),
    "Q.game_no_potential": ("s u p i a j b", ""),
    "Q.coop_core_member": ("n v x", ""),
    "Q.coop_core_empty": ("n v lambda", ""),
    "Q.mod_conditional": ("n x tau stratum L U verdict", ""),
    "Q.mod_contrast": ("n x tau strata L1 U1 L2 U2 verdict", ""),
    "Q.vote_condorcet_winner": ("n ballots x", "counts"),
    "Q.vote_no_condorcet": ("n ballots defeaters", "counts"),
    "Q.vote_plurality": ("n ballots winners", "counts"),
    "Q.vote_copeland": ("n ballots winners", "counts"),
    "Q.vote_borda": ("n ballots winners", "counts scores"),
    "Q.vote_manipulable": ("n ballots rule tiebreak voter misreport", "counts dictator"),
    "Q.vote_not_manipulable": ("n ballots rule tiebreak voter", "counts dictator"),
    "Q.marg_upper": ("vars scopes tables c u y p_star", ""),
    "Q.marg_lower": ("vars scopes tables c l y p_star", ""),
    "Q.marg_verdict": ("vars scopes tables c tau L U y_lower p_lower y_upper p_upper verdict", ""),
    "Q.marg_nonidentified": ("vars scopes tables c p p_prime", ""),
    "Q.marg_no_joint": ("vars scopes tables y", ""),
    "B.sat_unsat": ("nvars cnf lrat", ""),
    "B.arrow_base": ("voters alts iia_mode lrat", ""),
    "Q.img_stack": ("n d0 kind e_source e L kernel U M t dominant scope verdict", ""),
    "Q.img_grid": ("W H x0 x1 y0 y1 lw lh fx fy", ""),
}
DATA_KEYS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    s: (tuple(req.split()), tuple(opt.split())) for s, (req, opt) in _KEYS.items()}


def check_data_keys(spec_id: str, data: object) -> None:
    """Refuse `data` unless it is an object with every required key of the spec and no key the spec does not know. A
    spec without an entry in DATA_KEYS is refused too: a new spec cannot leave its keys unchecked."""
    if spec_id not in DATA_KEYS:
        raise SchemaError(f"no data keys listed for {spec_id}: add it to specs.DATA_KEYS")
    if not is_obj(data):
        raise SchemaError(f"the data of {spec_id} is not an object")
    req, opt = DATA_KEYS[spec_id]
    unknown = sorted(str(k) for k in data if k not in req and k not in opt)
    missing = [k for k in req if k not in data]
    if unknown or missing:
        what = [f"unknown data key {k!r}" for k in unknown] + [f"missing data key {k!r}" for k in missing]
        raise SchemaError(f"{spec_id}: {', '.join(what)}; the data keys must be exactly {', '.join(req)}"
                          + (f" (optional: {', '.join(opt)})" if opt else ""))


# ---------- spec definitions ----------
class Spec:
    """What the registry exposes: the spec's identity and the whole rendering step."""
    spec_id: str
    field: str
    band = None   # optional: callable(d, width) -> body text, for banded proofs
    check: str
    sound: str
    statement: str  # may use {k}, {r}, {n}

    def render(self, data: Data, band_rows: int | None, engine: str) -> str:
        """Decode `data` and return the Lean body for `engine` ("auto", "intlist" or "matrix")."""
        raise NotImplementedError


D = TypeVar("D", bound=Mapping[str, object])


class TypedSpec(Spec, Generic[D]):
    """A spec whose decoded data has the type D. `intlist` and `banded` return None where the spec
    has no such engine."""

    def decode(self, data: Data) -> D:
        raise NotImplementedError

    def lean_defs(self, d: D) -> list[str]:
        raise NotImplementedError

    def intlist(self, d: D) -> str | None:
        return None

    def banded(self, d: D, width: int) -> str | None:
        return None

    def body(self, d: D) -> str:
        fmt = {k: v for k, v in d.items() if isinstance(v, int)}
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\ntheorem cert : {self.check} = true := by decide +kernel\n\n"
                f"theorem result : {self.statement.format(**fmt)} :=\n  {self.sound} cert\n")

    def render(self, data: Data, band_rows: int | None, engine: str) -> str:
        # engine: "intlist" (O(n³) work on List ℤ; default where available), "matrix" (decide on Matrix),
        # with optional row bands. The data and the `result` statement are the same for every engine.
        check_data_keys(self.spec_id, data)
        d = self.decode(data)
        body = self.intlist(d) if engine in ("auto", "intlist") else None
        if body is None and band_rows:
            body = self.banded(d, band_rows)
        if body is None:
            body = self.body(d)
        return body


def band_proof(left: str, right: str, target: str, rows: int, width: int) -> str:
    """Band theorems for `mulRows left right target lo hi`, chained into `bands : … 0 rows`."""
    width = max(1, width)
    cuts = list(range(0, rows, width)) + [rows]
    lines: list[str] = []
    for k in range(len(cuts) - 1):
        lines.append(f"theorem band{k} : mulRows {left} {right} {target} {cuts[k]} {cuts[k+1]} = true := by\n"
                     f"  decide +kernel")
    term = f"band{len(cuts) - 2}"
    for k in range(len(cuts) - 3, -1, -1):
        term = f"mulRows_trans band{k} ({term})"
    lines.append(f"theorem bands : mulRows {left} {right} {target} 0 {rows} = true :=\n  {term}")
    return "\n\n".join(lines)


# ---------- integer-list engine ----------
def clear_den(M: Sequence[Sequence[F]]) -> tuple[list[list[int]], int]:
    """Rational matrix → (integer rows, common positive denominator)."""
    from math import lcm
    d = 1
    for r in M:
        for x in r:
            d = lcm(d, x.denominator)
    return [[int(x * d) for x in r] for r in M], d


def zlit(v: int) -> str:
    return f"(.ofNat {v})" if v >= 0 else f"(.negSucc {-v - 1})"


def zrows(name: str, rows: Sequence[Sequence[int]]) -> list[str]:
    out = [f"def {name}_{i} : List ℤ := [" + ", ".join(zlit(v) for v in r) + "]" for i, r in enumerate(rows)]
    out.append(f"def {name} : List (List ℤ) := [" + ", ".join(f"{name}_{i}" for i in range(len(rows))) + "]")
    return out


def rows_mul(n: int, X: str, Yt: str, k: int) -> list[str]:
    """Row-split proof of `mulL (scaleL 1 X) Yt = scaleL k (idL n)`: one kernel check per row."""
    out = [f"theorem row_{i} : rowMul {Yt} 1 ({k}) {X}_{i} (idRow {n} {i}) = true := by decide +kernel"
           for i in range(n)]
    chain = "".join(f"(.cons row_{i} " for i in range(n)) + ".nil" + ")" * n
    out.append(f"theorem rows : RowsMul {Yt} 1 ({k}) {X} (idL {n}) := {chain}")
    return out


def _enc_mat(M: Sequence[Sequence[F]]) -> list[list[str]]:
    return [[enc_q(v) for v in r] for r in M]


def _sq(data: Data, key: str, dec: Callable[[object], T], n: int | None = None) -> list[list[T]]:
    M = dec_mat(data.get(key), dec, n, n)
    n = len(M)
    if any(len(r) != n for r in M):
        raise SchemaError(f"{key} must be square")
    return M


class QUniqueSolveD(TypedDict):
    A: QMat
    B: QMat
    x: list[F]
    b: list[F]
    n: int
    m: int


class QUniqueSolve(TypedSpec[QUniqueSolveD]):
    spec_id, field = "Q.unique_solve", "Q"
    check = "checkUniqueSol A B x b"
    sound = "checkUniqueSol_sound"
    statement = "A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x"

    def decode(self, data: Data) -> QUniqueSolveD:
        A = dec_mat(data.get("A"), dec_q)
        n, m = len(A), len(A[0]) if A else 0
        return {"A": A, "B": dec_mat(data.get("B"), dec_q, m, n), "x": dec_vec(data.get("x"), dec_q, m),
                "b": dec_vec(data.get("b"), dec_q, n), "n": n, "m": m}

    def lean_defs(self, d: QUniqueSolveD) -> list[str]:
        n, m = d["n"], d["m"]
        return [f"def A : {mtype(n, m, 'ℚ')} := {lmat(d['A'], lq, m)}",
                f"def B : {mtype(m, n, 'ℚ')} := {lmat(d['B'], lq, n)}",
                f"def x : Fin {m} → ℚ := {lvec(d['x'], lq)}",
                f"def b : Fin {n} → ℚ := {lvec(d['b'], lq)}"]

    def intlist(self, d: QUniqueSolveD) -> str:
        n, m = d["n"], d["m"]
        if n != m:
            return self.body(d)          # the integer path covers square systems
        Az, dA = clear_den(d["A"])
        Bt = [list(c) for c in zip(*d["B"])] if n else []
        Bz, dB = clear_den(Bt)
        (xz,), dx = clear_den([d["x"]])
        (bz,), db = clear_den([d["b"]])
        lines = zrows("Az", Az) + zrows("Bt", Bz)
        lines += [f"def xz : List ℤ := [" + ", ".join(zlit(v) for v in xz) + "]",
                  f"def bz : List ℤ := [" + ", ".join(zlit(v) for v in bz) + "]",
                  f"def A : Matrix (Fin {n}) (Fin {n}) ℚ := ratMat Az {dA}",
                  f"def x : Fin {n} → ℚ := ratVec xz {dx}",
                  f"def b : Fin {n} → ℚ := ratVec bz {db}",
                  f"theorem rest : checkInvRest {n} Az Bt {dA} {dB} = true := by decide +kernel",
                  f"theorem tail : checkSolTail {n} Az xz bz {dA} {dx} {db} = true := by decide +kernel"]
        lines += rows_mul(n, "Az", "Bt", dA * dB)
        lines += [f"theorem result : {self.statement} :=\n"
                  f"  uniqueSol_of_intZ (checkSolZ_of (checkInvZ_of_rows rest rows) tail)"]
        return "\n\n".join(lines) + "\n"

    def banded(self, d: QUniqueSolveD, width: int) -> str:
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('B', 'A', '1', d['m'], width)}\n\n"
                f"theorem sol : checkSol A x b = true := by decide +kernel\n\n"
                f"theorem result : {self.statement} :=\n  uniqueSol_of_bands (le_refl _) bands sol\n")

    @staticmethod
    def produce(A: QMat, b: list[F]) -> Produced:
        B = exact.inverse(exact.QR, A)
        x = [sum((B[i][j] * b[j] for j in range(len(b))), F(0)) for i in range(len(B))]
        return {"A": [[enc_q(v) for v in r] for r in A], "B": [[enc_q(v) for v in r] for r in B],
                "x": [enc_q(v) for v in x], "b": [enc_q(v) for v in b]}


class QInverseD(TypedDict):
    A: QMat
    B: QMat
    n: int


class QInverse(TypedSpec[QInverseD]):
    spec_id, field = "Q.inverse", "Q"
    check = "checkInv A B"
    sound = "checkInv_sound"
    statement = "A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det"

    def decode(self, data: Data) -> QInverseD:
        A = _sq(data, "A", dec_q)
        return {"A": A, "B": _sq(data, "B", dec_q, len(A)), "n": len(A)}

    def lean_defs(self, d: QInverseD) -> list[str]:
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def B : {mtype(n, n, 'ℚ')} := {lmat(d['B'], lq, n)}"]

    def intlist(self, d: QInverseD) -> str:
        n = d["n"]
        Az, dA = clear_den(d["A"])
        Bt = [list(c) for c in zip(*d["B"])] if n else []
        Bz, dB = clear_den(Bt)
        lines = zrows("Az", Az) + zrows("Bt", Bz)
        lines += [f"def A : Matrix (Fin {n}) (Fin {n}) ℚ := ratMat Az {dA}",
                  f"def B : Matrix (Fin {n}) (Fin {n}) ℚ := (ratMat Bt {dB} : Matrix (Fin {n}) (Fin {n}) ℚ)ᵀ",
                  f"theorem rest : checkInvRest {n} Az Bt {dA} {dB} = true := by decide +kernel"]
        lines += rows_mul(n, "Az", "Bt", dA * dB)
        lines += [f"theorem result : {self.statement} :=\n  inv_of_intZ (checkInvZ_of_rows rest rows)"]
        return "\n\n".join(lines) + "\n"

    def banded(self, d: QInverseD, width: int) -> str:
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('A', 'B', '1', d['n'], width)}\n\n"
                f"theorem result : {self.statement} :=\n  inv_of_bands (le_refl _) bands\n")

    @staticmethod
    def produce(A: QMat) -> Produced:
        B = exact.inverse(exact.QR, A)
        return {"A": [[enc_q(v) for v in r] for r in A], "B": [[enc_q(v) for v in r] for r in B]}


def _int_pair(p: object) -> TypeGuard[list[int]]:
    return is_list(p) and len(p) == 2 and all(type(x) is int for x in p)


def _swaps(data: Data, n: int) -> list[tuple[int, int]]:
    """Optional row swaps of a pivoted LU: a nonempty list of [i, j] with 0 ≤ i < j < n. Absent means
    none; an empty list is non-canonical and refused."""
    if "swaps" not in data:
        return []
    sw = data["swaps"]
    if not is_list(sw) or not sw:
        raise SchemaError("swaps must be a nonempty list (omit the key for no swaps)")
    out: list[tuple[int, int]] = []
    for p in sw:
        if not _int_pair(p) or not 0 <= p[0] < p[1] < n:
            raise SchemaError(f"bad swap {p!r}: need [i, j] with 0 <= i < j < n")
        out.append((p[0], p[1]))
    return out


class QDetD(TypedDict):
    A: QMat
    L: QMat
    U: QMat
    d: F
    n: int
    swaps: list[tuple[int, int]]


class QDet(TypedSpec[QDetD]):
    spec_id, field = "Q.det", "Q"
    check = "checkLU A L U d"
    sound = "checkLU_sound"
    statement = "A.det = d"

    def decode(self, data: Data) -> QDetD:
        A = _sq(data, "A", dec_q)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_q, n), "U": _sq(data, "U", dec_q, n),
                "d": dec_q(data.get("d")), "n": n, "swaps": _swaps(data, n)}

    def lean_defs(self, d: QDetD) -> list[str]:
        if d["swaps"]:
            raise SchemaError("a pivoted Q.det certificate (swaps) needs the intlist engine")
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def L : {mtype(n, n, 'ℚ')} := {lmat(d['L'], lq, n)}",
                f"def U : {mtype(n, n, 'ℚ')} := {lmat(d['U'], lq, n)}",
                f"def d : ℚ := {lq(d['d'])}"]

    def intlist(self, d: QDetD) -> str:
        """Elimination certificate M A = U with M = L⁻¹, rows over their own denominators."""
        from math import lcm
        n = d["n"]
        L, U = d["L"], d["U"]
        # M = L⁻¹ by forward substitution (L unit lower); exact
        M = [[F(0)] * n for _ in range(n)]
        for i in range(n):
            M[i][i] = F(1)
            for j in range(i):
                M[i][j] = -sum((L[i][k] * M[k][j] for k in range(j, i)), F(0))
        def rowclear(R: QMat) -> tuple[list[list[int]], list[int]]:
            rows: list[list[int]] = []
            ds: list[int] = []
            for r in R:
                dr = 1
                for x in r:
                    dr = lcm(dr, x.denominator)
                rows.append([int(x * dr) for x in r]); ds.append(dr)
            return rows, ds
        Mz, mu = rowclear(M)
        Uz, nu = rowclear(U)
        At = [list(c) for c in zip(*d["A"])] if n else []
        Atz, dA = clear_den(At)
        dz, dd = d["d"].numerator, d["d"].denominator
        sw = d["swaps"]
        if sw:
            return self._intlist_piv(d, n, Atz, dA, Mz, mu, Uz, nu, dz, dd, sw) + self._lshape(d)
        lines = zrows("At", Atz) + zrows("Mz", Mz) + zrows("Uz", Uz)
        lines += [f"def mu : List ℕ := {mu}".replace("'", ""), f"def nu : List ℕ := {nu}".replace("'", ""),
                  f"def A : Matrix (Fin {n}) (Fin {n}) ℚ := (ratMat At {dA} : Matrix (Fin {n}) (Fin {n}) ℚ)ᵀ",
                  f"def d : ℚ := ({dz} : ℤ) / ({dd} : ℕ)",
                  f"theorem rest : checkDetElimRest {n} At Mz Uz {dA} mu nu ({dz}) {dd} = true := by decide +kernel"]
        # one kernel check per row of M·Aᵀ = U, so the kernel cache holds one row at a time
        lines += [f"theorem row_{i} : rowEq At {dA} Mz_{i} {mu[i]} {nu[i]} Uz_{i} = true := by decide +kernel"
                  for i in range(n)]
        chain = "".join(f"(.cons row_{i} " for i in range(n)) + ".nil" + ")" * n
        lines += [f"theorem rows : RowsOK At {dA} Mz mu nu Uz := {chain}",
                  f"theorem result : {self.statement} :=\n  det_of_elimRows rest rows"]
        return "\n\n".join(lines) + "\n" + self._lshape(d)

    def _lshape(self, d: QDetD) -> str:
        """The stated witness L and U read by the kernel (v0.1.9 step 0 integration, D3): `shapeLU L U dU` checks
        that L is unit lower triangular (its diagonal included) and U upper triangular. The elimination rows check
        M (P A) = U with M = L⁻¹ computed exactly from L's strictly lower part, which assumes a unit diagonal; with
        that assumption now checked, M (P A) = U is L U = P A for the stated L. dU is prod U_ii, so the product
        clause of shapeLU holds by construction; the claim d is tied to U by checkDetElimRest, as before."""
        n = d["n"]
        prod_u = F(1)
        for i in range(n):
            prod_u *= d["U"][i][i]
        return "\n\n".join([f"def L : {mtype(n, n, 'ℚ')} := {lmat(d['L'], lq, n)}",
                            f"def U : {mtype(n, n, 'ℚ')} := {lmat(d['U'], lq, n)}",
                            f"def dU : ℚ := {lq(prod_u)}",
                            "theorem lshape : shapeLU L U dU = true := by decide +kernel"]) + "\n"

    def _intlist_piv(self, d: QDetD, n: int, Atz: list[list[int]], dA: int, Mz: list[list[int]], mu: list[int],
                     Uz: list[list[int]], nu: list[int], dz: int, dd: int, sw: list[tuple[int, int]]) -> str:
        """P A = L U: the kernel rebuilds the row order from the swaps, checks AtP against At, and runs
        the row-split elimination check on AtP against the numerator (-1)^k dz."""
        pi = list(range(n))
        for i, j in sw:
            pi[i], pi[j] = pi[j], pi[i]
        AtP = [[c[k] for k in pi] for c in Atz]
        lines = zrows("At", Atz) + zrows("AtP", AtP) + zrows("Mz", Mz) + zrows("Uz", Uz)
        swl = "[" + ", ".join(f"({i}, {j})" for i, j in sw) + "]"
        lines += [f"def mu : List ℕ := {mu}".replace("'", ""), f"def nu : List ℕ := {nu}".replace("'", ""),
                  f"def sw : List (ℕ × ℕ) := {swl}",
                  f"def pi : List ℕ := {pi}",
                  f"def A : Matrix (Fin {n}) (Fin {n}) ℚ := (ratMat At {dA} : Matrix (Fin {n}) (Fin {n}) ℚ)ᵀ",
                  f"def d : ℚ := ({dz} : ℤ) / ({dd} : ℕ)",
                  f"theorem piok : checkPiOK {n} sw pi = true := by decide +kernel"]
        # the permuted rows, one kernel check per row (as for the elimination rows)
        lines += [f"theorem prow_{j} : rowPerm pi At_{j} AtP_{j} = true := by decide +kernel" for j in range(n)]
        pchain = "".join(f"(.cons prow_{j} " for j in range(n)) + ".nil" + ")" * n
        lines += [f"theorem prows : PermRows pi At AtP := {pchain}",
                  f"theorem piv : checkDetPiv {n} At AtP sw = true := checkDetPiv_of_rows piok prows",
                  f"theorem rest : checkDetElimRest {n} AtP Mz Uz {dA} mu nu ((-1) ^ nSwap sw * ({dz})) {dd} = true"
                  f" := by decide +kernel"]
        lines += [f"theorem row_{i} : rowEq AtP {dA} Mz_{i} {mu[i]} {nu[i]} Uz_{i} = true := by decide +kernel"
                  for i in range(n)]
        chain = "".join(f"(.cons row_{i} " for i in range(n)) + ".nil" + ")" * n
        lines += [f"theorem rows : RowsOK AtP {dA} Mz mu nu Uz := {chain}",
                  f"theorem result : {self.statement} :=\n  det_of_elimPiv piv rest rows"]
        return "\n\n".join(lines) + "\n"

    def banded(self, d: QDetD, width: int) -> str:
        if d["swaps"]:
            raise SchemaError("a pivoted Q.det certificate (swaps) needs the intlist engine")
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('L', 'U', 'A', d['n'], width)}\n\n"
                f"theorem shape : shapeLU L U d = true := by decide +kernel\n\n"
                f"theorem result : {self.statement} :=\n  det_of_bands (le_refl _) bands shape\n")

    @staticmethod
    def produce(A: QMat) -> Produced:
        sw, L, U, d = exact.plu(exact.QR, A)
        e = _enc_mat
        out: Produced = {"A": e(A), "L": e(L), "U": e(U), "d": enc_q(d)}
        if sw:
            out["swaps"] = [[i, j] for i, j in sw]
        return out


class QPosDefD(TypedDict):
    A: QMat
    L: QMat
    dv: list[F]
    n: int


class QPosDef(TypedSpec[QPosDefD]):
    spec_id, field = "Q.posdef", "Q"
    check = "checkLDL_Q A L dv"
    sound = "posDef_R"
    statement = "(A.map (Rat.cast : ℚ → ℝ)).PosDef"

    def decode(self, data: Data) -> QPosDefD:
        A = _sq(data, "A", dec_q)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_q, n), "dv": dec_vec(data.get("dv"), dec_q, n), "n": n}

    def lean_defs(self, d: QPosDefD) -> list[str]:
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def L : {mtype(n, n, 'ℚ')} := {lmat(d['L'], lq, n)}",
                f"def dv : Fin {n} → ℚ := {lvec(d['dv'], lq)}"]

    @staticmethod
    def produce(A: QMat) -> Produced:
        L, dv = exact.ldl(exact.QR, A)
        return {"A": [[enc_q(v) for v in r] for r in A], "L": [[enc_q(v) for v in r] for r in L],
                "dv": [enc_q(v) for v in dv]}


class QNullityD(TypedDict):
    A: QMat
    N: QMat
    P: QMat
    Qm: QMat
    R: QMat
    n: int
    k: int
    r: int


class QNullity(TypedSpec[QNullityD]):
    spec_id, field = "Q.nullity", "Q"
    check = "checkNullity A N P Qm R"
    sound = "checkNullity_sound"
    statement = ("Module.finrank ℚ (LinearMap.ker (toLin' A)) = {k} ∧ "
                 "Module.finrank ℚ (LinearMap.range (toLin' A)) = {r}")

    def decode(self, data: Data) -> QNullityD:
        A = _sq(data, "A", dec_q)
        n = len(A)
        k, r = data.get("k"), data.get("r")
        if not (isinstance(k, int) and isinstance(r, int) and k >= 0 and r >= 0):
            raise SchemaError("k, r must be non-negative integers")
        return {"A": A, "N": dec_mat(data.get("N"), dec_q, n, k), "P": dec_mat(data.get("P"), dec_q, k, n),
                "Qm": dec_mat(data.get("Q"), dec_q, n, r), "R": dec_mat(data.get("R"), dec_q, r, n),
                "n": n, "k": k, "r": r}

    def lean_defs(self, d: QNullityD) -> list[str]:
        n, k, r = d["n"], d["k"], d["r"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def N : {mtype(n, k, 'ℚ')} := {lmat(d['N'], lq, k)}",
                f"def P : {mtype(k, n, 'ℚ')} := {lmat(d['P'], lq, n)}",
                f"def Qm : {mtype(n, r, 'ℚ')} := {lmat(d['Qm'], lq, r)}",
                f"def R : {mtype(r, n, 'ℚ')} := {lmat(d['R'], lq, n)}"]

    @staticmethod
    def produce(A: QMat) -> Produced:
        N, P, Q, R, k, r = exact.nullity_witness(A)
        e = _enc_mat
        return {"A": e(A), "N": e(N), "P": e(P), "Q": e(Q), "R": e(R), "k": k, "r": r}


class QIUnitaryD(TypedDict):
    A: GMat
    n: int


class QIUnitary(TypedSpec[QIUnitaryD]):
    spec_id, field = "QI.unitary", "QI"
    check = "checkUnitary A"
    sound = "unitary_C"
    statement = "toCM A ∈ unitaryGroup (Fin {n}) ℂ"

    def decode(self, data: Data) -> QIUnitaryD:
        A = _sq(data, "A", dec_qi)
        return {"A": A, "n": len(A)}

    def lean_defs(self, d: QIUnitaryD) -> list[str]:
        n = d["n"]
        return [f"def A : {mtype(n, n, 'QI')} := {lmat(d['A'], lqi, n)}"]

    @staticmethod
    def produce(A: GMat) -> Produced:
        return {"A": [[enc_qi(v) for v in r] for r in A]}


class QIPosDefD(TypedDict):
    A: GMat
    L: GMat
    dv: list[GI]
    n: int


class QIPosDef(TypedSpec[QIPosDefD]):
    spec_id, field = "QI.posdef", "QI"
    check = "checkLDL_QI A L dv"
    sound = "posDef_C"
    statement = "(toCM A).PosDef"

    def decode(self, data: Data) -> QIPosDefD:
        A = _sq(data, "A", dec_qi)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_qi, n), "dv": dec_vec(data.get("dv"), dec_qi, n), "n": n}

    def lean_defs(self, d: QIPosDefD) -> list[str]:
        n = d["n"]
        return [f"def A : {mtype(n, n, 'QI')} := {lmat(d['A'], lqi, n)}",
                f"def L : {mtype(n, n, 'QI')} := {lmat(d['L'], lqi, n)}",
                f"def dv : Fin {n} → QI := {lvec(d['dv'], lqi)}"]

    @staticmethod
    def produce(A: GMat) -> Produced:
        L, dv = exact.ldl(exact.GR, A)
        return {"A": [[enc_qi(v) for v in r] for r in A], "L": [[enc_qi(v) for v in r] for r in L],
                "dv": [enc_qi(v) for v in dv]}


class QISpinD(TypedDict):
    M: GMat
    Λ: QMat


class QISpin(TypedSpec[QISpinD]):
    spec_id, field = "QI.spin", "QI"
    check = "Custodes.Lorentz.checkSpin M Λ"
    sound = "Custodes.Lorentz.checkSpin_sound"
    statement = ("M.det = 1 ∧ (∀ x, M * Custodes.Lorentz.herm x * Mᴴ = "
                 "Custodes.Lorentz.herm (Custodes.Lorentz.toQI Λ *ᵥ x)) ∧ "
                 "(Custodes.Lorentz.toR Λ)ᵀ * Custodes.Lorentz.ηR * Custodes.Lorentz.toR Λ = "
                 "Custodes.Lorentz.ηR ∧ 0 < Custodes.Lorentz.toR Λ 0 0 ∧ (Custodes.Lorentz.toR Λ).det = 1")

    def decode(self, data: Data) -> QISpinD:
        return {"M": _sq(data, "M", dec_qi, 2), "Λ": _sq(data, "L", dec_q, 4)}

    def lean_defs(self, d: QISpinD) -> list[str]:
        return [f"def M : {mtype(2, 2, 'QI')} := {lmat(d['M'], lqi, 2)}",
                f"def Λ : {mtype(4, 4, 'ℚ')} := {lmat(d['Λ'], lq, 4)}"]

    @staticmethod
    def produce(M: GMat) -> Produced:
        Lam = exact.lorentz_of(M)
        return {"M": [[enc_qi(v) for v in r] for r in M], "L": [[enc_q(v) for v in r] for r in Lam]}


class FinMonoidD(TypedDict):
    T: list[list[int]]
    e: int
    n: int


def _table_row(row: object, n: int) -> TypeGuard[list[int]]:
    return is_list(row) and len(row) == n and all(isinstance(v, int) and 0 <= v < n for v in row)


class FinMonoid(TypedSpec[FinMonoidD]):
    spec_id, field = "Fin.monoid", "Fin"
    check = "Custodes.Finite.checkMonoid T e"
    sound = "Custodes.Finite.checkMonoid_sound"
    statement = "(∀ a b c, T (T a b) c = T a (T b c)) ∧ ∀ a, T e a = a ∧ T a e = a"

    def decode(self, data: Data) -> FinMonoidD:
        T = data.get("T")
        if not is_list(T) or not T:
            raise SchemaError("T must be a non-empty table")
        n = len(T)
        table: list[list[int]] = []
        for row in T:
            if not _table_row(row, n):
                raise SchemaError("T must be an n×n table of integers in [0, n)")
            table.append(row)
        e = data.get("e")
        if not (isinstance(e, int) and 0 <= e < n):
            raise SchemaError("e out of range")
        return {"T": table, "e": e, "n": n}

    def lean_defs(self, d: FinMonoidD) -> list[str]:
        n = d["n"]
        rows = ", ".join("[" + ", ".join(str(v) for v in r) + "]" for r in d["T"])
        return [*as_written("T", f"Fin {n} → Fin {n} → Fin {n}", "List (List ℕ)", f"[{rows}]",
                            "Custodes.Finite.cayleyOK", "Custodes.Finite.cayleyOf", str(n)),
                f"def e : Fin {n} := {lidx(d['e'])}"]

    @staticmethod
    def produce(T: list[list[int]], e: int) -> Produced:
        return {"T": T, "e": e}


class QSingularD(TypedDict):
    A: QMat
    x: list[F]
    n: int


class QSingular(TypedSpec[QSingularD]):
    """A square ℚ matrix is singular: a nonzero kernel vector x with A x = 0, hence det A = 0."""
    spec_id, field = "Q.singular", "Q"
    check = "checkKernel A x"
    sound = "checkKernel_sound"
    statement = "x ≠ 0 ∧ A *ᵥ x = 0 ∧ A.det = 0"

    def decode(self, data: Data) -> QSingularD:
        A = _sq(data, "A", dec_q)
        return {"A": A, "x": dec_vec(data.get("x"), dec_q, len(A)), "n": len(A)}

    def lean_defs(self, d: QSingularD) -> list[str]:
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def x : Fin {n} → ℚ := {lvec(d['x'], lq)}"]

    def intlist(self, d: QSingularD) -> str:
        n = d["n"]
        Az, dA = clear_den(d["A"])
        (xz,), dx = clear_den([d["x"]])
        lines = zrows("Az", Az)
        lines += [f"def xz : List ℤ := [" + ", ".join(zlit(v) for v in xz) + "]",
                  f"def A : Matrix (Fin {n}) (Fin {n}) ℚ := ratMat Az {dA}",
                  f"def x : Fin {n} → ℚ := ratVec xz {dx}",
                  f"theorem cert : checkKerZ {n} Az xz {dA} {dx} = true := by decide +kernel",
                  f"theorem result : {self.statement} :=\n  singular_of_intZ cert"]
        return "\n\n".join(lines) + "\n"

    @staticmethod
    def produce(A: QMat) -> Produced:
        x = exact.kernel_vector(A)
        if x is None:
            raise ValueError("matrix is nonsingular: no kernel vector")
        e = _enc_mat
        return {"A": e(A), "x": [enc_q(v) for v in x]}


# ---------- F1: linear programming (maximize c.x subject to A x <= b, x >= 0) ----------
LP = "Custodes.LP."
_FEAS = LP + "Feasible (" + LP + "rm A) (" + LP + "rv b) x'"


def _lp_core(data: Data, with_c: bool) -> tuple[QMat, list[F], list[F], int, int]:
    """A (m x n, m, n >= 1), b (m) and, when asked, c (n)."""
    A = dec_mat(data.get("A"), dec_q)
    m = len(A)
    n = len(A[0]) if A else 0
    if m == 0 or n == 0:
        raise SchemaError("A must have at least one row and one column")
    b = dec_vec(data.get("b"), dec_q, m)
    c = dec_vec(data.get("c"), dec_q, n) if with_c else []
    return A, b, c, m, n


def _lp_defs(A: QMat, m: int, n: int, vecs: Sequence[tuple[str, int, list[F]]]) -> list[str]:
    out = [f"def A : {mtype(m, n, 'ℚ')} := {lmat(A, lq, n)}"]
    out += [f"def {k} : Fin {ln} → ℚ := {lvec(v, lq)}" for k, ln, v in vecs]
    return out


def _lp_solved(A: QMat, b: list[F], c: list[F], want: str) -> lp.Result:
    res = lp.solve(A, b, c)
    if res[0] != want:
        raise SchemaError(f"the program is {res[0]}, not {want}")
    return res


class QLpOptimalD(TypedDict):
    A: QMat
    b: list[F]
    c: list[F]
    x: list[F]
    y: list[F]
    v: F
    m: int
    n: int


class QLpOptimal(TypedSpec[QLpOptimalD]):
    """v is the maximum of c.x over real x >= 0 with A x <= b: x attains it, the dual y bounds it."""
    spec_id, field = "Q.lp_optimal", "Q"
    check = LP + "checkOptimal A b c x y v"
    sound = LP + "optimal_sound"
    statement = (f"(∃ x' : Fin {{n}} → ℝ, {_FEAS} ∧ {LP}rv c ⬝ᵥ x' = (v : ℝ)) ∧ "
                 f"∀ x' : Fin {{n}} → ℝ, {_FEAS} → {LP}rv c ⬝ᵥ x' ≤ (v : ℝ)")

    def decode(self, data: Data) -> QLpOptimalD:
        A, b, c, m, n = _lp_core(data, True)
        return {"A": A, "b": b, "c": c, "x": dec_vec(data.get("x"), dec_q, n),
                "y": dec_vec(data.get("y"), dec_q, m), "v": dec_q(data.get("v")), "m": m, "n": n}

    def lean_defs(self, d: QLpOptimalD) -> list[str]:
        m, n = d["m"], d["n"]
        return _lp_defs(d["A"], m, n, [("b", m, d["b"]), ("c", n, d["c"]), ("x", n, d["x"]), ("y", m, d["y"])]) + \
            [f"def v : ℚ := {lq(d['v'])}"]

    @staticmethod
    def produce(A: QMat, b: list[F], c: list[F]) -> Produced:
        res = _lp_solved(A, b, c, "optimal")
        assert res[0] == "optimal"
        _, x, y, v = res
        return {"A": _enc_mat(A), "b": [enc_q(t) for t in b], "c": [enc_q(t) for t in c],
                "x": [enc_q(t) for t in x], "y": [enc_q(t) for t in y], "v": enc_q(v)}


class QLpInfeasibleD(TypedDict):
    A: QMat
    b: list[F]
    y: list[F]
    m: int
    n: int


class QLpInfeasible(TypedSpec[QLpInfeasibleD]):
    """No real x >= 0 satisfies A x <= b; y is the Farkas witness. An impossibility certificate."""
    spec_id, field = "Q.lp_infeasible", "Q"
    check = LP + "checkInfeasible A b y"
    sound = LP + "infeasible_sound"
    statement = f"¬ ∃ x' : Fin {{n}} → ℝ, {_FEAS}"

    def decode(self, data: Data) -> QLpInfeasibleD:
        A, b, _, m, n = _lp_core(data, False)
        return {"A": A, "b": b, "y": dec_vec(data.get("y"), dec_q, m), "m": m, "n": n}

    def lean_defs(self, d: QLpInfeasibleD) -> list[str]:
        m, n = d["m"], d["n"]
        return _lp_defs(d["A"], m, n, [("b", m, d["b"]), ("y", m, d["y"])])

    @staticmethod
    def produce(A: QMat, b: list[F]) -> Produced:
        res = _lp_solved(A, b, [F(0)] * len(A[0]), "infeasible")
        assert res[0] == "infeasible"
        return {"A": _enc_mat(A), "b": [enc_q(t) for t in b], "y": [enc_q(t) for t in res[1]]}


class QLpUnboundedD(TypedDict):
    A: QMat
    b: list[F]
    c: list[F]
    x: list[F]
    r: list[F]
    m: int
    n: int


class QLpUnbounded(TypedSpec[QLpUnboundedD]):
    """c.x exceeds every real bound on {x >= 0 : A x <= b}: a feasible x and an improving ray r."""
    spec_id, field = "Q.lp_unbounded", "Q"
    check = LP + "checkUnbounded A b c x r"
    sound = LP + "unbounded_sound"
    statement = f"∀ M : ℝ, ∃ x' : Fin {{n}} → ℝ, {_FEAS} ∧ M < {LP}rv c ⬝ᵥ x'"

    def decode(self, data: Data) -> QLpUnboundedD:
        A, b, c, m, n = _lp_core(data, True)
        return {"A": A, "b": b, "c": c, "x": dec_vec(data.get("x"), dec_q, n),
                "r": dec_vec(data.get("r"), dec_q, n), "m": m, "n": n}

    def lean_defs(self, d: QLpUnboundedD) -> list[str]:
        m, n = d["m"], d["n"]
        return _lp_defs(d["A"], m, n, [("b", m, d["b"]), ("c", n, d["c"]), ("x", n, d["x"]), ("r", n, d["r"])])

    @staticmethod
    def produce(A: QMat, b: list[F], c: list[F]) -> Produced:
        res = _lp_solved(A, b, c, "unbounded")
        assert res[0] == "unbounded"
        _, x, r = res
        return {"A": _enc_mat(A), "b": [enc_q(t) for t in b], "c": [enc_q(t) for t in c],
                "x": [enc_q(t) for t in x], "r": [enc_q(t) for t in r]}


# ---------- F2: finite strategic games (lean/Custodes/Games/Normal.lean) ----------
G = "Custodes.Games."
MAX_PLAYERS = 6
MAX_PROFILES = 4096   # the kernel evaluates sums over every profile; keep certificates small


def _nat(v: object, what: str, lo: int, hi: int) -> int:
    """A JSON integer (not a bool, not a string) with lo <= v < hi."""
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v < hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}), got {v!r}")
    return v


def _game_core(data: Data, key: str = "u") -> tuple[list[int], QMat, int, int]:
    """s (strategy counts, each >= 1) and the table `key` (one flat payoff table per player, one entry per
    profile; `u`, or `lo` for an interval game)."""
    sv = data.get("s")
    if not is_list(sv) or not 1 <= len(sv) <= MAX_PLAYERS:
        raise SchemaError(f"s must be a list of 1 to {MAX_PLAYERS} strategy counts")
    s = [_nat(k, "a strategy count", 1, MAX_PROFILES + 1) for k in sv]
    n_prof = 1
    for k in s:
        n_prof *= k
    if n_prof > MAX_PROFILES:
        raise SchemaError(f"the game has {n_prof} profiles; at most {MAX_PROFILES} are allowed")
    u = dec_mat(data.get(key), dec_q, len(s), n_prof)
    return s, u, len(s), n_prof


def _profile(v: object, s: Sequence[int], what: str) -> list[int]:
    if not is_list(v) or len(v) != len(s):
        raise SchemaError(f"{what} must list one strategy per player")
    return [_nat(x, f"{what}[{i}]", 0, k) for i, (x, k) in enumerate(zip(v, s))]


def _mixed(v: object, s: Sequence[int]) -> list[list[F]]:
    if not is_list(v) or len(v) != len(s):
        raise SchemaError("sigma must give one probability list per player")
    return [dec_vec(r, dec_q, k) for r, k in zip(v, s)]


def _lnat(x: int) -> str:
    return str(x)


def _llist(v: Sequence[F]) -> str:
    return "[" + ", ".join(lq(x) for x in v) + "]"


def _table_def(name: str, s: Sequence[int], t: QMat) -> list[str]:
    n = len(s)
    return as_written(name, f"Fin {n} → {G}Profile {n} s → ℚ", f"Fin {n} → List ℚ",
                      f"![{', '.join(_llist(r) for r in t)}]", G + "payoffsOK", G + "payoffsOf", "s")


def _cells_def(name: str, n: int, v: Sequence[F]) -> list[str]:
    """A function of the profile, one entry per profile: a belief, a distribution, a potential."""
    return as_written(name, f"{G}Profile {n} s → ℚ", "List ℚ", _llist(v), G + "cellsOK", G + "cellsOf", "s")


def _game_defs(s: Sequence[int], u: QMat) -> list[str]:
    return [f"def s : Fin {len(s)} → ℕ := {lvec(s, _lnat)}", *_table_def("u", s, u)]


def _prof_def(name: str, p: Sequence[int]) -> str:
    return f"def {name} : {G}Profile {len(p)} s := {G}mkProfile s {lvec(p, _lnat)} (by decide)"


def _sigma_def(n: int, sigma: Sequence[Sequence[F]]) -> list[str]:
    return as_written("sigma", f"(i : Fin {n}) → Fin (s i) → ℚ", f"Fin {n} → List ℚ",
                      f"![{', '.join(_llist(r) for r in sigma)}]", G + "mixedOK", G + "mixedOf", "s")


def _player_defs(i: int, a: int, n: int) -> list[str]:
    return [f"def i : Fin {n} := {lidx(i)}", f"def a : Fin (s i) := {lidx(a)}"]


def _enc_game(s: Sequence[int], u: QMat) -> Produced:
    return {"s": list(s), "u": [[enc_q(x) for x in r] for r in u]}


def _is_mixed(s: Sequence[int], sigma: Sequence[Sequence[F]]) -> bool:
    return len(sigma) == len(s) and all(len(r) == k and all(x >= 0 for x in r) and sum(r) == 1
                                        for r, k in zip(sigma, s))


def _enc_vec(v: Sequence[F]) -> list[str]:
    return [enc_q(x) for x in v]


class GPureD(TypedDict):
    s: list[int]
    u: QMat
    p: list[int]
    N: int
    P: int


def _decode_pure(data: Data) -> GPureD:
    s, u, n, P = _game_core(data)
    return {"s": s, "u": u, "p": _profile(data.get("p"), s, "p"), "N": n, "P": P}


class QGamePureNash(TypedSpec[GPureD]):
    """The profile p is a pure Nash equilibrium: no player gains by a unilateral deviation."""
    spec_id, field = "Q.game_pure_nash", "Q"
    check = G + "checkPureNash u p"
    sound = G + "pureNash_sound"
    statement = G + "IsPureNash u p"

    def decode(self, data: Data) -> GPureD:
        return _decode_pure(data)

    def lean_defs(self, d: GPureD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + [_prof_def("p", d["p"])]

    @staticmethod
    def produce(s: list[int], u: QMat, p: list[int] | None = None) -> Produced:
        q = list(games.pure_nash(s, u) or ()) if p is None else list(p)
        if not q or not games.is_pure_nash(s, u, q):
            raise SchemaError("no pure Nash equilibrium" if p is None else f"{p} is not a pure Nash equilibrium")
        return {**_enc_game(s, u), "p": q}


class GGameD(TypedDict):
    s: list[int]
    u: QMat
    N: int
    P: int


class QGameNoPureNash(TypedSpec[GGameD]):
    """No profile is a pure Nash equilibrium (an impossibility claim; the kernel checks every profile)."""
    spec_id, field = "Q.game_no_pure_nash", "Q"
    check = G + "checkNoPureNash u"
    sound = G + "noPureNash_sound"
    statement = "∀ p : " + G + "Profile {N} s, ¬ " + G + "IsPureNash u p"

    def decode(self, data: Data) -> GGameD:
        s, u, n, P = _game_core(data)
        return {"s": s, "u": u, "N": n, "P": P}

    def lean_defs(self, d: GGameD) -> list[str]:
        return _game_defs(d["s"], d["u"])

    @staticmethod
    def produce(s: list[int], u: QMat) -> Produced:
        q = games.pure_nash(s, u)
        if q is not None:
            raise SchemaError(f"{list(q)} is a pure Nash equilibrium")
        return _enc_game(s, u)


class GMixedD(TypedDict):
    s: list[int]
    u: QMat
    sigma: list[list[F]]
    N: int
    P: int


class QGameMixedNash(TypedSpec[GMixedD]):
    """sigma is a mixed Nash equilibrium: over the reals, no player gains by switching to any mixture."""
    spec_id, field = "Q.game_mixed_nash", "Q"
    check = G + "checkMixedNash u sigma"
    sound = G + "mixedNash_sound"
    statement = G + "IsMixedNash (" + G + "ru u) (" + G + "rσ sigma)"

    def decode(self, data: Data) -> GMixedD:
        s, u, n, P = _game_core(data)
        return {"s": s, "u": u, "sigma": _mixed(data.get("sigma"), s), "N": n, "P": P}

    def lean_defs(self, d: GMixedD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + _sigma_def(d["N"], d["sigma"])

    @staticmethod
    def produce(s: list[int], u: QMat, sigma: list[list[F]] | None = None) -> Produced:
        """Without sigma: search (two players). With sigma (any number of players, e.g. a published
        equilibrium): verify it is a mixed profile with no profitable pure deviation."""
        sig = games.mixed_nash_2p(s, u) if sigma is None else sigma
        if sig is None:
            raise SchemaError("no mixed equilibrium found")
        if not _is_mixed(s, sig) or games.regret(s, u, sig) != 0:
            raise SchemaError("sigma is not a mixed Nash equilibrium")
        return {**_enc_game(s, u), "sigma": [_enc_vec(r) for r in sig]}


class GEpsD(TypedDict):
    s: list[int]
    u: QMat
    sigma: list[list[F]]
    eps: F
    N: int
    P: int


class QGameEpsNash(TypedSpec[GEpsD]):
    """sigma is an eps-equilibrium: no player gains more than eps by switching to any mixture."""
    spec_id, field = "Q.game_eps_nash", "Q"
    check = G + "checkEpsNash u sigma eps"
    sound = G + "epsNash_sound"
    statement = G + "IsEpsNash (" + G + "ru u) (" + G + "rσ sigma) (eps : ℝ)"

    def decode(self, data: Data) -> GEpsD:
        s, u, n, P = _game_core(data)
        eps = dec_q(data.get("eps"))
        if eps < 0:
            raise SchemaError("eps must be >= 0")
        return {"s": s, "u": u, "sigma": _mixed(data.get("sigma"), s), "eps": eps, "N": n, "P": P}

    def lean_defs(self, d: GEpsD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + [*_sigma_def(d["N"], d["sigma"]), f"def eps : ℚ := {lq(d['eps'])}"]

    @staticmethod
    def produce(s: list[int], u: QMat, sigma: list[list[F]]) -> Produced:
        if not _is_mixed(s, sigma):
            raise SchemaError("sigma is not a mixed profile")
        return {**_enc_game(s, u), "sigma": [_enc_vec(r) for r in sigma], "eps": enc_q(games.regret(s, u, sigma))}


def _player(data: Data, s: Sequence[int]) -> tuple[int, int]:
    i = _nat(data.get("i"), "i", 0, len(s))
    return i, _nat(data.get("a"), "a", 0, s[i])


class GDomD(TypedDict):
    s: list[int]
    u: QMat
    i: int
    a: int
    mu: list[F]
    N: int
    P: int


class QGameDominated(TypedSpec[GDomD]):
    """Strategy a of player i is strictly dominated: the mixture mu does strictly better against every
    profile of the others."""
    spec_id, field = "Q.game_dominated", "Q"
    check = G + "checkDominated u i a mu"
    sound = G + "dominated_sound"
    statement = G + "IsStrictlyDominated (" + G + "ru u) i a"

    def decode(self, data: Data) -> GDomD:
        s, u, n, P = _game_core(data)
        i, a = _player(data, s)
        return {"s": s, "u": u, "i": i, "a": a, "mu": dec_vec(data.get("mu"), dec_q, s[i]), "N": n, "P": P}

    def lean_defs(self, d: GDomD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + _player_defs(d["i"], d["a"], d["N"]) + \
            as_written("mu", "Fin (s i) → ℚ", "List ℚ", _llist(d["mu"]), G + "vecOK", G + "vecOf", "(s i)")

    @staticmethod
    def produce(s: list[int], u: QMat, i: int, a: int) -> Produced:
        mu = games.dominating_mixture(s, u, i, a)
        if mu is None:
            raise SchemaError(f"strategy {a} of player {i} is not strictly dominated")
        return {**_enc_game(s, u), "i": i, "a": a, "mu": _enc_vec(mu)}


class GUndomD(TypedDict):
    s: list[int]
    u: QMat
    i: int
    a: int
    beta: list[F]
    N: int
    P: int


class QGameUndominated(TypedSpec[GUndomD]):
    """Strategy a of player i is not strictly dominated by any mixture: it is a best response to the belief
    beta over profiles (Pearce's lemma, the LP dual of dominance)."""
    spec_id, field = "Q.game_undominated", "Q"
    check = G + "checkUndominated u i a beta"
    sound = G + "undominated_sound"
    statement = "¬ " + G + "IsStrictlyDominated (" + G + "ru u) i a"

    def decode(self, data: Data) -> GUndomD:
        s, u, n, P = _game_core(data)
        i, a = _player(data, s)
        return {"s": s, "u": u, "i": i, "a": a, "beta": dec_vec(data.get("beta"), dec_q, P), "N": n, "P": P}

    def lean_defs(self, d: GUndomD) -> list[str]:
        n = d["N"]
        return _game_defs(d["s"], d["u"]) + _player_defs(d["i"], d["a"], n) + \
            _cells_def("beta", n, d["beta"])

    @staticmethod
    def produce(s: list[int], u: QMat, i: int, a: int) -> Produced:
        beta = games.best_response_belief(s, u, i, a)
        if beta is None:
            raise SchemaError(f"strategy {a} of player {i} is strictly dominated")
        return {**_enc_game(s, u), "i": i, "a": a, "beta": _enc_vec(beta)}


class QGameParetoEfficient(TypedSpec[GPureD]):
    """No pure outcome is weakly better for every player and strictly better for one (exhaustive)."""
    spec_id, field = "Q.game_pareto_efficient", "Q"
    check = G + "checkParetoEfficient u p"
    sound = G + "paretoEfficient_sound"
    statement = G + "IsParetoEfficient u p"

    def decode(self, data: Data) -> GPureD:
        return _decode_pure(data)

    def lean_defs(self, d: GPureD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + [_prof_def("p", d["p"])]

    @staticmethod
    def produce(s: list[int], u: QMat, p: list[int]) -> Produced:
        q = games.pareto_dominator(s, u, p)
        if q is not None:
            raise SchemaError(f"{list(q)} Pareto-dominates {p}")
        return {**_enc_game(s, u), "p": list(p)}


class GParDomD(TypedDict):
    s: list[int]
    u: QMat
    p: list[int]
    q: list[int]
    N: int
    P: int


class QGameParetoDominated(TypedSpec[GParDomD]):
    """The outcome q is weakly better for every player, and strictly better for one, than p."""
    spec_id, field = "Q.game_pareto_dominated", "Q"
    check = G + "checkParetoDominated u p q"
    sound = G + "paretoDominated_sound"
    statement = "¬ " + G + "IsParetoEfficient u p"

    def decode(self, data: Data) -> GParDomD:
        s, u, n, P = _game_core(data)
        return {"s": s, "u": u, "p": _profile(data.get("p"), s, "p"), "q": _profile(data.get("q"), s, "q"),
                "N": n, "P": P}

    def lean_defs(self, d: GParDomD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + [_prof_def("p", d["p"]), _prof_def("q", d["q"])]

    @staticmethod
    def produce(s: list[int], u: QMat, p: list[int]) -> Produced:
        q = games.pareto_dominator(s, u, p)
        if q is None:
            raise SchemaError(f"{p} is Pareto efficient")
        return {**_enc_game(s, u), "p": list(p), "q": list(q)}


# ---------- F2, continued: correlated equilibria, zero-sum value, interval games ----------
# (lean/Custodes/Games/Correlated.lean, ZeroSum.lean, Interval.lean)

class GCorrD(TypedDict):
    s: list[int]
    u: QMat
    pi: list[F]
    N: int
    P: int


def _decode_corr(data: Data) -> GCorrD:
    s, u, n, P = _game_core(data)
    return {"s": s, "u": u, "pi": dec_vec(data.get("pi"), dec_q, P), "N": n, "P": P}


class QGameCorrelated(TypedSpec[GCorrD]):
    """pi, a distribution over profiles, is a correlated equilibrium: no player gains by deviating from a
    recommendation drawn from pi."""
    spec_id, field = "Q.game_correlated", "Q"
    check = G + "checkCorrelated u pi"
    sound = G + "correlated_sound"
    statement = G + "IsCorrelatedEq u pi"

    def decode(self, data: Data) -> GCorrD:
        return _decode_corr(data)

    def lean_defs(self, d: GCorrD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + _cells_def("pi", d["N"], d["pi"])

    @staticmethod
    def produce(s: list[int], u: QMat, pi: list[F] | None = None) -> Produced:
        x = games.correlated_eq(s, u) if pi is None else list(pi)
        if not games.is_correlated(s, u, x):
            raise SchemaError("pi is not a correlated equilibrium")
        return {**_enc_game(s, u), "pi": _enc_vec(x)}


class QGameNotCorrelated(TypedSpec[GCorrD]):
    """pi is not a correlated equilibrium: it is not a distribution, or some recommendation is worth
    deviating from (the kernel checks every incentive constraint)."""
    spec_id, field = "Q.game_not_correlated", "Q"
    check = G + "checkNotCorrelated u pi"
    sound = G + "notCorrelated_sound"
    statement = "¬ " + G + "IsCorrelatedEq u pi"

    def decode(self, data: Data) -> GCorrD:
        return _decode_corr(data)

    def lean_defs(self, d: GCorrD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + _cells_def("pi", d["N"], d["pi"])

    @staticmethod
    def produce(s: list[int], u: QMat, pi: list[F]) -> Produced:
        if games.is_correlated(s, u, pi):
            raise SchemaError("pi is a correlated equilibrium")
        return {**_enc_game(s, u), "pi": _enc_vec(pi)}


class GValueD(TypedDict):
    s: list[int]
    u: QMat
    sigma: list[list[F]]
    v: F
    N: int
    P: int


class QGameZeroSumValue(TypedSpec[GValueD]):
    """v is the value of the two-player zero-sum game (player 1's payoff is minus player 0's) and sigma is
    a pair of optimal strategies: player 0's mixture guarantees at least v against every real mixture of
    player 1, and player 1's mixture holds player 0 to at most v against every real mixture of player 0."""
    spec_id, field = "Q.game_zero_sum_value", "Q"
    check = G + "checkZeroSumValue u sigma v"
    sound = G + "zeroSumValue_sound"
    statement = G + "IsValue (" + G + "ru u) (" + G + "rσ sigma) (v : ℝ)"

    def decode(self, data: Data) -> GValueD:
        s, u, n, P = _game_core(data)
        if n != 2:
            raise SchemaError("a zero-sum value certificate needs exactly two players")
        return {"s": s, "u": u, "sigma": _mixed(data.get("sigma"), s), "v": dec_q(data.get("v")), "N": n, "P": P}

    def lean_defs(self, d: GValueD) -> list[str]:
        return _game_defs(d["s"], d["u"]) + [*_sigma_def(d["N"], d["sigma"]), f"def v : ℚ := {lq(d['v'])}"]

    @staticmethod
    def produce(s: list[int], u: QMat) -> Produced:
        try:
            v, sig = games.zero_sum_value(s, u)
        except ValueError as e:
            raise SchemaError(str(e)) from e
        return {**_enc_game(s, u), "sigma": [_enc_vec(r) for r in sig], "v": enc_q(v)}


class GIntD(TypedDict):
    s: list[int]
    lo: QMat
    hi: QMat
    p: list[int]
    N: int
    P: int


def _decode_interval(data: Data) -> GIntD:
    s, lo, n, P = _game_core(data, "lo")
    hi = dec_mat(data.get("hi"), dec_q, n, P)
    return {"s": s, "lo": lo, "hi": hi, "p": _profile(data.get("p"), s, "p"), "N": n, "P": P}


def _interval_defs(d: GIntD) -> list[str]:
    return [f"def s : Fin {d['N']} → ℕ := {lvec(d['s'], _lnat)}", *_table_def("lo", d["s"], d["lo"]),
            *_table_def("hi", d["s"], d["hi"]), _prof_def("p", d["p"])]


def _enc_interval(s: Sequence[int], lo: QMat, hi: QMat, p: Sequence[int]) -> Produced:
    return {"s": list(s), "lo": [_enc_vec(r) for r in lo], "hi": [_enc_vec(r) for r in hi], "p": list(p)}


def _verdict(s: list[int], lo: QMat, hi: QMat, p: list[int], want: str) -> tuple[QMat | None, QMat | None]:
    if any(a > b for rl, rh in zip(lo, hi) for a, b in zip(rl, rh)):
        raise SchemaError("the box is empty: some lo exceeds its hi")
    got, uy, un = games.interval_verdict(s, lo, hi, p)
    if got != want:
        raise SchemaError(f"the verdict for {p} is {got}, not {want}")
    return uy, un


class QGameIntervalAccept(TypedSpec[GIntD]):
    """ACCEPT: the box [lo, hi] is non-empty and p is a pure equilibrium for every real payoff table in it."""
    spec_id, field = "Q.game_interval_accept", "Q"
    check = G + "checkIntervalAccept lo hi p"
    sound = G + "intervalAccept_sound"
    statement = (G + "BoxOK lo hi ∧ ∀ u : Fin {N} → " + G + "Profile {N} s → ℝ, " + G + "InBox lo hi u → "
                 + G + "IsPureNash u p")

    def decode(self, data: Data) -> GIntD:
        return _decode_interval(data)

    def lean_defs(self, d: GIntD) -> list[str]:
        return _interval_defs(d)

    @staticmethod
    def produce(s: list[int], lo: QMat, hi: QMat, p: list[int]) -> Produced:
        _verdict(s, lo, hi, p, "accept")
        return _enc_interval(s, lo, hi, p)


class QGameIntervalReject(TypedSpec[GIntD]):
    """REJECT: the box [lo, hi] is non-empty and p is a pure equilibrium for no real payoff table in it."""
    spec_id, field = "Q.game_interval_reject", "Q"
    check = G + "checkIntervalReject lo hi p"
    sound = G + "intervalReject_sound"
    statement = (G + "BoxOK lo hi ∧ ∀ u : Fin {N} → " + G + "Profile {N} s → ℝ, " + G + "InBox lo hi u → ¬ "
                 + G + "IsPureNash u p")

    def decode(self, data: Data) -> GIntD:
        return _decode_interval(data)

    def lean_defs(self, d: GIntD) -> list[str]:
        return _interval_defs(d)

    @staticmethod
    def produce(s: list[int], lo: QMat, hi: QMat, p: list[int]) -> Produced:
        _verdict(s, lo, hi, p, "reject")
        return _enc_interval(s, lo, hi, p)


class GAbsD(TypedDict):
    s: list[int]
    lo: QMat
    hi: QMat
    p: list[int]
    u_yes: QMat
    u_no: QMat
    N: int
    P: int


class QGameIntervalAbstain(TypedSpec[GAbsD]):
    """ABSTAIN: u_yes and u_no both lie in the box [lo, hi]; p is a pure equilibrium under u_yes and not
    under u_no, so the box does not decide the claim."""
    spec_id, field = "Q.game_interval_abstain", "Q"
    check = G + "checkIntervalAbstain lo hi p u_yes u_no"
    sound = G + "intervalAbstain_sound"
    statement = ("(∃ u, " + G + "InBox lo hi u ∧ " + G + "IsPureNash u p) ∧ (∃ u, " + G + "InBox lo hi u ∧ ¬ "
                 + G + "IsPureNash u p)")

    def decode(self, data: Data) -> GAbsD:
        d = _decode_interval(data)
        n, P = d["N"], d["P"]
        return {**d, "u_yes": dec_mat(data.get("u_yes"), dec_q, n, P), "u_no": dec_mat(data.get("u_no"), dec_q, n, P)}

    def lean_defs(self, d: GAbsD) -> list[str]:
        return _interval_defs({"s": d["s"], "lo": d["lo"], "hi": d["hi"], "p": d["p"], "N": d["N"], "P": d["P"]}) + \
            [*_table_def("u_yes", d["s"], d["u_yes"]), *_table_def("u_no", d["s"], d["u_no"])]

    @staticmethod
    def produce(s: list[int], lo: QMat, hi: QMat, p: list[int]) -> Produced:
        uy, un = _verdict(s, lo, hi, p, "abstain")
        assert uy is not None and un is not None
        return {**_enc_interval(s, lo, hi, p), "u_yes": [_enc_vec(r) for r in uy], "u_no": [_enc_vec(r) for r in un]}


SPECS: dict[str, Spec] = {s.spec_id: s for s in (QUniqueSolve(), QInverse(), QDet(), QPosDef(), QNullity(),
                                 QIUnitary(), QIPosDef(), QISpin(), FinMonoid(), QSingular(),
                                 QLpOptimal(), QLpInfeasible(), QLpUnbounded(),
                                 QGamePureNash(), QGameNoPureNash(), QGameMixedNash(), QGameEpsNash(),
                                 QGameDominated(), QGameUndominated(), QGameParetoEfficient(),
                                 QGameParetoDominated(), QGameCorrelated(), QGameNotCorrelated(),
                                 QGameZeroSumValue(), QGameIntervalAccept(), QGameIntervalReject(),
                                 QGameIntervalAbstain())}


def get(spec_id: str) -> Spec:
    if spec_id not in SPECS:
        raise SchemaError(f"unknown spec_id {spec_id!r}")
    return SPECS[spec_id]


# each spec's producer, by spec_id; the argument types differ per spec (see each `produce`)
PRODUCERS: dict[str, Callable[..., Produced]] = {
    "Q.unique_solve": QUniqueSolve.produce, "Q.inverse": QInverse.produce, "Q.det": QDet.produce,
    "Q.posdef": QPosDef.produce, "Q.nullity": QNullity.produce, "QI.unitary": QIUnitary.produce,
    "QI.posdef": QIPosDef.produce, "QI.spin": QISpin.produce, "Fin.monoid": FinMonoid.produce,
    "Q.singular": QSingular.produce, "Q.lp_optimal": QLpOptimal.produce,
    "Q.lp_infeasible": QLpInfeasible.produce, "Q.lp_unbounded": QLpUnbounded.produce,
    "Q.game_pure_nash": QGamePureNash.produce, "Q.game_no_pure_nash": QGameNoPureNash.produce,
    "Q.game_mixed_nash": QGameMixedNash.produce, "Q.game_eps_nash": QGameEpsNash.produce,
    "Q.game_dominated": QGameDominated.produce, "Q.game_undominated": QGameUndominated.produce,
    "Q.game_pareto_efficient": QGameParetoEfficient.produce,
    "Q.game_pareto_dominated": QGameParetoDominated.produce, "Q.game_correlated": QGameCorrelated.produce,
    "Q.game_not_correlated": QGameNotCorrelated.produce, "Q.game_zero_sum_value": QGameZeroSumValue.produce,
    "Q.game_interval_accept": QGameIntervalAccept.produce, "Q.game_interval_reject": QGameIntervalReject.produce,
    "Q.game_interval_abstain": QGameIntervalAbstain.produce}


def produce(spec_id: str, *args: object) -> Cert:
    s = get(spec_id)
    return schema.make(spec_id, s.field, PRODUCERS[spec_id](*args))


# ---------- Coalitions on F1 (v0.1.8.1 step 5): TU games, the core (lean/Custodes/Games/Core.lean) ----------
# The spec classes live in coop_specs.py; registered here, after SPECS and PRODUCERS exist.
from . import coop_specs  # noqa: E402

coop_specs.register(SPECS, PRODUCERS)
# ---------- F4 moderation (lean/Custodes/Inference/Moderation.lean) ----------
# specs_moderation adds Q.mod_conditional and Q.mod_contrast to SPECS and PRODUCERS on import.
from . import specs_moderation as specs_moderation  # noqa: E402  (re-exported: imported for its effect)
# ---------- F3 collective decision (lean/Custodes/Social/Voting.lean; v0.1.8.1 step 9) ----------
# specs_voting adds the seven Q.vote_* specs to SPECS and PRODUCERS on import.
from . import specs_voting as specs_voting  # noqa: E402  (re-exported: imported for its effect)
# ---------- Minimal infeasibility on F1 (v0.1.8.1 step 10): IIS (lean/Custodes/Optimization/IIS.lean) ----------
# The spec class lives in iis_specs.py; registered here, after SPECS and PRODUCERS exist.
from . import iis_specs  # noqa: E402

iis_specs.register(SPECS, PRODUCERS)
# ---------- Marginal problems (lean/Custodes/Inference/MarginalBounds.lean, v0.1.8.1 step 11) ----------
# specs_marginal adds the five Q.marg_* specs to SPECS and PRODUCERS on import.
from . import specs_marginal as specs_marginal  # noqa: E402  (re-exported: imported for its effect)
# ---------- F3b Boolean certificates, field B (lean/Custodes/Social/Rup.lean, Arrow.lean; v0.1.8.1 step 14) ----------
# specs_sat adds B.sat_unsat and B.arrow_base to SPECS and PRODUCERS on import.
from . import specs_sat as specs_sat  # noqa: E402  (re-exported: imported for its effect)
# ---------- Stability and exact potentials (lean/Custodes/Games/Evolution.lean, Potential.lean, v0.1.9 stage 2, step 4c) ----------
# specs_evolution adds Q.game_ess, Q.game_not_ess, Q.game_potential and Q.game_no_potential to SPECS and PRODUCERS on import.
from . import specs_evolution as specs_evolution  # noqa: E402  (re-exported: imported for its effect)
# ---------- Imaging (lean/Custodes/Imaging/Verdict.lean, Grid.lean, v0.1.9 stage 2, step 8) ----------
# specs_imaging adds Q.img_stack and Q.img_grid to SPECS and PRODUCERS on import.
from . import specs_imaging as specs_imaging  # noqa: E402  (re-exported: imported for its effect)
