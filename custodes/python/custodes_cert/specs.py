"""Spec registry. Each spec_id fixes: the data layout, the Lean checker call, the soundness term,
and the Mathlib statement of `result`. Only the data varies; it is emitted as literals, so the
kernel checks exactly the numbers in the certificate (binding by construction)."""
from __future__ import annotations

from fractions import Fraction as F

from . import exact, schema
from .schema import SchemaError, dec_mat, dec_q, dec_qi, dec_vec, enc_q, enc_qi


# ---------- Lean literals ----------
def lq(x: F) -> str:
    s = enc_q(x)
    return f"({s} : ℚ)" if x < 0 else s


def lqi(z) -> str:
    return f"QI.mk ({enc_q(z[0])}) ({enc_q(z[1])})"


def lvec(v, lit) -> str:
    return "![" + ", ".join(lit(x) for x in v) + "]"


def lmat(M, lit, cols: int) -> str:
    if not M:
        return "Matrix.of ![]"
    return "Matrix.of ![" + ", ".join(lvec(r, lit) if r else "![]" for r in M) + "]"


def mtype(r, c, K):
    return f"Matrix (Fin {r}) (Fin {c}) {K}"


# ---------- spec definitions ----------
class Spec:
    spec_id: str
    field: str
    band = None   # optional: callable(d, width) -> body text, for banded proofs

    def decode(self, data: dict) -> dict: ...
    def lean_defs(self, d: dict) -> list[str]: ...
    check: str
    sound: str
    statement: str  # may use {k}, {r}, {n}

    def body(self, d: dict) -> str:
        fmt = {k: v for k, v in d.items() if isinstance(v, int)}
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\ntheorem cert : {self.check} = true := by decide +kernel\n\n"
                f"theorem result : {self.statement.format(**fmt)} :=\n  {self.sound} cert\n")


def band_proof(left: str, right: str, target: str, rows: int, width: int) -> str:
    """Band theorems for `mulRows left right target lo hi`, chained into `bands : … 0 rows`."""
    width = max(1, width)
    cuts = list(range(0, rows, width)) + [rows]
    lines = []
    for k in range(len(cuts) - 1):
        lines.append(f"theorem band{k} : mulRows {left} {right} {target} {cuts[k]} {cuts[k+1]} = true := by\n"
                     f"  decide +kernel")
    term = f"band{len(cuts) - 2}"
    for k in range(len(cuts) - 3, -1, -1):
        term = f"mulRows_trans band{k} ({term})"
    lines.append(f"theorem bands : mulRows {left} {right} {target} 0 {rows} = true :=\n  {term}")
    return "\n\n".join(lines)


# ---------- integer-list engine ----------
def clear_den(M):
    """Rational matrix → (integer rows, common positive denominator)."""
    from math import lcm
    d = 1
    for r in M:
        for x in r:
            d = lcm(d, x.denominator)
    return [[int(x * d) for x in r] for r in M], d


def zlit(v: int) -> str:
    return f"(.ofNat {v})" if v >= 0 else f"(.negSucc {-v - 1})"


def zrows(name: str, rows) -> list[str]:
    out = [f"def {name}_{i} : List ℤ := [" + ", ".join(zlit(v) for v in r) + "]" for i, r in enumerate(rows)]
    out.append(f"def {name} : List (List ℤ) := [" + ", ".join(f"{name}_{i}" for i in range(len(rows))) + "]")
    return out


def rows_mul(n, X, Yt, k):
    """Row-split proof of `mulL (scaleL 1 X) Yt = scaleL k (idL n)`: one kernel check per row."""
    out = [f"theorem row_{i} : rowMul {Yt} 1 ({k}) {X}_{i} (idRow {n} {i}) = true := by decide +kernel"
           for i in range(n)]
    chain = "".join(f"(.cons row_{i} " for i in range(n)) + ".nil" + ")" * n
    out.append(f"theorem rows : RowsMul {Yt} 1 ({k}) {X} (idL {n}) := {chain}")
    return out


def _sq(data, key, dec, n=None):
    M = dec_mat(data.get(key), dec, n, n)
    n = len(M)
    if any(len(r) != n for r in M):
        raise SchemaError(f"{key} must be square")
    return M


class QUniqueSolve(Spec):
    spec_id, field = "Q.unique_solve", "Q"
    check = "checkUniqueSol A B x b"
    sound = "checkUniqueSol_sound"
    statement = "A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x"

    def decode(self, data):
        A = dec_mat(data.get("A"), dec_q)
        n, m = len(A), len(A[0]) if A else 0
        return {"A": A, "B": dec_mat(data.get("B"), dec_q, m, n), "x": dec_vec(data.get("x"), dec_q, m),
                "b": dec_vec(data.get("b"), dec_q, n), "n": n, "m": m}

    def lean_defs(self, d):
        n, m = d["n"], d["m"]
        return [f"def A : {mtype(n, m, 'ℚ')} := {lmat(d['A'], lq, m)}",
                f"def B : {mtype(m, n, 'ℚ')} := {lmat(d['B'], lq, n)}",
                f"def x : Fin {m} → ℚ := {lvec(d['x'], lq)}",
                f"def b : Fin {n} → ℚ := {lvec(d['b'], lq)}"]

    def intlist(self, d):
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

    def banded(self, d, width):
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('B', 'A', '1', d['m'], width)}\n\n"
                f"theorem sol : checkSol A x b = true := by decide +kernel\n\n"
                f"theorem result : {self.statement} :=\n  uniqueSol_of_bands (le_refl _) bands sol\n")

    @staticmethod
    def produce(A, b):
        B = exact.inverse(exact.QR, A)
        x = [sum((B[i][j] * b[j] for j in range(len(b))), F(0)) for i in range(len(B))]
        return {"A": [[enc_q(v) for v in r] for r in A], "B": [[enc_q(v) for v in r] for r in B],
                "x": [enc_q(v) for v in x], "b": [enc_q(v) for v in b]}


class QInverse(Spec):
    spec_id, field = "Q.inverse", "Q"
    check = "checkInv A B"
    sound = "checkInv_sound"
    statement = "A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det"

    def decode(self, data):
        A = _sq(data, "A", dec_q)
        return {"A": A, "B": _sq(data, "B", dec_q, len(A)), "n": len(A)}

    def lean_defs(self, d):
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def B : {mtype(n, n, 'ℚ')} := {lmat(d['B'], lq, n)}"]

    def intlist(self, d):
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

    def banded(self, d, width):
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('A', 'B', '1', d['n'], width)}\n\n"
                f"theorem result : {self.statement} :=\n  inv_of_bands (le_refl _) bands\n")

    @staticmethod
    def produce(A):
        B = exact.inverse(exact.QR, A)
        return {"A": [[enc_q(v) for v in r] for r in A], "B": [[enc_q(v) for v in r] for r in B]}


class QDet(Spec):
    spec_id, field = "Q.det", "Q"
    check = "checkLU A L U d"
    sound = "checkLU_sound"
    statement = "A.det = d"

    def decode(self, data):
        A = _sq(data, "A", dec_q)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_q, n), "U": _sq(data, "U", dec_q, n),
                "d": dec_q(data.get("d")), "n": n}

    def lean_defs(self, d):
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def L : {mtype(n, n, 'ℚ')} := {lmat(d['L'], lq, n)}",
                f"def U : {mtype(n, n, 'ℚ')} := {lmat(d['U'], lq, n)}",
                f"def d : ℚ := {lq(d['d'])}"]

    def intlist(self, d):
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
        def rowclear(R):
            rows, ds = [], []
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
        return "\n\n".join(lines) + "\n"

    def banded(self, d, width):
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\n{band_proof('L', 'U', 'A', d['n'], width)}\n\n"
                f"theorem shape : shapeLU L U d = true := by decide +kernel\n\n"
                f"theorem result : {self.statement} :=\n  det_of_bands (le_refl _) bands shape\n")

    @staticmethod
    def produce(A):
        L, U, d = exact.lu(exact.QR, A)
        e = lambda M: [[enc_q(v) for v in r] for r in M]
        return {"A": e(A), "L": e(L), "U": e(U), "d": enc_q(d)}


class QPosDef(Spec):
    spec_id, field = "Q.posdef", "Q"
    check = "checkLDL_Q A L dv"
    sound = "posDef_R"
    statement = "(A.map (Rat.cast : ℚ → ℝ)).PosDef"

    def decode(self, data):
        A = _sq(data, "A", dec_q)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_q, n), "dv": dec_vec(data.get("dv"), dec_q, n), "n": n}

    def lean_defs(self, d):
        n = d["n"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def L : {mtype(n, n, 'ℚ')} := {lmat(d['L'], lq, n)}",
                f"def dv : Fin {n} → ℚ := {lvec(d['dv'], lq)}"]

    @staticmethod
    def produce(A):
        L, dv = exact.ldl(exact.QR, A)
        return {"A": [[enc_q(v) for v in r] for r in A], "L": [[enc_q(v) for v in r] for r in L],
                "dv": [enc_q(v) for v in dv]}


class QNullity(Spec):
    spec_id, field = "Q.nullity", "Q"
    check = "checkNullity A N P Qm R"
    sound = "checkNullity_sound"
    statement = ("Module.finrank ℚ (LinearMap.ker (toLin' A)) = {k} ∧ "
                 "Module.finrank ℚ (LinearMap.range (toLin' A)) = {r}")

    def decode(self, data):
        A = _sq(data, "A", dec_q)
        n = len(A)
        k, r = data.get("k"), data.get("r")
        if not (isinstance(k, int) and isinstance(r, int) and k >= 0 and r >= 0):
            raise SchemaError("k, r must be non-negative integers")
        return {"A": A, "N": dec_mat(data.get("N"), dec_q, n, k), "P": dec_mat(data.get("P"), dec_q, k, n),
                "Qm": dec_mat(data.get("Q"), dec_q, n, r), "R": dec_mat(data.get("R"), dec_q, r, n),
                "n": n, "k": k, "r": r}

    def lean_defs(self, d):
        n, k, r = d["n"], d["k"], d["r"]
        return [f"def A : {mtype(n, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def N : {mtype(n, k, 'ℚ')} := {lmat(d['N'], lq, k)}",
                f"def P : {mtype(k, n, 'ℚ')} := {lmat(d['P'], lq, n)}",
                f"def Qm : {mtype(n, r, 'ℚ')} := {lmat(d['Qm'], lq, r)}",
                f"def R : {mtype(r, n, 'ℚ')} := {lmat(d['R'], lq, n)}"]

    @staticmethod
    def produce(A):
        N, P, Q, R, k, r = exact.nullity_witness(A)
        e = lambda M: [[enc_q(v) for v in row] for row in M]
        return {"A": e(A), "N": e(N), "P": e(P), "Q": e(Q), "R": e(R), "k": k, "r": r}


class QIUnitary(Spec):
    spec_id, field = "QI.unitary", "QI"
    check = "checkUnitary A"
    sound = "unitary_C"
    statement = "toCM A ∈ unitaryGroup (Fin {n}) ℂ"

    def decode(self, data):
        A = _sq(data, "A", dec_qi)
        return {"A": A, "n": len(A)}

    def lean_defs(self, d):
        n = d["n"]
        return [f"def A : {mtype(n, n, 'QI')} := {lmat(d['A'], lqi, n)}"]

    @staticmethod
    def produce(A):
        return {"A": [[enc_qi(v) for v in r] for r in A]}


class QIPosDef(Spec):
    spec_id, field = "QI.posdef", "QI"
    check = "checkLDL_QI A L dv"
    sound = "posDef_C"
    statement = "(toCM A).PosDef"

    def decode(self, data):
        A = _sq(data, "A", dec_qi)
        n = len(A)
        return {"A": A, "L": _sq(data, "L", dec_qi, n), "dv": dec_vec(data.get("dv"), dec_qi, n), "n": n}

    def lean_defs(self, d):
        n = d["n"]
        return [f"def A : {mtype(n, n, 'QI')} := {lmat(d['A'], lqi, n)}",
                f"def L : {mtype(n, n, 'QI')} := {lmat(d['L'], lqi, n)}",
                f"def dv : Fin {n} → QI := {lvec(d['dv'], lqi)}"]

    @staticmethod
    def produce(A):
        L, dv = exact.ldl(exact.GR, A)
        return {"A": [[enc_qi(v) for v in r] for r in A], "L": [[enc_qi(v) for v in r] for r in L],
                "dv": [enc_qi(v) for v in dv]}


class QISpin(Spec):
    spec_id, field = "QI.spin", "QI"
    check = "Custodes.Lorentz.checkSpin M Λ"
    sound = "Custodes.Lorentz.checkSpin_sound"
    statement = ("M.det = 1 ∧ (∀ x, M * Custodes.Lorentz.herm x * Mᴴ = "
                 "Custodes.Lorentz.herm (Custodes.Lorentz.toQI Λ *ᵥ x)) ∧ "
                 "(Custodes.Lorentz.toR Λ)ᵀ * Custodes.Lorentz.ηR * Custodes.Lorentz.toR Λ = "
                 "Custodes.Lorentz.ηR ∧ 0 < Custodes.Lorentz.toR Λ 0 0 ∧ (Custodes.Lorentz.toR Λ).det = 1")

    def decode(self, data):
        return {"M": _sq(data, "M", dec_qi, 2), "Λ": _sq(data, "L", dec_q, 4)}

    def lean_defs(self, d):
        return [f"def M : {mtype(2, 2, 'QI')} := {lmat(d['M'], lqi, 2)}",
                f"def Λ : {mtype(4, 4, 'ℚ')} := {lmat(d['Λ'], lq, 4)}"]

    @staticmethod
    def produce(M):
        Lam = exact.lorentz_of(M)
        return {"M": [[enc_qi(v) for v in r] for r in M], "L": [[enc_q(v) for v in r] for r in Lam]}


class FinMonoid(Spec):
    spec_id, field = "Fin.monoid", "Fin"
    check = "Custodes.Finite.checkMonoid T e"
    sound = "Custodes.Finite.checkMonoid_sound"
    statement = "(∀ a b c, T (T a b) c = T a (T b c)) ∧ ∀ a, T e a = a ∧ T a e = a"

    def decode(self, data):
        T = data.get("T")
        if not isinstance(T, list) or not T:
            raise SchemaError("T must be a non-empty table")
        n = len(T)
        for row in T:
            if not (isinstance(row, list) and len(row) == n and all(isinstance(v, int) and 0 <= v < n for v in row)):
                raise SchemaError("T must be an n×n table of integers in [0, n)")
        e = data.get("e")
        if not (isinstance(e, int) and 0 <= e < n):
            raise SchemaError("e out of range")
        return {"T": T, "e": e, "n": n}

    def lean_defs(self, d):
        n = d["n"]
        rows = ", ".join("![" + ", ".join(str(v) for v in r) + "]" for r in d["T"])
        return [f"def T : Fin {n} → Fin {n} → Fin {n} := ![{rows}]", f"def e : Fin {n} := {d['e']}"]

    @staticmethod
    def produce(T, e):
        return {"T": T, "e": e}


SPECS = {s.spec_id: s for s in (QUniqueSolve(), QInverse(), QDet(), QPosDef(), QNullity(),
                                 QIUnitary(), QIPosDef(), QISpin(), FinMonoid())}


def get(spec_id: str) -> Spec:
    if spec_id not in SPECS:
        raise SchemaError(f"unknown spec_id {spec_id!r}")
    return SPECS[spec_id]


def produce(spec_id: str, *args) -> dict:
    s = get(spec_id)
    return schema.make(spec_id, s.field, s.produce(*args))
