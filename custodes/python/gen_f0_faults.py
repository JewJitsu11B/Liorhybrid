#!/usr/bin/env python3
"""Planted faults for the F0 specs and for Q.marg_lower (v0.1.9 step 0b, item 2).

    python python/gen_f0_faults.py [--check]

Writes, deterministically:
    python/faults/f0/<id>.json, python/faults/f0/faults.toml
    python/faults/marginal/<id>.json, python/faults/marginal/faults.toml
`--check` writes nothing and exits 1 if any file would change.

Every fault is a complete certificate with a current sha256 (re-sealed), so neither the hash check nor the
envelope can refuse it: only a check that reads the mathematics can. Each manifest entry names the layers
that must refuse it (refused_by), the named reason per layer (reason_<layer>: a substring of the SchemaError
text, or of a FAIL line of the re-check), and why. The conditions each fault breaks are tagged in
python/faults/conditions.toml; tools/f0_faults.py checks every layer and that each fault breaks exactly the
conditions its tag names.

Faults that keep the claim true and break only a witness condition (marked "true claim" in `why`) are refused
by the kernel route only: the Python re-checks decide the claim from the input and do not read the witness.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import Any

PY = Path(__file__).resolve().parent
sys.path.insert(0, str(PY))
from custodes_cert import exact, schema  # noqa: E402

EX = PY / "examples"
MARG = PY / "corpus" / "marginal"
OUT_F0 = PY / "faults" / "f0"
OUT_MARG = PY / "faults" / "marginal"
OUT_ALONE = PY / "faults" / "alone"

Fault = dict[str, Any]


def q(s: str) -> F:
    return schema.dec_q(s)


def e(x: F | int) -> str:
    return schema.enc_q(F(x))


def ex(name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((EX / f"{name}.json").read_text(encoding="utf-8"))["data"]
    return out


def mk(spec_id: str, field: str, data: dict[str, Any]) -> dict[str, Any]:
    return schema.make(spec_id, field, data)


def fault(fid: str, spec_id: str, field: str, data: dict[str, Any], refused_by: list[str], why: str,
          **reasons: str) -> tuple[Fault, dict[str, Any]]:
    ent: Fault = {"id": fid, "file": f"{fid}.json", "spec_id": spec_id, "refused_by": refused_by}
    for k in sorted(reasons):
        ent[k] = reasons[k]
    ent["why"] = why
    return ent, mk(spec_id, field, data)


def qmat(M: list[list[F]]) -> list[list[str]]:
    return [[e(v) for v in r] for r in M]


def gi(re: F | int, im: F | int = 0) -> list[str]:
    return [e(re), e(im)]


# ---------------------------------------------------------------- F0
def f0_faults() -> list[tuple[Fault, dict[str, Any]]]:
    out: list[tuple[Fault, dict[str, Any]]] = []
    R = ["kernel", "recheck"]

    # Q.inverse: A B = 1 (B A = 1 follows for square matrices over a field)
    inv = ex("inverse")
    A = [[q(v) for v in r] for r in inv["A"]]
    B = [[q(v) for v in r] for r in inv["B"]]
    Bo = [r[:] for r in B]
    Bo[0][0] += F(1, B[0][0].denominator)
    out.append(fault("f0_inv_entry_off", "Q.inverse", "Q", {"A": inv["A"], "B": qmat(Bo)}, R,
                     "inverse.json with B[0][0] one unit of its denominator higher (3/5 to 4/5): A B != 1",
                     reason_recheck=": AB=1"))
    out.append(fault("f0_inv_transposed", "Q.inverse", "Q", {"A": inv["A"], "B": qmat([list(c) for c in zip(*B)])},
                     R, "B is the transpose of the true inverse (A^-1 is not symmetric): a checker that reads B "
                        "as its transpose (the integer route stores B column by column) would accept it",
                     reason_recheck=": AB=1"))
    out.append(fault("f0_inv_scaled", "Q.inverse", "Q", {"A": inv["A"], "B": qmat([[2 * v for v in r] for r in B])},
                     R, "B = 2 A^-1, so A B = 2: a checker that drops a common denominator factor would accept it",
                     reason_recheck=": AB=1"))
    out.append(fault("f0_inv_singular_a", "Q.inverse", "Q",
                     {"A": [["2", "4"], ["1", "2"]], "B": [["1", "-2"], ["0", "1/2"]]}, R,
                     "A is singular (det 0), so no B gives A B = 1; the claimed B is arbitrary",
                     reason_recheck=": AB=1"))
    out.append(fault("f0_inv_b_short", "Q.inverse", "Q", {"A": inv["A"], "B": inv["B"][:1]}, ["schema"],
                     "B has 1 row for a 2 x 2 A", reason_schema="expected 2 rows, got 1"))

    # Q.det: L unit lower, U upper, L U = P A, d = (-1)^swaps prod U_ii
    dt = ex("det")
    Ad = [[q(v) for v in r] for r in dt["A"]]
    L = [[q(v) for v in r] for r in dt["L"]]
    U = [[q(v) for v in r] for r in dt["U"]]
    d = q(dt["d"])
    n = len(Ad)

    def diagprod(M: list[list[F]]) -> F:
        p = F(1)
        for i in range(len(M)):
            p *= M[i][i]
        return p
    out.append(fault("f0_det_d_off", "Q.det", "Q", {**dt, "d": e(d + 1)}, R,
                     "det.json with d = 5 in place of 4; L and U untouched, so only d = prod U_ii fails",
                     reason_recheck=": det"))
    out.append(fault("f0_det_u_not_upper", "Q.det", "Q",
                     {"A": dt["A"], "L": qmat([[F(int(i == j)) for j in range(n)] for i in range(n)]),
                      "U": dt["A"], "d": e(diagprod(Ad))}, R,
                     f"L = 1 and U = A (not upper triangular), d = prod A_ii = {diagprod(Ad)}: L U = A and d = prod "
                     f"U_ii hold, det A = {d}", reason_recheck=": det"))
    L2 = [[v * (2 if j == 0 else 1) for j, v in enumerate(r)] for r in L]
    U2 = [[v / (2 if i == 0 else 1) for v in r] for i, r in enumerate(U)]
    out.append(fault("f0_det_l_diag_two", "Q.det", "Q", {"A": dt["A"], "L": qmat(L2), "U": qmat(U2),
                                                          "d": e(diagprod(U2))}, R,
                     f"L column 0 doubled and U row 0 halved: L U = A still, U upper, d = prod U_ii = "
                     f"{diagprod(U2)}, but L_00 = 2 so det L = 2", reason_recheck=": det"))
    U3 = [r[:] for r in U]
    U3[1][1] += 1
    out.append(fault("f0_det_lu_mismatch", "Q.det", "Q", {"A": dt["A"], "L": dt["L"], "U": qmat(U3),
                                                           "d": e(diagprod(U3))}, R,
                     f"U_11 raised by 1 and d recomputed as prod U_ii = {diagprod(U3)}: L unit lower, U upper, "
                     f"d consistent with U, but L U != A", reason_recheck=": det"))
    U4 = [r[:] for r in U]
    U4[0][2] += 1
    out.append(fault("f0_det_lu_true_claim", "Q.det", "Q", {"A": dt["A"], "L": dt["L"], "U": qmat(U4), "d": dt["d"]},
                     R,
                     "true claim (d = det A = 4) with a wrong witness: U_02 raised by 1 above the diagonal, so L U "
                     "!= A; the kernel route and check_certs.py's witness re-check read it",
                     reason_recheck=": witness: L U = P A"))
    # v0.1.9 step 0 integration, D3: L_00 = 2 with everything else of det.json kept (true d). The intlist route
    # used to build M = L^-1 from L's strictly lower part only, so it never read this entry; it now also checks
    # shapeLU L U on the stated L (unit lower triangular, U upper triangular) in the kernel.
    Ld = [r[:] for r in L]
    Ld[0][0] = F(2)
    out.append(fault("f0_det_l_diag_ignored", "Q.det", "Q", {"A": dt["A"], "L": qmat(Ld), "U": dt["U"], "d": dt["d"]},
                     R,
                     "true claim (d = det A = 4) with L_00 = 2 and U untouched: L is not unit lower triangular and "
                     "L U != A; an intlist route that builds L^-1 from L's strictly lower part never reads L_00",
                     reason_recheck=": witness: L unit lower"))
    pv = ex("det_pivot")
    out.append(fault("f0_det_pivot_swap_dropped", "Q.det", "Q", {**pv, "swaps": pv["swaps"][:-1]}, R,
                     "true claim (d = det A = 96) with a wrong witness: the last row swap dropped, so L U != P A and "
                     "(-1)^2 prod U_ii = -96 != d; the kernel route and check_certs.py's witness re-check read it",
                     reason_recheck=": witness: L U = P A"))
    out.append(fault("f0_det_pivot_sign", "Q.det", "Q", {**pv, "d": e(-q(pv["d"]))}, R,
                     "det_pivot.json with d negated (-96): L, U and the swaps untouched, so only the sign "
                     "(-1)^3 prod U_ii = 96 fails", reason_recheck=": det"))
    out.append(fault("f0_det_swap_out_of_range", "Q.det", "Q", {**pv, "swaps": [[0, 5]]}, ["schema"],
                     "a row swap [0, 5] in a 5 x 5 certificate", reason_schema="bad swap"))
    out.append(fault("f0_det_swaps_empty", "Q.det", "Q", {**dt, "swaps": []}, ["schema"],
                     "an empty swap list (no swaps is written by omitting the key)",
                     reason_schema="swaps must be a nonempty list"))

    # Q.nullity: A N = 0, P N = 1, R A Q = 1, k + r = n (example: rank 2, nullity 1)
    nu = ex("nullity_hodge")
    An = nu["A"]
    out.append(fault("f0_null_col_not_in_kernel", "Q.nullity", "Q",
                     {"A": An, "N": [["1", "1"], ["-1", "0"], ["1", "0"]], "P": [["0", "0", "1"], ["1", "0", "-1"]],
                      "Q": [["1"], ["0"], ["0"]], "R": [["1/2", "0", "0"]], "k": 2, "r": 1}, R,
                     "claims nullity 2, rank 1: N's second column e0 is not in the kernel (A e0 = (2, 1, -1)); "
                     "P N = 1, R A Q = 1 and k + r = 3 all hold", reason_recheck=": nullity"))
    out.append(fault("f0_null_cols_dependent", "Q.nullity", "Q",
                     {"A": An, "N": [["1", "2"], ["-1", "-2"], ["1", "2"]], "P": [["0", "0", "1"], ["0", "0", "0"]],
                      "Q": [["1"], ["0"], ["0"]], "R": [["1/2", "0", "0"]], "k": 2, "r": 1}, R,
                     "claims nullity 2: both columns of N are in the kernel but N's second column is twice the "
                     "first, so no P has P N = 1", reason_recheck=": nullity"))
    out.append(fault("f0_null_rank_overclaimed", "Q.nullity", "Q",
                     {"A": An, "N": [[], [], []], "P": [], "Q": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                      "R": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]], "k": 0, "r": 3}, R,
                     "claims rank 3 (nullity 0) of a rank-2 matrix: N is empty (A N = 0 and P N = 1 hold vacuously), "
                     "k + r = 3, but R A Q = A != 1", reason_recheck=": nullity"))
    out.append(fault("f0_null_dims_short", "Q.nullity", "Q",
                     {"A": An, "N": [[], [], []], "P": [], "Q": nu["Q"], "R": nu["R"], "k": 0, "r": 2}, R,
                     "claims nullity 0 and rank 2 of a 3 x 3 matrix: every product condition holds (N empty, the "
                     "true range witness kept), only k + r = n fails", reason_recheck=": nullity"))
    out.append(fault("f0_null_k_negative", "Q.nullity", "Q", {**nu, "k": -1}, ["schema"], "k = -1",
                     reason_schema="k, r must be non-negative integers"))
    # v0.1.9 step 0 integration, D4: true claims with one witness wrong, for check_certs.py's witness re-checks
    out.append(fault("f0_null_pn_scaled", "Q.nullity", "Q",
                     {**nu, "N": [[e(2 * q(v)) for v in r] for r in nu["N"]]}, R,
                     "true claim (nullity 1, rank 2) with N doubled: A N = 0, R A Q = 1 and k + r = n hold, but "
                     "P N = 2, not 1", reason_recheck=": witness: P N = 1"))
    us = ex("unique_solve")
    Bu = [r[:] for r in us["B"]]
    Bu[0][0] = e(q(Bu[0][0]) + 1)
    out.append(fault("f0_us_b_not_left_inverse", "Q.unique_solve", "Q", {**us, "B": Bu}, R,
                     "true claim (x is the unique solution of A x = b) with B[0][0] raised by 1: A x = b holds and A "
                     "has full column rank, but B A != 1", reason_recheck=": witness: B A = 1"))

    # QI.unitary: rows of unit norm, rows pairwise orthogonal (Hermitian inner product): A A^H = 1
    un = ex("unitary")
    out.append(fault("f0_unit_row_doubled", "QI.unitary", "QI",
                     {"A": [[gi(2 * q(z[0]), 2 * q(z[1])) for z in un["A"][0]], un["A"][1]]}, R,
                     "unitary.json with row 0 doubled: the rows stay orthogonal, row 0 has norm 4",
                     reason_recheck=": unitary"))
    out.append(fault("f0_unit_bilinear_orthogonal", "QI.unitary", "QI",
                     {"A": [[gi(F(3, 5)), gi(0, F(4, 5))], [gi(0, F(4, 5)), gi(F(-3, 5))]]}, R,
                     "rows (3/5, 4i/5) and (4i/5, -3/5): each of norm 1, orthogonal for the bilinear form x.y but "
                     "not for the Hermitian one (x.conj(y) = -24i/25): a checker using A A^T accepts it",
                     reason_recheck=": unitary"))
    out.append(fault("f0_unit_real_not_orthogonal", "QI.unitary", "QI",
                     {"A": [[gi(F(3, 5)), gi(F(4, 5))], [gi(F(4, 5)), gi(F(3, 5))]]}, R,
                     "real rows (3/5, 4/5) and (4/5, 3/5): each of norm 1, inner product 24/25",
                     reason_recheck=": unitary"))
    out.append(fault("f0_unit_not_square", "QI.unitary", "QI", {"A": [un["A"][0]]}, ["schema"],
                     "a 1 x 2 matrix", reason_schema="A must be square"))

    # QI.spin: det M = 1 and Lambda = lorentzOf M; the Lorentz conditions on Lambda follow from these two
    I2 = [[gi(1), gi(0)], [gi(0), gi(1)]]
    I4 = [[F(int(i == j)) for j in range(4)] for i in range(4)]
    iI = [[gi(0, 1), gi(0)], [gi(0), gi(0, 1)]]
    out.append(fault("f0_spin_det_minus_one", "QI.spin", "QI", {"M": iI, "L": qmat(I4)}, R,
                     "M = i 1 (det M = -1) with Lambda = 1 = lorentzOf(i 1): only det M = 1 fails",
                     reason_recheck=": det M = 1"))
    rot = [[F(1), F(0), F(0), F(0)], [F(0), F(0), F(-1), F(0)], [F(0), F(1), F(0), F(0)], [F(0), F(0), F(0), F(1)]]
    out.append(fault("f0_spin_lambda_rotation", "QI.spin", "QI", {"M": I2, "L": qmat(rot)}, R,
                     "M = 1 with Lambda a proper orthochronous rotation by 90 degrees about z: Lambda is a valid "
                     "Lorentz matrix but not the image of M", reason_recheck=": Λ from M"))
    Mr: list[list[tuple[F, F]]] = [[(F(3, 5), F(0)), (F(-4, 5), F(0))], [(F(4, 5), F(0)), (F(3, 5), F(0))]]
    Mrh = [[(Mr[j][i][0], -Mr[j][i][1]) for j in range(2)] for i in range(2)]
    out.append(fault("f0_spin_lambda_of_inverse", "QI.spin", "QI",
                     {"M": [[schema.enc_qi(z) for z in r] for r in Mr], "L": qmat(exact.lorentz_of(Mrh))}, R,
                     "M a rational SU(2) rotation with Lambda = lorentzOf(M^H), the inverse rotation: a checker "
                     "that computes M^H sigma M in place of M sigma M^H accepts it", reason_recheck=": Λ from M"))
    par = [[F(int(i == j)) * (1 if i == 0 else -1) for j in range(4)] for i in range(4)]
    out.append(fault("f0_spin_parity", "QI.spin", "QI", {"M": I2, "L": qmat(par)}, R,
                     "M = 1 with Lambda = parity diag(1, -1, -1, -1): Lorentz and orthochronous, det Lambda = -1",
                     reason_recheck=": Λ from M"))
    out.append(fault("f0_spin_time_reversal", "QI.spin", "QI", {"M": I2, "L": qmat([[-v for v in r] for r in I4])},
                     R, "M = 1 with Lambda = -1: Lorentz with det 1, but Lambda_00 = -1 (not orthochronous)",
                     reason_recheck=": Λ from M"))
    out.append(fault("f0_spin_scaled", "QI.spin", "QI", {"M": [[gi(2), gi(0)], [gi(0), gi(2)]],
                                                          "L": qmat([[4 * v for v in r] for r in I4])}, R,
                     "M = 2 1 with Lambda = 4 1 = lorentzOf(2 1): Lambda is M's image, but det M = 4 and Lambda "
                     "is not Lorentz", reason_recheck=": det M = 1"))
    out.append(fault("f0_spin_m_not_2x2", "QI.spin", "QI", {"M": [I2[0]], "L": qmat(I4)}, ["schema"],
                     "M with one row", reason_schema="expected 2 rows, got 1"))

    # Fin.monoid: associativity, e a left identity, e a right identity
    n3 = range(3)
    out.append(fault("f0_mon_right_zero", "Fin.monoid", "Fin", {"T": [[b for b in n3] for _ in n3], "e": 0}, R,
                     "T(a, b) = b on 3 elements: associative and e = 0 is a left identity, but T(a, 0) = 0 != a",
                     reason_recheck=": unit"))
    out.append(fault("f0_mon_left_zero", "Fin.monoid", "Fin", {"T": [[a for _ in n3] for a in n3], "e": 0}, R,
                     "T(a, b) = a on 3 elements: associative and e = 0 is a right identity, but T(0, a) = 0 != a",
                     reason_recheck=": unit"))
    out.append(fault("f0_mon_not_assoc", "Fin.monoid", "Fin", {"T": nonassoc_table(), "e": 0}, R,
                     "a 3-element table with two-sided identity 0 that is not associative (the first such table in "
                     "lexicographic order)", reason_recheck=": assoc"))
    z4 = ex("monoid_z4")
    out.append(fault("f0_mon_wrong_e", "Fin.monoid", "Fin", {"T": z4["T"], "e": 1}, R,
                     "Z/4 with e = 1 named as the identity: associative, but 1 is neither a left nor a right identity",
                     reason_recheck=": unit"))
    out.append(fault("f0_mon_entry_out_of_range", "Fin.monoid", "Fin",
                     {"T": [[4 if (i, j) == (0, 0) else v for j, v in enumerate(r)] for i, r in enumerate(z4["T"])],
                      "e": 0}, ["schema"], "a table entry 4 on 4 elements",
                     reason_schema="T must be an n×n table of integers in [0, n)"))
    out.append(fault("f0_mon_e_out_of_range", "Fin.monoid", "Fin", {"T": z4["T"], "e": 4}, ["schema"], "e = 4 on 4 "
                     "elements", reason_schema="e out of range"))

    # Q.singular: x != 0 and A x = 0
    sg = ex("singular")
    As = [[q(v) for v in r] for r in sg["A"]]
    xs = [q(v) for v in sg["x"]]
    out.append(fault("f0_sing_x_zero", "Q.singular", "Q", {"A": sg["A"], "x": ["0"] * len(xs)}, R,
                     "singular.json with x = 0: A x = 0 holds, x != 0 fails (A is in fact singular)",
                     reason_recheck=": x != 0"))
    out.append(fault("f0_sing_nonsingular", "Q.singular", "Q", {"A": inv["A"], "x": ["1", "0"]}, R,
                     "A = [[4, 7], [2, 6]] (det 10) claimed singular with x = (1, 0): x != 0, A x = (4, 2) != 0",
                     reason_recheck=": Ax = 0"))
    col = next(k for k in range(len(As)) if any(r[k] != 0 for r in As))
    xw = xs[:]
    xw[col] += 1
    out.append(fault("f0_sing_wrong_vector", "Q.singular", "Q", {"A": sg["A"], "x": [e(v) for v in xw]}, R,
                     f"true claim (A is singular) with a wrong witness: x[{col}] raised by 1, so A x is column {col} "
                     f"of A, not 0", reason_recheck=": Ax = 0"))

    # Q.posdef / QI.posdef: A = L diag(dv) L^H, L unit lower, every pivot real and > 0
    pd = ex("posdef")
    Lp, dvp = [[q(v) for v in r] for r in pd["L"]], [q(v) for v in pd["dv"]]
    out.append(fault("f0_pd_l_diag_two", "Q.posdef", "Q",
                     {"A": pd["A"], "L": qmat([[v * (2 if j == 0 else 1) for j, v in enumerate(r)] for r in Lp]),
                      "dv": [e(dvp[0] / 4)] + [e(v) for v in dvp[1:]]}, R,
                     "true claim (A is positive definite) with L column 0 doubled and dv_0 divided by 4: A = L D L^T "
                     "and every pivot > 0 still hold, but L_00 = 2; the kernel route and check_certs.py's witness "
                     "re-check read it", reason_recheck=": witness: L unit lower"))
    Lm2 = [r[:] for r in Lp]
    Lm2[1][0] += 1
    out.append(fault("f0_pd_ldl_mismatch", "Q.posdef", "Q", {"A": pd["A"], "L": qmat(Lm2), "dv": pd["dv"]}, R,
                     "true claim (A is positive definite) with L_10 raised by 1: L unit lower and every pivot > 0, "
                     "but L D L^T != A", reason_recheck=": witness: A = L D L^H"))
    out.append(fault("f0_pd_negative_pivot", "Q.posdef", "Q",
                     {"A": [["1", "2"], ["2", "1"]], "L": [["1", "0"], ["2", "1"]], "dv": ["1", "-3"]}, R,
                     "A = [[1, 2], [2, 1]] (eigenvalue -1) with its exact LDL^T factorization, L unit lower: only the "
                     "pivot -3 > 0 fails", reason_recheck=": Sylvester"))
    pq = ex("posdef_qi")
    Lq = [[schema.dec_qi(v) for v in r] for r in pq["L"]]
    dq = [schema.dec_qi(v) for v in pq["dv"]]
    out.append(fault("f0_pdqi_l_diag_two", "QI.posdef", "QI",
                     {"A": pq["A"], "L": [[schema.enc_qi((z[0] * (2 if j == 0 else 1), z[1] * (2 if j == 0 else 1)))
                                           for j, z in enumerate(r)] for r in Lq],
                      "dv": [schema.enc_qi((dq[0][0] / 4, dq[0][1] / 4))] + [schema.enc_qi(z) for z in dq[1:]]},
                     R, "posdef_qi.json with L column 0 doubled and dv_0 divided by 4: true claim, "
                        "A = L D L^H and positive pivots kept, L_00 = 2; the kernel route and the witness re-check",
                     reason_recheck=": witness: L unit lower"))
    out.append(fault("f0_pdqi_imaginary_pivot", "QI.posdef", "QI",
                     {"A": [[gi(1), gi(0)], [gi(0), gi(0, 1)]], "L": [[gi(1), gi(0)], [gi(0), gi(1)]],
                      "dv": [gi(1), gi(0, 1)]}, R,
                     "A = diag(1, i) = L diag(1, i) L^H with L = 1: the factorization and L hold, the pivot i is not "
                     "real (A is not Hermitian)", reason_recheck=": Hermitian"))
    return out


def nonassoc_table() -> list[list[int]]:
    """The first 3 x 3 table (lexicographic in T(1,1), T(1,2), T(2,1), T(2,2)) with identity 0, not associative."""
    for a, b, c, d in product(range(3), repeat=4):
        T = [[0, 1, 2], [1, a, b], [2, c, d]]
        if any(T[T[x][y]][z] != T[x][T[y][z]] for x in range(3) for y in range(3) for z in range(3)):
            return T
    raise AssertionError("every table is associative")


# ---------------------------------------------------------------- Q.marg_lower
def marg_faults() -> list[tuple[Fault, dict[str, Any]]]:
    out: list[tuple[Fault, dict[str, Any]]] = []
    R = ["kernel", "recheck"]
    sf = json.loads((MARG / "sixty_forty_lower.json").read_text(encoding="utf-8"))["data"]
    tm = json.loads((MARG / "three_margins_lower.json").read_text(encoding="utf-8"))["data"]
    S = "Q.marg_lower"
    # sixty_forty_lower: P(A) = 3/5, P(B) = 2/5, target P(A and B), l = 0, cells (0,0), (1,0), (0,1), (1,1)
    out.append(fault("marg_lower_dual_infeasible", S, "Q", {**sf, "y": ["3", "-2", "0", "0"]}, R,
                     "y = (3, -2, 0, 0): y.q = 6/5 - 6/5 = 0 = l, but (y^T M) at cell (0, 0) is 3 > c = 0",
                     reason_recheck="dual_infeasible"))
    out.append(fault("marg_lower_dual_suboptimal", S, "Q", {**sf, "y": ["-1", "0", "0", "0"]}, R,
                     "y = (-1, 0, 0, 0): dual feasible (y^T M <= c), but y.q = -2/5 != l = 0",
                     reason_recheck="dual_value"))
    out.append(fault("marg_lower_attain_not_optimal", S, "Q", {**sf, "p_star": ["1/5", "2/5", "1/5", "1/5"]}, R,
                     "p_star = (1/5, 2/5, 1/5, 1/5) matches both tables and is nonnegative, but c.p_star = 1/5 != l",
                     reason_recheck="attain_value"))
    out.append(fault("marg_lower_attain_off_tables", S, "Q", {**sf, "p_star": ["1/5", "2/5", "2/5", "0"]}, R,
                     "p_star = (1/5, 2/5, 2/5, 0): nonnegative, sums to 1, c.p_star = 0 = l, but P(A = 0) = 3/5 "
                     "!= 2/5", reason_recheck="attain_invalid"))
    out.append(fault("marg_lower_attain_negative", S, "Q",
                     {**tm, "p_star": ["1/10", "-1/10", "-1/10", "2/5", "3/10", "3/10", "1/10", "0"]}, R,
                     "three_margins_lower.json with p_star moved along e000 - e100 - e010 + e110 by 1/10: every "
                     "margin, the sum and c.p_star = 0 kept, two cells negative", reason_recheck="attain_invalid"))
    out.append(fault("marg_lower_bound_too_low", S, "Q", {**sf, "l": "-1/5"}, R,
                     "l = -1/5 below the sharp bound 0, witnesses untouched: y.q = 0 != l and c.p_star = 0 != l",
                     reason_recheck="bound_mismatch"))
    out.append(fault("marg_lower_table_not_distribution", S, "Q",
                     {**sf, "tables": [["2/5", "2/5"], sf["tables"][1]]}, ["schema", "recheck"],
                     "the first table sums to 4/5", reason_schema="must be nonnegative and sum to one",
                     reason_recheck="malformed"))
    return out


# ---------------------------------------------------------------- conditions no earlier fault breaks alone (0c)
def corpus(d: str, name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((PY / "corpus" / d / f"{name}.json").read_text(encoding="utf-8"))["data"]
    return out


# the re-check's named reason per fault (a substring of its FAIL line), where `add` is given none
ALONE_REASONS = {
    "lp_opt_x_infeasible": "witness x feasible with c.x = v", "lp_opt_x_suboptimal": "witness x feasible with c.x = v",
    "lp_opt_y_infeasible": "y >= 0, y^T A >= c, b.y = v", "lp_opt_y_suboptimal": "y >= 0, y^T A >= c, b.y = v",
    "lp_inf_y_negative": "Farkas: y >= 0, y^T A >= 0, b.y < 0", "lp_inf_ya_negative": "Farkas: y >= 0, y^T A >= 0, b.y < 0",
    "lp_unb_ray_negative": "ray: r >= 0, A r <= 0, c.r > 0", "lp_unb_ray_zero": "ray: r >= 0, A r <= 0, c.r > 0",
    "coop_member_v_empty_negative": "v(empty coalition) = 0",
    "game_mixed_sigma_scaled": "mixture is a probability vector", "game_eps_sigma_scaled": "mixture is a probability vector",
    "game_dominated_mu_scaled": "the witness mixture is a distribution",
    "game_undominated_beta_scaled": "the witness belief is a distribution",
    "game_correlated_pi_scaled": "pi is a correlated equilibrium", "game_zs_not_zero_sum": "zero-sum",
    "game_zs_sigma_scaled": "the witness pair is mixed", "game_zs_guarantee0": "player 0's mixture guarantees at least v",
    "game_zs_guarantee1": "player 1's mixture holds player 0 to at most v",
    "game_accept_box_inverted": "the box is non-empty", "game_reject_box_inverted": "the box is non-empty",
    "game_abstain_yes_out_of_box": "u_yes lies in the box", "game_abstain_yes_not_eq": "p is an equilibrium under u_yes",
    "game_abstain_no_out_of_box": "u_no lies in the box", "game_abstain_no_is_eq": "p is not an equilibrium under u_no",
    "game_pareto_q_worse_for_one": "the witness q Pareto-dominates p",
    "game_pareto_q_equals_p": "the witness q Pareto-dominates p",
    "vote_nocond_ballot_repeat": "every ballot ranks all n alternatives once",
    "vote_copeland_ballot_repeat": "every ballot ranks all n alternatives once",
    "vote_borda_ballot_repeat": "every ballot ranks all n alternatives once",
    "vote_manip_ballot_repeat": "every ballot ranks all n alternatives once",
    "vote_notmanip_ballot_repeat": "every ballot ranks all n alternatives once",
    "vote_notmanip_tiebreak_not_ranking": "the tie-break order is a ranking of all n alternatives",
    "vote_notmanip_voter_out_of_range": "the voter is an index of the profile",
    "arrow_no_empty": "no step derives the empty clause",
    "mod_cond_tau_negative": "malformed: tau", "mod_cond_lower_not_exact": "bound_mismatch: L reported",
    "mod_cond_upper_not_exact": "bound_mismatch: U reported", "mod_contrast_tau_negative": "malformed: tau",
    "mod_contrast_bound_not_exact": "bound_mismatch: L1 reported",
}
# faults the decoder refuses (a form condition): the named SchemaError text
ALONE_SCHEMA = {"mod_cond_tau_negative": "tau must be nonnegative", "mod_contrast_tau_negative": "tau must be nonnegative"}


def alone_faults() -> list[tuple[Fault, dict[str, Any]]]:
    """One fault per condition that no earlier fault breaks alone (python/faults/conditions.toml), outside F0."""
    out: list[tuple[Fault, dict[str, Any]]] = []
    R = ["kernel", "recheck"]

    def add(fid: str, spec: str, data: dict[str, Any], why: str, reason: str, by: list[str] | None = None) -> None:
        reason = reason or ALONE_REASONS[fid]
        extra = {"reason_schema": ALONE_SCHEMA[fid]} if fid in ALONE_SCHEMA else {}
        out.append(fault(fid, spec, "B" if spec.startswith("B.") else "Q", data,
                         (["schema", "recheck"] if fid in ALONE_SCHEMA else by or R), why, reason_recheck=reason,
                         **extra))

    # F1 linear programs: max x1 + x2 on x1 + 2 x2 <= 4, 3 x1 + x2 <= 6; optimum 14/5 at (8/5, 6/5), dual (2/5, 1/5)
    lp = {"A": [["1", "2"], ["3", "1"]], "b": ["4", "6"], "c": ["1", "1"], "x": ["8/5", "6/5"], "y": ["2/5", "1/5"],
          "v": "14/5"}
    add("lp_opt_x_infeasible", "Q.lp_optimal", {**lp, "x": ["14/5", "0"]},
        "x = (14/5, 0): c.x = v, but 3 x1 + x2 = 42/5 > 6; y and v are the true dual and optimum", "")
    add("lp_opt_y_infeasible", "Q.lp_optimal", {**lp, "y": ["7/10", "0"]},
        "y = (7/10, 0) >= 0 with b.y = 14/5 = v, but A^T y = (7/10, 7/5) is below c = (1, 1) in x1", "")
    add("lp_opt_x_suboptimal", "Q.lp_optimal", {**lp, "x": ["0", "0"]},
        "true claim (v = 14/5 is the optimum) with x = 0: feasible, c.x = 0 != v", "")
    add("lp_opt_y_suboptimal", "Q.lp_optimal", {**lp, "y": ["1", "1"]},
        "true claim with y = (1, 1): dual feasible (A^T y = (4, 3) >= c), b.y = 10 != v", "")
    inf = {"A": [["1"], ["-1"], ["1"]], "b": ["-1", "0", "5"], "y": ["1", "0", "0"]}
    add("lp_inf_y_negative", "Q.lp_infeasible", {**inf, "y": ["2", "0", "-1"]},
        "x <= -1, -x <= 0, x <= 5 is infeasible; y = (2, 0, -1) has y^T A = 1 >= 0 and b.y = -7 < 0, only y >= 0 "
        "fails", "")
    add("lp_inf_ya_negative", "Q.lp_infeasible", {**inf, "y": ["1", "2", "0"]},
        "the same system with y = (1, 2, 0): y >= 0 and b.y = -1 < 0, but y^T A = -1", "")
    ub = corpus("lp", "unbounded_ray")
    add("lp_unb_ray_negative", "Q.lp_unbounded", {**ub, "r": ["-1", "2"]},
        "unbounded_ray.json with r = (-1, 2): A r = (-3, -5) <= 0 and c.r = 1 > 0, but r_0 < 0", "")
    add("lp_unb_ray_zero", "Q.lp_unbounded", {**ub, "r": ["0", "0"]},
        "unbounded_ray.json with r = 0: r >= 0 and A r <= 0 hold, c.r = 0 is not > 0", "")

    # F1-coop: v(empty) = -1 leaves every coalition, the empty one included, unblocked
    cv = corpus("coop", "convex_shapley_in_core")
    add("coop_member_v_empty_negative", "Q.coop_core_member", {**cv, "v": ["-1"] + cv["v"][1:]},
        "convex_shapley_in_core.json with v(empty) = -1: efficient and unblocked (x(empty) = 0 >= -1), only "
        "v(empty) = 0 fails", "")

    # F1-marg
    up = corpus("marginal", "sixty_forty_upper")
    add("marg_upper_dual_infeasible", "Q.marg_upper", {**up, "y": ["1", "0", "0", "0"]},
        "y = (1, 0, 0, 0): y.q = 2/5 = u, but (y^T M) at cell (1, 1) is 0 < c = 1", "dual_infeasible")
    add("marg_upper_dual_suboptimal", "Q.marg_upper", {**up, "y": ["0", "0", "1", "1"]},
        "y = (0, 0, 1, 1): y^T M = 1 >= c on every cell, y.q = 1 != u = 2/5", "dual_value")
    add("marg_upper_attain_not_optimal", "Q.marg_upper", {**up, "p_star": ["0", "3/5", "2/5", "0"]},
        "p_star the lower attainer (0, 3/5, 2/5, 0): in the class, c.p_star = 0 != u", "attain_value")
    tu = corpus("marginal", "three_margins_upper")
    pu = [q(v) for v in tu["p_star"]]
    t = max(pu[1], pu[2]) + F(1, 10)
    pu2 = [pu[0] + t, pu[1] - t, pu[2] - t, pu[3] + t] + pu[4:]
    add("marg_upper_attain_negative", "Q.marg_upper", {**tu, "p_star": [e(v) for v in pu2]},
        f"three_margins_upper.json with p_star moved along e000 - e100 - e010 + e110 by {t}: every margin, the sum "
        f"and c.p_star kept, cells 1 and 2 negative", "attain_invalid")
    out.append(fault("marg_upper_table_not_distribution", "Q.marg_upper", "Q",
                     {**up, "tables": [["2/5", "2/5"], up["tables"][1]]}, ["schema", "recheck"],
                     "the first table sums to 4/5", reason_schema="must be nonnegative and sum to one",
                     reason_recheck="malformed"))
    ab = corpus("marginal", "sixty_forty_abstain")
    add("marg_verdict_lower_dual_off", "Q.marg_verdict", {**ab, "y_lower": ["-1", "0", "0", "0"]},
        "sixty_forty_abstain.json with y_lower = (-1, 0, 0, 0): dual feasible, y_lower.q = -2/5 != L; the upper "
        "certificate and the verdict are untouched", "dual_value")
    add("marg_verdict_upper_dual_off", "Q.marg_verdict", {**ab, "y_upper": ["0", "0", "1", "1"]},
        "sixty_forty_abstain.json with y_upper = (0, 0, 1, 1): dual feasible, y_upper.q = 1 != U", "dual_value")
    ni = corpus("marginal", "xor_nonidentified")
    neg = ["3/8", "-1/8", "-1/8", "3/8", "-1/8", "3/8", "3/8", "-1/8"]
    add("marg_nonid_p_negative", "Q.marg_nonidentified", {**ni, "p": neg},
        "p moved by 1/8 along the three-way interaction (-1)^(a+b+c): every pair table and the sum kept, four cells "
        "negative; c.p = -1/8 != c.p_prime", "attain_invalid")
    add("marg_nonid_p_off_tables", "Q.marg_nonidentified", {**ni, "p": ["1/2", "0", "0", "0", "0", "1/4", "1/4", "0"]},
        "p nonnegative, sums to 1, c.p = 0 != c.p_prime, but P(X = 0, Y = 0) = 1/2 != 1/4", "attain_invalid")
    add("marg_nonid_p_prime_negative", "Q.marg_nonidentified", {**ni, "p_prime": neg},
        "p_prime moved along the three-way interaction: tables and sum kept, four cells negative", "attain_invalid")
    add("marg_nonid_p_prime_off_tables", "Q.marg_nonidentified",
        {**ni, "p_prime": ["0", "0", "0", "0", "0", "1/2", "1/4", "1/4"]},
        "p_prime nonnegative, sums to 1, c.p_prime = 1/4 != c.p, but P(X = 0, Y = 0) = 0 != 1/4", "attain_invalid")

    # F2 games (profiles indexed with the last player fastest)
    bos = corpus("games", "bos_mixed")
    add("game_mixed_sigma_scaled", "Q.game_mixed_nash", {**bos, "sigma": [["8/9", "4/9"], bos["sigma"][1]]},
        "battle of the sexes with sigma_0 scaled by 4/3 (sums to 4/3): every deviation inequality, homogeneous in "
        "sigma_0, still holds; sigma_0 is not a distribution", "")
    rps = corpus("games", "rps_eps")
    add("game_eps_sigma_scaled", "Q.game_eps_nash", {**rps, "sigma": [["1/4", "1/8", "1/8"], rps["sigma"][1]]},
        "rps_eps.json with sigma_0 halved (sums to 1/2): every deviation gains at most eps = 1/4, sigma_0 is not "
        "a distribution", "")
    md = corpus("games", "mixture_dominates")
    add("game_dominated_mu_scaled", "Q.game_dominated", {**md, "mu": ["1", "0", "1"]},
        "mixture_dominates.json with mu = (1, 0, 1) (sums to 2): it beats row 1 strictly everywhere, but is not a "
        "distribution", "")
    mu = corpus("games", "mixture_undominated")
    add("game_undominated_beta_scaled", "Q.game_undominated", {**mu, "beta": ["4/3", "2/3", "0", "0", "0", "0"]},
        "mixture_undominated.json with beta doubled (sums to 2): a is still a best response, beta is not a "
        "distribution", "")
    ch = corpus("games", "chicken_correlated")
    add("game_correlated_pi_scaled", "Q.game_correlated", {**ch, "pi": ["0", "2/3", "2/3", "2/3"]},
        "chicken_correlated.json with pi doubled (sums to 2): every incentive constraint, homogeneous in pi, still "
        "holds; pi is not a distribution", "")
    mp = corpus("games", "matching_pennies_value")
    add("game_zs_not_zero_sum", "Q.game_zero_sum_value", {**mp, "u": [mp["u"][0], ["0"] + mp["u"][1][1:]]},
        "matching_pennies_value.json with u_1 at (heads, heads) set to 0: the guarantees (player 0's payoffs) are "
        "untouched, u_1 = -u_0 fails there", "")
    add("game_zs_sigma_scaled", "Q.game_zero_sum_value", {**mp, "sigma": [["1", "1"], mp["sigma"][1]]},
        "sigma_0 = (1, 1) (sums to 2): both guarantees hold at v = 0, sigma_0 is not a distribution", "")
    add("game_zs_guarantee0", "Q.game_zero_sum_value", {**mp, "sigma": [["1", "0"], mp["sigma"][1]]},
        "sigma_0 = heads: against tails player 0 gets -1 < v = 0; sigma_1 still holds player 0 to 0", "")
    add("game_zs_guarantee1", "Q.game_zero_sum_value", {**mp, "sigma": [mp["sigma"][0], ["1", "0"]]},
        "sigma_1 = heads: player 0's heads gets 1 > v = 0; sigma_0 still guarantees 0", "")
    da = corpus("games", "pd_interval_defect_accept")
    add("game_accept_box_inverted", "Q.game_interval_accept",
        {**da, "lo": [["5"] + da["lo"][0][1:], da["lo"][1]]},
        "pd_interval_defect_accept.json with lo_0 at (C, C) = 5 > hi = 3; the deviations from (D, D) never read "
        "(C, C)", "")
    cr = corpus("games", "pd_interval_cooperate_reject")
    add("game_reject_box_inverted", "Q.game_interval_reject",
        {**cr, "lo": [cr["lo"][0][:3] + ["2"], cr["lo"][1]]},
        "pd_interval_cooperate_reject.json with lo_0 at (D, D) = 2 > hi = 1; the winning deviation from (C, C) "
        "does not read (D, D)", "")
    ca = corpus("games", "pd_interval_cooperate_abstain")
    add("game_abstain_yes_out_of_box", "Q.game_interval_abstain",
        {**ca, "u_yes": [ca["u_yes"][0][:3] + ["0"], ca["u_yes"][1]]},
        "u_yes_0 at (D, D) = 0 below lo = 1; (C, C) stays an equilibrium of u_yes (it never reads (D, D))", "")
    add("game_abstain_yes_not_eq", "Q.game_interval_abstain", {**ca, "u_yes": ca["u_no"]},
        "u_yes = u_no = hi: in the box, but (C, C) is not an equilibrium of it", "")
    add("game_abstain_no_out_of_box", "Q.game_interval_abstain",
        {**ca, "u_no": [ca["u_no"][0][:3] + ["9"], ca["u_no"][1]]},
        "u_no_0 at (D, D) = 9 above hi = 1; (C, C) stays a non-equilibrium of u_no", "")
    add("game_abstain_no_is_eq", "Q.game_interval_abstain", {**ca, "u_no": ca["u_yes"]},
        "u_no = u_yes = lo: in the box, but (C, C) is an equilibrium of it", "")
    pdd = corpus("games", "pd_equilibrium_pareto_dominated")
    add("game_pareto_q_worse_for_one", "Q.game_pareto_dominated", {**pdd, "q": [0, 1]},
        "q = (C, D) against p = (D, D): player 1 gets 5 > 1, player 0 gets 0 < 1", "")
    add("game_pareto_q_equals_p", "Q.game_pareto_dominated", {**pdd, "q": [1, 1]},
        "q = p = (D, D): weakly better for both, strictly better for none", "")

    # F3 voting
    np_ = corpus("voting", "condorcet_paradox_no_winner")
    add("vote_nocond_ballot_repeat", "Q.vote_no_condorcet", {**np_, "ballots": [[0, 1, 2], [1, 2, 0], [2, 2, 1]]},
        "Condorcet's paradox with the third ballot (2, 2, 1): not a ranking; the defeaters are untouched", "")
    cp = corpus("voting", "copeland_tie")
    add("vote_copeland_ballot_repeat", "Q.vote_copeland", {**cp, "ballots": [[0, 1, 2], [1, 0, 0]]},
        "copeland_tie.json with the second ballot (1, 0, 0): not a ranking", "")
    bd = corpus("voting", "borda_vs_condorcet_borda")
    add("vote_borda_ballot_repeat", "Q.vote_borda", {**bd, "ballots": [[0, 1, 2], [1, 2, 2]]},
        "borda_vs_condorcet_borda.json with the second ballot (1, 2, 2): not a ranking", "")
    bm = corpus("voting", "borda_manipulation")
    add("vote_manip_ballot_repeat", "Q.vote_manipulable", {**bm, "ballots": [[0, 1, 2], [1, 0, 2], [1, 1, 2]]},
        "borda_manipulation.json with the third ballot (1, 1, 2): not a ranking", "")
    bn = corpus("voting", "borda_voter1_not_manipulable")
    add("vote_notmanip_ballot_repeat", "Q.vote_not_manipulable", {**bn, "ballots": [[0, 1, 2], [1, 0, 2], [1, 1, 2]]},
        "borda_voter1_not_manipulable.json with the third ballot (1, 1, 2): not a ranking", "")
    add("vote_notmanip_tiebreak_not_ranking", "Q.vote_not_manipulable", {**bn, "tiebreak": [0, 0, 1]},
        "tie-break order (0, 0, 1): not a ranking, so the rule is not resolute as stated", "")
    add("vote_notmanip_voter_out_of_range", "Q.vote_not_manipulable", {**bn, "voter": 3},
        "voter 3 of a three-voter profile: the claim requires the voter to exist", "")

    # F3b: the Arrow proof with its empty-clause step removed
    ar = corpus("sat", "arrow_2x3")
    add("arrow_no_empty", "B.arrow_base", {**ar, "lrat": ar["lrat"][:-1]},
        "arrow_2x3 with the step deriving the empty clause removed; every other step still checks", "")

    # F4 moderation
    mc = corpus("moderation", "dose_cond_accept")
    add("mod_cond_tau_negative", "Q.mod_conditional", {**mc, "tau": "-1"},
        "dose_cond_accept.json with tau = -1: the bounds are untouched and the verdict (tau < L) is still accept; "
        "only tau >= 0 fails", "")
    add("mod_cond_lower_not_exact", "Q.mod_conditional", {**mc, "L": "31/8"},
        "L = 31/8 in place of the exact 4: still above tau = 7/2, so the verdict accept is unchanged", "")
    add("mod_cond_upper_not_exact", "Q.mod_conditional", {**mc, "U": "5"},
        "U = 5 in place of the exact 4: the verdict accept is unchanged", "")
    mt = corpus("moderation", "dose_contrast_accept")
    add("mod_contrast_tau_negative", "Q.mod_contrast", {**mt, "tau": "-1/2"},
        "dose_contrast_accept.json with tau = -1/2: the bounds are untouched, the verdict accept is unchanged", "")
    add("mod_contrast_bound_not_exact", "Q.mod_contrast", {**mt, "L1": "15/4"},
        "L1 = 15/4 in place of the exact 4: L1 - U2 = 3/4 still exceeds tau, the verdict is unchanged", "")
    return out


# ---------------------------------------------------------------- write
HEAD = ("# Planted faults for {what} (python/gen_f0_faults.py writes this file).\n"
        "# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's message\n"
        "# (schema: the SchemaError text; recheck: a FAIL line of {rc}; the kernel verdict is REJECT).\n"
        "# The conditions each fault breaks: python/faults/conditions.toml. tools/f0_faults.py runs every layer.\n")


def toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def manifest(head: str, faults: list[tuple[Fault, dict[str, Any]]]) -> str:
    lines = [head]
    for ent, _ in faults:
        lines.append("[[fault]]")
        for k, v in ent.items():
            if isinstance(v, list):
                lines.append(f"{k} = [" + ", ".join(toml_str(x) for x in v) + "]")
            else:
                lines.append(f"{k} = {toml_str(str(v))}")
        lines.append("")
    return "\n".join(lines)


def outputs() -> dict[Path, str]:
    out: dict[Path, str] = {}
    for d, fs, what, rc in ((OUT_F0, f0_faults(), "the F0 certificates", "python/check_certs.py"),
                            (OUT_MARG, marg_faults(), "Q.marg_lower", "python/check_marginal.py --certs"),
                            (OUT_ALONE, alone_faults(), "the conditions no earlier fault broke alone (step 0c)",
                             "the family's re-check, custodes_cert.api.PY_RECHECKS")):
        for ent, cert in fs:
            out[d / ent["file"]] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        out[d / "faults.toml"] = manifest(HEAD.format(what=what, rc=rc), fs)
    return out


def main(argv: list[str]) -> int:
    outs = outputs()
    stale = [p for p, t in outs.items() if not p.is_file() or p.read_text(encoding="utf-8") != t]
    if "--check" in argv:
        for p in stale:
            print(f"stale: {p.relative_to(PY.parent)}")
        return 1 if stale else 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(outs[p])
    print(f"{len(outs)} files, {len(stale)} written")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
