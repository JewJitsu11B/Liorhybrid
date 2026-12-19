//! F0: exact linear algebra over Q and Q(i), the Lorentz spinor map, finite monoids.
//! Conditions as in `lean/Custodes/Matrix/{Basic,Rank,Transport}.lean`, `Algebra/Lorentz.lean`,
//! `Finite/Monoid.lean`; for `Q.det` and `Q.nullity` the claim is also decided directly (elimination).
use super::util::*;
use custodes_core::{Q, QI};
use num_traits::{One, Zero};

/// `Q.unique_solve`: `A x = b` and `B A = 1` (a left inverse makes the solution unique).
pub fn unique_solve(d: &D) -> R<()> {
    let (a, b, x, rhs) = (mq(d, "A")?, mq(d, "B")?, vq(d, "x")?, vq(d, "b")?);
    let m = x.len();
    let ax = mat_vec(&a, &x);
    if let Some(i) = (0..rhs.len()).find(|&i| ax[i] != rhs[i]) {
        return fail("not_a_solution", format!("(A x)[{i}] = {}, b[{i}] = {}", ax[i], rhs[i]));
    }
    if let Some(w) = first_diff(&mat_mul(&b, &a, m), &eye(m)) {
        return fail("not_left_inverse", format!("B A != 1 at {w}"));
    }
    Ok(())
}

/// `Q.inverse`: `A B = 1`.
pub fn inverse(d: &D) -> R<()> {
    let (a, b) = (mq(d, "A")?, mq(d, "B")?);
    let n = a.len();
    if let Some(w) = first_diff(&mat_mul(&a, &b, n), &eye(n)) {
        return fail("not_inverse", format!("A B != 1 at {w}"));
    }
    Ok(())
}

fn unit_lower_q(l: &[Vec<Q>]) -> R<()> {
    for (i, r) in l.iter().enumerate() {
        if !r[i].is_one() || r[i + 1..].iter().any(|x| !x.is_zero()) {
            return fail("L_not_unit_lower", format!("row {i}"));
        }
    }
    Ok(())
}

/// `Q.det`: `P A = L U` (P from the swaps, applied in order), L unit lower, U upper, and the product of
/// U's diagonal is `(-1)^swaps d`; then det A is recomputed by elimination and must equal `d`.
pub fn det(d: &D) -> R<()> {
    let (a, l, u, dv) = (mq(d, "A")?, mq(d, "L")?, mq(d, "U")?, q(d, "d")?);
    let n = a.len();
    let mut pi: Vec<usize> = (0..n).collect();
    let mut k = 0;
    if let Some(sw) = d.get("swaps") {
        for p in list(sw, "swaps")? {
            let ij = natsv(p, "swaps")?;
            pi.swap(ij[0], ij[1]);
            k += 1;
        }
    }
    let pa: Vec<Vec<Q>> = pi.iter().map(|&r| a[r].clone()).collect();
    unit_lower_q(&l)?;
    if let Some((i, j)) = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).find(|&(i, j)| !u[i][j].is_zero()) {
        return fail("U_not_upper", format!("U[{i}][{j}] = {}", u[i][j]));
    }
    if let Some(w) = first_diff(&mat_mul(&l, &u, n), &pa) {
        return fail("not_LU_factorization", format!("L U != P A at {w}"));
    }
    let diag = (0..n).fold(Q::one(), |s, i| s * &u[i][i]);
    let signed = if k % 2 == 0 { dv.clone() } else { -dv.clone() };
    if diag != signed {
        return fail("det_mismatch", format!("prod diag U = {diag}, but (-1)^{k} d = {signed}"));
    }
    let direct = super::util::det(&a);
    if direct != dv {
        return fail("det_mismatch", format!("det A = {direct} by elimination, certificate says {dv}"));
    }
    Ok(())
}

/// `Q.posdef`: `A = L diag(dv) Lᵀ`, L unit lower, every pivot > 0.
pub fn posdef_q(d: &D) -> R<()> {
    let (a, l, dv) = (mq(d, "A")?, mq(d, "L")?, vq(d, "dv")?);
    let n = a.len();
    unit_lower_q(&l)?;
    let ld: Vec<Vec<Q>> = l.iter().map(|r| r.iter().zip(&dv).map(|(x, p)| x * p).collect()).collect();
    let lt: Vec<Vec<Q>> = (0..n).map(|j| l.iter().map(|r| r[j].clone()).collect()).collect();
    if let Some(w) = first_diff(&mat_mul(&ld, &lt, n), &a) {
        return fail("not_LDL", format!("L D Lᵀ != A at {w}"));
    }
    if let Some((i, p)) = dv.iter().enumerate().find(|(_, p)| **p <= Q::zero()) {
        return fail("pivot_not_positive", format!("dv[{i}] = {p}"));
    }
    Ok(())
}

/// `Q.nullity`: `A N = 0`, `P N = 1`, `R (A Q) = 1`, `k + r = n`; then rank A is recomputed and must be r.
pub fn nullity(d: &D) -> R<()> {
    let (a, nm, pm, qm, rm) = (mq(d, "A")?, mq(d, "N")?, mq(d, "P")?, mq(d, "Q")?, mq(d, "R")?);
    let (k, r) = (nat(d, "k")?, nat(d, "r")?);
    let n = a.len();
    if k + r != n {
        return fail("rank_nullity", format!("k + r = {} != n = {n}", k + r));
    }
    if let Some(w) = first_diff(&mat_mul(&a, &nm, k), &vec![vec![Q::zero(); k]; n]) {
        return fail("N_not_in_kernel", format!("A N != 0 at {w}"));
    }
    if let Some(w) = first_diff(&mat_mul(&pm, &nm, k), &eye(k)) {
        return fail("N_not_independent", format!("P N != 1 at {w}"));
    }
    let aq = mat_mul(&a, &qm, r);
    if let Some(w) = first_diff(&mat_mul(&rm, &aq, r), &eye(r)) {
        return fail("AQ_not_independent", format!("R (A Q) != 1 at {w}"));
    }
    let rk = rank(&a);
    if rk != r {
        return fail("rank_mismatch", format!("rank A = {rk} by elimination, certificate says r = {r}"));
    }
    Ok(())
}

/// `Q.singular`: `x != 0` and `A x = 0`.
pub fn singular(d: &D) -> R<()> {
    let (a, x) = (mq(d, "A")?, vq(d, "x")?);
    if x.iter().all(Zero::is_zero) {
        return fail("x_zero", "the kernel vector is 0");
    }
    let ax = mat_vec(&a, &x);
    if let Some(i) = (0..ax.len()).find(|&i| !ax[i].is_zero()) {
        return fail("x_not_in_kernel", format!("(A x)[{i}] = {}", ax[i]));
    }
    Ok(())
}

/// `QI.unitary`: `A Aᴴ = 1`.
pub fn unitary(d: &D) -> R<()> {
    let a = mqi(d, "A")?;
    let n = a.len();
    if let Some(w) = first_diff(&cmat_mul(&a, &cherm(&a), n), &ceye(n)) {
        return fail("not_unitary", format!("A Aᴴ != 1 at {w}"));
    }
    Ok(())
}

/// `QI.posdef`: `A = L diag(dv) Lᴴ`, L unit lower, every pivot real and > 0.
pub fn posdef_qi(d: &D) -> R<()> {
    let (a, l, dv) = (mqi(d, "A")?, mqi(d, "L")?, list(get(d, "dv")?, "dv")?);
    let dv: Vec<QI> =
        dv.iter().map(|z| custodes_cert::dec_qi(z).map_err(|e| format!("malformed: {}", e.0))).collect::<R<_>>()?;
    let n = a.len();
    for (i, r) in l.iter().enumerate() {
        if !(r[i].re.is_one() && r[i].im.is_zero()) || r[i + 1..].iter().any(|x| !x.is_zero()) {
            return fail("L_not_unit_lower", format!("row {i}"));
        }
    }
    let ld: Vec<Vec<QI>> = l.iter().map(|r| r.iter().zip(&dv).map(|(x, p)| cmul(x, p)).collect()).collect();
    if let Some(w) = first_diff(&cmat_mul(&ld, &cherm(&l), n), &a) {
        return fail("not_LDL", format!("L D Lᴴ != A at {w}"));
    }
    if let Some((i, p)) = dv.iter().enumerate().find(|(_, p)| !(p.im.is_zero() && p.re > Q::zero())) {
        return fail("pivot_not_positive_real", format!("dv[{i}] = {p}"));
    }
    Ok(())
}

fn qi(re: i64, im: i64) -> QI {
    QI::new(Q::from_integer(re.into()), Q::from_integer(im.into()))
}

/// `σ'₀ = 1, σ'₁ = σx, σ'₂ = σy, σ'₃ = σz` (Lean `Custodes.Lorentz.σ'`).
fn sigma(mu: usize) -> Vec<Vec<QI>> {
    match mu {
        0 => vec![vec![qi(1, 0), qi(0, 0)], vec![qi(0, 0), qi(1, 0)]],
        1 => vec![vec![qi(0, 0), qi(1, 0)], vec![qi(1, 0), qi(0, 0)]],
        2 => vec![vec![qi(0, 0), qi(0, -1)], vec![qi(0, 1), qi(0, 0)]],
        _ => vec![vec![qi(1, 0), qi(0, 0)], vec![qi(0, 0), qi(-1, 0)]],
    }
}

/// `QI.spin`: `det M = 1`; `Λᵀ η Λ = η`; `Λ₀₀ > 0`; `det Λ = 1`; `Λ_{μν} = ½ tr(σ'_μ M σ'_ν Mᴴ)` for every
/// μ, ν. (The Lorentz conditions follow from the last two for any M in SL(2); they are checked first so a
/// non-Lorentz Λ is refused for the condition it breaks.)
pub fn spin(d: &D) -> R<()> {
    let (m, lam) = (mqi(d, "M")?, mq(d, "L")?);
    let det_m = &cmul(&m[0][0], &m[1][1]) - &cmul(&m[0][1], &m[1][0]);
    if !(det_m.re.is_one() && det_m.im.is_zero()) {
        return fail("det_not_one", format!("det M = {det_m}"));
    }
    let eta: Vec<Vec<Q>> = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| {
                    if i != j {
                        Q::zero()
                    } else if i == 0 {
                        Q::one()
                    } else {
                        -Q::one()
                    }
                })
                .collect()
        })
        .collect();
    let lt: Vec<Vec<Q>> = (0..4).map(|j| lam.iter().map(|r| r[j].clone()).collect()).collect();
    if let Some(w) = first_diff(&mat_mul(&mat_mul(&lt, &eta, 4), &lam, 4), &eta) {
        return fail("not_lorentz", format!("Lᵀ η L != η at {w}"));
    }
    if lam[0][0] <= Q::zero() {
        return fail("not_orthochronous", format!("L[0][0] = {} <= 0", lam[0][0]));
    }
    let dl = super::util::det(&lam);
    if !dl.is_one() {
        return fail("not_proper", format!("det L = {dl}"));
    }
    let mh = cherm(&m);
    let half = Q::new(1.into(), 2.into());
    for mu in 0..4 {
        for nu in 0..4 {
            let inner = cmat_mul(&cmat_mul(&m, &sigma(nu), 2), &mh, 2);
            let t = cmat_mul(&sigma(mu), &inner, 2);
            let tr = cadd(&t[0][0], &t[1][1]);
            let want = QI::new(&tr.re * &half, &tr.im * &half);
            if want != QI::real(lam[mu][nu].clone()) {
                return fail(
                    "lambda_mismatch",
                    format!("L[{mu}][{nu}] = {}, but ½ tr(σ_{mu} M σ_{nu} Mᴴ) = {want}", lam[mu][nu]),
                );
            }
        }
    }
    Ok(())
}

/// `Fin.monoid`: `T` associative, `e` a two-sided identity.
pub fn monoid(d: &D) -> R<()> {
    let t: Vec<Vec<usize>> = list(get(d, "T")?, "T")?.iter().map(|r| natsv(r, "T")).collect::<R<_>>()?;
    let e = nat(d, "e")?;
    let n = t.len();
    for a in 0..n {
        if t[e][a] != a || t[a][e] != a {
            return fail("not_identity", format!("e = {e}: T(e, {a}) = {}, T({a}, e) = {}", t[e][a], t[a][e]));
        }
    }
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                if t[t[a][b]][c] != t[a][t[b][c]] {
                    return fail("not_associative", format!("T(T({a}, {b}), {c}) != T({a}, T({b}, {c}))"));
                }
            }
        }
    }
    Ok(())
}
