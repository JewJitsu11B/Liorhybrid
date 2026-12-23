//! F1: linear programs `max c.x` over `A x <= b, x >= 0` (`lean/Custodes/Optimization/LP.lean`) and the
//! minimal infeasible subsystem (`Optimization/IIS.lean`).
use super::util::*;
use custodes_core::Q;
use num_traits::Zero;

/// `x >= 0` and `A x <= b`; when `skip` is a row index, that row is not required (IIS deletion points), and
/// when `only` is given, only its rows are.
fn feasible(a: &[Vec<Q>], b: &[Q], x: &[Q], only: Option<&[usize]>, skip: Option<usize>) -> Option<String> {
    if let Some((j, v)) = x.iter().enumerate().find(|(_, v)| **v < Q::zero()) {
        return Some(format!("x[{j}] = {v} < 0"));
    }
    let ax = mat_vec(a, x);
    (0..a.len())
        .filter(|i| only.is_none_or(|o| o.contains(i)) && Some(*i) != skip)
        .find(|&i| ax[i] > b[i])
        .map(|i| format!("row {i}: (A x)[{i}] = {} > b[{i}] = {}", ax[i], b[i]))
}

/// The Farkas condition of `checkInfeasible`: `y >= 0`, `yᵀ A >= 0`, `y.b < 0`.
fn farkas(a: &[Vec<Q>], b: &[Q], y: &[Q], n: usize) -> R<()> {
    if let Some((i, v)) = y.iter().enumerate().find(|(_, v)| **v < Q::zero()) {
        return fail("farkas_invalid", format!("y[{i}] = {v} < 0"));
    }
    let ya = vec_mat(y, a, n);
    if let Some(j) = (0..n).find(|&j| ya[j] < Q::zero()) {
        return fail("farkas_invalid", format!("(yᵀ A)[{j}] = {} < 0", ya[j]));
    }
    let yb = dot(y, b);
    if yb >= Q::zero() {
        return fail("farkas_invalid", format!("y.b = {yb} is not < 0"));
    }
    Ok(())
}

/// `Q.lp_optimal`: x primal feasible, y dual feasible (`y >= 0`, `yᵀ A >= c`), `c.x = v = b.y`.
pub fn optimal(d: &D) -> R<()> {
    let (a, b, c, x, y, v) = (mq(d, "A")?, vq(d, "b")?, vq(d, "c")?, vq(d, "x")?, vq(d, "y")?, q(d, "v")?);
    let n = c.len();
    if let Some(w) = feasible(&a, &b, &x, None, None) {
        return fail("primal_infeasible", w);
    }
    if let Some((i, t)) = y.iter().enumerate().find(|(_, t)| **t < Q::zero()) {
        return fail("dual_infeasible", format!("y[{i}] = {t} < 0"));
    }
    let ya = vec_mat(&y, &a, n);
    if let Some(j) = (0..n).find(|&j| ya[j] < c[j]) {
        return fail("dual_infeasible", format!("(yᵀ A)[{j}] = {} < c[{j}] = {}", ya[j], c[j]));
    }
    let cx = dot(&c, &x);
    if cx != v {
        return fail("objective_mismatch", format!("c.x = {cx}, v = {v}"));
    }
    let by = dot(&b, &y);
    if by != v {
        return fail("dual_objective_mismatch", format!("b.y = {by}, v = {v}"));
    }
    Ok(())
}

/// `Q.lp_infeasible`: a Farkas vector.
pub fn infeasible(d: &D) -> R<()> {
    let (a, b, y) = (mq(d, "A")?, vq(d, "b")?, vq(d, "y")?);
    let n = a[0].len();
    farkas(&a, &b, &y, n)
}

/// `Q.lp_unbounded`: x feasible, and an improving ray `r >= 0`, `A r <= 0`, `c.r > 0`.
pub fn unbounded(d: &D) -> R<()> {
    let (a, b, c, x, r) = (mq(d, "A")?, vq(d, "b")?, vq(d, "c")?, vq(d, "x")?, vq(d, "r")?);
    if let Some(w) = feasible(&a, &b, &x, None, None) {
        return fail("primal_infeasible", w);
    }
    if let Some((j, t)) = r.iter().enumerate().find(|(_, t)| **t < Q::zero()) {
        return fail("ray_invalid", format!("r[{j}] = {t} < 0"));
    }
    let ar = mat_vec(&a, &r);
    if let Some(i) = (0..ar.len()).find(|&i| ar[i] > Q::zero()) {
        return fail("ray_invalid", format!("(A r)[{i}] = {} > 0", ar[i]));
    }
    let cr = dot(&c, &r);
    if cr <= Q::zero() {
        return fail("ray_invalid", format!("c.r = {cr} is not > 0"));
    }
    Ok(())
}

/// `Q.lp_iis`: rows in range and distinct, the Farkas vector vanishes off the rows and is valid, and the
/// k-th point satisfies every listed row except the k-th (with `x >= 0`).
pub fn iis(d: &D) -> R<()> {
    let (a, b, y, rows) = (mq(d, "A")?, vq(d, "b")?, vq(d, "farkas")?, nats(d, "rows")?);
    let pts = mqv(get(d, "points")?, "points")?;
    let (m, n) = (a.len(), a[0].len());
    if let Some(r) = rows.iter().find(|&&r| r >= m) {
        return fail("row_out_of_range", format!("row {r} >= m = {m}"));
    }
    if (1..rows.len()).any(|k| rows[..k].contains(&rows[k])) {
        return fail("rows_repeated", format!("{rows:?}"));
    }
    if let Some(i) = (0..m).find(|i| !rows.contains(i) && !y[*i].is_zero()) {
        return fail("farkas_outside_rows", format!("farkas[{i}] = {} but row {i} is not listed", y[i]));
    }
    farkas(&a, &b, &y, n)?;
    if pts.len() != rows.len() {
        return fail("point_missing", format!("{} points for {} rows", pts.len(), rows.len()));
    }
    for (k, (r, x)) in rows.iter().zip(&pts).enumerate() {
        if x.len() != n {
            return fail("point_invalid", format!("points[{k}] has length {}, not {n}", x.len()));
        }
        if let Some(w) = feasible(&a, &b, x, Some(&rows), Some(*r)) {
            return fail("point_invalid", format!("points[{k}] (row {r} deleted): {w}"));
        }
    }
    Ok(())
}
