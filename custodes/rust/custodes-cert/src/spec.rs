//! Per-spec data checks, run by `Certificate::from_json` after the sha256 check.
//!
//! The sha256 only proves the file was not damaged: anyone can recompute it. These checks read the
//! data itself: the spec is known and matches the field, every required key is present and no
//! other key is, every scalar is a canonical exact encoding, every matrix and vector has the shape
//! the spec demands, and structural side conditions hold (unit lower triangular `L`, upper
//! triangular `U`, nonempty matrices, in-range indices). They mirror the Python decoders in
//! `custodes_cert/specs.py` and are stricter where the decoders were loose (unknown keys, the
//! diagonal of `L`, empty matrices).
//!
//! What they do NOT decide is whether the claim is true (A = L U, A B = 1, ...): that is the Lean
//! kernel's job (`custodiet cert check`), with the Rust re-check as an advisory second opinion.

use crate::{dec_q, dec_qi, SchemaError};
use custodes_core::{Q, QI};
use num_traits::{One, Zero};
use serde_json::{Map, Value};

/// The known spec ids, with their field. Keep in step with `SPECS` in `custodes_cert/specs.py`.
pub const SPECS: [(&str, &str); 27] = [
    ("Q.unique_solve", "Q"),
    ("Q.inverse", "Q"),
    ("Q.det", "Q"),
    ("Q.posdef", "Q"),
    ("Q.nullity", "Q"),
    ("Q.singular", "Q"),
    ("QI.unitary", "QI"),
    ("QI.posdef", "QI"),
    ("QI.spin", "QI"),
    ("Fin.monoid", "Fin"),
    ("Q.lp_optimal", "Q"),
    ("Q.lp_infeasible", "Q"),
    ("Q.lp_unbounded", "Q"),
    ("Q.game_pure_nash", "Q"),
    ("Q.game_no_pure_nash", "Q"),
    ("Q.game_mixed_nash", "Q"),
    ("Q.game_eps_nash", "Q"),
    ("Q.game_dominated", "Q"),
    ("Q.game_undominated", "Q"),
    ("Q.game_pareto_efficient", "Q"),
    ("Q.game_pareto_dominated", "Q"),
    ("Q.game_correlated", "Q"),
    ("Q.game_not_correlated", "Q"),
    ("Q.game_zero_sum_value", "Q"),
    ("Q.game_interval_accept", "Q"),
    ("Q.game_interval_reject", "Q"),
    ("Q.game_interval_abstain", "Q"),
];

/// Limits on a game certificate, as in `custodes_cert/specs.py` (the kernel sums over every profile).
const MAX_PLAYERS: usize = 6;
const MAX_PROFILES: usize = 4096;

fn err<T>(m: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError(m.into()))
}

fn keys(data: &Map<String, Value>, required: &[&str], optional: &[&str]) -> Result<(), SchemaError> {
    for k in required {
        if !data.contains_key(*k) {
            return err(format!("missing data key {k:?}"));
        }
    }
    for k in data.keys() {
        if !required.contains(&k.as_str()) && !optional.contains(&k.as_str()) {
            return err(format!("unknown data key {k:?}"));
        }
    }
    Ok(())
}

/// A matrix of `dec` scalars. `rows`/`cols` pin the shape when given. Never ragged.
fn mat<T>(
    data: &Map<String, Value>,
    k: &str,
    dec: fn(&Value) -> Result<T, SchemaError>,
    rows: Option<usize>,
    cols: Option<usize>,
) -> Result<Vec<Vec<T>>, SchemaError> {
    let Some(rs) = data[k].as_array() else { return err(format!("{k}: matrix must be a list of rows")) };
    if let Some(r) = rows {
        if rs.len() != r {
            return err(format!("{k}: expected {r} rows, got {}", rs.len()));
        }
    }
    let mut out = Vec::with_capacity(rs.len());
    let mut width = None;
    for row in rs {
        let Some(row) = row.as_array() else { return err(format!("{k}: matrix row is not a list")) };
        if *width.get_or_insert(row.len()) != row.len() {
            return err(format!("{k}: ragged matrix"));
        }
        if let Some(c) = cols {
            if row.len() != c {
                return err(format!("{k}: expected {c} columns, got {}", row.len()));
            }
        }
        out.push(
            row.iter().map(|x| dec(x).map_err(|e| SchemaError(format!("{k}: {}", e.0)))).collect::<Result<_, _>>()?,
        );
    }
    Ok(out)
}

/// A square, nonempty matrix (of side `n` when given).
fn sq<T>(
    data: &Map<String, Value>,
    k: &str,
    dec: fn(&Value) -> Result<T, SchemaError>,
    n: Option<usize>,
) -> Result<Vec<Vec<T>>, SchemaError> {
    let m = mat(data, k, dec, n, n)?;
    if m.is_empty() {
        return err(format!("{k}: empty matrix"));
    }
    if m.iter().any(|r| r.len() != m.len()) {
        return err(format!("{k} must be square"));
    }
    Ok(m)
}

fn vec_of<T>(
    data: &Map<String, Value>,
    k: &str,
    dec: fn(&Value) -> Result<T, SchemaError>,
    n: usize,
) -> Result<Vec<T>, SchemaError> {
    let Some(v) = data[k].as_array() else { return err(format!("{k}: vector must be a list")) };
    if v.len() != n {
        return err(format!("{k}: expected length {n}, got {}", v.len()));
    }
    v.iter().map(|x| dec(x).map_err(|e| SchemaError(format!("{k}: {}", e.0)))).collect()
}

fn nat(data: &Map<String, Value>, k: &str) -> Result<usize, SchemaError> {
    data[k].as_u64().map(|x| x as usize).ok_or_else(|| SchemaError(format!("{k} must be a non-negative integer")))
}

/// `L` unit lower triangular: ones on the diagonal, zeros above it.
fn unit_lower<T>(
    k: &str,
    m: &[Vec<T>],
    is_zero: impl Fn(&T) -> bool,
    is_one: impl Fn(&T) -> bool,
) -> Result<(), SchemaError> {
    for (i, r) in m.iter().enumerate() {
        if !is_one(&r[i]) {
            return err(format!("{k}[{i}][{i}] must be 1 ({k} is unit lower triangular)"));
        }
        if let Some(j) = (i + 1..r.len()).find(|&j| !is_zero(&r[j])) {
            return err(format!("{k}[{i}][{j}] must be 0 ({k} is unit lower triangular)"));
        }
    }
    Ok(())
}

fn upper<T>(k: &str, m: &[Vec<T>], is_zero: impl Fn(&T) -> bool) -> Result<(), SchemaError> {
    for (i, r) in m.iter().enumerate() {
        if let Some(j) = (0..i).find(|&j| !is_zero(&r[j])) {
            return err(format!("{k}[{i}][{j}] must be 0 ({k} is upper triangular)"));
        }
    }
    Ok(())
}

fn qz(x: &Q) -> bool {
    x.is_zero()
}
fn q1(x: &Q) -> bool {
    x.is_one()
}
fn qiz(z: &QI) -> bool {
    z.re.is_zero() && z.im.is_zero()
}
fn qi1(z: &QI) -> bool {
    z.re.is_one() && z.im.is_zero()
}

/// A linear program's data: `A` (m x n, m, n >= 1) and `b` (length m). Returns (m, n).
fn lp_core(data: &Map<String, Value>) -> Result<(usize, usize), SchemaError> {
    let a = mat(data, "A", dec_q, None, None)?;
    let (m, n) = (a.len(), a.first().map_or(0, Vec::len));
    if m == 0 || n == 0 {
        return err("A: empty matrix");
    }
    vec_of(data, "b", dec_q, m)?;
    Ok((m, n))
}

/// A game's data: `s` (1 to MAX_PLAYERS strategy counts, each >= 1, at most MAX_PROFILES profiles) and `u`
/// (one payoff table per player, one exact rational per profile). Returns (s, number of profiles).
fn game_core(data: &Map<String, Value>) -> Result<(Vec<usize>, usize), SchemaError> {
    game_core_key(data, "u")
}

/// As `game_core`, reading the payoff tables from `key` (`lo` for an interval game).
fn game_core_key(data: &Map<String, Value>, key: &str) -> Result<(Vec<usize>, usize), SchemaError> {
    let Some(sv) = data["s"].as_array().filter(|v| (1..=MAX_PLAYERS).contains(&v.len())) else {
        return err(format!("s must be a list of 1 to {MAX_PLAYERS} strategy counts"));
    };
    let mut s = Vec::with_capacity(sv.len());
    let mut profiles: usize = 1;
    for k in sv {
        let Some(k) = k.as_u64().filter(|&k| k >= 1 && k as usize <= MAX_PROFILES) else {
            return err("s: every strategy count must be an integer >= 1");
        };
        profiles = profiles.saturating_mul(k as usize);
        s.push(k as usize);
    }
    if profiles > MAX_PROFILES {
        return err(format!("the game has {profiles} profiles; at most {MAX_PROFILES} are allowed"));
    }
    mat(data, key, dec_q, Some(s.len()), Some(profiles))?;
    Ok((s, profiles))
}

/// A pure profile: one in-range strategy index per player.
fn profile(data: &Map<String, Value>, k: &str, s: &[usize]) -> Result<(), SchemaError> {
    let ok = data[k].as_array().is_some_and(|p| {
        p.len() == s.len() && p.iter().zip(s).all(|(x, &n)| x.as_u64().is_some_and(|x| (x as usize) < n))
    });
    if ok { Ok(()) } else { err(format!("{k} must list one in-range strategy per player")) }
}

/// A mixed profile: row i has s[i] exact rationals (the kernel checks that they form distributions).
fn mixed(data: &Map<String, Value>, s: &[usize]) -> Result<(), SchemaError> {
    let Some(rows) = data["sigma"].as_array().filter(|r| r.len() == s.len()) else {
        return err("sigma must give one probability list per player");
    };
    for (i, (row, &n)) in rows.iter().zip(s).enumerate() {
        let Some(row) = row.as_array().filter(|r| r.len() == n) else {
            return err(format!("sigma[{i}] must have {n} entries"));
        };
        for x in row {
            dec_q(x).map_err(|e| SchemaError(format!("sigma[{i}]: {}", e.0)))?;
        }
    }
    Ok(())
}

/// A player `i` and one of their strategies `a`. Returns s[i].
fn player(data: &Map<String, Value>, s: &[usize]) -> Result<usize, SchemaError> {
    let i = nat(data, "i")?;
    if i >= s.len() {
        return err("i out of range");
    }
    if nat(data, "a")? >= s[i] {
        return err("a out of range");
    }
    Ok(s[i])
}

/// Check `data` against the spec `spec_id` (which must be known and belong to `field`).
pub fn check_data(spec_id: &str, field: &str, data: &Map<String, Value>) -> Result<(), SchemaError> {
    let Some(&(_, want)) = SPECS.iter().find(|(s, _)| *s == spec_id) else {
        return err(format!("unknown spec_id {spec_id:?}"));
    };
    if field != want {
        return err(format!("field {field:?} does not match spec {spec_id} (expects {want:?})"));
    }
    match spec_id {
        "Q.unique_solve" => {
            keys(data, &["A", "B", "x", "b"], &[])?;
            let a = mat(data, "A", dec_q, None, None)?;
            let (n, m) = (a.len(), a.first().map_or(0, Vec::len));
            if n == 0 || m == 0 {
                return err("A: empty matrix");
            }
            mat(data, "B", dec_q, Some(m), Some(n))?;
            vec_of(data, "x", dec_q, m)?;
            vec_of(data, "b", dec_q, n)?;
        }
        "Q.inverse" => {
            keys(data, &["A", "B"], &[])?;
            let n = sq(data, "A", dec_q, None)?.len();
            sq(data, "B", dec_q, Some(n))?;
        }
        "Q.det" => {
            keys(data, &["A", "L", "U", "d"], &["swaps"])?;
            let n = sq(data, "A", dec_q, None)?.len();
            unit_lower("L", &sq(data, "L", dec_q, Some(n))?, qz, q1)?;
            upper("U", &sq(data, "U", dec_q, Some(n))?, qz)?;
            dec_q(&data["d"]).map_err(|e| SchemaError(format!("d: {}", e.0)))?;
            if let Some(sw) = data.get("swaps") {
                let Some(sw) = sw.as_array().filter(|s| !s.is_empty()) else {
                    return err("swaps must be a nonempty list (omit the key for no swaps)");
                };
                for p in sw {
                    let ok = p.as_array().is_some_and(|p| {
                        p.len() == 2
                            && matches!((p[0].as_u64(), p[1].as_u64()), (Some(i), Some(j)) if i < j && (j as usize) < n)
                    });
                    if !ok {
                        return err(format!("bad swap {p}: need [i, j] with 0 <= i < j < n"));
                    }
                }
            }
        }
        "Q.posdef" => {
            keys(data, &["A", "L", "dv"], &[])?;
            let n = sq(data, "A", dec_q, None)?.len();
            unit_lower("L", &sq(data, "L", dec_q, Some(n))?, qz, q1)?;
            vec_of(data, "dv", dec_q, n)?;
        }
        "Q.nullity" => {
            keys(data, &["A", "N", "P", "Q", "R", "k", "r"], &[])?;
            let n = sq(data, "A", dec_q, None)?.len();
            let (k, r) = (nat(data, "k")?, nat(data, "r")?);
            if k + r != n {
                return err(format!("k + r must equal n (rank-nullity): {k} + {r} != {n}"));
            }
            mat(data, "N", dec_q, Some(n), Some(k))?;
            mat(data, "P", dec_q, Some(k), Some(n))?;
            mat(data, "Q", dec_q, Some(n), Some(r))?;
            mat(data, "R", dec_q, Some(r), Some(n))?;
        }
        "Q.singular" => {
            keys(data, &["A", "x"], &[])?;
            let n = sq(data, "A", dec_q, None)?.len();
            let x = vec_of(data, "x", dec_q, n)?;
            if x.iter().all(qz) {
                return err("x must be nonzero");
            }
        }
        "QI.unitary" => {
            keys(data, &["A"], &[])?;
            sq(data, "A", dec_qi, None)?;
        }
        "QI.posdef" => {
            keys(data, &["A", "L", "dv"], &[])?;
            let n = sq(data, "A", dec_qi, None)?.len();
            unit_lower("L", &sq(data, "L", dec_qi, Some(n))?, qiz, qi1)?;
            vec_of(data, "dv", dec_qi, n)?;
        }
        "QI.spin" => {
            keys(data, &["M", "L"], &[])?;
            sq(data, "M", dec_qi, Some(2))?;
            sq(data, "L", dec_q, Some(4))?;
        }
        "Fin.monoid" => {
            keys(data, &["T", "e"], &[])?;
            let Some(t) = data["T"].as_array().filter(|t| !t.is_empty()) else {
                return err("T must be a non-empty table");
            };
            let n = t.len();
            for row in t {
                let ok = row
                    .as_array()
                    .is_some_and(|r| r.len() == n && r.iter().all(|v| v.as_u64().is_some_and(|v| (v as usize) < n)));
                if !ok {
                    return err("T must be an n x n table of integers in [0, n)");
                }
            }
            if data["e"].as_u64().is_none_or(|e| (e as usize) >= n) {
                return err("e out of range");
            }
        }
        "Q.lp_optimal" => {
            keys(data, &["A", "b", "c", "x", "y", "v"], &[])?;
            let (m, n) = lp_core(data)?;
            vec_of(data, "c", dec_q, n)?;
            vec_of(data, "x", dec_q, n)?;
            vec_of(data, "y", dec_q, m)?;
            dec_q(&data["v"]).map_err(|e| SchemaError(format!("v: {}", e.0)))?;
        }
        "Q.lp_infeasible" => {
            keys(data, &["A", "b", "y"], &[])?;
            let (m, _) = lp_core(data)?;
            vec_of(data, "y", dec_q, m)?;
        }
        "Q.lp_unbounded" => {
            keys(data, &["A", "b", "c", "x", "r"], &[])?;
            let (_, n) = lp_core(data)?;
            vec_of(data, "c", dec_q, n)?;
            vec_of(data, "x", dec_q, n)?;
            vec_of(data, "r", dec_q, n)?;
        }
        "Q.game_pure_nash" | "Q.game_pareto_efficient" => {
            keys(data, &["s", "u", "p"], &[])?;
            let (s, _) = game_core(data)?;
            profile(data, "p", &s)?;
        }
        "Q.game_no_pure_nash" => {
            keys(data, &["s", "u"], &[])?;
            game_core(data)?;
        }
        "Q.game_mixed_nash" => {
            keys(data, &["s", "u", "sigma"], &[])?;
            let (s, _) = game_core(data)?;
            mixed(data, &s)?;
        }
        "Q.game_eps_nash" => {
            keys(data, &["s", "u", "sigma", "eps"], &[])?;
            let (s, _) = game_core(data)?;
            mixed(data, &s)?;
            let eps = dec_q(&data["eps"]).map_err(|e| SchemaError(format!("eps: {}", e.0)))?;
            if eps < Q::zero() {
                return err("eps must be >= 0");
            }
        }
        "Q.game_dominated" => {
            keys(data, &["s", "u", "i", "a", "mu"], &[])?;
            let (s, _) = game_core(data)?;
            let k = player(data, &s)?;
            vec_of(data, "mu", dec_q, k)?;
        }
        "Q.game_undominated" => {
            keys(data, &["s", "u", "i", "a", "beta"], &[])?;
            let (s, profiles) = game_core(data)?;
            player(data, &s)?;
            vec_of(data, "beta", dec_q, profiles)?;
        }
        "Q.game_pareto_dominated" => {
            keys(data, &["s", "u", "p", "q"], &[])?;
            let (s, _) = game_core(data)?;
            profile(data, "p", &s)?;
            profile(data, "q", &s)?;
        }
        "Q.game_correlated" | "Q.game_not_correlated" => {
            keys(data, &["s", "u", "pi"], &[])?;
            let (_, profiles) = game_core(data)?;
            vec_of(data, "pi", dec_q, profiles)?;
        }
        "Q.game_zero_sum_value" => {
            keys(data, &["s", "u", "sigma", "v"], &[])?;
            let (s, _) = game_core(data)?;
            if s.len() != 2 {
                return err("a zero-sum value certificate needs exactly two players");
            }
            mixed(data, &s)?;
            dec_q(&data["v"]).map_err(|e| SchemaError(format!("v: {}", e.0)))?;
        }
        "Q.game_interval_accept" | "Q.game_interval_reject" => {
            keys(data, &["s", "lo", "hi", "p"], &[])?;
            let (s, profiles) = game_core_key(data, "lo")?;
            mat(data, "hi", dec_q, Some(s.len()), Some(profiles))?;
            profile(data, "p", &s)?;
        }
        "Q.game_interval_abstain" => {
            keys(data, &["s", "lo", "hi", "p", "u_yes", "u_no"], &[])?;
            let (s, profiles) = game_core_key(data, "lo")?;
            for k in ["hi", "u_yes", "u_no"] {
                mat(data, k, dec_q, Some(s.len()), Some(profiles))?;
            }
            profile(data, "p", &s)?;
        }
        _ => unreachable!(),
    }
    Ok(())
}
