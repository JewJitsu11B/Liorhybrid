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
pub const SPECS: [(&str, &str); 52] = [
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
    // coalitions on F1 (v0.1.8.1 step 5; custodes_cert/coop_specs.py)
    ("Q.coop_core_member", "Q"),
    ("Q.coop_core_empty", "Q"),
    // F4 moderation (v0.1.8.1 step 6; custodes_cert/specs_moderation.py)
    ("Q.mod_conditional", "Q"),
    ("Q.mod_contrast", "Q"),
    // F3 collective decision (v0.1.8.1 step 9; custodes_cert/specs_voting.py)
    ("Q.vote_condorcet_winner", "Q"),
    ("Q.vote_no_condorcet", "Q"),
    ("Q.vote_plurality", "Q"),
    ("Q.vote_borda", "Q"),
    ("Q.vote_copeland", "Q"),
    ("Q.vote_manipulable", "Q"),
    ("Q.vote_not_manipulable", "Q"),
    // minimal infeasibility on F1 (v0.1.8.1 step 10; custodes_cert/iis_specs.py)
    ("Q.lp_iis", "Q"),
    // marginal problems (v0.1.8.1 step 11; custodes_cert/specs_marginal.py)
    ("Q.marg_upper", "Q"),
    ("Q.marg_lower", "Q"),
    ("Q.marg_verdict", "Q"),
    ("Q.marg_nonidentified", "Q"),
    ("Q.marg_no_joint", "Q"),
    // F3b Boolean certificates, field B (v0.1.8.1 step 14; custodes_cert/specs_sat.py)
    ("B.sat_unsat", "B"),
    ("B.arrow_base", "B"),
    // evolutionary stability and exact potentials (custodes_cert/specs_evolution.py)
    ("Q.game_ess", "Q"),
    ("Q.game_not_ess", "Q"),
    ("Q.game_potential", "Q"),
    ("Q.game_no_potential", "Q"),
    // imaging (lean/Custodes/Imaging)
    ("Q.img_stack", "Q"),
    ("Q.img_grid", "Q"),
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
    if ok {
        Ok(())
    } else {
        err(format!("{k} must list one in-range strategy per player"))
    }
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
    player_key(data, s, "i", "a")
}

/// As `player`, reading the player from `who` and the strategy from `what`.
fn player_key(data: &Map<String, Value>, s: &[usize], who: &str, what: &str) -> Result<usize, SchemaError> {
    let i = nat(data, who)?;
    if i >= s.len() {
        return err(format!("{who} out of range"));
    }
    if nat(data, what)? >= s[i] {
        return err(format!("{what} out of range"));
    }
    Ok(s[i])
}

// ---------------------------------------------------------------------------------------------------
// Shape-only arms for the families of v0.1.8.1 (coalitions, moderation, collective decision, minimal
// infeasibility, marginal problems). Each mirrors
// its Python decoder: the FORM (keys, types, lengths, ranges a Lean literal could not represent faithfully,
// repeats a lookup would silently shadow), never the VALUES the claim is about (sums, signs of game values,
// majorities, permutations, whether a witness works). Those stay with the Lean kernel and the Python re-checks,
// so a corrupted value reaches the kernel and is REJECTed there.

/// A JSON integer (not a bool, not a float: floats are refused earlier) with lo <= v <= hi.
fn int_in(v: &Value, what: &str, lo: u64, hi: u64) -> Result<u64, SchemaError> {
    match v.as_u64() {
        Some(x) if (lo..=hi).contains(&x) => Ok(x),
        _ => err(format!("{what} must be an integer in [{lo}, {hi}], got {v}")),
    }
}

fn q_at(v: &Value, what: &str) -> Result<Q, SchemaError> {
    dec_q(v).map_err(|e| SchemaError(format!("{what}: {}", e.0)))
}

fn nonneg_q(v: &Value, what: &str) -> Result<Q, SchemaError> {
    let x = q_at(v, what)?;
    if x < Q::zero() {
        return err(format!("{what} must be nonnegative"));
    }
    Ok(x)
}

/// Coalitions: players `n` in 1..=8 and `v`, one exact rational per coalition bitmask (2^n entries).
const COOP_MAX_PLAYERS: u64 = 8;

fn coop_core(data: &Map<String, Value>) -> Result<usize, SchemaError> {
    let n = int_in(&data["n"], "n", 1, COOP_MAX_PLAYERS)? as usize;
    vec_of(data, "v", dec_q, 1 << n)?;
    Ok(n)
}

/// `lambda`: a nonempty list of [mask, weight], each mask an integer in [1, 2^n), masks distinct. The weights
/// are exact rationals of any sign (the kernel checks them).
fn coop_lambda(data: &Map<String, Value>, n: usize) -> Result<(), SchemaError> {
    let Some(l) = data["lambda"].as_array().filter(|l| !l.is_empty()) else {
        return err("lambda must be a nonempty list of [mask, weight] pairs");
    };
    let mut seen = std::collections::BTreeSet::new();
    for (k, p) in l.iter().enumerate() {
        let Some(p) = p.as_array().filter(|p| p.len() == 2) else {
            return err(format!("lambda[{k}] must be a [mask, weight] pair"));
        };
        let m = int_in(&p[0], &format!("lambda[{k}] mask"), 1, (1u64 << n) - 1)?;
        if !seen.insert(m) {
            return err(format!("lambda: mask {m} appears twice"));
        }
        q_at(&p[1], &format!("lambda[{k}] weight"))?;
    }
    Ok(())
}

/// Moderation: points `n` in 1..=12, at most 32 observations per stratum.
const MOD_MAX_POINTS: u64 = 12;
const MOD_MAX_OBS: usize = 32;

/// "inf" or a canonical nonnegative rational.
fn ext_nonneg(v: &Value, what: &str) -> Result<(), SchemaError> {
    if v.as_str() == Some("inf") {
        return Ok(());
    }
    nonneg_q(v, what).map(|_| ())
}

fn mod_stratum(v: &Value, n: usize, what: &str) -> Result<(), SchemaError> {
    let Some(o) = v.as_object() else { return err(format!("{what} must be an object with d, pts, vals")) };
    keys(o, &["d", "pts", "vals"], &[]).map_err(|e| SchemaError(format!("{what}: {}", e.0)))?;
    let Some(d) = o["d"].as_array().filter(|d| d.len() == n) else {
        return err(format!("{what}.d must be an {n} x {n} table"));
    };
    for row in d {
        let Some(row) = row.as_array().filter(|r| r.len() == n) else {
            return err(format!("{what}.d must be an {n} x {n} table"));
        };
        for e in row {
            ext_nonneg(e, &format!("{what}.d entry"))?;
        }
    }
    let (Some(pts), Some(vals)) = (o["pts"].as_array(), o["vals"].as_array()) else {
        return err(format!("{what}: pts and vals must be lists"));
    };
    if pts.is_empty() || pts.len() != vals.len() || pts.len() > MOD_MAX_OBS {
        return err(format!("{what}: pts and vals must be lists of equal length in [1, {MOD_MAX_OBS}]"));
    }
    for p in pts {
        int_in(p, &format!("{what}.pts entry"), 0, n as u64 - 1)?;
    }
    for x in vals {
        nonneg_q(x, &format!("{what}.vals entry"))?;
    }
    Ok(())
}

/// `n`, `x` < n, `tau` >= 0 and the verdict, shared by both moderation claims. Returns n.
fn mod_common(data: &Map<String, Value>) -> Result<usize, SchemaError> {
    let n = int_in(&data["n"], "n", 1, MOD_MAX_POINTS)?;
    int_in(&data["x"], "x", 0, n - 1)?;
    nonneg_q(&data["tau"], "tau")?;
    if !matches!(data["verdict"].as_str(), Some("accept" | "reject" | "abstain")) {
        return err(format!("verdict must be one of accept, reject, abstain, got {}", data["verdict"]));
    }
    Ok(n as usize)
}

/// Collective decision: alternatives `n` in 1..=6 (the not-manipulable claim enumerates n! ballots), 1 to 100
/// voters after expanding `counts` (100 is also the bound on the voter index; the dictator must be a voter).
const VOTE_MAX_ALTS: u64 = 6;
const VOTE_MAX_VOTERS: u64 = 100;

/// A list of at most n alternatives, each an integer in [0, n) (an alternative out of range would be read
/// modulo n as a `Fin n` literal). Whether it is a permutation is the kernel's question.
fn vote_alts(v: &Value, n: u64, what: &str, distinct: bool) -> Result<(), SchemaError> {
    let Some(l) = v.as_array().filter(|l| l.len() as u64 <= n) else {
        return err(format!("{what} must be a list of at most n = {n} alternatives"));
    };
    let mut seen = std::collections::BTreeSet::new();
    for a in l {
        let a = int_in(a, &format!("{what} entry"), 0, n - 1)?;
        if distinct && !seen.insert(a) {
            return err(format!("{what}: an alternative appears twice"));
        }
    }
    Ok(())
}

/// `n`, `ballots` (1 to 100) and the optional `counts` (one integer >= 0 per ballot, 1 to 100 in all).
fn vote_profile(data: &Map<String, Value>) -> Result<u64, SchemaError> {
    let n = int_in(&data["n"], "n", 1, VOTE_MAX_ALTS)?;
    let Some(bs) = data["ballots"].as_array().filter(|b| (1..=VOTE_MAX_VOTERS as usize).contains(&b.len())) else {
        return err(format!("ballots must be a list of 1 to {VOTE_MAX_VOTERS} ballots"));
    };
    for (k, b) in bs.iter().enumerate() {
        vote_alts(b, n, &format!("ballots[{k}]"), false)?;
    }
    if let Some(c) = data.get("counts") {
        let Some(c) = c.as_array().filter(|c| c.len() == bs.len()) else {
            return err("counts must give one multiplicity per ballot");
        };
        let mut total = 0;
        for (k, x) in c.iter().enumerate() {
            total += int_in(x, &format!("counts[{k}]"), 0, VOTE_MAX_VOTERS)?;
        }
        if total > VOTE_MAX_VOTERS {
            return err(format!("counts expand to {total} voters; at most {VOTE_MAX_VOTERS} are allowed"));
        }
        if total < 1 {
            return err("counts expand to 0 voters; at least 1 is needed");
        }
    }
    Ok(n)
}

/// `defeaters`: 1 to n pairs [x, d] of alternatives, the x distinct (a lookup reads the first entry only).
/// Completeness and d != x are the kernel's (`defeatersOfList` sends a missing x to itself).
fn vote_defeaters(data: &Map<String, Value>, n: u64) -> Result<(), SchemaError> {
    let Some(l) = data["defeaters"].as_array().filter(|l| (1..=n as usize).contains(&l.len())) else {
        return err(format!("defeaters must be a list of 1 to n = {n} [x, d] pairs"));
    };
    let mut seen = std::collections::BTreeSet::new();
    for (k, p) in l.iter().enumerate() {
        let Some(p) = p.as_array().filter(|p| p.len() == 2) else {
            return err(format!("defeaters[{k}] must be an [x, d] pair"));
        };
        let x = int_in(&p[0], &format!("defeaters[{k}] x"), 0, n - 1)?;
        int_in(&p[1], &format!("defeaters[{k}] d"), 0, n - 1)?;
        if !seen.insert(x) {
            return err("defeaters: an alternative has two entries (the second would be silently ignored)");
        }
    }
    Ok(())
}

/// The number of voters of a profile `vote_profile` accepts: the sum of `counts`, else one per ballot.
fn vote_voters(data: &Map<String, Value>) -> u64 {
    match data.get("counts").and_then(Value::as_array) {
        Some(c) => c.iter().filter_map(Value::as_u64).sum(),
        None => data["ballots"].as_array().map_or(0, |b| b.len() as u64),
    }
}

/// The manipulation claims: `rule`, `dictator` (a voter) exactly for the dictator rule, `tiebreak`, `voter`.
fn vote_manip(data: &Map<String, Value>, n: u64) -> Result<(), SchemaError> {
    let rule = data["rule"].as_str();
    if !matches!(rule, Some("plurality" | "borda" | "copeland" | "dictator")) {
        return err(format!("rule must be one of plurality, borda, copeland, dictator, got {}", data["rule"]));
    }
    if (rule == Some("dictator")) != data.contains_key("dictator") {
        return err("the key dictator must be present exactly when rule is dictator");
    }
    if let Some(j) = data.get("dictator") {
        int_in(j, "dictator", 0, vote_voters(data).saturating_sub(1))?;
    }
    vote_alts(&data["tiebreak"], n, "tiebreak", false)?;
    int_in(&data["voter"], "voter", 0, VOTE_MAX_VOTERS - 1)?;
    Ok(())
}

/// Minimal infeasibility (`iis_specs.decode_rows`): a nonempty list of row indices, each an integer in [0, m),
/// strictly increasing (so distinct). Returns how many. Whether the rows are infeasible and each one needed is
/// the kernel's question.
fn iis_rows(data: &Map<String, Value>, m: usize) -> Result<usize, SchemaError> {
    let Some(rs) = data["rows"].as_array().filter(|r| !r.is_empty()) else {
        return err("rows must be a nonempty list of row indices");
    };
    let mut prev: Option<u64> = None;
    for (k, r) in rs.iter().enumerate() {
        let Some(r) = r.as_u64().filter(|&r| (r as usize) < m) else {
            return err(format!("rows[{k}] must be an integer in [0, {m}), got {r}"));
        };
        if let Some(p) = prev.filter(|&p| r <= p) {
            return err(format!("rows must be strictly increasing (rows[{k}] = {r} after {p})"));
        }
        prev = Some(r);
    }
    Ok(rs.len())
}

/// `points` (`iis_specs.decode_points`): one vector of n exact rationals per listed row, in the same order.
fn iis_points(data: &Map<String, Value>, k: usize, n: usize) -> Result<(), SchemaError> {
    let Some(ps) = data["points"].as_array().filter(|p| p.len() == k) else {
        return err(format!("points must list one point per row of rows ({k} points)"));
    };
    for (i, p) in ps.iter().enumerate() {
        let Some(p) = p.as_array() else { return err(format!("points[{i}]: vector must be a list")) };
        if p.len() != n {
            return err(format!("points[{i}]: expected length {n}, got {}", p.len()));
        }
        for x in p {
            q_at(x, &format!("points[{i}]"))?;
        }
    }
    Ok(())
}

/// Marginal problems (`specs_marginal`): at most 10 variables of arity 1 to 64, at most 1024 joint cells, 1 to
/// 32 scopes.
const MARG_MAX_VARS: usize = 10;
const MARG_MAX_ARITY: u64 = 64;
const MARG_MAX_CELLS: usize = 1024;
const MARG_MAX_SCOPES: usize = 32;
const MARG_VERDICTS: [&str; 3] = ["accept", "reject", "abstain"];

/// `vars`, `scopes`, `tables` (`specs_marginal._common` and `check_shape`). Returns (k, c): the number of
/// marginal cells (all tables together) and of joint cells. The tables being nonnegative and summing to one is
/// refused by the Python decoder (`check_shape`), so it is mirrored here: it is the stated input of the
/// problem, not the claim. Whether the tables agree with each other is the claim (`Q.marg_no_joint`) and is
/// left to the kernel.
fn marg_common(data: &Map<String, Value>) -> Result<(usize, usize), SchemaError> {
    let (Some(ar), Some(sc), Some(tb)) =
        (data["vars"].as_array(), data["scopes"].as_array(), data["tables"].as_array())
    else {
        return err("vars, scopes and tables must be lists");
    };
    let ar = ar
        .iter()
        .map(|a| int_in(a, "an arity", 1, MARG_MAX_ARITY).map(|a| a as usize))
        .collect::<Result<Vec<_>, _>>()?;
    let mut scopes: Vec<Vec<usize>> = Vec::with_capacity(sc.len());
    for s in sc {
        let Some(s) = s.as_array() else { return err("each scope must be a list of variables") };
        scopes.push(
            s.iter()
                .map(|v| int_in(v, "a scope variable", 0, MARG_MAX_VARS as u64 - 1).map(|v| v as usize))
                .collect::<Result<_, _>>()?,
        );
    }
    let mut tables: Vec<Vec<Q>> = Vec::with_capacity(tb.len());
    for (i, t) in tb.iter().enumerate() {
        let Some(t) = t.as_array() else { return err(format!("tables[{i}]: vector must be a list")) };
        tables.push(t.iter().map(|x| q_at(x, &format!("tables[{i}]"))).collect::<Result<_, _>>()?);
    }
    if !(1..=MARG_MAX_VARS).contains(&ar.len()) {
        return err(format!("vars must list 1 to {MARG_MAX_VARS} arities in [1, {MARG_MAX_ARITY}]"));
    }
    let c = ar.iter().fold(1usize, |p, &a| p.saturating_mul(a));
    if c > MARG_MAX_CELLS {
        return err(format!("the joint has {c} cells, more than {MARG_MAX_CELLS}"));
    }
    if !(1..=MARG_MAX_SCOPES).contains(&scopes.len()) {
        return err(format!("scopes must be a list of 1 to {MARG_MAX_SCOPES} scopes"));
    }
    for s in &scopes {
        let distinct = s.iter().collect::<std::collections::BTreeSet<_>>().len() == s.len();
        if s.is_empty() || !distinct || s.iter().any(|&v| v >= ar.len()) {
            return err(format!("scope {s:?} must list distinct variables in range, at least one"));
        }
    }
    if tables.len() != scopes.len() {
        return err("one table per scope");
    }
    let mut k = 0;
    for (s, t) in scopes.iter().zip(&tables) {
        let cells: usize = s.iter().map(|&v| ar[v]).product();
        if t.len() != cells {
            return err(format!("the table of scope {s:?} must have {cells} cells"));
        }
        if t.iter().any(|x| *x < Q::zero()) || t.iter().fold(Q::zero(), |a, x| a + x) != Q::one() {
            return err(format!("the table of scope {s:?} must be nonnegative and sum to one"));
        }
        k += cells;
    }
    Ok((k, c))
}

/// Check `data` against the spec `spec_id` (which must be known and belong to `field`).
// ---------------------------------------------------------------- F3b Boolean certificates (field B)
// Shape only, as `custodes_cert/specs_sat.py` decodes: literals nonzero, every variable in 1..=nvars, step ids
// strictly increasing and above the input clause count (above 0 for B.arrow_base, whose CNF Lean generates), every
// hint a positive id below its own step, and the size limits. Whether a step is a RUP consequence, whether a hint
// names a clause that exists and whether the empty clause is derived is the kernel's (`Rup.check`); this CLI does
// not check RUP.
const SAT_MAX_VARS: u64 = 1 << 20;
const SAT_MAX_CLAUSES: usize = 1_000_000;
const SAT_MAX_STEPS: usize = 1_000_000;
const SAT_MAX_LITS: usize = 20_000_000;
const SAT_MAX_HINTS: usize = 50_000_000;
const SAT_MAX_STEP_ID: u64 = (1 << 63) - 1;
const ARROW_MAX_VOTERS: u64 = 3;
const ARROW_MAX_ALTS: u64 = 3;

/// One clause: a list of nonzero integers whose variables lie in 1..=nvars. Adds its length to `lits`.
fn sat_clause(v: &Value, nvars: u64, what: &str, lits: &mut usize) -> Result<(), SchemaError> {
    let Some(l) = v.as_array() else { return err(format!("{what} must be a list of literals")) };
    *lits += l.len();
    if *lits > SAT_MAX_LITS {
        return err(format!("more than {SAT_MAX_LITS} literals in all"));
    }
    for x in l {
        let Some(x) = x.as_i64() else { return err(format!("{what}: literal {x} is not an integer")) };
        if x == 0 {
            return err(format!("{what}: literal 0 (0 ends a DIMACS clause; it is never a literal)"));
        }
        if x.unsigned_abs() > nvars {
            return err(format!("{what}: variable {} outside 1..{nvars}", x.unsigned_abs()));
        }
    }
    Ok(())
}

/// The steps `[[id, [literals], [hints]], ...]`: 1 to SAT_MAX_STEPS of them, ids strictly increasing from above
/// `floor`, hints positive and below their own step.
fn sat_lrat(data: &Map<String, Value>, nvars: u64, floor: u64, lits: &mut usize) -> Result<(), SchemaError> {
    let Some(steps) = data["lrat"].as_array().filter(|s| (1..=SAT_MAX_STEPS).contains(&s.len())) else {
        return err(format!("lrat must be a list of 1 to {SAT_MAX_STEPS} steps"));
    };
    let mut prev = floor;
    let mut hints = 0usize;
    for (k, s) in steps.iter().enumerate() {
        let Some(s) = s.as_array().filter(|s| s.len() == 3) else {
            return err(format!("lrat[{k}] must be [id, [literals], [hints]]"));
        };
        let id = match s[0].as_u64() {
            Some(id) if id > prev && id <= SAT_MAX_STEP_ID => id,
            _ => {
                let why = if k == 0 {
                    "the input clause count"
                } else {
                    "the previous step id: ids strictly increase, none is reused"
                };
                return err(format!("lrat[{k}]: step id {} must be an integer above {prev} ({why})", s[0]));
            }
        };
        sat_clause(&s[1], nvars, &format!("lrat[{k}] clause"), lits)?;
        let Some(hs) = s[2].as_array() else { return err(format!("lrat[{k}]: hints must be a list")) };
        hints += hs.len();
        if hints > SAT_MAX_HINTS {
            return err(format!("more than {SAT_MAX_HINTS} hints in all"));
        }
        for h in hs {
            match h.as_u64() {
                Some(h) if h > 0 && h < id => {}
                Some(h) if h >= id => {
                    return err(format!("lrat[{k}]: hint {h} does not refer to an earlier id than the step's own {id}"))
                }
                _ => return err(format!("lrat[{k}]: hint {h} must be a positive clause id (RUP only, no RAT)")),
            }
        }
        prev = id;
    }
    Ok(())
}

/// The variables of `Arrow.arrowCNF voters alts`: one per profile and unordered pair, (alts!)^voters * C(alts, 2).
fn arrow_nvars(voters: u64, alts: u64) -> u64 {
    let fact: u64 = (1..=alts).product();
    fact.pow(voters as u32) * (alts * alts.saturating_sub(1) / 2)
}

/// Evolutionary stability and exact potentials (`python/custodes_cert/specs_evolution.py`): a symmetric game is one
/// square table `A` of at most 16 strategies. Whether `x` is a mixture, the list of best replies is complete, the
/// factors fit or the loop fails to close is the kernel's question.
const EVO_MAX_STRATEGIES: usize = 16;

/// The table `A` and the mixture `x`. Returns the number of strategies.
fn evo_core(data: &Map<String, Value>) -> Result<usize, SchemaError> {
    let n = sq(data, "A", dec_q, None)?.len();
    if n > EVO_MAX_STRATEGIES {
        return err(format!("A must have 1 to {EVO_MAX_STRATEGIES} rows"));
    }
    vec_of(data, "x", dec_q, n)?;
    Ok(n)
}

/// `B`: at least one of the strategies 0 to n - 1, strictly increasing. Returns how many follow the first.
fn evo_replies(data: &Map<String, Value>, n: usize) -> Result<usize, SchemaError> {
    let listed: Option<Vec<u64>> = data["B"].as_array().and_then(|b| b.iter().map(Value::as_u64).collect());
    match listed {
        Some(b) if !b.is_empty() && b.windows(2).all(|w| w[0] < w[1]) && b[b.len() - 1] < n as u64 => Ok(b.len() - 1),
        _ => err(format!("B must list at least one of the strategies 0 to {}, strictly increasing", n - 1)),
    }
}

/// Imaging (`python/custodes_cert/specs_imaging.py`): at most 64 stages, 4096 weights in all stages together, 4096
/// cells on each axis and 32 levels; sizes up to 2^53 - 1, the largest whole number that every JSON reader keeps
/// exactly. Whether the bound, the labels, the verdict, the cells and the factors are right is the kernel's question.
const IMG_MAX_STAGES: u64 = 64;
const IMG_MAX_WEIGHTS: usize = 4096;
const IMG_MAX_CELLS: usize = 4096;
const IMG_MAX_LEVELS: usize = 32;
const IMG_MAX_SIZE: u64 = (1 << 53) - 1;

fn img_word(v: &Value, what: &str, words: &[&str]) -> Result<(), SchemaError> {
    match v.as_str() {
        Some(w) if words.contains(&w) => Ok(()),
        _ => err(format!("{what} must be one of {}, got {v}", words.join(", "))),
    }
}

fn img_list<'a>(data: &'a Map<String, Value>, k: &str, lo: usize, hi: usize) -> Result<&'a Vec<Value>, SchemaError> {
    match data[k].as_array() {
        Some(v) if (lo..=hi).contains(&v.len()) => Ok(v),
        _ => err(format!("{k} must be a list of {lo} to {hi} entries")),
    }
}

fn img_stack(data: &Map<String, Value>) -> Result<(), SchemaError> {
    let known = ["n", "d0", "kind", "e_source", "e", "L", "kernel", "U", "M", "t", "dominant", "scope", "verdict"];
    keys(data, &known, &[])?;
    let n = int_in(&data["n"], "n", 1, IMG_MAX_STAGES)? as usize;
    for (k, words) in [("kind", ["exact", "round", "other"]), ("e_source", ["proved", "declared", "measured"])] {
        for (i, w) in img_list(data, k, n, n)?.iter().enumerate() {
            img_word(w, &format!("{k}[{i}]"), &words)?;
        }
    }
    for k in ["e", "L"] {
        for (i, x) in img_list(data, k, n, n)?.iter().enumerate() {
            nonneg_q(x, &format!("{k}[{i}]"))?;
        }
    }
    let mut weights = 0;
    for (i, row) in img_list(data, "kernel", n, n)?.iter().enumerate() {
        let Some(row) = row.as_array() else { return err(format!("kernel[{i}] must be a list of weights")) };
        weights += row.len();
        for w in row {
            q_at(w, &format!("kernel[{i}]"))?;
        }
    }
    if weights > IMG_MAX_WEIGHTS {
        return err(format!("kernel holds more than {IMG_MAX_WEIGHTS} weights"));
    }
    for k in ["d0", "U", "M", "t"] {
        nonneg_q(&data[k], k)?;
    }
    int_in(&data["dominant"], "dominant", 0, IMG_MAX_STAGES - 1)?;
    img_word(&data["scope"], "scope", &["all_inputs", "listed_inputs"])?;
    img_word(&data["verdict"], "verdict", &["pass", "fail", "abstain"])
}

fn img_grid(data: &Map<String, Value>) -> Result<(), SchemaError> {
    keys(data, &["W", "H", "x0", "x1", "y0", "y1", "lw", "lh", "fx", "fy"], &[])?;
    for k in ["W", "H"] {
        int_in(&data[k], k, 1, IMG_MAX_SIZE)?;
    }
    for (lo, hi) in [("x0", "x1"), ("y0", "y1")] {
        let cells = img_list(data, lo, 1, IMG_MAX_CELLS)?.len();
        img_list(data, hi, cells, cells)?;
        for k in [lo, hi] {
            for (i, v) in img_list(data, k, cells, cells)?.iter().enumerate() {
                int_in(v, &format!("{k}[{i}]"), 0, IMG_MAX_SIZE)?;
            }
        }
    }
    let levels = img_list(data, "lw", 0, IMG_MAX_LEVELS)?.len();
    for k in ["lw", "lh"] {
        for (i, v) in img_list(data, k, levels, levels)?.iter().enumerate() {
            int_in(v, &format!("{k}[{i}]"), 1, IMG_MAX_SIZE)?;
        }
    }
    for k in ["fx", "fy"] {
        vec_of(data, k, dec_q, levels)?;
    }
    Ok(())
}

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
        "Q.game_ess" => {
            keys(data, &["A", "x", "B", "L", "dv"], &[])?;
            let n = evo_core(data)?;
            let m = evo_replies(data, n)?;
            mat(data, "L", dec_q, Some(m), Some(m))?;
            vec_of(data, "dv", dec_q, m)?;
        }
        "Q.game_not_ess" => {
            keys(data, &["A", "x", "y"], &[])?;
            let n = evo_core(data)?;
            vec_of(data, "y", dec_q, n)?;
        }
        "Q.game_potential" => {
            keys(data, &["s", "u", "pot", "p"], &[])?;
            let (s, profiles) = game_core(data)?;
            vec_of(data, "pot", dec_q, profiles)?;
            profile(data, "p", &s)?;
        }
        "Q.game_no_potential" => {
            keys(data, &["s", "u", "p", "i", "a", "j", "b"], &[])?;
            let (s, _) = game_core(data)?;
            profile(data, "p", &s)?;
            player(data, &s)?;
            player_key(data, &s, "j", "b")?;
        }
        "Q.coop_core_member" => {
            keys(data, &["n", "v", "x"], &[])?;
            let n = coop_core(data)?;
            vec_of(data, "x", dec_q, n)?;
        }
        "Q.coop_core_empty" => {
            keys(data, &["n", "v", "lambda"], &[])?;
            let n = coop_core(data)?;
            coop_lambda(data, n)?;
        }
        "Q.mod_conditional" => {
            keys(data, &["n", "x", "tau", "stratum", "L", "U", "verdict"], &[])?;
            let n = mod_common(data)?;
            mod_stratum(&data["stratum"], n, "stratum")?;
            nonneg_q(&data["L"], "L")?;
            ext_nonneg(&data["U"], "U")?;
        }
        "Q.mod_contrast" => {
            keys(data, &["n", "x", "tau", "strata", "L1", "U1", "L2", "U2", "verdict"], &[])?;
            let n = mod_common(data)?;
            let Some(st) = data["strata"].as_array().filter(|s| s.len() == 2) else {
                return err("strata must be a list of exactly two strata");
            };
            mod_stratum(&st[0], n, "strata[0]")?;
            mod_stratum(&st[1], n, "strata[1]")?;
            for k in ["L1", "L2"] {
                nonneg_q(&data[k], k)?;
            }
            for k in ["U1", "U2"] {
                ext_nonneg(&data[k], k)?;
            }
        }
        "Q.vote_condorcet_winner" => {
            keys(data, &["n", "ballots", "x"], &["counts"])?;
            let n = vote_profile(data)?;
            int_in(&data["x"], "x", 0, n - 1)?;
        }
        "Q.vote_no_condorcet" => {
            keys(data, &["n", "ballots", "defeaters"], &["counts"])?;
            let n = vote_profile(data)?;
            vote_defeaters(data, n)?;
        }
        "Q.vote_plurality" | "Q.vote_copeland" => {
            keys(data, &["n", "ballots", "winners"], &["counts"])?;
            let n = vote_profile(data)?;
            vote_alts(&data["winners"], n, "winners", true)?;
        }
        "Q.vote_borda" => {
            keys(data, &["n", "ballots", "winners"], &["counts", "scores"])?;
            let n = vote_profile(data)?;
            vote_alts(&data["winners"], n, "winners", true)?;
            if let Some(s) = data.get("scores") {
                let Some(s) = s.as_array().filter(|s| s.len() as u64 == n) else {
                    return err(format!("scores must list n = {n} integers"));
                };
                for (k, x) in s.iter().enumerate() {
                    int_in(x, &format!("scores[{k}]"), 0, VOTE_MAX_VOTERS * VOTE_MAX_ALTS)?;
                }
            }
        }
        "Q.vote_manipulable" => {
            keys(data, &["n", "ballots", "rule", "tiebreak", "voter", "misreport"], &["counts", "dictator"])?;
            let n = vote_profile(data)?;
            vote_manip(data, n)?;
            vote_alts(&data["misreport"], n, "misreport", false)?;
        }
        "Q.vote_not_manipulable" => {
            keys(data, &["n", "ballots", "rule", "tiebreak", "voter"], &["counts", "dictator"])?;
            let n = vote_profile(data)?;
            vote_manip(data, n)?;
        }
        "Q.lp_iis" => {
            keys(data, &["A", "b", "rows", "farkas", "points"], &[])?;
            let (m, n) = lp_core(data)?;
            let k = iis_rows(data, m)?;
            vec_of(data, "farkas", dec_q, m)?;
            iis_points(data, k, n)?;
        }
        "Q.marg_upper" => {
            keys(data, &["vars", "scopes", "tables", "c", "u", "y", "p_star"], &[])?;
            let (k, c) = marg_common(data)?;
            vec_of(data, "c", dec_q, c)?;
            q_at(&data["u"], "u")?;
            vec_of(data, "y", dec_q, k)?;
            vec_of(data, "p_star", dec_q, c)?;
        }
        "Q.marg_lower" => {
            keys(data, &["vars", "scopes", "tables", "c", "l", "y", "p_star"], &[])?;
            let (k, c) = marg_common(data)?;
            vec_of(data, "c", dec_q, c)?;
            q_at(&data["l"], "l")?;
            vec_of(data, "y", dec_q, k)?;
            vec_of(data, "p_star", dec_q, c)?;
        }
        "Q.marg_verdict" => {
            let req = [
                "vars", "scopes", "tables", "c", "tau", "L", "U", "y_lower", "p_lower", "y_upper", "p_upper", "verdict",
            ];
            keys(data, &req, &[])?;
            let (k, c) = marg_common(data)?;
            if !data["verdict"].as_str().is_some_and(|v| MARG_VERDICTS.contains(&v)) {
                return err(format!("verdict must be one of {MARG_VERDICTS:?}, got {}", data["verdict"]));
            }
            vec_of(data, "c", dec_q, c)?;
            for key in ["tau", "L", "U"] {
                q_at(&data[key], key)?;
            }
            for (y, p) in [("y_lower", "p_lower"), ("y_upper", "p_upper")] {
                vec_of(data, y, dec_q, k)?;
                vec_of(data, p, dec_q, c)?;
            }
        }
        "Q.marg_nonidentified" => {
            keys(data, &["vars", "scopes", "tables", "c", "p", "p_prime"], &[])?;
            let (_, c) = marg_common(data)?;
            vec_of(data, "c", dec_q, c)?;
            vec_of(data, "p", dec_q, c)?;
            vec_of(data, "p_prime", dec_q, c)?;
        }
        "Q.marg_no_joint" => {
            keys(data, &["vars", "scopes", "tables", "y"], &[])?;
            let (k, _) = marg_common(data)?;
            vec_of(data, "y", dec_q, k)?;
        }
        "B.sat_unsat" => {
            keys(data, &["nvars", "cnf", "lrat"], &[])?;
            let nvars = int_in(&data["nvars"], "nvars", 1, SAT_MAX_VARS)?;
            let Some(cnf) = data["cnf"].as_array().filter(|c| (1..=SAT_MAX_CLAUSES).contains(&c.len())) else {
                return err(format!("cnf must be a list of 1 to {SAT_MAX_CLAUSES} clauses"));
            };
            let mut lits = 0usize;
            for (k, c) in cnf.iter().enumerate() {
                sat_clause(c, nvars, &format!("cnf[{k}]"), &mut lits)?;
            }
            sat_lrat(data, nvars, cnf.len() as u64, &mut lits)?;
        }
        "B.arrow_base" => {
            keys(data, &["voters", "alts", "iia_mode", "lrat"], &[])?;
            let voters = int_in(&data["voters"], "voters", 1, ARROW_MAX_VOTERS)?;
            let alts = int_in(&data["alts"], "alts", 1, ARROW_MAX_ALTS)?;
            if data["iia_mode"].as_str() != Some("all") {
                return err(format!("iia_mode must be one of [\"all\"] (decision 1), got {}", data["iia_mode"]));
            }
            let mut lits = 0usize;
            sat_lrat(data, arrow_nvars(voters, alts).max(1), 0, &mut lits)?;
        }
        "Q.img_stack" => img_stack(data)?,
        "Q.img_grid" => img_grid(data)?,
        _ => unreachable!(),
    }
    Ok(())
}
