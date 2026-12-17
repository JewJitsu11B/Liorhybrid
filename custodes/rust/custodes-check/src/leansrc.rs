//! Read data literals (nerves, paths, SU(n) tables) from the custodes Lean sources, so that Rust
//! computes from exactly what the kernel checked rather than from a retyped copy.
use custodes_core::{Cochain, Mat, Nerve, Step, QI, SU};
use regex::Regex;
use std::collections::HashMap;
use std::path::Path;

fn read(root: &Path, rel: &str) -> Result<String, String> {
    std::fs::read_to_string(root.join(rel)).map_err(|e| format!("{rel}: {e}"))
}

const EX: &str = "lean/Custodes/Algebra/NonAbelianExamples.lean";
const LIE: &str = "lean/Custodes/Algebra/NonAbelianLieExamples.lean";

/// The 3×3 torus nerve (`torus`).
pub fn torus(root: &Path) -> Result<Nerve, String> {
    let ex = read(root, EX)?;
    let m =
        Regex::new(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩").unwrap().captures(&ex).ok_or("torus not found")?;
    let pair = Regex::new(r"\((\d+), (\d+)\)").unwrap();
    let tri = Regex::new(r"\((\d+), (\d+), (\d+)\)").unwrap();
    let n = |s: &str| s.parse::<usize>().unwrap();
    let edges = pair.captures_iter(&m[1]).map(|c| (n(&c[1]), n(&c[2]))).collect();
    let tris = tri.captures_iter(&m[2]).map(|c| (n(&c[1]), n(&c[2]), n(&c[3]))).collect();
    Ok(Nerve { n: 9, edges, tris })
}

/// A path `def <name> : List (Fin 9 × Bool) := [...]`, searched in both example files.
pub fn path(root: &Path, name: &str) -> Result<Vec<Step>, String> {
    let re = Regex::new(&format!(r"def {} : List \(Fin 9 × Bool\) := \[(.*?)\]", regex::escape(name))).unwrap();
    let step = Regex::new(r"\((\d+), (true|false)\)").unwrap();
    for f in [EX, LIE] {
        if let Some(m) = re.captures(&read(root, f)?) {
            return Ok(step.captures_iter(&m[1]).map(|c| (c[1].parse().unwrap(), &c[2] == "true")).collect());
        }
    }
    Err(format!("path {name} not found"))
}

/// The table `<name>_tbl` as an SU(n) cochain; every entry must pass the SU(n) check.
pub fn su_table(root: &Path, name: &str, n: usize) -> Result<Cochain<SU>, String> {
    let lie = read(root, LIE)?;
    let re = Regex::new(&format!(r"(?s)def {}_tbl : .*?:=\n  \[(.*?)\]\n\n", regex::escape(name))).unwrap();
    let body = re.captures(&lie).ok_or(format!("{name}_tbl not found"))?;
    let entry = Regex::new(r"(?s)\(\((\d+), (\d+)\), !!\[(.*?)\]\)").unwrap();
    let qi = Regex::new(r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩").unwrap();
    let rat = |s: &str| custodes_cert::dec_q(&serde_json::Value::String(s.into())).map_err(|e| e.to_string());
    let mut table = HashMap::new();
    for c in entry.captures_iter(&body[1]) {
        let rows = c[3]
            .split(';')
            .map(|row| {
                qi.captures_iter(row).map(|z| Ok(QI::new(rat(&z[1])?, rat(&z[2])?))).collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let m = Mat::from_rows(rows).map_err(|e| format!("{name} entry: {e:?}"))?;
        let g = SU::new(m).map_err(|_| format!("{name}({}, {}) is not in SU({n})", &c[1], &c[2]))?;
        table.insert((c[1].parse().unwrap(), c[2].parse().unwrap()), g);
    }
    Ok(Cochain { one: SU::one(n), table })
}
