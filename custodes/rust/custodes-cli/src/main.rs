// `custodiet` command line (alias `custodes`). Exit codes everywhere: 0 accept/pass, 1 reject, 2 error. Anything but
// 0 must block a release. `--json` prints one JSON object per command for CI logs.
use custodes_cert::Certificate;
use custodes_check::{leansrc, Candidate, Checker, ExactRecheck, LeanKernel, Recheck, RecheckOutcome};
use serde_json::json;
use std::path::PathBuf;
use std::process::{exit, Command};

const USAGE: &str = "\
usage: custodiet [--root DIR] [--json] <command>

  selftest [OPTIONS]      full-system A/B test: install checks, then 11 known-correct certificates
                          and ~750 corrupted copies through every layer available; writes a
                          plain-English report (custodiet-selftest-report.md) saying what got
                          through, what was refused, and where and why anything misbehaved.
                          Same as --selftest. Run it right after installing:
                            pip install custodiet-scientiam && custodiet selftest
                          Options: --out DIR, --jobs N, --kernel, --no-kernel, --quiet
                          (the Lean layer runs when a built checkout is found; see --root)
  pyenv [--yes]           which Python is this; on 3.13t (free-threaded) explain why multithreaded
                          exact arithmetic needs 3.14t and offer to set up a 3.14t environment
                          (asks first; --yes skips the question). Changes nothing without a yes.
  cert validate FILE      the form: schema, sha256, then the data against its spec (known spec,
                          exact keys, canonical exact encodings, shapes, triangularity); no Lean needed
  cert recheck FILE       validate, then an independent exact re-check in Rust (advisory)
  cert check FILE         validate, then have the Lean kernel check it (needs elan and the
                          repository's Lean project); prints the checked declaration and its axioms
  gate GN [ARGS...]       run release gate GN (G1..G8) of the checkout, e.g.
                          custodiet gate G4 --target targets/custodes.toml
  example torus           Wilson loops of the SU(2) bundles on the 3x3 torus, from the Lean data

The checkout is found from --root, else $CUSTODES_ROOT, else by searching upwards from the
current directory for a folder holding gates/ and lean/.
exit: 0 accept, 1 reject, 2 error";

struct Opts {
    root: Option<PathBuf>,
    json: bool,
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Opts { root: std::env::var_os("CUSTODES_ROOT").map(PathBuf::from), json: false };
    loop {
        match args.first().map(String::as_str) {
            Some("--json") => {
                o.json = true;
                args.remove(0);
            }
            Some("--root") if args.len() > 1 => {
                o.root = Some(PathBuf::from(args.remove(1)));
                args.remove(0);
            }
            Some("--selftest") => {
                args[0] = "selftest".into();
                break;
            }
            Some("-h" | "--help") | None => {
                println!("{USAGE}");
                exit(if args.is_empty() { 2 } else { 0 });
            }
            _ => break,
        }
    }
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let code = match a.as_slice() {
        ["cert", "validate", f] => cert_validate(&o, f),
        ["cert", "recheck", f] => cert_recheck(&o, f),
        ["cert", "check", f] => cert_check(&o, f),
        ["gate", g, rest @ ..] => gate(&o, g, rest),
        ["example", "torus"] => example_torus(&o),
        ["selftest", rest @ ..] => py_module(&o, "custodes_cert.selftest", rest, true),
        ["pyenv", rest @ ..] => py_module(&o, "custodes_cert.pyenv", rest, false),
        _ => {
            eprintln!("{USAGE}");
            2
        }
    };
    exit(code);
}

fn report(o: &Opts, verdict: &str, mut fields: serde_json::Value, human: &str) -> i32 {
    let code = match verdict {
        "ACCEPT" | "PASS" => 0,
        "REJECT" | "FAIL" => 1,
        _ => 2,
    };
    if o.json {
        fields["verdict"] = verdict.into();
        println!("{fields}");
    } else {
        println!("{verdict} {human}");
    }
    code
}

fn root(o: &Opts) -> Result<PathBuf, String> {
    if let Some(r) = &o.root {
        return Ok(r.clone());
    }
    let mut d = std::env::current_dir().map_err(|e| e.to_string())?;
    loop {
        for cand in [d.clone(), d.join("custodes")] {
            if cand.join("gates").is_dir() && cand.join("lean").is_dir() {
                return Ok(cand);
            }
        }
        if !d.pop() {
            return Err("no Custodiet Scientiam checkout found; pass --root or set CUSTODES_ROOT".into());
        }
    }
}

fn load(f: &str) -> Result<Certificate, String> {
    let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
    Certificate::from_json(&text).map_err(|e| e.to_string())
}

fn cert_validate(o: &Opts, f: &str) -> i32 {
    match load(f) {
        Ok(c) => report(o, "PASS", json!({"file": f, "spec_id": c.spec_id, "sha256": c.sha256}), &format!("{f}: {} {}", c.spec_id, c.sha256)),
        // A malformed certificate is never a result: ERROR, not REJECT.
        Err(e) => report(o, "ERROR", json!({"file": f, "reason": e}), &format!("{f}: {e}")),
    }
}

fn cert_recheck(o: &Opts, f: &str) -> i32 {
    let c = match load(f) {
        Ok(c) => c,
        Err(e) => return report(o, "ERROR", json!({"file": f, "reason": e}), &format!("{f}: {e}")),
    };
    match ExactRecheck.recheck(&c) {
        RecheckOutcome::Agrees => report(o, "PASS", json!({"file": f, "spec_id": c.spec_id, "advisory": true}), &format!("{f}: {} agrees (advisory; not a certification)", c.spec_id)),
        RecheckOutcome::Disagrees(m) => report(o, "FAIL", json!({"file": f, "spec_id": c.spec_id, "reason": m}), &format!("{f}: {m}")),
        RecheckOutcome::Unsupported(m) => report(o, "ERROR", json!({"file": f, "spec_id": c.spec_id, "reason": m}), &format!("{f}: {m}")),
    }
}

fn cert_check(o: &Opts, f: &str) -> i32 {
    let c = match load(f) {
        Ok(c) => c,
        Err(e) => return report(o, "ERROR", json!({"file": f, "reason": e}), &format!("{f}: {e}")),
    };
    let r = match root(o) {
        Ok(r) => r,
        Err(e) => return report(o, "ERROR", json!({"file": f, "reason": e}), &e),
    };
    match LeanKernel::new(r).check(Candidate(c)) {
        Ok(cert) => {
            let rc = cert.receipt();
            report(o, "ACCEPT", json!({"file": f, "sha256": rc.cert_sha256, "lean_decl": rc.lean_decl, "axioms": rc.axioms}),
                &format!("{f}: kernel checked {} (axioms: {})", rc.lean_decl, rc.axioms.join(", ")))
        }
        Err(e) => {
            let v = if e.exit_code() == 1 { "REJECT" } else { "ERROR" };
            report(o, v, json!({"file": f, "reason": e.to_string()}), &format!("{f}: {e}"))
        }
    }
}

fn gate(o: &Opts, g: &str, rest: &[&str]) -> i32 {
    let script = match g {
        "G1" => "g1_tokens.py",
        "G2" => "g2_axioms.py",
        "G3" => "g3_replay.py",
        "G4" => "g4_registry.py",
        "G5" => "g5_certs.py",
        "G6" => "g6_python.py",
        "G7" => "g7_pins.py",
        "G8" => "g8_meta.py",
        _ => {
            eprintln!("unknown gate {g}; expected G1..G8");
            return 2;
        }
    };
    let r = match root(o) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // Relative --target paths are taken from the caller's directory, as with the Python gates.
    let st = Command::new("python3").arg(r.join("gates").join(script)).args(rest).status();
    match st {
        // Gate exit codes already follow 0/1/2; anything else (a crash, a signal) is an error.
        Ok(s) => s.code().filter(|c| (0..=2).contains(c)).unwrap_or(2),
        Err(e) => {
            eprintln!("cannot run python3: {e}");
            2
        }
    }
}

fn example_torus(o: &Opts) -> i32 {
    let run = || -> Result<serde_json::Value, String> {
        let r = root(o)?;
        let nerve = leansrc::torus(&r)?;
        let mut out = json!({"vertices": nerve.n, "edges": nerve.edges.len(), "triangles": nerve.tris.len(), "euler": nerve.euler()});
        for b in ["su2_g1", "su2_g2"] {
            let g = leansrc::su_table(&r, b, 2)?;
            let bad = g.cocycle_failures(&nerve);
            let mut w = serde_json::Map::new();
            for p in ["torus_x", "torus_y", "torus_xy"] {
                let path = leansrc::path(&r, p)?;
                if !nerve.on_edges(0, &path) {
                    return Err(format!("{p} leaves the nerve"));
                }
                w.insert(p.into(), g.hol(0, &path).mat().trace().to_string().into());
            }
            out[b] = json!({"flat": bad.is_empty(), "wilson": w});
        }
        Ok(out)
    };
    match run() {
        Ok(v) => {
            let human = format!("{} (computed in Rust from the Lean data; uncertified)", v);
            report(o, "PASS", v, &human)
        }
        Err(e) => report(o, "ERROR", json!({"reason": e}), &e),
    }
}


/// `custodiet selftest` / `custodiet pyenv`: run `python -m MODULE` with the Python this command was
/// installed into (the one next to the executable in a venv or a Python install), else python3/python.
fn py_module(o: &Opts, module: &str, rest: &[&str], pass_exe: bool) -> i32 {
    let exe = std::env::current_exe().ok();
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(dir) = exe.as_ref().and_then(|e| e.parent()) {
        for d in [dir.to_path_buf(), dir.join("..")] {
            for n in ["python", "python3", "python.exe", "python3.exe"] {
                cands.push(d.join(n));
            }
        }
    }
    cands.push("python3".into());
    cands.push("python".into());
    let mut tried = Vec::new();
    for py in cands.iter().filter(|p| p.components().count() == 1 || p.is_file()) {
        let ok = Command::new(py).args(["-c", &format!("import {module}")]).output().is_ok_and(|x| x.status.success());
        tried.push(py.display().to_string());
        if !ok {
            continue;
        }
        let mut c = Command::new(py);
        c.args(["-m", module]);
        if pass_exe {
            if let Some(e) = &exe {
                c.arg("--exe").arg(e);
            }
            if let Some(r) = &o.root {
                c.arg("--root").arg(r);
            }
        }
        c.args(rest);
        return match c.status() {
            Ok(s) => s.code().filter(|c| (0..=2).contains(c)).unwrap_or(2),
            Err(e) => {
                eprintln!("cannot run {}: {e}", py.display());
                2
            }
        };
    }
    eprintln!("no Python with the custodes_cert package found (tried {}); run `python -m {module}` with the Python you installed custodiet-scientiam into", tried.join(", "));
    2
}
