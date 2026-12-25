// `custodiet` command line (alias `custodes`). Exit codes everywhere: 0 accept/pass, 1 reject, 2 error; `run` adds
// 3 (passed, but something was skipped), 4 (passed only with waivers, never 0) and 5 (passed with a reused verdict).
// Anything but 0 must block a release; the one exception is 5 in a warm release run whose signed policy decision is RELEASE. `--json` prints one JSON object per command for CI logs.
mod decide_cmd;

use custodes_cert::Certificate;
use custodes_check::{leansrc, Candidate, Checker, ExactRecheck, LeanKernel, Recheck, RecheckOutcome};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const USAGE: &str = "\
usage: custodiet [--root DIR] [--json] [--non-interactive] <command>

  selftest [OPTIONS]      full-system A/B test: install checks, then every bundled known-correct
                          certificate and corrupted copies of each through every layer available; writes a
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
  gate GN [ARGS...]       run release gate GN of the checkout (the script gates/gN_*.py; every
                          gate the checkout has), with the same Python as selftest, e.g.
                          custodiet gate G4 --target targets/custodes.toml
  run [OPTIONS]           run the steps of the checkout's steps.toml (gates, re-checks, independent
                          systems, code quality, self-tests) and write report.md and report.json:
                            custodiet run --ci [--config custodiet.toml] [--steps a,b] [--jobs N]
                                          [--no-strict] [--no-waivers] [--report-dir DIR] [--list]
                          exit 0 all passed, 1 a step failed or a release was refused,
                          2 setup or config error, 3 passed but something was skipped
                          (skipped is never passed), 4 passed only with waivers (never 0),
                          5 passed but a verdict was reused rather than run (never 0)
  verify REPORT_DIR       verify the signed run receipt (receipt.json) and report.json of a run for this
                          checkout: signatures, tree hash, override-log head; exit 0 holds, 1 does not
  gui                     the desktop window over the same steps: checkboxes, live status, report,
                          'Save as CI config' (needs Tk; without it, one line naming the package, exit 2)
  workspace init [DIR]    a workspace for a pip install, no clone needed: custodiet.toml, steps.toml
                          and targets/ (two example certificates); `run` and `gui` work inside it, and
                          its Lean steps are SKIP (never PASS) until `setup lean` has run
  setup lean [--source S] [--no-build] [--dry-run]
                          online once: elan, the pinned Lean toolchain, the Mathlib cache and the
                          Custodes library, into ~/.cache/custodiet/lean ($CUSTODIET_LEAN_HOME);
                          then workspace Lean steps, `selftest --kernel` and `cert check` use it
  setup status            exit 0 when that Lean is ready, else 1 with what is missing
  api VERB [ARGS] [--json] the Cert Library of Alexandria (one JSON object per call: verdict, trust,
                          data, errors, provenance, seconds): search QUERY, get KEY [--live], specs,
                          schema SPEC_ID, validate FILE, recheck FILE, check FILE [--reuse];
                          exit 0 PASS/FOUND/REUSED, 1 REJECT/NOT_FOUND/STALE, 2 ERROR
  library status | setup | fetch SRC [--pinset P] [--network] | remove P
                          the optional library of lemma certificates: what is installed, install a
                          pin set from a local archive (every signature and sha256 verified first;
                          a URL only with --network), remove a fetched pin set. CUSTODES_LIBRARY=off
                          turns it off; answers are the same, only slower. The first command run
                          in a terminal asks once whether to install it (default N, not
                          recommended for normal use; stored in ~/.config/custodes/setup.toml);
                          `library setup` asks again; --non-interactive or CI=true never asks
  example torus           Wilson loops of the SU(2) bundles on the 3x3 torus, from the Lean data
  --version, -V           the version of this package

The checkout is found from --root, else $CUSTODES_ROOT, else by searching upwards from the
current directory for a folder holding gates/ and lean/; `cert check` then falls back to the Lean
of `setup lean`. `run` and `gui` also accept a workspace (`workspace init`).
exit: 0 accept, 1 reject, 2 error (run: 3 passed with skips, 4 with waivers, 5 with a reused verdict)";

struct Opts {
    root: Option<PathBuf>,
    json: bool,
    non_interactive: bool,
}

/// `library = "..."` present in setup.toml: the first-run question was answered.
fn setup_answered(text: &str) -> bool {
    text.lines().any(|l| l.split('=').next().map(str::trim) == Some("library"))
}

/// The first-run setup choice (custodes_cert.library.first_run): asked once, only with a terminal on stdin and
/// stdout, never under CI=true or --non-interactive. Python is started only when the question is still open.
fn maybe_first_run(o: &Opts, a: &[&str]) {
    use std::io::IsTerminal;
    if o.non_interactive || matches!(a, ["library" | "decide", ..]) {
        return;
    }
    if matches!(std::env::var("CI").map(|v| v.trim().to_lowercase()).as_deref(), Ok("true" | "1" | "yes")) {
        return;
    }
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return;
    }
    let dir = std::env::var_os("CUSTODES_CONFIG_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").join("custodes")));
    let Some(dir) = dir else { return };
    if std::fs::read_to_string(dir.join("setup.toml")).is_ok_and(|t| setup_answered(&t)) {
        return;
    }
    py_module(o, "custodes_cert.library", &["first-run"], PyArgs::Root, 2);
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut o =
        Opts { root: std::env::var_os("CUSTODES_ROOT").map(PathBuf::from), json: false, non_interactive: false };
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
            Some("--non-interactive") => {
                o.non_interactive = true;
                args.remove(0);
            }
            Some("--selftest") => {
                args[0] = "selftest".into();
                break;
            }
            Some("-V" | "--version") => {
                // the package's version (build.rs reads pyproject.toml), not Cargo's, which has three parts only
                println!("custodiet {}", env!("CUSTODIET_VERSION"));
                exit(0);
            }
            Some("-h" | "--help") | None => {
                println!("{USAGE}");
                exit(if args.is_empty() { 2 } else { 0 });
            }
            _ => break,
        }
    }
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    maybe_first_run(&o, &a);
    let code = match a.as_slice() {
        ["cert", "validate", f] => cert_validate(&o, f),
        ["cert", "recheck", f] => cert_recheck(&o, f),
        ["cert", "check", f] => cert_check(&o, f),
        ["gate", g, rest @ ..] => gate(&o, g, rest),
        ["example", "torus"] => example_torus(&o),
        // for the runner only, so not in USAGE
        ["decide", rest @ ..] => decide_cmd::main(rest),
        ["selftest", rest @ ..] => py_module(&o, "custodes_cert.selftest", rest, PyArgs::ExeAndRoot, 2),
        ["pyenv", rest @ ..] => py_module(&o, "custodes_cert.pyenv", rest, PyArgs::None, 2),
        ["run", rest @ ..] => py_module(&o, "custodes_cert.runner", rest, PyArgs::Root, 5),
        ["gui", rest @ ..] => py_module(&o, "custodes_cert.gui", rest, PyArgs::Root, 2),
        ["verify", dir] => py_module(&o, "custodes_cert.receipt", &["verify", dir], PyArgs::Root, 1),
        ["api", rest @ ..] => py_module(&o, "custodes_cert.api", rest, PyArgs::Root, 2),
        ["library", rest @ ..] => py_module(&o, "custodes_cert.library", rest, PyArgs::Root, 2),
        ["workspace", rest @ ..] => py_module(&o, "custodes_cert.workspace", rest, PyArgs::None, 2),
        ["setup", rest @ ..] => py_module(&o, "custodes_cert.leansetup", rest, PyArgs::None, 2),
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

/// The kernel root `custodiet setup lean` made (custodes_cert/leansetup.py): $CUSTODIET_LEAN_HOME/root, default
/// ~/.cache/custodiet/lean/root, when its marker is there. Ready or not is the kernel runner's to say.
fn setup_lean_root() -> Option<PathBuf> {
    let home = std::env::var_os("CUSTODIET_LEAN_HOME").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|h| PathBuf::from(h).join(".cache").join("custodiet").join("lean"))
    })?;
    let r = home.join("root");
    (r.join("custodiet-lean.toml").is_file() && r.join("lean").is_dir()).then_some(r)
}

fn load(f: &str) -> Result<Certificate, String> {
    let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
    Certificate::from_json(&text).map_err(|e| e.to_string())
}

fn cert_validate(o: &Opts, f: &str) -> i32 {
    match load(f) {
        Ok(c) => report(
            o,
            "PASS",
            json!({"file": f, "spec_id": c.spec_id, "sha256": c.sha256}),
            &format!("{f}: {} {}", c.spec_id, c.sha256),
        ),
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
        RecheckOutcome::Agrees => report(
            o,
            "PASS",
            json!({"file": f, "spec_id": c.spec_id, "advisory": true}),
            &format!("{f}: {} agrees (advisory; not a certification)", c.spec_id),
        ),
        RecheckOutcome::Disagrees(m) => {
            report(o, "FAIL", json!({"file": f, "spec_id": c.spec_id, "reason": m}), &format!("{f}: {m}"))
        }
        RecheckOutcome::Unsupported(m) => {
            report(o, "ERROR", json!({"file": f, "spec_id": c.spec_id, "reason": m}), &format!("{f}: {m}"))
        }
    }
}

fn cert_check(o: &Opts, f: &str) -> i32 {
    let c = match load(f) {
        Ok(c) => c,
        Err(e) => return report(o, "ERROR", json!({"file": f, "reason": e}), &format!("{f}: {e}")),
    };
    let r = match root(o).or_else(|e| setup_lean_root().ok_or(e)) {
        Ok(r) => r,
        Err(e) => {
            let e = format!("{e}; or run `custodiet setup lean` once to install the Lean this check needs");
            return report(o, "ERROR", json!({"file": f, "reason": e}), &e);
        }
    };
    match LeanKernel::new(r).check(Candidate(c)) {
        Ok(cert) => {
            let rc = cert.receipt();
            report(
                o,
                "ACCEPT",
                json!({"file": f, "sha256": rc.cert_sha256, "lean_decl": rc.lean_decl, "axioms": rc.axioms}),
                &format!("{f}: kernel checked {} (axioms: {})", rc.lean_decl, rc.axioms.join(", ")),
            )
        }
        Err(e) => {
            let v = if e.exit_code() == 1 { "REJECT" } else { "ERROR" };
            report(o, v, json!({"file": f, "reason": e.to_string()}), &format!("{f}: {e}"))
        }
    }
}

/// The release gates of a checkout: `GN` is the one script `gates/gN_*.py`. Read from the checkout rather
/// than listed here, so a gate added there needs no change to this program. Sorted by number.
fn gate_scripts(r: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let dir = r.join("gates");
    let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut found: Vec<(u32, String, PathBuf)> = Vec::new();
    for ent in entries.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_prefix('g').and_then(|s| s.strip_suffix(".py")) else { continue };
        let Some((num, _)) = stem.split_once('_') else { continue };
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(n) = num.parse::<u32>() else { continue };
        found.push((n, format!("G{n}"), ent.path()));
    }
    found.sort();
    Ok(found.into_iter().map(|(_, id, p)| (id, p)).collect())
}

const RENUMBER_NOTE: &str = "Gates renumbered in rev. 11: G8 is now G0; G9 is now G8.";

fn gate(o: &Opts, g: &str, rest: &[&str]) -> i32 {
    let r = match root(o) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let gates = match gate_scripts(&r) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let ids: Vec<&str> = gates.iter().map(|(id, _)| id.as_str()).collect();
    if matches!(g, "-h" | "--help") {
        println!("custodiet gate GN [ARGS...]: run release gate GN; this checkout has {}", ids.join(", "));
        println!("{RENUMBER_NOTE}");
        return 0;
    }
    // rev. 11: G8 is the scope gate. An old-style call meant for the gate tester (`G8 --gates ...`) must not
    // reach it with arguments it does not take; refuse it here, naming the renumbering.
    if g.eq_ignore_ascii_case("G8") && rest.iter().any(|a| *a == "--gates" || a.starts_with("--gates=")) {
        eprintln!("gate G8 takes --cert, not --gates: {RENUMBER_NOTE} The gate tester is `custodiet gate G0`.");
        return 2;
    }
    let mut hits = gates.iter().filter(|(id, _)| id.eq_ignore_ascii_case(g));
    let script = match (hits.next(), hits.next()) {
        (Some((_, p)), None) => p.clone(),
        (Some((_, a)), Some((_, b))) => {
            eprintln!("gate {g} is ambiguous: {} and {}", a.display(), b.display());
            return 2;
        }
        (None, _) => {
            eprintln!("unknown gate {g}; this checkout has {}", ids.join(", "));
            return 2;
        }
    };
    // The same Python as `selftest` and `pyenv`: the one this command was installed into, so the gates see
    // the pinned environment (G7 checks exactly those pins), not whatever `python3` is first on PATH.
    let py = match find_python("custodes_cert") {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "{e}; run `python gates/{}` with the Python you installed custodiet-scientiam into",
                script.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            );
            return 2;
        }
    };
    // Relative --target paths are taken from the caller's directory, as with the Python gates.
    match Command::new(&py).arg(&script).args(rest).status() {
        // Gate exit codes already follow 0/1/2; anything else (a crash, a signal) is an error.
        Ok(s) => s.code().filter(|c| (0..=2).contains(c)).unwrap_or(2),
        Err(e) => {
            eprintln!("cannot run {}: {e}", py.display());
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

/// The Python this command was installed into (the one next to the executable in a venv or a Python
/// install), else python3/python from PATH: the first candidate that can `import MODULE`.
fn find_python(module: &str) -> Result<PathBuf, String> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().as_ref().and_then(|e| e.parent()) {
        for d in [dir.to_path_buf(), dir.join("..")] {
            for n in ["python", "python3", "python.exe", "python3.exe"] {
                cands.push(d.join(n));
            }
        }
    }
    cands.push("python3".into());
    cands.push("python".into());
    let mut tried = Vec::new();
    for py in cands.into_iter().filter(|p| p.components().count() == 1 || p.is_file()) {
        let ok = Command::new(&py).args(["-c", &format!("import {module}")]).output().is_ok_and(|x| x.status.success());
        tried.push(py.display().to_string());
        if ok {
            return Ok(py);
        }
    }
    Err(format!("no Python with the {module} package found (tried {})", tried.join(", ")))
}

/// What `py_module` passes on besides the user's arguments.
#[derive(Clone, Copy, PartialEq)]
enum PyArgs {
    None,
    Root,
    ExeAndRoot,
}

/// `custodiet selftest|pyenv|run|gui`: run `python -m MODULE` with the Python from `find_python`. Exit codes
/// 0..=max_code pass through; anything else (a crash, a signal) is an error, 2.
fn py_module(o: &Opts, module: &str, rest: &[&str], pass: PyArgs, max_code: i32) -> i32 {
    let py = match find_python("custodes_cert") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}; run `python -m {module}` with the Python you installed custodiet-scientiam into");
            return 2;
        }
    };
    let mut c = Command::new(&py);
    c.args(["-m", module]);
    if pass == PyArgs::ExeAndRoot {
        if let Ok(e) = std::env::current_exe() {
            c.arg("--exe").arg(e);
        }
    }
    if pass != PyArgs::None {
        if let Some(r) = &o.root {
            c.arg("--root").arg(r);
        }
    }
    c.args(rest);
    exit_code(c.status().map(|s| s.code()), max_code, &py)
}

fn exit_code(status: std::io::Result<Option<i32>>, max_code: i32, py: &Path) -> i32 {
    match status {
        Ok(code) => code.filter(|c| (0..=max_code).contains(c)).unwrap_or(2),
        Err(e) => {
            eprintln!("cannot run {}: {e}", py.display());
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{exit_code, gate_scripts, setup_answered, USAGE};
    use std::path::Path;

    #[test]
    fn help_lists_every_exit_code_of_run() {
        let run = &USAGE[USAGE.find("\n  run [OPTIONS]").unwrap()..USAGE.find("\n  verify REPORT_DIR").unwrap()];
        for text in [run, USAGE.lines().last().unwrap()] {
            for code in 0..=5 {
                assert!(text.contains(&format!("{code} ")), "exit code {code} is not in: {text}");
            }
        }
    }

    #[test]
    fn first_run_question_is_open_until_library_is_answered() {
        assert!(!setup_answered(""));
        assert!(!setup_answered("library_date = \"2026-12-17\"\nother = 1\n"));
        assert!(setup_answered("library = \"declined\"\nlibrary_date = \"2026-12-17\"\n"));
        assert!(setup_answered("  library= \"accepted\""));
    }

    #[test]
    fn run_keeps_exit_3_to_5_and_others_cap_at_2() {
        let py = Path::new("python3");
        assert_eq!(exit_code(Ok(Some(4)), 4, py), 4);
        assert_eq!(exit_code(Ok(Some(4)), 3, py), 2);
        assert_eq!(exit_code(Ok(Some(5)), 5, py), 5);
        assert_eq!(exit_code(Ok(Some(6)), 5, py), 2);
        assert_eq!(exit_code(Ok(Some(5)), 4, py), 2);
        assert_eq!(exit_code(Ok(Some(3)), 3, py), 3);
        assert_eq!(exit_code(Ok(Some(1)), 3, py), 1);
        assert_eq!(exit_code(Ok(Some(3)), 2, py), 2);
        assert_eq!(exit_code(Ok(Some(9)), 3, py), 2);
        assert_eq!(exit_code(Ok(None), 3, py), 2);
    }

    #[test]
    fn gates_come_from_the_checkout() {
        let d = std::env::temp_dir().join(format!("custodiet-gates-{}", std::process::id()));
        let g = d.join("gates");
        std::fs::create_dir_all(&g).unwrap();
        for f in ["g1_tokens.py", "g10_new.py", "g8_toolcert.py", "common.py", "g_x.py", "gx_y.py", "g2_a.txt"] {
            std::fs::write(g.join(f), "").unwrap();
        }
        let ids: Vec<String> = gate_scripts(&d).unwrap().into_iter().map(|(id, _)| id).collect();
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(ids, ["G1", "G8", "G10"]);
    }
}
