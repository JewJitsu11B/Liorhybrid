//! The Lean-kernel backend.
//!
//! For now it drives the existing custodes runner (`python3 -m custodes_cert.run`), which renders
//! the certificate through a fixed per-spec template, runs `lake env lean`, and audits axioms. That
//! runner is a driver, not a judge: the kernel decides. Porting the templates to Rust removes the
//! Python dependency later without changing this API.
use crate::{Backend, Candidate, Certifiable, Certified, Checker, Receipt, Rejection};
use std::path::PathBuf;
use std::process::Command;

pub struct LeanKernel {
    /// The custodes directory (holds `lean/`, `python/`, `gates/`).
    pub root: PathBuf,
    pub python: String,
}

impl LeanKernel {
    /// `python` is $CUSTODES_PYTHON (the runner sets it to its own interpreter), else `python3` from PATH.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let python =
            std::env::var("CUSTODES_PYTHON").ok().filter(|p| !p.is_empty()).unwrap_or_else(|| "python3".into());
        LeanKernel { root: root.into(), python }
    }
}

const ALLOWED: [&str; 3] = ["propext", "Classical.choice", "Quot.sound"];

/// The runner's lines about an accepted certificate that it could not store (ruling R040; certstore.NOT_STORED).
fn not_stored(stderr: &str) -> impl Iterator<Item = &str> {
    stderr.lines().filter(|l| l.contains("ACCEPTED BUT NOT STORED"))
}

impl Checker for LeanKernel {
    fn check<T: Certifiable>(&self, c: Candidate<T>) -> Result<Certified<T>, Rejection> {
        let cert = c.0.certificate();
        let root = self
            .root
            .canonicalize()
            .map_err(|e| Rejection::Error(format!("custodes root {}: {e}", self.root.display())))?;
        let dir = std::env::temp_dir().join("custodes-certs");
        std::fs::create_dir_all(&dir).map_err(|e| Rejection::Error(format!("temp dir: {e}")))?;
        let file = dir.join(format!("{}.json", &cert.sha256[..16]));
        std::fs::write(&file, cert.to_json()).map_err(|e| Rejection::Error(format!("write: {e}")))?;
        let out = Command::new(&self.python)
            .args(["-m", "custodes_cert.run"])
            .arg(&file)
            .env("PYTHONPATH", root.join("python"))
            // the root this checker was given wins over an inherited $CUSTODES_ROOT (in a workspace run that names
            // the workspace, which has no Lean project; v0.1.8.2)
            .env("CUSTODES_ROOT", &root)
            .current_dir(&root)
            .output()
            .map_err(|e| Rejection::Error(format!("cannot run {}: {e}", self.python)))?;
        // The verdict stands, but it must not be all that is heard.
        for line in not_stored(&String::from_utf8_lossy(&out.stderr)) {
            eprintln!("{line}");
        }
        let rec: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| {
            Rejection::Error(format!(
                "runner output is not JSON ({e}); stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            ))
        })?;
        let verdict = rec["verdict"].as_str().unwrap_or("ERROR");
        let reason = rec["reason"].as_str().unwrap_or("").to_owned();
        match (verdict, out.status.code()) {
            ("ACCEPT", Some(0)) => {}
            ("REJECT", _) => return Err(Rejection::Reject(reason)),
            _ => return Err(Rejection::Error(if reason.is_empty() { format!("verdict {verdict}") } else { reason })),
        }
        // Do not take the runner's word for the audit: re-check what it reports. An answer without a list of names is
        // no audit; it is never read as "no axioms".
        let axioms: Option<Vec<String>> =
            rec["axioms"].as_array().and_then(|a| a.iter().map(|x| x.as_str().map(str::to_owned)).collect());
        let Some(axioms) = axioms else {
            return Err(Rejection::Error(format!(
                "runner reported no list of axiom names (axioms: {})",
                rec["axioms"]
            )));
        };
        if let Some(bad) = axioms.iter().find(|a| !ALLOWED.contains(&a.as_str())) {
            return Err(Rejection::Error(format!("non-standard axiom {bad}")));
        }
        if rec["cert_sha256"].as_str() != Some(cert.sha256.as_str()) {
            return Err(Rejection::Error("runner checked a different certificate".into()));
        }
        let lean_decl = rec["result"].as_str().unwrap_or_default().to_owned();
        if lean_decl.is_empty() {
            return Err(Rejection::Error("runner reported no checked declaration".into()));
        }
        Ok(Certified::new(
            c.0,
            Receipt { backend: Backend::LeanKernel, cert_sha256: cert.sha256, lean_decl, axioms, record: rec },
        ))
    }
}
