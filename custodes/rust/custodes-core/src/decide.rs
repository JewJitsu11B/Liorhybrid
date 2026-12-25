//! The step decisions of the runner: the copy that ships.
//!
//! The proved version, and the reference, is Lean: `lean/Custodes/Policy/StepStatus.lean`, `StepReuse.lean` and
//! `runCode` in `Gate.lean`. Each function here is written after the Lean function named beside it and takes the same
//! facts. Nothing is proved about this file. `tools/decide_match.py` compares its answers with those of Lean for every
//! input (`decide_table.rs` lists them) and ends with exit code 1 if one differs.
//!
//! A decision says nothing about whether its facts are true; the Lean files say where each fact comes from.

/// An enum whose values are spelled in one way only, in the decision table and in `custodiet decide`. `ALL` has the
/// order of the table.
macro_rules! words {
    ($(#[$doc:meta])* $name:ident { $($(#[$vdoc:meta])* $value:ident = $word:literal),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$vdoc])* $value),+ }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$value),+];

            pub fn word(self) -> &'static str {
                match self { $($name::$value => $word),+ }
            }

            /// Exactly the spelling of `word`; any other text is `None`.
            pub fn of_word(word: &str) -> Option<$name> {
                match word { $($word => Some($name::$value),)+ _ => None }
            }
        }
    };
}

words! {
    /// The verdict of a step. REUSED is not PASS.
    Status { Pass = "PASS", Fail = "FAIL", Skip = "SKIP", Error = "ERROR", Waived = "WAIVED", Reused = "REUSED" }
}

// ------------------------------------------------------------------------------ the certificate of a tool step

words! {
    /// The result file of a tool step. `NoPin`: it names a tool without a pin in `steps.toml`.
    ResultFile {
        Missing = "missing", Unreadable = "unreadable", NotObject = "not-object", NoPin = "no-pin", Read = "read",
    }
}

words! {
    /// The certificate made from the result. `NotSigned`: signing is on for the checkout and did not succeed.
    Certificate { NotBuilt = "not-built", NotSigned = "not-signed", Written = "written" }
}

/// One run of G8 on one certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G8Run {
    /// It could not start, ran out of time or was canceled.
    pub stopped: bool,
    /// Its exit code is 0.
    pub zero: bool,
    /// It printed a WAIVED line.
    pub waived: bool,
}

impl G8Run {
    /// Lean: `g8Refused`.
    fn refused(self) -> bool {
        self.stopped || !self.zero
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CertFacts {
    pub result: ResultFile,
    pub certificate: Certificate,
    pub g8: G8Run,
}

impl CertFacts {
    /// There is no certificate that G8 accepts. A missing result file counts. Lean: `certRefused`.
    fn refused(self) -> bool {
        self.result != ResultFile::Read || self.certificate != Certificate::Written || self.g8.refused()
    }
}

// ------------------------------------------------------------------------------ the status of a step

words! {
    /// The exit code of a program. `Other`: any other code, a signal, or none.
    Exit { Zero = "0", One = "1", Other = "other" }
}

/// A step whose program was started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunFacts {
    /// It was stopped while it ran: it ran out of time or was canceled.
    pub stopped: bool,
    pub exit: Exit,
    /// It printed a line that begins with `REUSED G`.
    pub reused_line: bool,
    /// It is a tool step: it owes a result file and a certificate.
    pub tool: bool,
    pub cert: CertFacts,
}

words! {
    /// Why a step is not known to have started.
    NotStarted {
        /// A tool it needs is not there.
        NoTool = "no-tool",
        /// A build before the steps did not succeed.
        BuildFailed = "build-failed",
        /// The run was canceled before the step started.
        Canceled = "canceled",
        /// The doubt mark of a reusable step could not be set.
        NoMark = "no-mark",
        /// The operating system could not start its program.
        NoStart = "no-start",
        /// The runner itself failed on the step, so nobody knows whether the program was started.
        Crashed = "crashed",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepFacts {
    NotStarted(NotStarted),
    Ran(RunFacts),
}

/// What the program of the step says by itself. Lean: `programStatus`.
fn program_status(f: &RunFacts) -> Status {
    if f.stopped {
        return Status::Error;
    }
    match f.exit {
        Exit::Zero if f.reused_line => Status::Reused,
        Exit::Zero => Status::Pass,
        Exit::One => Status::Fail,
        Exit::Other => Status::Error,
    }
}

/// With the certificate: a tool step that ended well, or took over a verdict, needs one that G8 accepts.
/// Lean: `ranStatus`.
fn ran_status(f: &RunFacts) -> Status {
    let said = program_status(f);
    if !f.tool || !matches!(said, Status::Pass | Status::Reused) {
        said
    } else if f.cert.refused() {
        Status::Fail
    } else if f.cert.g8.waived {
        Status::Waived
    } else {
        said
    }
}

/// The verdict of a step. `record`: it is record-only. ERROR of such a step would say that it ran, so it is SKIP
/// unless it is known to have started. Lean: `stepStatus`.
pub fn step_status(record: bool, step: &StepFacts) -> Status {
    match step {
        StepFacts::NotStarted(NotStarted::NoTool | NotStarted::Canceled) => Status::Skip,
        StepFacts::NotStarted(_) if record => Status::Skip,
        StepFacts::NotStarted(_) => Status::Error,
        StepFacts::Ran(f) => ran_status(f),
    }
}

/// Whether the restored certificate of a reused step counts. `named`: the restored result names the run it came from.
/// One that needs a waiver does not count. Lean: `restoredAccepts`.
pub fn restored_accepts(named: bool, cert: &CertFacts) -> bool {
    named && !cert.refused() && !cert.g8.waived
}

/// The G8 step, which runs G8 once more over every certificate of the run (one entry of `runs` for each). Without a
/// certificate it is SKIP. Lean: `g8Status`.
pub fn g8_status(canceled: bool, runs: &[G8Run]) -> Status {
    if canceled || runs.is_empty() {
        Status::Skip
    } else if runs.iter().any(|g| g.refused()) {
        Status::Fail
    } else if runs.iter().any(|g| g.waived) {
        Status::Waived
    } else {
        Status::Pass
    }
}

// ------------------------------------------------------------------------------ the acceptance of a receipt

words! {
    /// How many lines of `keys/allowed_signers` name the release principal.
    Count { None = "0", One = "1", Several = "2+" }
}

/// The checks of a release receipt, in the order in which they are asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseFacts {
    /// `keys/allowed_signers` is there.
    pub signers: bool,
    /// Each of its lines is in the plain form.
    pub plain: bool,
    pub lines: Count,
    /// The line of the release principal allows the receipt namespace.
    pub space: bool,
    /// The pin outside the checkout is there, well kept and readable, and it is the fingerprint of that line's key.
    pub pin: bool,
    /// The signature of the receipt verifies.
    pub signature: bool,
    /// It verifies as the release principal.
    pub principal: bool,
    /// The key inside the signature is the pinned key.
    pub key: bool,
    /// The receipt names the release principal as its signer.
    pub named: bool,
}

words! {
    /// What speaks against a receipt. Those that begin with `release-` are the checks of `ReleaseFacts`.
    Finding {
        NoReceipt = "no-receipt",
        Problems = "problems",
        NoReport = "no-report",
        Unreadable = "unreadable",
        NotObject = "not-object",
        NoSigners = "release-no-signers",
        NotPlain = "release-not-plain",
        Lines = "release-lines",
        Space = "release-namespace",
        Pin = "release-pin",
        Signature = "release-signature",
        Principal = "release-principal",
        Key = "release-key",
        Named = "release-named",
    }
}

/// The first check that does not hold; `None`: signed by the release key. Lean: `releaseProblem`.
fn release_problem(r: &ReleaseFacts) -> Option<Finding> {
    let checks = [
        (r.signers, Finding::NoSigners),
        (r.plain, Finding::NotPlain),
        (r.lines == Count::One, Finding::Lines),
        (r.space, Finding::Space),
        (r.pin, Finding::Pin),
        (r.signature, Finding::Signature),
        (r.principal, Finding::Principal),
        (r.key, Finding::Key),
        (r.named, Finding::Named),
    ];
    checks.into_iter().find(|(holds, _)| !holds).map(|(_, why)| why)
}

words! {
    /// What the receipt says. `Release` and `NoRelease`: its field `release` is true or false. `Unsaid`: there is no
    /// such field, or it is no boolean.
    Body {
        Unreadable = "unreadable", NotObject = "not-object", Release = "true", NoRelease = "false", Unsaid = "unsaid",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// The caller wants the report beside the receipt.
    pub wanted: bool,
    /// `report.json` is there.
    pub report: bool,
    /// `receipt.problems` found something.
    pub problems: bool,
    pub body: Body,
    pub signer: ReleaseFacts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt {
    Absent,
    Found(Found),
}

/// Everything that speaks against a receipt, in the order in which it is listed; it is accepted if there is nothing.
/// A receipt that does not say `"release": false` is checked as a release. Lean: `receiptFindings`.
pub fn receipt_findings(receipt: &Receipt) -> Vec<Finding> {
    let f = match receipt {
        Receipt::Absent => return vec![Finding::NoReceipt],
        Receipt::Found(f) => f,
    };
    let mut out = Vec::new();
    if f.problems {
        out.push(Finding::Problems);
    }
    if f.wanted && !f.report {
        out.push(Finding::NoReport);
    }
    match f.body {
        Body::Unreadable if out.is_empty() => out.push(Finding::Unreadable),
        Body::Unreadable | Body::NoRelease => {}
        Body::NotObject => out.push(Finding::NotObject),
        Body::Release | Body::Unsaid => out.extend(release_problem(&f.signer)),
    }
    out
}

// ------------------------------------------------------------------------------ the exit code of a run

/// One verdict of a run. `word`: `None` for a word that is no verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub word: Option<Status>,
    pub record: bool,
}

/// The word that counts: of a record-only step only whether it ran. Lean: `recordEffective`.
fn effective(record: bool, status: Status) -> Status {
    match status {
        Status::Skip | Status::Reused => status,
        _ if record => Status::Pass,
        _ => status,
    }
}

/// 1 without any step, with a word that is no verdict, or with a failure; else 4 with a waiver, 3 with a step that was
/// skipped, 5 with a verdict that was reused, and 0 only if every word that counts is PASS. Lean: `exitCode`, `runCode`.
pub fn exit_code(verdicts: &[Verdict]) -> u8 {
    let mut seen = Vec::with_capacity(verdicts.len());
    for v in verdicts {
        match v.word {
            None => return 1,
            Some(status) => seen.push(effective(v.record, status)),
        }
    }
    if seen.is_empty() || seen.contains(&Status::Fail) || seen.contains(&Status::Error) {
        1
    } else if seen.contains(&Status::Waived) {
        4
    } else if seen.contains(&Status::Skip) {
        3
    } else if seen.contains(&Status::Reused) {
        5
    } else {
        0
    }
}

// ------------------------------------------------------------------------------ the reuse of a whole step

words! {
    /// A cold run reuses nothing.
    Mode { Cold = "cold", Warm = "warm" }
}

words! {
    /// What was found at the place of the ledger entry.
    Entry { Absent = "absent", Unreadable = "unreadable", Read = "read" }
}

words! {
    /// The signature of the entry.
    EntrySignature { Valid = "valid", Missing = "missing", Invalid = "invalid", NotAllowed = "not-allowed" }
}

words! {
    /// The verdict the entry records. `Other`: a word the ledger does not know.
    EntryVerdict {
        Pass = "PASS", Fail = "FAIL", Error = "ERROR", Timeout = "TIMEOUT", Reused = "REUSED", Other = "other",
    }
}

/// The twelve facts, in the order in which they are asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReuseFacts {
    pub mode: Mode,
    /// The step is on the list of reusable steps and decides.
    pub listed: bool,
    /// Signing is enabled and the battery's public key was read from outside the checkout.
    pub signer: bool,
    /// Every input could be hashed.
    pub inputs: bool,
    pub entry: Entry,
    pub signature: EntrySignature,
    /// The entry names this step and this schema.
    pub names: bool,
    /// File name, recorded key, hash of the recorded inputs and the current key are all equal.
    pub key: bool,
    pub verdict: EntryVerdict,
    pub record_only: bool,
    /// The stored result is the signed one, complete, with every planted fault caught at the first try.
    pub evidence: bool,
    /// A mark stands on this key or on the whole step.
    pub doubt: bool,
}

words! {
    /// Reuse, or run for the first fact that is not good.
    Decision {
        Reuse = "reuse",
        Cold = "run cold",
        NotListed = "run not-listed",
        NoSigner = "run no-signer",
        NoInputs = "run no-inputs",
        NoEntry = "run no-entry",
        Signature = "run signature",
        Names = "run names",
        Key = "run key",
        Verdict = "run verdict",
        RecordOnly = "run record-only",
        Evidence = "run evidence",
        Doubt = "run doubt",
    }
}

/// Lean: `decideReuse`.
pub fn decide_reuse(f: &ReuseFacts) -> Decision {
    let checks = [
        (f.mode == Mode::Warm, Decision::Cold),
        (f.listed, Decision::NotListed),
        (f.signer, Decision::NoSigner),
        (f.inputs, Decision::NoInputs),
        (f.entry == Entry::Read, Decision::NoEntry),
        (f.signature == EntrySignature::Valid, Decision::Signature),
        (f.names, Decision::Names),
        (f.key, Decision::Key),
        (f.verdict == EntryVerdict::Pass, Decision::Verdict),
        (!f.record_only, Decision::RecordOnly),
        (f.evidence, Decision::Evidence),
        (!f.doubt, Decision::Doubt),
    ];
    checks.into_iter().find(|(good, _)| !good).map_or(Decision::Reuse, |(_, why)| why)
}

/// The status of a step that did not run, or `None`: it has to run. Inputs that changed after a reuse make it ERROR.
/// Lean: `finalStatus`.
pub fn final_status(decision: Decision, g8_accepts: bool, unchanged: bool) -> Option<Status> {
    if decision != Decision::Reuse || !g8_accepts {
        None
    } else if unchanged {
        Some(Status::Reused)
    } else {
        Some(Status::Error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: CertFacts = CertFacts {
        result: ResultFile::Read,
        certificate: Certificate::Written,
        g8: G8Run { stopped: false, zero: true, waived: false },
    };
    const RAN: RunFacts = RunFacts { stopped: false, exit: Exit::Zero, reused_line: false, tool: true, cert: GOOD };

    fn verdict(word: Status, record: bool) -> Verdict {
        Verdict { word: Some(word), record }
    }

    #[test]
    fn a_tool_step_passes_only_with_an_accepted_certificate() {
        let status = |cert| step_status(false, &StepFacts::Ran(RunFacts { cert, ..RAN }));
        assert_eq!(status(GOOD), Status::Pass);
        assert_eq!(status(CertFacts { result: ResultFile::Missing, ..GOOD }), Status::Fail);
        assert_eq!(status(CertFacts { certificate: Certificate::NotSigned, ..GOOD }), Status::Fail);
        assert_eq!(status(CertFacts { g8: G8Run { zero: false, ..GOOD.g8 }, ..GOOD }), Status::Fail);
        assert_eq!(status(CertFacts { g8: G8Run { waived: true, ..GOOD.g8 }, ..GOOD }), Status::Waived);
    }

    #[test]
    fn a_step_that_did_not_start_never_passes_and_a_record_only_one_is_skip() {
        for &why in NotStarted::ALL {
            assert!(matches!(step_status(false, &StepFacts::NotStarted(why)), Status::Skip | Status::Error));
            assert_eq!(step_status(true, &StepFacts::NotStarted(why)), Status::Skip);
        }
    }

    #[test]
    fn nothing_is_no_pass() {
        assert_eq!(exit_code(&[]), 1);
        assert_eq!(g8_status(false, &[]), Status::Skip);
        assert_eq!(receipt_findings(&Receipt::Absent), [Finding::NoReceipt]);
    }

    #[test]
    fn the_exit_code_names_the_worst_verdict() {
        let pass = verdict(Status::Pass, false);
        let unknown = Verdict { word: None, record: true };
        for (other, code) in [
            (pass, 0),
            (unknown, 1),
            (verdict(Status::Fail, false), 1),
            (verdict(Status::Error, false), 1),
            (verdict(Status::Waived, false), 4),
            (verdict(Status::Skip, false), 3),
            (verdict(Status::Reused, false), 5),
            (verdict(Status::Error, true), 0),
            (verdict(Status::Skip, true), 3),
            (verdict(Status::Reused, true), 5),
        ] {
            assert_eq!(exit_code(&[pass, other]), code, "{other:?}");
            assert_eq!(exit_code(&[other, pass, other]), code, "{other:?}");
        }
    }

    #[test]
    fn every_word_is_read_back_and_no_other() {
        for &s in Status::ALL {
            assert_eq!(Status::of_word(s.word()), Some(s));
        }
        for other in ["", "pass", "PASS ", "PASSED", "?"] {
            assert_eq!(Status::of_word(other), None);
        }
    }
}
