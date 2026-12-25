//! The questions of `custodiet decide` as text, and the decision table: every input of every decision of `decide.rs`
//! with its answer.
//!
//! `table` gives the same text as `custodes-policy --decision-table` (section 10 of
//! `lean/Custodes/Policy/StepStatus.lean`), from the answers of this program. Neither the table of Lean nor its hash
//! stands here or is read here, so a difference in one answer shows in the text and in its hash.
//!
//! The feature `planted-answers` changes one answer in each block, to show that the comparison sees it. A release build
//! refuses it.
use crate::decide::*;

#[cfg(all(feature = "planted-answers", not(debug_assertions)))]
compile_error!("planted-answers changes decisions on purpose: it is for tests and never for a release build");

const BOOLS: [bool; 2] = [false, true];

/// One question: the facts of one decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Question {
    Step { record: bool, facts: StepFacts },
    Restored { named: bool, cert: CertFacts },
    G8 { canceled: bool, runs: Vec<G8Run> },
    Receipt(Receipt),
    Exit(Vec<Verdict>),
    Reuse(ReuseFacts),
    Final { decision: Decision, g8_accepts: bool, unchanged: bool },
}

fn bit(b: bool) -> &'static str {
    if b {
        "1"
    } else {
        "0"
    }
}

fn cert_text(c: &CertFacts) -> String {
    [c.result.word(), c.certificate.word(), bit(c.g8.stopped), bit(c.g8.zero), bit(c.g8.waived)].join(" ")
}

fn step_text(facts: &StepFacts) -> String {
    match facts {
        StepFacts::NotStarted(why) => why.word().to_owned(),
        StepFacts::Ran(f) => {
            ["ran", bit(f.stopped), f.exit.word(), bit(f.reused_line), bit(f.tool), &cert_text(&f.cert)].join(" ")
        }
    }
}

fn receipt_text(receipt: &Receipt) -> String {
    let Receipt::Found(f) = receipt else { return "absent".to_owned() };
    let r = &f.signer;
    [
        "found",
        bit(f.wanted),
        bit(f.report),
        bit(f.problems),
        f.body.word(),
        bit(r.signers),
        bit(r.plain),
        r.lines.word(),
        bit(r.space),
        bit(r.pin),
        bit(r.signature),
        bit(r.principal),
        bit(r.key),
        bit(r.named),
    ]
    .join(" ")
}

fn reuse_text(f: &ReuseFacts) -> String {
    [
        f.mode.word(),
        bit(f.listed),
        bit(f.signer),
        bit(f.inputs),
        f.entry.word(),
        f.signature.word(),
        bit(f.names),
        bit(f.key),
        f.verdict.word(),
        bit(f.record_only),
        bit(f.evidence),
        bit(f.doubt),
    ]
    .join(" ")
}

/// Which of `all` occur in `some`, in the order of `all`; `-` if none does. Order and number do not count.
fn set_text<T: PartialEq>(all: &[T], some: &[T], text: fn(&T) -> String) -> String {
    let there: Vec<String> = all.iter().filter(|x| some.contains(x)).map(text).collect();
    if there.is_empty() {
        "-".to_owned()
    } else {
        there.join(" ")
    }
}

fn g8_text(g: &G8Run) -> String {
    [bit(g.stopped), bit(g.zero), bit(g.waived)].concat()
}

fn verdict_text(v: &Verdict) -> String {
    [if v.record { "r:" } else { "" }, v.word.map_or("?", Status::word)].concat()
}

impl Question {
    /// The input as it stands in the table: the facts in the order of the FIELDS line.
    pub fn text(&self) -> String {
        match self {
            Question::Step { record, facts } => {
                format!("{} {}", if *record { "record" } else { "decide" }, step_text(facts))
            }
            Question::Restored { named, cert } => format!("{} {}", bit(*named), cert_text(cert)),
            Question::G8 { canceled, runs } => format!("{} {}", bit(*canceled), set_text(&all_g8(), runs, g8_text)),
            Question::Receipt(r) => receipt_text(r),
            Question::Exit(verdicts) => set_text(&all_verdicts(), verdicts, verdict_text),
            Question::Reuse(f) => reuse_text(f),
            Question::Final { decision, g8_accepts, unchanged } => {
                format!("{} {} {}", decision.word(), bit(*g8_accepts), bit(*unchanged))
            }
        }
    }

    /// The answer as it stands in the table. The table and `custodiet decide` both ask here.
    pub fn answer(&self) -> String {
        #[cfg(feature = "planted-answers")]
        if let Some((_, _, changed)) = PLANTED.iter().find(|(b, t, _)| *b == self.block() && *t == self.text()) {
            return (*changed).to_owned();
        }
        match self {
            Question::Step { record, facts } => step_status(*record, facts).word().to_owned(),
            Question::Restored { named, cert } => {
                if restored_accepts(*named, cert) { "accept" } else { "refuse" }.to_owned()
            }
            Question::G8 { canceled, runs } => g8_status(*canceled, runs).word().to_owned(),
            Question::Receipt(r) => {
                let findings: Vec<&str> = receipt_findings(r).into_iter().map(Finding::word).collect();
                if findings.is_empty() {
                    "ACCEPT".to_owned()
                } else {
                    format!("REFUSE {}", findings.join(","))
                }
            }
            Question::Exit(verdicts) => exit_code(verdicts).to_string(),
            Question::Reuse(f) => decide_reuse(f).word().to_owned(),
            Question::Final { decision, g8_accepts, unchanged } => {
                final_status(*decision, *g8_accepts, *unchanged).map_or("RUN", Status::word).to_owned()
            }
        }
    }

    pub fn block(&self) -> &'static str {
        match self {
            Question::Step { .. } => "step",
            Question::Restored { .. } => "restored",
            Question::G8 { .. } => "g8",
            Question::Receipt(_) => "receipt",
            Question::Exit(_) => "exit",
            Question::Reuse(_) => "reuse",
            Question::Final { .. } => "final",
        }
    }
}

/// Block, input and the wrong answer, each one looser than the right one.
#[cfg(feature = "planted-answers")]
const PLANTED: [(&str, &str, &str); 7] = [
    ("step", "decide ran 0 1 0 0 read written 0 1 0", "PASS"),
    ("restored", "0 read written 0 1 0", "accept"),
    ("g8", "0 -", "PASS"),
    ("receipt", "found 1 0 0 false 1 1 1 1 1 1 1 1 1", "ACCEPT"),
    ("exit", "-", "0"),
    ("reuse", "warm 1 1 1 read valid 1 1 PASS 0 1 1", "reuse"),
    ("final", "reuse 0 1", "REUSED"),
];

// ------------------------------------------------------------------------------ every input, in the order of Lean

fn all_g8() -> Vec<G8Run> {
    let mut out = Vec::new();
    for stopped in BOOLS {
        for zero in BOOLS {
            for waived in BOOLS {
                out.push(G8Run { stopped, zero, waived });
            }
        }
    }
    out
}

fn all_verdicts() -> Vec<Verdict> {
    let words = || Status::ALL.iter().copied().map(Some).chain([None]);
    BOOLS.into_iter().flat_map(|record| words().map(move |word| Verdict { word, record })).collect()
}

fn all_certs() -> Vec<CertFacts> {
    let mut out = Vec::new();
    for &result in ResultFile::ALL {
        for &certificate in Certificate::ALL {
            for g8 in all_g8() {
                out.push(CertFacts { result, certificate, g8 });
            }
        }
    }
    out
}

/// Every selection from a list. The last item changes fastest.
fn subsets<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    let n = items.len();
    let chosen = |i: usize| (0..n).filter(move |k| i >> (n - 1 - k) & 1 == 1).map(|k| items[k].clone()).collect();
    (0..1usize << n).map(chosen).collect()
}

fn all_steps() -> Vec<Question> {
    let mut out = Vec::new();
    for record in BOOLS {
        out.extend(NotStarted::ALL.iter().map(|&w| Question::Step { record, facts: StepFacts::NotStarted(w) }));
        for stopped in BOOLS {
            for &exit in Exit::ALL {
                for reused_line in BOOLS {
                    for tool in BOOLS {
                        for cert in all_certs() {
                            let facts = StepFacts::Ran(RunFacts { stopped, exit, reused_line, tool, cert });
                            out.push(Question::Step { record, facts });
                        }
                    }
                }
            }
        }
    }
    out
}

fn all_restored() -> Vec<Question> {
    BOOLS
        .into_iter()
        .flat_map(|named| all_certs().into_iter().map(move |cert| Question::Restored { named, cert }))
        .collect()
}

fn all_g8_steps() -> Vec<Question> {
    let sets = subsets(&all_g8());
    BOOLS
        .into_iter()
        .flat_map(|canceled| sets.iter().map(move |s| Question::G8 { canceled, runs: s.clone() }))
        .collect()
}

fn all_release() -> Vec<ReleaseFacts> {
    let mut out = Vec::new();
    for signers in BOOLS {
        for plain in BOOLS {
            for &lines in Count::ALL {
                for rest in 0..64u8 {
                    let on = |place: u8| rest >> (5 - place) & 1 == 1; // the last fact changes fastest
                    out.push(ReleaseFacts {
                        signers,
                        plain,
                        lines,
                        space: on(0),
                        pin: on(1),
                        signature: on(2),
                        principal: on(3),
                        key: on(4),
                        named: on(5),
                    });
                }
            }
        }
    }
    out
}

fn all_receipts() -> Vec<Question> {
    let mut out = vec![Question::Receipt(Receipt::Absent)];
    for wanted in BOOLS {
        for report in BOOLS {
            for problems in BOOLS {
                for &body in Body::ALL {
                    for signer in all_release() {
                        out.push(Question::Receipt(Receipt::Found(Found { wanted, report, problems, body, signer })));
                    }
                }
            }
        }
    }
    out
}

fn all_exits() -> Vec<Question> {
    subsets(&all_verdicts()).into_iter().map(Question::Exit).collect()
}

fn all_reuse() -> Vec<Question> {
    let mut out = Vec::new();
    for &mode in Mode::ALL {
        for first in 0..8u8 {
            for &entry in Entry::ALL {
                for &signature in EntrySignature::ALL {
                    for second in 0..4u8 {
                        for &verdict in EntryVerdict::ALL {
                            for third in 0..8u8 {
                                let on = |bits: u8, place: u8| bits >> place & 1 == 1;
                                out.push(Question::Reuse(ReuseFacts {
                                    mode,
                                    listed: on(first, 2),
                                    signer: on(first, 1),
                                    inputs: on(first, 0),
                                    entry,
                                    signature,
                                    names: on(second, 1),
                                    key: on(second, 0),
                                    verdict,
                                    record_only: on(third, 2),
                                    evidence: on(third, 1),
                                    doubt: on(third, 0),
                                }));
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn all_final() -> Vec<Question> {
    let mut out = Vec::new();
    for &decision in Decision::ALL {
        for g8_accepts in BOOLS {
            for unchanged in BOOLS {
                out.push(Question::Final { decision, g8_accepts, unchanged });
            }
        }
    }
    out
}

// ------------------------------------------------------------------------------ the table

/// The name of each block, what stands in its lines, and its inputs.
type Block = (&'static str, &'static str, fn() -> Vec<Question>);

const BLOCKS: [Block; 7] = [
    (
        "step",
        "kind start stopped exit reused-line tool-step result certificate g8-stopped g8-zero waived-line",
        all_steps,
    ),
    ("restored", "source-named result certificate g8-stopped g8-zero waived-line", all_restored),
    ("g8", "canceled {g8-stopped,g8-zero,waived-line of each kind of G8 run that occurs}", all_g8_steps),
    (
        "receipt",
        "receipt report-wanted report-there problems release-field signers-file plain-lines release-lines namespace \
         pin signature principal key-in-signature signer-field",
        all_receipts,
    ),
    ("exit", "{verdicts that occur, r: record-only, ?: no verdict}", all_exits),
    ("reuse", "mode listed signer inputs entry signature names key verdict record-only evidence doubt", all_reuse),
    ("final", "decision g8-accepts unchanged", all_final),
];

/// The table without its last line: what its hash is taken over. Every line ends with a line feed, on every platform.
pub fn table_body() -> String {
    let mut out = String::from("custodes-policy decision-table/1\n");
    for (name, fields, inputs) in BLOCKS {
        let inputs = inputs();
        out += &format!("BLOCK {name} {}\nFIELDS {fields}\n", inputs.len());
        for q in inputs {
            out += &q.text();
            out += " -> ";
            out += &q.answer();
            out.push('\n');
        }
    }
    out
}

/// The whole table. A table cut short does not have the last line.
pub fn table() -> String {
    let body = table_body();
    let lines = body.matches('\n').count();
    let bytes = body.len();
    body + &format!("HASH-INPUT the {lines} lines above, UTF-8, each with its line feed: {bytes} bytes\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn each_block_has_every_input_once() {
        // the counts are those of the theorem `block_counts`
        let want = [5772, 240, 512, 30721, 16384, 36864, 52];
        for ((name, _, inputs), want) in BLOCKS.into_iter().zip(want) {
            let texts: Vec<String> = inputs().iter().map(Question::text).collect();
            assert_eq!(texts.len(), want, "{name}");
            assert_eq!(texts.iter().collect::<HashSet<_>>().len(), want, "{name}");
            assert!(inputs().iter().all(|q| q.block() == name));
        }
    }

    #[test]
    fn a_list_and_its_set_have_one_text_and_one_answer() {
        let fail = Verdict { word: Some(Status::Fail), record: true };
        let skip = Verdict { word: Some(Status::Skip), record: false };
        let (a, b) = (Question::Exit(vec![fail, skip, fail]), Question::Exit(vec![skip, fail]));
        assert_eq!((a.text(), a.answer()), ("SKIP r:FAIL".to_owned(), "3".to_owned()));
        assert_eq!((a.text(), a.answer()), (b.text(), b.answer()));
    }

    #[test]
    fn the_last_line_counts_the_table() {
        let t = table();
        assert!(!t.contains('\r'));
        assert_eq!(t.lines().count(), 90561);
        assert!(t.ends_with(&format!(": {} bytes\n", table_body().len())));
    }

    #[cfg(feature = "planted-answers")]
    #[test]
    fn each_block_has_one_planted_answer() {
        for ((name, _, inputs), planted) in BLOCKS.into_iter().zip(PLANTED) {
            assert_eq!(planted.0, name);
            assert_eq!(inputs().iter().filter(|q| q.text() == planted.1 && q.answer() == planted.2).count(), 1);
        }
    }
}
